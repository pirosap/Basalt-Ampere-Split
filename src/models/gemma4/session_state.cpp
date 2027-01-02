// src/models/gemma4/session_state.cpp - a Gemma 4 session's state out of the forward (single-card and split):
// window rings' checkpoints, full layers' cells, per-card KV pools, and multi-tier expert counts.
#include "models/gemma4/session_internal.hpp"

namespace basalt::models::gemma4 {

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l) {
            if (!g_.swa[(size_t) l]) continue;
            const SegKv kv = (size_t) l < caches_.size() ? caches_[(size_t) l] : SegKv{};
            if (kv.cs != 0) {
                n += (size_t) g_.shape(l).window * (size_t) kv.cs;
                break;   // all rings on this card share one packed range
            }
            n += 2 * (size_t) g_.shape(l).window * cell_bytes(l);
        }
    }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0 || pos > m_.context() || (save && pos > cells_valid_))
        return {model::Status::Error, "gemma4: checkpoint past valid cells"};
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "gemma4: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "gemma4: a checkpoint past the session's position"};
    st.peer_regions.clear();
    st.further.clear();
    for (int card = 0; card < m_.cut().cards(); ++card) {
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
            if (!g_.swa[(size_t) l]) continue;
            const SegKv& c = caches_[(size_t) l];
            if (c.cs != 0) {
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);
                if (pos < g_.shape(l).window) {
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.shape(l).window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
                continue;
            }
            const int64_t w = g_.shape(l).window, first = ((pos - w) % c.cap + c.cap) % c.cap;
            const int64_t run = std::min(w, c.cap - first);
            const size_t cb = cell_bytes(l);
            for (void* base : {c.k, c.v}) {
                regions.push_back({(uint8_t*) base + (size_t) first * cb, (size_t) run * cb});
                regions.push_back({base, (size_t) (w - run) * cb});
            }
        }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = cards_[1].stream;
            st.peer_device = cards_[1].dev;
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = cards_[(size_t) card].stream;
            later.device = cards_[(size_t) card].dev;
            st.further.push_back(std::move(later));
        }
    }
    st.stream = cards_[0].stream;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "gemma4: restored checkpoint past valid cells"};
    cells_valid_ = pos;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    win_rows_ = 0;
    ds_.pending = 0;
    stale_ = false;
    return {};
}

bool Session::cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const {
    if (&from == this || &from.m_ != &m_ || positions < 0 || positions > m_.context() ||
        positions > from.cells_valid_ || caches_.size() != from.caches_.size() ||
        cards_.size() != from.cards_.size()) return false;
    for (size_t c = 0; c < cards_.size(); ++c) {
        if (!cards_[c].pooled.usable() || !from.cards_[c].pooled.usable() ||
            (!from.cards_[c].pooled.empty() && positions > from.cards_[c].pooled.backed())) return false;
        plan.add_stream(cards_[c].dev, cards_[c].stream);
        plan.add_stream(from.cards_[c].dev, from.cards_[c].stream);
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& a = caches_[(size_t) l];
        const SegKv& b = from.caches_[(size_t) l];
        if (a.cap != b.cap || a.cs != b.cs || a.vcs != b.vcs) return false;
        if (g_.swa[(size_t) l]) continue;   // window cells are restored from the checkpoint's rings
        if (positions > a.cap) return false;
        const int c = m_.cut().card_of(l);
        const int dev = cards_[(size_t) c].dev;
        plan.rows(a.k, b.k, cell_bytes(l), positions, a.cs, b.cs, dev, cards_[(size_t) c].stream, from.cards_[(size_t) c].stream);
        if (!g_.shape(l).one)
            plan.rows(a.v, b.v, cell_bytes(l), positions, a.vcs, b.vcs, dev, cards_[(size_t) c].stream, from.cards_[(size_t) c].stream);
    }
    std::string err;
    return plan.valid(err);
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    return src != nullptr && cells_plan(*src, positions, plan);
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    if (src == nullptr || !cells_plan(*src, positions, plan))
        return {model::Status::NotImplemented, "gemma4: incompatible positional caches"};
    std::string err;
    if (!plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "gemma4: " + err};
    }
    const core::OnDevice on(m_.device());
    if (model::Result r = kv_back(positions); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "gemma4: " + err};
    }
    cells_valid_ = positions;
    return {};
}

size_t Session::cell_bytes(int l) const {
    const LayerShape s = g_.shape(l);
    return (size_t) s.n_kv * (size_t) kv_row_bytes(s.hd, m_.kv_type());
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += (g_.shape(l).one ? 1 : 2) * (size_t) positions * cell_bytes(l);
    return n;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > cells_valid_) return {model::Status::Error, "gemma4: positions past valid cells"};
    if (!sync_all_cards()) return {model::Status::Error, "gemma4: a card's stream failed"};
    kv.clear();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        if (!s.one) k.v.resize_for_overwrite(run);
        const core::OnDevice on(m_.device_of(m_.card_of(l)));
        if (!down(caches_[(size_t) l].k, k.k) || (!s.one && !down(caches_[(size_t) l].v, k.v)))
            return {model::Status::Error, "gemma4: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "gemma4: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cells_valid_ = 0;
    if (!sync_all_cards()) return {model::Status::Error, "gemma4: a card's stream failed"};
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || (!s.one && kv[i].v.size() < run))
            return {model::Status::Error, "gemma4: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        const core::OnDevice on(m_.device_of(m_.card_of(l)));
        if (!up(caches_[(size_t) l].k, kv[i].k) || (!s.one && !up(caches_[(size_t) l].v, kv[i].v)))
            return {model::Status::Error, "gemma4: writing a cache back failed"};
        ++i;
    }
    if (i != kv.size()) return {model::Status::Error, "gemma4: a parked conversation has other caches"};
    cells_valid_ = positions;
    return {};
}

model::Result Session::kv_back(int64_t positions) {
    const int64_t want = std::min<int64_t>(positions, m_.context());
    for (int c = 0; c < m_.cut().cards(); ++c) {
        if (cards_[(size_t) c].pooled.empty()) continue;
        if (want <= cards_[(size_t) c].pooled.backed()) continue;
        bool refused = false;
        std::string err;
        const std::lock_guard<std::mutex> lk(m_.kv_back_mu());
        const core::OnDevice on(cards_[(size_t) c].dev);
        if (!on.ok()) {
            (void) cudaGetLastError();
            return {model::Status::Error, "gemma4: cannot select device " + std::to_string(cards_[(size_t) c].dev)};
        }
        if (m_.pool_spare(c) > 0) {
            const uint64_t need = cards_[(size_t) c].pooled.growth(want);
            const uint64_t unmapped = cards_[(size_t) c].pooled.backed() == 0 && want > 0 ? cards_[(size_t) c].pooled.unmapped() : 0;
            const uint64_t page_need = need > unmapped ? need - unmapped : 0;
            const uint64_t free_res = page_need > 0 ? m_.kv_pool(c).reservoir.free_bytes() : 0;
            const uint64_t fresh = page_need > free_res ? page_need - free_res : 0;
            if (fresh > 0) {
                uint64_t room = 0;
                if (!m_.pool_room(room, err, c))
                    return {model::Status::Error, "gemma4: " + err};
                if (fresh > room)
                    return {model::Status::Refused, "gemma4: the VRAM reserve of " + std::to_string(m_.pool_spare(c) >> 20) + " MiB stays free"};
            }
        }
        if (!cards_[(size_t) c].pooled.back(want, m_.kv_pool(c), m_.clear_stream(c), refused, err, 0))
            return {refused ? model::Status::Refused : model::Status::Error, "gemma4: " + err};
    }
    return {};
}

uint64_t Session::kv_room_wanted(int64_t) { return 0; }
void Session::kv_room_take() {
}

void Session::kv_trim(int64_t positions) {
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(positions, 0));
    if (cards_.empty() || cards_[0].pooled.empty()) return;
    if (positions <= 0) {
        sync_all_cards();
        {
            const core::OnDevice on(m_.head_device());
            graphs_.clear();
            ds_.graphs.clear();
            ds_.direct.clear();
        }
        for (auto& [k, vec] : split_graphs_) {
            for (size_t c = 0; c < vec.size() && c < cards_.size(); ++c) {
                const core::OnDevice on(cards_[c].dev);
                vec[c] = core::CapturedGraph{};
            }
        }
        split_graphs_.clear();
        direct_.clear();
        nocapture_.clear();
        ds_.graphs.clear();
        ds_.direct.clear();
        ds_.nocapture.clear();
    }
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::OnDevice on(cards_[(size_t) c].dev);
        cards_[(size_t) c].pooled.trim(positions, m_.kv_pool(c));
    }
}

std::string Session::kv_pool_line() const {
    if (cards_.empty() || cards_[0].pooled.empty()) return {};
    uint64_t free = 0, budget = 0, backing = 0;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        backing += cards_[(size_t) c].pooled.backing();
    }
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) free / 1048576.0, (double) budget / 1048576.0,
                  (long long) cards_[0].pooled.backed(), (double) backing / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (cards_.empty() || cards_[0].pooled.empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int64_t want = std::min<int64_t>(positions, m_.context());
    std::vector<core::KvCardNeed> needs;
    needs.reserve((size_t) m_.cut().cards());
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = cards_[(size_t) c].pooled;
        const std::lock_guard<std::mutex> lk(shared.mu);
        needs.push_back({want > pk.backed() ? pk.growth(want) : 0, shared.pool.free(), other->cards_[(size_t) c].pooled.pool_held()});
    }
    return core::kv_pool_fits_after(needs.data(), needs.size());
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cut().cards(); ++c) v.push_back({cards_[(size_t) c].dev, cards_[(size_t) c].pooled.backing()});
    return v;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const uint64_t held = m_.kv_pool(c).reservoir.free_bytes();
        if (held > 0) v.push_back({cards_[(size_t) c].dev, held});
    }
    return v;
}

Session::ExpertCounts Session::expert_counts() const {
    const auto tiers = m_.all_tiers();
    if (!tiers.empty() && m_.experts_off()) return core::tier_counts(tiers);
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    const auto tiers = m_.all_tiers();
    return core::tier_cards(tiers);
}

}  // namespace basalt::models::gemma4

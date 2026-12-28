// src/models/gemma4/session.cpp - a Gemma 4 session's setup: shared scratch per card, session buffers on the head card,
// per-card PooledKv caches, and make_session.
#include "models/gemma4/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::gemma4 {

SplitShared::~SplitShared() {
    later.clear();
    if (handoff_host) cudaFreeHost(handoff_host);
}

bool SplitShared::init(const Gemma4Model& m, int rows, std::string& err) {
    const int nc = m.cut().cards();
    later.resize((size_t) nc);
    for (int c = 1; c < nc; ++c) {
        later[(size_t) c] = std::make_unique<Shared>();
        if (!later[(size_t) c]->init(m, rows, true, err, c)) {
            err = "CUDA" + std::to_string(m.device_of(c)) + ": " + err;
            return false;
        }
    }
    // Allocate mapped host hand-off buffers for any cut without verified P2P access (or --diag-gpu-same).
    int need_mapped = 0;
    for (int c = 1; c < nc; ++c) need_mapped += !m.peer_access(c);
    handoff_x.assign((size_t) nc, nullptr);
    if (need_mapped > 0) {
        const size_t x_bytes = (size_t) rows * (size_t) m.geo().n_embd * sizeof(float);
        const size_t total = (size_t) need_mapped * x_bytes;
        if (cudaHostAlloc(&handoff_host, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "out of page-locked memory for split hand-off";
            return false;
        }
        std::memset(handoff_host, 0, total);
        void* dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, handoff_host, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "split hand-off buffer is not device-mapped";
            return false;
        }
        uint8_t* at = static_cast<uint8_t*>(dptr);
        for (int c = 1; c < nc; ++c) {
            if (!m.peer_access(c)) {
                handoff_x[(size_t) c] = reinterpret_cast<float*>(at);
                at += x_bytes;
            }
        }
    }
    return true;
}

Shared::~Shared() {
    split.reset();
    side.reset();
    if (owner) owner->set_prompt(nullptr, 0);
    const core::OnDevice on(dev);
    for (void* p : bufs) cudaFree(p);
}

namespace {

template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t F, bool mlp_nvfp4, int64_t R, bool blog, A&& a) {
    const int64_t E = g.n_embd;
    int64_t qmax = 0, kmax = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape sh = g.shape(l);
        qmax = std::max<int64_t>(qmax, (int64_t) sh.n_head * sh.hd);
        kmax = std::max<int64_t>(kmax, (int64_t) sh.n_kv * sh.hd);
    }
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xr = f(R * E), s.xn = f(R * E);
    s.q = f(R * qmax), s.k = f(R * kmax), s.v = f(R * kmax), s.qp = f(R * qmax);
    s.g_alloc(f, R, F);
    s.act = a(wg::act_bytes(std::max({E, qmax, F})));
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)));
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a(2 * R * 4);
    mlp_workspace(g, F, mlp_nvfp4, s.ws.partial_floats, s.ws.tickets_n);
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (g.moe()) {
        const int64_t P = R * g.n_used;
        s.rlog = f(R * g.n_expert), s.rw = f(P);
        s.ids = (int32_t*) a((size_t) P * 4);
        s.xq = a((size_t) R * (E / 32) * 36);
        s.ex_ptr = (unsigned long long*) a((size_t) P * 8);
        s.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
        s.ex_ng = (int32_t*) a(4);
        s.ex_dst = (int32_t*) a((size_t) P * 4);
        s.ex_tok = (int32_t*) a((size_t) P * 4);
        s.ex_scr = a(bk::native_expert_scratch_bytes(P, g.n_ff_exp));
        s.ex_rows = f(P * E);
    }
}

struct DraftWidths {
    int64_t n_embd = 0, n_ff_pad = 0, qmax = 0;
    int n_head = 0;
};
template <class A>
void lay_own(Drafts& ds, int32_t*& pick, float*& lp, const Geometry& g, const DraftWidths* d, A&& a) {
    if (d) {
        const int64_t E = g.n_embd, DE = d->n_embd, F = d->n_ff_pad, qmax = d->qmax;
        auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
        ds.in = f(2 * E), ds.hs = f(DE), ds.q = f(qmax), ds.qp = f(qmax), ds.att = f(qmax), ds.tmp = f(DE), ds.xn = f(DE);
        ds.gt = f(F), ds.up = f(F), ds.h = f(F), ds.mlp = f(DE), ds.logits = f(g.n_vocab);
        ds.lp = f((int64_t) kRows * bk::kLogprobStride), ds.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
        ds.attn_scr = f((int64_t) attn_scratch_floats(1, d->n_head, std::max(g.hd_swa, g.hd_full)));
        ds.act = a(wg::act_bytes(std::max({2 * E, qmax, F})));
        ds.io = (int32_t*) a((2 + kRows + 1) * 4);
    }
    pick = (int32_t*) a(4 * 32);
    lp = (float*) a((bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4);
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool drafter, int sessions) {
    const Geometry& g = pack.geo;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    {
        Shared s;
        lay_shared(s, g, n_ff_pad, mlp_nvfp4, window_rows(sessions, true), sessions > 1, count);
        if (sessions > 1) lay_shared(s, g, n_ff_pad, mlp_nvfp4, kRows, false, count);
    }
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8));
    DraftWidths d;
    if (drafter) {
        const DrafterGeometry& dg = g.drafter;
        const TensorRef* t = pack.find("assistant.blk.0.ffn_down.weight");
        d.n_embd = dg.n_embd;
        d.n_ff_pad = t && t->shape.size() == 2 ? (int64_t) t->shape[0] : 0;
        d.n_head = dg.n_head;
        int last_swa = -1, last_full = -1;
        for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? last_swa : last_full) = l;
        for (int l = 0; l < dg.n_layers; ++l) {
            const int src = dg.swa[(size_t) l] ? last_swa : last_full;
            if (src >= 0) d.qmax = std::max<int64_t>(d.qmax, (int64_t) dg.n_head * g.shape(src).hd);
        }
    }
    Drafts ds;
    int32_t* pick = nullptr;
    float* lp = nullptr;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(ds, pick, lp, g, drafter ? &d : nullptr, count);
    return sum;
}

bool Shared::init(const Gemma4Model& m, int rows, bool main, std::string& err, int card) {
    dev = m.device_of(card);
    R = rows;
    const core::OnDevice on(dev);
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    const bool want_blog = main && m.sessions() > 1 && card == m.head_card();
    lay_shared(*this, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), R, want_blog, a);
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err, card)) return false;
    if (card == 0) {
        owner = &m;
        m.set_prompt(&prompt, 0);
        if (m.cut().split()) {
            split = std::make_unique<SplitShared>();
            if (!split->init(m, rows, err)) return false;
        } else if (m.sessions() > 1) {
            side = std::make_unique<Shared>();
            if (!side->init(m, kRows, false, err, 0)) return false;
        }
    }
    return true;
}

Session::~Session() {
    sync_all_cards();
    {
        const core::OnDevice on(m_.head_device());
        graphs_.clear();
        ds_.graphs.clear();
    }
    for (auto& [k, vec] : split_graphs_) {
        for (size_t c = 0; c < vec.size() && c < cards_.size(); ++c) {
            const core::OnDevice on(cards_[c].dev);
            vec[c] = core::CapturedGraph{};
        }
    }
    split_graphs_.clear();
    {
        const core::OnDevice on(m_.head_device());
        for (void* p : bufs_) cudaFree(p);
    }
    for (void* p : pinned_) cudaFreeHost(p);
    for (CardState& cs : cards_) {
        const core::OnDevice on(cs.dev);
        for (cudaEvent_t e : cs.stage_ev)
            if (e) cudaEventDestroy(e);
        if (cs.done_ev) cudaEventDestroy(cs.done_ev);
        if (cs.fork_ev) cudaEventDestroy(cs.fork_ev);
        if (cs.join_ev) cudaEventDestroy(cs.join_ev);
        if (cs.moe_stream) cudaStreamDestroy(cs.moe_stream);
        if (cs.stream) cudaStreamDestroy(cs.stream);
        cs.pooled = core::PooledKv{};
    }
}

bool Session::sync_all_cards() const {
    bool ok = true;
    for (const CardState& cs : cards_) {
        const core::OnDevice on(cs.dev);
        if (cs.stream) ok &= cudaStreamSynchronize(cs.stream) == cudaSuccess;
        if (cs.moe_stream) ok &= cudaStreamSynchronize(cs.moe_stream) == cudaSuccess;
    }
    return ok;
}

bool Session::init(std::string& err) {
    const int nc = m_.cut().cards();
    const int hc = m_.head_card();
    cards_.resize((size_t) nc);
    for (int c = 0; c < nc; ++c) {
        CardState& cs = cards_[(size_t) c];
        cs.dev = m_.device_of(c);
        const core::OnDevice on(cs.dev);
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&cs.stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
            cudaEventCreateWithFlags(&cs.done_ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create stream/event on CUDA" + std::to_string(cs.dev);
            return false;
        }
        if (g_.moe() &&
            (cudaStreamCreateWithPriority(&cs.moe_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
             cudaEventCreateWithFlags(&cs.fork_ev, cudaEventDisableTiming) != cudaSuccess ||
             cudaEventCreateWithFlags(&cs.join_ev, cudaEventDisableTiming) != cudaSuccess)) {
            cudaGetLastError();
            err = "cannot create MoE branch stream on CUDA" + std::to_string(cs.dev);
            return false;
        }
        for (cudaEvent_t& e : cs.stage_ev)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot create staging event on CUDA" + std::to_string(cs.dev);
                return false;
            }
    }
    stream_ = cards_[(size_t) hc].stream;

    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    const size_t logit_bytes = (size_t) kRows * g_.n_vocab * 4;
    const size_t tap_bytes = m_.drafter() ? (size_t) kRows * g_.n_embd * 4 : 0;
    uint8_t* fixed = nullptr;

    for (int c = 0; c < nc; ++c) {
        CardState& cs = cards_[(size_t) c];
        const core::OnDevice on(cs.dev);
        const int l0 = m_.cut().begin(c), l1 = m_.cut().end(c);
        if (c == hc) {
            fixed = (uint8_t*) cs.pooled.add_fixed(pool_fixed_bytes(g_, m_.drafter() != nullptr), err);
            if (!fixed) return false;
        }
        std::vector<uint64_t> full, ring;
        int64_t ring_cap = 0;
        if (!pool_cells(g_, m_.kv_type(), full, ring, ring_cap, l0, l1)) {
            err = "gemma4: window layers of different windows";
            return false;
        }
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0;
        if (!full.empty() && (full_cs = cs.pooled.add_cells(full, m_.context(), full_at, err)) == 0) return false;
        if (!ring.empty() && (ring_cs = cs.pooled.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
        size_t full_next = 0, ring_next = 0;
        for (int l = l0; l < l1; ++l) {
            const LayerShape s = g_.shape(l);
            SegKv& kv = caches_[(size_t) l];
            kv.cap = s.window > 0 ? (int64_t) s.window + kChunk : m_.context();
            if (s.window > 0) {
                kv.k = ring_at[ring_next++];
                if (!s.one) kv.v = ring_at[ring_next++];
                kv.cs = kv.vcs = ring_cs;
            } else {
                kv.k = full_at[full_next++];
                if (!s.one) kv.v = full_at[full_next++];
                kv.cs = kv.vcs = full_cs;
            }
        }
        cs.pooled.set_unmapped(kSessionGraphs);
    }

    const auto carve = [&](size_t bytes) {
        void* p = fixed;
        fixed += (bytes + 255) & ~(size_t) 255;
        return p;
    };
    logits_ = (float*) carve(logit_bytes);
    m_.set_least(cards_[(size_t) hc].pooled.least_backing());

    {
        const core::OnDevice on(m_.head_device());
        DraftWidths dwid;
        if (const DrafterWeights* dw = m_.drafter()) {
            tap_ = (float*) carve(tap_bytes);
            dwid.n_embd = dw->n_embd;
            dwid.n_ff_pad = dw->n_ff_pad;
            dwid.n_head = dw->layers[0].sh.n_head;
            for (const DrafterLayer& l : dw->layers) dwid.qmax = std::max<int64_t>(dwid.qmax, (int64_t) l.sh.n_head * l.sh.hd);
        }
        lay_own(ds_, pick_, lp_, g_, m_.drafter() ? &dwid : nullptr, [&](size_t bytes) { return alloc(bytes, ok); });
        if (m_.drafter()) {
            if (ok && cudaMallocHost((void**) &ds_.io_h, (2 + kRows + 1) * 4) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(ds_.io_h);
            if (ok && cudaMallocHost((void**) &ds_.lp_h, (size_t) kRows * bk::kLogprobStride * 4) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(ds_.lp_h);
        }
        draws_.init((int) g_.n_vocab, [this](size_t bytes) {
            bool took = true;
            void* p = alloc(bytes, took);
            if (!took) cudaGetLastError();
            return p;
        });
    }
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }

    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err, 0)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::gemma4

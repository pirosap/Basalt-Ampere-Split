// src/models/gemma4/split.cpp - see split.hpp.
#include "models/gemma4/split.hpp"

#include "models/gemma4/model.hpp"
#include "models/gemma4/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <algorithm>

namespace basalt::models::gemma4 {
namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kCardOverhead = 16 * kMiB;
constexpr uint64_t kSessionOwn = 16 * kMiB;

uint64_t layer_kv_bytes(const Geometry& g, int l, int64_t context, KvType kv) {
    const LayerShape s = g.shape(l);
    const uint64_t cell = (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv) * (s.one ? 1 : 2);
    return cell * (s.window > 0 ? (uint64_t) s.window + kChunk : (uint64_t) context);
}

uint64_t layer_proj_bytes(const Pack& pack, int l) {
    const std::string prefix = "blk." + std::to_string(l) + ".";
    uint64_t sum = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with(prefix)) sum += core::cuda_malloc_bytes(t.bytes);
    return sum;
}

uint64_t head_and_drafter_weight_bytes(const Pack& pack, bool drafter) {
    uint64_t sum = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (name == "token_embd.weight" || name.starts_with("blk.")) continue;
        if (name.starts_with("assistant.") && !drafter) continue;
        sum += core::cuda_malloc_bytes(t.bytes);
    }
    return sum;
}

uint64_t card_common_tables_bytes(const Geometry& g, int64_t context) {
    uint64_t sum = core::cuda_malloc_bytes((uint64_t) g.n_embd * 4);   // ones_
    for (int kind = 0; kind < 2; ++kind) {
        const int l = (int) (std::find(g.swa.begin(), g.swa.end(), kind == 0) - g.swa.begin()) % g.n_layers;
        const int hd = g.shape(l).hd;
        sum += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(hd) * 4) +
               core::cuda_malloc_bytes((uint64_t) rope_hi_floats(hd, context) * 4);
    }
    return sum;
}

}  // namespace

int CardCut::card_of(int l) const {
    for (int c = cards() - 1; c >= 0; --c)
        if (l >= first[(size_t) c]) return c;
    return 0;
}

uint64_t split_card_scratch_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv,
                                  bool mxfp8, int sessions, bool is_head_card) {
    const Geometry& g = pack.geo;
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t qmax = (uint64_t) g.n_head * std::max(g.hd_swa, g.hd_full);
    const auto rowbuf = [&](uint64_t R) { return R * (4 * E + 3 * qmax + 3 * (uint64_t) n_ff_pad) * 4; };
    const auto experts = [&](uint64_t R) { return g.moe() ? R * (uint64_t) g.n_used * (E * 4 + (uint64_t) g.n_ff_exp * 16) + (4ull << 20) : 0; };
    const uint64_t attn = attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)) * 4;
    size_t ws_p = 0, ws_t = 0;
    mlp_workspace(g, n_ff_pad, mlp_nvfp4, ws_p, ws_t);
    const uint64_t R = (uint64_t) window_rows(sessions, true);
    const bool windows = sessions > 1;
    uint64_t total = rowbuf(R) + experts(R) + attn + (ws_p + ws_t) * 4 + kCardOverhead +
                     PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8);
    if (is_head_card) {
        if (windows) total += R * (uint64_t) g.n_vocab * 4;
        total += kSessionOwn + kSessionGraphs + pool_fixed_bytes(g, g.drafter.present);
    } else {
        total += kSessionGraphs;
    }
    return total;
}

model::SplitSpec split_spec_of(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv,
                               bool mxfp8, bool drafter, int sessions, const model::GpuCards& cards,
                               uint64_t vision_room, uint64_t main_reserve, bool include_all_experts) {
    const Geometry& g = pack.geo;
    const int n_cards = (int) cards.cards.size();
    model::SplitSpec spec;
    spec.layer.resize((size_t) g.n_layers, 0);
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t b = layer_proj_bytes(pack, l) + layer_kv_bytes(g, l, context, kv);
        if (g.moe() && include_all_experts) {
            const uint64_t slot = (pack.experts[(size_t) l].blob_bytes + 255) / 256 * 256;
            b += (uint64_t) g.n_expert * slot;
        }
        spec.layer[(size_t) l] = b;
    }
    const uint64_t common = card_common_tables_bytes(g, context);
    const uint64_t head_w = head_and_drafter_weight_bytes(pack, drafter);
    spec.fixed.resize((size_t) n_cards, 0);
    spec.room.resize((size_t) n_cards, 0);
    for (int c = 0; c < n_cards; ++c) {
        const bool is_head = (c == n_cards - 1);
        uint64_t fx = common + split_card_scratch_bytes(pack, n_ff_pad, mlp_nvfp4, context, kv, mxfp8, sessions, is_head);
        if (c == 0) fx += vision_room;
        if (is_head) fx += head_w;
        spec.fixed[(size_t) c] = fx;
        const uint64_t spare = (c == 0 ? main_reserve : kSplitMargin);
        const uint64_t free_b = cards.cards[(size_t) c].free;
        spec.room[(size_t) c] = free_b > spare ? free_b - spare : 0;
    }
    return spec;
}

model::SplitCut compute_split_cut(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv,
                                  bool mxfp8, bool drafter, int sessions, const model::GpuCards& cards,
                                  uint64_t vision_room, uint64_t main_reserve, bool& full_experts_fit) {
    const model::SplitSpec full =
        split_spec_of(pack, n_ff_pad, mlp_nvfp4, context, kv, mxfp8, drafter, sessions, cards, vision_room, main_reserve, true);
    model::SplitCut cut = model::split_cut(cards, full);
    if (cut.error.empty() || !pack.geo.moe()) {
        full_experts_fit = cut.error.empty();
        return cut;
    }
    full_experts_fit = false;
    const model::SplitSpec min_spec =
        split_spec_of(pack, n_ff_pad, mlp_nvfp4, context, kv, mxfp8, drafter, sessions, cards, vision_room, main_reserve, false);
    return model::split_cut(cards, min_spec);
}

void plan_split_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4,
                       int64_t want, KvType kv, bool mxfp8, bool drafter, model::MemoryPlan& p) {
    const Geometry& g = pack.geo;
    const model::LoadRequest& req = ask.req;
    const int n_sess = std::max(req.sessions, 1);
    model::GpuCards cards = req.gpus;
    for (size_t i = 0; i < cards.cards.size() && i < ask.cards.size(); ++i) cards.cards[i].free = ask.cards[i].free;
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kGemma4Reserve.mib, 0);
    const uint64_t main_res = req.vram_reserve_given ? (uint64_t) reserve.mib * kMiB : kSplitMargin;

    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    bool full_fit = false;
    const model::SplitSpec full_spec =
        split_spec_of(pack, n_ff_pad, mlp_nvfp4, want, kv, mxfp8, drafter, n_sess, cards, 0, main_res, true);
    model::SplitCut cut = model::split_cut(cards, full_spec);
    if (cut.error.empty()) {
        full_fit = true;
    } else if (g.moe()) {
        const model::SplitSpec min_spec =
            split_spec_of(pack, n_ff_pad, mlp_nvfp4, want, kv, mxfp8, drafter, n_sess, cards, 0, main_res, false);
        cut = model::split_cut(cards, min_spec);
    }

    const model::SplitSpec& chosen = full_fit ? full_spec :
        split_spec_of(pack, n_ff_pad, mlp_nvfp4, want, kv, mxfp8, drafter, n_sess, cards, 0, main_res, false);
    model::SplitKv sk;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        const uint64_t cell = (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv) * (s.one ? 1 : 2);
        const uint64_t at = layer_kv_bytes(g, l, want, kv);
        sk.layer.push_back(at);
        sk.layer_full.push_back(at);
        sk.layer_token.push_back(s.window > 0 ? 0 : cell);
    }
    sk.fixed.assign(cards.cards.size(), 0);
    if (!sk.fixed.empty()) sk.fixed.back() = (uint64_t) n_sess * pool_fixed_bytes(g, drafter);
    model::plan_split(cards, ask.cards, chosen, sk, p);

    const TensorRef* emb = pack.find("token_embd.weight");
    if (emb) p.host.pinned += emb->bytes;
    const int n_cards = (int) p.cards.size();
    for (int c = 0; c < n_cards; ++c) {
        model::CardMemory& cm = p.cards[(size_t) c];
        const bool is_head = (c == n_cards - 1);
        cm.reserve = (c == 0 ? main_res : kSplitMargin);
        const uint64_t ws = split_card_scratch_bytes(pack, n_ff_pad, mlp_nvfp4, want, kv, mxfp8, n_sess, is_head);
        cm.workspace = std::min(ws, cm.weights);
        cm.weights -= cm.workspace;
        if (g.moe() && full_fit && p.why.empty() && c < (int) cut.first.size()) {
            const int l0 = cut.first[(size_t) c];
            const int l1 = c + 1 < (int) cut.first.size() ? cut.first[(size_t) c + 1] : g.n_layers;
            uint64_t eb = 0;
            for (int l = l0; l < l1; ++l) eb += (uint64_t) g.n_expert * ((pack.experts[(size_t) l].blob_bytes + 255) / 256 * 256);
            cm.experts = cm.experts_full = (int64_t) (l1 - l0) * g.n_expert;
            cm.expert_bytes = eb;
            cm.weights = cm.weights > eb ? cm.weights - eb : 0;
        }
    }
    if (g.moe()) {
        uint64_t blobs = 0;
        for (const ExpertLayer& el : pack.experts) blobs += el.blob_bytes;
        p.experts_total = (int64_t) g.n_expert * g.n_layers;
        p.experts_total_bytes = blobs * (uint64_t) g.n_expert;
        int64_t on_gpu = 0;
        uint64_t on_gpu_b = 0;
        for (const auto& cm : p.cards) {
            on_gpu += cm.experts;
            on_gpu_b += cm.expert_bytes;
        }
        p.host.experts = std::max<int64_t>(0, p.experts_total - on_gpu);
        p.host.expert_bytes = p.experts_total_bytes > on_gpu_b ? p.experts_total_bytes - on_gpu_b : 0;
    }
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::gemma4

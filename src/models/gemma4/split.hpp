// src/models/gemma4/split.hpp - gpu-mode split for Gemma 4 (docs/architecture/multi-gpu.md): layers cut across up to 8
// cards in order, each card holding its layers' projections, KV caches and independent ExpertTier slice. The last card
// holds the output head and assistant drafter (whose cross-attention reads the last sliding and last full layers, both on
// the last card), so each decode window transfers only the hidden state one way across each cut.
#pragma once

#include "basalt/model/memory_plan.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

/// The most cards a Gemma 4 layer split takes.
constexpr int kSplitCards = 8;

/// Free VRAM margin kept on each non-main card in a split.
constexpr uint64_t kSplitMargin = 384ull << 20;

/// Where the layers run: card c runs layers [begin(c), end(c)) on device_of(c).
/// The last card (head_card()) also holds output_norm, output head, and the assistant drafter.
struct CardCut {
    std::vector<int> first{0};
    std::vector<int> devices{0};
    int n_layers = 0;

    int cards() const { return (int) first.size(); }
    bool split() const { return cards() > 1; }
    int begin(int card) const { return first[(size_t) card]; }
    int end(int card) const { return card + 1 < cards() ? first[(size_t) card + 1] : n_layers; }
    int card_of(int l) const;
    int device_of(int card) const { return devices[(size_t) card]; }
    int head_card() const { return cards() - 1; }
    int head_device() const { return devices.back(); }
};

/// Exact per-card scratch + prompt path bytes used for split planning (without the oversized 256 MiB single-card pad).
uint64_t split_card_scratch_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv,
                                  bool mxfp8, int sessions, bool is_head_card);

/// Builds the model::SplitSpec for `cards`.
/// When `include_all_experts` is true, every MoE layer counts all n_expert NVFP4/MXFP8 blobs in VRAM (100% resident).
/// When false, MoE layers count only projections + KV (falling back to per-card RAM expert offload).
model::SplitSpec split_spec_of(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv,
                               bool mxfp8, bool drafter, int sessions, const model::GpuCards& cards,
                               uint64_t vision_room, uint64_t main_reserve, bool include_all_experts);

/// Computes the split cut: prefers 100% VRAM experts when they fit across the cards, and falls back to partial-RAM
/// expert placement on MoE packs if all experts do not fit.
model::SplitCut compute_split_cut(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv,
                                  bool mxfp8, bool drafter, int sessions, const model::GpuCards& cards,
                                  uint64_t vision_room, uint64_t main_reserve, bool& full_experts_fit);

/// Dry run of a split start (--gpu-plan).
void plan_split_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4,
                       int64_t want, KvType kv, bool mxfp8, bool drafter, model::MemoryPlan& p);

}  // namespace basalt::models::gemma4

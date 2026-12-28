// src/models/gemma4/model.hpp - a loaded Gemma 4 pack: every weight on its card (one card, or layers split across up to
// kSplitCards cards with output head and assistant drafter on the last card), the token embedding in mapped host memory.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/pack.hpp"
#include "models/gemma4/split.hpp"
#include "models/gemma4/vision_encoder.hpp"   // [vision]

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::gemma4 {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp): a window layer's ring holds its window and a chunk.
constexpr int kChunk = 2048;

/// A projection [rows][K]: FP8 E4M3 codes, or NVFP4 planes (kernels/nvfp4_planes.hpp), and its device FP32 scale (per
/// matrix, or per row for the FP8 head).
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    basalt::kernels::wgemm::Format fmt = basalt::kernels::wgemm::Format::F8;
};

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;                         ///< the layer kind's rotary tables (on this layer's card)
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr;
    const float *ffn_norm = nullptr, *post_ffw = nullptr, *scalar = nullptr;
    Mat q, k, v, o, gate, up, down;       ///< v empty on a layer whose keys are its values; the MLP's three FP8 or NVFP4
    // the experts (a layer with experts; core::ExpertTier keeps their blobs, experts.hpp their tables)
    const float *post_ffw1 = nullptr, *post_ffw2 = nullptr, *pre_ffw2 = nullptr;
    const float* router = nullptr;        ///< F32 [n_expert][n_embd], its input scale folded in
    size_t blob_bytes = 0;
    int gu_type = 0, d_type = 0;
};

/// The room of the tier's slots: one in every layer of a slice, and the largest (256-byte aligned).
struct ExpertRoom {
    uint64_t one_each = 0, slot = 0;
};

/// One layer of the assistant drafter: its queries read the keys and values of the model's last layer of its kind
/// (`source`), at the anchor's position (both source layers live on the head card).
struct DrafterLayer {
    LayerShape sh;
    int source = 0;
    RopeTab rope;
    const float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    const float* scalar = nullptr;
    Mat q, o, gate, up, down;
};

/// Google's assistant drafter (gemma4.assistant.*): [the anchor's embedding | the model's last normed state] projected
/// to its width, its layers, its head over the vocabulary, and the state it hands its next step.
struct DrafterWeights {
    int n_embd = 0;
    int64_t n_ff_pad = 0;
    Mat pre, post, head;
    const float* out_norm = nullptr;
    std::vector<DrafterLayer> layers;
};

class PromptPath;
class TierExperts;

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table and experts layout.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class Gemma4Model final : public model::LoadedModel {
public:
    Gemma4Model();
    ~Gemma4Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const CardCut& cut() const { return cut_; }
    int card_of(int l) const { return cut_.card_of(l); }
    int device_of(int card) const { return cut_.device_of(card); }
    int head_card() const { return cut_.head_card(); }
    int head_device() const { return cut_.head_device(); }
    /// True iff verified CUDA P2P access is active from card (c-1) to card c (false for c==0 or --diag-gpu-same).
    bool peer_access(int card) const { return card > 0 && (size_t) card < peer_ok_.size() && peer_ok_[(size_t) card] != 0; }
    bool mxfp8_experts() const { return mxfp8_experts_; }   ///< some layer's experts are MXFP8
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const uint16_t* embedding() const { return embd_dev_; }   ///< BF16 [n_vocab][n_embd], mapped host memory or VRAM fallback
    const Mat& head() const { return head_; }                 ///< rows n_vocab, a scale per row (on head_device())
    const float* output_norm() const { return output_norm_; } ///< on head_device()
    const float* ones(int card = 0) const { return ones_[(size_t) card]; }   ///< [n_embd] of 1 on `card`
    int64_t n_ff_pad() const { return n_ff_pad_; }            ///< the MLP's inner width as the products read it
    bool mlp_nvfp4() const { return mlp_nvfp4_; }             ///< the MLP's projections are NVFP4 planes (else FP8)
    KvType kv_type() const { return kv_; }
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    const model::LoadRequest& flags() const { return flags_; }
    /// The assistant drafter (on head_device()); null without one in the pack or with --spec below 2.
    const DrafterWeights* drafter() const { return drafter_.get(); }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// [vision] The image encoder: staged with --vision, else it refuses pictures. One per model; ENC runs between requests.
    ImageEncoder& encoder() const { return vis_; }
    /// [vision] Registers card 0's prompt path as the image encoder's lender.
    void set_prompt(PromptPath* p, int card = 0) const {
        if (card == 0) prompt_ = p;
    }
    /// The routed experts' placement on `card` (null for a dense model) and their tables/hand-off.
    core::ExpertTier* tier(int card = 0) const {
        return (size_t) card < tiers_.size() ? tiers_[(size_t) card].get() : nullptr;
    }
    TierExperts* experts(int card = 0) const {
        return (size_t) card < experts_.size() ? experts_[(size_t) card].get() : nullptr;
    }
    std::vector<core::ExpertTier*> all_tiers() const {
        std::vector<core::ExpertTier*> out;
        for (const auto& t : tiers_)
            if (t) out.push_back(t.get());
        return out;
    }
    /// A prompt's staging of the experts off `card`: the experts a layer's buffer holds (0: every expert is on the card).
    int stage_experts(int card = 0) const { return (size_t) card < stage_experts_.size() ? stage_experts_[(size_t) card] : 0; }
    int tier_max_rows() const { return tier_max_rows_; }
    uint64_t stage_slot(int card = 0) const { return (size_t) card < stage_slots_.size() ? stage_slots_[(size_t) card] : 0; }
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the cards' projection and head bytes (the load log's figure)
    uint64_t embedding_bytes() const { return (uint64_t) pack_.geo.n_vocab * pack_.geo.n_embd * 2; }
    bool embedding_in_ram() const { return embd_host_ != nullptr; }
    /// True iff some routed expert on any card is off VRAM.
    bool experts_off() const;
    int window_rows() const;
    core::SharedKvPool& kv_pool(int card = 0) { return *kv_pools_[(size_t) card]; }
    cudaStream_t clear_stream(int card = 0) const { return clear_streams_[(size_t) card]; }
    void set_least(uint64_t bytes) { least_ = bytes; }
    uint64_t pool_spare(int card = 0) const { return (size_t) card < pool_spares_.size() ? pool_spares_[(size_t) card] : 0; }
    std::mutex& kv_back_mu() const { return kv_back_mu_; }
    /// The device memory the pool may take now (false with `err` on a CUDA query failure).
    bool pool_room(uint64_t& room, std::string& err, int card = 0) const;
    uint64_t elastic_room_bytes() const { return elastic_room_bytes_; }
    int64_t elastic_room_tokens() const { return elastic_room_tokens_; }
    /// The full layers' bytes of one position (card < 0: all layers; else layers on `card`).
    uint64_t position_bytes(int card = -1) const;

private:
    bool mxfp8_experts_ = false;
    bool lend_room(uint64_t bytes, std::string& err);
    void refill();
    mutable PromptPath* prompt_ = nullptr;
    bool parked_ = false;
    bool vis_lent_ = false;
    uint64_t card_spare_ = 0;   ///< the free VRAM the plan keeps beside the caches
    uint64_t vision_room_ = 0;  ///< extra picture region beyond the prompt path's buffers, subtracted from runtime free
    mutable std::mutex kv_back_mu_;
    ExpertRoom expert_room(int l0, int l1) const;
    bool open_tier_card(int card, const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err);
    std::vector<std::unique_ptr<core::ExpertTier>> tiers_;
    int64_t kv_floor_ = 0;
    std::vector<std::unique_ptr<core::SharedKvPool>> kv_pools_;
    std::vector<cudaStream_t> clear_streams_;
    uint64_t least_ = 0, elastic_room_bytes_ = 0;
    int64_t elastic_room_tokens_ = 0;
    std::vector<uint64_t> pool_spares_, floor_extras_;
    std::vector<core::KvFloorShape> floor_shapes_;
    uint64_t pool_room(int card = 0) const;
    std::vector<std::unique_ptr<TierExperts>> experts_;
    std::vector<float*> tier_rows_;
    std::vector<int> stage_experts_;
    int tier_max_rows_ = kRows;
    std::vector<uint64_t> stage_slots_;
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
             bool per_row = false, bool nvfp4 = false);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    CardCut cut_;
    std::vector<uint8_t> peer_ok_;
    std::vector<LayerWeights> layers_;
    std::vector<std::pair<int, void*>> dev_;   ///< (device, ptr) freed with the model
    uint16_t* embd_host_ = nullptr;            ///< pinned, mapped, portable
    uint16_t* embd_dev_ = nullptr;
    Mat head_;
    float* output_norm_ = nullptr;
    std::vector<float*> ones_;
    std::vector<RopeTab> rope_swa_, rope_full_;
    int64_t n_ff_pad_ = 0;
    bool mlp_nvfp4_ = false;
    uint64_t weight_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    int device_ = 0, load_dev_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
    std::unique_ptr<DrafterWeights> drafter_;
    mutable ImageEncoder vis_;   // [vision]
};

std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err);

uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv, int l0 = 0, int l1 = -1, bool is_head = true);
constexpr uint64_t kSessionGraphs = 48ull << 20;
uint64_t shared_bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, int sessions);
bool pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap,
                int l0 = 0, int l1 = -1);
uint64_t attach_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool drafter, int sessions);
uint64_t pool_fixed_bytes(const Geometry& g, bool drafter);
core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, bool drafter, int64_t context, int sessions, uint64_t gran,
                                  int l0 = 0, int l1 = -1, bool is_head = true);
void mlp_workspace(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, size_t& partial, size_t& tickets);

}  // namespace basalt::models::gemma4

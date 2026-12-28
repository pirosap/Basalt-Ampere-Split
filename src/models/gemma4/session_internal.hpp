// src/models/gemma4/session_internal.hpp - one conversation of Gemma 4: its caches (per card in --gpu-mode split) and
// the forward of a decode window, replayed from per-card CUDA graphs chained via hardware events and P2P/mapped hand-off.
#pragma once

#include "basalt/core/cell_copy.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/model.hpp"
#include "models/gemma4/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::gemma4 {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

struct Shared;

/// Shared multi-GPU split scratch for cards 1..N-1 (card 0 uses the parent Shared) plus non-P2P mapped hand-off.
struct SplitShared {
    std::vector<std::unique_ptr<Shared>> later;   ///< [card]; [0] unused, [c>=1] scratch + prompt path on card c
    std::vector<float*> handoff_x;                ///< [card]; mapped host [R][E] fp32 used when peer_access(c) is false
    void* handoff_host = nullptr;

    ~SplitShared();
    bool init(const Gemma4Model& m, int rows, std::string& err);
};

struct Shared {
    int dev = 0;
    int R = kRows;
    float *x = nullptr, *tmp = nullptr, *mlp = nullptr, *xr = nullptr, *xn = nullptr;   // [R][E]
    float *q = nullptr, *k = nullptr, *v = nullptr, *qp = nullptr;                      // [R][qmax] / [R][kmax]
    float *g = nullptr, *u = nullptr;                                                   // [R][n_ff_pad]
    void* act = nullptr;                                                                // wgemm activations
    wg::Workspace ws;
    float *rlog = nullptr, *rw = nullptr;
    int32_t* ids = nullptr;
    void* xq = nullptr;                                                                 // q8_1 of the experts' input
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* ex_rows = nullptr;                                                           // [R * k][E]
    float* attn_scr = nullptr;
    float* blog = nullptr;                                                              // a batch's logits [R][V] (head card)
    int32_t* io = nullptr;                                                              // tokens [R], positions [R]
    model::BatchShared batch;
    PromptPath prompt;
    std::unique_ptr<Shared> side;
    std::unique_ptr<SplitShared> split;
    const Gemma4Model* owner = nullptr;
    std::vector<void*> bufs;
    // session.cpp
    ~Shared();
    bool init(const Gemma4Model& m, int rows, bool main, std::string& err, int card = 0);
    template <class F>
    void g_alloc(F& f, int64_t R, int64_t FF) {
        g = f(R * FF), u = f(R * FF);
    }
};

struct Drafts {
    float *in = nullptr, *hs = nullptr, *q = nullptr, *qp = nullptr, *att = nullptr, *tmp = nullptr, *xn = nullptr;
    float *gt = nullptr, *up = nullptr, *h = nullptr, *mlp = nullptr, *logits = nullptr, *lp = nullptr, *lp_scr = nullptr;
    float* attn_scr = nullptr;
    void* act = nullptr;
    int32_t* io = nullptr;
    int32_t* io_h = nullptr;
    float* lp_h = nullptr;
    std::map<int, core::CapturedGraph> graphs;
    std::set<int> direct;
    std::set<int> nocapture;        // draft counts whose graph found no device memory: they run direct
    int pending = 0;
};

class Session final : public model::BatchSession {
public:
    explicit Session(Gemma4Model& m) : m_(m), g_(m.geo()) {}
    ~Session() override;
    bool init(std::string& err);
    model::Result decode_window(const model::DecodeRequest& r) override;
    int batch_rows() const override { return sh_->R; }

protected:
    const char* batch_name() const override { return "gemma4"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        return draw(v.reqs[i], 0, v.head[i], err, v.stream);
    }

public:
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    void images_done() override { m_.encoder().release(); }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                     const model::PrefillCallbacks&) override;
    model::Result set_logit_bias(const float* bias) override;
    bool slot_logit_bias() const override { return true; }
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    model::Result set_low_memory(bool, int64_t&) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;

    int max_window() const override { return m_.drafter() ? std::clamp(m_.flags().spec, 1, kRows) : 1; }
    int max_verify_window() const override { return kRows; }
    bool copy_drafts() const override { return max_window() > 1; }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;

    size_t ring_bytes(int l) const { return (size_t) caches_[(size_t) l].cap * cell_bytes(l); }
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    int64_t checkpoint_lag_rows() const override { return kChunk; }
    model::Result running_restored(int64_t pos, const uint8_t*) override;

    int cell_format() const { return m_.kv_type() == KvType::F4 ? 5 : m_.kv_type() == KvType::F8 ? 1 : 3; }   // 3: fp16, 1: E4M3, 5: NVFP4
    size_t cell_bytes(int l) const;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    uint64_t kv_room_wanted(int64_t positions) override;
    void kv_room_take() override;
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    int prefill_window_rows() const override { return cards_.empty() || cards_[0].pooled.empty() ? 0 : kChunk; }
    int prefill_beside_rows() const override {
        return (m_.experts_off() || m_.cut().split()) ? std::numeric_limits<int>::max() : 1;
    }
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    size_t cells_bytes_layer(int l) const { return (g_.shape(l).one ? 1 : 2) * (size_t) m_.context() * cell_bytes(l); }
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;

private:
    bool cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const;
    struct CardState {
        int dev = 0;
        cudaStream_t stream = nullptr;
        cudaStream_t moe_stream = nullptr;
        cudaEvent_t fork_ev = nullptr;
        cudaEvent_t join_ev = nullptr;
        cudaEvent_t done_ev = nullptr;
        cudaEvent_t stage_ev[kStage] = {};
        core::PooledKv pooled;
    };
    static model::Result stale() {
        return {model::Status::Error, "gemma4: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    Shared& card_shared(int card) const {
        return card == 0 ? *x_ : *sh_->split->later[(size_t) card];
    }
    bool sync_all_cards() const;
    void* alloc(size_t bytes, bool& ok);
    static int64_t full_keys_of(int64_t last);
    int64_t stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool launch_split_window(int rows, int head, int64_t keys, float* logits, float* tap, uint64_t key, std::string& err);
    bool check(std::string& err);
    KvSegs kv_segs(int l) const;
    void attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st);
    void product(Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, cudaStream_t st);
    void body(int rows, int head, int64_t full_keys, float* logits, float* tap);
    void body_card(int card, int rows, int head, int64_t full_keys, float* logits, float* tap);
    void dproduct(const Mat& m, const float* x, int64_t ld_x, float* y, bool row_scales = false);
    void draft_chain(int n);
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);

    Gemma4Model& m_;
    const Geometry& g_;
    std::vector<CardState> cards_;           // [card]
    cudaStream_t stream_ = nullptr;          // alias of cards_[m_.head_card()].stream
    std::vector<void*> bufs_;                // allocations on m_.head_device()
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;              // [layer]
    std::shared_ptr<Shared> sh_;
    Shared* x_ = nullptr;                    // card 0 scratch (sh_, or sh_->side on single GPU)
    std::map<uint64_t, core::CapturedGraph> graphs_;                 // single-card window graphs
    std::map<uint64_t, std::vector<core::CapturedGraph>> split_graphs_;   // multi-card per-card graphs
    std::set<uint64_t> direct_;
    std::set<uint64_t> nocapture_;
    bool no_graph_noted_ = false;
    void note_no_graph() {
        if (!std::exchange(no_graph_noted_, true))
            basalt::log::warn("basalt gemma4", "no device memory for a window's graph: such windows run without one, a little slower");
    }
    const model::BatchView* view_ = nullptr;
    float* logits_ = nullptr;                // on m_.head_device()
    float* lp_ = nullptr;                    // on m_.head_device()
    float* tap_ = nullptr;                   // on m_.head_device()
    int64_t win_pos_ = 0;
    int win_rows_ = 0;
    Drafts ds_;                              // on m_.head_device()
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    int64_t cells_valid_ = 0;                // completed contiguous cells; history alone does not establish them
    std::vector<std::pair<Session*, int64_t>> batch_cells_;
    bool stale_ = false;
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
};

}  // namespace basalt::models::gemma4

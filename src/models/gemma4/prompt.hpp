// src/models/gemma4/prompt.hpp - the prompt path of Gemma 4: a read of more rows than a decode window runs in chunks of up
// to kChunk rows, each one forward over chunk-wide row buffers. In --gpu-mode split, each card owns a PromptPath covering
// its contiguous layer slice [l0_, l1_).
#pragma once

#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

class Gemma4Model;
struct Geometry;

/// The prompt path's buffers on one card, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const Gemma4Model& m, std::string& err, int card = 0);
    /// [vision] The buffers go back to the driver while a request's pictures are read (card 0).
    void park();
    bool unpark(std::string& err);
    /// Before a call's chunks (or picture), with experts: prepares this card's expert tables (and staging if any off-card).
    bool begin(cudaStream_t st, std::string& err);
    void end();
    /// The device bytes init takes for a model of geometry `g` (without on-demand full-layer FP16 derive buffers).
    static uint64_t bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8);
    /// Card 0 entry: embeds tokens and runs this card's layers [l0_, l1_).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// Later card entry (card > 0): stages positions and runs this card's layers [l0_, l1_) on rows already copied into x_rows().
    void forward_card(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// Device residual buffer [kChunk][n_embd] fp32 for cross-card hand-off in split mode.
    float* x_rows() const { return x_; }
    /// The stream a chunk read beside decode windows runs on (the lowest priority: decode windows take the card first).
    cudaStream_t beside_stream() const { return beside_; }
    /// Card 0 picture entry: copies embeddings into x_ and runs this card's layers [l0_, l1_).
    void picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st);

private:
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    void layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    struct Carve;
    void layout(Carve& c, const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8);
    void issue(int local_l, cudaStream_t st);
    void check_staging(cudaError_t status, const char* operation, cudaStream_t st);

    const Gemma4Model* m_ = nullptr;
    int card_ = 0, dev_ = 0, l0_ = 0, l1_ = 0;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr, *xn_ = nullptr;   // [C][E]
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qp_ = nullptr, *att_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr;                                       // [C][n_ff_pad]
    void* act_ = nullptr;                                                     // FP8 activations
    void* a4m_ = nullptr;                                                     // an NVFP4 MLP's FP4 activations
    float* gsm_ = nullptr;                                                    // and their token scales [C]
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr;
    int32_t *tile_off_ = nullptr, *blk_off_ = nullptr;
    void* sort_scr_ = nullptr;
    void *a4x_ = nullptr, *a4h_ = nullptr;
    float *gsx_ = nullptr, *gsh_ = nullptr;
    void *mxx_ = nullptr, *mxh_ = nullptr;
    uint16_t* h16_ = nullptr;
    int32_t* mx_blk_ = nullptr;
    float* h_ = nullptr;
    float* ex_ = nullptr;
    void *k16_ = nullptr, *v16_ = nullptr;   // a full layer's keys (and an E4M3 cache's values) as fp16, [context][n_kv][hd]
    void* planes_ = nullptr;
    size_t plane_bytes_ = 0;
    unsigned long long* tabs_ = nullptr;     // [n_layers][n_expert]
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;   // indexed by local layer [0, l1_ - l0_)
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    bool began_ = false;
    bool lent_ = false;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {};
    cudaEvent_t pace_[2] = {};
    cudaStream_t beside_ = nullptr;
    cudaStream_t moe_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
};

}  // namespace basalt::models::gemma4

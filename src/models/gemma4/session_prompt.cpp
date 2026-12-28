// src/models/gemma4/session_prompt.cpp - a Gemma 4 session's prompt (single-card and multi-GPU split) and vision input.
#include "models/gemma4/session_internal.hpp"

#include <stdexcept>

namespace basalt::models::gemma4 {
namespace {

void pcheck(cudaError_t e, const char* op) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}

}  // namespace

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (r.pos < 0 || r.pos > cells_valid_ || r.n_tokens < 0)
        return {model::Status::Error, "gemma4: the prompt starts past valid cells"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "gemma4: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    cells_valid_ = r.pos;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;
    std::string err;
    const int nc = m_.cut().cards();
    const bool split = m_.cut().split();
    const cudaStream_t ps0 = (!split && r.beside) ? sh_->prompt.beside_stream() : cards_[0].stream;
    if (!split && r.beside && cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "gemma4: the session stream failed"};
    int windows = 0, t0 = 0;
    for (; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        if (n > kRows) {
            std::vector<PromptPath*> active;
            struct EndAll {
                std::vector<PromptPath*>& v;
                ~EndAll() {
                    for (PromptPath* p : v) p->end();
                }
            } guard{active};
            for (int c = 0; c < nc; ++c) {
                PromptPath& pp = card_shared(c).prompt;
                const cudaStream_t st = c == 0 ? ps0 : cards_[(size_t) c].stream;
                if (!pp.begin(st, err)) return {model::Status::Error, "gemma4: " + err};
                active.push_back(&pp);
            }
            try {
                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps0, !split && r.beside);
                if (split) {
                    const size_t x_bytes = (size_t) n * (size_t) g_.n_embd * sizeof(float);
                    for (int c = 1; c < nc; ++c) {
                        const int prev_dev = cards_[(size_t) c - 1].dev;
                        const int cur_dev = cards_[(size_t) c].dev;
                        const cudaStream_t prev_st = (c - 1 == 0) ? ps0 : cards_[(size_t) c - 1].stream;
                        const cudaStream_t cur_st = cards_[(size_t) c].stream;
                        {
                            const core::OnDevice on_prev(prev_dev);
                            pcheck(cudaEventRecord(cards_[(size_t) c - 1].done_ev, prev_st), "cudaEventRecord");
                        }
                        const core::OnDevice on_cur(cur_dev);
                        pcheck(cudaStreamWaitEvent(cur_st, cards_[(size_t) c - 1].done_ev, 0), "cudaStreamWaitEvent");
                        PromptPath& src_p = card_shared(c - 1).prompt;
                        PromptPath& dst_p = card_shared(c).prompt;
                        if (cur_dev == prev_dev) {
                            pcheck(cudaMemcpyAsync(dst_p.x_rows(), src_p.x_rows(), x_bytes, cudaMemcpyDeviceToDevice, cur_st),
                                   "cudaMemcpyAsync");
                        } else {
                            pcheck(cudaMemcpyPeerAsync(dst_p.x_rows(), cur_dev, src_p.x_rows(), prev_dev, x_bytes, cur_st),
                                   "cudaMemcpyPeerAsync");
                        }
                        dst_p.forward_card(n, at, false, caches_, cur_st, false);
                    }
                }
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("gemma4: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "gemma4: " + err};
            {
                const cudaStream_t last_st = split ? cards_.back().stream : ps0;
                const core::OnDevice on_last(split ? cards_.back().dev : cards_[0].dev);
                if (cudaStreamSynchronize(last_st) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            }
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_rows_ = 0;
            head_rows_ = 0;
        } else if (!split && r.beside) {
            if (!sh_->side) return {model::Status::Error, "gemma4: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_, tap_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
        } else {
            if (prompt_active) {
                sh_->prompt.end();
                prompt_active = false;
            }
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "gemma4: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            if (!sync_all_cards()) return {model::Status::Error, "gemma4: the prompt failed"};
            cells_valid_ = r.pos + t0;
            r.progress(t0);
        }
    }
    if (!sync_all_cards()) return {model::Status::Error, "gemma4: the prompt failed"};
    cells_valid_ = r.pos + t0;
    stale_ = false;
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    const core::OnDevice on(m_.device());
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "gemma4: started without --vision"};
    std::string err;
    int w = 0, h = 0;
    if (!enc.encode(data, bytes, rows, n_rows, w, h, err)) return {model::Status::Error, "gemma4: " + err};
    grid = {};
    grid.w = w;
    grid.h = h;
    return {};
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "gemma4: the picture starts past valid cells"};
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1 || n_rows > kChunk) return {model::Status::Error, "gemma4: a picture of more rows than a prompt chunk"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "gemma4: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    cells_valid_ = pos;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;
    std::string berr;
    const int nc = m_.cut().cards();
    const bool split = m_.cut().split();
    std::vector<PromptPath*> active;
    struct EndAll {
        std::vector<PromptPath*>& v;
        ~EndAll() {
            for (PromptPath* p : v) p->end();
        }
    } guard{active};
    for (int c = 0; c < nc; ++c) {
        PromptPath& pp = card_shared(c).prompt;
        if (!pp.begin(cards_[(size_t) c].stream, berr)) return {model::Status::Error, "gemma4: " + berr};
        active.push_back(&pp);
    }
    try {
        sh_->prompt.picture(rows, n_rows, pos, caches_, cards_[0].stream);
        if (split) {
            const size_t x_bytes = (size_t) n_rows * (size_t) g_.n_embd * sizeof(float);
            for (int c = 1; c < nc; ++c) {
                const int prev_dev = cards_[(size_t) c - 1].dev;
                const int cur_dev = cards_[(size_t) c].dev;
                {
                    const core::OnDevice on_prev(prev_dev);
                    pcheck(cudaEventRecord(cards_[(size_t) c - 1].done_ev, cards_[(size_t) c - 1].stream), "cudaEventRecord");
                }
                const core::OnDevice on_cur(cur_dev);
                pcheck(cudaStreamWaitEvent(cards_[(size_t) c].stream, cards_[(size_t) c - 1].done_ev, 0), "cudaStreamWaitEvent");
                PromptPath& src_p = card_shared(c - 1).prompt;
                PromptPath& dst_p = card_shared(c).prompt;
                if (cur_dev == prev_dev) {
                    pcheck(cudaMemcpyAsync(dst_p.x_rows(), src_p.x_rows(), x_bytes, cudaMemcpyDeviceToDevice, cards_[(size_t) c].stream),
                           "cudaMemcpyAsync");
                } else {
                    pcheck(cudaMemcpyPeerAsync(dst_p.x_rows(), cur_dev, src_p.x_rows(), prev_dev, x_bytes, cards_[(size_t) c].stream),
                           "cudaMemcpyPeerAsync");
                }
                dst_p.forward_card(n_rows, pos, true, caches_, cards_[(size_t) c].stream, false);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the picture: ") + e.what()};
    }
    std::string err;
    if (!check(err)) return {model::Status::Error, "gemma4: " + err};
    hist_.insert(hist_.end(), (size_t) n_rows, g_.image_token);
    win_rows_ = 0;
    head_rows_ = 0;
    if (!sync_all_cards()) return {model::Status::Error, "gemma4: the picture failed"};
    cells_valid_ = pos + n_rows;
    stale_ = false;
    return {};
}

}  // namespace basalt::models::gemma4

// src/models/gemma4/session_forward.cpp - a Gemma 4 session's forward: staging, single-card and multi-GPU split
// per-card CUDA graphs chained via hardware events and P2P/mapped hand-off, drafter chain (local on head card), and draw.
#include "models/gemma4/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/device_take.hpp"

namespace basalt::models::gemma4 {

void* Session::alloc(size_t bytes, bool& ok) {
    const core::OnDevice on(m_.head_device());
    return core::device_take(bufs_, bytes, ok);
}

int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    const int nc = m_.cut().cards();
    for (int c = 0; c < nc; ++c) {
        const core::OnDevice on(cards_[(size_t) c].dev);
        core::window_sync::host_sync(cards_[(size_t) c].stage_ev[slot]);
    }
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    for (int c = 0; c < nc; ++c) {
        CardState& cs = cards_[(size_t) c];
        const core::OnDevice on(cs.dev);
        Shared& sc = card_shared(c);
        cudaMemcpyAsync(sc.io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, cs.stream);
        cudaEventRecord(cs.stage_ev[slot], cs.stream);
    }
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    const int nc = m_.cut().cards();
    for (int c = 0; c < nc; ++c) {
        if (TierExperts* ex = m_.experts(c); ex && !ex->begin_window(cards_[(size_t) c].stream, err)) return false;
    }
    const bool ok = launch_window(tokens, rows, pos0, head, err);
    for (int c = 0; c < nc; ++c) {
        if (TierExperts* ex = m_.experts(c)) {
            ex->issue_copies();
            ex->end_window(rows, cards_[(size_t) c].stream);
        }
    }
    if (!ok) return false;
    for (int c = 0; c < nc; ++c)
        if (TierExperts* ex = m_.experts(c); ex && ex->failed(err)) return false;
    return true;
}

bool Session::launch_split_window(int rows, int head, int64_t keys, float* logits, float* tap, uint64_t key, std::string& err) {
    const int nc = m_.cut().cards();
    auto it = split_graphs_.find(key);
    if (it != split_graphs_.end()) {
        auto& gs = it->second;
        for (int c = 0; c < nc; ++c) {
            const core::OnDevice on(cards_[(size_t) c].dev);
            if (c > 0 && cudaStreamWaitEvent(cards_[(size_t) c].stream, cards_[(size_t) c - 1].done_ev, 0) != cudaSuccess) {
                err = std::string("split wait: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (!gs[(size_t) c].launch(cards_[(size_t) c].stream, err)) return false;
            if (c + 1 < nc && cudaEventRecord(cards_[(size_t) c].done_ev, cards_[(size_t) c].stream) != cudaSuccess) {
                err = std::string("split record: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        return check(err);
    }

    if (direct_.insert(key).second) {   // first window of a shape runs direct
        for (int c = 0; c < nc; ++c) {
            const core::OnDevice on(cards_[(size_t) c].dev);
            if (c > 0 && cudaStreamWaitEvent(cards_[(size_t) c].stream, cards_[(size_t) c - 1].done_ev, 0) != cudaSuccess) {
                err = std::string("split wait: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            body_card(c, rows, head, keys, logits, tap);
            if (c + 1 < nc && cudaEventRecord(cards_[(size_t) c].done_ev, cards_[(size_t) c].stream) != cudaSuccess) {
                err = std::string("split record: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        return check(err);
    }

    // Capture one CUDA graph per card, then submit the chained hardware-event pipeline.
    std::vector<core::CapturedGraph> fresh((size_t) nc);
    for (int c = 0; c < nc; ++c) {
        const core::OnDevice on(cards_[(size_t) c].dev);
        const cudaStream_t st = cards_[(size_t) c].stream;
        if (!fresh[(size_t) c].begin(st, err)) return false;
        body_card(c, rows, head, keys, logits, tap);
        if (!fresh[(size_t) c].end(st, err)) return false;
    }
    for (int c = 0; c < nc; ++c) {
        const core::OnDevice on(cards_[(size_t) c].dev);
        if (c > 0 && cudaStreamWaitEvent(cards_[(size_t) c].stream, cards_[(size_t) c - 1].done_ev, 0) != cudaSuccess) {
            err = std::string("split wait: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!fresh[(size_t) c].launch(cards_[(size_t) c].stream, err)) return false;
        if (c + 1 < nc && cudaEventRecord(cards_[(size_t) c].done_ev, cards_[(size_t) c].stream) != cudaSuccess) {
            err = std::string("split record: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    split_graphs_.emplace(key, std::move(fresh));
    return check(err);
}

bool Session::launch_window(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    const int64_t keys = stage(tokens, rows, pos0, nullptr);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_layers;
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) return launch_split_window(rows, head, keys, logits_, tap_, key, err);
    const core::OnDevice on(m_.device());
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second || nocapture_.count(key) != 0) {
        body(rows, head, keys, logits_, tap_);
        return check(err);
    }
    core::CapturedGraph gr;
    const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { body(rows, head, keys, logits_, tap_); },
                                                         [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
    if (ran == core::CaptureRun::Failed) return false;
    if (ran == core::CaptureRun::Captured) graphs_.emplace(key, std::move(gr));
    else nocapture_.insert(key), note_no_graph();
    return check(err);
}

bool Session::check(std::string& err) {
    for (const CardState& cs : cards_) {
        const core::OnDevice on(cs.dev);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("CUDA") + std::to_string(cs.dev) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.kv.at.n > 0) {
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, st);
    }
}

void Session::product(Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, cudaStream_t st) {
    wg::Call c;
    c.fmt = m.fmt;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, x.act, rows, x.ws, st);
}

void Session::body_card(int card, int rows, int head, int64_t full_keys, float* logits, float* tap) {
    Shared& x = card_shared(card);
    const CardState& cs = cards_[(size_t) card];
    const cudaStream_t st = cs.stream;
    const cudaStream_t mst = cs.moe_stream;
    const int E = g_.n_embd;
    const int64_t F = m_.n_ff_pad();
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    const int l0 = m_.cut().begin(card), l1 = m_.cut().end(card);
    const bool first = (card == 0), last = (card == m_.head_card());
    bk::PdlScope pdl(true, true);

    if (first) {
        embed_rows(m_.embedding(), tok, rows, E, g_.embed_scale, x.x, st);
    } else if (!m_.peer_access(card)) {
        bk::copy_from_mapped(x.x, sh_->split->handoff_x[(size_t) card], (int64_t) rows * E, st);
    }
    wg::norm_pack(x.x, m_.layer(l0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);

    for (int l = l0; l < l1; ++l) {
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        {
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = E;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, x.q, qd};
            c.m[1] = {w.k.w, w.k.rows, w.k.scale, x.k, kd};
            c.n = 2;
            if (!s.one) {
                c.m[2] = {w.v.w, w.v.rows, w.v.scale, x.v, kd};
                c.n = 3;
            }
            wg::gemm(c, x.act, rows, x.ws, st);
        }
        Prep p;
        p.q = x.q, p.k = x.k, p.v = x.v, p.ldq = qd, p.ldk = kd, p.ldv = kd;
        p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.kv_type();
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        attn_prep(p, rows, st);
        Attn a;
        a.q = x.qp, a.pos = pos, a.k_norm = w.k_norm, a.rope = w.rope, a.sh = s, a.kv_type = m_.kv_type();
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        attn_rows(a, qd, rows, st);
        product(x, w.o, x.tmp, E, rows, st);
        add_norm(x.x, x.tmp, w.post_attn, g_.rms_eps, rows, E, st);
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
        if (g_.moe()) {
            cudaEventRecord(cs.fork_ev, st);
            cudaStreamWaitEvent(mst, cs.fork_ev, 0);
            moe_inputs(x.x, w.pre_ffw2, g_.rms_eps, rows, E, x.xr, x.xq, mst);
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = 1.f, ra.gate = bk::RouterGate::Softmax;
            bk::router(x.xr, w.router, nullptr, rows, ra, x.rlog, x.ids, x.rw, mst);
            TierExperts& ex = *m_.experts(card);
            const bool off = ex.off_card();
            if (off) ex.ring(l, rows, x.xr, w.pre_ffw2, x.ids, mst);
            bk::moe_plan(x.ids, rows, g_.n_used, g_.n_expert, ex.tab(l), x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, mst);
            bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            L.gelu = true;
            const int pairs = rows * g_.n_used;
            bk::native_expert_grouped(L, x.ex_ptr, x.ex_start, x.ex_ng, x.ex_dst, x.ex_tok, std::min(pairs, g_.n_expert), pairs,
                                      x.xq, x.ex_scr, x.ex_rows, mst);
            if (off) ex.merge(l, rows, x.ids, x.ex_rows, mst);
            cudaEventRecord(cs.join_ev, mst);
            fe.experts = x.ex_rows, fe.weights = x.rw, fe.k = g_.n_used, fe.n1 = w.post_ffw1, fe.n2 = w.post_ffw2;
        }
        wg::norm_pack(x.x, w.ffn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);
        {
            wg::Call c;
            c.fmt = w.gate.fmt;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, x.g, F};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, x.u, F};
            c.n = 2;
            wg::gemm(c, x.act, rows, x.ws, st);
        }
        gelu_pack(x.g, x.u, rows, g_.n_ff, F, F, x.act, st);
        product(x, w.down, x.mlp, E, rows, st);
        if (g_.moe()) cudaStreamWaitEvent(st, cs.join_ev, 0);
        if (l + 1 < l1) {
            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
        } else if (last) {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);
    }

    if (!last) {
        if (m_.peer_access(card + 1)) {
            Shared& next_x = card_shared(card + 1);
            cudaMemcpyAsync(next_x.x, x.x, (size_t) rows * (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, st);
        } else {
            bk::copy_from_mapped(sh_->split->handoff_x[(size_t) card + 1], x.x, (int64_t) rows * E, st);
        }
        return;
    }

    if (tap) cudaMemcpyAsync(tap, x.xn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, st);
    {
        const Mat& hm = m_.head();
        wg::Call c;
        c.fmt = wg::Format::F8;
        c.K = hm.K;
        c.m[0] = {hm.w, hm.rows, nullptr, logits, (int64_t) g_.n_vocab};
        c.m[0].row_scales = hm.scale;
        c.n = 1;
        wg::gemm(c, x.act, head, x.ws, st);
    }
    softcap(logits, (int64_t) head * g_.n_vocab, g_.softcap, st);
}

void Session::body(int rows, int head, int64_t full_keys, float* logits, float* tap) {
    body_card(0, rows, head, full_keys, logits, tap);
}

void Session::dproduct(const Mat& m, const float* x, int64_t ld_x, float* y, bool row_scales) {
    Shared& hsh = card_shared(m_.head_card());
    wg::pack(x, ld_x, m.K, 1, ds_.act, stream_);
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, row_scales ? nullptr : m.scale, y, m.rows};
    if (row_scales) c.m[0].row_scales = m.scale;
    c.n = 1;
    wg::gemm(c, ds_.act, 1, hsh.ws, stream_);
}

void Session::draft_chain(int n) {
    Shared& hsh = card_shared(m_.head_card());
    const DrafterWeights& dw = *m_.drafter();
    const int E = g_.n_embd, DE = dw.n_embd;
    const int32_t* pos = ds_.io;
    const int32_t* seen = ds_.io + 1;
    bk::PdlScope pdl(true, true);
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        embed_rows(m_.embedding(), ds_.io + 2 + j, 1, E, g_.embed_scale, ds_.in, stream_);
        dproduct(dw.pre, ds_.in, 2 * E, ds_.hs);
        for (const DrafterLayer& w : dw.layers) {
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            wg::norm_pack(ds_.hs, w.attn_norm, g_.rms_eps, DE, 1, ds_.act, nullptr, stream_);
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = DE;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, ds_.q, qd};
            c.n = 1;
            wg::gemm(c, ds_.act, 1, hsh.ws, stream_);
            Prep p;
            p.q = ds_.q, p.ldq = qd, p.pos = pos, p.q_norm = w.q_norm, p.rope = w.rope, p.eps = g_.rms_eps;
            p.sh = w.sh, p.kv_type = m_.kv_type(), p.q_out = ds_.qp, p.q_only = true;
            p.kv.c[0] = caches_[(size_t) w.source];
            attn_prep(p, 1, stream_);
            Attn a;
            a.q = ds_.qp, a.pos = seen, a.k_norm = m_.layer(w.source).k_norm, a.rope = w.rope, a.sh = w.sh;
            a.kv_type = m_.kv_type(), a.kv = p.kv, a.max_keys = w.sh.window > 0 ? w.sh.window : m_.context();
            a.scratch = ds_.attn_scr, a.out = ds_.att;
            attn_decode(a, 1, stream_);
            dproduct(w.o, ds_.att, qd, ds_.tmp);
            add_norm(ds_.hs, ds_.tmp, w.post_attn, g_.rms_eps, 1, DE, stream_);
            wg::norm_pack(ds_.hs, w.ffn_norm, g_.rms_eps, DE, 1, ds_.act, nullptr, stream_);
            wg::Call gu;
            gu.fmt = wg::Format::F8;
            gu.K = DE;
            gu.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, ds_.gt, dw.n_ff_pad};
            gu.m[1] = {w.up.w, w.up.rows, w.up.scale, ds_.up, dw.n_ff_pad};
            gu.n = 2;
            wg::gemm(gu, ds_.act, 1, hsh.ws, stream_);
            gelu_mul(ds_.gt, ds_.up, 1, (int) dw.n_ff_pad, dw.n_ff_pad, dw.n_ff_pad, ds_.h, stream_);
            dproduct(w.down, ds_.h, dw.n_ff_pad, ds_.mlp);
            FfnEnd fe;
            fe.x = ds_.hs, fe.mlp = ds_.mlp, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = g_.rms_eps;
            ffn_end(fe, 1, DE, stream_);
        }
        bk::rms_norm_rows(ds_.hs, dw.out_norm, 1, DE, g_.rms_eps, ds_.xn, stream_);
        dproduct(dw.head, ds_.xn, DE, ds_.logits, true);
        dproduct(dw.post, ds_.xn, DE, ds_.in + E);
        bk::sample_tokens(ds_.logits, 1, g_.n_vocab, nullptr, 0, greedy, ds_.io + 3 + j, stream_);
        bk::row_logprobs(ds_.logits, 1, g_.n_vocab, ds_.io + 3 + j, 0, ds_.lp + (size_t) j * bk::kLogprobStride, ds_.lp_scr, stream_);
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    const core::OnDevice on(m_.head_device());
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::gemma4

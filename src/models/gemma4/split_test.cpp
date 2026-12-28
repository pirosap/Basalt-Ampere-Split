// CPU unit test for Gemma 4 multi-GPU layer split planning (split.hpp / split.cpp).
#include "models/gemma4/split.hpp"

#include <cstdio>
#include <cstdlib>

using namespace basalt;
using namespace basalt::models::gemma4;

namespace {

int failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

// Synthetic Gemma 4 26B-A4B NVFP4 pack matching real sizes from Gemma-4-26B-A4B-it-NVFP4-F8.basalt.
Pack make_gemma4_26b_pack() {
    Pack p;
    Geometry& g = p.geo;
    g.n_layers = 30;
    g.n_embd = 2816;
    g.n_vocab = 262144;
    g.n_ff = 2112;
    g.n_head = 16;
    g.n_kv_swa = 8;
    g.n_kv_full = 2;
    g.hd_swa = 256;
    g.hd_full = 512;
    g.window = 1024;
    g.k_eq_v = true;
    g.n_expert = 128;
    g.n_used = 8;
    g.n_ff_exp = 704;
    g.context_length = 262144;
    g.swa.assign(30, true);
    for (int l : {5, 11, 17, 23, 29}) g.swa[(size_t) l] = false;
    g.drafter.present = true;
    g.drafter.n_layers = 4;
    g.drafter.n_embd = 1024;
    g.drafter.n_ff = 8192;
    g.drafter.n_head = 16;
    g.drafter.draft_tokens = 6;
    g.drafter.swa = {true, true, true, false};

    auto add_t = [&](const std::string& name, uint64_t bytes) {
        TensorRef t;
        t.name = name;
        t.bytes = bytes;
        p.tensors[name] = t;
    };
    add_t("token_embd.weight", 1408ull << 20);
    add_t("output.weight", 704ull << 20);
    add_t("output.scale", 1ull << 20);
    add_t("output_norm.weight", 11264);
    add_t("assistant.head.weight", 401ull << 20);
    for (int l = 0; l < 30; ++l) {
        add_t("blk." + std::to_string(l) + ".proj", 54ull << 20);
        ExpertLayer el;
        el.gu_type = 40;
        el.d_type = 40;
        el.blob_bytes = 3345408;   // ~3.19 MiB * 128 = ~408.4 MiB / layer
        p.experts.push_back(el);
    }
    return p;
}

model::GpuCards make_two_90hx(uint64_t free_each) {
    model::GpuCards c;
    c.mode = program::GpuMode::Split;
    for (int i = 0; i < 2; ++i) {
        model::GpuCards::Card cd;
        cd.device = i;
        cd.index = i;
        cd.label = "GPU " + std::to_string(i) + " (CMP 90HX)";
        cd.free = free_each;
        c.cards.push_back(cd);
    }
    return c;
}

}  // namespace

int main() {
    const Pack pack = make_gemma4_26b_pack();

    // 1. Two 10 GiB CMP 90HX cards at 262,144 ctx, fp8 KV: all 128 experts/layer fit 100% in VRAM.
    {
        const model::GpuCards cards = make_two_90hx(9950ull << 20);
        bool full_fit = false;
        const model::SplitCut cut =
            compute_split_cut(pack, 2176, false, 262144, KvType::F8, false, true, 1, cards, 0, 1024ull << 20, full_fit);
        check(cut.error.empty(), "2x 90HX at 262K fp8 should fit cleanly");
        check(full_fit, "2x 90HX at 262K fp8 should fit 100% experts in VRAM");
        check(cut.first.size() == 2, "cut has 2 cards");
        check(cut.first[0] == 0 && cut.first[1] >= 15 && cut.first[1] <= 17,
              "cut boundary should land around layers 15-17 for balanced VRAM");
        CardCut cc;
        cc.first = cut.first;
        cc.devices = {0, 1};
        cc.n_layers = 30;
        check(cc.split(), "CardCut::split() is true");
        check(cc.head_card() == 1 && cc.head_device() == 1, "head/drafter on last card (GPU 1)");
        check(cc.card_of(0) == 0 && cc.card_of(cut.first[1] - 1) == 0, "front layers on card 0");
        check(cc.card_of(cut.first[1]) == 1 && cc.card_of(29) == 1, "back layers on card 1");
        // Both last_swa (28) and last_full (29) live on the head card!
        check(cc.card_of(28) == cc.head_card() && cc.card_of(29) == cc.head_card(),
              "drafter source layers 28 and 29 are local to head_card");
        std::printf("OK: 2x 90HX 262K fp8 cut=[0..%d) + [%d..30), full_experts=%d, need=[%llu MiB, %llu MiB]\n",
                    cut.first[1], cut.first[1], (int) full_fit,
                    (unsigned long long) (cut.need[0] >> 20), (unsigned long long) (cut.need[1] >> 20));
    }

    // 2. Explicit --diag-gpu-cut=16 honored.
    {
        model::GpuCards cards = make_two_90hx(9950ull << 20);
        cards.diag_cut = 16;
        bool full_fit = false;
        const model::SplitCut cut =
            compute_split_cut(pack, 2176, false, 262144, KvType::F8, false, true, 1, cards, 0, 1024ull << 20, full_fit);
        check(cut.error.empty() && full_fit && cut.first[1] == 16, "--diag-gpu-cut=16 honored");
    }

    // 3. Smaller GPUs (e.g. 6 GiB each): cannot fit 100% experts, gracefully falls back to partial-RAM split.
    {
        const model::GpuCards cards = make_two_90hx(6000ull << 20);
        bool full_fit = true;
        const model::SplitCut cut =
            compute_split_cut(pack, 2176, false, 65536, KvType::F8, false, true, 1, cards, 0, 1024ull << 20, full_fit);
        check(cut.error.empty(), "2x 6 GiB fallback split succeeds");
        check(!full_fit, "2x 6 GiB sets full_experts_fit=false");
        check(cut.first.size() == 2 && cut.first[1] > 0 && cut.first[1] < 30, "fallback cut valid");
    }

    if (failures) return 1;
    std::printf("gemma4_split_test: all checks passed\n");
    return 0;
}

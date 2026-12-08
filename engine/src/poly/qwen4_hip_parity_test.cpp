// Verify Qwen4 Poly device kernels and Qwen4-shaped Strata kernels on GPU (HIP / CUDA).
#include "qwen4_ops.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifdef STRATA_POLY_USE_MAIN_QWEN4_KERNELS
namespace q4_cuda = strata::kernels;
#else
namespace q4_cuda = strata::kernels::qwen4;
#endif

void check(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float x = 0.f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

uint16_t f32_to_f16(float x) {
    __half h = __float2half(x);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

float f16_to_f32(uint16_t u) {
    __half h{};
    std::memcpy(static_cast<void*>(&h), &u, sizeof(h));
    return __half2float(h);
}

void test_combine() {
    constexpr int n = 2, E = 2048;
    float *experts, *weights, *shared, *gate, *inject, *residual;
    check(cudaMallocManaged(&experts, size_t(n) * 8 * E * sizeof(float)), "alloc experts");
    check(cudaMallocManaged(&weights, size_t(n) * 8 * sizeof(float)), "alloc weights");
    check(cudaMallocManaged(&shared, size_t(n) * E * sizeof(float)), "alloc shared");
    check(cudaMallocManaged(&gate, size_t(n) * sizeof(float)), "alloc gate");
    check(cudaMallocManaged(&inject, size_t(n) * 4 * sizeof(float)), "alloc inject");
    check(cudaMallocManaged(&residual, size_t(n) * 4 * E * sizeof(float)), "alloc residual");

    std::mt19937 rng(101);
    std::normal_distribution<float> dist(0.f, 0.5f);
    for (int i = 0; i < n * 8 * E; ++i) experts[i] = dist(rng);
    for (int i = 0; i < n * 8; ++i) weights[i] = dist(rng);
    for (int i = 0; i < n * E; ++i) shared[i] = dist(rng);
    for (int i = 0; i < n; ++i) gate[i] = dist(rng);
    for (int i = 0; i < n * 4; ++i) inject[i] = dist(rng);
    for (int i = 0; i < n * 4 * E; ++i) residual[i] = dist(rng);

    std::vector<float> ref(residual, residual + n * 4 * E);
    for (int r = 0; r < n; ++r) {
        const float g_sig = 1.f / (1.f + std::exp(-gate[r]));
        for (int c = 0; c < E; ++c) {
            float sum = 0.f;
            for (int k = 0; k < 8; ++k) sum += weights[r * 8 + k] * experts[(r * 8 + k) * E + c];
            sum += shared[r * E + c] * g_sig;
            for (int h = 0; h < 4; ++h) {
                const float scale = 2.f / (1.f + std::exp(-0.25f * inject[r * 4 + h]));
                ref[(r * 4 + h) * E + c] += scale * sum;
            }
        }
    }

    strata::poly::q4_combine(nullptr, experts, weights, shared, gate, inject, residual, n);
    check(cudaDeviceSynchronize(), "sync combine");

    float max_err = 0.f;
    for (int i = 0; i < n * 4 * E; ++i) max_err = std::max(max_err, std::fabs(ref[i] - residual[i]));
    if (max_err > 1e-5f) throw std::runtime_error("q4_combine max_err=" + std::to_string(max_err));
    for (auto* p : {experts, weights, shared, gate, inject, residual}) check(cudaFree(p), "free combine");
    std::printf("PASS q4_combine (max_err=%.2e)\n", max_err);
}

void test_plan_pair() {
    using strata::poly::Q4PairPlan;
    Q4PairPlan* plan = nullptr;
    const void** slots = nullptr;
    int* ids = nullptr;
    check(cudaMallocManaged(&plan, sizeof(Q4PairPlan)), "alloc plan");
    check(cudaMallocManaged(&slots, 256 * sizeof(void*)), "alloc slots");
    check(cudaMallocManaged(&ids, 16 * sizeof(int)), "alloc ids");
    for (int i = 0; i < 256; ++i) slots[i] = reinterpret_cast<const void*>(uintptr_t(0x10000 + i * 0x100));

    const std::vector<std::vector<int>> cases = {
        {3, 7, 11, 19, 25, 40, 99, 255},                                          // 1 token
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},                  // 0 overlaps
        {5, 12, 33, 44, 55, 66, 77, 88, 88, 77, 66, 55, 44, 33, 12, 5},          // 8 overlaps
        {2, 9, 14, 21, 30, 41, 52, 63, 14, 100, 2, 101, 63, 102, 103, 21},       // 4 overlaps
    };
    for (const auto& tc : cases) {
        const int entries = int(tc.size());
        std::copy(tc.begin(), tc.end(), ids);
        std::memset(plan, 0xaa, sizeof(Q4PairPlan));
        strata::poly::q4_plan_pair(nullptr, plan, slots, ids, entries);
        check(cudaDeviceSynchronize(), "sync plan_pair");

        // Reconstruct and verify every entry is mapped once with matching pointer, dst, and token.
        std::vector<bool> seen(entries, false);
        int total = 0;
        if (plan->count < 1 || plan->count > entries) throw std::runtime_error("q4_plan_pair bad count");
        if (plan->start[plan->count] != entries) throw std::runtime_error("q4_plan_pair bad end sentinel");
        for (int g = 0; g < plan->count; ++g) {
            const int s = plan->start[g], e = plan->start[g + 1];
            if (e <= s || e - s > 2) throw std::runtime_error("q4_plan_pair bad group span");
            for (int a = s; a < e; ++a) {
                const int dst = plan->dst[a];
                if (dst < 0 || dst >= entries || seen[dst]) throw std::runtime_error("q4_plan_pair duplicate/oob dst");
                seen[dst] = true;
                if (plan->token[a] != dst / 8) throw std::runtime_error("q4_plan_pair wrong token");
                if (plan->ptr[g] != reinterpret_cast<uintptr_t>(slots[tc[dst]]))
                    throw std::runtime_error("q4_plan_pair wrong slot ptr");
                ++total;
            }
        }
        if (total != entries) throw std::runtime_error("q4_plan_pair missing entries");
    }
    check(cudaFree(ids), "free ids");
    check(cudaFree(slots), "free slots");
    check(cudaFree(plan), "free plan");
    std::puts("PASS q4_plan_pair");
}

void test_score_pools() {
    constexpr int n = 6, pos = 64, stride = 20;
    float *q, *rows, *out;
    check(cudaMallocManaged(&q, n * 512 * sizeof(float)), "alloc q");
    check(cudaMallocManaged(&rows, (pos + n) * 256 * sizeof(float)), "alloc rows");
    check(cudaMallocManaged(&out, n * stride * sizeof(float)), "alloc out");
    std::mt19937 rng(202);
    std::normal_distribution<float> dist(0.f, 0.5f);
    for (int i = 0; i < n * 512; ++i) q[i] = dist(rng);
    for (int i = 0; i < (pos + n) * 256; ++i) rows[i] = dist(rng);
    std::fill_n(out, n * stride, -1.f);

    strata::poly::q4_run(nullptr, n * stride, {{q, rows, out}, strata::poly::Q4Op::ScorePools, n, pos, stride});
    check(cudaDeviceSynchronize(), "sync score_pools");

    float max_err = 0.f;
    for (int t = 0; t < n; ++t) {
        const int live = (pos + t) / 4;
        for (int p = 0; p < live; ++p) {
            float score = 0.f;
            const float* key = rows + (4 * p + 3) * 256 + 128;
            for (int h = 0; h < 4; ++h) {
                float dot = 0.f;
                for (int j = 0; j < 128; ++j) dot += q[t * 512 + h * 128 + j] * key[j];
                score += std::max(dot, 0.f);
            }
            max_err = std::max(max_err, std::fabs(score - out[t * stride + p]));
        }
    }
    if (max_err > 1e-4f) throw std::runtime_error("score_tile max_err=" + std::to_string(max_err));
    for (auto* p : {q, rows, out}) check(cudaFree(p), "free score_pools");
    std::printf("PASS q4_run(ScorePools/score_tile) (max_err=%.2e)\n", max_err);
}

void test_fused_gr_qwen4() {
    constexpr int E = 2048, HC = 4, D = E * HC, LR = 256, n_tok = 2;
    if (!q4_cuda::fused_gr_supported(E, HC, LR))
        throw std::runtime_error("qwen4::fused_gr_supported(2048, 4, 256) returned false");

    float *R, *w_norm, *lo, *rs, *inj_out, *mixed, *xn_scratch;
    uint16_t *w_down, *w_up, *w_inject;
    uint8_t *q8_down, *q8_up, *q8_inject, *q8_mixed, *q8_ref;
    unsigned* q8_cnt;
    const size_t q8_mixed_stride = strata::kernels::native_q8_1_bytes(E);
    const size_t q8_down_bytes = size_t(LR) * (D / 32) * 34;
    const size_t q8_up_bytes = size_t(D) * (LR / 32) * 34;
    const size_t q8_inj_bytes = size_t(HC) * (D / 32) * 34;

    check(cudaMallocManaged(&R, size_t(n_tok) * D * sizeof(float)), "alloc R");
    check(cudaMallocManaged(&w_norm, D * sizeof(float)), "alloc w_norm");
    check(cudaMallocManaged(&w_down, size_t(LR) * D * sizeof(uint16_t)), "alloc w_down");
    check(cudaMallocManaged(&w_up, size_t(D) * LR * sizeof(uint16_t)), "alloc w_up");
    check(cudaMallocManaged(&w_inject, size_t(HC) * D * sizeof(uint16_t)), "alloc w_inject");
    check(cudaMallocManaged(&lo, size_t(n_tok) * LR * sizeof(float)), "alloc lo");
    check(cudaMallocManaged(&rs, size_t(n_tok) * HC * sizeof(float)), "alloc rs");
    check(cudaMallocManaged(&inj_out, size_t(n_tok) * HC * sizeof(float)), "alloc inj_out");
    check(cudaMallocManaged(&mixed, size_t(n_tok) * E * sizeof(float)), "alloc mixed");
    check(cudaMallocManaged(&xn_scratch, size_t(n_tok) * D * sizeof(float)), "alloc xn_scratch");
    check(cudaMallocManaged(&q8_down, q8_down_bytes), "alloc q8_down");
    check(cudaMallocManaged(&q8_up, q8_up_bytes), "alloc q8_up");
    check(cudaMallocManaged(&q8_inject, q8_inj_bytes), "alloc q8_inject");
    check(cudaMallocManaged(&q8_mixed, size_t(n_tok) * q8_mixed_stride), "alloc q8_mixed");
    check(cudaMallocManaged(&q8_ref, size_t(n_tok) * q8_mixed_stride), "alloc q8_ref");
    check(cudaMallocManaged(&q8_cnt, (E / 32) * sizeof(unsigned)), "alloc q8_cnt");

    std::mt19937 rng(303);
    std::normal_distribution<float> dist(0.f, 0.2f);
    for (int i = 0; i < n_tok * D; ++i) R[i] = dist(rng);
    for (int i = 0; i < D; ++i) w_norm[i] = 0.5f + dist(rng);
    for (size_t i = 0; i < size_t(LR) * D; ++i) w_down[i] = f32_to_bf16(dist(rng) * 0.1f);
    for (size_t i = 0; i < size_t(D) * LR; ++i) w_up[i] = f32_to_bf16(dist(rng) * 0.1f);
    for (size_t i = 0; i < size_t(HC) * D; ++i) w_inject[i] = f32_to_bf16(dist(rng) * 0.1f);

    // CPU reference for BF16 path
    std::vector<float> ref_mixed(n_tok * E), ref_inj(n_tok * HC);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<float> xn(D);
        for (int c = 0; c < HC; ++c) {
            double ss = 0.0;
            for (int j = 0; j < E; ++j) {
                float v = R[t * D + c * E + j];
                ss += double(v) * double(v);
            }
            float inv = float(1.0 / std::sqrt(ss / E + 1e-6));
            for (int j = 0; j < E; ++j)
                xn[c * E + j] = R[t * D + c * E + j] * inv * w_norm[c * E + j];
        }
        std::vector<float> lo_cpu(LR);
        for (int k = 0; k < LR; ++k) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) s += double(bf16_to_f32(w_down[size_t(k) * D + j])) * xn[j];
            float v = float(s) * 0.25f;
            lo_cpu[k] = v / (1.f + std::exp(-v));
        }
        for (int c = 0; c < HC; ++c) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) s += double(bf16_to_f32(w_inject[size_t(c) * D + j])) * xn[j];
            ref_inj[t * HC + c] = float(s);
        }
        for (int j = 0; j < E; ++j) {
            double acc = 0.0;
            for (int c = 0; c < HC; ++c) {
                double u = 0.0;
                const size_t row = size_t(c) * E + j;
                for (int k = 0; k < LR; ++k) u += double(bf16_to_f32(w_up[row * LR + k])) * lo_cpu[k];
                acc += xn[row] / (1.0 + std::exp(-u));
            }
            ref_mixed[t * E + j] = float(0.25 * acc);
        }
    }

    // 1. BF16 path + fused q8_1 output
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "create stream");
    std::memset(q8_cnt, 0, (E / 32) * sizeof(unsigned));
    strata::kernels::FusedGrArgs args[n_tok]{};
    for (int t = 0; t < n_tok; ++t) {
        args[t].R = R + t * D;
        args[t].w_norm = w_norm;
        args[t].w_down = w_down;
        args[t].w_up = w_up;
        args[t].w_inject = w_inject;
        args[t].lo = lo + t * LR;
        args[t].rs = rs + t * HC;
        args[t].inject_out = inj_out + t * HC;
        args[t].mixed = mixed + t * E;
        args[t].q8_cnt = q8_cnt;
        args[t].q8_mixed = q8_mixed + t * q8_mixed_stride;
    }
    const bool wrote_q8 = q4_cuda::fused_gr_read_multi(args, n_tok, xn_scratch, stream, nullptr, 0);
    check(cudaStreamSynchronize(stream), "sync fused_gr bf16");
    float max_mixed = 0.f, max_inj = 0.f;
    for (int i = 0; i < n_tok * E; ++i) max_mixed = std::max(max_mixed, std::fabs(ref_mixed[i] - mixed[i]));
    for (int i = 0; i < n_tok * HC; ++i) max_inj = std::max(max_inj, std::fabs(ref_inj[i] - inj_out[i]));
    if (max_mixed > 1e-4f || max_inj > 1e-4f)
        throw std::runtime_error("fused_gr bf16 mismatch mixed=" + std::to_string(max_mixed) + " inj=" + std::to_string(max_inj));
    if (wrote_q8) {
        strata::kernels::native_quantize_q8_1(mixed, q8_ref, n_tok * E, 1, stream);
        check(cudaStreamSynchronize(stream), "sync q8_ref bf16");
        if (std::memcmp(q8_mixed, q8_ref, size_t(n_tok) * q8_mixed_stride) != 0)
            throw std::runtime_error("fused_gr bf16 q8_mixed mismatch");
    }

    // 2. Q8_0 path + fused q8_1 output
    strata::kernels::fused_gr_quantize_q8_0(w_down, q8_down, int64_t(LR) * (D / 32), stream);
    strata::kernels::fused_gr_quantize_q8_0(w_up, q8_up, int64_t(D) * (LR / 32), stream);
    strata::kernels::fused_gr_quantize_q8_0(w_inject, q8_inject, int64_t(HC) * (D / 32), stream);
    check(cudaStreamSynchronize(stream), "sync quantize q8_0");
    std::memset(q8_cnt, 0, (E / 32) * sizeof(unsigned));
    for (int t = 0; t < n_tok; ++t) {
        args[t].w_down = nullptr;
        args[t].w_up = nullptr;
        args[t].q8_down = q8_down;
        args[t].q8_up = q8_up;
        args[t].q8_inject = q8_inject;
        args[t].w_inject = reinterpret_cast<const uint16_t*>(q8_inject);
    }
    const bool wrote_q8_q8 = q4_cuda::fused_gr_read_multi(args, n_tok, xn_scratch, stream, nullptr, 0);
    check(cudaStreamSynchronize(stream), "sync fused_gr q8");
    float max_q8_mixed = 0.f;
    for (int i = 0; i < n_tok * E; ++i) max_q8_mixed = std::max(max_q8_mixed, std::fabs(ref_mixed[i] - mixed[i]));
    if (max_q8_mixed > 5e-3f)
        throw std::runtime_error("fused_gr q8 mismatch=" + std::to_string(max_q8_mixed));
    if (wrote_q8_q8) {
        strata::kernels::native_quantize_q8_1(mixed, q8_ref, n_tok * E, 1, stream);
        check(cudaStreamSynchronize(stream), "sync q8_ref q8");
        if (std::memcmp(q8_mixed, q8_ref, size_t(n_tok) * q8_mixed_stride) != 0)
            throw std::runtime_error("fused_gr q8 q8_mixed mismatch");
    }
    check(cudaStreamDestroy(stream), "destroy stream");

    for (auto* p : {R, w_norm, lo, rs, inj_out, mixed, xn_scratch}) check(cudaFree(p), "free gr f");
    for (auto* p : {w_down, w_up, w_inject}) check(cudaFree(p), "free gr u16");
    for (auto* p : {q8_down, q8_up, q8_inject, q8_mixed, q8_ref}) check(cudaFree(p), "free gr u8");
    check(cudaFree(q8_cnt), "free q8_cnt");
    std::printf("PASS qwen4::fused_gr_read_multi (bf16=%.2e q8=%.2e qfuse=%d/%d)\n",
                max_mixed, max_q8_mixed, int(wrote_q8), int(wrote_q8_q8));
}

void test_qsa_decode_attn_qwen4() {
    auto shape = strata::core::qsa_shapes(strata::core::kQwen4Geometry);
    shape.page_size = 1;
    constexpr int n_q = 2, n_cells = 192, cap = 256;
    const int n_head = int(shape.n_head), n_kv = int(shape.n_head_kv), hd = int(shape.head_dim);
    const size_t scratch_n = size_t(n_q) * strata::kernels::qsa_decode_attn_scratch_floats(cap, shape);

    float *q, *scratch, *attn;
    uint16_t *k_pool, *v_pool;
    int32_t *pages, *ids, *steps;
    check(cudaMallocManaged(&q, size_t(n_q) * n_head * hd * sizeof(float)), "alloc q");
    check(cudaMallocManaged(&k_pool, size_t(n_cells) * n_kv * hd * sizeof(uint16_t)), "alloc k");
    check(cudaMallocManaged(&v_pool, size_t(n_cells) * n_kv * hd * sizeof(uint16_t)), "alloc v");
    check(cudaMallocManaged(&pages, size_t(n_cells) * sizeof(int32_t)), "alloc pages");
    check(cudaMallocManaged(&ids, size_t(n_q) * cap * sizeof(int32_t)), "alloc ids");
    check(cudaMallocManaged(&steps, size_t(n_q) * 4 * sizeof(int32_t)), "alloc steps");
    check(cudaMallocManaged(&scratch, scratch_n * sizeof(float)), "alloc scratch");
    check(cudaMallocManaged(&attn, size_t(n_q) * n_head * hd * sizeof(float)), "alloc attn");

    std::mt19937 rng(404);
    std::normal_distribution<float> dist(0.f, 0.3f);
    for (int i = 0; i < n_q * n_head * hd; ++i) q[i] = dist(rng);
    for (int i = 0; i < n_cells * n_kv * hd; ++i) {
        k_pool[i] = f32_to_f16(dist(rng));
        v_pool[i] = f32_to_f16(dist(rng));
    }
    for (int i = 0; i < n_cells; ++i) pages[i] = i;
    const int widths[n_q] = {137, 185};
    for (int r = 0; r < n_q; ++r) {
        steps[4 * r + 0] = widths[r] - 1;
        steps[4 * r + 1] = widths[r];
        steps[4 * r + 2] = widths[r] / 4;
        steps[4 * r + 3] = widths[r];
        for (int c = 0; c < widths[r]; ++c) ids[r * cap + c] = c;
    }

    strata::kernels::QsaAttnPools kv{};
    kv.k_pool = k_pool;
    kv.v_pool = v_pool;
    kv.page_table = pages;
    q4_cuda::qsa_decode_attn_batch(q, kv, ids, steps, cap, shape, scratch, attn, n_q, nullptr);
    check(cudaDeviceSynchronize(), "sync qsa_decode_attn");

    const float scale = 1.f / std::sqrt(float(hd));
    float max_err = 0.f;
    for (int r = 0; r < n_q; ++r) {
        const int W = widths[r];
        for (int h = 0; h < n_head; ++h) {
            const int kv_h = h / (n_head / n_kv);
            std::vector<float> scores(W);
            float mx = -1e30f;
            for (int c = 0; c < W; ++c) {
                const int cell = ids[r * cap + c];
                float dot = 0.f;
                for (int d = 0; d < hd; ++d)
                    dot += q[(r * n_head + h) * hd + d] * f16_to_f32(k_pool[(cell * n_kv + kv_h) * hd + d]);
                scores[c] = dot * scale;
                mx = std::max(mx, scores[c]);
            }
            double denom = 0.0;
            for (int c = 0; c < W; ++c) {
                scores[c] = std::exp(scores[c] - mx);
                denom += scores[c];
            }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < W; ++c) {
                    const int cell = ids[r * cap + c];
                    acc += double(scores[c]) * f16_to_f32(v_pool[(cell * n_kv + kv_h) * hd + d]);
                }
                const float ref = float(acc / denom);
                max_err = std::max(max_err, std::fabs(ref - attn[(r * n_head + h) * hd + d]));
            }
        }
    }
    if (max_err > 1e-4f) throw std::runtime_error("qsa_decode_attn max_err=" + std::to_string(max_err));
    for (auto* p : {q, scratch, attn}) check(cudaFree(p), "free attn f");
    for (auto* p : {k_pool, v_pool}) check(cudaFree(p), "free attn u16");
    for (auto* p : {pages, ids, steps}) check(cudaFree(p), "free attn i32");
    std::printf("PASS qwen4::qsa_decode_attn_batch (max_err=%.2e)\n", max_err);
}

}  // namespace

int main() {
    test_combine();
    test_plan_pair();
    test_score_pools();
    test_fused_gr_qwen4();
    test_qsa_decode_attn_qwen4();
    std::puts("All Qwen4 GPU parity checks passed");
    return 0;
}

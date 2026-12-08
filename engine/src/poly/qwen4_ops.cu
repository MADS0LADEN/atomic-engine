#include "qwen4_ops.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstring>
namespace strata::poly::q4_device {
#include "../../metal/src/poly/qwen4.metal"
__global__ void ple_rows(Q4Args a) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned t = i / 8192, j = i % 8192;
#if defined(STRATA_USE_HIP)
    // Match the serial HIP recurrence (source-order accumulation in q4_op).
    float sum = a.w[j * 4 + 3] * a.y[i];
    for (unsigned k = 0; k < 3; ++k) {
        unsigned r = t + 3 * k;
        float x = r < 9 ? a.u[r * 8192 + j] : a.y[(r - 9) * 8192 + j];
        sum += a.w[j * 4 + k] * x;
    }
#else
    // Match the serial CUDA recurrence: round the oldest tap first,
    // then accumulate the current sample and the other two taps with FMA.
    const float oldest = t < 9 ? a.u[i] : a.y[i - 9 * 8192];
    float sum = __fmul_rn(a.w[j * 4], oldest);
    sum = __fmaf_rn(a.w[j * 4 + 3], a.y[i], sum);
    for (unsigned k = 1; k < 3; ++k) {
        unsigned r = t + 3 * k;
        float x = r < 9 ? a.u[r * 8192 + j] : a.y[(r - 9) * 8192 + j];
        sum = __fmaf_rn(a.w[j * 4 + k], x, sum);
    }
#endif
    a.x[i] += a.z[i] + sum / (1.f + exp(-sum));
}

// Tile the index product like Strata's qsa_score_mm, directly on Poly's
// interleaved summaries. Keep the four FP32 lane reductions and head order
// of ScorePools: rounding a close score can change the selected KV rows.
__global__ void score_tile(Q4Args a) {
    unsigned b = blockIdx.x, sg = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (a.v) a.pos = int(*reinterpret_cast<const long long*>(a.v));
    unsigned tiles = (a.stride + 7) / 8, first = (b / tiles) * 4, pool = (b % tiles) * 8 + sg;
    unsigned end = min(first + 4, unsigned(a.n));
    if (pool >= (a.pos + end - 1) / 4) return;
    const float* summary = a.y + (4 * pool + 3) * 256 + 128;
    float key[4];
    for (unsigned j = 0; j < 4; ++j) key[j] = summary[lane + j * 32];
    for (unsigned t = first; t < end; ++t) {
        if (pool >= (a.pos + t) / 4) continue;
        float score = 0;
        for (unsigned h = 0; h < 4; ++h) {
            float dot = 0;
            for (unsigned j = 0; j < 4; ++j)
                dot += a.x[t * 512 + h * 128 + lane + j * 32] * key[j];
            score += fmaxf(warp_sum(dot), 0.f);
        }
        if (!lane) a.z[t * a.stride + pool] = score;
    }
}
}
void strata::poly::q4_run(void* stream, unsigned groups, Q4Args a) {
    q4_device::Q4Args args;
    static_assert(sizeof(args) == sizeof(a));
    std::memcpy(&args, &a, sizeof(a));
    auto st = static_cast<cudaStream_t>(stream);
    if (a.op == Q4Op::PleConv && a.n >= 9) {
        q4_device::ple_rows<<<32 * a.n, 256, 0, st>>>(args);
        return;
    }
    if (a.op == Q4Op::ScorePools) {
        q4_device::score_tile<<<((a.n + 3) / 4) * ((a.stride + 7) / 8), 256, 0, st>>>(args);
        return;
    }
    q4_device::q4_op<<<groups, 256, 0, st>>>(args);
}

namespace strata::poly {
// Match moe_sum, mul_sigmoid and Inject, including the rounding boundary
// after scaling the shared expert. Only the residual survives this layer.
static __global__ void combine(const float* experts, const float* weights, const float* shared,
                               const float* gate, const float* inject, float* residual) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, row = j / 2048, col = j % 2048;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int e = row * 8 + k;
        sum = __fmaf_rn(weights[e], experts[e * 2048 + col], sum);
    }
    sum += __fmul_rn(shared[j], 1.f / (1.f + expf(-gate[row])));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int h = row * 4 + k;
        float scale = 2.f / (1.f + expf(-.25f * inject[h]));
        float& r = residual[h * 2048 + col];
        r = __fmaf_rn(scale, sum, r);
    }
}

void q4_combine(void* stream, const float* experts, const float* weights, const float* shared,
                const float* gate, const float* inject, float* residual, int n) {
    combine<<<8 * n, 256, 0, static_cast<cudaStream_t>(stream)>>>(experts, weights, shared, gate, inject, residual);
}

// Two top-eight lists, each distinct. Put a shared expert's second
// activation immediately after its first. Keep Poly's original output
// indices and resolve addresses through the current slot table on device.
static __global__ void plan_pair(Q4PairPlan* p, const void* const* slots, const int* ids, int entries) {
    int i = threadIdx.x;
    int id = i < entries ? ids[i] : -1;
    int other = -1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = i < 8 ? j + 8 : j;
        if (k < entries && ids[k] == id) other = k;
    }
    unsigned first = __ballot_sync(0xffffffffu, i < entries && (i < 8 || other < 0));
    unsigned twice = __ballot_sync(0xffffffffu, i < 8 && other >= 0);
    if (!i) {
        p->count = __popc(first);
        p->start[__popc(first)] = entries;
    }
    if (!(first & (1u << i))) return;
    unsigned before = (1u << i) - 1;
    int g = __popc(first & before);
    int at = g + __popc(twice & before);
    p->ptr[g] = reinterpret_cast<unsigned long long>(slots[id]);
    p->start[g] = at;
    p->dst[at] = i;
    p->token[at] = i / 8;
    if (other >= 0) {
        p->dst[at + 1] = other;
        p->token[at + 1] = 1;
    }
}

void q4_plan_pair(void* stream, Q4PairPlan* plan, const void* const* slots, const int* ids, int entries) {
    plan_pair<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(plan, slots, ids, entries);
}
} // namespace strata::poly

#if !defined(STRATA_USE_HIP)
#include <cub/block/block_scan.cuh>
#endif
namespace strata::poly {
#if defined(STRATA_USE_HIP)
struct Wave32BlockScan256 {
    struct TempStorage {
        int totals[8];
    };
    TempStorage& temp;
    __device__ __forceinline__ explicit Wave32BlockScan256(TempStorage& t) : temp(t) {}
    __device__ __forceinline__ void ExclusiveSum(int val, int& out) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        int s = val;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, s, offset);
            if (lane >= offset) s += n;
        }
        const int excl = s - val;
        if (lane == 31) temp.totals[warp] = s;
        __syncthreads();
        int prefix = 0;
        for (int w = 0; w < warp; ++w) prefix += temp.totals[w];
        __syncthreads();
        out = excl + prefix;
    }
};
#endif

static __global__ void identity_pages(int* pages, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) pages[i] = i;
}

void q4_pages(void* stream, int* pages, int n) {
    identity_pages<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(pages, n);
}

// Preserve Poly's exact pool rule: 512 complete groups of four, ties in
// chronological order, then the current causal group (one to four cells).
// Strata's attention consumes ascending cell IDs and the live count per row.
static __global__ void compact_cells(const float* scores, int stride, const long long* live, int pos,
                                     int* ids, int* steps) {
#if defined(STRATA_USE_HIP)
    using Scan = Wave32BlockScan256;
#else
    using Scan = cub::BlockScan<int, 256>;
#endif
    __shared__ typename Scan::TempStorage temp;
    __shared__ int hist[256], digit, remaining;
    int i = threadIdx.x, row = blockIdx.x;
    int last = (live ? int(*live) : pos) + row, count = last / 4;
    scores += size_t(row) * stride;
    ids += row * 2052;
    steps += row * 4;
    int full = min(count, 512), tail = last % 4 + 1;
    if (!i) {
        steps[0] = last;
        steps[1] = last + 1;
        steps[2] = (last + 1) / 4;
        steps[3] = full * 4 + tail;
    }
    if (i < tail) ids[full * 4 + i] = count * 4 + i;
    if (count <= 512) {
        for (int j = i; j < count * 4; j += 256) ids[j] = j;
        return;
    }
    unsigned prefix = 0, mask = 0;
    int need = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[i] = 0;
        __syncthreads();
        for (int j = i; j < count; j += 256) {
            unsigned k = __float_as_uint(scores[j]);
            if ((k & mask) == prefix) atomicAdd(hist + ((k >> shift) & 255), 1);
        }
        __syncthreads();
        int n = hist[255 - i], above;
        Scan(temp).ExclusiveSum(n, above);
        if (above < need && need <= above + n) {
            digit = 255 - i;
            remaining = need - above;
        }
        __syncthreads();
        prefix |= unsigned(digit) << shift;
        mask |= 255u << shift;
        need = remaining;
        __syncthreads();
    }
    int lo = int((long long)count * i / 256), hi = int((long long)count * (i + 1) / 256);
    int equal = 0, greater = 0, before, offset;
    for (int j = lo; j < hi; ++j) {
        unsigned k = __float_as_uint(scores[j]);
        equal += k == prefix;
        greater += k > prefix;
    }
    Scan(temp).ExclusiveSum(equal, before);
    __syncthreads();
    int take = min(equal, max(0, need - before));
    Scan(temp).ExclusiveSum(greater + take, offset);
    for (int j = lo; j < hi; ++j) {
        unsigned k = __float_as_uint(scores[j]);
        if (k > prefix || (k == prefix && take > 0)) {
            if (k == prefix) --take;
            reinterpret_cast<int4*>(ids)[offset++] = make_int4(4*j, 4*j+1, 4*j+2, 4*j+3);
        }
    }
}

void q4_cells(void* stream, const float* scores, int stride, const long long* live, int pos, int n,
              int* ids, int* steps) {
    compact_cells<<<n, 256, 0, static_cast<cudaStream_t>(stream)>>>(scores, stride, live, pos, ids, steps);
}
} // namespace strata::poly

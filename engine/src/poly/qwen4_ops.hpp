#pragma once
namespace strata::poly {
// Operation numbers are the dispatch ABI shared with qwen4.metal.
enum class Q4Op : int {
    StreamNorm = 0,
    LowSilu = 1,
    MixStreams = 2,
    Inject = 3,
    PleGate = 4,
    PleConv = 5,
    StoreIndex = 6,
    PoolIndex = 7,
    ScorePools = 8,
    SelectPools = 9,
    ScoreKeys = 10,
    SumValues = 11,
    JoinDraft = 12,
    PartialValues = 13,
    MergeValues = 14,
    DenseQ8 = 15,
    CompactPools = 16,
    HcDown = 17,
    HcUp = 18,
    ExpertGate = 19,
    ExpertDown = 20,
    HcNorm = 21,
    DenseK = 22,
};
struct Q4Args {
#ifdef STRATA_GPU_METAL
    static constexpr int pointers = 7; // partial attention also binds separate K and V scales
#else
    static constexpr int pointers = 6;
#endif
    const void* p[pointers];
    Q4Op op;
    int n, pos = 0, stride = 0;
    float theta = 0;
};
} // namespace strata::poly
#ifdef STRATA_GPU_METAL
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/launch.hpp"
namespace strata::poly {
struct Q4SharedArgs {
    const void* p[8];
    float limit;
};
struct Q4GdnArgs {
    const void* p[10];
};

template <class Args>
inline void q4_dispatch(void* stream, unsigned groups, Args a, const char* name, unsigned threads, bool expert = false,
                        const gpu::metal::Access* modes = nullptr, const size_t* sizes = nullptr) {
    for (auto& p : a.p)
        if (p) {
            void* mapped = nullptr;
            auto rc = gpu::host_device_pointer_raw(&mapped, const_cast<void*>(p));
            if (rc != gpu::kSuccess)
                throw std::runtime_error(gpu::error_string(rc));
            p = mapped;
        }
    static const auto source = metal_detail::read_source(STRATA_POLY_Q4_SOURCE);
    std::string error;
    auto* pipeline = gpu::metal::pipeline("poly_qwen4", source.c_str(), name, error);
    if (!pipeline)
        throw std::runtime_error(error);
    auto rc =
        gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipeline, &a, sizeof(a), {groups, 1, 1}, {threads, 1, 1},
                             0, {a.p, sizeof(a.p) / sizeof(a.p[0]), true, expert ? a.p[0] : nullptr, modes, sizes});
    if (rc != gpu::kSuccess)
        throw std::runtime_error(gpu::error_string(rc));
}

inline void q4_run(void* stream, unsigned groups, Q4Args a) {
    const char* name = "q4_op";
    switch (a.op) {
    case Q4Op::DenseK: {
        using A = gpu::metal::Access;
        const A modes[Q4Args::pointers] = {A::R, A::R, A::W};
        const size_t sizes[Q4Args::pointers] = {size_t(a.pos) * (a.stride / 256) * 210, size_t(a.n) * a.stride * 4,
                                 size_t(a.n) * a.pos * 4};
        return q4_dispatch(stream, groups, a, a.n == 2 ? "q4_dense_q6_pair" : "q4_dense_q6", 128, false, modes, sizes);
    }
    case Q4Op::DenseQ8: {
        // Independent projections share an input. Give Metal exact ranges so
        // it can schedule them together, as Window::layer does.
        using A = gpu::metal::Access;
        const A modes[Q4Args::pointers] = {A::R, A::R, A::W};
        const size_t sizes[Q4Args::pointers] = {size_t(a.pos) * (a.stride / 32) * 34, size_t(a.n) * a.stride * 4,
                                 size_t(a.n) * a.pos * 4};
        return q4_dispatch(stream, groups / a.n, a, a.n == 2 ? "q4_dense_pair" : "q4_dense_q8", 128, false, modes,
                           sizes);
    }
    case Q4Op::ExpertGate:
        return q4_dispatch(stream, groups, a, a.pos ? "q4_gate_5" : "q4_gate_4", 128, true);
    case Q4Op::ExpertDown:
        return q4_dispatch(stream, groups, a, a.pos ? "q4_down_6" : "q4_down_5", 128, true);
    case Q4Op::HcNorm:
        name = "q4_hc_norm";
        break;
    case Q4Op::HcDown:
        if (a.stride)
            return q4_dispatch(stream, groups / a.n, a, a.n == 2 ? "q4_down_pair_5" : "q4_hc_down_5", 128);
        groups /= a.n;
        name = a.n == 2 ? "q4_down_pair" : "q4_hc_down";
        break;
    case Q4Op::HcUp:
        if (a.stride)
            return q4_dispatch(stream, groups / a.n, a, a.n == 2 ? "q4_up_pair_5" : "q4_hc_up_5", 256);
        groups /= a.n;
        name = a.n == 2 ? "q4_up_pair" : "q4_hc_up";
        break;
    case Q4Op::ScorePools:
        // Eight pools per group. Share each summary across four prompt rows.
        return q4_dispatch(stream, ((a.stride + 7) / 8) * ((a.n + 3) / 4), a, "q4_score_tile", 256);
    case Q4Op::CompactPools:
        name = "q4_select";
        break;
    case Q4Op::PartialValues:
        if (a.p[3] && a.stride == 64)
            return q4_dispatch(stream, groups / 8, a, "q4_sparse_group", 256);
        name = "q4_partial";
        break;
    case Q4Op::MergeValues:
        name = "q4_merge";
        break;
    default:
        break;
    }
    q4_dispatch(stream, groups, a, name, 256);
}
} // namespace strata::poly
#else
namespace strata::poly {
void q4_run(void* stream, unsigned groups, Q4Args a);
void q4_combine(void* stream, const float* experts, const float* weights, const float* shared,
                const float* gate, const float* inject, float* residual, int n);
void q4_pages(void* stream, int* pages, int n);
void q4_cells(void* stream, const float* scores, int stride, const long long* live, int pos, int n,
              int* ids, int* steps);
struct Q4PairPlan {
    unsigned long long ptr[16];
    int count, start[17], dst[16], token[16];
};
void q4_plan_pair(void* stream, Q4PairPlan* plan, const void* const* slots, const int* ids, int entries);
} // namespace strata::poly
#endif

#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/platform/memory.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/poly/kernels.hpp"
#include "qwen4_ops.hpp"
#ifdef STRATA_GPU_METAL
#include "../../metal/src/poly/quantized.hpp"
#endif
#include "strata/artifact/dequant.hpp"
#include "strata/quant/types.hpp"
#include "strata/kernels/native_mmvq.hpp"
#if !defined(STRATA_GPU_METAL)
#include "strata/core/layout.hpp"
#include "strata/kernels/qwen4_cuda.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/iq_kernels.hpp"
#ifdef STRATA_POLY_USE_MAIN_QWEN4_KERNELS
namespace q4_cuda = strata::kernels;
#else
namespace q4_cuda = strata::kernels::qwen4;
#endif
#endif
#include <cstring>
#include <cstdlib>
#include <cmath>

namespace strata::poly {
namespace {
constexpr auto q8 = uint32_t(quant::Type::Q8_0);
constexpr int E = 2048, H = 4 * E;
constexpr size_t history = 9 * H + 2; // convolution and two previous token IDs
} // namespace

#if !defined(STRATA_GPU_METAL)
namespace {
#if defined(STRATA_USE_HIP)
constexpr const char* kQwen4BackendLabel = "HIP";
#else
constexpr const char* kQwen4BackendLabel = "CUDA";
#endif
} // namespace

bool Qwen4::cuda_defaults(const Shards& file, Options& o) {
    const char* enabled = std::getenv("STRATA_POLY_QWEN4_AUTO");
    if (!o.cli_kernel_defaults || o.dump || o.freeze_experts || o.lock_experts ||
        o.defer_rank >= 0 || !o.layer_split.empty() ||
        (!o.qwen4_cuda_fast && (std::getenv("STRATA_GPU_EXPERTS") || std::getenv("STRATA_FREEZE_EXPERTS"))) ||
        (enabled && std::strcmp(enabled, "0") == 0)) return false;

    // Placement also works for ordinary decode. Only drafting needs the extra block.
    const auto* draft = file.get("qwen4exp.nextn_predict_layers");
    if (!o.draft || o.window == 1 || o.prompt_batch == 1 || !draft || draft->u != 1) return true;
    // The architecture probe hides draft tensors. Some exports keep the
    // metadata but omit the block. Only an explicit MTP request should fail.
    if (!o.qwen4_mtp) {
        const Shards with_draft(o.model, true);
        if (!with_draft.find("blk.40.nextn.eh_proj.weight") ||
            with_draft.find("blk.40.nextn.embed_tokens.weight") ||
            with_draft.find("blk.40.nextn.shared_head_head.weight")) return true;
        o.qwen4_mtp = true;
        std::fprintf(stderr, "Qwen4 %s: automatic embedded MTP\n", kQwen4BackendLabel);
    }
    return true;
}

void Qwen4::seed_profile(std::vector<int64_t>& counts, size_t layers) {
    static constexpr uint16_t seed[] = {
#include "qwen4_iq2.inc"
    };
    static_assert(sizeof(seed) / sizeof(seed[0]) == 41 * 256);
    counts.assign(seed, seed + layers * 256);
    std::fprintf(stderr, "Qwen4 %s: built-in Qwen4 expert profile (IQ2 calibration)\n", kQwen4BackendLabel);
}
#endif

Qwen4::~Qwen4() {
    for (auto [p, bytes] : locked_)
        platform::unlock_resident(p, bytes);
}

void Qwen4::load_geometry() {
    if (opt_.batch || !opt_.layer_split.empty() || !opt_.draft_model.empty())
        throw std::runtime_error("Qwen4 supports one sequence, one GPU and the embedded draft only");
    if (opt_.qwen4_mtp && (!opt_.draft || opt_.window == 1))
        throw std::runtime_error("--qwen4-mtp needs drafting and a two-token window");
    adaptive_prompt_ = opt_.auto_prompt && !opt_.dump;
    if (adaptive_prompt_) opt_.prompt_batch = 2048;
    opt_.draft = opt_.qwen4_mtp;
    opt_.window = opt_.draft ? 2 : 1;
    opt_.draft_vocab = 0;
#if defined(STRATA_GPU_METAL)
    if (adaptive_prompt_ && opt_.metal_optimize) prompt_boundary_ = 2052;
    trace_draft_ = std::getenv("STRATA_POLY_QWEN4_TRACE") != nullptr;
    const char* pieces = std::getenv("STRATA_POLY_QWEN4_METAL_PIECES");
    metal_piecewise_ = opt_.qwen4_metal_fast || (opt_.metal_balanced && pieces && std::strcmp(pieces, "1") == 0);
    opt_.graphs = opt_.graphs && opt_.metal_optimize;
    const char* poll = std::getenv("STRATA_POLY_QWEN4_SPIN");
    metal_poll_decode_ = opt_.qwen4_metal_fast || (opt_.metal_optimize && poll && std::strcmp(poll, "1") == 0);
    if (opt_.qwen4_metal_fast)
        std::fprintf(stderr, "strata-poly: Qwen4 Metal fast enabled (incremental buffers, spin polling, automatic experts)\n");
#else
    const auto* down = gg_->find("blk.0.hc_attn_down.weight");
    const bool compatible = q4_cuda::fused_gr_supported(E, 4, 256);
    const bool q5_mix = compatible && down && down->type == uint32_t(quant::Type::Q5_K);
    const bool fast = compatible && down && (q5_mix || down->type == q8);
    // Native kernels cache environment switches process-wide. Leave multi-model
    // library callers alone and respect explicit overrides in the single-model CLI.
#if !defined(STRATA_USE_HIP)
    if (fast && opt_.cli_kernel_defaults) {
        int device;
        cudaDeviceProp prop{};
        ck(cudaGetDevice(&device), "Qwen4 device");
        ck(cudaGetDeviceProperties(&prop, device), "Qwen4 device properties");
        if (opt_.qwen4_cuda_fast || (qwen4_auto_cuda_ && prop.major == 8 && prop.minor == 9) ||
            (prop.major == 12 && prop.minor == 0)) {
            auto set_default = [](const char* key, const char* value) {
                if (std::getenv(key)) return;
#ifdef _WIN32
                _putenv_s(key, value);
#else
                setenv(key, value, 0);
#endif
            };
            set_default("STRATA_Q80_ROWS1", "1");
            set_default("STRATA_EXP_MODE", "8");
        }
    }
#endif
    if (opt_.qwen4_cuda_fast)
        std::fprintf(stderr, "strata-poly: Qwen4 %s fast enabled (automatic experts, kernel defaults %s)\n",
                     kQwen4BackendLabel, fast ? "supported" : "unavailable for this layout");
    const auto enabled = [fast](const char* name) {
        const char* value = std::getenv(name);
        return value ? std::strcmp(value, "1") == 0 : fast;
    };
    opt_.graphs = opt_.graphs && enabled("STRATA_POLY_QWEN4_CUDA_GRAPHS");
    cuda_attention_ = opt_.graphs && enabled("STRATA_POLY_QWEN4_CUDA_ATTN");
    const char* batch_ple = std::getenv("STRATA_POLY_QWEN4_BATCH_PLE");
    batch_ple_ = batch_ple && std::strcmp(batch_ple, "1") == 0;
    const char* mma = std::getenv("STRATA_POLY_QWEN4_PROMPT_MMA");
    prompt_mma_ = mma && std::strcmp(mma, "1") == 0;
    const char* mix = std::getenv("STRATA_POLY_QWEN4_CUDA_MIX");
    expand_mix_ = mix ? compatible && std::strcmp(mix, "bf16") == 0 : q5_mix;
    cuda_mix_ = mix ? expand_mix_ || std::strcmp(mix, "1") == 0 : fast;
    group_pairs_ = enabled("STRATA_POLY_QWEN4_CUDA_GROUP");
    pass_replay_ = cuda_attention_ && enabled(opt_.draft ? "STRATA_POLY_QWEN4_CUDA_MTP" : "STRATA_POLY_QWEN4_CUDA_PASS");
    fuse_quant_ = cuda_mix_ && enabled("STRATA_POLY_QWEN4_CUDA_QFUSE") && (!opt_.draft || pass_replay_);
    if (opt_.draft && pass_replay_ && q5_mix && expand_mix_) q4_cuda::fused_gr_check();
    std::fprintf(stderr, "Qwen4 %s: graphs=%d attention=%d pass=%d mix=%d q5_bf16=%d qfuse=%d group=%d\n",
                 kQwen4BackendLabel, int(opt_.graphs), cuda_attention_, pass_replay_, cuda_mix_, q5_mix && expand_mix_, fuse_quant_, group_pairs_);
#endif
    const char* parallel = std::getenv("STRATA_POLY_QWEN4_PARALLEL_PLE");
    parallel_ple_ = parallel ? std::strcmp(parallel, "1") == 0 : qwen4_auto_cuda_;
    Qwen35::load_geometry();
    if (opt_.draft && !draft_)
        throw std::runtime_error("missing embedded Qwen4 draft block");
    if (n_layer_ != 40 || n_embd_ != E || n_vocab_ != 248320 || n_expert_ != 256 || n_used_ != 8 || n_ff_exp_ != 512 ||
        n_ff_shexp_ != 512 || head_dim_ != 256 || n_head_ != 16 || n_kv_ != 2 || n_rot_ != 64 || s_dim_ != 128 ||
        k_heads_ != 16 || v_heads_ != 32 || rms_eps_ != 1.e-6f || shape_i("hyper_connection.count") != 4 ||
        shape_i("hyper_connection.low_rank") != 256 || shape_i("ple.conv_kernel") != 4 ||
        shape_i("ple.ngram_size") != 3 || shape_i("ple.eos_token_id") != 248044 ||
        shape_i("attention.indexer.top_k") != 2048)
        throw std::runtime_error("strata-poly requires Qwen4-35B-A3B geometry");
    if (shape_i("attention.indexer.head_count") != 4 || shape_i("attention.indexer.key_length") != 128)
        throw std::runtime_error("invalid Qwen4 indexer dimensions");
#if !defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "Qwen4 %s: model geometry q4_lite, main build geometry %s\n", kQwen4BackendLabel, core::kGeometryName);
#endif
    auto read = [&](const char* key, auto& out) {
        const auto* v = meta_in(*gg_, key);
        if (!v || v->items.size() != std::size(out))
            throw std::runtime_error(std::string("bad ") + key);
        for (size_t i = 0; i < std::size(out); ++i)
            out[i] = v->items[i].u;
    };
    uint64_t ple_layers[1], ratios[41], recurrent[41];
    read("ple.layers", ple_layers);
    read("attention.compress_ratios", ratios);
    read("attention.recurrent_layers", recurrent);
    if (ple_layers[0] != 1 || shape_i("ple.heads_per_ngram") != 8 ||
        shape_i("embedding_length_per_layer_input") != 128 || shape_i("nextn_predict_layers") != 1)
        throw std::runtime_error("unexpected Qwen4 PLE or draft layout");
    for (int il = 0; il <= n_layer_; ++il) {
        const bool gdn_layer = il < n_layer_ && il % 4 != 3;
        if (bool(recurrent[il]) != gdn_layer || ratios[il] != (gdn_layer ? 0u : 4u))
            throw std::runtime_error("unexpected Qwen4 attention layout at layer " + std::to_string(il));
    }
    read("ple.layer_multipliers", mult_);
    read("ple.head_vocab_sizes", vocab_);
    read("ple.head_offsets", offset_);
    const auto* t = gg_->find("per_layer_token_embd.weight");
    if (!t || t->shape.size() != 2 || t->shape[0] != 128)
        throw std::runtime_error("invalid Qwen4 PLE table");
    for (int i = 0; i < 16; ++i)
        if (!vocab_[i] || offset_[i] >= t->shape[1] || vocab_[i] > t->shape[1] - offset_[i])
            throw std::runtime_error("Qwen4 PLE head outside table");
    const std::string type = t->type_name();
    if (type == "IQ4_NL")
        decode_ = dequantize_iq4_nl;
    else if (type == "Q4_0")
        decode_ = dequantize_q4_0;
    else if (type == "Q4_1")
        decode_ = dequantize_q4_1;
    else if (type == "Q5_0")
        decode_ = dequantize_q5_0;
    else if (type == "Q5_1")
        decode_ = dequantize_q5_1;
    else if (type == "Q8_0")
        decode_ = dequantize_q8_0;
    else
        throw std::runtime_error("unsupported Qwen4 PLE type " + type);
    row_bytes_ = gg_->payload(*t) / t->shape[1];
    table_ = gg_->data(*t);
    // Decide before Poly budgets its expert cache. In auto mode leave room
    // for all remaining weights and 4 GiB of scratch, KV and system memory.
    const auto& mode = opt_.ple_io;
    if (mode != "auto" && mode != "mmap" && mode != "ram")
        throw std::runtime_error("--ple-io takes auto, mmap or ram");
    const auto available = core::available_host_bytes().value_or(0);
    if (mode == "ram" || (mode == "auto" && available > gg_->bytes() + (4ull << 30))) {
        auto result = platform::lock_resident(const_cast<uint8_t*>(table_), gg_->payload(*t));
        if (result.ok)
            locked_ = std::move(result.locked_ranges);
        else {
            for (auto [p, bytes] : result.locked_ranges)
                platform::unlock_resident(p, bytes);
            if (mode == "ram")
                throw std::runtime_error("cannot hold the full PLE table: " + result.note);
            std::fprintf(stderr, "strata-poly: PLE lock unavailable: %s\n", result.note.c_str());
        }
    }
    std::fprintf(stderr, "strata-poly: Qwen4 PLE %s, %llu MiB, embedded MTP %s\n", locked_.empty() ? "mmap" : "ram",
                 (unsigned long long)(gg_->payload(*t) >> 20), draft_ ? "on" : "off");
}

void Qwen4::begin_pass() {
    Qwen35::begin_pass();
    mixes_.resize(layers_.size());
    index_.resize(layers_.size());
}

void Qwen4::load_layer(int il) {
    Qwen35::load_layer(il);
    if (blocks_[il].gdn != (il % 4 != 3 && il < 40))
        throw std::runtime_error("unexpected Qwen4 recurrent layer");
    // Only recurrent layers have position-independent launches. Layer 1 also
    // gathers PLE rows on the host and must execute for every new token.
    layers_[il].fixed = opt_.graphs && blocks_[il].gdn && il != 1;
    auto get = [&](std::string name, int in, int out = 1, Want type = kF32) {
        name += ".weight";
        return upload(gg_->find(name), name, in, out, type);
    };
    auto load = [&](Mix& m, const std::string& prefix, bool inject) {
        m.norm = get(prefix + "norm", H);
        // Charge the expanded IQ2 mixers to the dense arena in both passes,
        // before Poly decides how many expert slots fit. Keep only one copy.
        const auto* down = expand_mix_ ? gg_->find(prefix + "down.weight") : nullptr;
        const Want format = down && down->type == uint32_t(quant::Type::Q5_K) ? kFloatMat : kAnyMat;
        m.down = get(prefix + "down", H, 256, format);
        m.up = get(prefix + "up", 256, H, format);
        if (inject)
            m.inject = get(prefix + "inject", H, 4, format);
    };
    load(mixes_[il].attention, blk(il, "hc_attn_"), true);
    load(mixes_[il].ffn, blk(il, "hc_ffn_"), true);
    if (!blocks_[il].gdn) {
        auto& idx = index_[il];
        idx.q = get(blk(il, "indexer.q_proj"), E, 512, kAnyMat);
        idx.k = get(blk(il, "indexer.k_proj"), E, 128, kAnyMat);
        idx.qn = get(blk(il, "indexer.q_norm"), 128);
        idx.kn = get(blk(il, "indexer.k_norm"), 128);
    }
    if (il == n_layer_)
        load(draft_head_, blk(il, "nextn.hc_head_"), false);
    if (il == 0)
        load(head_, "output_hc_", false);
    if (il == 1) {
        key_ = get("blk.1.ple_key", E, H, kAnyMat);
        value_ = get("blk.1.ple_value", E, E, kAnyMat);
        kn_ = get("blk.1.ple_norm_key", H);
        qn_ = get("blk.1.ple_norm_query", H);
        cn_ = get("blk.1.ple_norm_conv", H);
        conv_ = get("blk.1.ple_conv1d", 4, H);
    }
}

// The FFN injection survives the router wait. When Poly overlaps the CPU
// experts of one half with the other half's projections, keep both sets.
void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    inject_ += 4 * by;
}

void Qwen4::assign_scratch() {
    Qwen35::assign_scratch();
    const size_t n = buf_rows_;
#if defined(STRATA_GPU_METAL)
    metal_tail_ = fbuf(2 * n);
    if (opt_.metal_balanced)
        score_ = fbuf(size_t(chunk_) * 16 * opt_.max_context);
#endif
    selection_ = fbuf(n * ((opt_.max_context + 3) / 4));
    if (draft_)
        joined_ = fbuf(n * 2 * H);
    norm_ = fbuf(n * H);
    gate_ = fbuf(n * H);
    low_ = fbuf(n * 256);
    inject_ = fbuf(n * 4);
    emb_ = fbuf(n * E);
    value_buf_ = fbuf(n * E);
    gated_ = fbuf(n * H);
}

size_t Qwen4::recurrent_floats() const {
    return Qwen35::recurrent_floats() + history;
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    Qwen35::save_layer(il, pos, dst);
    if (il != 1)
        return;
    const size_t off = Qwen35::recurrent_floats();
    ck(cudaMemcpyAsync(dst + off * sizeof(float), state_ + off, history * sizeof(float), cudaMemcpyDeviceToHost,
                       cs(st_)),
       "save PLE");
}

#if defined(STRATA_GPU_METAL)
namespace {
bool compact_experts(const Layer& l) {
    using T = quant::Type;
    return !l.mixed() && l.h_s_gate.empty() && l.h_s_up.empty() && l.h_s_down.empty() &&
           ((l.gu_type == uint32_t(T::Q4_K) && l.d_type == uint32_t(T::Q5_K)) ||
            (l.gu_type == uint32_t(T::Q5_K) && l.d_type == uint32_t(T::Q6_K)));
}
bool iq3_experts(const Layer& l) {
    using T = quant::Type;
    return !l.mixed() && l.h_s_gate.empty() && l.h_s_up.empty() && l.h_s_down.empty() &&
           ((l.gu_type == uint32_t(T::IQ3_S) && l.d_type == uint32_t(T::IQ4_XS)) ||
            (l.gu_type == uint32_t(T::IQ4_XS) && l.d_type == uint32_t(T::Q4_K)));
}
bool iq2_experts(const Layer& l) {
    using T = quant::Type;
    return !l.mixed() && l.h_s_gate.empty() && l.h_s_up.empty() && l.h_s_down.empty() &&
           ((l.gu_type == uint32_t(T::IQ2_XS) && l.d_type == uint32_t(T::IQ2_S)) ||
            (l.gu_type == uint32_t(T::IQ2_S) && l.d_type == uint32_t(T::IQ3_XXS)));
}
} // namespace
// These three stages share a predicate. Only a fully resident trunk window can leave
// the shared gate and weighted sum pending until layer_tail. Poly invalidates
// all recordings when it changes the cache or moves its scratch buffers.
bool Qwen4::resident_step(const Layer& l, int n) const {
    const bool six = metal_piecewise_ && l.sh_gate.type == uint32_t(quant::Type::Q6_K) && iq2_experts(l);
    const bool eight = l.sh_gate.type == q8 && (compact_experts(l) || (metal_piecewise_ && iq3_experts(l)));
    return (n == 1 || (draft_ && n == 2)) && (!draft_ || &l != &layers_[n_layer_]) && opt_.metal_optimize &&
           !opt_.dump && trunk_cached() && d_slots_ && card_rows() >= n * n_used_ && (six || eight) &&
           l.gate_inp.type == uint32_t(quant::Type::F32) && l.sh_up.type == l.sh_gate.type &&
           l.sh_down.type == l.sh_gate.type && l.gate_inp.scale == 1 && l.sh_gate.scale == 1 && l.sh_up.scale == 1;
}

void Qwen4::clear_arch_graphs() {
    // The draft has its own indirect table outside the trunk. Drop the
    // dependency list before retiring pieces, even if addresses get reused.
    last_draft_slots_.clear();
    if (draft_slots_)
        ck(gpu::metal::register_indirect(draft_slots_, nullptr, 0), "clear draft dependencies");
}

bool Qwen4::metal_submit_after_layer(int il) const {
    // Give Metal the first layer immediately. As the GPU falls behind the
    // encoder, larger batches amortize submission. Keep the last layers
    // together with the output head. No host wait or change to slot ownership.
    return (il == 0 || il == 3 || il == 11 || il == 23) && metal_piecewise_ && opt_.metal_optimize &&
           (iq2_experts(layers_[il]) || (draft_ && (iq3_experts(layers_[il]) || compact_experts(layers_[il]))));
}

bool Qwen4::route_card(int il, int n, int32_t* ids, float* w) {
    if (!metal_piecewise_ || block_pass_ || n_expert_ != 256 || n_used_ != 8 || !iq2_experts(layers_[il]) ||
        !resident_step(layers_[il], n))
        return Qwen35::route_card(il, n, ids, w);
    using A = gpu::metal::Access;
    const A modes[Q4Args::pointers] = {A::R, A::W, A::W};
    const size_t sizes[Q4Args::pointers] = {size_t(n) * 256 * sizeof(float), size_t(n) * 8 * sizeof(int32_t),
                             size_t(n) * 8 * sizeof(float)};
    q4_dispatch(st_, n, Q4Args{{rl_, ids, w}, Q4Op::Inject, n}, "q4_route", 32, false, modes, sizes);
    return true;
}

void Qwen4::moe_shared(const Layer& l, int il, int n) {
    if (!resident_step(l, n))
        return Qwen35::moe_shared(l, il, n);
    lin(l.sh_down, h_, fo_, n);
}

bool Qwen4::metal_decode_experts(const Layer& l, int il, int n, const void* const* table) {
    // Keep Poly’s router picks and its current slot table.
    if (metal_piecewise_ && iq2_experts(l) && resident_step(l, n)) {
        metal_detail::qwen_iq(st_, table, d_ids_, xn_, h_, d_, n * n_used_, unsigned(l.gu2()), clamp_exp_[il],
                              l.gu_type == uint32_t(quant::Type::IQ2_XS));
        return true;
    }
    if (metal_piecewise_ && iq3_experts(l) && resident_step(l, n)) {
        const int rows = n * n_used_;
        metal_detail::qwen_iq3_gate(st_, table, d_ids_, xq_, q8_, rows, clamp_exp_[il],
                                    l.gu_type == uint32_t(quant::Type::IQ3_S));
        const kernels::MmvqIds down{table, d_ids_, l.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_),
                                    1, d_, size_t(n_embd_)};
        kernels::native_mmvq_ids(int(l.d_type), down, rows, n_ff_exp_, n_embd_, st_);
        return true;
    }
    if (!compact_experts(l) || !trunk_cached())
        return false;
    const int rows = n * n_used_;
    const int wide = l.gu_type == uint32_t(quant::Type::Q5_K);
    q4_run(st_, rows * 128, {{table, d_ids_, xn_, h_}, Q4Op::ExpertGate, n, wide, 0, clamp_exp_[il]});
    q4_run(st_, rows * 32, {{table, d_ids_, h_, d_}, Q4Op::ExpertDown, n, wide, int(l.gu2())});
    if (!resident_step(l, n))
        moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    return true;
}

bool Qwen4::metal_decode_product(const Dev& w, const float* x, float* y, int n) {
    if (metal_piecewise_ && w.type == uint32_t(quant::Type::Q6_K) && w.n_in % 256 == 0) {
        constexpr int rows = 8;
        q4_run(st_, (w.n_out + rows - 1) / rows, {{w.p, x, y}, Q4Op::DenseK, n, w.n_out, w.n_in});
        return true;
    }
    if (w.type != q8 || w.n_in % 32)
        return false;
    const int rows = w.n_out <= 640 ? 4 : 8;
    q4_run(st_, n * ((w.n_out + rows - 1) / rows), {{w.p, x, y}, Q4Op::DenseQ8, n, w.n_out, w.n_in});
    return true;
}
#endif

bool Qwen4::mix(const Mix& m, float* r, int n, float* out, const float* add) {
#if defined(STRATA_GPU_METAL)
    // Window::gr_read, using Poly's per-row buffers and optional final injection.
    const bool five = metal_piecewise_ && m.down.type == uint32_t(quant::Type::Q5_K);
    if (opt_.metal_optimize && n <= 2 && (five || m.down.type == q8) && m.up.type == m.down.type &&
        (!m.inject.p || m.inject.type == m.down.type) &&
        m.down.scale == 1 && m.up.scale == 1 && m.inject.scale == 1) {
        q4_run(st_, 4 * n, {{r, fp(m.norm), norm_, add, inject_}, Q4Op::HcNorm, n});
        q4_run(st_, n * (m.inject.p ? 260 : 256),
               {{m.down.p, m.inject.p, norm_, low_, inject_}, Q4Op::HcDown, n, m.inject.p ? 260 : 256, int(five)});
        q4_run(st_, n * 128, {{m.up.p, low_, norm_, out}, Q4Op::HcUp, n, 0, int(five)});
        return false;
    }
#endif
    if (add)
        q4_run(st_, 4 * n, {{r, inject_, add}, Q4Op::Inject, n});
#if !defined(STRATA_GPU_METAL)
    // Strata's Q8 mixer accepts the original GGUF blocks. Apply the previous
    // injection above because Poly reuses its four outputs for the next half.
    const bool packed = m.down.type == q8;
    if (cuda_mix_ && n <= 2 && (packed || m.down.type == uint32_t(quant::Type::BF16)) &&
        m.up.type == m.down.type && (!m.inject.p || m.inject.type == m.down.type) && m.down.scale == 1 && m.up.scale == 1 &&
        m.inject.scale == 1 && q4_cuda::fused_gr_supported(E, 4, 256)) {
        kernels::FusedGrArgs args[2]{};
        for (int i = 0; i < n; ++i) {
            auto& a = args[i];
            a.R = r + i * H;
            a.w_norm = fp(m.norm);
            if (packed) {
                a.q8_down = static_cast<const uint8_t*>(m.down.p);
                a.q8_up = static_cast<const uint8_t*>(m.up.p);
                a.q8_inject = static_cast<const uint8_t*>(m.inject.p);
            } else {
                a.w_down = static_cast<const uint16_t*>(m.down.p);
                a.w_up = static_cast<const uint16_t*>(m.up.p);
            }
            // Strata uses w_inject as the presence flag even for Q8. With
            // q8_inject set, the kernel reads that pointer for the weights.
            a.w_inject = static_cast<const uint16_t*>(m.inject.p);
            a.lo = low_ + i * 256;
            a.rs = gate_ + i * 4;
            a.inject_out = inject_ + i * 4;
            a.mixed = out + i * E;
            if (mix_counts_ && (n == 1 || staged_ids_) && m.inject.p && out == xn_) {
                a.q8_cnt = mix_counts_;
                a.q8_mixed = static_cast<uint8_t*>(xq_) + i * kernels::native_q8_1_bytes(E);
            }
        }
        return q4_cuda::fused_gr_read_multi(args, n, norm_, st_, nullptr, 0);
    }
#endif
    q4_run(st_, 4 * n, {{r, fp(m.norm), norm_}, Q4Op::StreamNorm, n});
    // IQ2's Q5_K down and injection matrices consume the same activation.
    void* shared = nullptr;
    if (cuda_mix_ && n <= 2 && m.inject.p && m.down.type == uint32_t(quant::Type::Q5_K) &&
        m.inject.type == m.down.type) {
        shared = q8_;
        kernels::native_quantize_q8_1(norm_, shared, n * H, 1, st_);
    }
    lin(m.down, norm_, low_, n, shared);
    if (m.inject.p)
        lin(m.inject, norm_, inject_, n, shared);
    q4_run(st_, n, {{low_}, Q4Op::LowSilu, n});
    lin(m.up, low_, gate_, n);
    q4_run(st_, n, {{norm_, gate_, out}, Q4Op::MixStreams, n});
    return false;
}

void Qwen4::gather_row(int32_t token, const float* prev, float* out, bool parallel_heads) {
    uint64_t hash = uint64_t(token) * mult_[0];
    uint64_t hashes[2];
    bool cut = false;
    for (int k = 1; k <= 2; ++k) {
        cut = cut || prev[2 - k] == 248044;
        hash ^= uint64_t(cut ? 248044 : prev[2 - k]) * mult_[k];
        hashes[k - 1] = hash;
    }
    // Each head reads a different mapped row. Let independent page faults overlap
    // without pinning the table or keeping a second copy. Each task owns 128 floats.
    const auto read_head = [&](int h) {
        const auto* row = table_ + (offset_[h] + hashes[h / 8] % vocab_[h]) * row_bytes_;
        for (int j = 0; j < 4; ++j)
            decode_(row + j * row_bytes_ / 4, out + h * 128 + j * 32);
    };
    if (parallel_heads && parallel_ple_ && locked_.empty() && threads() > 1) on_threads(16, read_head);
    else for (int h = 0; h < 16; ++h) read_head(h);
}

#if defined(STRATA_GPU_METAL)
void Qwen4::metal_prepare_tokens(const int32_t* tokens, int n) {
    // Window::run gathers before submission. Engine::run has already waited
    // for the previous call, so read the authoritative history here instead
    // of draining layer zero in ple(). Commit IDs at the usual snapshot cuts.
    const auto* ids = static_cast<const float*>(gpu::host_view(state_ + Qwen35::recurrent_floats() + 9 * H));
    auto* emb = static_cast<float*>(gpu::host_view(emb_));
    auto* tail = static_cast<float*>(gpu::host_view(metal_tail_));
    if (!ids || !emb || !tail) return;
    float prev[2] = {pos_ ? ids[0] : 248044.f, pos_ ? ids[1] : 248044.f};
    for (int i = 0; i < n; ++i) {
        gather_row(tokens[i], prev, emb + size_t(i) * E);
        tail[2 * i] = prev[0] = prev[1];
        tail[2 * i + 1] = prev[1] = float(tokens[i]);
    }
    prepared_ = true;
}
#endif

#if !defined(STRATA_GPU_METAL)
// Match Strata's resident-only dependent launches. The native dispatcher
// checks the GPU, driver, graph edges and STRATA_DF_PDL before opting in.
bool Qwen4::whole_pdl() const {
    return pass_replay_ && !bell_ && all_cached() && kernels::pdl_supported();
}

// Piggyback on run's existing input-buffer wait. Always read the actual
// recurrent state, including after a rejected draft or a conversation swap.
void Qwen4::begin_eval() {
    if (pos_)
        ck(cudaMemcpyAsync(history_, state_ + Qwen35::recurrent_floats() + 9 * H, 2 * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "PLE input history");
    Engine::begin_eval();
    staged_ = true;
}
#endif

// The saved device history stays authoritative across resets and parked requests.
float* Qwen4::prepare_ple(int n, float* ids, float* staging) {
    float prev[2] = {248044, 248044};
#if !defined(STRATA_GPU_METAL)
    if (staged_) {
        staged_ = false;
        if (pos_) std::memcpy(prev, history_, sizeof(prev));
    } else
#endif
    {
        // Layer-major calls can bypass run. Also wait for prior host_ reads at position zero.
        if (pos_) ck(cudaMemcpyAsync(prev, ids, sizeof(prev), cudaMemcpyDeviceToHost, cs(st_)), "PLE history");
        ck(cudaStreamSynchronize(cs(st_)), "PLE history");
    }
    if (!staging) host_.resize(size_t(n) * (E + 2));
    float* rows = staging ? staging : host_.data();
    float* tail = rows + size_t(n) * E;
    if (batch_ple_ && n >= 16 && parallel_ple_ && locked_.empty() && threads() > 1) {
        // Publish both preceding IDs before dispatch. Each worker writes only its own row.
        for (int i = 0; i < n; ++i) {
            tail[2 * i] = i ? tail[2 * i - 1] : prev[1];
            tail[2 * i + 1] = float(tok_[i]);
        }
        on_threads(n, [&](int i) {
            gather_row(tok_[i], i ? tail + 2 * (i - 1) : prev, rows + i * E, false);
        });
    } else {
        for (int i = 0; i < n; ++i) {
            gather_row(tok_[i], prev, rows + i * E);
            tail[2 * i] = prev[0] = prev[1];
            tail[2 * i + 1] = prev[1] = float(tok_[i]);
        }
    }
    if (!staging)
        ck(cudaMemcpyAsync(emb_, rows, size_t(n) * E * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "PLE rows");
    return tail;
}

bool Qwen4::prepare_dynamic_pass(int n) {
    // Only capture a pair with its normal first-row checkpoint. Its address
    // and mask must be invariant for every replay of this two-row graph.
    const bool pair = n == 2 && staged_ids_ && snap_bits_ == 1 && snap_at_ == snap_;
    if (!pass_replay_ || (!pair && (n != 1 || snap_bits_)) || prefetch_k_ > 0 || kv_ring() || (!sparse_batch_ && pos_ + n > 2052) ||
        (!all_cached() && !bell_))
        return false;
    for (int il = 0; il < n_layer_; ++il)
        if (layers_[il].moe && layers_[il].card != 1)
            return false;
    // A pair must snapshot the first history before advancing to the second.
    // Stage both on device so replay never captures a host buffer address.
    float* ids = state_ + Qwen35::recurrent_floats() + 9 * H;
#if !defined(STRATA_GPU_METAL)
    // begin_eval already waited for the previous read of this pinned pair.
    // One launch copies both arrays without staging pageable host transfers.
    float* rows = history_ + 2;
    float* tail = prepare_ple(n, ids, rows);
    copy2(rows, emb_, n * E, tail, pair ? staged_ids_ : ids, 2 * n, st_);
#else
    float* tail = prepare_ple(n, ids);
    ck(cudaMemcpyAsync(pair ? staged_ids_ : ids, tail, 2 * n * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "PLE token IDs");
#endif
    return true;
}

void Qwen4::ple(int n) {
    const size_t off = Qwen35::recurrent_floats();
    float* past = state_ + off;
    float* ids = past + 9 * H;
    const bool prepared = prepared_ || (pass_replay_ && whole_rec_);
    float* tail = prepared ? nullptr : prepare_ple(n, ids);
    prepared_ = false;
    lin(key_, emb_, gate_, n);
    lin(value_, emb_, value_buf_, n);
    q4_run(st_, 4 * n, {{gate_, fp(kn_), gate_}, Q4Op::StreamNorm, n});
    q4_run(st_, 4 * n, {{r_, fp(qn_), norm_}, Q4Op::StreamNorm, n});
    q4_run(st_, 4 * n, {{gate_, norm_, gated_, value_buf_}, Q4Op::PleGate, n});
    q4_run(st_, 4 * n, {{gated_, fp(cn_), norm_}, Q4Op::StreamNorm, n});
    int start = 0, snap = 0;
    for (int i = 0; i < n; ++i) {
        bool keep = i < 32 && (snap_bits_ & (1u << i));
        if (!keep && i != n - 1)
            continue;
        Q4Args conv{{r_ + start * H, norm_ + start * H, gated_ + start * H, fp(conv_), past},
                    Q4Op::PleConv, i + 1 - start};
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_optimize && conv.n >= 9) {
#else
        if (conv.n >= 9) {
#endif
            // All nine history rows come from this segment. Read the old
            // history concurrently, then publish the tail before any snapshot.
#if defined(STRATA_GPU_METAL)
            q4_dispatch(st_, 32 * conv.n, conv, "q4_ple_rows", 256);
#else
            q4_run(st_, 32 * conv.n, conv);
#endif
            ck(cudaMemcpyAsync(past, norm_ + (i - 8) * H, 9 * H * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)), "PLE convolution history");
        } else
            q4_run(st_, 32, conv);
        if (!prepared)
            ck(cudaMemcpyAsync(ids, tail + 2 * i, 2 * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "PLE token IDs");
#if defined(STRATA_GPU_METAL)
        else
            // A host-to-device copy here would wait for the entire stream.
            copy2(metal_tail_ + 2 * i, ids, 2, nullptr, nullptr, 0, st_);
#else
        else if (whole_rec_ && n == 2)
            ck(cudaMemcpyAsync(ids, staged_ids_ + 2 * i, 2 * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "staged PLE token IDs");
#endif
        if (keep)
            ck(cudaMemcpyAsync(snap_at_ + rec_n_ * (snap++) + off, past, history * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)),
               "snapshot PLE");
        start = i + 1;
    }
}

void Qwen4::layer_head(Layer& l, int il, int n) {
    if (il == 1) {
        ple(n);
        dbg("ple", il, r_, H);
    }
    const bool attn_quantized = mix(mixes_[il].attention, r_, n, xn_);
    dbg("hc_attn", il, xn_, E);
    auto& b = blocks_[il];
#if defined(STRATA_GPU_METAL)
    // A rejected second token restores Poly's ordinary snapshot of row zero.
    // Keep the general recurrence for split CPU windows and longer prompts.
    if (opt_.metal_optimize && b.gdn && (n == 1 || (draft_ && n == 2)) && snap_bits_ <= 1 && !rows_of_ &&
        (!draft_ || trunk_cached())) {
        lin(b.wqkv, xn_, proj_, n);
        lin(b.wz, xn_, z_, n);
        lin(b.alpha, xn_, alpha_, n);
        lin(b.beta, xn_, beta_, n);
        float* conv_snap = snap_bits_ ? snap_at_ + (b.past - state_) : nullptr;
        float* state_snap = snap_bits_ ? snap_at_ + (b.s - state_) : nullptr;
        conv4_silu(proj_, b.past, fp(b.conv), qkv_, conv_dim_, n, st_, conv_snap, rec_n_, snap_bits_);
        q4_dispatch(st_, 32,
                    Q4GdnArgs{{qkv_, alpha_, beta_, fp(b.dt), fp(b.a), b.s, z_, fp(b.o_norm), gated_, state_snap}},
                    n == 2 ? "q4_gdn_pair" : "q4_gdn", 512);
        lin(b.wo, gated_, ao_, n);
    } else
#endif
    {
        if (!attn_quantized) kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
#if !defined(STRATA_GPU_METAL)
        // The loader checks Qwen4 geometry. Split sequences and more general
        // snapshot masks still use the ordinary recurrence.
        if (b.gdn && n <= 2 && !rows_of_ && snap_bits_ <= 1) {
            lin_pair(b.wqkv, b.wz, xn_, proj_, z_, n, xq_);
            lin_pair(b.alpha, b.beta, xn_, alpha_, beta_, n, xq_);
            void* packed = fuse_quant_ && b.wo.type == q8 ? q8_ : nullptr;
            qwen4_gdn_decode(proj_, b.past, fp(b.conv), qkv_, alpha_, beta_, fp(b.dt), fp(b.a), b.s,
                             z_, fp(b.o_norm), gated_, n, rms_eps_, st_,
                             snap_bits_ ? snap_at_ + (b.past - state_) : nullptr,
                             snap_bits_ ? snap_at_ + (b.s - state_) : nullptr, packed);
            lin(b.wo, gated_, ao_, n, packed);
        } else
#endif
        if (b.gdn)
            gdn(b, n);
        else
            sparse_attention(il, int(pos_), n);
    }
    dbg(b.gdn ? "gdn" : "qsa", il, ao_, E);
    const bool ffn_quantized = mix(mixes_[il].ffn, r_, n, xn_, ao_);
    dbg("hc_ffn", il, xn_, E);
#if defined(STRATA_GPU_METAL)
    if (resident_step(l, n)) {
        // IQ3 keeps the indexed product’s Q8_1 input and rounding.
        // Their final sum can still share the Compact residual kernel.
        if (iq3_experts(l))
            kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
        const bool pair = n == 2 && (metal_piecewise_ || l.sh_gate.type != q8);
        q4_dispatch(
            st_, pair ? 193 : n * 193,
            Q4SharedArgs{{xn_, l.gate_inp.p, b.sh_gate_inp.p, l.sh_gate.p, l.sh_up.p, rl_, sg_, h_}, clamp_shexp_[il]},
            l.sh_gate.type == q8 ? (pair ? "q4_shared_pair" : "q4_shared")
            : pair               ? "q4_shared_q6_pair"
                                 : "q4_shared_q6",
            128);
        return;
    }
#endif
    if (!ffn_quantized) kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
    // Whole passes route on the GPU. The doorbell supplies any CPU misses,
    // so there is no reason to copy every layer's scores and input to the host.
    if (!whole_rec_ && !batched(l, n))
        moe_router(l, n);
}

void Qwen4::layer_tail(Layer& l, int, int n) {
#if !defined(STRATA_GPU_METAL)
    if (sum_in_tail(l, n)) {
        q4_combine(st_, d_, d_wts_, fo_, sg_, inject_, r_, n);
        return;
    }
#elif defined(STRATA_GPU_METAL)
    if (resident_step(l, n)) {
        q4_dispatch(st_, n * 8, Q4Args{{d_, d_wts_, fo_, sg_, inject_, r_}, Q4Op::Inject, n}, "q4_combine", 256);
        return;
    }
#endif
    q4_run(st_, 4 * n, {{r_, inject_, fo_}, Q4Op::Inject, n});
}
void Qwen4::output_rows(int first, int n, float* h) {
    float* residual = r_ + size_t(first) * H;
    // Verification can reject the second token. Store both pre-head residuals
    // until keep() tells draft_rows which one becomes the next draft input.
    if (draft_)
        ck(cudaMemcpyAsync(hn_ + H, residual, size_t(n) * H * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "MTP residuals");
    mix(head_, residual, n, h);
}

void Qwen4::load_drafter() {
    auto part = [&](const char* name, int in, int out, Want want) {
        return upload(tensor(n_layer_, name), blk(n_layer_, name), in, out, want);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * E, E, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", E, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", H, 1, kF32);
}

void Qwen4::project_draft(int first, int n, bool store_only, int offset) {
    rms_norm(cur_, fp(d_enorm_), emb_, E, n, rms_eps_, st_);
    q4_run(st_, 4 * n, {{hn_ + size_t(first) * H, fp(d_hnorm_), norm_}, Q4Op::StreamNorm, n});
    q4_run(st_, 4 * n, {{emb_, norm_, joined_}, Q4Op::JoinDraft, n});
    // Each stream projects independently. Bound each call by the MMQ scratch row count.
    const int batch = staged_ids_ && n == 1 && buf_rows_ >= 4 ? 4 : n;
    for (int at = 0; at < 4 * n; at += batch)
        lin(d_proj_, joined_ + size_t(at) * 2 * E, r_ + size_t(at) * E, batch);
    if (!mix(mixes_[n_layer_].attention, r_, n, xn_))
        kernels::native_quantize_q8_1(xn_, xq_, n * E, 1, st_);
    sparse_attention(n_layer_, int(pos_) + offset, n, store_only);
}

void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    if (first < n) {
        draft_embeddings(tokens + first, pos_ + first, n - first);
        // A committed draft row only supplies K/V and the sparse index.
        project_draft(first, n - first, draft_card_picks() && !kv_ring(), first);
    }
    ck(cudaMemcpyAsync(hn_, hn_ + size_t(n) * H, H * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "keep MTP residual");
    ahead_pos_ = -1;
}

void Qwen4::draft_step(int32_t token, int i) {
    if (i)
        throw std::logic_error("Qwen4 accepts one draft candidate");
    draft_embeddings(&token, pos_, 1);
    run_draft(resident_draft(), 1);
}

bool Qwen4::joined_draft(const int32_t* tokens) {
#if defined(STRATA_GPU_METAL)
    // Metal submits live positions, including sparse attention. Keep a
    // pair that straddles the dense/sparse boundary on the ordinary path.
    if (!draft_card_picks() || pos_ == 2051) return false;
#else
    if (!pair_plan_enabled() || (!sparse_batch_ && pos_ + 2 > 2052)) return false;
#endif
    if (buf_rows_ < 2 || !resident_draft()) return false;
#if defined(STRATA_GPU_METAL)
    if (trace_draft_ && !traced_join_[pos_ >= 2052]) {
        std::fprintf(stderr, "Qwen4 Metal joined draft at %lld\n", (long long)pos_);
        traced_join_[pos_ >= 2052] = true;
    }
#endif
    draft_embeddings(tokens, pos_, 2);
    run_draft(true, 2);
    return true;
}

bool Qwen4::resident_draft() {
    auto& l = layers_[n_layer_];
    // The draft layer is outside the trunk slot table. Only use its own
    // indirect table while every expert is resident. Refresh after a resize.
#if defined(STRATA_GPU_METAL)
    if (!d_slots_ || card_rows() < n_used_) return false;
#else
    // Past the dense cutoff, replay needs the position-aware sparse path.
    if (!sparse_batch_ && pos_ >= 2052) return false;
#endif
    const bool resident = draft_slots_ && all_cached() && l.slot.size() == size_t(n_expert_) && !kv_ring() &&
                          !opt_.dump && kernels::native_mmvq_ids_supported((int) l.gu_type) &&
                          kernels::native_mmvq_ids_supported((int) l.u_type) &&
                          kernels::native_mmvq_ids_supported((int) l.d_type);
    if (resident && last_draft_slots_ != l.slot) {
        last_draft_slots_ = l.slot;
        h2d(draft_slots_, last_draft_slots_.data(), last_draft_slots_.size() * sizeof(void*));
#if defined(STRATA_GPU_METAL)
        const std::vector<const void*> refs(l.slot.begin(), l.slot.end());
        ck(gpu::metal::register_indirect(draft_slots_, refs.data(), refs.size()),
           "draft expert dependencies");
        if (trace_draft_)
            std::fprintf(stderr, "Qwen4 Metal refreshed draft slots\n");
#endif
    }
    return resident;
}

void Qwen4::run_draft(bool resident, int rows) {
    auto& l = layers_[n_layer_];
    const auto step = [&] {
        // As in Strata's capture_round, both cells populate KV. Only the
        // last row needs the expert block and vocabulary projection.
        project_draft(rows - 1, rows, false, 0);
        if (rows == 2) {
            auto last = [&](float* dst, const float* src, int width) {
                ck(cudaMemcpyAsync(dst, src, size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
                   "select draft row");
            };
            last(hn_, hn_ + 2 * H, H);
            last(r_, r_ + H, H);
            last(inject_, inject_ + 4, 4);
            last(ao_, ao_ + E, E);
        }
        q4_run(st_, 4, {{r_, inject_, ao_}, Q4Op::Inject, 1});
        if (!mix(mixes_[n_layer_].ffn, r_, 1, xn_))
            kernels::native_quantize_q8_1(xn_, xq_, E, 1, st_);
        if (resident) {
            shared_with_router(l, n_layer_, 1, true);
            if (!moe_card(l, n_layer_, 1, false, -1, 0, false, draft_slots_))
                throw std::logic_error("Qwen4 draft router unavailable");
        } else {
            moe_router(l, 1);
            ck(cudaEventRecord((cudaEvent_t)ev_, cs(st_)), "MTP router");
            moe_shared(l, n_layer_, 1);
            tok_ = nullptr;
            if (moe(l, n_layer_, 1)) moe_add(1);
        }
        layer_tail(l, n_layer_, 1);
        mix(draft_head_, r_, 1, xn_);
        lin(output_, xn_, logits_, 1);
        finish_logits(logits_, 1);
    };
    if (resident) {
        tok_ = nullptr;
#if defined(STRATA_GPU_METAL)
        step();
#else
        replay_resident_draft(step, rows);
#endif
        stats_.gpu_experts += n_used_;
    } else step();
}

#if !defined(STRATA_GPU_METAL)
bool Qwen4::paired_products(const Layer& l, int il, int n, const void* const* slots) {
    if (!pair_plan_ || n_used_ != 8 || n_ff_exp_ != 512 || l.mixed() || !std::isinf(clamp_exp_[il]) || !l.h_s_gate.empty() ||
        !l.h_s_up.empty() || !l.h_s_down.empty() || !kernels::native_expert_supported(l.gu_type, l.d_type, E, 512))
        return false;
    const auto layout = kernels::native_expert_layout(l.gu_type, l.d_type, E, 512);
    if (layout.tail_off || layout.up_off != l.gu_bytes || layout.down_off != l.gu2() ||
        layout.bytes != l.gu2() + l.d_bytes) return false;
    auto* p = static_cast<Q4PairPlan*>(pair_plan_);
    const unsigned bit = il == n_layer_ ? 1u : unsigned(n) << 1;
    if (!(traced_groups_ & bit)) {
        traced_groups_ |= bit;
        if (std::getenv("STRATA_POLY_QWEN4_TRACE"))
            std::fprintf(stderr, "Qwen4 grouped experts layer=%d rows=%d\n", il, n);
    }
    q4_plan_pair(st_, p, slots, d_ids_, n * 8);
    kernels::native_expert_grouped(layout, p->ptr, p->start, &p->count, p->dst, p->token, n * 8, n * 8,
                                   xq_, pair_scratch_, d_, st_);
    return true;
}
#endif

void Qwen4::alloc_caches() {
    Qwen35::alloc_caches();
#if !defined(STRATA_GPU_METAL)
    history_ = static_cast<float*>(hmalloc((2 + 2 * (E + 2)) * sizeof(float), "Qwen4 history and PLE pair"));
    // One cell per page maps Strata's reader directly onto Poly's [cell,head,dim]
    // buffers. Reuse score_ for split attention, including after cache resizing.
    const auto shape = core::qsa_shapes(core::kQwen4Geometry);
    const char* sparse = std::getenv("STRATA_POLY_QWEN4_CUDA_SPARSE");
    if (cuda_attention_ && (!sparse || std::strcmp(sparse, "0")) && opt_.max_context > 2052 &&
        !kv_ring() && !codes_read() && shape.n_head == 16 && shape.n_head_kv == 2 && shape.head_dim == 256) {
        const size_t capacity = size_t(chunk_) * 16 * opt_.max_context;
        const size_t rows = capacity / kernels::qsa_decode_attn_scratch_floats(2052, shape);
        if (rows >= 2) {
            sparse_batch_ = int(std::min<size_t>(rows, 64));
            pages_ = static_cast<int*>(dmalloc(opt_.max_context * sizeof(int), "Qwen4 KV page indices"));
            cells_ = static_cast<int*>(dmalloc(sparse_batch_ * 2052 * sizeof(int), "Qwen4 selected cells"));
            steps_ = static_cast<int*>(dmalloc(sparse_batch_ * 4 * sizeof(int), "Qwen4 sparse positions"));
            q4_pages(st_, pages_, int(opt_.max_context));
            std::fprintf(stderr, "Qwen4 %s sparse attention: live positions, %d scratch rows\n",
                         kQwen4BackendLabel, sparse_batch_);
        }
    }
#endif
    if (draft_card_picks()) {
#if !defined(STRATA_GPU_METAL)
        if (group_pairs_) {
            pair_plan_ = dmalloc(sizeof(Q4PairPlan), "Qwen4 expert groups");
            pair_scratch_ = dmalloc(kernels::native_expert_scratch_bytes(16, 512), "Qwen4 grouped products");
        }
#endif
        draft_slots_ = static_cast<void**>(dmalloc(n_expert_ * sizeof(void*), "Qwen4 draft slots"));
#if !defined(STRATA_GPU_METAL)
        staged_ids_ = static_cast<float*>(dmalloc(4 * sizeof(float), "Qwen4 verification histories"));
#endif
    }
    if (fuse_quant_) {
        // One counter per Q8 block. Strata's last writer resets each counter.
        constexpr size_t bytes = E / 32 * sizeof(unsigned);
        mix_counts_ = static_cast<unsigned*>(dmalloc(bytes, "Qwen4 mixer counters"));
        ck(cudaMemsetAsync(mix_counts_, 0, bytes, cs(st_)), "Qwen4 mixer counters");
    }
    for (size_t il = 0; il < index_.size(); ++il)
        if (!blocks_[il].gdn)
            index_[il].rows = static_cast<float*>(kv_alloc(256 * sizeof(float), 1));
}

size_t Qwen4::card_row_bytes() const {
    return Qwen35::card_row_bytes() + size_t(n_attn_) * 256 * sizeof(float);
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    Qwen35::save_card_rows(first, n, dst);
    dst += n * Qwen35::card_row_bytes();
    for (auto& idx : index_)
        if (idx.rows && n) {
            ck(cudaMemcpy(dst, idx.rows + first * 256, n * 256 * sizeof(float), cudaMemcpyDeviceToHost), "save QSA");
            dst += n * 256 * sizeof(float);
        }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    Qwen35::load_card_rows(src, from, count, first, n);
    src += count * Qwen35::card_row_bytes();
    for (auto& idx : index_)
        if (idx.rows && n) {
            ck(cudaMemcpy(idx.rows + first * 256, src + (first - from) * 256 * sizeof(float), n * 256 * sizeof(float),
                          cudaMemcpyHostToDevice),
               "load QSA");
            src += count * 256 * sizeof(float);
        }
}

bool Qwen4::replay_head(int il, int n) const {
    return layers_[il].fixed || (cuda_attention_ && !blocks_[il].gdn && kv_ring() == 0 &&
                                 (sparse_batch_ || pos_ + n <= 2052));
}

int Qwen4::head_key(int il, int n) const {
    // Dense and sparse graphs share a power-of-two room at the cutoff.
    // Separate them for layer, whole-window and draft replay, also on rewind.
    return Qwen35::head_key(il, n) + int(sparse_batch_ && !blocks_[il].gdn && pos_ + n > 2052);
}

void Qwen4::sparse_attention(int il, int pos, int n, bool store_only) {
    auto& idx = index_[il];
    auto& b = blocks_[il];
    lin(idx.k, xn_, low_, n, xq_);
    const void* position = recording_ && cuda_attention_ ? at_ : nullptr;
    q4_run(st_, n, {{low_, idx.rows, nullptr, nullptr, nullptr, position}, Q4Op::StoreIndex, n, pos});
    // Only a fourth key completes a pool. Keep storing every raw key for rollback.
    // A recorded window can complete a pool on a later replay.
    if (position || (pos + n) / 4 != pos / 4)
        q4_run(st_, n,
               {{idx.rows, fp(idx.kn), nullptr, nullptr, nullptr, position}, Q4Op::PoolIndex, n, pos, 0, theta_scale_});
    // Accepted rows and prompt rows only populate the next draft's caches.
    if (store_only) return attn_store(b, pos, n);
    const int stride = pos + n, pools = ((position && sparse_batch_ ? room(n) : stride) + 3) / 4;
    const bool sparse = stride > 2052;
#if defined(STRATA_GPU_METAL)
    // Reuse the score matrix for partial softmax rows. Short contexts use
    // contiguous ranges. Long contexts also need the 512 selected pool IDs.
    const auto tiles_at = [](int position) { return std::min(64, position / 32 + 1); };
    const int tiles = tiles_at(stride - 1);
    const size_t parts = size_t(16) * tiles * 258;
    const size_t capacity = size_t(chunk_) * 16 * opt_.max_context;
    // Tile sparse prefill into the existing scratch space. A large batch
    // spanning the cutoff still uses the general causal mask.
    const int fit = int(std::min<size_t>(n, capacity / (parts + (sparse ? 512 : 0))));
    const bool split = opt_.metal_optimize && fit > 0 && (n <= 2 || (sparse && pos >= 2052));
    if (!sparse && !split)
#else
    if (!sparse)
#endif
        return attn(b, il, pos, n);
    if (sparse) {
        lin(idx.q, xn_, norm_, n, xq_);
        head_norm_rope(norm_, 128, fp(idx.qn), gate_, 128, 4, 64, theta_scale_, pos, n, rms_eps_, st_,
                       nullptr, nullptr, 1, position ? at_ + 1 : nullptr);
        q4_run(st_, n * pools, {{gate_, idx.rows, selection_, nullptr, nullptr, position}, Q4Op::ScorePools, n, pos, pools});
#if defined(STRATA_GPU_METAL)
        if (!split)
#else
        if (!sparse_batch_)
#endif
            q4_run(st_, n, {{selection_}, Q4Op::SelectPools, n, pos, pools});
    }
    lin(b.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 512, fp(b.q_norm), q_, 256, 16, 64, theta_scale_, pos, n, rms_eps_, st_,
                   nullptr, nullptr, 1, position ? at_ + 1 : nullptr);
    attn_store(b, pos, n);
    int batch = sparse_batch_ ? sparse_batch_ : chunk_;
#if defined(STRATA_GPU_METAL)
    // At a tile or sparsity boundary, each verification row must use the
    // same reduction order it would have used as a single accepted token.
    if (split) batch = fit;
    if (split && (tiles_at(pos) != tiles || (pos < 2052 && sparse)))
        batch = 1;
#endif
    const bool quantized = opt_.kv_format == KvFmt::kQ8_0;
    const void* keys = quantized ? static_cast<const void*>(b.k_codes) : b.keys;
    const void* vals = quantized ? static_cast<const void*>(b.v_codes) : b.vals;
    const auto* ks = quantized ? b.k_scales : nullptr;
    const auto* vs = quantized ? b.v_scales : nullptr;
    for (int at = 0; at < n; at += batch) {
        int m = std::min(n - at, batch);
#if !defined(STRATA_GPU_METAL)
        if (sparse_batch_) {
            auto shape = core::qsa_shapes(core::kQwen4Geometry);
            shape.page_size = 1;
            kernels::QsaAttnPools kv{};
            kv.k_pool = reinterpret_cast<const uint16_t*>(b.keys);
            kv.v_pool = reinterpret_cast<const uint16_t*>(b.vals);
            kv.page_table = pages_;
            // Recorded calls have at most two rows, so the live base needs no tile offset.
            q4_cells(st_, selection_ + size_t(at) * pools, pools, position ? at_ : nullptr,
                     pos + at, m, cells_, steps_);
            // The tensor-core reduction can round differently. Keep single-token
            // decode and draft verification on the original kernel.
            if (prompt_mma_ && n > 2 &&
                q4_cuda::qsa_prompt_attn_batch(q_ + at * 4096, kv, cells_, steps_, 2052, shape,
                                              att_ + at * 4096, m, st_)) {
                if (!prompt_mma_logged_) {
                    std::fprintf(stderr, "Qwen4 %s: prompt MMA active\n", kQwen4BackendLabel);
                    prompt_mma_logged_ = true;
                }
                continue;
            }
            q4_cuda::qsa_decode_attn_batch(q_ + at * 4096, kv, cells_, steps_, 2052, shape,
                                          score_, att_ + at * 4096, m, st_);
            continue;
        }
#endif
#if defined(STRATA_GPU_METAL)
        if (split) {
            const int count = tiles_at(pos + at);
            float* selected = pos + at >= 2052 ? score_ + parts * m : nullptr;
            if (selected)
                q4_run(st_, m, {{selection_ + size_t(at) * pools, selected}, Q4Op::CompactPools, m, pos + at, pools});
            q4_run(st_, m * 16 * count,
                   {{q_ + at * 4096, keys, vals, selected, score_, ks, vs}, Q4Op::PartialValues, m, pos + at, count});
            q4_run(st_, m * 16, {{score_, att_ + at * 4096, qg_ + at * 8192 + 256}, Q4Op::MergeValues, m, 0, count});
            continue;
        }
#endif
        q4_run(st_, m * 16 * ((stride + 7) / 8),
               {{q_ + at * 4096, keys, selection_ + at * pools, score_, nullptr, ks}, Q4Op::ScoreKeys, m, pos + at, stride});
        q4_run(st_, m * 16, {{score_, vals, att_ + at * 4096, nullptr, nullptr, vs}, Q4Op::SumValues, m, pos + at, stride});
    }
#if !defined(STRATA_GPU_METAL)
    if (fuse_quant_ && n <= 2 && b.wo.type == q8) {
        qwen4_gate_q8(att_, qg_ + 256, q8_, n * 4096, st_);
        return lin(b.wo, att_, ao_, n, q8_);
    }
#elif defined(STRATA_GPU_METAL)
    if (!split)
#endif
        mul_sigmoid(att_, qg_ + 256, 256, n * 16, 512, false, st_);
    lin(b.wo, att_, ao_, n);
}
} // namespace strata::poly

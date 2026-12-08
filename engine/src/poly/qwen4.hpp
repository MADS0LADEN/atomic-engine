#pragma once
#include "qwen35.hpp"

namespace strata::poly {
class Qwen4 final : public Qwen35 {
  public:
    ~Qwen4() override;
#if !defined(STRATA_GPU_METAL)
    static bool cuda_defaults(const Shards&, Options&);
    static void seed_profile(std::vector<int64_t>& counts, size_t layers);
#endif
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t, int64_t, uint8_t*) override;
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override;
    bool sees() const override { return false; }

  private:
    bool hyper_connections() const override { return true; }
    bool uses_output_norm() const override { return false; }
    int streams() const override { return 4; }
    int widest() const override { return 8192; }
    int guess_vocab() const override { return n_vocab_; }
    void load_geometry() override;
    void begin_pass() override;
    void load_layer(int) override;
    void alloc_caches() override;
#if defined(STRATA_GPU_METAL)
    bool route_card(int, int, int32_t*, float*) override;
    bool trace_draft_ = false, traced_join_[2] = {};
    void clear_arch_graphs() override;
    bool metal_submit_after_layer(int) const override;
    bool resident_step(const Layer&, int) const;
    bool sum_in_tail(const Layer& l, int n) const override { return resident_step(l, n); }
    void moe_shared(const Layer&, int, int) override;
    void reset_call() override { prepared_ = false; } // Discard an unused lookup after an interrupted call.
    float* metal_tail_ = nullptr;
    void metal_prepare_tokens(const int32_t*, int) override;
    bool metal_decode_experts(const Layer&, int, int, const void* const*) override;
    bool metal_decode_product(const Dev&, const float*, float*, int) override;
#else
    // Only a whole pass runs the shared, routed and residual work together.
    // CPU misses must be added to fo_ before the residual update.
    bool sum_in_tail(const Layer&, int n) const override { return whole_rec_ && !bell_ && n <= 2; }
    void moe_shared(const Layer& l, int il, int n) override {
        shared_with_router(l, il, n, whole_rec_, sum_in_tail(l, n), fuse_quant_ && n <= 2);
    }
#endif
    void sparse_attention(int, int, int, bool store_only = false);
    struct Index {
        Dev q, k, qn, kn;
        float* rows = nullptr;
    };
    std::vector<Index> index_;
    float* selection_;
    void shift_rows(ptrdiff_t) override;
    void assign_scratch() override;
    void layer_head(Layer&, int, int) override;
    void layer_tail(Layer&, int, int) override;
    void output_rows(int, int, float*) override;
    size_t recurrent_floats() const override;
    void save_layer(int, int64_t, uint8_t*) override;
    struct Mix {
        Dev norm, down, up, inject;
    };
    struct Pair {
        Mix attention, ffn;
    };
    std::vector<Pair> mixes_;
    Mix head_, draft_head_;
    int draft_width() const override { return 8192; }
    float* draft_output() override { return xn_; }
    void load_drafter() override;
    void draft_rows(const int32_t*, int, int) override;
    void draft_step(int32_t, int) override;
    void project_draft(int first, int n, bool store_only, int offset);
    bool resident_draft();
    bool joined_draft(const int32_t*) override;
    void run_draft(bool resident, int rows);
    void** draft_slots_ = nullptr;
    std::vector<uint8_t*> last_draft_slots_;
    float* joined_ = nullptr;
    Dev key_, value_, kn_, qn_, cn_, conv_;
    const uint8_t* table_ = nullptr;
    std::vector<std::pair<void*, uint64_t>> locked_;
    size_t row_bytes_ = 0;
    void (*decode_)(const uint8_t*, float*) = nullptr;
    uint64_t mult_[3], vocab_[16], offset_[16];
    std::vector<float> host_;
    float *norm_, *gate_, *low_, *inject_, *emb_, *value_buf_, *gated_;
    bool parallel_ple_ = false;
    bool batch_ple_ = false;
    bool prepare_dynamic_pass(int n) override;
    bool bells() const override { return pass_replay_; }
    bool draft_card_picks() const override {
#if defined(STRATA_GPU_METAL)
        return draft_ && metal_piecewise_ && opt_.metal_optimize && !opt_.dump;
#else
        return pass_replay_ && draft_;
#endif
    }
#if !defined(STRATA_GPU_METAL)
    bool paired_products(const Layer&, int, int, const void* const*) override;
    unsigned traced_groups_ = 0;
    void* pair_plan_ = nullptr;
    void* pair_scratch_ = nullptr;
    bool pair_plan_enabled() const { return pair_plan_ != nullptr; }
#else
    bool pair_plan_enabled() const { return false; }
#endif
    bool paired_bells() const override { return pass_replay_ && draft_ && opt_.defer_rank < 0; }
    float* staged_ids_ = nullptr;
    bool pass_replay_ = false, fuse_quant_ = false;
    unsigned* mix_counts_ = nullptr;
    float* prepare_ple(int n, float* ids, float* staging = nullptr);
    bool mix(const Mix&, float*, int, float*, const float* add = nullptr);
    void gather_row(int32_t, const float*, float*, bool parallel_heads = true);
    bool replay_head(int il, int n) const override;
    int head_key(int il, int n) const override;
    bool group_pairs_ = false;
#if !defined(STRATA_GPU_METAL)
    float* history_ = nullptr;
    bool staged_ = false;
    void reset_call() override { staged_ = false; } // Layer-major reads bypass begin_eval.
    void begin_eval() override;
    bool whole_pdl() const override;
#endif
    int sparse_batch_ = 0;
    bool prompt_mma_ = false, prompt_mma_logged_ = false;
    int *pages_ = nullptr, *cells_ = nullptr, *steps_ = nullptr;
    bool cuda_attention_ = false, cuda_mix_ = false, expand_mix_ = false;
    bool prepared_ = false;
    void ple(int);
};
} // namespace strata::poly

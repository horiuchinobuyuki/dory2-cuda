#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "d2c/config.hpp"
#include "d2c/kv_cache.hpp"
#include "d2c/lora.hpp"

namespace d2c {

enum class PriorityTier : int {
    InteractiveHigh = 0,
    Interactive     = 1,
    InteractiveLow  = 2,
    Batch           = 3,
    Background      = 4,
};

inline bool is_interactive_tier(PriorityTier t) {
    return t == PriorityTier::InteractiveHigh ||
           t == PriorityTier::Interactive ||
           t == PriorityTier::InteractiveLow;
}

const char* tier_name(PriorityTier t);
PriorityTier parse_tier(const std::string& s);

struct SamplingConfig {
    float temperature = 1.0f;
    float top_p = 0.95f;
    int top_k = 0;
    int max_tokens = 1024;          // Thinking-off default ~1K; Thinking-on overridden by workload
    bool enable_thinking = true;
    bool ignore_eos = false;
    uint64_t seed = 0;
    bool has_seed = false;
    int num_loops = 2;              // Per-request dynamic loop count (1..4); recommended default K=2
    int speculative_draft_loops = 0; // 0 = engine default, 1 = self-speculative loop_draft when num_loops > 1
    bool adaptive_draft = false;     // dynamic D in [2..7] based on EMA acceptance rate
    std::vector<std::string> stop_sequences;
};

// Adaptive Self-Speculative Draft Horizon Controller (D in [min_d..max_d], default [2..7])
// Adjusts draft length D dynamically from recent EMA acceptance rate to maximize net tok/s.
class AdaptiveDraftController {
public:
    AdaptiveDraftController(int initial_d = 3, int min_d = 2, int max_d = 7, double ema_alpha = 0.30)
        : cur_d_(std::clamp(initial_d, min_d, max_d)),
          min_d_(min_d),
          max_d_(max_d),
          ema_alpha_(ema_alpha) {}

    int current_d() const { return cur_d_; }
    double ema_accept_rate() const { return ema_accept_; }
    int min_d() const { return min_d_; }
    int max_d() const { return max_d_; }

    int update(int num_accepted, int num_drafted) {
        if (num_drafted <= 0) return cur_d_;
        double rate = static_cast<double>(std::clamp(num_accepted, 0, num_drafted)) /
                      static_cast<double>(num_drafted);
        ema_accept_ = (1.0 - ema_alpha_) * ema_accept_ + ema_alpha_ * rate;

        if (ema_accept_ >= 0.85 || (ema_accept_ >= 0.80 && num_accepted == num_drafted)) {
            cur_d_ = std::min(max_d_, cur_d_ + 1);
        } else if (num_accepted == 0 || ema_accept_ <= 0.65) {
            cur_d_ = std::max(min_d_, cur_d_ - 1);
        }
        return cur_d_;
    }

    void reset(int initial_d = 3) {
        cur_d_ = std::clamp(initial_d, min_d_, max_d_);
        ema_accept_ = 0.78;
    }

private:
    int cur_d_ = 3;
    int min_d_ = 2;
    int max_d_ = 7;
    double ema_alpha_ = 0.30;
    double ema_accept_ = 0.78;
};

enum class SeqState {
    Waiting,
    Running,
    SwappedOut,
    Finished,
    Cancelled,
};

struct SequenceRequest {
    uint64_t id = 0;
    PriorityTier tier = PriorityTier::Interactive;
    std::string adapter_name;
    uint32_t adapter_id = 0;
    uint64_t adapter_ns = 0;

    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> output_tokens;
    SamplingConfig sampling;

    SeqState state = SeqState::Waiting;
    int32_t gdp_slot = -1;
    int32_t matched_gdp_checkpoint = -1;
    int computed_tokens = 0;
    int cached_prefix_tokens = 0;
    int prefill_loops = 0;         // 0 = full-K; 1..num_loops-1 = Split-K prefix loops
    int prefill_tail_tokens = 0;   // Tail tokens evaluated at full sampling.num_loops
    int matched_prefix_loops = 0;  // K namespace that matched_gdp_checkpoint belongs to
    bool cross_k_matched = false;  // Matched from another K in LastLoop mode (do not pollute target K ns)
    bool prefill_ckpt_saved = false;
    bool split_k_cloned = false;
    std::vector<int> pending_ckpt_positions; // multi-level 8K/16K/32K/64K/128K/192K+final GDP ckpts
    size_t next_ckpt_idx = 0;
    std::vector<int32_t> kv_blocks;
    std::vector<int32_t> host_swap_blocks;
    std::string finish_reason = "length";

    std::chrono::steady_clock::time_point arrival_time;
    std::function<void(int32_t token_id, bool finished, const std::string& finish_reason)> on_token;
};

struct SchedulerConfig {
    int max_active_seqs = 32;
    int max_step_tokens = 4096;
    int interactive_prefill_chunk = 2048;
    int max_ctx = 32768;
    int max_loops = 4;
    bool enable_prefix_cache = true;
    bool enable_cross_k_prefix_cache = false; // Opt-in approximate cross-K reuse in LastLoop mode (default false for 100% exact parity)
    bool enable_host_swap = true;
    bool enable_loop_draft = true;
    int loop_draft_loops = 1;
    int num_speculative_tokens = 3;
};

struct ScheduledTokenSlice {
    std::shared_ptr<SequenceRequest> seq;
    int start_pos = 0;
    int num_tokens = 0;
    int num_loops = 2;
    uint32_t adapter_id = 0;
    bool is_decode = false;
    bool needs_logits = false;
    bool use_loop_draft = false;
    int draft_loops = 1;
    int num_spec_tokens = 0;
};

struct SwapOp {
    uint64_t seq_id = 0;
    bool is_swap_in = false;
    int32_t gdp_slot = -1;
    int num_loops = 2;
    std::vector<int32_t> gpu_blocks;
    std::vector<int32_t> host_blocks;
};

struct StepPlan {
    std::vector<ScheduledTokenSlice> slices;
    std::vector<SwapOp> swap_ops;
    LoraBatchPlan lora_plan;
    int total_tokens = 0;
    int batch_max_loops = 1; // Drives CUDA Graph variant selection (1..4)
    bool has_loop_draft_candidates = false;
    int preemptions_this_step = 0;
};

struct SchedulerStats {
    int waiting = 0;
    int running = 0;
    int swapped_out = 0;
    uint64_t total_steps = 0;
    uint64_t total_preemptions = 0;
};

class Dory2Scheduler {
public:
    Dory2Scheduler() = default;

    void init(const SchedulerConfig& cfg, Dory2HybridCacheManager* cache, MultiLoraRegistry* lora);
    uint64_t submit(std::shared_ptr<SequenceRequest> req);
    bool cancel(uint64_t req_id);
    StepPlan schedule_next_step();
    void on_step_complete(const StepPlan& plan,
                          const std::vector<int32_t>& sampled_tokens,
                          const std::vector<int>& eos_ids);
    void on_spec_decode_complete(std::shared_ptr<SequenceRequest> seq,
                                 const std::vector<int32_t>& emitted_tokens,
                                 const std::vector<int>& eos_ids);
    bool ensure_seq_kv_capacity(std::shared_ptr<SequenceRequest> seq, int target_tokens);

    bool has_pending_work() const;
    SchedulerStats stats() const;

private:
    bool preempt_one_lower_tier(PriorityTier requester, StepPlan& plan);
    bool ensure_kv_blocks(SequenceRequest& seq, int target_tokens, StepPlan& plan);
    void finish_sequence(std::shared_ptr<SequenceRequest> seq, const std::string& reason);

    SchedulerConfig cfg_;
    Dory2HybridCacheManager* cache_ = nullptr;
    MultiLoraRegistry* lora_ = nullptr;

    mutable std::mutex mu_;
    uint64_t next_id_ = 1;
    std::vector<std::shared_ptr<SequenceRequest>> waiting_;
    std::vector<std::shared_ptr<SequenceRequest>> running_;
    std::vector<std::shared_ptr<SequenceRequest>> swapped_;
    uint64_t total_steps_ = 0;
    uint64_t total_preemptions_ = 0;
};

} // namespace d2c

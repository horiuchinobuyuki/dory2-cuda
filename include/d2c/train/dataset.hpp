#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "d2c/tokenizer.hpp"

namespace d2c::train {

struct SftSample {
    std::vector<int32_t> input_ids;    // [L]
    std::vector<int32_t> labels;       // [L], -100 = masked
    std::vector<float>   ref_logprobs; // optional [loss_tokens]
    int32_t loss_tokens = 0;
};

struct PackedSftBatch {
    std::vector<int32_t> input_ids;    // [T]
    std::vector<int32_t> labels;       // [T]
    std::vector<int32_t> position_ids; // [T]
    std::vector<int32_t> doc_ids;      // [T] prevents cross-doc attention / GDP bleed
    std::vector<int8_t>  branch_ids;   // [T] 0 = shared prefix (or standalone), 1..127 = branches
    std::vector<float>   ref_logprobs; // [T]
    bool has_ref_logp = false;
    std::vector<int32_t> cu_seqlens;   // [num_docs + 1]
    int32_t total_tokens = 0;
    int32_t effective_tokens = 0;
    int32_t total_loss_tokens = 0;

    // Exact helper: can query q attend to key k inside this packed batch?
    bool can_attend(int32_t q, int32_t k) const;
};

struct DpoSample {
    std::vector<int32_t> chosen_ids;
    std::vector<int32_t> rejected_ids;
    int32_t prompt_len = 0;
    bool has_ref_logp = false;
    float ref_chosen_logp = 0.0f;
    float ref_rejected_logp = 0.0f;
    std::vector<float> ref_tok_logp; // Optional cached per-valid-token ref logps (for --precompute-ref + KL!)
};

// Prefix-Sharing Tree DPO item:
//   [ shared_prefix (L_p, branch=0) | chosen_suffix (L_c, branch=1) | rejected_suffix (L_r, branch=2) ]
//
// Exact for BOTH NoPE Full Attention (tree-causal mask) AND Gated DeltaProduct (GDP):
//   - Forward GDP runs prefix [0..L_p) once, snapshots (conv_state, ssm_state) at L_p,
//     then runs chosen [L_p..L_p+L_c) and rejected [L_p+L_c..L_p+L_c+L_r) from that snapshot!
//   - Backward GDP runs rejected & chosen reverse passes back to L_p, sums (d_conv_state, d_ssm_state),
//     then runs prefix reverse pass [L_p-1..0]!
struct PrefixSharedDpoItem {
    std::vector<int32_t> packed_ids;   // [L_p + L_c + L_r]
    std::vector<int32_t> labels;       // [L_p + L_c + L_r], -100 on prefix & branch ends
    std::vector<int32_t> position_ids; // [L_p + L_c + L_r]
    std::vector<int8_t>  branch_ids;   // 0 = prefix, 1 = chosen, 2 = rejected
    int32_t prefix_len = 0;
    int32_t chosen_len = 0;
    int32_t rejected_len = 0;
    int32_t chosen_loss_tokens = 0;
    int32_t rejected_loss_tokens = 0;
    bool has_ref_logp = false;
    float ref_chosen_logp = 0.0f;
    float ref_rejected_logp = 0.0f;
    std::vector<float> ref_tok_logp; // Optional cached per-valid-token ref logps (for --precompute-ref + KL!)

    bool can_attend(int32_t q, int32_t k) const;
};

PrefixSharedDpoItem build_prefix_shared_dpo(const DpoSample& sample, int32_t max_seq_len);

std::vector<PackedSftBatch> pack_sft_samples(
    const std::vector<SftSample>& samples,
    int32_t max_tokens_per_batch,
    int32_t max_prefix_branches = 8,
    int32_t min_shared_prefix = 64);

std::vector<SftSample> load_sft_jsonl(
    const std::string& path,
    const Tokenizer& tokenizer,
    int32_t max_seq_len,
    bool train_all_assistant_turns = false,
    bool enable_thinking = false);

std::vector<DpoSample> load_dpo_jsonl(
    const std::string& path,
    const Tokenizer& tokenizer,
    int32_t max_seq_len,
    bool enable_thinking = false);

} // namespace d2c::train

#pragma once

#if D2C_USE_CUDA

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace d2c::train::cuda {

// Segment descriptor for packed SFT docs & Prefix-Sharing Tree DPO/SFT in GDP!
// Forward runs segments in topological order (parent prefix before child branches);
// Backward runs segments in reverse topological order (child branches accumulate d_init_state into parent slot).
struct GdpSegmentDesc {
    int32_t tok_start = 0;       // Start token index in packed batch
    int32_t tok_len = 0;         // Number of tokens in this segment
    int32_t parent_tok_end = -1; // For Conv1d (k=4): last token index of parent prefix (-1 if root/new doc)
    int32_t init_state_slot = -1;// SSM initial state slot (-1 = zeros)
    int32_t save_state_slot = -1;// SSM final state slot to save (-1 = don't save)
    int32_t ckpt_offset = 0;     // Starting checkpoint index in d_ssm_ckpts
};

// ============================================================================
// 1. General Elementwise / Norm / Loop / Optimizer Backward Kernels (backward_ops.cu)
// ============================================================================

void launch_rmsnorm_fwd_train_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* y, float* rstd,
    int T, int H, float eps, cudaStream_t stream);

void launch_rmsnorm_bwd_bf16(
    const __nv_bfloat16* dy, const __nv_bfloat16* x, const __nv_bfloat16* w, const float* rstd,
    __nv_bfloat16* dx, int T, int H, bool accumulate_dx, cudaStream_t stream);

void launch_relu2_bwd_bf16(
    const __nv_bfloat16* dy, const __nv_bfloat16* pre_relu2,
    __nv_bfloat16* dx, int numel, cudaStream_t stream);

void launch_loop_film_fwd_train_bf16(
    const __nv_bfloat16* normed, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    __nv_bfloat16* y_film, int T, int H, cudaStream_t stream);

void launch_loop_adapter_gate_mul_bf16(
    __nv_bfloat16* mid, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    int T, int H, int R, cudaStream_t stream);

void launch_loop_film_bwd_bf16(
    const __nv_bfloat16* dy_film, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    __nv_bfloat16* d_normed, int T, int H, cudaStream_t stream);

void launch_gated_residual_fwd_train_bf16(
    __nv_bfloat16* hidden, const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    int T, int H, cudaStream_t stream);

void launch_gated_residual_bwd_bf16(
    const __nv_bfloat16* d_hidden, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    __nv_bfloat16* d_mixer_out, int T, int H, cudaStream_t stream);

void launch_loop_seam_fwd_train_bf16(
    const __nv_bfloat16* loop_input, const __nv_bfloat16* input_h,
    const __nv_bfloat16* entry_norm_w,
    const __nv_bfloat16* seam_table, int seam_row,
    __nv_bfloat16* x_out, float* rstd_out,
    int T, int H, float eps, cudaStream_t stream);

void launch_loop_seam_bwd_bf16(
    const __nv_bfloat16* dx_out, const __nv_bfloat16* loop_input,
    const __nv_bfloat16* entry_norm_w,
    const __nv_bfloat16* seam_table, int seam_row, const float* rstd,
    __nv_bfloat16* d_loop_input, __nv_bfloat16* d_input_h,
    int T, int H, cudaStream_t stream);

void launch_state_update_fwd_train_bf16(
    const __nv_bfloat16* state, const __nv_bfloat16* x, const __nv_bfloat16* gate_lin,
    const __nv_bfloat16* b_su, const float* base_alpha_raw,
    const __nv_bfloat16* seam_table, int seam_row,
    __nv_bfloat16* new_state, float* saved_alpha,
    int T, int H, cudaStream_t stream);

void launch_state_update_bwd_bf16(
    const __nv_bfloat16* d_new_state, const __nv_bfloat16* state, const __nv_bfloat16* x,
    const float* base_alpha_raw, const __nv_bfloat16* seam_table, int seam_row,
    const float* saved_alpha,
    __nv_bfloat16* d_state, __nv_bfloat16* d_x, __nv_bfloat16* d_gate_lin,
    int T, int H, cudaStream_t stream);

void launch_add_bf16(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int numel, cudaStream_t stream);

void launch_add_two_bf16(
    __nv_bfloat16* dst, const __nv_bfloat16* a, const __nv_bfloat16* b, int numel, cudaStream_t stream);

void launch_lora_dropout_bf16(
    const __nv_bfloat16* in, __nv_bfloat16* out,
    int numel, float dropout_p, uint64_t seed, cudaStream_t stream);

// Exact inverse of D*H_128 for Q5H backward dX: applies H_128 first, then Rademacher sign D!
void launch_hadamard_unrotate_128_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* out, int M, int K, bool accumulate, cudaStream_t stream);

void launch_grad_norm_sq_f32(
    const float* grad, float* d_norm_sq_out, size_t numel, cudaStream_t stream);

void launch_adamw_fp32_to_bf16_step(
    float* master_fp32, __nv_bfloat16* w_bf16,
    const float* grad_fp32, float* m_fp32, float* v_fp32,
    size_t numel, float lr, float beta1, float beta2, float eps,
    float weight_decay, float grad_scale, int step, cudaStream_t stream);

// ============================================================================
// 2. Chunked 131K Vocab Fused Cross-Entropy / DPO / KL (fused_ce_dpo.cu)
// ============================================================================

void launch_gather_rows_bf16(
    const __nv_bfloat16* src, const int32_t* row_indices,
    __nv_bfloat16* dst, int M_valid, int H, cudaStream_t stream);

void launch_scatter_rows_bf16(
    const __nv_bfloat16* src, const int32_t* row_indices,
    __nv_bfloat16* dst, int M_valid, int H, cudaStream_t stream);

void launch_chunked_lse_init(
    float* lse_m, float* lse_sum, float* tgt_logit, int M_valid, cudaStream_t stream);

void launch_chunked_lse_update_bf16(
    const __nv_bfloat16* logits_tile, // [M_valid, V_chunk]
    const int32_t* valid_labels,      // [M_valid]
    float* lse_m, float* lse_sum, float* tgt_logit,
    int M_valid, int v0, int V_chunk, cudaStream_t stream);

void launch_finalize_lse_logp(
    const float* lse_m, const float* lse_sum, const float* tgt_logit,
    float* lse_out, float* token_logp_out, int M_valid, cudaStream_t stream);

void launch_chunked_softmax_grad_bf16(
    const __nv_bfloat16* logits_tile, // [M_valid, V_chunk]
    const int32_t* valid_labels,      // [M_valid]
    const float* lse,                 // [M_valid]
    const float* token_grad_scale,    // [M_valid]: dL/d(logp_m) (negative for CE: -1/N)
    __nv_bfloat16* d_logits_tile,     // [M_valid, V_chunk]
    int M_valid, int v0, int V_chunk, cudaStream_t stream);

// ============================================================================
// 3. NoPE GQA Attention (Tree-Causal) Forward-Train & Backward (attn_nope_bwd.cu)
// ============================================================================

void launch_nope_attn_fwd_train_bf16(
    const __nv_bfloat16* qkv,      // [T, HQ*HD + 2*HKV*HD]
    const int32_t* doc_ids,        // [T]
    const int8_t* branch_ids,      // [T]
    __nv_bfloat16* attn_out,       // [T, HQ*HD]
    float* lse_out,                // [T, HQ]
    int T, int HQ, int HKV, int HD, cudaStream_t stream);

void launch_nope_attn_bwd_bf16(
    const __nv_bfloat16* dO,       // [T, HQ*HD]
    const __nv_bfloat16* qkv,      // [T, HQ*HD + 2*HKV*HD]
    const __nv_bfloat16* O,        // [T, HQ*HD]
    const float* lse,              // [T, HQ]
    const int32_t* doc_ids,        // [T]
    const int8_t* branch_ids,      // [T]
    __nv_bfloat16* d_qkv,          // [T, HQ*HD + 2*HKV*HD]
    float* d_di_scratch,           // [T, HQ]
    int T, int HQ, int HKV, int HD, cudaStream_t stream);

// ============================================================================
// 4. Gated DeltaProduct (m=3 Householder) Exact Forward-Train & Backward (gdp_bwd.cu)
// ============================================================================

void launch_gdp_conv1d_silu_fwd_train_bf16(
    const __nv_bfloat16* in_proj_out, // [T, in_proj_stride] (conv input starts at col value_dim)
    const __nv_bfloat16* conv_weight, // [conv_dim, 4]
    const __nv_bfloat16* conv_bias,   // [conv_dim] or nullptr
    const GdpSegmentDesc* h_segs,
    int num_segs,
    __nv_bfloat16* conv_out,          // [T, conv_dim]
    __nv_bfloat16* conv_pre_silu,     // [T, conv_dim]
    int T, int in_proj_stride, int value_dim, int conv_dim, cudaStream_t stream);

void launch_gdp_conv1d_silu_bwd_bf16(
    const __nv_bfloat16* d_conv_out,    // [T, conv_dim]
    const __nv_bfloat16* conv_pre_silu, // [T, conv_dim]
    const __nv_bfloat16* conv_weight,   // [conv_dim, 4]
    const GdpSegmentDesc* h_segs,
    int num_segs,
    float* d_conv_f32_scratch,          // [T, conv_dim] FP32 scratch
    __nv_bfloat16* d_in_proj_out,       // [T, in_proj_stride] (writes cols [value_dim .. value_dim+conv_dim))
    int T, int in_proj_stride, int value_dim, int conv_dim, cudaStream_t stream);

void launch_gdp_householder_m3_fwd_train_bf16(
    const __nv_bfloat16* conv_out,    // [T, conv_dim]
    const __nv_bfloat16* in_proj_out, // [T, in_proj_stride]
    const float* A_log,               // [HV]
    const float* dt_bias,             // [HV]
    const GdpSegmentDesc* h_segs,     // Host array [num_segs] (topological order!)
    int num_segs,
    int ckpt_stride,
    float* d_ssm_ckpts,               // [total_ckpts, HV, K, V]
    float* d_branch_states,           // [max_branch_slots, HV, K, V] or nullptr
    __nv_bfloat16* core_out,          // [T, HV * V]
    int in_proj_stride, int b_col_offset, int a_col_offset,
    int HV, int V, int HK, int K, int M, cudaStream_t stream);

void launch_gdp_householder_m3_bwd_bf16(
    const __nv_bfloat16* d_core_out,  // [T, HV * V]
    const __nv_bfloat16* conv_out,    // [T, conv_dim]
    const __nv_bfloat16* in_proj_out, // [T, in_proj_stride]
    const float* A_log,               // [HV]
    const float* dt_bias,             // [HV]
    const GdpSegmentDesc* h_segs,     // Host array [num_segs] (same order; runs in reverse!)
    int num_segs,
    int ckpt_stride,
    const float* d_ssm_ckpts,         // [total_ckpts, HV, K, V]
    float* d_branch_d_states,         // [max_branch_slots, HV, K, V] (zeroed internally)
    float* d_chunk_hist_scratch,      // [HV, ckpt_stride, M + 2, K, V] FP32
    float* d_conv_f32_scratch,        // [T, conv_dim] FP32 (for atomic-accumulated dK/dQ across ratio=12)
    __nv_bfloat16* d_conv_out,        // [T, conv_dim]
    __nv_bfloat16* d_in_proj_out,     // [T, in_proj_stride] (writes b and a cols!)
    int T, int in_proj_stride, int b_col_offset, int a_col_offset,
    int HV, int V, int HK, int K, int M, cudaStream_t stream);

void launch_gdp_gated_group_rmsnorm_bwd_bf16(
    const __nv_bfloat16* d_out,       // [T, value_dim]
    const __nv_bfloat16* core_out,    // [T, value_dim]
    const __nv_bfloat16* in_proj_out, // [T, in_proj_stride] (z at cols 0..value_dim)
    const __nv_bfloat16* norm_weight, // [value_dim]
    __nv_bfloat16* d_core_out,        // [T, value_dim]
    __nv_bfloat16* d_in_proj_out,     // [T, in_proj_stride] (writes d_z at cols 0..value_dim)
    int T, int value_dim, int in_proj_stride, int group_size, float eps, cudaStream_t stream);

} // namespace d2c::train::cuda

#endif // D2C_USE_CUDA

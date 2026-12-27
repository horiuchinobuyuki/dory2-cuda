#pragma once

#if D2C_USE_CUDA

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace d2c::cuda {

// ---- Embedding, Norms, Residual, Loop Conditioning, Seam, State Update, ReLU^2, Argmax ----

void launch_embed_lookup_bf16(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    cudaStream_t stream);

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Fused RMSNorm + FiLM modulation: out[m, d] = scale[row, d] * rmsnorm(x[m])[d] + shift[row, d]
// sublayer_table shape: [14, 3*D + R] where [0..D)=scale, [D..2D)=shift, [2D..3D)=gate, [3D..3D+R)=adapter_gate
void launch_rmsnorm_film_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int table_stride,
    float eps,
    cudaStream_t stream);

// Fused Residual Add + next-layer RMSNorm:
//   hidden[m, d] += mixer_out[m, d]
//   normed_out[m, d] = rmsnorm(hidden[m], next_norm_w, eps)[d]
void launch_add_residual_rmsnorm_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* next_norm_weight,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Fused Gated Residual Add + next-layer RMSNorm (used at layer 51 -> norm_f):
//   hidden[m, d] += cur_table[row, 2*D + d] * mixer_out[m, d]
//   normed_out[m, d] = rmsnorm(hidden[m], next_norm_w, eps)[d]
void launch_add_gated_residual_rmsnorm_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* cur_sublayer_table,
    const __nv_bfloat16* next_norm_weight,
    const int32_t* cond_rows,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    int table_stride,
    float eps,
    cudaStream_t stream);

// Fused Gated Residual Add + next-layer RMSNorm + FiLM:
//   hidden[m, d] += cur_table[row, 2*D + d] * mixer_out[m, d]
//   normed_out[m, d] = next_table[row, d] * rmsnorm(hidden[m], next_norm_w, eps)[d] + next_table[row, D + d]
void launch_add_gated_residual_rmsnorm_film_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* cur_sublayer_table,
    const __nv_bfloat16* next_norm_weight,
    const __nv_bfloat16* next_sublayer_table,
    const int32_t* cond_rows,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    int table_stride,
    float eps,
    cudaStream_t stream);

// In-place multiply adapter bottleneck by adapter_gate: h[m, r] *= sublayer_table[row, 3*D + r]
void launch_mul_adapter_gate_bf16(
    __nv_bfloat16* adapter_hidden,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    int num_tokens,
    int hidden_size,
    int adapter_rank,
    int table_stride,
    cudaStream_t stream);

void launch_add_residual_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    int num_elems,
    cudaStream_t stream);

// dst[m, d] += sublayer_table[row, 2*D + d] * src[m, d]
void launch_add_gated_residual_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    int num_tokens,
    int hidden_size,
    int table_stride,
    cudaStream_t stream);

// Fused loop entry:
//   loop_input = state + input_h
//   if loop == 0: x = loop_input
//   else:         x = entry_scale[row] * rmsnorm(loop_input, entry_norm_w, eps) + entry_shift[row] + input_mix[row] * input_h
// seam_table shape: [14, 4*D] where [0..D)=entry_scale, [D..2D)=entry_shift, [2D..3D)=exit_gate, [3D..4D)=input_mix
void launch_loop_seam_entry_bf16(
    const __nv_bfloat16* state,
    const __nv_bfloat16* input_h,
    const __nv_bfloat16* entry_norm_weight,
    const __nv_bfloat16* seam_table,
    const int32_t* cond_rows,
    __nv_bfloat16* loop_input_out,
    __nv_bfloat16* x_out,
    int num_tokens,
    int hidden_size,
    int loop_idx,
    float eps,
    cudaStream_t stream);

// Fused Adaptive-Delta State Update + Loop Seam Exit + Active-token Mask:
//   beta = sigmoid(su_logits + su_bias) * softplus(base_alpha_raw)
//   ns = state + beta * (x - state)
//   ns = state + exit_gate[row] * (ns - state)
//   state = (loop_counts[m] > loop_idx) ? ns : state
void launch_state_update_and_seam_exit_bf16(
    __nv_bfloat16* state,
    const __nv_bfloat16* x,
    const __nv_bfloat16* su_logits,
    const __nv_bfloat16* su_bias,
    const float* base_alpha_raw_f32,
    const __nv_bfloat16* seam_table,
    const int32_t* cond_rows,
    const int32_t* token_loop_counts,
    int num_tokens,
    int hidden_size,
    int loop_idx,
    cudaStream_t stream);

// Squared ReLU in-place: x = max(0, x)^2
void launch_relu2_inplace_bf16(
    __nv_bfloat16* x,
    int num_elems,
    cudaStream_t stream);

// GPU-side greedy argmax over BF16 logits [B, vocab_size] -> out_ids [B]
void launch_argmax_bf16(
    const __nv_bfloat16* logits_bf16,
    int32_t* out_ids,
    int batch_size,
    int vocab_size,
    cudaStream_t stream);

void launch_bf16_to_f32(
    const __nv_bfloat16* src,
    float* dst,
    int num_elems,
    cudaStream_t stream);

void launch_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    int num_elems,
    cudaStream_t stream);

void launch_bf16_to_fp16(
    const __nv_bfloat16* src,
    void* dst_half,
    int num_elems,
    cudaStream_t stream);

void launch_fp16_to_bf16(
    const void* src_half,
    __nv_bfloat16* dst,
    int num_elems,
    cudaStream_t stream);

void launch_fp16_to_bf16_strided(
    const void* src_half,
    __nv_bfloat16* dst,
    int M, int N, int dst_ldc,
    cudaStream_t stream);

// ---- High-Bandwidth Shared-Memory + 2x-Unrolled Warp-GEMV for Small Batches (M = 1..8) ----
// Computes C[M, N] = A[M, K] @ B[N, K]^T + beta * C[M, N] in FP32 accum.
// Optional fused output gating (for loop adapter down_proj): when gate_table != nullptr,
//   C[m, n] = bf16(bf16(sum) * gate_table[cond_rows[m] * gate_table_stride + gate_col_offset + n]).
void launch_gemv_bf16(
    const __nv_bfloat16* A,
    const void* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    bool weight_is_fp16,
    cudaStream_t stream,
    const __nv_bfloat16* gate_table = nullptr,
    const int32_t* cond_rows = nullptr,
    int gate_col_offset = 0,
    int gate_table_stride = 0);

// ---- Gated DeltaProduct (GDP, Householder m=3) ----

// Causal depthwise Conv1d (width=4, no bias) + SiLU over mixed_qkv slice inside in_proj output.
// Optional conv_snap: [max_snap_toks, 3, conv_dim] (when non-null & num_seqs==1, saves post-token state for t < T-1)
void launch_gdp_causal_conv1d_silu_bf16(
    const __nv_bfloat16* in_proj_out,
    const __nv_bfloat16* conv_weight,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_out,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    int num_seqs,
    int conv_dim,
    int in_proj_stride,
    int conv_col_offset,
    cudaStream_t stream,
    __nv_bfloat16* conv_snap = nullptr,
    int max_snap_toks = 0,
    int max_seq_tokens = 1);

// Register-resident Householder m=3 Gated DeltaProduct (handles both prefill and decode!).
// Optional ssm_snap: [max_snap_toks, HV, K=64, V=32] (when non-null & num_seqs==1, saves post-token FP32 state for t < T-1)
void launch_gdp_prepack_kq_f32(
    const __nv_bfloat16* conv_out,
    float* packed_kq,
    int total_tokens,
    int num_v_heads,
    int num_k_heads,
    cudaStream_t stream);

void launch_gdp_householder_m3_bf16(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* in_proj_out,
    const float* A_log_f32,
    const float* dt_bias_f32,
    void* ssm_state_raw,          // FP32 (when ssm_fp16=false) or FP16 (when ssm_fp16=true)
    __nv_bfloat16* core_out,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    int num_seqs,
    int max_seq_tokens,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int num_v_heads,
    int head_v_dim,
    int num_k_heads,
    int head_k_dim,
    int num_householder,
    cudaStream_t stream,
    float* ssm_snap = nullptr,
    int max_snap_toks = 0,
    const float* packed_kq = nullptr,
    float* ssm_scale = nullptr,
    bool ssm_fp16 = false);

// + #17: Chunked WY Tensor-Core GDP Prefill (4-stage parallel when wy_W != nullptr, 2-stage low-VRAM fallback otherwise!)
void launch_gdp_fused_wy_prefill_bf16(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* in_proj_out,
    const float* A_log_f32,
    const float* dt_bias_f32,
    void* ssm_state_raw,
    float* ssm_scale,
    bool ssm_fp16,
    __nv_bfloat16* core_out,
    const int32_t* chunk_tok0,
    const int32_t* chunk_len,
    const int32_t* seq_chunk_starts,
    const int32_t* seq_slots,
    uint16_t* wy_K_norm_raw,
    uint16_t* wy_Q_norm_raw,
    float* wy_A_raw,
    float* wy_M_raw,
    int num_seqs,
    int total_chunks,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int num_v_heads,
    int num_k_heads,
    cudaStream_t stream,
    uint16_t* wy_W_raw = nullptr,
    uint16_t* wy_U_raw = nullptr,
    float* wy_G_raw = nullptr,
    uint16_t* wy_H_raw = nullptr);

// Gated Group RMSNorm (norm_before_gate=False, act=SiLU):
//   y = core_out * silu(z), out = rmsnorm_group(y) * weight
// z is read directly from in_proj_out[:, 0..value_dim) with row stride `in_proj_stride`
void launch_gdp_gated_group_rmsnorm_bf16(
    const __nv_bfloat16* core_out,
    const __nv_bfloat16* in_proj_out,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out,
    int num_tokens,
    int value_dim,
    int in_proj_stride,
    int group_size,
    float eps,
    cudaStream_t stream);

// ---- NoPE Full Attention (24Q / 8KV, head_dim=128) ----

// In last_loop mode on recurrent attention layers:
//   active (loop_counts[m] > loop_idx) -> stash[m] = kv[m]
//   inactive                           -> kv[m] = stash[m]
void launch_last_loop_kv_stash_bf16(
    __nv_bfloat16* qkv_out,
    __nv_bfloat16* stash,
    const int32_t* token_loop_counts,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int loop_idx,
    cudaStream_t stream);

// Write K and V from qkv_out into Paged BF16 KV cache (kKvBlockSize=32):
// k_cache / v_cache layout: [num_kv_blocks, 32, num_kv_heads, head_dim]
// block_tables layout:      [max_batch, max_blocks_per_seq] int32_t
void launch_nope_kv_write_bf16(
    const __nv_bfloat16* qkv_out,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream);

// 256 Split-K partitions for 256K Decode & high-SM Ada/Blackwell GPUs
constexpr int kMaxAttnSplits = 256;

// Optimized Paged NoPE causal GQA Attention (24Q / 8KV, head_dim=128, block_size=32):
//   - Decode / Spec Verify (max_seq_tokens <= 8): GQA 3:1 KV-sharing + Split-K FlashDecoding
//   - Prefill (max_seq_tokens > 8): Register-resident WMMA Tensor Core FlashAttention-2 (BQ=16, BKV=32)
void launch_nope_attention_bf16(
    const __nv_bfloat16* qkv_out,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* attn_out,
    float* split_out_buf,   // [max_batch, num_q_heads, kMaxAttnSplits, head_dim]
    float* split_lse_buf,   // [max_batch, num_q_heads, kMaxAttnSplits]
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream,
    int draft_kv_window = 0);

// ---- Multi-LoRA SGMV/BGMV Kernel (Zero overhead when batch has no active LoRA) ----
// Computes Y[t, col_offset..col_offset+N) += scale[aid] * (X[t, K] @ A[aid, R, K]^T) @ B[aid, R, N]
// per token according to d_token_adapter_ids[t] (0 = base model skipped).
void launch_lora_sgmv_bf16(
    const __nv_bfloat16* X,
    __nv_bfloat16* Y,
    const __nv_bfloat16* const* d_A_ptrs,
    const __nv_bfloat16* const* d_B_ptrs,
    const int32_t* d_adapter_ranks,
    const float* d_adapter_scales,
    const uint32_t* d_token_adapter_ids,
    float* d_lora_mid,
    int num_tokens,
    int N,
    int K,
    int col_offset,
    int y_stride,
    int max_rank,
    int num_adapter_slots,
    cudaStream_t stream);

// ---- FP8 E4M3FN Weights & Paged FP8 KV Cache ----

void launch_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* src,
    uint8_t* dst,
    float* row_scales,
    int N,
    int K,
    cudaStream_t stream);

void launch_dequant_fp8_rowwise(
    const uint8_t* src,
    const float* row_scales,
    void* dst,
    int N,
    int K,
    bool out_is_fp16,
    cudaStream_t stream);

void launch_quantize_bf16_to_fp8_tensor(
    const __nv_bfloat16* src,
    uint8_t* dst,
    float* d_scale,
    int numel,
    cudaStream_t stream,
    bool fused_relu2 = false);

// Skip absmax reduction pass when d_scale[1] already holds u32 absmax (fused with Hadamard-128!)
void launch_quantize_bf16_to_fp8_tensor_preabsmax(
    const __nv_bfloat16* src,
    uint8_t* dst,
    float* d_scale,
    int numel,
    cudaStream_t stream);

void launch_apply_row_scales_bf16(
    __nv_bfloat16* C,
    const float* row_scales,
    int M,
    int N,
    cudaStream_t stream);

void launch_gemv_fp8(
    const __nv_bfloat16* A,
    const uint8_t* B,
    const float* row_scales,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    cudaStream_t stream);

// ---- Official searched-3p5gb NVFP4 (block=16) & MXFP8 (block=32) ----

void launch_gemv_nvfp4(
    const __nv_bfloat16* A,
    const uint8_t* W_packed,      // [N, K/2] U8 (2 E2M1 nibbles/byte, lo first)
    const uint8_t* block_scales,  // [N, K/16] F8_E4M3
    const float* row_scale2,      // [N] FP32
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset,
    int ldc,
    float beta,
    cudaStream_t stream);

void launch_gemv_mxfp8(
    const __nv_bfloat16* A,
    const uint8_t* W_fp8,         // [N, K] F8_E4M3
    const uint8_t* block_scales,  // [N, K/32] UE8M0
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset,
    int ldc,
    float beta,
    cudaStream_t stream);

void launch_dequant_nvfp4(
    const uint8_t* W_packed,      // [N, K/2]
    const uint8_t* block_scales,  // [N, K/16]
    const float* row_scale2,      // [N]
    void* dst,                    // [N, K] FP16 or BF16
    int N, int K,
    bool out_is_fp16,
    cudaStream_t stream);

void launch_dequant_mxfp8(
    const uint8_t* W_fp8,         // [N, K]
    const uint8_t* block_scales,  // [N, K/32]
    void* dst,                    // [N, K] FP16 or BF16
    int N, int K,
    bool out_is_fp16,
    cudaStream_t stream);

// ---- Blackwell SM120a Native Block-Scaled FP4 & MXFP8 cublasLtMatmul Helpers ----

void launch_swizzle_blk128x4_scales(
    const uint8_t* src_lin,       // [N, n_blks] row-major UE4M3 or UE8M0 scales
    uint8_t* dst_swiz,            // [((N+127)/128)*128 * ((n_blks+3)/4)*4] 128x4 swizzled
    int N, int n_blks,
    cudaStream_t stream);

void launch_quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* x,       // [M, K] BF16
    uint8_t* out_fp4,             // [M_pad, K/2] packed E2M1
    uint8_t* out_scales_swiz,     // [r_pad * kb_pad] 128x4 swizzled UE4M3
    int M, int M_pad, int K,
    cudaStream_t stream,
    bool fused_relu2 = false);

// Blackwell SM120a M-Ext (R=2..4) Residual NVFP4 Activation Quantizer (packs R stages into M_pad=64!)
void launch_quantize_bf16_to_nvfp4_mext_swizzled(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_scales_swiz,
    int M, int M_pad, int K, int R,
    cudaStream_t stream,
    bool fused_relu2 = false);

void launch_quantize_bf16_to_mxfp8_swizzled(
    const __nv_bfloat16* x,       // [M, K] BF16
    uint8_t* out_fp8,             // [M_pad, K] E4M3FN
    uint8_t* out_scales_swiz,     // [r_pad * kb_pad] 128x4 swizzled UE8M0
    int M, int M_pad, int K,
    cudaStream_t stream,
    bool fused_relu2 = false);

// Fused adapter_gate * adapter -> MXFP8 + 128x4 swizzled UE8M0 scales (SM120a Loop Adapter Prefill)
void launch_mul_adapter_gate_to_mxfp8_swizzled(
    const __nv_bfloat16* adapter,        // [M, R] BF16
    const __nv_bfloat16* sublayer_table, // [num_rows, table_stride] BF16
    const int32_t* cond_rows,            // [M] int32
    uint8_t* out_fp8,                    // [M_pad, R] E4M3FN
    uint8_t* out_scales_swiz,            // [r_pad * kb_pad] 128x4 swizzled UE8M0
    int M, int M_pad, int hidden_size, int adapter_rank, int table_stride,
    cudaStream_t stream);

void launch_apply_row_scales_strided_bf16(
    const __nv_bfloat16* src_pad, // [M_pad, N] BF16
    const float* col_scales,      // [N] FP32 (nullable)
    __nv_bfloat16* dst,           // [M, ldc] BF16
    int M, int N, int col_offset, int ldc, float beta,
    cudaStream_t stream);

// Recombine R residual M-Ext output stages (1 + 1/16 + 1/256 + 1/4096) + col_scales -> BF16
void launch_apply_row_scales_mext_strided_bf16(
    const __nv_bfloat16* src_pad,
    const float* col_scales,
    __nv_bfloat16* dst,
    int M, int N, int R, int col_offset, int ldc, float beta,
    cudaStream_t stream);

// ---- Hadamard-128 Rotated Q5H (4+1-bit Q5_0, block=64, 5.25 bpp) ----

void launch_quantize_bf16_to_q5h(
    const __nv_bfloat16* src,     // [N, K] BF16 (K % 128 == 0)
    uint8_t* dst_lo,              // [N, K/2] packed 4-bit low nibbles
    uint32_t* dst_hi,             // [N, K/32] packed 1-bit high plane (__ballot_sync)
    void* dst_scales_half,        // [N, K/64] FP16 scales
    int N, int K,
    cudaStream_t stream);

void launch_hadamard_rotate_128_bf16(
    const __nv_bfloat16* src,     // [M, K] BF16
    __nv_bfloat16* dst,           // [M, K] BF16 = (src * D) * H_128
    int M, int K,
    cudaStream_t stream);

// Fused Hadamard-128 BF16 rotation + global absmax reduction into d_absmax_u32
void launch_hadamard_rotate_128_bf16_with_absmax(
    const __nv_bfloat16* src,     // [M, K] BF16
    __nv_bfloat16* dst,           // [M, K] BF16 = (src * D) * H_128
    uint32_t* d_absmax_u32,       // [1] device u32 scratch (zeroed inside)
    int M, int K,
    cudaStream_t stream);

void launch_hadamard_rotate_128_f16(
    const __nv_bfloat16* src,     // [M, K] BF16
    uint16_t* dst_fp16,           // [M, K] FP16 = (src * D) * H_128
    int M, int K,
    cudaStream_t stream);

// Producer-side fused Hadamard-128 activation rotation (eliminates ~220+ kernel launches/step!)
void launch_relu2_hadamard_rotate_128_f16(
    const __nv_bfloat16* src,
    uint16_t* dst_fp16,
    int M, int K,
    cudaStream_t stream);

void launch_mul_adapter_gate_hadamard_128_f16(
    const __nv_bfloat16* adapter,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    uint16_t* dst_fp16,
    int M,
    int hidden_size,
    int adapter_rank,
    int table_stride,
    cudaStream_t stream);

void launch_gdp_gated_group_rmsnorm_hadamard_128_f16(
    const __nv_bfloat16* core_out,
    const __nv_bfloat16* in_proj_out,
    const __nv_bfloat16* norm_weight,
    uint16_t* dst_fp16,
    int M,
    int value_dim,
    int in_proj_stride,
    float eps,
    cudaStream_t stream);

// Prefill Fused GDP Gated Group RMSNorm (g=384) + Hadamard-128 BF16 + Global Absmax!
// Eliminates d_gdp_normed 1.6 GB DRAM roundtrip on all 34 GDP layers during Q5H Prefill!
void launch_gdp_gated_group_rmsnorm_hadamard_128_bf16_with_absmax(
    const __nv_bfloat16* core_out,
    const __nv_bfloat16* in_proj_out,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* dst_bf16,
    uint32_t* d_absmax_u32,
    int M,
    int value_dim,
    int in_proj_stride,
    float eps,
    cudaStream_t stream);

void launch_gemv_q5h(
    const uint16_t* A_rot_fp16,   // [M, K] FP16 (already D*H_128 rotated!)
    const uint8_t* w_lo,          // [N, K/2]
    const uint32_t* w_hi,         // [N, K/32]
    const void* w_scales_half,    // [N, K/64] FP16
    __nv_bfloat16* C,             // [M, N] BF16
    int M, int N, int K,
    float beta,
    cudaStream_t stream);

void launch_dequant_q5h(
    const uint8_t* w_lo,          // [N, K/2]
    const uint32_t* w_hi,         // [N, K/32]
    const void* w_scales_half,    // [N, K/64] FP16
    void* dst,                    // [N, K] FP16 or BF16
    int N, int K,
    bool out_is_fp16,
    cudaStream_t stream);

// (SM120a): 1-Pass Fused Hadamard-128 rotation -> MXFP8 + 128x4 swizzled UE8M0 scales
// Eliminates d_x_rot BF16 DRAM roundtrip, k_quantize_bf16_to_fp8, and atomicMax!
void launch_hadamard_rotate_128_to_mxfp8_swizzled(
    const __nv_bfloat16* src,     // [M, K] BF16 (K % 128 == 0)
    uint8_t* out_fp8,             // [M_pad, K] E4M3FN
    uint8_t* out_scales_swiz,     // [r_pad * kb_pad] 128x4 swizzled UE8M0
    int M, int M_pad, int K,
    cudaStream_t stream);

// (SM120a): Q5H -> MXFP8 [N, K] + 128x4 swizzled UE8M0 scales (exact block-32 scale split!)
void launch_dequant_q5h_to_mxfp8(
    const uint8_t* w_lo,          // [N, K/2]
    const uint32_t* w_hi,         // [N, K/32] (nullable for Q4M)
    const void* w_scales_half,    // [N, K/64] FP16
    uint8_t* dst_fp8,             // [N, K] E4M3FN
    uint8_t* dst_scales_swiz,     // [n_pad * kb_pad] 128x4 swizzled UE8M0
    int N, int K,
    cudaStream_t stream);

// (SM120a): SMEM-transposed Q5_0_COL [K, N] -> MXFP8 [N, K] + 128x4 swizzled UE8M0 scales
void launch_dequant_q5_col_to_mxfp8_nk(
    const uint8_t* w_lo,          // [K, N/2]
    const uint32_t* w_hi,         // [K, N/32]
    const void* w_scales_half,    // [K, N/64] FP16
    uint8_t* dst_fp8_nk,          // [N, K] E4M3FN
    uint8_t* dst_scales_swiz,     // [n_pad * kb_pad] 128x4 swizzled UE8M0
    int K, int N,
    cudaStream_t stream);

void launch_dequant_q5h_to_fp8(
    const uint8_t* w_lo,          // [N, K/2]
    const uint32_t* w_hi,         // [N, K/32]
    const void* w_scales_half,    // [N, K/64] FP16
    uint8_t* dst_fp8,             // [N, K] FP8 E4M3FN (scaled by fp8_scale_mul)
    int N, int K,
    float fp8_scale_mul,
    cudaStream_t stream);

// ---- 100% Lossless ReLU^2 Sparse Column-Major mlp_down_proj ----

void launch_transpose_bf16_nk_to_kn(
    const __nv_bfloat16* src,     // [N, K]
    __nv_bfloat16* dst,           // [K, N]
    int N, int K,
    cudaStream_t stream);

void launch_transpose_u8_kn_to_nk(
    const uint8_t* src,           // [K, N]
    uint8_t* dst,                 // [N, K]
    int K, int N,
    cudaStream_t stream);

void launch_quantize_bf16_to_q5_col(
    const __nv_bfloat16* src_kn,  // [K, N] BF16 (N % 64 == 0)
    uint8_t* dst_lo,              // [K, N/2]
    uint32_t* dst_hi,             // [K, N/32]
    void* dst_scales_half,        // [K, N/64] FP16
    int K, int N,
    cudaStream_t stream);

void launch_dequant_q5_col(
    const uint8_t* w_lo,          // [K, N/2]
    const uint32_t* w_hi,         // [K, N/32]
    const void* w_scales_half,    // [K, N/64] FP16
    void* dst_kn,                 // [K, N] FP16 or BF16
    int K, int N,
    bool out_is_fp16,
    cudaStream_t stream);

// On-the-fly SMEM-transposed Q5_0_COL [K, N] -> scaled FP8 E4M3FN [N, K] (0 extra resident VRAM!)
void launch_dequant_q5_col_to_fp8_nk(
    const uint8_t* w_lo,          // [K, N/2]
    const uint32_t* w_hi,         // [K, N/32]
    const void* w_scales_half,    // [K, N/64] FP16
    uint8_t* dst_fp8_nk,          // [N, K] FP8 E4M3FN
    int K, int N,
    float fp8_scale_mul,
    cudaStream_t stream);

void launch_dequant_fp8_col_unit(
    const uint8_t* w_fp8,         // [K, N]
    void* dst_kn,                 // [K, N] FP16 or BF16 (unit scale)
    int K, int N,
    bool out_is_fp16,
    cudaStream_t stream);

void launch_relu2_scale_bf16(
    __nv_bfloat16* x,             // [M, K] in-place
    const float* k_scales,        // [K]
    int M, int K,
    cudaStream_t stream,
    bool apply_relu2 = true);

void launch_relu2_compact_bf16(
    const __nv_bfloat16* src,     // [M, K]
    const float* k_scales,        // optional [K] (non-null for FP8_COL)
    int32_t* out_k,               // [M, K]
    float* out_v,                 // [M, K]
    int32_t* out_nnz,             // [M]
    int M, int K,
    cudaStream_t stream);

void launch_gemv_mlp_down_sparse_q5_col(
    const int32_t* active_k,
    const float* active_v,
    const int32_t* d_nnz,
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream);

void launch_gemv_mlp_down_sparse_fp8_col(
    const int32_t* active_k,
    const float* active_v,
    const int32_t* d_nnz,
    const uint8_t* w_fp8,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream);

void launch_gemv_mlp_down_sparse_bf16_col(
    const int32_t* active_k,
    const float* active_v,
    const int32_t* d_nnz,
    const __nv_bfloat16* w_col,
    __nv_bfloat16* C,
    int M, int N, int K,
    bool w_is_fp16,
    cudaStream_t stream);

// ---- Marlin-Style On-the-Fly Dequant WMMA (M = 4..32) & Matryoshka Q4M ----

void launch_gemv_q4m(
    const uint16_t* A_rot_fp16,
    const uint8_t* w_msb4,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    cudaStream_t stream);

void launch_marlin_wmma_q5h(
    const uint16_t* A_rot_fp16,
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf = nullptr);

void launch_marlin_wmma_q4m(
    const uint16_t* A_rot_fp16,
    const uint8_t* w_msb4,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf = nullptr);

void launch_marlin_wmma_fp8(
    const __nv_bfloat16* A_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf = nullptr);

void launch_marlin_wmma_nvfp4(
    const __nv_bfloat16* A_bf16,
    const uint8_t* w_fp4,
    const uint8_t* block_scales_fp8,
    const float* row_scale2,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf = nullptr);

void launch_marlin_wmma_mxfp8(
    const __nv_bfloat16* A_bf16,
    const uint8_t* w_fp8,
    const uint8_t* block_scales_ue8m0,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf = nullptr);

// ---- W8A8 INT8 TC Prefill (1-Pass SMEM Hadamard, Q5_0_COL/FP8_COL INT8, int4 Epilogue) & Opt-In W4A4 ----

void launch_quantize_bf16_to_i8_rowwise(
    const __nv_bfloat16* src,
    int8_t* dst_i8,
    float* row_scales,
    int M, int M_pad, int K,
    bool do_hadamard_128,
    cudaStream_t stream,
    bool fused_relu2 = false);

void launch_dequant_q5h_to_i8_rowwise(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    int8_t* dst_i8,
    float* dst_row_scales,
    int N, int K,
    cudaStream_t stream);

void launch_dequant_q5_col_to_i8_nk(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    int8_t* dst_i8_nk,
    float* dst_row_scales,
    int K, int N,
    cudaStream_t stream);

void launch_dequant_fp8_to_i8_rowwise(
    const uint8_t* w_fp8,
    const float* fp8_row_scales,
    int8_t* dst_i8,
    float* dst_i8_scales,
    int N, int K,
    cudaStream_t stream);

void launch_dequant_fp8_col_to_i8_nk(
    const uint8_t* w_fp8_kn,
    int8_t* dst_i8_nk,
    float* dst_row_scales,
    int K, int N,
    cudaStream_t stream);

void launch_i32_to_bf16_dual_scale(
    const int32_t* C_i32,
    const float* x_scales,
    const float* w_scales,
    __nv_bfloat16* C_out,
    int M, int N, int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    bool fused_relu2 = false);

// G=256 Group-Scaled Hadamard W4A4 (m8n8k32.s4 on SM75/89, 260/660 TOPS!)
void launch_w4a4_quant_bf16_to_s4_g256(
    const __nv_bfloat16* src_bf16, // [M, K]
    uint8_t* dst_s4,               // [M, K/2]
    float* dst_gscales,            // [K/256, M] transposed for coalesced GEMM reads
    int M, int K,
    bool do_hadamard_128,
    bool fused_relu2,
    float clip_rms,                // e.g. 2.8f (0 = pure amax)
    cudaStream_t stream);

void launch_w4a4_dequant_q5h_to_s4_g256(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    uint8_t* dst_s4,               // [N, K/2]
    float* dst_gscales,            // [K/256, N]
    int N, int K,
    float clip_rms,
    cudaStream_t stream);

void launch_w4a4_s4_gemm_g256_bf16(
    const uint8_t* A_s4,
    const uint8_t* B_s4,
    const float* a_gscales,        // [K/256, M]
    const float* b_gscales,        // [K/256, N]
    __nv_bfloat16* C_out,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream);

void launch_w4a4_i8_to_s4_pack(
    const int8_t* src_i8,
    const float* src_scales,
    uint8_t* dst_s4,
    float* dst_scales,
    int rows, int K,
    cudaStream_t stream);

void launch_w4a4_s4_gemm_bf16(
    const uint8_t* A_s4,
    const uint8_t* B_s4,
    const float* a_scales,
    const float* b_scales,
    __nv_bfloat16* C_out,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream);

void launch_nope_kv_write_fp8(
    const __nv_bfloat16* qkv_out,
    uint8_t* k_cache_fp8,
    uint8_t* v_cache_fp8,
    float* k_scales,
    float* v_scales,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream);

void launch_nope_attention_fp8(
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_cache_fp8,
    const uint8_t* v_cache_fp8,
    const float* k_scales,
    const float* v_scales,
    __nv_bfloat16* attn_out,
    float* split_out_buf,
    float* split_lse_buf,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream,
    int draft_kv_window = 0,
    const int32_t* sparse_blk_indices = nullptr,
    int num_sparse_blks = 0);

// ---- Opt-In NoPE Exact-Bound (k_min, k_max) Block-Sparse Attention (FP8-KV) ----
// Recomputes exact per-block [k_min, k_max] FP16 bounding boxes for blocks touched by the current step.
void launch_nope_update_kv_bbox_fp8(
    const uint8_t* k_cache_fp8,
    const float* k_scales,
    uint16_t* k_bbox_half,        // [num_kv_blocks, num_kv_heads, 2, 128] FP16
    const int32_t* touched_blks,  // [num_touched] physical block IDs
    const int32_t* touched_lens,  // [num_touched] valid tokens in block (1..32)
    int num_touched,
    int num_kv_heads,
    cudaStream_t stream);

// Computes exact upper bound max_g sum_d max(q_g[d]*k_min[d], q_g[d]*k_max[d]) for every block
// and selects Sink(2) + Top-K + Recent(16) block indices into sparse_blk_indices [num_tokens, num_kv_heads, num_selected].
void launch_nope_select_top_blocks_fp8(
    const __nv_bfloat16* qkv_out,
    const uint16_t* k_bbox_half,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    float* scratch_scores,        // [num_tokens, num_kv_heads, max_blocks_per_seq] FP32
    int32_t* sparse_blk_indices,  // [num_tokens, num_kv_heads, num_selected] int32_t
    int num_tokens,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int top_k_blocks,
    int num_selected,
    cudaStream_t stream);

// ---- NoPE Hadamard-128 4-bit KV Cache (q4_mode: 0=Q4H, 1=NVFP4, 2=K8_V4H) ----
void launch_nope_kv_write_q4(
    const __nv_bfloat16* qkv_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads,
    int head_dim,
    int q4_mode,
    cudaStream_t stream);

void launch_nope_attention_q4(
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    __nv_bfloat16* attn_out,
    float* split_out_buf,
    float* split_lse_buf,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int q4_mode,
    cudaStream_t stream,
    int draft_kv_window = 0);

// ---- Single-launch 128-bit Batched D2D Memcpy (replaces 92-448 cudaMemcpyAsync calls!) ----
void launch_memcpy_batch_u4(
    void* const* d_dsts,
    const void* const* d_srcs,
    size_t num_u4,
    int num_copies,
    cudaStream_t stream);

// ---- GPU 64-Bin Histogram + Top-K / Top-P Sampler (Zero PCIe logits D2H!) ----
void launch_sample_top_k_top_p_bf16(
    const __nv_bfloat16* logits_bf16, // [B, vocab_size]
    const float* d_temps,             // [B] (<= 0 -> exact argmax)
    const float* d_top_ps,            // [B] (0..1]
    const int32_t* d_top_ks,          // [B] (<= 0 -> disabled)
    const uint64_t* d_seeds,          // [B] per-step deterministic RNG seeds
    int32_t* out_ids,                 // [B]
    int batch_size,
    int vocab_size,
    cudaStream_t stream);

// ---- GPU Coalesced Block Gather/Scatter for 256K Host Swap DMA ----
void launch_pack_blocks_u4(
    uint4* dst_contiguous,
    const uint4* src_pool,
    const int32_t* d_block_ids,
    int num_blocks,
    size_t u4_per_block,
    cudaStream_t stream);

void launch_unpack_blocks_u4(
    uint4* dst_pool,
    const uint4* src_contiguous,
    const int32_t* d_block_ids,
    int num_blocks,
    size_t u4_per_block,
    cudaStream_t stream);

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

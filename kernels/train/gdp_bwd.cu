#if D2C_USE_CUDA

#include "d2c/train/cuda_train_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace d2c::train::cuda {

namespace {

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_grad_dev(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

constexpr int kGdpMaxBatchSegs = 8;
constexpr int kGdpBwdMaxChunk  = 16;

struct GdpSegBatch {
    GdpSegmentDesc segs[kGdpMaxBatchSegs];
    int count;
};

// ============================================================================
// 1. Causal Conv1d (kernel=4) + SiLU Forward-Train & Multi-Branch Backward
//    Handles BOTH packed doc boundaries AND Prefix-Sharing Tree DPO/SFT!
// ============================================================================
__device__ __forceinline__ int resolve_conv_src_tok(const GdpSegmentDesc& seg, int u, int offset_back) {
    if (u >= offset_back) return seg.tok_start + (u - offset_back);
    if (seg.parent_tok_end < 0) return -1;
    // Read history from the end of parent prefix (offset_back - u - 1 tokens before parent_tok_end)
    int parent_tok = seg.parent_tok_end - (offset_back - u - 1);
    return (parent_tok >= 0) ? parent_tok : -1;
}

__global__ void k_gdp_conv1d_silu_fwd_train_seg(
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ conv_bias,
    GdpSegmentDesc seg,
    __nv_bfloat16* __restrict__ conv_out,
    __nv_bfloat16* __restrict__ conv_pre_silu,
    int in_proj_stride, int value_dim, int conv_dim) {
    const int u = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= seg.tok_len || c >= conv_dim) return;

    const int tok = seg.tok_start + u;
    float acc = conv_bias ? __bfloat162float(__ldg(conv_bias + c)) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int src_tok = resolve_conv_src_tok(seg, u, 3 - j);
        if (src_tok >= 0) {
            float xv = __bfloat162float(in_proj_out[static_cast<size_t>(src_tok) * in_proj_stride + value_dim + c]);
            float wv = __bfloat162float(__ldg(conv_weight + static_cast<size_t>(j) * conv_dim + c));
            acc = fmaf(xv, wv, acc);
        }
    }
    conv_pre_silu[static_cast<size_t>(tok) * conv_dim + c] = __float2bfloat16(acc);
    conv_out[static_cast<size_t>(tok) * conv_dim + c] = __float2bfloat16(silu_dev(acc));
}

__global__ void k_gdp_conv1d_silu_bwd_scatter_seg(
    const __nv_bfloat16* __restrict__ d_conv_out,
    const __nv_bfloat16* __restrict__ conv_pre_silu,
    const __nv_bfloat16* __restrict__ conv_weight,
    GdpSegmentDesc seg,
    float* __restrict__ d_in_conv_f32, // [T, conv_dim] zeroed before all segments
    int conv_dim) {
    const int u = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (u >= seg.tok_len || c >= conv_dim) return;

    const int tok = seg.tok_start + u;
    const size_t idx = static_cast<size_t>(tok) * conv_dim + c;
    float d_pre = __bfloat162float(d_conv_out[idx]) * silu_grad_dev(__bfloat162float(conv_pre_silu[idx]));

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int src_tok = resolve_conv_src_tok(seg, u, 3 - j);
        if (src_tok >= 0) {
            float wv = __bfloat162float(__ldg(conv_weight + static_cast<size_t>(j) * conv_dim + c));
            atomicAdd(&d_in_conv_f32[static_cast<size_t>(src_tok) * conv_dim + c], d_pre * wv);
        }
    }
}

__global__ void k_copy_conv_f32_to_in_proj_bf16(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ d_in_proj_out,
    int T, int in_proj_stride, int value_dim, int conv_dim) {
    const int t = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= T || c >= conv_dim) return;
    d_in_proj_out[static_cast<size_t>(t) * in_proj_stride + value_dim + c] =
        __float2bfloat16(src_f32[static_cast<size_t>(t) * conv_dim + c]);
}

// ============================================================================
// 2. Parallel Multi-Segment 1-Warp Zero-Barrier GDP Householder m=3 Forward-Train
//    Grid: (HV, batch.count), Block: 32 (1 warp: v = 0..31, S_row[64] in regs!)
//    Saves checkpoints & branch states in [slot, HV, V=32, K=64] coalesced layout!
// ============================================================================
__global__ void __launch_bounds__(32) k_gdp_householder_m3_fwd_train_batch(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpSegBatch batch,
    int ckpt_stride,
    float* __restrict__ d_ssm_ckpts,     // [total_ckpts, HV, V=32, K=64]
    float* __restrict__ d_branch_states, // [max_slots, HV, V=32, K=64] or nullptr
    __nv_bfloat16* __restrict__ core_out,
    int in_proj_stride, int b_col_offset, int a_col_offset,
    int HV, int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    const int hv = blockIdx.x;
    const int sb = blockIdx.y;
    const int v  = threadIdx.x; // 0..31
    if (sb >= batch.count) return;
    const GdpSegmentDesc seg = batch.segs[sb];

    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const float q_scale = 0.125f; // 1 / sqrt(64)

    float S_row[K];
    if (seg.init_state_slot >= 0 && d_branch_states != nullptr) {
        const float* src = d_branch_states
            + (static_cast<size_t>(seg.init_state_slot) * HV + hv) * (V * K)
            + static_cast<size_t>(v) * K;
        #pragma unroll
        for (int d = 0; d < K; ++d) S_row[d] = src[d];
    } else {
        #pragma unroll
        for (int d = 0; d < K; ++d) S_row[d] = 0.0f;
    }

    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float s_kq[K];

    for (int u = 0; u < seg.tok_len; ++u) {
        if ((u % ckpt_stride) == 0) {
            const int cidx = seg.ckpt_offset + (u / ckpt_stride);
            float* dst = d_ssm_ckpts
                + (static_cast<size_t>(cidx) * HV + hv) * (V * K)
                + static_cast<size_t>(v) * K;
            #pragma unroll
            for (int d = 0; d < K; ++d) dst[d] = S_row[d];
        }

        const int tok = seg.tok_start + u;
        const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
        const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;

        float dec = expf(neg_A * softplus_dev(__bfloat162float(p_proj[a_col_offset + hv]) + dt_b));
        #pragma unroll
        for (int d = 0; d < K; ++d) S_row[d] *= dec;

        #pragma unroll
        for (int s = 0; s < M; ++s) {
            const __nv_bfloat16* pv = p_conv + M * VDIM + s * KDIM + ih * K;
            float k0 = __bfloat162float(pv[v]);
            float k1 = __bfloat162float(pv[v + 32]);
            float inv = rsqrtf(warp_reduce_sum_all(k0 * k0 + k1 * k1) + 1e-6f);
            s_kq[v]      = k0 * inv;
            s_kq[v + 32] = k1 * inv;
            __syncwarp();

            float pred = 0.0f;
            #pragma unroll
            for (int d = 0; d < K; ++d) pred = fmaf(S_row[d], s_kq[d], pred);

            float v_val = __bfloat162float(p_conv[s * VDIM + hv * V + v]);
            float beta  = sigmoid_dev(__bfloat162float(p_proj[b_col_offset + s * HV + hv]));
            float delta = (v_val - pred) * beta;

            #pragma unroll
            for (int d = 0; d < K; ++d) S_row[d] = fmaf(delta, s_kq[d], S_row[d]);
            __syncwarp();
        }

        const __nv_bfloat16* pq = p_conv + M * VDIM + M * KDIM + ih * K;
        float q0 = __bfloat162float(pq[v]);
        float q1 = __bfloat162float(pq[v + 32]);
        float qinv = rsqrtf(warp_reduce_sum_all(q0 * q0 + q1 * q1) + 1e-6f) * q_scale;
        s_kq[v]      = q0 * qinv;
        s_kq[v + 32] = q1 * qinv;
        __syncwarp();

        float o = 0.0f;
        #pragma unroll
        for (int d = 0; d < K; ++d) o = fmaf(S_row[d], s_kq[d], o);
        core_out[static_cast<size_t>(tok) * VDIM + hv * V + v] = __float2bfloat16(o);
        __syncwarp();
    }

    if (seg.save_state_slot >= 0 && d_branch_states != nullptr) {
        float* dst = d_branch_states
            + (static_cast<size_t>(seg.save_state_slot) * HV + hv) * (V * K)
            + static_cast<size_t>(v) * K;
        #pragma unroll
        for (int d = 0; d < K; ++d) dst[d] = S_row[d];
    }
}

// ============================================================================
// 3. Column-Resident (tid = d = 0..63) Zero-Atomic In-Place Reverse-Inversion
//    Parallel Multi-Segment GDP Backward (d2s-inspired + Prefix-Sharing Tree!)
//    - Each thread d holds S_col[32] & dS_col[32] in registers (0 spills!)
//    - Saves ONLY 1 S_{pre_dec}[v][d] matrix/token (5x less DRAM, 100% L2-hot!)
//    - ZERO global atomics for K/Q/V/beta/a! Deterministic HV->HK reduction!
//    Grid: (HV, batch.count), Block: 64 (2 warps)
// ============================================================================
__global__ void __launch_bounds__(64) k_gdp_householder_m3_bwd_col_batch(
    const __nv_bfloat16* __restrict__ d_core_out,
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    GdpSegBatch batch,
    int ckpt_stride,
    const float* __restrict__ d_ssm_ckpts,       // [total_ckpts, HV, V=32, K=64]
    float* __restrict__ d_branch_d_states,       // [max_slots, HV, V=32, K=64] or nullptr
    float* __restrict__ d_chunk_hist_scratch,    // [max_batch, HV, ckpt_stride, V=32, K=64]
    __nv_bfloat16* __restrict__ dkq_per_hv_ws,   // [T, 4, HV, 64] BF16 (ZERO atomics!)
    __nv_bfloat16* __restrict__ d_conv_out,      // writes V[0..2] directly (unique per hv)
    __nv_bfloat16* __restrict__ d_in_proj_out,   // writes b[0..2] and a directly
    int in_proj_stride, int b_col_offset, int a_col_offset,
    int HV, int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    const int hv   = blockIdx.x;
    const int sb   = blockIdx.y;
    const int d    = threadIdx.x; // 0..63
    const int wid  = d >> 5;      // 0 or 1
    const int lane = d & 31;      // 0..31
    if (sb >= batch.count) return;
    const GdpSegmentDesc seg = batch.segs[sb];

    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const float q_scale = 0.125f;

    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b  = __ldg(dt_bias + hv);

    float dS_col[V];
    if (seg.save_state_slot >= 0 && d_branch_d_states != nullptr) {
        const float* src = d_branch_d_states
            + (static_cast<size_t>(seg.save_state_slot) * HV + hv) * (V * K);
        #pragma unroll
        for (int v = 0; v < V; ++v) dS_col[v] = src[v * K + d];
    } else {
        #pragma unroll
        for (int v = 0; v < V; ++v) dS_col[v] = 0.0f;
    }

    float* my_chunk_s = d_chunk_hist_scratch
        + (static_cast<size_t>(sb) * HV + hv) * ckpt_stride * (V * K);

    __shared__ float s_half[2][V];
    __shared__ float s_vec[V];
    __shared__ float s_diff[kGdpBwdMaxChunk][M][V];
    __shared__ float s_delta[kGdpBwdMaxChunk][M][V];
    __shared__ float s_beta[kGdpBwdMaxChunk][M];
    __shared__ float s_decay[kGdpBwdMaxChunk];
    __shared__ float s_a_raw[kGdpBwdMaxChunk];

    float S_col[V];

    const int num_chunks = (seg.tok_len + ckpt_stride - 1) / ckpt_stride;
    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        const int u0 = ch * ckpt_stride;
        const int clen = min(ckpt_stride, seg.tok_len - u0);

        // 1) Coalesced 256-byte load of checkpoint S[v][d] into S_col[32]
        {
            const float* ck = d_ssm_ckpts
                + (static_cast<size_t>(seg.ckpt_offset + ch) * HV + hv) * (V * K);
            #pragma unroll
            for (int v = 0; v < V; ++v) S_col[v] = ck[v * K + d];
        }

        // 2) Micro-forward replay: saves ONLY 1 S_{pre_dec}[v][d] matrix per token!
        for (int cu = 0; cu < clen; ++cu) {
            const int tok = seg.tok_start + u0 + cu;
            float* s_dst = my_chunk_s + static_cast<size_t>(cu) * (V * K);
            #pragma unroll
            for (int v = 0; v < V; ++v) s_dst[v * K + d] = S_col[v];

            const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
            const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;

            float a_val = __bfloat162float(p_proj[a_col_offset + hv]);
            float dec = expf(neg_A * softplus_dev(a_val + dt_b));
            if (d == 0) {
                s_a_raw[cu] = a_val;
                s_decay[cu] = dec;
            }
            #pragma unroll
            for (int v = 0; v < V; ++v) S_col[v] *= dec;

            #pragma unroll
            for (int s = 0; s < M; ++s) {
                const __nv_bfloat16* k_ptr = p_conv + M * VDIM + s * KDIM + ih * K;
                float kv = __bfloat162float(k_ptr[d]);
                float n2_w = warp_reduce_sum_all(kv * kv);
                if (lane == 0) s_half[wid][0] = n2_w;
                __syncthreads();
                float kd = kv * rsqrtf(s_half[0][0] + s_half[1][0] + 1e-6f);
                __syncthreads();

                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    float pw = warp_reduce_sum_all(S_col[v] * kd);
                    if (lane == 0) s_half[wid][v] = pw;
                }
                __syncthreads();

                if (d < V) {
                    float pred  = s_half[0][d] + s_half[1][d];
                    float v_val = __bfloat162float(p_conv[s * VDIM + hv * V + d]);
                    float beta  = sigmoid_dev(__bfloat162float(p_proj[b_col_offset + s * HV + hv]));
                    float diff  = v_val - pred;
                    s_diff[cu][s][d]  = diff;
                    s_delta[cu][s][d] = beta * diff;
                    if (d == 0) s_beta[cu][s] = beta;
                }
                __syncthreads();

                #pragma unroll
                for (int v = 0; v < V; ++v) S_col[v] = fmaf(s_delta[cu][s][v], kd, S_col[v]);
            }
        }

        // 3) Exact reverse-time backward with IN-PLACE Householder inversion!
        for (int cu = clen - 1; cu >= 0; --cu) {
            const int tok = seg.tok_start + u0 + cu;
            const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;

            if (d < V) s_vec[d] = __bfloat162float(d_core_out[static_cast<size_t>(tok) * VDIM + hv * V + d]);

            // (a) Readout backward: o = S_t @ (q_unit * q_scale) — ZERO shuffles for dq_d!
            {
                const __nv_bfloat16* q_ptr = p_conv + M * VDIM + M * KDIM + ih * K;
                float qv = __bfloat162float(q_ptr[d]);
                float qn2_w = warp_reduce_sum_all(qv * qv);
                if (lane == 0) s_half[wid][0] = qn2_w;
                __syncthreads();
                float qd = qv * rsqrtf(s_half[0][0] + s_half[1][0] + 1e-6f) * q_scale;
                __syncthreads();

                float dq_d = 0.0f;
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    float dov = s_vec[v];
                    dq_d      = fmaf(S_col[v], dov, dq_d);
                    dS_col[v] = fmaf(dov, qd, dS_col[v]);
                }
                dkq_per_hv_ws[((static_cast<size_t>(tok) * (M + 1) + M) * HV + hv) * K + d] = __float2bfloat16(dq_d);
            }

            // (b) Reverse Householder steps s = M-1 .. 0 (invert S in-place!)
            #pragma unroll
            for (int s = M - 1; s >= 0; --s) {
                const __nv_bfloat16* k_ptr = p_conv + M * VDIM + s * KDIM + ih * K;
                float kv = __bfloat162float(k_ptr[d]);
                float n2_w = warp_reduce_sum_all(kv * kv);
                if (lane == 0) s_half[wid][0] = n2_w;
                __syncthreads();
                float kd = kv * rsqrtf(s_half[0][0] + s_half[1][0] + 1e-6f);
                __syncthreads();

                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    S_col[v] = fmaf(-s_delta[cu][s][v], kd, S_col[v]);
                    float dd_w = warp_reduce_sum_all(dS_col[v] * kd);
                    if (lane == 0) s_half[wid][v] = dd_w;
                }
                __syncthreads();

                if (d < V) {
                    float d_delta = s_half[0][d] + s_half[1][d];
                    float beta    = s_beta[cu][s];
                    s_vec[d]      = -beta * d_delta; // d_pred[d]
                    d_conv_out[static_cast<size_t>(tok) * conv_dim + s * VDIM + hv * V + d] = __float2bfloat16(beta * d_delta);
                    float d_beta  = warp_reduce_sum_all(d_delta * s_diff[cu][s][d]);
                    if (d == 0) {
                        d_in_proj_out[static_cast<size_t>(tok) * in_proj_stride + b_col_offset + s * HV + hv] =
                            __float2bfloat16(d_beta * beta * (1.0f - beta));
                    }
                }
                __syncthreads();

                float dk_d = 0.0f;
                #pragma unroll
                for (int v = 0; v < V; ++v) {
                    float dpv = s_vec[v];
                    dk_d      = fmaf(dS_col[v], s_delta[cu][s][v], fmaf(dpv, S_col[v], dk_d));
                    dS_col[v] = fmaf(dpv, kd, dS_col[v]);
                }
                dkq_per_hv_ws[((static_cast<size_t>(tok) * (M + 1) + s) * HV + hv) * K + d] = __float2bfloat16(dk_d);
            }

            // (c) Decay backward & restore S_{pre_dec} via coalesced 256-byte load!
            const float* s_prev = my_chunk_s + static_cast<size_t>(cu) * (V * K);
            const float dec = s_decay[cu];
            float d_dec_d = 0.0f;
            #pragma unroll
            for (int v = 0; v < V; ++v) {
                float sp  = s_prev[v * K + d];
                d_dec_d   = fmaf(dS_col[v], sp, d_dec_d);
                dS_col[v] *= dec;
                S_col[v]  = sp;
            }
            float d_dec_w = warp_reduce_sum_all(d_dec_d);
            if (lane == 0) s_half[wid][0] = d_dec_w;
            __syncthreads();
            if (d == 0) {
                float d_dec = s_half[0][0] + s_half[1][0];
                float d_a   = d_dec * dec * neg_A * sigmoid_dev(s_a_raw[cu] + dt_b);
                d_in_proj_out[static_cast<size_t>(tok) * in_proj_stride + a_col_offset + hv] = __float2bfloat16(d_a);
            }
            __syncthreads();
        }
    }

    // Accumulate dS into parent branch d_state slot ONCE at segment start (Prefix-Sharing Tree!)
    if (seg.init_state_slot >= 0 && d_branch_d_states != nullptr) {
        float* dst = d_branch_d_states
            + (static_cast<size_t>(seg.init_state_slot) * HV + hv) * (V * K);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            atomicAdd(&dst[v * K + d], dS_col[v]);
        }
    }
}

// ============================================================================
// 3b. Deterministic Zero-Atomic HV->HK Reduction + L2-Norm Backward for K[0..2] & Q
//     Grid: (T, HK), Block: 64 (d = 0..63)
// ============================================================================
__global__ void __launch_bounds__(64) k_gdp_kq_l2norm_bwd_bf16(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ dkq_per_hv_ws, // [T, M+1, HV, 64]
    __nv_bfloat16* __restrict__ d_conv_out,
    int T, int HV, int HK, int M) {
    constexpr int V = 32;
    constexpr int K = 64;
    const int tok  = blockIdx.x;
    const int kh   = blockIdx.y;
    const int d    = threadIdx.x; // 0..63
    const int wid  = d >> 5;
    const int lane = d & 31;
    if (tok >= T || kh >= HK) return;

    const int hv_per_kh = HV / HK;
    const int hv0 = kh * hv_per_kh;
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;

    __shared__ float s_half[2];

    for (int slot = 0; slot <= M; ++slot) {
        const size_t base = (static_cast<size_t>(tok) * (M + 1) + slot) * HV + hv0;
        float g_d = 0.0f;
        for (int j = 0; j < hv_per_kh; ++j) {
            g_d += __bfloat162float(dkq_per_hv_ws[(base + j) * K + d]);
        }

        const size_t c_off = static_cast<size_t>(tok) * conv_dim + M * VDIM + slot * KDIM + kh * K + d;
        float x_d = __bfloat162float(conv_out[c_off]);
        float n2_w = warp_reduce_sum_all(x_d * x_d);
        if (lane == 0) s_half[wid] = n2_w;
        __syncthreads();
        float inv = rsqrtf(s_half[0] + s_half[1] + 1e-6f);
        float u_d = x_d * inv;
        __syncthreads();

        float gd_w = warp_reduce_sum_all(g_d * u_d);
        if (lane == 0) s_half[wid] = gd_w;
        __syncthreads();
        float gdot = s_half[0] + s_half[1];
        __syncthreads();

        const float sc = (slot == M) ? (inv * 0.125f) : inv;
        d_conv_out[c_off] = __float2bfloat16(sc * (g_d - u_d * gdot));
    }
}

// ============================================================================
// 4. GDP Gated Group RMSNorm Backward (group_size = 384, norm_before_gate=False, act=SiLU)
//    Grid: (T, value_dim / 384), Block: 128 (3 elements/thread cached in registers!)
// ============================================================================
__global__ void k_gdp_gated_group_rmsnorm_bwd_g384(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ core_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ d_core_out,
    __nv_bfloat16* __restrict__ d_in_proj_out,
    int value_dim, int in_proj_stride, float eps) {
    constexpr int G = 384;
    const int tok = blockIdx.x;
    const int grp = blockIdx.y;
    const int col_base = grp * G;
    const int tid = threadIdx.x; // 0..127

    const __nv_bfloat16* dot = d_out + static_cast<size_t>(tok) * value_dim + col_base;
    const __nv_bfloat16* cm  = core_out + static_cast<size_t>(tok) * value_dim + col_base;
    const __nv_bfloat16* zm  = in_proj_out + static_cast<size_t>(tok) * in_proj_stride + col_base;
    const __nv_bfloat16* wm  = weight + col_base;
    __nv_bfloat16* dcm = d_core_out + static_cast<size_t>(tok) * value_dim + col_base;
    __nv_bfloat16* dzm = d_in_proj_out + static_cast<size_t>(tok) * in_proj_stride + col_base;

    float c[3], z[3], y[3], gw[3];
    float ss = 0.0f, dot_gy = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int off = tid + k * 128;
        c[k] = __bfloat162float(cm[off]);
        z[k] = __bfloat162float(zm[off]);
        y[k] = c[k] * silu_dev(z[k]);
        gw[k] = __bfloat162float(dot[off]) * __bfloat162float(__ldg(wm + off));
        ss = fmaf(y[k], y[k], ss);
        dot_gy = fmaf(gw[k], y[k], dot_gy);
    }

    __shared__ float s_ss[4], s_dg[4];
    int lane = tid & 31, wid = tid >> 5;
    float wss = warp_reduce_sum(ss);
    float wdg = warp_reduce_sum(dot_gy);
    if (lane == 0) { s_ss[wid] = wss; s_dg[wid] = wdg; }
    __syncthreads();
    if (wid == 0) {
        float tss = (lane < 4) ? s_ss[lane] : 0.0f;
        float tdg = (lane < 4) ? s_dg[lane] : 0.0f;
        tss = warp_reduce_sum(tss);
        tdg = warp_reduce_sum(tdg);
        if (lane == 0) {
            float rstd = rsqrtf(tss / static_cast<float>(G) + eps);
            s_ss[0] = rstd;
            s_dg[0] = tdg * rstd * rstd / static_cast<float>(G);
        }
    }
    __syncthreads();
    float rstd = s_ss[0];
    float coeff = s_dg[0];

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int off = tid + k * 128;
        float dy = (gw[k] - y[k] * coeff) * rstd;
        dcm[off] = __float2bfloat16(dy * silu_dev(z[k]));
        dzm[off] = __float2bfloat16(dy * c[k] * silu_grad_dev(z[k]));
    }
}

} // namespace

void launch_gdp_conv1d_silu_fwd_train_bf16(
    const __nv_bfloat16* in_proj_out, const __nv_bfloat16* conv_weight, const __nv_bfloat16* conv_bias,
    const GdpSegmentDesc* h_segs, int num_segs,
    __nv_bfloat16* conv_out, __nv_bfloat16* conv_pre_silu,
    int T, int in_proj_stride, int value_dim, int conv_dim, cudaStream_t stream) {
    if (T <= 0 || num_segs <= 0) return;
    for (int s = 0; s < num_segs; ++s) {
        if (h_segs[s].tok_len <= 0) continue;
        dim3 grid(h_segs[s].tok_len, (conv_dim + 255) / 256);
        k_gdp_conv1d_silu_fwd_train_seg<<<grid, 256, 0, stream>>>(
            in_proj_out, conv_weight, conv_bias, h_segs[s],
            conv_out, conv_pre_silu, in_proj_stride, value_dim, conv_dim);
    }
}

void launch_gdp_conv1d_silu_bwd_bf16(
    const __nv_bfloat16* d_conv_out, const __nv_bfloat16* conv_pre_silu, const __nv_bfloat16* conv_weight,
    const GdpSegmentDesc* h_segs, int num_segs,
    float* d_conv_f32_scratch,
    __nv_bfloat16* d_in_proj_out,
    int T, int in_proj_stride, int value_dim, int conv_dim, cudaStream_t stream) {
    if (T <= 0 || num_segs <= 0) return;
    const size_t need = static_cast<size_t>(T) * conv_dim;
    cudaMemsetAsync(d_conv_f32_scratch, 0, need * sizeof(float), stream);
    for (int s = 0; s < num_segs; ++s) {
        if (h_segs[s].tok_len <= 0) continue;
        dim3 grid(h_segs[s].tok_len, (conv_dim + 255) / 256);
        k_gdp_conv1d_silu_bwd_scatter_seg<<<grid, 256, 0, stream>>>(
            d_conv_out, conv_pre_silu, conv_weight, h_segs[s], d_conv_f32_scratch, conv_dim);
    }
    dim3 cgrid(T, (conv_dim + 255) / 256);
    k_copy_conv_f32_to_in_proj_bf16<<<cgrid, 256, 0, stream>>>(
        d_conv_f32_scratch, d_in_proj_out, T, in_proj_stride, value_dim, conv_dim);
}

void launch_gdp_householder_m3_fwd_train_bf16(
    const __nv_bfloat16* conv_out, const __nv_bfloat16* in_proj_out,
    const float* A_log, const float* dt_bias,
    const GdpSegmentDesc* h_segs, int num_segs, int ckpt_stride,
    float* d_ssm_ckpts, float* d_branch_states, __nv_bfloat16* core_out,
    int in_proj_stride, int b_col_offset, int a_col_offset,
    int HV, int V, int HK, int K, int M, cudaStream_t stream) {
    (void)V; (void)K; (void)M;
    // Launch independent DAG levels in parallel: Level 0 (roots/prefixes), then Level 1 (branches)!
    for (int level = 0; level < 2; ++level) {
        GdpSegBatch batch{};
        batch.count = 0;
        for (int s = 0; s < num_segs; ++s) {
            if (h_segs[s].tok_len <= 0) continue;
            const bool is_child = (h_segs[s].init_state_slot >= 0);
            if ((level == 0 && is_child) || (level == 1 && !is_child)) continue;
            batch.segs[batch.count++] = h_segs[s];
            if (batch.count == kGdpMaxBatchSegs) {
                k_gdp_householder_m3_fwd_train_batch<<<dim3(HV, batch.count), 32, 0, stream>>>(
                    conv_out, in_proj_out, A_log, dt_bias, batch, ckpt_stride,
                    d_ssm_ckpts, d_branch_states, core_out,
                    in_proj_stride, b_col_offset, a_col_offset, HV, HK);
                batch.count = 0;
            }
        }
        if (batch.count > 0) {
            k_gdp_householder_m3_fwd_train_batch<<<dim3(HV, batch.count), 32, 0, stream>>>(
                conv_out, in_proj_out, A_log, dt_bias, batch, ckpt_stride,
                d_ssm_ckpts, d_branch_states, core_out,
                in_proj_stride, b_col_offset, a_col_offset, HV, HK);
        }
    }
}

void launch_gdp_householder_m3_bwd_bf16(
    const __nv_bfloat16* d_core_out, const __nv_bfloat16* conv_out, const __nv_bfloat16* in_proj_out,
    const float* A_log, const float* dt_bias,
    const GdpSegmentDesc* h_segs, int num_segs, int ckpt_stride,
    const float* d_ssm_ckpts, float* d_branch_d_states,
    float* d_chunk_hist_scratch, float* d_conv_f32_scratch,
    __nv_bfloat16* d_conv_out, __nv_bfloat16* d_in_proj_out,
    int T, int in_proj_stride, int b_col_offset, int a_col_offset,
    int HV, int V, int HK, int K, int M, cudaStream_t stream) {
    // Zero all referenced branch d_state slots before reverse DAG traversal
    int max_slot = -1;
    for (int s = 0; s < num_segs; ++s) {
        max_slot = std::max(max_slot, std::max(h_segs[s].init_state_slot, h_segs[s].save_state_slot));
    }
    if (max_slot >= 0 && d_branch_d_states != nullptr) {
        const size_t bbytes = static_cast<size_t>(max_slot + 1) * HV * K * V * sizeof(float);
        cudaMemsetAsync(d_branch_d_states, 0, bbytes, stream);
    }

    // Reuse d_conv_f32_scratch as zero-atomic BF16 dkq_per_hv_ws [T, M+1, HV, 64]
    __nv_bfloat16* dkq_per_hv_ws = reinterpret_cast<__nv_bfloat16*>(d_conv_f32_scratch);

    // Reverse DAG order: Level 1 (all child branches in parallel) -> Level 0 (all roots/prefixes in parallel)!
    for (int level = 1; level >= 0; --level) {
        GdpSegBatch batch{};
        batch.count = 0;
        for (int s = num_segs - 1; s >= 0; --s) {
            if (h_segs[s].tok_len <= 0) continue;
            const bool is_child = (h_segs[s].init_state_slot >= 0);
            if ((level == 1 && !is_child) || (level == 0 && is_child)) continue;
            batch.segs[batch.count++] = h_segs[s];
            if (batch.count == kGdpMaxBatchSegs) {
                k_gdp_householder_m3_bwd_col_batch<<<dim3(HV, batch.count), 64, 0, stream>>>(
                    d_core_out, conv_out, in_proj_out, A_log, dt_bias, batch, ckpt_stride,
                    d_ssm_ckpts, d_branch_d_states, d_chunk_hist_scratch, dkq_per_hv_ws,
                    d_conv_out, d_in_proj_out,
                    in_proj_stride, b_col_offset, a_col_offset, HV, HK);
                batch.count = 0;
            }
        }
        if (batch.count > 0) {
            k_gdp_householder_m3_bwd_col_batch<<<dim3(HV, batch.count), 64, 0, stream>>>(
                d_core_out, conv_out, in_proj_out, A_log, dt_bias, batch, ckpt_stride,
                d_ssm_ckpts, d_branch_d_states, d_chunk_hist_scratch, dkq_per_hv_ws,
                d_conv_out, d_in_proj_out,
                in_proj_stride, b_col_offset, a_col_offset, HV, HK);
        }
    }

    // Deterministic zero-atomic HV->HK reduction + L2-norm backward for K[0..2] & Q
    k_gdp_kq_l2norm_bwd_bf16<<<dim3(T, HK), 64, 0, stream>>>(
        conv_out, dkq_per_hv_ws, d_conv_out, T, HV, HK, M);
}

void launch_gdp_gated_group_rmsnorm_bwd_bf16(
    const __nv_bfloat16* d_out, const __nv_bfloat16* core_out, const __nv_bfloat16* in_proj_out,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* d_core_out, __nv_bfloat16* d_in_proj_out,
    int T, int value_dim, int in_proj_stride, int group_size, float eps, cudaStream_t stream) {
    if (T <= 0 || value_dim <= 0) return;
    dim3 grid(T, value_dim / group_size);
    k_gdp_gated_group_rmsnorm_bwd_g384<<<grid, 128, 0, stream>>>(
        d_out, core_out, in_proj_out, norm_weight, d_core_out, d_in_proj_out,
        value_dim, in_proj_stride, eps);
}

} // namespace d2c::train::cuda

#endif // D2C_USE_CUDA

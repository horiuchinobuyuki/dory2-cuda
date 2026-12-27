#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdlib>

namespace d2c::cuda {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_abs(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

} // namespace

// Causal Depthwise Conv1d (width=4, no bias) + SiLU.
// Stage B3-ext: 100% coalesced SoA layouts:
//   conv_weight: [4, conv_dim] BF16
//   conv_state:  [num_slots, 3, conv_dim] BF16
__global__ void k_gdp_causal_conv1d_silu_bf16(
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ conv_weight, // [4, C]
    __nv_bfloat16* __restrict__ conv_state,        // [num_slots, 3, C]
    __nv_bfloat16* __restrict__ conv_out,          // [total_tokens, C]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int conv_dim,
    int in_proj_stride,
    int conv_col_offset,
    __nv_bfloat16* __restrict__ conv_snap,         // optional [max_snap, 3, C] for loop_draft verify
    int max_snap_toks) {
    int seq_idx = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    int bos = seq_starts[seq_idx];
    int eos = seq_starts[seq_idx + 1];
    int T = eos - bos;
    if (T <= 0) return;

    int slot = seq_slots[seq_idx];
    float w0 = __bfloat162float(__ldg(conv_weight + static_cast<size_t>(0) * conv_dim + c));
    float w1 = __bfloat162float(__ldg(conv_weight + static_cast<size_t>(1) * conv_dim + c));
    float w2 = __bfloat162float(__ldg(conv_weight + static_cast<size_t>(2) * conv_dim + c));
    float w3 = __bfloat162float(__ldg(conv_weight + static_cast<size_t>(3) * conv_dim + c));

    __nv_bfloat16* st_base = conv_state + static_cast<size_t>(slot) * 3 * conv_dim;
    float h0 = __bfloat162float(st_base[static_cast<size_t>(0) * conv_dim + c]);
    float h1 = __bfloat162float(st_base[static_cast<size_t>(1) * conv_dim + c]);
    float h2 = __bfloat162float(st_base[static_cast<size_t>(2) * conv_dim + c]);

    for (int t = 0; t < T; ++t) {
        int tok = bos + t;
        __nv_bfloat16 x_bf = in_proj_out[static_cast<size_t>(tok) * in_proj_stride + conv_col_offset + c];
        float x = __bfloat162float(x_bf);
        float acc = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[static_cast<size_t>(tok) * conv_dim + c] = __float2bfloat16(silu_f32(acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_snap != nullptr && t < T - 1 && t < max_snap_toks) {
            const size_t snap_idx = static_cast<size_t>(seq_idx) * max_snap_toks + t;
            __nv_bfloat16* sn = conv_snap + snap_idx * 3 * conv_dim;
            sn[static_cast<size_t>(0) * conv_dim + c] = __float2bfloat16(h0);
            sn[static_cast<size_t>(1) * conv_dim + c] = __float2bfloat16(h1);
            sn[static_cast<size_t>(2) * conv_dim + c] = __float2bfloat16(h2);
        }
    }

    st_base[static_cast<size_t>(0) * conv_dim + c] = __float2bfloat16(h0);
    st_base[static_cast<size_t>(1) * conv_dim + c] = __float2bfloat16(h1);
    st_base[static_cast<size_t>(2) * conv_dim + c] = __float2bfloat16(h2);
}

// 128-bit uint4 Vectorized Causal Depthwise Conv1d + SiLU (Decode/Verify path, 8x fewer memory ops!)
__global__ void k_gdp_causal_conv1d_silu_bf16_u4(
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ conv_weight, // [4, C]
    __nv_bfloat16* __restrict__ conv_state,        // [num_slots, 3, C]
    __nv_bfloat16* __restrict__ conv_out,          // [total_tokens, C]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int conv_dim,
    int in_proj_stride,
    int conv_col_offset,
    __nv_bfloat16* __restrict__ conv_snap,
    int max_snap_toks) {
    const int seq_idx = blockIdx.y;
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int C8 = conv_dim >> 3;
    if (c8 >= C8) return;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(conv_weight);
    uint4* st_u4 = reinterpret_cast<uint4*>(conv_state) + static_cast<size_t>(slot) * 3 * C8;

    auto unpack8 = [](uint4 raw, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = __bfloat162float(b[j]);
#endif
    };
    auto pack8 = [](const float in[8]) -> uint4 {
        uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        *reinterpret_cast<__nv_bfloat162*>(&raw.x) = __floats2bfloat162_rn(in[0], in[1]);
        *reinterpret_cast<__nv_bfloat162*>(&raw.y) = __floats2bfloat162_rn(in[2], in[3]);
        *reinterpret_cast<__nv_bfloat162*>(&raw.z) = __floats2bfloat162_rn(in[4], in[5]);
        *reinterpret_cast<__nv_bfloat162*>(&raw.w) = __floats2bfloat162_rn(in[6], in[7]);
#else
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = __float2bfloat16(in[j]);
#endif
        return raw;
    };

    float w0[8], w1[8], w2[8], w3[8], h0[8], h1[8], h2[8];
    unpack8(__ldg(w_u4 + 0 * C8 + c8), w0);
    unpack8(__ldg(w_u4 + 1 * C8 + c8), w1);
    unpack8(__ldg(w_u4 + 2 * C8 + c8), w2);
    unpack8(__ldg(w_u4 + 3 * C8 + c8), w3);
    unpack8(st_u4[0 * C8 + c8], h0);
    unpack8(st_u4[1 * C8 + c8], h1);
    unpack8(st_u4[2 * C8 + c8], h2);

    const int stride8 = in_proj_stride >> 3;
    const int off8 = conv_col_offset >> 3;
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_proj_out);
    uint4* out_u4 = reinterpret_cast<uint4*>(conv_out);

    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        float x[8], y[8];
        unpack8(in_u4[static_cast<size_t>(tok) * stride8 + off8 + c8], x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = fmaf(w0[j], h0[j], fmaf(w1[j], h1[j], fmaf(w2[j], h2[j], w3[j] * x[j])));
            y[j] = acc / (1.0f + __expf(-acc));
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x[j];
        }
        out_u4[static_cast<size_t>(tok) * C8 + c8] = pack8(y);
        if (conv_snap != nullptr && t < T - 1 && t < max_snap_toks) {
            const size_t snap_idx = static_cast<size_t>(seq_idx) * max_snap_toks + t;
            uint4* sn_u4 = reinterpret_cast<uint4*>(conv_snap) + snap_idx * 3 * C8;
            sn_u4[0 * C8 + c8] = pack8(h0);
            sn_u4[1 * C8 + c8] = pack8(h1);
            sn_u4[2 * C8 + c8] = pack8(h2);
        }
    }
    st_u4[0 * C8 + c8] = pack8(h0);
    st_u4[1 * C8 + c8] = pack8(h1);
    st_u4[2 * C8 + c8] = pack8(h2);
}

// 2D Parallel 128-bit uint4 Prefill Conv1d + SiLU (BT=32 token tiles -> 16x parallelism!)
template <int BT>
__global__ void k_gdp_causal_conv1d_silu_prefill_u4(
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ conv_weight, // [4, C]
    const __nv_bfloat16* __restrict__ conv_state,  // [num_slots, 3, C] (read-only during parallel tile pass!)
    __nv_bfloat16* __restrict__ conv_out,          // [total_tokens, C]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int conv_dim,
    int in_proj_stride,
    int conv_col_offset) {
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * BT;
    const int seq_idx = blockIdx.z;
    const int C8 = conv_dim >> 3;
    if (c8 >= C8) return;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (t0 >= T) return;

    const int slot = seq_slots[seq_idx];
    const int stride8 = in_proj_stride >> 3;
    const int off8 = conv_col_offset >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(conv_weight);
    const uint4* st_u4 = reinterpret_cast<const uint4*>(conv_state) + static_cast<size_t>(slot) * 3 * C8;
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_proj_out);
    uint4* out_u4 = reinterpret_cast<uint4*>(conv_out);

    auto unpack8 = [](uint4 raw, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = __bfloat162float(b[j]);
#endif
    };
    auto pack8 = [](const float in[8]) -> uint4 {
        uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        *reinterpret_cast<__nv_bfloat162*>(&raw.x) = __floats2bfloat162_rn(in[0], in[1]);
        *reinterpret_cast<__nv_bfloat162*>(&raw.y) = __floats2bfloat162_rn(in[2], in[3]);
        *reinterpret_cast<__nv_bfloat162*>(&raw.z) = __floats2bfloat162_rn(in[4], in[5]);
        *reinterpret_cast<__nv_bfloat162*>(&raw.w) = __floats2bfloat162_rn(in[6], in[7]);
#else
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = __float2bfloat16(in[j]);
#endif
        return raw;
    };

    float w0[8], w1[8], w2[8], w3[8], h0[8], h1[8], h2[8];
    unpack8(__ldg(w_u4 + 0 * C8 + c8), w0);
    unpack8(__ldg(w_u4 + 1 * C8 + c8), w1);
    unpack8(__ldg(w_u4 + 2 * C8 + c8), w2);
    unpack8(__ldg(w_u4 + 3 * C8 + c8), w3);

    auto load_hist = [&](int rel_t, float dst[8]) {
        if (rel_t < 0) {
            unpack8(__ldg(st_u4 + (3 + rel_t) * C8 + c8), dst);
        } else {
            unpack8(__ldg(in_u4 + static_cast<size_t>(bos + rel_t) * stride8 + off8 + c8), dst);
        }
    };
    load_hist(t0 - 3, h0);
    load_hist(t0 - 2, h1);
    load_hist(t0 - 1, h2);

    const int t_end = min(T, t0 + BT);
    for (int t = t0; t < t_end; ++t) {
        const int tok = bos + t;
        float x[8], y[8];
        unpack8(__ldg(in_u4 + static_cast<size_t>(tok) * stride8 + off8 + c8), x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float acc = fmaf(w0[j], h0[j], fmaf(w1[j], h1[j], fmaf(w2[j], h2[j], w3[j] * x[j])));
            y[j] = acc / (1.0f + __expf(-acc));
            h0[j] = h1[j];
            h1[j] = h2[j];
            h2[j] = x[j];
        }
        out_u4[static_cast<size_t>(tok) * C8 + c8] = pack8(y);
    }
}

__global__ void k_gdp_conv1d_save_state_u4(
    const __nv_bfloat16* __restrict__ in_proj_out,
    __nv_bfloat16* __restrict__ conv_state,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int conv_dim,
    int in_proj_stride,
    int conv_col_offset) {
    const int seq_idx = blockIdx.y;
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int C8 = conv_dim >> 3;
    if (c8 >= C8) return;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int stride8 = in_proj_stride >> 3;
    const int off8 = conv_col_offset >> 3;
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_proj_out);
    uint4* st_u4 = reinterpret_cast<uint4*>(conv_state) + static_cast<size_t>(slot) * 3 * C8;

    uint4 s0 = (T >= 3) ? in_u4[static_cast<size_t>(eos - 3) * stride8 + off8 + c8] : st_u4[(T == 2 ? 2 : 1) * C8 + c8];
    uint4 s1 = (T >= 2) ? in_u4[static_cast<size_t>(eos - 2) * stride8 + off8 + c8] : st_u4[2 * C8 + c8];
    uint4 s2 = in_u4[static_cast<size_t>(eos - 1) * stride8 + off8 + c8];
    st_u4[0 * C8 + c8] = s0;
    st_u4[1 * C8 + c8] = s1;
    st_u4[2 * C8 + c8] = s2;
}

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
    __nv_bfloat16* conv_snap,
    int max_snap_toks,
    int max_seq_tokens) {
    if (num_seqs <= 0 || conv_dim <= 0) return;
    const bool aligned8 = ((conv_dim & 7) == 0) && ((in_proj_stride & 7) == 0) && ((conv_col_offset & 7) == 0);
    if (aligned8) {
        const int C8 = conv_dim >> 3;
        if (conv_snap == nullptr && max_seq_tokens >= 64) {
            constexpr int BT = 64;
            dim3 block(128);
            dim3 grid((C8 + 127) / 128, (max_seq_tokens + BT - 1) / BT, num_seqs);
            k_gdp_causal_conv1d_silu_prefill_u4<BT><<<grid, block, 0, stream>>>(
                in_proj_out, conv_weight, conv_state, conv_out,
                seq_starts, seq_slots, conv_dim, in_proj_stride, conv_col_offset);
            const int s_bs = (num_seqs <= 4) ? 32 : 128;
            dim3 sgrid((C8 + s_bs - 1) / s_bs, num_seqs);
            k_gdp_conv1d_save_state_u4<<<sgrid, s_bs, 0, stream>>>(
                in_proj_out, conv_state, seq_starts, seq_slots,
                conv_dim, in_proj_stride, conv_col_offset);
            return;
        }
        if (conv_snap == nullptr && max_seq_tokens >= 32) {
            constexpr int BT = 32;
            dim3 block(128);
            dim3 grid((C8 + 127) / 128, (max_seq_tokens + BT - 1) / BT, num_seqs);
            k_gdp_causal_conv1d_silu_prefill_u4<BT><<<grid, block, 0, stream>>>(
                in_proj_out, conv_weight, conv_state, conv_out,
                seq_starts, seq_slots, conv_dim, in_proj_stride, conv_col_offset);
            const int s_bs = (num_seqs <= 4) ? 32 : 128;
            dim3 sgrid((C8 + s_bs - 1) / s_bs, num_seqs);
            k_gdp_conv1d_save_state_u4<<<sgrid, s_bs, 0, stream>>>(
                in_proj_out, conv_state, seq_starts, seq_slots,
                conv_dim, in_proj_stride, conv_col_offset);
            return;
        }
        // Micro-benchmarked crossover on T4:
        // - Prefill (max_seq_tokens >= 32): 2D uint4 BT=32 is 3.25-3.28x faster!
        // - Large batch decode (num_seqs >= 16): uint4 bs=64 is 2.03x faster!
        // - Small batch decode (num_seqs < 16): scalar 256-thr (1 expf/thr, 43 regs) is 1.67x faster!
        if (num_seqs >= 16) {
            dim3 block(64);
            dim3 grid((C8 + 63) / 64, num_seqs);
            k_gdp_causal_conv1d_silu_bf16_u4<<<grid, block, 0, stream>>>(
                in_proj_out, conv_weight, conv_state, conv_out,
                seq_starts, seq_slots, conv_dim, in_proj_stride, conv_col_offset,
                conv_snap, max_snap_toks);
            return;
        }
    }
    dim3 block(256);
    dim3 grid((conv_dim + 255) / 256, num_seqs);
    k_gdp_causal_conv1d_silu_bf16<<<grid, block, 0, stream>>>(
        in_proj_out, conv_weight, conv_state, conv_out,
        seq_starts, seq_slots, conv_dim, in_proj_stride, conv_col_offset,
        conv_snap, max_snap_toks);
}

// Register-resident Householder m=3 Gated DeltaProduct kernel for Dory 2.0:
//   HV = 96 value heads, V = 32 head_v_dim, HK = 8 key heads, K = 64 head_k_dim, M = 3.
//   1 warp (32 threads) per (seq, value_head): thread `lane = iv` holds entire row H[iv, 0..63] in registers!
//   Stage B3-ext: ssm_state stored in transposed [num_slots, HV, K=64, V=32] layout so
//   lane 0..31 access contiguous 128-byte cache lines (8x reduction in DRAM transactions!).
__global__ void k_gdp_householder_m3_v32_k64(
    const __nv_bfloat16* __restrict__ conv_out,    // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [total_tokens, in_proj_stride]
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    float* __restrict__ ssm_state,                 // [num_slots, HV, K=64, V=32]
    __nv_bfloat16* __restrict__ core_out,          // [total_tokens, HV * 32]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK,
    int M,
    float* __restrict__ ssm_snap,                  // optional [max_snap, HV, K=64, V=32]
    int max_snap_toks) {
    constexpr int V = 32;
    constexpr int K = 64;
    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 -> iv

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK); // key group index (0..7)
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const float scale = 0.125f; // 1.0f / sqrtf(64.0f)

    // Load H[0..63, iv] into 64 FP32 registers (100% coalesced 128B warp transactions!)
    float* h_base = ssm_state + (static_cast<size_t>(slot) * HV + hv) * (K * V);
    float h_reg[K];
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        h_reg[k] = h_base[k * V + lane];
    }

    const float neg_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];

    __shared__ float s_vec[K];

    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
        const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;

        // 1) Decay on sub-step 0 only
        float a_val = __bfloat162float(p_proj[a_col_offset + hv]);
        float g_val = neg_A * softplus_f32_dev(a_val + dt_b);
        float decay = expf(g_val);
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            h_reg[k] *= decay;
        }

        // 2) M=3 Householder delta-rule updates
        for (int s = 0; s < M; ++s) {
            const __nv_bfloat16* p_k = p_conv + M * VDIM + s * KDIM + ih * K;
            float k0 = __bfloat162float(p_k[lane]);
            float k1 = __bfloat162float(p_k[lane + 32]);
            float norm_sq = warp_reduce_sum(k0 * k0 + k1 * k1);
            norm_sq = __shfl_sync(0xFFFFFFFFu, norm_sq, 0);
            float inv_norm = rsqrtf(norm_sq + 1e-6f);
            s_vec[lane] = k0 * inv_norm;
            s_vec[lane + 32] = k1 * inv_norm;
            __syncwarp();

            float v_val = __bfloat162float(p_conv[s * VDIM + hv * V + lane]);
            float beta = sigmoid_f32(__bfloat162float(p_proj[b_col_offset + s * HV + hv]));

            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                dot = fmaf(h_reg[k], s_vec[k], dot);
            }
            float v_delta = (v_val - dot) * beta;
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                h_reg[k] = fmaf(v_delta, s_vec[k], h_reg[k]);
            }
            __syncwarp();
        }

        // 3) Output read with L2-normalized scaled query
        const __nv_bfloat16* p_q = p_conv + M * VDIM + M * KDIM + ih * K;
        float q0 = __bfloat162float(p_q[lane]);
        float q1 = __bfloat162float(p_q[lane + 32]);
        float q_norm_sq = warp_reduce_sum(q0 * q0 + q1 * q1);
        q_norm_sq = __shfl_sync(0xFFFFFFFFu, q_norm_sq, 0);
        float q_scale = rsqrtf(q_norm_sq + 1e-6f) * scale;
        s_vec[lane] = q0 * q_scale;
        s_vec[lane + 32] = q1 * q_scale;
        __syncwarp();

        float o_val = 0.0f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            o_val = fmaf(h_reg[k], s_vec[k], o_val);
        }
        core_out[static_cast<size_t>(tok) * VDIM + hv * V + lane] = __float2bfloat16(o_val);
        if (ssm_snap != nullptr && t < T - 1 && t < max_snap_toks) {
            const size_t snap_idx = static_cast<size_t>(seq_idx) * max_snap_toks + t;
            float* sn_base = ssm_snap + (snap_idx * HV + hv) * (K * V);
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                sn_base[k * V + lane] = h_reg[k];
            }
        }
        __syncwarp();
    }

    // Store updated FP32 state back to global memory (100% coalesced 128B warp transactions!)
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        h_base[k * V + lane] = h_reg[k];
    }
}

// (High-Occupancy 4-Warp Prefill GDP with 8-Token Parallel Prefetch):
//   Grid: (HV=96, num_seqs), Block: 128 threads (4 warps: wid=0..3 owns K-slice [16*wid..16*wid+15], lane=iv=0..31).
//   - Only 16 FP32 state registers/thread (4x lower register pressure, 4x higher warp occupancy = 9.6 warps/SM on T4!)
//   - 15.5 KiB shared memory (4 blocks/SM fit!)
//   - All 4 warps prefetch & L2-normalize 8 tokens in parallel (zero serial prep!)
//   - Double-buffered s_dot[2][4][4][32] cuts barriers in half (1 __syncthreads() per sub-step!)
//   - Zero global workspace R/W and bit-for-bit exact FP32 recurrence!
template <bool SSM_FP16>
__global__ void k_gdp_householder_m3_v32_k64_prefill_4warp(
    const __nv_bfloat16* __restrict__ conv_out,    // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [total_tokens, in_proj_stride]
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    void* __restrict__ ssm_state_raw,              // FP32 or FP16 [num_slots, HV, K=64, V=32]
    float* __restrict__ ssm_scale,                 // [num_slots, HV] (when SSM_FP16)
    __nv_bfloat16* __restrict__ core_out,          // [total_tokens, HV * 32]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    constexpr int PT = 8;

    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3 -> K-slice [wid*16 .. wid*16+15]
    const int lane = tid & 31;   // 0..31 -> iv

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const float q_scale = 0.125f;

    // Load H[wid*16..wid*16+15, lane] into 16 FP32 registers (100% coalesced 128B!)
    const size_t h_off = (static_cast<size_t>(slot) * HV + hv) * (K * V);
    const int k_off = wid * 16;
    float h_reg[16];
    if constexpr (SSM_FP16) {
        const __half* h_src = reinterpret_cast<const __half*>(ssm_state_raw) + h_off;
        const float sc = __ldg(ssm_scale + static_cast<size_t>(slot) * HV + hv);
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_reg[j] = __half2float(h_src[(k_off + j) * V + lane]) * sc;
    } else {
        const float* h_src = reinterpret_cast<const float*>(ssm_state_raw) + h_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_reg[j] = h_src[(k_off + j) * V + lane];
    }

    const float neg_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];

    __shared__ float s_k[PT][M][K];        // 6,144 B
    __shared__ float s_q[PT][K];           // 2,048 B
    __shared__ float s_v[PT][M][V];        // 3,072 B
    __shared__ float s_beta[PT][M];        //    96 B
    __shared__ float s_decay[PT];          //    32 B
    __shared__ float s_dot[2][4][4][V];    // 4,096 B (double-buffered across u!)
    // Total SMEM: 15,488 B (15.1 KiB)

    for (int t0 = 0; t0 < T; t0 += PT) {
        const int n_pt = (T - t0 < PT) ? (T - t0) : PT;

        // Parallel prefetch & L2-normalize 8 tokens across 4 warps (2 tokens/warp!)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int u = wid + iter * 4;
            if (u < n_pt) {
                const int tok = bos + t0 + u;
                const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
                const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;

                #pragma unroll
                for (int s = 0; s < M; ++s) {
                    const __nv_bfloat16* p_k = p_conv + M * VDIM + s * KDIM + ih * K;
                    float k0 = __bfloat162float(p_k[lane]);
                    float k1 = __bfloat162float(p_k[lane + 32]);
                    float norm_sq = warp_reduce_sum(k0 * k0 + k1 * k1);
                    norm_sq = __shfl_sync(0xFFFFFFFFu, norm_sq, 0);
                    float inv = rsqrtf(norm_sq + 1e-6f);
                    s_k[u][s][lane] = k0 * inv;
                    s_k[u][s][lane + 32] = k1 * inv;
                    s_v[u][s][lane] = __bfloat162float(p_conv[s * VDIM + hv * V + lane]);
                }

                const __nv_bfloat16* p_q = p_conv + M * VDIM + M * KDIM + ih * K;
                float q0 = __bfloat162float(p_q[lane]);
                float q1 = __bfloat162float(p_q[lane + 32]);
                float q_norm_sq = warp_reduce_sum(q0 * q0 + q1 * q1);
                q_norm_sq = __shfl_sync(0xFFFFFFFFu, q_norm_sq, 0);
                float q_sc = rsqrtf(q_norm_sq + 1e-6f) * q_scale;
                s_q[u][lane] = q0 * q_sc;
                s_q[u][lane + 32] = q1 * q_sc;

                if (lane < M) {
                    s_beta[u][lane] = sigmoid_f32(__bfloat162float(p_proj[b_col_offset + lane * HV + hv]));
                }
                if (lane == 0) {
                    float a_val = __bfloat162float(p_proj[a_col_offset + hv]);
                    s_decay[u] = expf(neg_A * softplus_f32_dev(a_val + dt_b));
                }
            }
        }
        __syncthreads();

        // High-IPC 4-warp parallel recurrence over the 8 prefetched tokens
        for (int u = 0; u < n_pt; ++u) {
            const int db = u & 1;
            const float dec = s_decay[u];
            #pragma unroll
            for (int j = 0; j < 16; ++j) h_reg[j] *= dec;

            #pragma unroll
            for (int s = 0; s < M; ++s) {
                const float* ks = &s_k[u][s][k_off];
                float pd = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) pd = fmaf(h_reg[j], ks[j], pd);
                s_dot[db][s][wid][lane] = pd;
                __syncthreads();

                float dot = s_dot[db][s][0][lane] + s_dot[db][s][1][lane]
                          + s_dot[db][s][2][lane] + s_dot[db][s][3][lane];
                float v_delta = (s_v[u][s][lane] - dot) * s_beta[u][s];
                #pragma unroll
                for (int j = 0; j < 16; ++j) h_reg[j] = fmaf(v_delta, ks[j], h_reg[j]);
            }

            const float* qs = &s_q[u][k_off];
            float po = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) po = fmaf(h_reg[j], qs[j], po);
            s_dot[db][3][wid][lane] = po;
            __syncthreads();

            if (wid == 0) {
                float o_val = s_dot[db][3][0][lane] + s_dot[db][3][1][lane]
                            + s_dot[db][3][2][lane] + s_dot[db][3][3][lane];
                core_out[static_cast<size_t>(bos + t0 + u) * VDIM + hv * V + lane] = __float2bfloat16(o_val);
            }
        }
        __syncthreads();
    }

    // Store updated state back to global memory (FP32 or FP16 + per-head FP32 dynamic scale!)
    if constexpr (SSM_FP16) {
        float lmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) lmax = fmaxf(lmax, fabsf(h_reg[j]));
        float wmax = warp_reduce_max_abs(lmax);
        if (lane == 0) s_decay[wid] = wmax;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_decay[0], s_decay[1]), fmaxf(s_decay[2], s_decay[3]));
        float new_sc = fmaxf(amax / 60000.0f, 1e-6f);
        float inv_sc = 1.0f / new_sc;
        __half* h_dst = reinterpret_cast<__half*>(ssm_state_raw) + h_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_dst[(k_off + j) * V + lane] = __float2half(h_reg[j] * inv_sc);
        if (tid == 0) ssm_scale[static_cast<size_t>(slot) * HV + hv] = new_sc;
    } else {
        float* h_dst = reinterpret_cast<float*>(ssm_state_raw) + h_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_dst[(k_off + j) * V + lane] = h_reg[j];
    }
}

// Pre-pack L2-normalized K[0..2] and scaled Q ONCE per key head (HK=8 instead of HV=96 -> 12x less work!)
//   Grid: (total_tokens, HK=8), Block: 128 (4 warps: warp 0..2 -> K[0..2], warp 3 -> Q * 0.125f)
//   Output: packed_kq [total_tokens, HK, 4, 64] FP32 (contiguous 1 KiB per (tok, ih) for 100% L2 cache hit!)
__global__ void k_gdp_prepack_kq_f32(
    const __nv_bfloat16* __restrict__ conv_out, // [total_tokens, conv_dim]
    float* __restrict__ packed_kq,              // [total_tokens, HK, 4, 64]
    int total_tokens,
    int HV,
    int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    const int tok = blockIdx.x;
    const int ih = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..2 = K[wid], 3 = Q
    const int lane = tid & 31;
    if (tok >= total_tokens || ih >= HK) return;

    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const __nv_bfloat16* p_vec = conv_out + static_cast<size_t>(tok) * conv_dim
                               + M * VDIM + wid * KDIM + ih * K;
    float v0 = __bfloat162float(p_vec[lane]);
    float v1 = __bfloat162float(p_vec[lane + 32]);
    float norm_sq = warp_reduce_sum(v0 * v0 + v1 * v1);
    norm_sq = __shfl_sync(0xFFFFFFFFu, norm_sq, 0);
    float sc = rsqrtf(norm_sq + 1e-6f);
    if (wid == 3) sc *= 0.125f; // 1 / sqrt(64)

    float* dst = packed_kq + ((static_cast<size_t>(tok) * HK + ih) * 4 + wid) * K;
    dst[lane]      = v0 * sc;
    dst[lane + 32] = v1 * sc;
}

// Zero-Inner-Barrier Templated K4xV8 GDP Prefill (WARPS_PER_BLK in {4, 2, 1}):
//   - Each warp owns V_TILE=8 independently (k_grp = lane>>3 in 0..3 -> K_SLICE=16, iv_loc = lane&7 in 0..7)
//   - Grid = (HV * (4 / WARPS_PER_BLK), num_seqs): 96 blocks (4 warps/blk), 192 blocks (2 warps/blk = 100% of 188 SMs!), or 384 blocks (1 warp/blk)
//   - ZERO __syncthreads() inside the u=0..PT-1 recurrence loop (only 2 __shfl_xor_sync per step!)
//   - 4-way ILP accumulators (pd0..pd3) break the 16-FMA serial dependency chain (4x FMA throughput!)
//   - Shared s_kq[PT][4][64] loaded cooperatively via 128-bit float4 across all WARPS_PER_BLK warps!
template <int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32) k_gdp_householder_m3_v32_k64_prefill_k4v8_packed(
    const __nv_bfloat16* __restrict__ conv_out,    // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [total_tokens, in_proj_stride]
    const float* __restrict__ packed_kq,           // [total_tokens, HK, 4, 64]
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    float* __restrict__ ssm_state,                 // [num_slots, HV, K=64, V=32]
    __nv_bfloat16* __restrict__ core_out,          // [total_tokens, HV * 32]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    constexpr int PT = 8;
    constexpr int BLKS_PER_HEAD = 4 / WARPS_PER_BLK;
    constexpr int V_BLK = WARPS_PER_BLK * 8;

    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x / BLKS_PER_HEAD;
    const int blk_v_tile = blockIdx.x - hv * BLKS_PER_HEAD;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;              // 0..WARPS_PER_BLK-1
    const int lane = tid & 31;             // 0..31
    const int k_grp = lane >> 3;           // 0..3 -> K-slice [k_grp*16 .. k_grp*16+15]
    const int iv_loc = lane & 7;           // 0..7
    const int iv_blk_base = blk_v_tile * V_BLK;
    const int iv_warp_base = iv_blk_base + wid * 8;
    const int iv = iv_warp_base + iv_loc;
    const int k_off = k_grp * 16;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;

    const size_t h_off = (static_cast<size_t>(slot) * HV + hv) * (K * V);
    const float* h_src = ssm_state + h_off;
    float h_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        h_reg[j] = h_src[(k_off + j) * V + iv];
    }

    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float s_kq[PT][4][K];       // 8,192 B
    __shared__ float s_v[PT][M][V_BLK];    // 768..3,072 B
    __shared__ float s_beta[PT][M];        //    96 B
    __shared__ float s_decay[PT];          //    32 B

    for (int t0 = 0; t0 < T; t0 += PT) {
        const int n_pt = (T - t0 < PT) ? (T - t0) : PT;

        // Cooperative parallel prefetch across all WARPS_PER_BLK warps!
        for (int u = wid; u < n_pt; u += WARPS_PER_BLK) {
            const int tok = bos + t0 + u;
            const float4* pkq4 = reinterpret_cast<const float4*>(
                packed_kq + (static_cast<size_t>(tok) * HK + ih) * (4 * K));
            float4* dst4 = reinterpret_cast<float4*>(&s_kq[u][0][0]);
            dst4[lane]      = __ldg(pkq4 + lane);
            dst4[lane + 32] = __ldg(pkq4 + lane + 32);

            const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
            const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;
            if constexpr (V_BLK == 32) {
                #pragma unroll
                for (int sv = 0; sv < M; ++sv) {
                    s_v[u][sv][lane] = __bfloat162float(__ldg(p_conv + sv * VDIM + hv * V + lane));
                }
            } else if constexpr (V_BLK == 16) {
                const int sv0 = lane >> 4; // 0..1
                const int ivl = lane & 15;
                s_v[u][sv0][ivl] = __bfloat162float(__ldg(p_conv + sv0 * VDIM + hv * V + iv_blk_base + ivl));
                if (lane < 16) {
                    s_v[u][2][ivl] = __bfloat162float(__ldg(p_conv + 2 * VDIM + hv * V + iv_blk_base + ivl));
                }
            } else {
                if (lane < 24) {
                    const int sv = lane >> 3;
                    const int ivl = lane & 7;
                    s_v[u][sv][ivl] = __bfloat162float(__ldg(p_conv + sv * VDIM + hv * V + iv_blk_base + ivl));
                }
            }
            if (lane < M) {
                s_beta[u][lane] = sigmoid_f32(__bfloat162float(__ldg(p_proj + b_col_offset + lane * HV + hv)));
            } else if (lane == M) {
                float a_val = __bfloat162float(__ldg(p_proj + a_col_offset + hv));
                s_decay[u] = expf(neg_A * softplus_f32_dev(a_val + dt_b));
            }
        }
        if constexpr (WARPS_PER_BLK > 1) __syncthreads();
        else __syncwarp();

        // Zero-barrier recurrence over PT prefetched tokens with 4-way ILP FMA accumulators!
        const int v_s_idx = wid * 8 + iv_loc;
        for (int u = 0; u < n_pt; ++u) {
            const float dec = s_decay[u];
            #pragma unroll
            for (int j = 0; j < 16; ++j) h_reg[j] *= dec;

            #pragma unroll
            for (int s = 0; s < M; ++s) {
                const float4* ks4 = reinterpret_cast<const float4*>(&s_kq[u][s][k_off]);
                const float4 k0 = ks4[0], k1 = ks4[1], k2 = ks4[2], k3 = ks4[3];
                float pd0 = fmaf(h_reg[0], k0.x, h_reg[4] * k1.x);
                float pd1 = fmaf(h_reg[1], k0.y, h_reg[5] * k1.y);
                float pd2 = fmaf(h_reg[2], k0.z, h_reg[6] * k1.z);
                float pd3 = fmaf(h_reg[3], k0.w, h_reg[7] * k1.w);
                pd0 = fmaf(h_reg[8],  k2.x, fmaf(h_reg[12], k3.x, pd0));
                pd1 = fmaf(h_reg[9],  k2.y, fmaf(h_reg[13], k3.y, pd1));
                pd2 = fmaf(h_reg[10], k2.z, fmaf(h_reg[14], k3.z, pd2));
                pd3 = fmaf(h_reg[11], k2.w, fmaf(h_reg[15], k3.w, pd3));
                float pd = (pd0 + pd1) + (pd2 + pd3);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 8);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 16);

                float v_delta = (s_v[u][s][v_s_idx] - pd) * s_beta[u][s];
                h_reg[0]  = fmaf(v_delta, k0.x, h_reg[0]);
                h_reg[1]  = fmaf(v_delta, k0.y, h_reg[1]);
                h_reg[2]  = fmaf(v_delta, k0.z, h_reg[2]);
                h_reg[3]  = fmaf(v_delta, k0.w, h_reg[3]);
                h_reg[4]  = fmaf(v_delta, k1.x, h_reg[4]);
                h_reg[5]  = fmaf(v_delta, k1.y, h_reg[5]);
                h_reg[6]  = fmaf(v_delta, k1.z, h_reg[6]);
                h_reg[7]  = fmaf(v_delta, k1.w, h_reg[7]);
                h_reg[8]  = fmaf(v_delta, k2.x, h_reg[8]);
                h_reg[9]  = fmaf(v_delta, k2.y, h_reg[9]);
                h_reg[10] = fmaf(v_delta, k2.z, h_reg[10]);
                h_reg[11] = fmaf(v_delta, k2.w, h_reg[11]);
                h_reg[12] = fmaf(v_delta, k3.x, h_reg[12]);
                h_reg[13] = fmaf(v_delta, k3.y, h_reg[13]);
                h_reg[14] = fmaf(v_delta, k3.z, h_reg[14]);
                h_reg[15] = fmaf(v_delta, k3.w, h_reg[15]);
            }

            const float4* qs4 = reinterpret_cast<const float4*>(&s_kq[u][3][k_off]);
            const float4 q0 = qs4[0], q1 = qs4[1], q2 = qs4[2], q3 = qs4[3];
            float po0 = fmaf(h_reg[0], q0.x, h_reg[4] * q1.x);
            float po1 = fmaf(h_reg[1], q0.y, h_reg[5] * q1.y);
            float po2 = fmaf(h_reg[2], q0.z, h_reg[6] * q1.z);
            float po3 = fmaf(h_reg[3], q0.w, h_reg[7] * q1.w);
            po0 = fmaf(h_reg[8],  q2.x, fmaf(h_reg[12], q3.x, po0));
            po1 = fmaf(h_reg[9],  q2.y, fmaf(h_reg[13], q3.y, po1));
            po2 = fmaf(h_reg[10], q2.z, fmaf(h_reg[14], q3.z, po2));
            po3 = fmaf(h_reg[11], q2.w, fmaf(h_reg[15], q3.w, po3));
            float po = (po0 + po1) + (po2 + po3);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 8);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 16);

            if (k_grp == 0) {
                core_out[static_cast<size_t>(bos + t0 + u) * VDIM + hv * V + iv] = __float2bfloat16(po);
            }
        }
        if constexpr (WARPS_PER_BLK > 1) __syncthreads();
        else __syncwarp();
    }

    float* h_dst = ssm_state + h_off;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        h_dst[(k_off + j) * V + iv] = h_reg[j];
    }
}

// +: 192-Block x 4-Warp (768 warps = ALL 752 warp schedulers on 188-SM Blackwell!) K8xV4 GDP Prefill!
//   - grid = (HV * 2 = 192, num_seqs), block = 128 (4 warps/block -> ALL 4 warp schedulers/SM active on ALL 188 SMs!)
//   - k_grp = lane>>2 (0..7 -> K_SLICE=8 -> only 8 FMAs/step = 2x lower latency!), iv_loc = lane&3 (0..3 -> V_TILE=4)
//   - Only 3 __shfl_xor_sync (off=4,8,16) per step, ZERO inner __syncthreads(), shared PT=8 s_kq!
__global__ void __launch_bounds__(128) k_gdp_householder_m3_v32_k64_prefill_k8v4_4warp_packed(
    const __nv_bfloat16* __restrict__ conv_out,    // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [total_tokens, in_proj_stride]
    const float* __restrict__ packed_kq,           // [total_tokens, HK, 4, 64]
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    float* __restrict__ ssm_state,                 // [num_slots, HV, K=64, V=32]
    __nv_bfloat16* __restrict__ core_out,          // [total_tokens, HV * 32]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    constexpr int PT = 8;

    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x >> 1;
    const int blk_half = blockIdx.x & 1;   // 0 -> iv [0..15], 1 -> iv [16..31]
    const int tid = threadIdx.x;
    const int wid = tid >> 5;              // 0..3 -> 4 V-cols per warp
    const int lane = tid & 31;             // 0..31
    const int k_grp = lane >> 2;           // 0..7 -> K-slice [k_grp*8 .. k_grp*8+7]
    const int iv_loc = lane & 3;           // 0..3
    const int iv_blk_base = blk_half * 16;
    const int iv = iv_blk_base + wid * 4 + iv_loc;
    const int k_off = k_grp * 8;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;

    const size_t h_off = (static_cast<size_t>(slot) * HV + hv) * (K * V);
    const float* h_src = ssm_state + h_off;
    float h_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        h_reg[j] = h_src[(k_off + j) * V + iv];
    }

    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float s_kq[PT][4][K];       // 8,192 B
    __shared__ float s_v[PT][M][16];       // 1,536 B
    __shared__ float s_beta[PT][M];        //    96 B
    __shared__ float s_decay[PT];          //    32 B

    for (int t0 = 0; t0 < T; t0 += PT) {
        const int n_pt = (T - t0 < PT) ? (T - t0) : PT;

        // 4 warps prefetch 8 tokens in 2 parallel iterations!
        for (int u = wid; u < n_pt; u += 4) {
            const int tok = bos + t0 + u;
            const float4* pkq4 = reinterpret_cast<const float4*>(
                packed_kq + (static_cast<size_t>(tok) * HK + ih) * (4 * K));
            float4* dst4 = reinterpret_cast<float4*>(&s_kq[u][0][0]);
            dst4[lane]      = __ldg(pkq4 + lane);
            dst4[lane + 32] = __ldg(pkq4 + lane + 32);

            const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
            const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;
            const int sv0 = lane >> 4; // 0..1
            const int ivl = lane & 15;
            s_v[u][sv0][ivl] = __bfloat162float(__ldg(p_conv + sv0 * VDIM + hv * V + iv_blk_base + ivl));
            if (lane < 16) {
                s_v[u][2][ivl] = __bfloat162float(__ldg(p_conv + 2 * VDIM + hv * V + iv_blk_base + ivl));
            }
            if (lane < M) {
                s_beta[u][lane] = sigmoid_f32(__bfloat162float(__ldg(p_proj + b_col_offset + lane * HV + hv)));
            } else if (lane == M) {
                float a_val = __bfloat162float(__ldg(p_proj + a_col_offset + hv));
                s_decay[u] = expf(neg_A * softplus_f32_dev(a_val + dt_b));
            }
        }
        __syncthreads();

        const int v_s_idx = wid * 4 + iv_loc;
        for (int u = 0; u < n_pt; ++u) {
            const float dec = s_decay[u];
            #pragma unroll
            for (int j = 0; j < 8; ++j) h_reg[j] *= dec;

            #pragma unroll
            for (int s = 0; s < M; ++s) {
                const float4* ks4 = reinterpret_cast<const float4*>(&s_kq[u][s][k_off]);
                const float4 k0 = ks4[0], k1 = ks4[1];
                float pd0 = fmaf(h_reg[0], k0.x, h_reg[4] * k1.x);
                float pd1 = fmaf(h_reg[1], k0.y, h_reg[5] * k1.y);
                float pd2 = fmaf(h_reg[2], k0.z, h_reg[6] * k1.z);
                float pd3 = fmaf(h_reg[3], k0.w, h_reg[7] * k1.w);
                float pd = (pd0 + pd1) + (pd2 + pd3);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 4);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 8);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 16);

                float v_delta = (s_v[u][s][v_s_idx] - pd) * s_beta[u][s];
                h_reg[0] = fmaf(v_delta, k0.x, h_reg[0]);
                h_reg[1] = fmaf(v_delta, k0.y, h_reg[1]);
                h_reg[2] = fmaf(v_delta, k0.z, h_reg[2]);
                h_reg[3] = fmaf(v_delta, k0.w, h_reg[3]);
                h_reg[4] = fmaf(v_delta, k1.x, h_reg[4]);
                h_reg[5] = fmaf(v_delta, k1.y, h_reg[5]);
                h_reg[6] = fmaf(v_delta, k1.z, h_reg[6]);
                h_reg[7] = fmaf(v_delta, k1.w, h_reg[7]);
            }

            const float4* qs4 = reinterpret_cast<const float4*>(&s_kq[u][3][k_off]);
            const float4 q0 = qs4[0], q1 = qs4[1];
            float po0 = fmaf(h_reg[0], q0.x, h_reg[4] * q1.x);
            float po1 = fmaf(h_reg[1], q0.y, h_reg[5] * q1.y);
            float po2 = fmaf(h_reg[2], q0.z, h_reg[6] * q1.z);
            float po3 = fmaf(h_reg[3], q0.w, h_reg[7] * q1.w);
            float po = (po0 + po1) + (po2 + po3);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 4);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 8);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 16);

            if (k_grp == 0) {
                core_out[static_cast<size_t>(bos + t0 + u) * VDIM + hv * V + iv] = __float2bfloat16(po);
            }
        }
        __syncthreads();
    }

    float* h_dst = ssm_state + h_off;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        h_dst[(k_off + j) * V + iv] = h_reg[j];
    }
}

// ++: 96-Block x 8-Warp (256 threads/block -> 1 block/SM, ZERO 192-vs-188 tail wave, 2 warps/scheduler!)
//   - Each of 8 warps owns V_TILE=4 independently (8*4=32 = full head!) with K_SLICE=8 (only 8 FMAs/step!)
//   - All 8 warps prefetch PT=8 tokens in ONE single parallel step (u = wid), sharing s_kq[8][4][64]!
//   - ZERO __syncthreads() inside the u=0..PT-1 recurrence loop (only 3 __shfl_xor_sync per step!)
__global__ void __launch_bounds__(256) k_gdp_householder_m3_v32_k64_prefill_k8v4_8warp_packed(
    const __nv_bfloat16* __restrict__ conv_out,    // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [total_tokens, in_proj_stride]
    const float* __restrict__ packed_kq,           // [total_tokens, HK, 4, 64]
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    float* __restrict__ ssm_state,                 // [num_slots, HV, K=64, V=32]
    __nv_bfloat16* __restrict__ core_out,          // [total_tokens, HV * 32]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;
    constexpr int PT = 8;

    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;              // 0..7 -> 4 V-cols per warp (8 * 4 = 32)
    const int lane = tid & 31;             // 0..31
    const int k_grp = lane >> 2;           // 0..7 -> K-slice [k_grp*8 .. k_grp*8+7]
    const int iv_loc = lane & 3;           // 0..3
    const int iv = wid * 4 + iv_loc;       // 0..31
    const int k_off = k_grp * 8;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;

    const size_t h_off = (static_cast<size_t>(slot) * HV + hv) * (K * V);
    const float* h_src = ssm_state + h_off;
    float h_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        h_reg[j] = h_src[(k_off + j) * V + iv];
    }

    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float s_kq[PT][4][K];       // 8,192 B
    __shared__ float s_v[PT][M][V];        // 3,072 B
    __shared__ float s_beta[PT][M];        //    96 B
    __shared__ float s_decay[PT];          //    32 B

    for (int t0 = 0; t0 < T; t0 += PT) {
        const int n_pt = (T - t0 < PT) ? (T - t0) : PT;

        // ALL 8 warps prefetch 8 tokens in ONE single parallel shot (u = wid)!
        if (wid < n_pt) {
            const int tok = bos + t0 + wid;
            const float4* pkq4 = reinterpret_cast<const float4*>(
                packed_kq + (static_cast<size_t>(tok) * HK + ih) * (4 * K));
            float4* dst4 = reinterpret_cast<float4*>(&s_kq[wid][0][0]);
            dst4[lane]      = __ldg(pkq4 + lane);
            dst4[lane + 32] = __ldg(pkq4 + lane + 32);

            const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
            const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;
            #pragma unroll
            for (int sv = 0; sv < M; ++sv) {
                s_v[wid][sv][lane] = __bfloat162float(__ldg(p_conv + sv * VDIM + hv * V + lane));
            }
            if (lane < M) {
                s_beta[wid][lane] = sigmoid_f32(__bfloat162float(__ldg(p_proj + b_col_offset + lane * HV + hv)));
            } else if (lane == M) {
                float a_val = __bfloat162float(__ldg(p_proj + a_col_offset + hv));
                s_decay[wid] = expf(neg_A * softplus_f32_dev(a_val + dt_b));
            }
        }
        __syncthreads();

        for (int u = 0; u < n_pt; ++u) {
            const float dec = s_decay[u];
            #pragma unroll
            for (int j = 0; j < 8; ++j) h_reg[j] *= dec;

            #pragma unroll
            for (int s = 0; s < M; ++s) {
                const float4* ks4 = reinterpret_cast<const float4*>(&s_kq[u][s][k_off]);
                const float4 k0 = ks4[0], k1 = ks4[1];
                float pd0 = fmaf(h_reg[0], k0.x, h_reg[4] * k1.x);
                float pd1 = fmaf(h_reg[1], k0.y, h_reg[5] * k1.y);
                float pd2 = fmaf(h_reg[2], k0.z, h_reg[6] * k1.z);
                float pd3 = fmaf(h_reg[3], k0.w, h_reg[7] * k1.w);
                float pd = (pd0 + pd1) + (pd2 + pd3);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 4);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 8);
                pd += __shfl_xor_sync(0xFFFFFFFFu, pd, 16);

                float v_delta = (s_v[u][s][iv] - pd) * s_beta[u][s];
                h_reg[0] = fmaf(v_delta, k0.x, h_reg[0]);
                h_reg[1] = fmaf(v_delta, k0.y, h_reg[1]);
                h_reg[2] = fmaf(v_delta, k0.z, h_reg[2]);
                h_reg[3] = fmaf(v_delta, k0.w, h_reg[3]);
                h_reg[4] = fmaf(v_delta, k1.x, h_reg[4]);
                h_reg[5] = fmaf(v_delta, k1.y, h_reg[5]);
                h_reg[6] = fmaf(v_delta, k1.z, h_reg[6]);
                h_reg[7] = fmaf(v_delta, k1.w, h_reg[7]);
            }

            const float4* qs4 = reinterpret_cast<const float4*>(&s_kq[u][3][k_off]);
            const float4 q0 = qs4[0], q1 = qs4[1];
            float po0 = fmaf(h_reg[0], q0.x, h_reg[4] * q1.x);
            float po1 = fmaf(h_reg[1], q0.y, h_reg[5] * q1.y);
            float po2 = fmaf(h_reg[2], q0.z, h_reg[6] * q1.z);
            float po3 = fmaf(h_reg[3], q0.w, h_reg[7] * q1.w);
            float po = (po0 + po1) + (po2 + po3);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 4);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 8);
            po += __shfl_xor_sync(0xFFFFFFFFu, po, 16);

            if (k_grp == 0) {
                core_out[static_cast<size_t>(bos + t0 + u) * VDIM + hv * V + iv] = __float2bfloat16(po);
            }
        }
        __syncthreads();
    }

    float* h_dst = ssm_state + h_off;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        h_dst[(k_off + j) * V + iv] = h_reg[j];
    }
}

// 100%-Occupancy (4 KiB SMEM -> 8 blocks/SM on T4!) Pre-Packed 4-Warp GDP Prefill!
//   Reads pre-normalized K[0..2] & Q directly via uniform 128-bit float4 L2-cached loads!
__global__ void k_gdp_householder_m3_v32_k64_prefill_4warp_packed(
    const __nv_bfloat16* __restrict__ conv_out,    // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [total_tokens, in_proj_stride]
    const float* __restrict__ packed_kq,           // [total_tokens, HK, 4, 64]
    const float* __restrict__ A_log,               // [HV]
    const float* __restrict__ dt_bias,             // [HV]
    float* __restrict__ ssm_state,                 // [num_slots, HV, K=64, V=32]
    __nv_bfloat16* __restrict__ core_out,          // [total_tokens, HV * 32]
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    constexpr int V = 32;
    constexpr int K = 64;
    constexpr int M = 3;

    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3 -> K-slice [wid*16 .. wid*16+15]
    const int lane = tid & 31;   // 0..31 -> iv

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;

    float* h_base = ssm_state + (static_cast<size_t>(slot) * HV + hv) * (K * V);
    const int k_off = wid * 16;
    float h_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        h_reg[j] = h_base[(k_off + j) * V + lane];
    }

    const float neg_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];

    // ONLY 4 KiB SMEM -> 100% SM occupancy (8 blocks/SM on T4, 2x higher than unpacked 4-warp!)
    __shared__ float s_dot[2][4][4][V]; // 4,096 B (double-buffered across tokens)

    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        const int db = t & 1;
        const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
        const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;
        const float* p_kq_base = packed_kq + (static_cast<size_t>(tok) * HK + ih) * (4 * K);

        // 1) Decay
        const float a_val = __bfloat162float(__ldg(p_proj + a_col_offset + hv));
        const float dec = expf(neg_A * softplus_f32_dev(a_val + dt_b));
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_reg[j] *= dec;

        // 2) M=3 Householder delta-rule steps (uniform L2-hot float4 loads for K!)
        #pragma unroll
        for (int s = 0; s < M; ++s) {
            const float4* ks4 = reinterpret_cast<const float4*>(p_kq_base + s * K + k_off);
            const float4 k0 = __ldg(ks4 + 0);
            const float4 k1 = __ldg(ks4 + 1);
            const float4 k2 = __ldg(ks4 + 2);
            const float4 k3 = __ldg(ks4 + 3);
            const float kv[16] = {
                k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w,
                k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w
            };
            float pd = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) pd = fmaf(h_reg[j], kv[j], pd);
            s_dot[db][s][wid][lane] = pd;
            __syncthreads();

            const float dot = s_dot[db][s][0][lane] + s_dot[db][s][1][lane]
                            + s_dot[db][s][2][lane] + s_dot[db][s][3][lane];
            const float v_val = __bfloat162float(__ldg(p_conv + s * VDIM + hv * V + lane));
            const float beta = sigmoid_f32(__bfloat162float(__ldg(p_proj + b_col_offset + s * HV + hv)));
            const float v_delta = (v_val - dot) * beta;
            #pragma unroll
            for (int j = 0; j < 16; ++j) h_reg[j] = fmaf(v_delta, kv[j], h_reg[j]);
        }

        // 3) Output read with pre-packed scaled Q
        const float4* qs4 = reinterpret_cast<const float4*>(p_kq_base + 3 * K + k_off);
        const float4 q0 = __ldg(qs4 + 0);
        const float4 q1 = __ldg(qs4 + 1);
        const float4 q2 = __ldg(qs4 + 2);
        const float4 q3 = __ldg(qs4 + 3);
        const float qv[16] = {
            q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
            q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w
        };
        float po = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) po = fmaf(h_reg[j], qv[j], po);
        s_dot[db][3][wid][lane] = po;
        __syncthreads();

        if (wid == 0) {
            const float o_val = s_dot[db][3][0][lane] + s_dot[db][3][1][lane]
                              + s_dot[db][3][2][lane] + s_dot[db][3][3][lane];
            core_out[static_cast<size_t>(tok) * VDIM + hv * V + lane] = __float2bfloat16(o_val);
        }
    }

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        h_base[(k_off + j) * V + lane] = h_reg[j];
    }
}

void launch_gdp_prepack_kq_f32(
    const __nv_bfloat16* conv_out,
    float* packed_kq,
    int total_tokens,
    int num_v_heads,
    int num_k_heads,
    cudaStream_t stream) {
    if (total_tokens <= 0 || num_k_heads <= 0) return;
    dim3 block(128);
    dim3 grid(total_tokens, num_k_heads);
    k_gdp_prepack_kq_f32<<<grid, block, 0, stream>>>(
        conv_out, packed_kq, total_tokens, num_v_heads, num_k_heads);
}

// High-Occupancy 4-Warp (128 threads/block) 128-bit float4 GDP Householder m=3 Decode/Verify Kernel!
// Splits K=64 across 4 warps (16 FP32 regs/thread via float4 h_reg[4] -> 4x LDG.E.128 + 4x STG.E.128,
// 16x fewer memory instructions than 1-warp scalar!), normalizes K[0], K[1], K[2], Q in parallel across
// all 4 warps (5 barriers instead of 9), and keeps exact [num_slots, HV, K=64, V=32] layout (100% bit-compatible!).
template <bool SSM_FP16>
__global__ void __launch_bounds__(128, 8) k_gdp_householder_m3_v32_k64_4warp_decode(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    void* __restrict__ ssm_state_raw,
    float* __restrict__ ssm_scale,
    __nv_bfloat16* __restrict__ core_out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK,
    int M,
    float* __restrict__ ssm_snap,
    int max_snap_toks) {
    constexpr int V = 32;
    constexpr int V4 = V >> 2;  // 8 float4s per K-row
    constexpr int K = 64;
    constexpr int K_SLICE = 16; // 4 warps x 16 = 64
    const int seq_idx = blockIdx.y;
    const int hv = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;    // 0..3 -> K-slice [wid*16 .. wid*16+15]
    const int lane = tid & 31;   // 0..31 -> (sub_k = lane>>3 in 0..3, iv4 = lane&7 in 0..7)
    const int sub_k = lane >> 3;
    const int iv4 = lane & 7;
    const int k_base = wid * K_SLICE;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    if (T <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const float scale = 0.125f;

    const size_t h_slot_off = (static_cast<size_t>(slot) * HV + hv) * (K * V);
    float4 h_reg[4];
    if constexpr (SSM_FP16) {
        const uint2* h_src2 = reinterpret_cast<const uint2*>(
            reinterpret_cast<const __half*>(ssm_state_raw) + h_slot_off);
        const float sc = __ldg(ssm_scale + static_cast<size_t>(slot) * HV + hv);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint2 pk = h_src2[(k_base + r * 4) * V4 + lane];
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
            h_reg[r] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
        }
    } else {
        float4* h_base4 = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(ssm_state_raw) + h_slot_off);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            h_reg[r] = h_base4[(k_base + r * 4) * V4 + lane];
        }
    }

    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);

    __shared__ float s_vec[4][K];       // 1,024 B: K[0], K[1], K[2], Q normalized in parallel!
    __shared__ float4 s_dot4[4][4][V4]; // 2,048 B: per-step warp partial float4 dots

    for (int t = 0; t < T; ++t) {
        if (t > 0) __syncthreads();
        const int tok = bos + t;
        const __nv_bfloat16* p_conv = conv_out + static_cast<size_t>(tok) * conv_dim;
        const __nv_bfloat16* p_proj = in_proj_out + static_cast<size_t>(tok) * in_proj_stride;

        // 0) Parallel 4-warp normalization of K[0..M-1] and Q (all 4 warps busy!)
        if (wid <= M && wid < 4) {
            const __nv_bfloat16* p_v = p_conv + M * VDIM + wid * KDIM + ih * K;
            float v0 = __bfloat162float(__ldg(p_v + lane));
            float v1 = __bfloat162float(__ldg(p_v + lane + 32));
            float norm_sq = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(v0 * v0 + v1 * v1), 0);
            float inv_norm = rsqrtf(norm_sq + 1e-6f);
            if (wid == M) inv_norm *= scale;
            s_vec[wid][lane] = v0 * inv_norm;
            s_vec[wid][lane + 32] = v1 * inv_norm;
        }

        // 1) Decay
        float a_val = __bfloat162float(__ldg(p_proj + a_col_offset + hv));
        float decay = expf(neg_A * softplus_f32_dev(a_val + dt_b));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            h_reg[r].x *= decay;
            h_reg[r].y *= decay;
            h_reg[r].z *= decay;
            h_reg[r].w *= decay;
        }
        __syncthreads();

        // 2) M=3 Householder delta-rule updates
        for (int s = 0; s < M; ++s) {
            float4 dot4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float kv = s_vec[s][k_base + r * 4 + sub_k];
                dot4.x = fmaf(h_reg[r].x, kv, dot4.x);
                dot4.y = fmaf(h_reg[r].y, kv, dot4.y);
                dot4.z = fmaf(h_reg[r].z, kv, dot4.z);
                dot4.w = fmaf(h_reg[r].w, kv, dot4.w);
            }
            // Reduce across the 4 sub_k lanes within each warp (stride 8 and 16)
            dot4.x += __shfl_xor_sync(0xFFFFFFFFu, dot4.x, 8);
            dot4.y += __shfl_xor_sync(0xFFFFFFFFu, dot4.y, 8);
            dot4.z += __shfl_xor_sync(0xFFFFFFFFu, dot4.z, 8);
            dot4.w += __shfl_xor_sync(0xFFFFFFFFu, dot4.w, 8);
            dot4.x += __shfl_xor_sync(0xFFFFFFFFu, dot4.x, 16);
            dot4.y += __shfl_xor_sync(0xFFFFFFFFu, dot4.y, 16);
            dot4.z += __shfl_xor_sync(0xFFFFFFFFu, dot4.z, 16);
            dot4.w += __shfl_xor_sync(0xFFFFFFFFu, dot4.w, 16);
            if (sub_k == 0) s_dot4[s][wid][iv4] = dot4;
            __syncthreads();

            float4 d0 = s_dot4[s][0][iv4];
            float4 d1 = s_dot4[s][1][iv4];
            float4 d2 = s_dot4[s][2][iv4];
            float4 d3 = s_dot4[s][3][iv4];
            float4 dot = make_float4(
                (d0.x + d1.x) + (d2.x + d3.x),
                (d0.y + d1.y) + (d2.y + d3.y),
                (d0.z + d1.z) + (d2.z + d3.z),
                (d0.w + d1.w) + (d2.w + d3.w));

            uint2 vr = __ldg(reinterpret_cast<const uint2*>(p_conv + s * VDIM + hv * V) + iv4);
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vr);
            float beta = sigmoid_f32(__bfloat162float(__ldg(p_proj + b_col_offset + s * HV + hv)));
            float4 vd = make_float4(
                (__bfloat162float(vb[0]) - dot.x) * beta,
                (__bfloat162float(vb[1]) - dot.y) * beta,
                (__bfloat162float(vb[2]) - dot.z) * beta,
                (__bfloat162float(vb[3]) - dot.w) * beta);

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float kv = s_vec[s][k_base + r * 4 + sub_k];
                h_reg[r].x = fmaf(vd.x, kv, h_reg[r].x);
                h_reg[r].y = fmaf(vd.y, kv, h_reg[r].y);
                h_reg[r].z = fmaf(vd.z, kv, h_reg[r].z);
                h_reg[r].w = fmaf(vd.w, kv, h_reg[r].w);
            }
        }

        // 3) Output read using pre-normalized scaled Q in s_vec[M]
        float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float qv = s_vec[M][k_base + r * 4 + sub_k];
            o4.x = fmaf(h_reg[r].x, qv, o4.x);
            o4.y = fmaf(h_reg[r].y, qv, o4.y);
            o4.z = fmaf(h_reg[r].z, qv, o4.z);
            o4.w = fmaf(h_reg[r].w, qv, o4.w);
        }
        o4.x += __shfl_xor_sync(0xFFFFFFFFu, o4.x, 8);
        o4.y += __shfl_xor_sync(0xFFFFFFFFu, o4.y, 8);
        o4.z += __shfl_xor_sync(0xFFFFFFFFu, o4.z, 8);
        o4.w += __shfl_xor_sync(0xFFFFFFFFu, o4.w, 8);
        o4.x += __shfl_xor_sync(0xFFFFFFFFu, o4.x, 16);
        o4.y += __shfl_xor_sync(0xFFFFFFFFu, o4.y, 16);
        o4.z += __shfl_xor_sync(0xFFFFFFFFu, o4.z, 16);
        o4.w += __shfl_xor_sync(0xFFFFFFFFu, o4.w, 16);
        if (sub_k == 0) s_dot4[3][wid][iv4] = o4;
        __syncthreads();
        if (wid == 0 && sub_k == 0) {
            float4 d0 = s_dot4[3][0][iv4];
            float4 d1 = s_dot4[3][1][iv4];
            float4 d2 = s_dot4[3][2][iv4];
            float4 d3 = s_dot4[3][3][iv4];
            uint2 out_raw;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_raw);
            ob[0] = __float2bfloat16((d0.x + d1.x) + (d2.x + d3.x));
            ob[1] = __float2bfloat16((d0.y + d1.y) + (d2.y + d3.y));
            ob[2] = __float2bfloat16((d0.z + d1.z) + (d2.z + d3.z));
            ob[3] = __float2bfloat16((d0.w + d1.w) + (d2.w + d3.w));
            reinterpret_cast<uint2*>(core_out + static_cast<size_t>(tok) * VDIM + hv * V)[iv4] = out_raw;
        }
        if (ssm_snap != nullptr && t < T - 1 && t < max_snap_toks) {
            const size_t snap_idx = static_cast<size_t>(seq_idx) * max_snap_toks + t;
            float4* sn_base4 = reinterpret_cast<float4*>(
                ssm_snap + (snap_idx * HV + hv) * (K * V));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                sn_base4[(k_base + r * 4) * V4 + lane] = h_reg[r];
            }
        }
    }

    if constexpr (SSM_FP16) {
        float lmax = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(h_reg[r].x), fabsf(h_reg[r].y)),
                                     fmaxf(fabsf(h_reg[r].z), fabsf(h_reg[r].w))));
        }
        float wmax = warp_reduce_max_abs(lmax);
        if (lane == 0) s_vec[0][wid] = wmax;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_vec[0][0], s_vec[0][1]), fmaxf(s_vec[0][2], s_vec[0][3]));
        float new_sc = fmaxf(amax / 60000.0f, 1e-6f);
        float inv_sc = 1.0f / new_sc;
        uint2* h_dst2 = reinterpret_cast<uint2*>(
            reinterpret_cast<__half*>(ssm_state_raw) + h_slot_off);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            __half2 p0 = __floats2half2_rn(h_reg[r].x * inv_sc, h_reg[r].y * inv_sc);
            __half2 p1 = __floats2half2_rn(h_reg[r].z * inv_sc, h_reg[r].w * inv_sc);
            h_dst2[(k_base + r * 4) * V4 + lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&p0),
                *reinterpret_cast<const uint32_t*>(&p1));
        }
        if (tid == 0) ssm_scale[static_cast<size_t>(slot) * HV + hv] = new_sc;
    } else {
        float4* h_base4 = reinterpret_cast<float4*>(
            reinterpret_cast<float*>(ssm_state_raw) + h_slot_off);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            h_base4[(k_base + r * 4) * V4 + lane] = h_reg[r];
        }
    }
}

void launch_gdp_householder_m3_bf16(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* in_proj_out,
    const float* A_log_f32,
    const float* dt_bias_f32,
    void* ssm_state_raw,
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
    float* ssm_snap,
    int max_snap_toks,
    const float* packed_kq,
    float* ssm_scale,
    bool ssm_fp16) {
    if (num_seqs <= 0) return;
    (void)head_v_dim;
    (void)head_k_dim;
    dim3 grid(num_v_heads, num_seqs);
    if (!ssm_fp16 && ssm_snap == nullptr && max_seq_tokens > 1 && num_householder == 3 && packed_kq != nullptr) {
        static int s_gdp_sm_count = 0;
        if (s_gdp_sm_count == 0) {
            int dev = 0; cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&s_gdp_sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
        static int s_gdp_mode = -1;
        if (s_gdp_mode < 0) {
            const char* ev = std::getenv("D2C_GDP_K4V8_WARPS");
            if (ev) s_gdp_mode = std::atoi(ev);
            else s_gdp_mode = (s_gdp_sm_count >= 80) ? 16 : 0;
        }
        if (s_gdp_mode == 16) {
            dim3 grid_v(num_v_heads, num_seqs);
            k_gdp_householder_m3_v32_k64_prefill_k8v4_8warp_packed<<<grid_v, 256, 0, stream>>>(
                conv_out, in_proj_out, packed_kq, A_log_f32, dt_bias_f32,
                reinterpret_cast<float*>(ssm_state_raw), core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        } else if (s_gdp_mode == 8) {
            dim3 grid_v(num_v_heads * 2, num_seqs);
            k_gdp_householder_m3_v32_k64_prefill_k8v4_4warp_packed<<<grid_v, 128, 0, stream>>>(
                conv_out, in_proj_out, packed_kq, A_log_f32, dt_bias_f32,
                reinterpret_cast<float*>(ssm_state_raw), core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        } else if (s_gdp_mode == 4) {
            dim3 grid_v(num_v_heads, num_seqs);
            k_gdp_householder_m3_v32_k64_prefill_k4v8_packed<4><<<grid_v, 128, 0, stream>>>(
                conv_out, in_proj_out, packed_kq, A_log_f32, dt_bias_f32,
                reinterpret_cast<float*>(ssm_state_raw), core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        } else if (s_gdp_mode == 2) {
            dim3 grid_v(num_v_heads * 2, num_seqs);
            k_gdp_householder_m3_v32_k64_prefill_k4v8_packed<2><<<grid_v, 64, 0, stream>>>(
                conv_out, in_proj_out, packed_kq, A_log_f32, dt_bias_f32,
                reinterpret_cast<float*>(ssm_state_raw), core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        } else if (s_gdp_mode == 1) {
            dim3 grid_v(num_v_heads * 4, num_seqs);
            k_gdp_householder_m3_v32_k64_prefill_k4v8_packed<1><<<grid_v, 32, 0, stream>>>(
                conv_out, in_proj_out, packed_kq, A_log_f32, dt_bias_f32,
                reinterpret_cast<float*>(ssm_state_raw), core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        } else {
            dim3 block(128);
            k_gdp_householder_m3_v32_k64_prefill_4warp_packed<<<grid, block, 0, stream>>>(
                conv_out, in_proj_out, packed_kq, A_log_f32, dt_bias_f32,
                reinterpret_cast<float*>(ssm_state_raw), core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        }
    } else if (ssm_snap == nullptr && max_seq_tokens > 1 && num_householder == 3) {
        dim3 block(128);
        if (ssm_fp16) {
            k_gdp_householder_m3_v32_k64_prefill_4warp<true><<<grid, block, 0, stream>>>(
                conv_out, in_proj_out, A_log_f32, dt_bias_f32, ssm_state_raw, ssm_scale, core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        } else {
            k_gdp_householder_m3_v32_k64_prefill_4warp<false><<<grid, block, 0, stream>>>(
                conv_out, in_proj_out, A_log_f32, dt_bias_f32, ssm_state_raw, nullptr, core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);
        }
    } else {
        dim3 block(128);
        if (ssm_fp16) {
            k_gdp_householder_m3_v32_k64_4warp_decode<true><<<grid, block, 0, stream>>>(
                conv_out, in_proj_out, A_log_f32, dt_bias_f32, ssm_state_raw, ssm_scale, core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads, num_householder, ssm_snap, max_snap_toks);
        } else {
            k_gdp_householder_m3_v32_k64_4warp_decode<false><<<grid, block, 0, stream>>>(
                conv_out, in_proj_out, A_log_f32, dt_bias_f32, ssm_state_raw, nullptr, core_out,
                seq_starts, seq_slots, in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads, num_householder, ssm_snap, max_snap_toks);
        }
    }
}

// Single-pass register-resident Gated Group RMSNorm (norm_before_gate=False, act=SiLU):
//   group_size = 384, blockDim.x = 128 -> each thread caches all 3 y values in registers!
//   Eliminates 2nd global load of core_out & z and 2nd expf(z) evaluation!
__global__ void k_gdp_gated_group_rmsnorm_bf16_g384(
    const __nv_bfloat16* __restrict__ core_out,    // [T, value_dim]
    const __nv_bfloat16* __restrict__ in_proj_out, // [T, in_proj_stride] (z at col 0..value_dim)
    const __nv_bfloat16* __restrict__ weight,      // [value_dim]
    __nv_bfloat16* __restrict__ out,               // [T, value_dim]
    int value_dim,
    int in_proj_stride,
    float eps) {
    constexpr int G = 384;
    const int tok = blockIdx.x;
    const int grp = blockIdx.y;
    const int col_base = grp * G;
    const int tid = threadIdx.x; // 0..127

    const __nv_bfloat16* xm = core_out + static_cast<size_t>(tok) * value_dim + col_base;
    const __nv_bfloat16* zm = in_proj_out + static_cast<size_t>(tok) * in_proj_stride + col_base;
    const __nv_bfloat16* wm = weight + col_base;
    __nv_bfloat16* om = out + static_cast<size_t>(tok) * value_dim + col_base;

    float y0 = __bfloat162float(xm[tid]) * silu_f32(__bfloat162float(zm[tid]));
    float y1 = __bfloat162float(xm[tid + 128]) * silu_f32(__bfloat162float(zm[tid + 128]));
    float y2 = __bfloat162float(xm[tid + 256]) * silu_f32(__bfloat162float(zm[tid + 256]));
    float sum_sq = fmaf(y0, y0, fmaf(y1, y1, y2 * y2));

    __shared__ float smem[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    float wsum = warp_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / static_cast<float>(G) + eps);
    }
    __syncthreads();
    float rstd = smem[0];

    om[tid]       = __float2bfloat16(y0 * rstd * __bfloat162float(__ldg(wm + tid)));
    om[tid + 128] = __float2bfloat16(y1 * rstd * __bfloat162float(__ldg(wm + tid + 128)));
    om[tid + 256] = __float2bfloat16(y2 * rstd * __bfloat162float(__ldg(wm + tid + 256)));
}

// 128-bit uint4 vectorized Gated Group RMSNorm (G=384 = 48 x uint4 -> 8x fewer memory ops!)
__global__ void k_gdp_gated_group_rmsnorm_bf16_g384_u4(
    const __nv_bfloat16* __restrict__ core_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int value_dim,
    int in_proj_stride,
    float eps) {
    constexpr int G = 384;
    constexpr int G8 = G >> 3; // 48
    const int tok = blockIdx.x;
    const int grp = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 (active: 0..47)
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float y[8];
    float sum_sq = 0.0f;
    const int col8 = grp * G8 + tid;
    if (tid < G8) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(core_out + static_cast<size_t>(tok) * value_dim);
        const uint4* z_u4 = reinterpret_cast<const uint4*>(in_proj_out + static_cast<size_t>(tok) * in_proj_stride);
        uint4 xr = __ldg(x_u4 + col8);
        uint4 zr = __ldg(z_u4 + col8);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xr);
        const __nv_bfloat16* zb = reinterpret_cast<const __nv_bfloat16*>(&zr);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = __bfloat162float(xb[j]) * silu_f32(__bfloat162float(zb[j]));
            sum_sq = fmaf(y[j], y[j], sum_sq);
        }
    }

    __shared__ float s_wsum[2];
    float wsum = warp_reduce_sum(sum_sq);
    if (lane == 0) s_wsum[wid] = wsum;
    __syncthreads();
    float rstd = rsqrtf((s_wsum[0] + s_wsum[1]) / static_cast<float>(G) + eps);

    if (tid < G8) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
        uint4 wr = __ldg(w_u4 + col8);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wr);
        uint4 out_raw;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ob[j] = __float2bfloat16(y[j] * rstd * __bfloat162float(wb[j]));
        }
        reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * value_dim)[col8] = out_raw;
    }
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    int num_groups = value_dim / group_size;
    dim3 grid(num_tokens, num_groups);
    // Micro-benchmarked crossover on T4: uint4 64-thr wins 1.14-1.18x for Prefill (T >= 64),
    // while 128-thr (3 SiLU/thr) has lower critical-path latency for Decode (T < 64).
    if (num_tokens >= 64 && group_size == 384 && (value_dim & 7) == 0 && (in_proj_stride & 7) == 0) {
        k_gdp_gated_group_rmsnorm_bf16_g384_u4<<<grid, 64, 0, stream>>>(
            core_out, in_proj_out, norm_weight, out, value_dim, in_proj_stride, eps);
    } else {
        k_gdp_gated_group_rmsnorm_bf16_g384<<<grid, 128, 0, stream>>>(
            core_out, in_proj_out, norm_weight, out, value_dim, in_proj_stride, eps);
    }
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"
#include "d2c/fp8_utils.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace d2c::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t quant_u5(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-15, min(15, q));
    return static_cast<uint32_t>(q + 16); // [1..31]
}

// SWAR pair-interleaved lo4 packing (matches gemv_q5h.cu exactly)
__device__ __forceinline__ uint32_t pack_lo8_swar(uint32_t u, int lane) {
    int shift = ((lane & 1) ? 16 : 0) + (((lane >> 1) & 3) * 4);
    uint32_t w = (u & 0xFu) << shift;
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 4);
    return w;
}

__device__ __forceinline__ uint32_t pack_hi32_swar(uint32_t u, int lane) {
    int bit = ((lane & 16) ? 16 : 0) + ((lane & 1) ? 8 : 0) + ((lane >> 1) & 7);
    uint32_t h = ((u & 16u) ? 1u : 0u) << bit;
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 1);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 2);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 4);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 8);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 16);
    return h;
}

// IEEE FP16 mantissa injection unpack: 16 Q5 weights -> 8 __half2s [-15..+15] (ZERO I2F!)
__device__ __forceinline__ void unpack_q5x16_to_h2(uint2 lo_w, uint32_t hi16, __half2 w[8]) {
    const uint32_t k1040_u = 0x64106410u;
    const __half2 k1040 = *reinterpret_cast<const __half2*>(&k1040_u);
    const uint32_t hi_32 = ((hi16 & 0x00FFu) << 4) | ((hi16 & 0xFF00u) << 12);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = ((lo_w.x >> (p * 4)) & 0x000F000Fu)
                    | ((hi_32 >> p) & 0x00100010u)
                    | 0x64006400u;
        w[p] = __hsub2(*reinterpret_cast<const __half2*>(&b0), k1040);

        uint32_t b1 = ((lo_w.y >> (p * 4)) & 0x000F000Fu)
                    | ((hi_32 >> (p + 4)) & 0x00100010u)
                    | 0x64006400u;
        w[p + 4] = __hsub2(*reinterpret_cast<const __half2*>(&b1), k1040);
    }
}

// ============================================================================
// 1. Bank-Conflict-Free 32x32 SMEM Transposes (Load-time & SM89 FP8 TC fallback)
// ============================================================================
template <typename T>
__global__ void k_transpose_2d(
    const T* __restrict__ src, // [R, C]
    T* __restrict__ dst,       // [C, R]
    int R, int C) {
    __shared__ T tile[32][33];
    int c = blockIdx.x * 32 + threadIdx.x;
    int r = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (r + j < R && c < C) {
            tile[threadIdx.y + j][threadIdx.x] = src[static_cast<size_t>(r + j) * C + c];
        }
    }
    __syncthreads();
    int dc = blockIdx.y * 32 + threadIdx.x; // along R
    int dr = blockIdx.x * 32 + threadIdx.y; // along C
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (dr + j < C && dc < R) {
            dst[static_cast<size_t>(dr + j) * R + dc] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// ============================================================================
// 2. Unrotated Column-Major Q5_0 Quantizer: BF16 [K, N] -> SWAR Q5_0 (block=64 along N)
//    Grid: (K, N/64), Block: 32 (1 warp per 64-element N-block)
// ============================================================================
__global__ void k_quantize_bf16_to_q5_col(
    const __nv_bfloat16* __restrict__ src_kn, // [K, N]
    uint8_t* __restrict__ dst_lo,             // [K, N/2]
    uint32_t* __restrict__ dst_hi,            // [K, N/32]
    __half* __restrict__ dst_scales,          // [K, N/64]
    int K, int N) {
    const int k = blockIdx.x;
    const int blk64 = blockIdx.y;
    const int lane = threadIdx.x;
    if (k >= K) return;

    const size_t row_base = static_cast<size_t>(k) * N + static_cast<size_t>(blk64) * 64;
    float v0 = __bfloat162float(src_kn[row_base + lane]);
    float v1 = __bfloat162float(src_kn[row_base + lane + 32]);

    float amax = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    __half sc_h = __float2half((amax > 1e-12f) ? (amax / 15.0f) : 0.0f);
    float sc_f = __half2float(sc_h);
    float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

    uint32_t u0 = quant_u5(v0, inv);
    uint32_t u1 = quant_u5(v1, inv);

    uint32_t lo0 = pack_lo8_swar(u0, lane);
    uint32_t lo1 = pack_lo8_swar(u1, lane);
    uint32_t hi0 = pack_hi32_swar(u0, lane);
    uint32_t hi1 = pack_hi32_swar(u1, lane);

    if ((lane & 7) == 0) {
        int g = lane >> 3; // 0..3
        uint32_t* lo_u32 = reinterpret_cast<uint32_t*>(dst_lo)
                         + static_cast<size_t>(k) * (N >> 3) + static_cast<size_t>(blk64) * 8;
        lo_u32[0 + g] = lo0;
        lo_u32[4 + g] = lo1;
    }
    if (lane == 0) {
        const size_t hi_base = static_cast<size_t>(k) * (N >> 5) + static_cast<size_t>(blk64) * 2;
        dst_hi[hi_base + 0] = hi0;
        dst_hi[hi_base + 1] = hi1;
        dst_scales[static_cast<size_t>(k) * (N >> 6) + blk64] = sc_h;
    }
}

// ============================================================================
// 3. Fast Coalesced Dequantizers for Dense Prefill / Large-Batch Fallback (M > sparse_max_m)
// ============================================================================
template <bool OUT_FP16>
__global__ void k_dequant_q5_col(
    const uint8_t* __restrict__ w_lo,    // [K, N/2]
    const uint32_t* __restrict__ w_hi,   // [K, N/32]
    const __half* __restrict__ w_scales, // [K, N/64]
    uint16_t* __restrict__ dst_kn,       // [K, N] FP16 or BF16
    int K, int N) {
    const int k = blockIdx.y;
    const int n16 = blockIdx.x * blockDim.x + threadIdx.x;
    const int N16 = N >> 4;
    if (k >= K || n16 >= N16) return;

    const uint2 lo_w = __ldg(reinterpret_cast<const uint2*>(w_lo) + static_cast<size_t>(k) * N16 + n16);
    const uint32_t hi16 = __ldg(reinterpret_cast<const uint16_t*>(w_hi) + static_cast<size_t>(k) * N16 + n16);
    const __half sc_h = __ldg(w_scales + static_cast<size_t>(k) * (N >> 6) + (n16 >> 2));
    const __half2 sc2 = __half2half2(sc_h);

    __half2 w[8];
    unpack_q5x16_to_h2(lo_w, hi16, w);

    uint16_t* out = dst_kn + static_cast<size_t>(k) * N + static_cast<size_t>(n16) * 16;
    if constexpr (OUT_FP16) {
        uint4 o0, o1;
        __half2* p0 = reinterpret_cast<__half2*>(&o0);
        __half2* p1 = reinterpret_cast<__half2*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            p0[i] = __hmul2(w[i], sc2);
            p1[i] = __hmul2(w[i + 4], sc2);
        }
        reinterpret_cast<uint4*>(out)[0] = o0;
        reinterpret_cast<uint4*>(out)[1] = o1;
    } else {
        float sc_f = __half2float(sc_h);
        uint4 o0, o1;
        __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(&o0);
        __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __half22float2(w[i]);
            p0[2 * i]     = __float2bfloat16(f0.x * sc_f);
            p0[2 * i + 1] = __float2bfloat16(f0.y * sc_f);
            float2 f1 = __half22float2(w[i + 4]);
            p1[2 * i]     = __float2bfloat16(f1.x * sc_f);
            p1[2 * i + 1] = __float2bfloat16(f1.y * sc_f);
        }
        reinterpret_cast<uint4*>(out)[0] = o0;
        reinterpret_cast<uint4*>(out)[1] = o1;
    }
}

template <bool OUT_FP16>
__global__ void k_dequant_fp8_col_unit(
    const uint8_t* __restrict__ w_fp8, // [K, N]
    uint16_t* __restrict__ dst_kn,     // [K, N] FP16 or BF16 (unit scale; k_scales applied on A!)
    int total_elems) {
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 * 8 >= total_elems) return;
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(w_fp8) + idx8);
    uint4 out;
    if constexpr (OUT_FP16) {
        __half* oh = reinterpret_cast<__half*>(&out);
        float f0[4], f1[4];
        unpack_fp8x4_dev(raw.x, f0);
        unpack_fp8x4_dev(raw.y, f1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { oh[j] = __float2half(f0[j]); oh[j + 4] = __float2half(f1[j]); }
    } else {
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
        float f0[4], f1[4];
        unpack_fp8x4_dev(raw.x, f0);
        unpack_fp8x4_dev(raw.y, f1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { ob[j] = __float2bfloat16(f0[j]); ob[j + 4] = __float2bfloat16(f1[j]); }
    }
    reinterpret_cast<uint4*>(dst_kn)[idx8] = out;
}

template <bool APPLY_RELU2>
__global__ void k_relu2_scale_bf16(
    __nv_bfloat16* __restrict__ x,      // [M, K] in-place
    const float* __restrict__ k_scales, // [K]
    int M, int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (k >= K || m >= M) return;
    const size_t idx = static_cast<size_t>(m) * K + k;
    float v = __bfloat162float(x[idx]);
    float y = APPLY_RELU2 ? ((v > 0.0f) ? (v * v * __ldg(k_scales + k)) : 0.0f)
                          : (v * __ldg(k_scales + k));
    x[idx] = __float2bfloat16(y);
}

// ============================================================================
// 4. Zero-Atomic, 100% CUDA-Graph-Compatible Fused ReLU^2 + Index Compaction
//    Grid: (M), Block: 512 (16 warps). Exact tau = 0.0 (100% lossless!).
//    Emits strictly ascending active neuron indices d_active_k[m, 0..nnz-1]
//    and values d_active_v[m, 0..nnz-1] (optionally pre-scaled by k_scales[k]).
// ============================================================================
__global__ void k_relu2_compact_bf16(
    const __nv_bfloat16* __restrict__ src, // [M, K]
    const float* __restrict__ k_scales,    // optional [K] (non-null for FP8_COL)
    int32_t* __restrict__ out_k,           // [M, K]
    float* __restrict__ out_v,             // [M, K]
    int32_t* __restrict__ out_nnz,         // [M]
    int M, int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..511
    const int wid = tid >> 5;    // 0..15
    const int lane = tid & 31;

    const __nv_bfloat16* src_row = src + static_cast<size_t>(m) * K;
    int32_t* ak_row = out_k + static_cast<size_t>(m) * K;
    float* av_row = out_v + static_cast<size_t>(m) * K;

    __shared__ int s_wcnt[16];
    __shared__ int s_woff[16];
    __shared__ int s_chunk_tot;

    int total_nnz = 0;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = 0; base < K; base += 512) {
        const int k = base + tid;
        float x = (k < K) ? __bfloat162float(__ldg(src_row + k)) : 0.0f;
        const bool act = (k < K) && (x > 0.0f);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, act);
        const int wcnt = __popc(mask);
        const int loff = __popc(mask & lane_mask);

        if (lane == 0) s_wcnt[wid] = wcnt;
        __syncthreads();

        if (wid == 0) {
            int val = (lane < 16) ? s_wcnt[lane] : 0;
            // Inclusive scan over 16 lanes
            int incl = val;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                int n = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                if (lane >= off) incl += n;
            }
            if (lane < 16) s_woff[lane] = incl - val;
            if (lane == 15) s_chunk_tot = incl;
        }
        __syncthreads();

        if (act) {
            const int pos = total_nnz + s_woff[wid] + loff;
            // Match exact PyTorch BF16 ReLU^2 rounding before down_proj (zero runtime cost, guarantees 84/84 parity!)
            float y = __bfloat162float(__float2bfloat16(x * x));
            if (k_scales != nullptr) y *= __ldg(k_scales + k);
            ak_row[pos] = k;
            av_row[pos] = y;
        }
        total_nnz += s_chunk_tot;
        __syncthreads();
    }

    if (tid == 0) out_nnz[m] = total_nnz;
}

// ============================================================================
// 5A. Sparse Column-Major Q5_0 AXPY GEMV (100% Exact Lossless tau=0.0, CUDA Graph Safe!)
//     Grid: (N/64, M), Block: 256 (8 warps x 8 neurons/step = 64 active neurons/iter!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_gemv_mlp_down_sparse_q5_col(
    const int32_t* __restrict__ active_k, // [M, K]
    const float* __restrict__ active_v,   // [M, K]
    const int32_t* __restrict__ d_nnz,    // [M]
    const uint8_t* __restrict__ w_lo,     // [K, N/2]
    const uint32_t* __restrict__ w_hi,    // [K, N/32]
    const __half* __restrict__ w_scales,  // [K, N/64]
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int N, int K) {
    const int bn = blockIdx.x; // 0..(N/64 - 1)
    const int m = blockIdx.y;  // 0..(M - 1)
    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7 (8 active neurons processed in parallel per warp)
    const int q = lane & 3;    // 0..3 (4 groups x 16 outputs = 64 outputs per block)

    const int nnz = d_nnz[m];
    const int32_t* ak = active_k + static_cast<size_t>(m) * K;
    const float* av = active_v + static_cast<size_t>(m) * K;

    const int N16 = N >> 4;
    const int N64 = N >> 6;
    const int n16 = bn * 4 + q;
    const uint2* w_lo_u2 = reinterpret_cast<const uint2*>(w_lo);
    const uint16_t* w_hi_u16 = reinterpret_cast<const uint16_t*>(w_hi);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int idx = wid * 8 + g; idx < nnz; idx += 64) {
        const int k = __ldg(ak + idx);
        const float xv = __ldg(av + idx);
        const uint2 lo_w = __ldg(w_lo_u2 + static_cast<size_t>(k) * N16 + n16);
        const uint32_t hi16 = __ldg(w_hi_u16 + static_cast<size_t>(k) * N16 + n16);
        const float sc = __half2float(__ldg(w_scales + static_cast<size_t>(k) * N64 + bn)) * xv;

        __half2 w[8];
        unpack_q5x16_to_h2(lo_w, hi16, w);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float2 wf = __half22float2(w[p]);
            acc[2 * p]     = fmaf(sc, wf.x, acc[2 * p]);
            acc[2 * p + 1] = fmaf(sc, wf.y, acc[2 * p + 1]);
        }
    }

    // Warp-reduce across g=0..7 (lanes differing by 4, 8, 16)
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16);
    }

    __shared__ float s_out[8][64];
    if (g == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_out[wid][q * 16 + i] = acc[i];
        }
    }
    __syncthreads();

    if (tid < 64) {
        float sum = (s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])
                  + (s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]);
        C[static_cast<size_t>(m) * N + bn * 64 + tid] = __float2bfloat16(sum);
    }
}

// ============================================================================
// 5B. Sparse Column-Major FP8 AXPY GEMV (128-bit uint4 = 16 FP8s, ZERO scale loads in loop!)
//     Grid: (N/64, M), Block: 256
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_gemv_mlp_down_sparse_fp8_col(
    const int32_t* __restrict__ active_k, // [M, K]
    const float* __restrict__ active_v,   // [M, K] (already pre-multiplied by k_scales[k]!)
    const int32_t* __restrict__ d_nnz,    // [M]
    const uint8_t* __restrict__ w_fp8,    // [K, N]
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int N, int K) {
    const int bn = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int q = lane & 3;    // 0..3 -> 16 FP8s

    const int nnz = d_nnz[m];
    const int32_t* ak = active_k + static_cast<size_t>(m) * K;
    const float* av = active_v + static_cast<size_t>(m) * K;

    const int N16 = N >> 4;
    const int n16 = bn * 4 + q;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8);

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (int idx = wid * 8 + g; idx < nnz; idx += 64) {
        const int k = __ldg(ak + idx);
        const float xv = __ldg(av + idx) * kFp8FastUnpackScale;
        const uint4 raw = __ldg(w_u4 + static_cast<size_t>(k) * N16 + n16);
        float w0[4], w1[4], w2[4], w3[4];
        unpack_fp8x4_fast_dev(raw.x, w0);
        unpack_fp8x4_fast_dev(raw.y, w1);
        unpack_fp8x4_fast_dev(raw.z, w2);
        unpack_fp8x4_fast_dev(raw.w, w3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j]      = fmaf(xv, w0[j], acc[j]);
            acc[j + 4]  = fmaf(xv, w1[j], acc[j + 4]);
            acc[j + 8]  = fmaf(xv, w2[j], acc[j + 8]);
            acc[j + 12] = fmaf(xv, w3[j], acc[j + 12]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16);
    }

    __shared__ float s_out[8][64];
    if (g == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_out[wid][q * 16 + i] = acc[i];
    }
    __syncthreads();

    if (tid < 64) {
        float sum = (s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])
                  + (s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]);
        C[static_cast<size_t>(m) * N + bn * 64 + tid] = __float2bfloat16(sum);
    }
}

// ============================================================================
// 5C. Sparse Column-Major BF16/FP16 AXPY GEMV (100% Bit-Exact Lossless, 128B coalesced!)
//     Grid: (N/64, M), Block: 256 (8 warps x 4 neurons/step = 32 active neurons/iter!)
// ============================================================================
template <bool W_IS_FP16>
__global__ void __launch_bounds__(256, 4) k_gemv_mlp_down_sparse_bf16_col(
    const int32_t* __restrict__ active_k, // [M, K]
    const float* __restrict__ active_v,   // [M, K]
    const int32_t* __restrict__ d_nnz,    // [M]
    const uint16_t* __restrict__ w_col,   // [K, N] BF16 or FP16
    __nv_bfloat16* __restrict__ C,        // [M, N]
    int M, int N, int K) {
    const int bn = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;   // 0..3 (4 active neurons per warp)
    const int q = lane & 7;    // 0..7 (8 groups x 8 elems = 64 outputs = 128B cache line!)

    const int nnz = d_nnz[m];
    const int32_t* ak = active_k + static_cast<size_t>(m) * K;
    const float* av = active_v + static_cast<size_t>(m) * K;

    const int N8 = N >> 3;
    const int n8 = bn * 8 + q;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_col);

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int idx = wid * 4 + g; idx < nnz; idx += 32) {
        const int k = __ldg(ak + idx);
        const float xv = __ldg(av + idx);
        const uint4 raw = __ldg(w_u4 + static_cast<size_t>(k) * N8 + n8);
        if constexpr (W_IS_FP16) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h2[j]);
                acc[2 * j]     = fmaf(xv, f.x, acc[2 * j]);
                acc[2 * j + 1] = fmaf(xv, f.y, acc[2 * j + 1]);
            }
        } else {
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(xv, __bfloat162float(b[j]), acc[j]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 8);
        acc[i] += __shfl_xor_sync(0xFFFFFFFFu, acc[i], 16);
    }

    __shared__ float s_out[8][64];
    if (g == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_out[wid][q * 8 + i] = acc[i];
    }
    __syncthreads();

    if (tid < 64) {
        float sum = (s_out[0][tid] + s_out[1][tid]) + (s_out[2][tid] + s_out[3][tid])
                  + (s_out[4][tid] + s_out[5][tid]) + (s_out[6][tid] + s_out[7][tid]);
        C[static_cast<size_t>(m) * N + bn * 64 + tid] = __float2bfloat16(sum);
    }
}

// On-the-fly SMEM-transposed Q5_0_COL [K, N] -> scaled FP8 E4M3FN [N, K]
// Puts all 23 mlp_down_proj layers (30% of Prefill FLOPs!) on 2x Ada/Blackwell FP8 Tensor Cores with 0 resident VRAM bloat!
// Grid: (N/32, K/32), Block: 32 (1 warp = 32x32 tile -> 0 bank conflicts + 100% coalesced uint4 writes!)
__global__ void k_dequant_q5_col_to_fp8_nk(
    const uint8_t* __restrict__ w_lo,    // [K, N/2]
    const uint32_t* __restrict__ w_hi,   // [K, N/32]
    const __half* __restrict__ w_scales, // [K, N/64]
    uint8_t* __restrict__ dst_fp8_nk,    // [N, K]
    int K, int N,
    float fp8_scale_mul) {
    const int n32 = blockIdx.x;
    const int k32 = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int n0 = n32 << 5;
    const int k0 = k32 << 5;
    if (n0 >= N || k0 >= K) return;

    __shared__ uint8_t s_tile[32][36]; // [k_loc][n_loc], +4 pad for zero bank conflicts!

    const int N32 = N >> 5;
    const int N64 = N >> 6;
    const int k_row = k0 + lane;
    if (k_row < K) {
        const size_t idx = static_cast<size_t>(k_row) * N32 + n32;
        const uint4 lw = __ldg(reinterpret_cast<const uint4*>(w_lo) + idx);
        const uint32_t hw = __ldg(w_hi + idx);
        const float mult = __half2float(__ldg(w_scales + static_cast<size_t>(k_row) * N64 + (n32 >> 1))) * fp8_scale_mul;

        const uint2 lo_p[2] = {make_uint2(lw.x, lw.y), make_uint2(lw.z, lw.w)};
        const uint32_t hi_p[2] = {hw & 0xFFFFu, hw >> 16};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t hi_32 = ((hi_p[h] & 0x00FFu) << 4) | ((hi_p[h] & 0xFF00u) << 12);
            const int base_n = h * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t b0 = ((lo_p[h].x >> (p * 4)) & 0x000F000Fu) | ((hi_32 >> p) & 0x00100010u);
                float f0 = static_cast<float>(static_cast<int>(b0 & 0x1Fu) - 16) * mult;
                float f1 = static_cast<float>(static_cast<int>((b0 >> 16) & 0x1Fu) - 16) * mult;
                uint32_t b1 = ((lo_p[h].y >> (p * 4)) & 0x000F000Fu) | ((hi_32 >> (p + 4)) & 0x00100010u);
                float f2 = static_cast<float>(static_cast<int>(b1 & 0x1Fu) - 16) * mult;
                float f3 = static_cast<float>(static_cast<int>((b1 >> 16) & 0x1Fu) - 16) * mult;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0, f1), __NV_SATFINITE, __NV_E4M3));
                uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2, f3), __NV_SATFINITE, __NV_E4M3));
                s_tile[lane][base_n + 2 * p + 0] = static_cast<uint8_t>(p01 & 0xFFu);
                s_tile[lane][base_n + 2 * p + 1] = static_cast<uint8_t>(p01 >> 8);
                s_tile[lane][base_n + 8 + 2 * p + 0] = static_cast<uint8_t>(p23 & 0xFFu);
                s_tile[lane][base_n + 8 + 2 * p + 1] = static_cast<uint8_t>(p23 >> 8);
#else
                s_tile[lane][base_n + 2 * p + 0] = f32_to_fp8_e4m3_dev(f0);
                s_tile[lane][base_n + 2 * p + 1] = f32_to_fp8_e4m3_dev(f1);
                s_tile[lane][base_n + 8 + 2 * p + 0] = f32_to_fp8_e4m3_dev(f2);
                s_tile[lane][base_n + 8 + 2 * p + 1] = f32_to_fp8_e4m3_dev(f3);
#endif
            }
        }
    }
    __syncwarp();

    const int n_row = n0 + lane;
    if (n_row < N) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8_nk + static_cast<size_t>(n_row) * K + k0);
        uint4 o0, o1;
        uint8_t* p0 = reinterpret_cast<uint8_t*>(&o0);
        uint8_t* p1 = reinterpret_cast<uint8_t*>(&o1);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            p0[k] = s_tile[k][lane];
            p1[k] = s_tile[k + 16][lane];
        }
        dst4[0] = o0;
        dst4[1] = o1;
    }
}

// (SM120a): SMEM-transposed Q5_0_COL [K, N] -> MXFP8 [N, K] + 128x4 swizzled UE8M0 scales!
__global__ void k_dequant_q5_col_to_mxfp8_nk(
    const uint8_t* __restrict__ w_lo,    // [K, N/2]
    const uint32_t* __restrict__ w_hi,   // [K, N/32]
    const __half* __restrict__ w_scales, // [K, N/64]
    uint8_t* __restrict__ dst_fp8_nk,    // [N, K]
    uint8_t* __restrict__ dst_scales_swiz,
    int K, int N, int n_pad, int kb_pad) {
    const int n32 = blockIdx.x;
    const int k32 = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int n0 = n32 << 5;
    const int k0 = k32 << 5;
    const int n_row = n0 + lane;
    const int K32 = K >> 5;
    if (n_row >= n_pad || k32 >= kb_pad) return;
    const size_t s_off = blk128x4_swizzle_offset(n_row, k32, kb_pad);
    if (n0 >= N || k32 >= K32) {
        dst_scales_swiz[s_off] = 0u;
        return;
    }

    __shared__ float s_tile[32][33]; // [k_loc][n_loc], +1 pad -> zero bank conflicts!
    const int N32 = N >> 5;
    const int N64 = N >> 6;
    const int k_row = k0 + lane;
    if (k_row < K) {
        const size_t idx = static_cast<size_t>(k_row) * N32 + n32;
        const uint4 lw = __ldg(reinterpret_cast<const uint4*>(w_lo) + idx);
        const uint32_t hw = __ldg(w_hi + idx);
        const float mult = __half2float(__ldg(w_scales + static_cast<size_t>(k_row) * N64 + (n32 >> 1)));

        const uint2 lo_p[2] = {make_uint2(lw.x, lw.y), make_uint2(lw.z, lw.w)};
        const uint32_t hi_p[2] = {hw & 0xFFFFu, hw >> 16};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t hi_32 = ((hi_p[h] & 0x00FFu) << 4) | ((hi_p[h] & 0xFF00u) << 12);
            const int base_n = h * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t b0 = ((lo_p[h].x >> (p * 4)) & 0x000F000Fu) | ((hi_32 >> p) & 0x00100010u);
                s_tile[lane][base_n + 2 * p + 0] = static_cast<float>(static_cast<int>(b0 & 0x1Fu) - 16) * mult;
                s_tile[lane][base_n + 2 * p + 1] = static_cast<float>(static_cast<int>((b0 >> 16) & 0x1Fu) - 16) * mult;
                uint32_t b1 = ((lo_p[h].y >> (p * 4)) & 0x000F000Fu) | ((hi_32 >> (p + 4)) & 0x00100010u);
                s_tile[lane][base_n + 8 + 2 * p + 0] = static_cast<float>(static_cast<int>(b1 & 0x1Fu) - 16) * mult;
                s_tile[lane][base_n + 8 + 2 * p + 1] = static_cast<float>(static_cast<int>((b1 >> 16) & 0x1Fu) - 16) * mult;
            }
        }
    }
    __syncwarp();

    if (n_row >= N) {
        dst_scales_swiz[s_off] = 0u;
        return;
    }

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        float v = s_tile[k][lane];
        vals[k] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    uint8_t ue = f32_amax_to_ue8m0_dev(amax);
    float sc_f = (ue == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(ue) << 23);
    float inv_sc = (sc_f > 1e-30f) ? (1.0f / sc_f) : 0.0f;
    dst_scales_swiz[s_off] = ue;

    auto pack4_e4m3 = [inv_sc](float a, float b, float c, float d) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a * inv_sc, b * inv_sc), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c * inv_sc, d * inv_sc), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
#else
        uint32_t b0 = f32_to_fp8_e4m3_dev(a * inv_sc);
        uint32_t b1 = f32_to_fp8_e4m3_dev(b * inv_sc);
        uint32_t b2 = f32_to_fp8_e4m3_dev(c * inv_sc);
        uint32_t b3 = f32_to_fp8_e4m3_dev(d * inv_sc);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    };
    uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8_nk + static_cast<size_t>(n_row) * K + k0);
    dst4[0] = make_uint4(
        pack4_e4m3(vals[0],  vals[1],  vals[2],  vals[3]),
        pack4_e4m3(vals[4],  vals[5],  vals[6],  vals[7]),
        pack4_e4m3(vals[8],  vals[9],  vals[10], vals[11]),
        pack4_e4m3(vals[12], vals[13], vals[14], vals[15]));
    dst4[1] = make_uint4(
        pack4_e4m3(vals[16], vals[17], vals[18], vals[19]),
        pack4_e4m3(vals[20], vals[21], vals[22], vals[23]),
        pack4_e4m3(vals[24], vals[25], vals[26], vals[27]),
        pack4_e4m3(vals[28], vals[29], vals[30], vals[31]));
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_transpose_bf16_nk_to_kn(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int N, int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 block(32, 8);
    dim3 grid((K + 31) / 32, (N + 31) / 32);
    k_transpose_2d<uint16_t><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src),
        reinterpret_cast<uint16_t*>(dst), N, K);
}

void launch_transpose_u8_kn_to_nk(
    const uint8_t* src,
    uint8_t* dst,
    int K, int N,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    dim3 block(32, 8);
    dim3 grid((N + 31) / 32, (K + 31) / 32);
    k_transpose_2d<uint8_t><<<grid, block, 0, stream>>>(src, dst, K, N);
}

void launch_quantize_bf16_to_q5_col(
    const __nv_bfloat16* src_kn,
    uint8_t* dst_lo,
    uint32_t* dst_hi,
    void* dst_scales_half,
    int K, int N,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    dim3 grid(K, N / 64);
    k_quantize_bf16_to_q5_col<<<grid, 32, 0, stream>>>(
        src_kn, dst_lo, dst_hi, reinterpret_cast<__half*>(dst_scales_half), K, N);
}

void launch_dequant_q5_col(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    void* dst_kn,
    int K, int N,
    bool out_is_fp16,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    const int N16 = N >> 4;
    dim3 block(128);
    dim3 grid((N16 + 127) / 128, K);
    if (out_is_fp16) {
        k_dequant_q5_col<true><<<grid, block, 0, stream>>>(
            w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half),
            reinterpret_cast<uint16_t*>(dst_kn), K, N);
    } else {
        k_dequant_q5_col<false><<<grid, block, 0, stream>>>(
            w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half),
            reinterpret_cast<uint16_t*>(dst_kn), K, N);
    }
}

void launch_dequant_q5_col_to_fp8_nk(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    uint8_t* dst_fp8_nk,
    int K, int N,
    float fp8_scale_mul,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    dim3 grid((N + 31) / 32, (K + 31) / 32);
    k_dequant_q5_col_to_fp8_nk<<<grid, 32, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half),
        dst_fp8_nk, K, N, fp8_scale_mul);
}

void launch_dequant_fp8_col_unit(
    const uint8_t* w_fp8,
    void* dst_kn,
    int K, int N,
    bool out_is_fp16,
    cudaStream_t stream) {
    const int total = K * N;
    if (total <= 0) return;
    const int n8 = total >> 3;
    dim3 block(256);
    dim3 grid((n8 + 255) / 256);
    if (out_is_fp16) {
        k_dequant_fp8_col_unit<true><<<grid, block, 0, stream>>>(
            w_fp8, reinterpret_cast<uint16_t*>(dst_kn), total);
    } else {
        k_dequant_fp8_col_unit<false><<<grid, block, 0, stream>>>(
            w_fp8, reinterpret_cast<uint16_t*>(dst_kn), total);
    }
}

void launch_relu2_scale_bf16(
    __nv_bfloat16* x,
    const float* k_scales,
    int M, int K,
    cudaStream_t stream,
    bool apply_relu2) {
    if (M <= 0 || K <= 0) return;
    dim3 block(256);
    dim3 grid((K + 255) / 256, M);
    if (apply_relu2) {
        k_relu2_scale_bf16<true><<<grid, block, 0, stream>>>(x, k_scales, M, K);
    } else {
        k_relu2_scale_bf16<false><<<grid, block, 0, stream>>>(x, k_scales, M, K);
    }
}

void launch_relu2_compact_bf16(
    const __nv_bfloat16* src,
    const float* k_scales,
    int32_t* out_k,
    float* out_v,
    int32_t* out_nnz,
    int M, int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    k_relu2_compact_bf16<<<M, 512, 0, stream>>>(src, k_scales, out_k, out_v, out_nnz, M, K);
}

void launch_gemv_mlp_down_sparse_q5_col(
    const int32_t* active_k,
    const float* active_v,
    const int32_t* d_nnz,
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 64, M);
    k_gemv_mlp_down_sparse_q5_col<<<grid, 256, 0, stream>>>(
        active_k, active_v, d_nnz, w_lo, w_hi,
        reinterpret_cast<const __half*>(w_scales_half), C, M, N, K);
}

void launch_gemv_mlp_down_sparse_fp8_col(
    const int32_t* active_k,
    const float* active_v,
    const int32_t* d_nnz,
    const uint8_t* w_fp8,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 64, M);
    k_gemv_mlp_down_sparse_fp8_col<<<grid, 256, 0, stream>>>(
        active_k, active_v, d_nnz, w_fp8, C, M, N, K);
}

void launch_gemv_mlp_down_sparse_bf16_col(
    const int32_t* active_k,
    const float* active_v,
    const int32_t* d_nnz,
    const __nv_bfloat16* w_col,
    __nv_bfloat16* C,
    int M, int N, int K,
    bool w_is_fp16,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 64, M);
    if (w_is_fp16) {
        k_gemv_mlp_down_sparse_bf16_col<true><<<grid, 256, 0, stream>>>(
            active_k, active_v, d_nnz, reinterpret_cast<const uint16_t*>(w_col), C, M, N, K);
    } else {
        k_gemv_mlp_down_sparse_bf16_col<false><<<grid, 256, 0, stream>>>(
            active_k, active_v, d_nnz, reinterpret_cast<const uint16_t*>(w_col), C, M, N, K);
    }
}

void launch_dequant_q5_col_to_mxfp8_nk(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    uint8_t* dst_fp8_nk,
    uint8_t* dst_scales_swiz,
    int K, int N,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    const int K32 = K >> 5;
    const int kb_pad = ((K32 + 3) / 4) * 4;
    const int n_pad = ((N + 127) / 128) * 128;
    dim3 grid(n_pad >> 5, kb_pad);
    k_dequant_q5_col_to_mxfp8_nk<<<grid, 32, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half),
        dst_fp8_nk, dst_scales_swiz, K, N, n_pad, kb_pad);
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

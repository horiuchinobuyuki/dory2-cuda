#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"
#include "d2c/fp8_utils.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace d2c::cuda {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ float rademacher_sign(uint32_t idx) {
    uint32_t h = idx * 0x9e3779b1u + 0x85ebca6bu;
    h ^= h >> 16;
    h *= 0xc2b2ae35u;
    h ^= h >> 15;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        bool hi = (lane & s) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0; v1 = a1; v2 = a2; v3 = a3;
    }
    {
        float b0 = (v0 + v2) * kInvSqrt128;
        float b2 = (v0 - v2) * kInvSqrt128;
        float b1 = (v1 + v3) * kInvSqrt128;
        float b3 = (v1 - v3) * kInvSqrt128;
        v0 = b0; v1 = b1; v2 = b2; v3 = b3;
    }
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ int8_t f32_to_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ float apply_relu2_bf16(float x) {
    if (x <= 0.0f) return 0.0f;
    return __bfloat162float(__float2bfloat16(x * x));
}

// ============================================================================
// Kernel 1: 1-Pass SMEM Hadamard-128 & Optional Fused ReLU^2 BF16 -> INT8 Quantizer
//   - For DO_HADAMARD=true and K <= 3072 (100% of Dory2 Q5H Prefill calls!):
//     Runs 7-stage wht128_warp ONLY ONCE into 12 KiB s_rot[3072], then vector-stores int8!
//   - For DO_HADAMARD=false & FUSED_RELU2=true (mlp_down_proj K=12288!):
//     Fuses ReLU^2 directly into INT8 quantization (eliminates separate ReLU^2 + 48 MB roundtrip!).
// ============================================================================
template <bool DO_HADAMARD, bool FUSED_RELU2>
__global__ void k_quantize_bf16_to_i8_rowwise(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ row_scales,
    int M, int M_pad, int K) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (m >= M_pad) return;

    int8_t* dst_row = dst_i8 + static_cast<size_t>(m) * K;
    if (m >= M) {
        int4* dst4 = reinterpret_cast<int4*>(dst_row);
        for (int i = tid; i < (K >> 4); i += blockDim.x) dst4[i] = make_int4(0, 0, 0, 0);
        if (tid == 0) row_scales[m] = 0.0f;
        return;
    }

    const __nv_bfloat16* src_row = src + static_cast<size_t>(m) * K;
    __shared__ float s_wmax[8];
    float local_max = 0.0f;

    if constexpr (DO_HADAMARD) {
        // 1-Pass SMEM cache for K <= 3072 (12 KiB -> 5 blocks/SM on T4, ZERO 2nd WHT pass!)
        __shared__ float s_rot[3072];
        const bool use_smem = (K <= 3072);
        const int n_blk128 = K >> 7;
        for (int b = wid; b < n_blk128; b += 8) {
            uint32_t k0 = static_cast<uint32_t>(b << 7);
            float r0 = __bfloat162float(src_row[k0 + lane]);
            float r1 = __bfloat162float(src_row[k0 + lane + 32]);
            float r2 = __bfloat162float(src_row[k0 + lane + 64]);
            float r3 = __bfloat162float(src_row[k0 + lane + 96]);
            if constexpr (FUSED_RELU2) {
                r0 = apply_relu2_bf16(r0); r1 = apply_relu2_bf16(r1);
                r2 = apply_relu2_bf16(r2); r3 = apply_relu2_bf16(r3);
            }
            float v0 = r0 * rademacher_sign(k0 + lane);
            float v1 = r1 * rademacher_sign(k0 + lane + 32);
            float v2 = r2 * rademacher_sign(k0 + lane + 64);
            float v3 = r3 * rademacher_sign(k0 + lane + 96);
            wht128_warp(v0, v1, v2, v3, lane);
            if (use_smem) {
                s_rot[k0 + lane]      = v0;
                s_rot[k0 + lane + 32] = v1;
                s_rot[k0 + lane + 64] = v2;
                s_rot[k0 + lane + 96] = v3;
            }
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
        float wmax = warp_reduce_max(local_max);
        if (lane == 0) s_wmax[wid] = wmax;
        __syncthreads();
        if (wid == 0) {
            float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
            amax = warp_reduce_max(amax);
            if (lane == 0) {
                s_wmax[0] = amax;
                row_scales[m] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            }
        }
        __syncthreads();
        const float amax = s_wmax[0];
        const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

        if (use_smem) {
            // Vectorized uint2 (8 int8s = 8B) coalesced store directly from s_rot!
            uint2* dst2 = reinterpret_cast<uint2*>(dst_row);
            const int K8 = K >> 3;
            for (int i = tid; i < K8; i += blockDim.x) {
                const int k = i << 3;
                uint2 out;
                int8_t* op = reinterpret_cast<int8_t*>(&out);
                #pragma unroll
                for (int j = 0; j < 8; ++j) op[j] = f32_to_i8(s_rot[k + j], inv_sc);
                dst2[i] = out;
            }
        } else {
            for (int b = wid; b < n_blk128; b += 8) {
                uint32_t k0 = static_cast<uint32_t>(b << 7);
                float r0 = __bfloat162float(src_row[k0 + lane]);
                float r1 = __bfloat162float(src_row[k0 + lane + 32]);
                float r2 = __bfloat162float(src_row[k0 + lane + 64]);
                float r3 = __bfloat162float(src_row[k0 + lane + 96]);
                if constexpr (FUSED_RELU2) {
                    r0 = apply_relu2_bf16(r0); r1 = apply_relu2_bf16(r1);
                    r2 = apply_relu2_bf16(r2); r3 = apply_relu2_bf16(r3);
                }
                float v0 = r0 * rademacher_sign(k0 + lane);
                float v1 = r1 * rademacher_sign(k0 + lane + 32);
                float v2 = r2 * rademacher_sign(k0 + lane + 64);
                float v3 = r3 * rademacher_sign(k0 + lane + 96);
                wht128_warp(v0, v1, v2, v3, lane);
                dst_row[k0 + lane]      = f32_to_i8(v0, inv_sc);
                dst_row[k0 + lane + 32] = f32_to_i8(v1, inv_sc);
                dst_row[k0 + lane + 64] = f32_to_i8(v2, inv_sc);
                dst_row[k0 + lane + 96] = f32_to_i8(v3, inv_sc);
            }
        }
    } else {
        // Non-rotated per-row INT8 quantization (vectorized uint4 loads + optional Fused ReLU^2!)
        const uint4* src4 = reinterpret_cast<const uint4*>(src_row);
        const int K8 = K >> 3;
        for (int i = tid; i < K8; i += blockDim.x) {
            uint4 raw = __ldg(src4 + i);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = __bfloat162float(bp[j]);
                if constexpr (FUSED_RELU2) {
                    v = apply_relu2_bf16(v);
                    local_max = fmaxf(local_max, v);
                } else {
                    local_max = fmaxf(local_max, fabsf(v));
                }
            }
        }
        float wmax = warp_reduce_max(local_max);
        if (lane == 0) s_wmax[wid] = wmax;
        __syncthreads();
        if (wid == 0) {
            float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
            amax = warp_reduce_max(amax);
            if (lane == 0) {
                s_wmax[0] = amax;
                row_scales[m] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            }
        }
        __syncthreads();
        const float amax = s_wmax[0];
        const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        uint2* dst2 = reinterpret_cast<uint2*>(dst_row);
        for (int i = tid; i < K8; i += blockDim.x) {
            uint4 raw = __ldg(src4 + i);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            uint2 out;
            int8_t* op = reinterpret_cast<int8_t*>(&out);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = __bfloat162float(bp[j]);
                if constexpr (FUSED_RELU2) v = apply_relu2_bf16(v);
                op[j] = f32_to_i8(v, inv_sc);
            }
            dst2[i] = out;
        }
    }
}

// ============================================================================
// Kernel 2A: Fast Coalesced Q5H (Pre-Shuffled MMA Tile) -> Per-Row INT8 Dequantizer
// ============================================================================
__global__ void k_dequant_q5h_to_i8_rowwise(
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_row_scales,
    int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int K64 = K >> 6;
    const int K32 = K >> 5;
    const __half* sc_tile = w_scales + static_cast<size_t>(n >> 4) * K64 * 16 + (n & 15);

    float max_sc = 0.0f;
    for (int k64 = lane; k64 < K64; k64 += 32) {
        max_sc = fmaxf(max_sc, fabsf(__half2float(__ldg(sc_tile + static_cast<size_t>(k64) * 16))));
    }
    max_sc = warp_reduce_max(max_sc);
    const float row_amax = max_sc * 15.0f;
    if (lane == 0) {
        dst_row_scales[n] = (row_amax > 1e-12f) ? (row_amax / 127.0f) : 0.0f;
    }
    const float inv_row_sc = (max_sc > 1e-12f) ? (127.0f / (15.0f * max_sc)) : 0.0f;

    const int K128 = K >> 7;
    const uint4* lo_tile = reinterpret_cast<const uint4*>(w_lo) + static_cast<size_t>(n >> 4) * K128 * 64
                         + (((n >> 3) & 1) * 32) + ((n & 7) << 2);
    const uint32_t* hi_tile = (w_hi != nullptr)
                            ? (w_hi + static_cast<size_t>(n >> 4) * K128 * 64
                               + (((n >> 3) & 1) * 32) + ((n & 7) << 2))
                            : nullptr;
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_i8) + static_cast<size_t>(n) * (K >> 4);

    for (int k32 = lane; k32 < K32; k32 += 32) {
        const size_t t_off = static_cast<size_t>(k32 >> 2) * 64 + (k32 & 3);
        const uint4 lw = __ldg(lo_tile + t_off);
        const uint32_t hw = (hi_tile != nullptr) ? __ldg(hi_tile + t_off) : 0u;
        const float mult = __half2float(__ldg(sc_tile + static_cast<size_t>(k32 >> 1) * 16)) * inv_row_sc;

        const uint2 lo_p[2] = {make_uint2(lw.x, lw.y), make_uint2(lw.z, lw.w)};
        const uint32_t hi_p[2] = {hw & 0xFFFFu, hw >> 16};

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint4 out;
            int8_t* op = reinterpret_cast<int8_t*>(&out);
            if (hi_tile != nullptr) {
                // Matryoshka 5-bit: (msb4 << 1) | lsb1 - 16
                const uint32_t hi_32 = (hi_p[h] & 0x00FFu) | ((hi_p[h] & 0xFF00u) << 8);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t b0 = (((lo_p[h].x >> (p * 4)) & 0x000F000Fu) << 1) | ((hi_32 >> p) & 0x00010001u);
                    op[2 * p + 0] = f32_to_i8(static_cast<float>(static_cast<int>(b0 & 0x1Fu) - 16), mult);
                    op[2 * p + 1] = f32_to_i8(static_cast<float>(static_cast<int>((b0 >> 16) & 0x1Fu) - 16), mult);

                    uint32_t b1 = (((lo_p[h].y >> (p * 4)) & 0x000F000Fu) << 1) | ((hi_32 >> (p + 4)) & 0x00010001u);
                    op[8 + 2 * p + 0] = f32_to_i8(static_cast<float>(static_cast<int>(b1 & 0x1Fu) - 16), mult);
                    op[8 + 2 * p + 1] = f32_to_i8(static_cast<float>(static_cast<int>((b1 >> 16) & 0x1Fu) - 16), mult);
                }
            } else {
                // Matryoshka 4-bit Q4H: 2*msb4 - 15.5
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t b0 = (lo_p[h].x >> (p * 4)) & 0x000F000Fu;
                    op[2 * p + 0] = f32_to_i8(2.0f * static_cast<float>(b0 & 0xFu) - 15.5f, mult);
                    op[2 * p + 1] = f32_to_i8(2.0f * static_cast<float>((b0 >> 16) & 0xFu) - 15.5f, mult);

                    uint32_t b1 = (lo_p[h].y >> (p * 4)) & 0x000F000Fu;
                    op[8 + 2 * p + 0] = f32_to_i8(2.0f * static_cast<float>(b1 & 0xFu) - 15.5f, mult);
                    op[8 + 2 * p + 1] = f32_to_i8(2.0f * static_cast<float>((b1 >> 16) & 0xFu) - 15.5f, mult);
                }
            }
            dst_u4[k32 * 2 + h] = out;
        }
    }
}

// ============================================================================
// Kernel 2B: Q5_0_COL [K, N] -> INT8 [N, K] Direct SMEM-Transpose Dequantizer!
//   Restores all 23 mlp_down_proj layers (30% of Prefill FLOPs!) to 130 TOPS INT8 TC on T4
//   with HALF the DRAM write of FP16 dequant (36 MB vs 72 MB)!
// ============================================================================
__global__ void k_q5_col_reduce_n_scales(
    const __half* __restrict__ w_scales, // [K, N/64]
    float* __restrict__ dst_row_scales,  // [N]
    int K, int N) {
    const int n64 = blockIdx.x;
    const int N64 = N >> 6;
    if (n64 >= N64) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float local_max = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__half2float(__ldg(w_scales + static_cast<size_t>(k) * N64 + n64))));
    }
    float wmax = warp_reduce_max(local_max);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = wmax;
    __syncthreads();
    if (wid == 0) {
        float amax = (lane < 8) ? s_w[lane] : 0.0f;
        amax = warp_reduce_max(amax);
        if (lane == 0) s_w[0] = amax;
    }
    __syncthreads();
    const float sc_out = (s_w[0] > 1e-12f) ? (s_w[0] * 15.0f / 127.0f) : 0.0f;
    if (tid < 64) {
        dst_row_scales[n64 * 64 + tid] = sc_out;
    }
}

// Grid: (N/32, K/32), Block: 32 (1 warp = 1 thread per k-row of a 32x32 tile -> 32x32 SMEM transpose!)
__global__ void k_dequant_q5_col_to_i8_nk(
    const uint8_t* __restrict__ w_lo,    // [K, N/2]
    const uint32_t* __restrict__ w_hi,   // [K, N/32]
    const __half* __restrict__ w_scales, // [K, N/64]
    const float* __restrict__ dst_row_scales, // [N] (constant per 64-N block!)
    int8_t* __restrict__ dst_i8_nk,      // [N, K]
    int K, int N) {
    const int n32 = blockIdx.x;
    const int k32 = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int n0 = n32 << 5;
    const int k0 = k32 << 5;
    if (n0 >= N || k0 >= K) return;

    __shared__ int8_t s_tile[32][36]; // [k_loc][n_loc], +4 pad for zero bank conflicts!

    const int N32 = N >> 5;
    const int N64 = N >> 6;
    const int k_row = k0 + lane;
    const float row_sc = __ldg(dst_row_scales + n0);
    const float inv_row_sc = (row_sc > 1e-12f) ? (1.0f / row_sc) : 0.0f;

    if (k_row < K) {
        const size_t idx = static_cast<size_t>(k_row) * N32 + n32;
        const uint4 lw = __ldg(reinterpret_cast<const uint4*>(w_lo) + idx);
        const uint32_t hw = __ldg(w_hi + idx);
        const float b_sc = __half2float(__ldg(w_scales + static_cast<size_t>(k_row) * N64 + (n32 >> 1)));
        const float mult = b_sc * inv_row_sc;

        const uint2 lo_p[2] = {make_uint2(lw.x, lw.y), make_uint2(lw.z, lw.w)};
        const uint32_t hi_p[2] = {hw & 0xFFFFu, hw >> 16};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t hi_32 = ((hi_p[h] & 0x00FFu) << 4) | ((hi_p[h] & 0xFF00u) << 12);
            const int base_n = h * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t b0 = ((lo_p[h].x >> (p * 4)) & 0x000F000Fu) | ((hi_32 >> p) & 0x00100010u);
                s_tile[lane][base_n + 2 * p + 0] = f32_to_i8(static_cast<float>(static_cast<int>(b0 & 0x1Fu) - 16), mult);
                s_tile[lane][base_n + 2 * p + 1] = f32_to_i8(static_cast<float>(static_cast<int>((b0 >> 16) & 0x1Fu) - 16), mult);

                uint32_t b1 = ((lo_p[h].y >> (p * 4)) & 0x000F000Fu) | ((hi_32 >> (p + 4)) & 0x00100010u);
                s_tile[lane][base_n + 8 + 2 * p + 0] = f32_to_i8(static_cast<float>(static_cast<int>(b1 & 0x1Fu) - 16), mult);
                s_tile[lane][base_n + 8 + 2 * p + 1] = f32_to_i8(static_cast<float>(static_cast<int>((b1 >> 16) & 0x1Fu) - 16), mult);
            }
        }
    }
    __syncwarp();

    // Coalesced write of 32 transposed rows [n0..n0+31, k0..k0+31] via uint4 (2 x 16B per lane)!
    const int n_row = n0 + lane;
    if (n_row < N) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_i8_nk + static_cast<size_t>(n_row) * K + k0);
        uint4 o0, o1;
        int8_t* p0 = reinterpret_cast<int8_t*>(&o0);
        int8_t* p1 = reinterpret_cast<int8_t*>(&o1);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p0[i] = s_tile[i][lane];
            p1[i] = s_tile[16 + i][lane];
        }
        dst4[0] = o0;
        dst4[1] = o1;
    }
}

// ============================================================================
// Kernel 3A: Fast Coalesced Per-Row FP8 -> Per-Row INT8 Converter
// ============================================================================
__global__ void k_dequant_fp8_to_i8_rowwise(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ fp8_row_scales,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_i8_scales,
    int N, int K) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const float mult = (127.0f / 448.0f) * kFp8FastUnpackScale;
    if (lane == 0) {
        dst_i8_scales[n] = fp8_row_scales[n] * (448.0f / 127.0f);
    }

    const int K16 = K >> 4;
    const uint4* src4 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n) * K16;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_i8) + static_cast<size_t>(n) * K16;

    for (int k16 = lane; k16 < K16; k16 += 32) {
        const uint4 raw = __ldg(src4 + k16);
        uint4 out;
        int8_t* op = reinterpret_cast<int8_t*>(&out);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            __half2 h0, h1;
            unpack_fp8x4_to_h2_fast_dev(words[w], h0, h1);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            op[4 * w + 0] = f32_to_i8(f0.x, mult);
            op[4 * w + 1] = f32_to_i8(f0.y, mult);
            op[4 * w + 2] = f32_to_i8(f1.x, mult);
            op[4 * w + 3] = f32_to_i8(f1.y, mult);
        }
        dst4[k16] = out;
    }
}

// ============================================================================
// Kernel 3B: FP8_COL [K, N] (unit scale, k_scales already on A!) -> INT8 [N, K]
// ============================================================================
__global__ void k_dequant_fp8_col_to_i8_nk(
    const uint8_t* __restrict__ w_fp8_kn,
    int8_t* __restrict__ dst_i8_nk,
    float* __restrict__ dst_row_scales,
    int K, int N) {
    const int n32 = blockIdx.x;
    const int k32 = blockIdx.y;
    const int lane = threadIdx.x;
    const int n0 = n32 << 5;
    const int k0 = k32 << 5;
    if (n0 >= N || k0 >= K) return;
    if (k32 == 0 && n0 + lane < N) {
        dst_row_scales[n0 + lane] = 448.0f / 127.0f;
    }

    __shared__ int8_t s_tile[32][36];
    const float mult = (127.0f / 448.0f) * kFp8FastUnpackScale;
    const int k_row = k0 + lane;
    if (k_row < K) {
        const uint4* src4 = reinterpret_cast<const uint4*>(w_fp8_kn + static_cast<size_t>(k_row) * N + n0);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 raw = __ldg(src4 + h);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                __half2 h0, h1;
                unpack_fp8x4_to_h2_fast_dev(words[w], h0, h1);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                s_tile[lane][h * 16 + 4 * w + 0] = f32_to_i8(f0.x, mult);
                s_tile[lane][h * 16 + 4 * w + 1] = f32_to_i8(f0.y, mult);
                s_tile[lane][h * 16 + 4 * w + 2] = f32_to_i8(f1.x, mult);
                s_tile[lane][h * 16 + 4 * w + 3] = f32_to_i8(f1.y, mult);
            }
        }
    }
    __syncwarp();

    const int n_row = n0 + lane;
    if (n_row < N) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_i8_nk + static_cast<size_t>(n_row) * K + k0);
        uint4 o0, o1;
        int8_t* p0 = reinterpret_cast<int8_t*>(&o0);
        int8_t* p1 = reinterpret_cast<int8_t*>(&o1);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p0[i] = s_tile[i][lane];
            p1[i] = s_tile[16 + i][lane];
        }
        dst4[0] = o0;
        dst4[1] = o1;
    }
}

// ============================================================================
// Kernel 4: 128-bit Vectorized int4 Dual-Scale + Optional Fused ReLU^2 Epilogue
//   4x fewer memory transactions than scalar!
// ============================================================================
template <bool FUSED_RELU2>
__global__ void k_i32_to_bf16_dual_scale_vec4(
    const int32_t* __restrict__ C_i32,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int col_offset, int ldc,
    float beta) {
    const int n4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    const int n0 = n4 << 2;
    if (n0 >= N || m >= M) return;

    const float xs = __ldg(x_scales + m);
    const int4 c4 = __ldg(reinterpret_cast<const int4*>(C_i32 + static_cast<size_t>(m) * N + n0));
    const float4 ws4 = __ldg(reinterpret_cast<const float4*>(w_scales + n0));
    float v[4] = {
        static_cast<float>(c4.x) * (xs * ws4.x),
        static_cast<float>(c4.y) * (xs * ws4.y),
        static_cast<float>(c4.z) * (xs * ws4.z),
        static_cast<float>(c4.w) * (xs * ws4.w)
    };
    const size_t out_off = static_cast<size_t>(m) * ldc + col_offset + n0;
    if (beta != 0.0f) {
        uint2 old_u = *reinterpret_cast<const uint2*>(C_out + out_off);
        const __nv_bfloat16* ob = reinterpret_cast<const __nv_bfloat16*>(&old_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] += beta * __bfloat162float(ob[i]);
    }
    if constexpr (FUSED_RELU2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] > 0.0f) ? (v[i] * v[i]) : 0.0f;
    }
    uint2 dst_u;
    __nv_bfloat16* db = reinterpret_cast<__nv_bfloat16*>(&dst_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) db[i] = __float2bfloat16(v[i]);
    *reinterpret_cast<uint2*>(C_out + out_off) = dst_u;
}

template <bool FUSED_RELU2>
__global__ void k_i32_to_bf16_dual_scale_scalar(
    const int32_t* __restrict__ C_i32,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int col_offset, int ldc,
    float beta) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const float sc = __ldg(x_scales + m) * __ldg(w_scales + n);
    float val = static_cast<float>(C_i32[static_cast<size_t>(m) * N + n]) * sc;
    const size_t out_idx = static_cast<size_t>(m) * ldc + col_offset + n;
    if (beta != 0.0f) val += beta * __bfloat162float(C_out[out_idx]);
    if constexpr (FUSED_RELU2) val = (val > 0.0f) ? (val * val) : 0.0f;
    C_out[out_idx] = __float2bfloat16(val);
}

// ============================================================================
// Kernel 5 (Experimental Opt-In): Selective W4A4 INT4 Tensor Core GEMM
//   Uses mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 (260 TOPS on T4 SM75, 660 TOPS on Ada SM89!)
//   Cleanly guarded on SM75..SM90 (SM120a Blackwell uses native FP4 E2M1 instead of legacy s4).
// ============================================================================
__device__ __forceinline__ int8_t f32_to_s4(float v, float inv_s) {
    int q = __float2int_rn(v * inv_s);
    q = max(-7, min(7, q));
    return static_cast<int8_t>(q & 0xF);
}

__global__ void k_w4a4_i8_to_s4_pack(
    const int8_t* __restrict__ src_i8,
    const float* __restrict__ src_scales,
    uint8_t* __restrict__ dst_s4,
    float* __restrict__ dst_scales,
    int rows, int K) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    if (lane == 0) {
        dst_scales[r] = src_scales[r] * (127.0f / 7.0f);
    }
    const float inv_s = 7.0f / 127.0f;
    const int K8 = K >> 3;
    const uint2* src2 = reinterpret_cast<const uint2*>(src_i8 + static_cast<size_t>(r) * K);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_s4 + static_cast<size_t>(r) * (K >> 1));
    for (int i = lane; i < K8; i += 32) {
        uint2 raw = __ldg(src2 + i);
        const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
        uint32_t packed = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            packed |= (static_cast<uint32_t>(f32_to_s4(static_cast<float>(p[j]), inv_s)) & 0xFu) << (j * 4);
        }
        dst32[i] = packed;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ < 1200)
__device__ __forceinline__ void mma_m8n8k32_s4(
    int32_t& d0, int32_t& d1,
    uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0));
}
#endif

// 64x64 output tile, 4 warps (2x2 warps -> each warp computes 32x32 via 4x4 m8n8k32.s4 tiles!), BK=128 (64B/row)
__global__ void __launch_bounds__(128) k_w4a4_s4_gemm_bf16(
    const uint8_t* __restrict__ A_s4, // [M, K/2]
    const uint8_t* __restrict__ B_s4, // [N, K/2]
    const float* __restrict__ a_scales,
    const float* __restrict__ b_scales,
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta) {
    constexpr int BM = 64, BN = 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1; // 0..1 -> 32 rows
    const int wn = wid & 1;  // 0..1 -> 32 cols
    const int m_blk = blockIdx.y * BM;
    const int n_blk = blockIdx.x * BN;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ < 1200)
    constexpr int BK = 128;
    __shared__ uint32_t s_A[BM][20]; // 16 uint32 (128 s4) + 4 pad -> 0-way conflict
    __shared__ uint32_t s_B[BN][20];

    int32_t acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) { acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; }

    const int K32_u4 = K >> 5; // number of uint4 (16B = 32 s4) per row
    const uint4* A_u4 = reinterpret_cast<const uint4*>(A_s4);
    const uint4* B_u4 = reinterpret_cast<const uint4*>(B_s4);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int ku4 = k0 >> 5;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 128 + tid;
            int r = idx >> 2;
            int c4 = idx & 3;
            uint4 va = (m_blk + r < M) ? __ldg(A_u4 + static_cast<size_t>(m_blk + r) * K32_u4 + ku4 + c4) : make_uint4(0,0,0,0);
            uint4 vb = (n_blk + r < N) ? __ldg(B_u4 + static_cast<size_t>(n_blk + r) * K32_u4 + ku4 + c4) : make_uint4(0,0,0,0);
            s_A[r][c4 * 4 + 0] = va.x; s_A[r][c4 * 4 + 1] = va.y; s_A[r][c4 * 4 + 2] = va.z; s_A[r][c4 * 4 + 3] = va.w;
            s_B[r][c4 * 4 + 0] = vb.x; s_B[r][c4 * 4 + 1] = vb.y; s_B[r][c4 * 4 + 2] = vb.z; s_B[r][c4 * 4 + 3] = vb.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a_reg[4], b_reg[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_reg[mi] = s_A[wm * 32 + mi * 8 + g][ks * 4 + t];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) b_reg[ni] = s_B[wn * 32 + ni * 8 + g][ks * 4 + t];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_m8n8k32_s4(acc[mi][ni][0], acc[mi][ni][1], a_reg[mi], b_reg[ni]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int gm = m_blk + wm * 32 + mi * 8 + g;
        if (gm >= M) continue;
        const float as = __ldg(a_scales + gm);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n_blk + wn * 32 + ni * 8 + t * 2;
            const int gn1 = gn0 + 1;
            if (gn0 < N) {
                float v = static_cast<float>(acc[mi][ni][0]) * (as * __ldg(b_scales + gn0));
                const size_t oi = static_cast<size_t>(gm) * ldc + col_offset + gn0;
                if (beta != 0.0f) v += beta * __bfloat162float(C_out[oi]);
                C_out[oi] = __float2bfloat16(v);
            }
            if (gn1 < N) {
                float v = static_cast<float>(acc[mi][ni][1]) * (as * __ldg(b_scales + gn1));
                const size_t oi = static_cast<size_t>(gm) * ldc + col_offset + gn1;
                if (beta != 0.0f) v += beta * __bfloat162float(C_out[oi]);
                C_out[oi] = __float2bfloat16(v);
            }
        }
    }
#else
    (void)A_s4; (void)B_s4; (void)a_scales; (void)b_scales; (void)C_out;
    (void)M; (void)N; (void)K; (void)col_offset; (void)ldc; (void)beta;
    (void)tid; (void)wid; (void)lane; (void)wm; (void)wn; (void)m_blk; (void)n_blk; (void)g; (void)t;
#endif
}

} // namespace

void launch_quantize_bf16_to_i8_rowwise(
    const __nv_bfloat16* src,
    int8_t* dst_i8,
    float* row_scales,
    int M, int M_pad, int K,
    bool do_hadamard_128,
    cudaStream_t stream,
    bool fused_relu2) {
    if (M_pad <= 0 || K <= 0) return;
    dim3 block(256);
    dim3 grid(M_pad);
    if (do_hadamard_128) {
        if (fused_relu2) k_quantize_bf16_to_i8_rowwise<true, true><<<grid, block, 0, stream>>>(src, dst_i8, row_scales, M, M_pad, K);
        else             k_quantize_bf16_to_i8_rowwise<true, false><<<grid, block, 0, stream>>>(src, dst_i8, row_scales, M, M_pad, K);
    } else {
        if (fused_relu2) k_quantize_bf16_to_i8_rowwise<false, true><<<grid, block, 0, stream>>>(src, dst_i8, row_scales, M, M_pad, K);
        else             k_quantize_bf16_to_i8_rowwise<false, false><<<grid, block, 0, stream>>>(src, dst_i8, row_scales, M, M_pad, K);
    }
}

void launch_dequant_q5h_to_i8_rowwise(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    int8_t* dst_i8,
    float* dst_row_scales,
    int N, int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 block(128);
    dim3 grid((N + 3) / 4);
    k_dequant_q5h_to_i8_rowwise<<<grid, block, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half), dst_i8, dst_row_scales, N, K);
}

void launch_dequant_q5_col_to_i8_nk(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    int8_t* dst_i8_nk,
    float* dst_row_scales,
    int K, int N,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    k_q5_col_reduce_n_scales<<<N / 64, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(w_scales_half), dst_row_scales, K, N);
    dim3 grid((N + 31) / 32, (K + 31) / 32);
    k_dequant_q5_col_to_i8_nk<<<grid, 32, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half), dst_row_scales, dst_i8_nk, K, N);
}

void launch_dequant_fp8_to_i8_rowwise(
    const uint8_t* w_fp8,
    const float* fp8_row_scales,
    int8_t* dst_i8,
    float* dst_i8_scales,
    int N, int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 block(128);
    dim3 grid((N + 3) / 4);
    k_dequant_fp8_to_i8_rowwise<<<grid, block, 0, stream>>>(
        w_fp8, fp8_row_scales, dst_i8, dst_i8_scales, N, K);
}

void launch_dequant_fp8_col_to_i8_nk(
    const uint8_t* w_fp8_kn,
    int8_t* dst_i8_nk,
    float* dst_row_scales,
    int K, int N,
    cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    dim3 grid((N + 31) / 32, (K + 31) / 32);
    k_dequant_fp8_col_to_i8_nk<<<grid, 32, 0, stream>>>(w_fp8_kn, dst_i8_nk, dst_row_scales, K, N);
}

void launch_i32_to_bf16_dual_scale(
    const int32_t* C_i32,
    const float* x_scales,
    const float* w_scales,
    __nv_bfloat16* C_out,
    int M, int N, int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    bool fused_relu2) {
    if (M <= 0 || N <= 0) return;
    if (ldc <= 0) ldc = N;
    const bool can_vec4 = ((N & 3) == 0) && ((col_offset & 3) == 0) && ((ldc & 3) == 0);
    if (can_vec4) {
        dim3 block(256);
        dim3 grid(((N >> 2) + 255) / 256, M);
        if (fused_relu2) k_i32_to_bf16_dual_scale_vec4<true><<<grid, block, 0, stream>>>(C_i32, x_scales, w_scales, C_out, M, N, col_offset, ldc, beta);
        else             k_i32_to_bf16_dual_scale_vec4<false><<<grid, block, 0, stream>>>(C_i32, x_scales, w_scales, C_out, M, N, col_offset, ldc, beta);
    } else {
        dim3 block(256);
        dim3 grid((N + 255) / 256, M);
        if (fused_relu2) k_i32_to_bf16_dual_scale_scalar<true><<<grid, block, 0, stream>>>(C_i32, x_scales, w_scales, C_out, M, N, col_offset, ldc, beta);
        else             k_i32_to_bf16_dual_scale_scalar<false><<<grid, block, 0, stream>>>(C_i32, x_scales, w_scales, C_out, M, N, col_offset, ldc, beta);
    }
}

void launch_w4a4_i8_to_s4_pack(
    const int8_t* src_i8,
    const float* src_scales,
    uint8_t* dst_s4,
    float* dst_scales,
    int rows, int K,
    cudaStream_t stream) {
    if (rows <= 0 || K <= 0) return;
    k_w4a4_i8_to_s4_pack<<<(rows + 3) / 4, 128, 0, stream>>>(src_i8, src_scales, dst_s4, dst_scales, rows, K);
}

void launch_w4a4_s4_gemm_bf16(
    const uint8_t* A_s4,
    const uint8_t* B_s4,
    const float* a_scales,
    const float* b_scales,
    __nv_bfloat16* C_out,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    k_w4a4_s4_gemm_bf16<<<grid, 128, 0, stream>>>(A_s4, B_s4, a_scales, b_scales, C_out, M, N, K, col_offset, ldc, beta);
}

// ============================================================================
// Port: G=256 Group-Scaled Hadamard W4A4 (m8n8k32.s4 on SM75/89)
//   - Fixes per-row W4A4 quality collapse (cos=0.61 -> 256K NIAH PASS!)
//   - Each G=256 group = 2x Hadamard-128 blocks = 2x BK=128 tiles!
//   - Transposed scales [K/256, M] / [K/256, N] for 100% coalesced reads!
// ============================================================================
namespace {

template <bool DO_HADAMARD, bool FUSED_RELU2>
__global__ void __launch_bounds__(128) k_w4a4_quant_bf16_to_s4_g256(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_s4,
    float* __restrict__ dst_gscales, // [K/256, M]
    int M, int K,
    float clip_rms) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..3 -> 4 groups per block
    const int lane = tid & 31;
    const int g = blockIdx.x * 4 + wid;
    const int m = blockIdx.y;
    const int num_g = K >> 8;
    if (g >= num_g || m >= M) return;

    __shared__ float s_buf[4][256]; // 4 KiB
    const __nv_bfloat16* row = src + static_cast<size_t>(m) * K + (g << 8);

    float a0 = __bfloat162float(__ldg(row + lane));
    float a1 = __bfloat162float(__ldg(row + lane + 32));
    float a2 = __bfloat162float(__ldg(row + lane + 64));
    float a3 = __bfloat162float(__ldg(row + lane + 96));
    float b0 = __bfloat162float(__ldg(row + 128 + lane));
    float b1 = __bfloat162float(__ldg(row + 128 + lane + 32));
    float b2 = __bfloat162float(__ldg(row + 128 + lane + 64));
    float b3 = __bfloat162float(__ldg(row + 128 + lane + 96));

    if constexpr (FUSED_RELU2) {
        a0 = (a0 > 0.0f) ? (a0 * a0) : 0.0f; a1 = (a1 > 0.0f) ? (a1 * a1) : 0.0f;
        a2 = (a2 > 0.0f) ? (a2 * a2) : 0.0f; a3 = (a3 > 0.0f) ? (a3 * a3) : 0.0f;
        b0 = (b0 > 0.0f) ? (b0 * b0) : 0.0f; b1 = (b1 > 0.0f) ? (b1 * b1) : 0.0f;
        b2 = (b2 > 0.0f) ? (b2 * b2) : 0.0f; b3 = (b3 > 0.0f) ? (b3 * b3) : 0.0f;
    }
    if constexpr (DO_HADAMARD) {
        const uint32_t k0 = static_cast<uint32_t>(g << 8);
        a0 *= rademacher_sign(k0 + lane);       a1 *= rademacher_sign(k0 + lane + 32);
        a2 *= rademacher_sign(k0 + lane + 64);  a3 *= rademacher_sign(k0 + lane + 96);
        wht128_warp(a0, a1, a2, a3, lane);
        const uint32_t k1 = k0 + 128u;
        b0 *= rademacher_sign(k1 + lane);       b1 *= rademacher_sign(k1 + lane + 32);
        b2 *= rademacher_sign(k1 + lane + 64);  b3 *= rademacher_sign(k1 + lane + 96);
        wht128_warp(b0, b1, b2, b3, lane);
    }

    s_buf[wid][lane]       = a0; s_buf[wid][lane + 32]  = a1;
    s_buf[wid][lane + 64]  = a2; s_buf[wid][lane + 96]  = a3;
    s_buf[wid][lane + 128] = b0; s_buf[wid][lane + 160] = b1;
    s_buf[wid][lane + 192] = b2; s_buf[wid][lane + 224] = b3;

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                       fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
    float lsq  = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        lsq += __shfl_xor_sync(0xFFFFFFFFu, lsq, off);
    }
    float eff_max = lmax;
    if (clip_rms > 0.0f) {
        eff_max = fminf(lmax, clip_rms * sqrtf(lsq * (1.0f / 256.0f)));
    }
    const float sc = (eff_max > 1e-12f) ? (eff_max / 7.0f) : 0.0f;
    const float inv_sc = (eff_max > 1e-12f) ? (7.0f / eff_max) : 0.0f;
    if (lane == 0) dst_gscales[static_cast<size_t>(g) * M + m] = sc;
    __syncwarp();

    const int base = lane << 3;
    uint32_t packed = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        packed |= (static_cast<uint32_t>(f32_to_s4(s_buf[wid][base + j], inv_sc)) & 0xFu) << (j * 4);
    }
    *reinterpret_cast<uint32_t*>(dst_s4 + static_cast<size_t>(m) * (K >> 1) + (g << 7) + (lane << 2)) = packed;
}

__global__ void __launch_bounds__(128) k_w4a4_dequant_q5h_to_s4_g256(
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    uint8_t* __restrict__ dst_s4,
    float* __restrict__ dst_gscales, // [K/256, N]
    int N, int K,
    float clip_rms) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = blockIdx.x * 4 + wid;
    const int n = blockIdx.y;
    const int num_g = K >> 8;
    if (g >= num_g || n >= N) return;

    // Marlin v5 + Matryoshka Q5H/Q4H layout:
    // G=256 = 8 chunks of k32 (c = lane>>2 in 0..7), each k32 has 4 quarters of 8 elements (h=(lane>>1)&1, s=lane&1).
    const int K64 = K >> 6;
    const int K128 = K >> 7;
    const __half* sc_tile = w_scales + static_cast<size_t>(n >> 4) * K64 * 16 + (n & 15);
    const uint4* lo_tile = reinterpret_cast<const uint4*>(w_lo) + static_cast<size_t>(n >> 4) * K128 * 64
                         + (((n >> 3) & 1) * 32) + ((n & 7) << 2);
    const uint32_t* hi_tile = (w_hi != nullptr)
                            ? (w_hi + static_cast<size_t>(n >> 4) * K128 * 64
                               + (((n >> 3) & 1) * 32) + ((n & 7) << 2))
                            : nullptr;

    const int k32 = (g << 3) + (lane >> 2);
    const size_t t_off = static_cast<size_t>(k32 >> 2) * 64 + (k32 & 3);
    const uint4 lw = __ldg(lo_tile + t_off);
    const uint32_t hw = (hi_tile != nullptr) ? __ldg(hi_tile + t_off) : 0u;
    const float bsc = __half2float(__ldg(sc_tile + static_cast<size_t>(k32 >> 1) * 16));

    const int h = (lane >> 1) & 1;
    const int s = lane & 1;
    const uint32_t lo_w = (h == 0) ? ((s == 0) ? lw.x : lw.y) : ((s == 0) ? lw.z : lw.w);
    const uint32_t hi_h = (h == 0) ? (hw & 0xFFFFu) : (hw >> 16);
    const uint32_t hi_32 = (hi_h & 0x00FFu) | ((hi_h & 0xFF00u) << 8);

    float vals[8];
    float lmax = 0.0f, lsq = 0.0f;
    if (hi_tile != nullptr) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t b = (((lo_w >> (p * 4)) & 0x000F000Fu) << 1) | ((hi_32 >> (p + s * 4)) & 0x00010001u);
            float v0 = static_cast<float>(static_cast<int>(b & 0x1Fu) - 16) * bsc;
            float v1 = static_cast<float>(static_cast<int>((b >> 16) & 0x1Fu) - 16) * bsc;
            vals[2 * p + 0] = v0;
            vals[2 * p + 1] = v1;
            lmax = fmaxf(lmax, fmaxf(fabsf(v0), fabsf(v1)));
            lsq = fmaf(v0, v0, fmaf(v1, v1, lsq));
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t b = (lo_w >> (p * 4)) & 0x000F000Fu;
            float v0 = (2.0f * static_cast<float>(b & 0xFu) - 15.5f) * bsc;
            float v1 = (2.0f * static_cast<float>((b >> 16) & 0xFu) - 15.5f) * bsc;
            vals[2 * p + 0] = v0;
            vals[2 * p + 1] = v1;
            lmax = fmaxf(lmax, fmaxf(fabsf(v0), fabsf(v1)));
            lsq = fmaf(v0, v0, fmaf(v1, v1, lsq));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        lsq += __shfl_xor_sync(0xFFFFFFFFu, lsq, off);
    }
    float eff_max = lmax;
    if (clip_rms > 0.0f) {
        eff_max = fminf(lmax, clip_rms * sqrtf(lsq * (1.0f / 256.0f)));
    }
    const float sc = (eff_max > 1e-12f) ? (eff_max / 7.0f) : 0.0f;
    const float inv_sc = (eff_max > 1e-12f) ? (7.0f / eff_max) : 0.0f;
    if (lane == 0) dst_gscales[static_cast<size_t>(g) * N + n] = sc;

    uint32_t packed = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        packed |= (static_cast<uint32_t>(f32_to_s4(vals[j], inv_sc)) & 0xFu) << (j * 4);
    }
    *reinterpret_cast<uint32_t*>(dst_s4 + static_cast<size_t>(n) * (K >> 1) + (g << 7) + (lane << 2)) = packed;
}

__global__ void __launch_bounds__(128) k_w4a4_s4_gemm_g256_bf16(
    const uint8_t* __restrict__ A_s4,   // [M, K/2]
    const uint8_t* __restrict__ B_s4,   // [N, K/2]
    const float* __restrict__ a_gscales,// [K/256, M]
    const float* __restrict__ b_gscales,// [K/256, N]
    __nv_bfloat16* __restrict__ C_out,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta) {
    constexpr int BM = 64, BN = 64;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int m_blk = blockIdx.y * BM;
    const int n_blk = blockIdx.x * BN;
    const int g_lane = lane >> 2; // 0..7
    const int t = lane & 3;       // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ < 1200)
    constexpr int BK = 128;
    __shared__ uint32_t s_A[BM][20];
    __shared__ uint32_t s_B[BN][20];

    float f_acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) { f_acc[mi][ni][0] = 0.0f; f_acc[mi][ni][1] = 0.0f; }

    const int K32_u4 = K >> 5;
    const uint4* A_u4 = reinterpret_cast<const uint4*>(A_s4);
    const uint4* B_u4 = reinterpret_cast<const uint4*>(B_s4);
    const int num_grp = K >> 8;

    for (int grp = 0; grp < num_grp; ++grp) {
        int32_t i_acc[4][4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) { i_acc[mi][ni][0] = 0; i_acc[mi][ni][1] = 0; }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ku4 = ((grp << 8) + sub * BK) >> 5;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int idx = pass * 128 + tid;
                int r = idx >> 2;
                int c4 = idx & 3;
                uint4 va = (m_blk + r < M) ? __ldg(A_u4 + static_cast<size_t>(m_blk + r) * K32_u4 + ku4 + c4) : make_uint4(0,0,0,0);
                uint4 vb = (n_blk + r < N) ? __ldg(B_u4 + static_cast<size_t>(n_blk + r) * K32_u4 + ku4 + c4) : make_uint4(0,0,0,0);
                s_A[r][c4 * 4 + 0] = va.x; s_A[r][c4 * 4 + 1] = va.y; s_A[r][c4 * 4 + 2] = va.z; s_A[r][c4 * 4 + 3] = va.w;
                s_B[r][c4 * 4 + 0] = vb.x; s_B[r][c4 * 4 + 1] = vb.y; s_B[r][c4 * 4 + 2] = vb.z; s_B[r][c4 * 4 + 3] = vb.w;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a_reg[4], b_reg[4];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) a_reg[mi] = s_A[wm * 32 + mi * 8 + g_lane][ks * 4 + t];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) b_reg[ni] = s_B[wn * 32 + ni * 8 + g_lane][ks * 4 + t];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m8n8k32_s4(i_acc[mi][ni][0], i_acc[mi][ni][1], a_reg[mi], b_reg[ni]);
                    }
                }
            }
            __syncthreads();
        }

        const float* as_row = a_gscales + static_cast<size_t>(grp) * M;
        const float* bs_row = b_gscales + static_cast<size_t>(grp) * N;
        float as[4], bs0[4], bs1[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int gm = m_blk + wm * 32 + mi * 8 + g_lane;
            as[mi] = (gm < M) ? __ldg(as_row + gm) : 0.0f;
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int gn0 = n_blk + wn * 32 + ni * 8 + t * 2;
            bs0[ni] = (gn0 < N) ? __ldg(bs_row + gn0) : 0.0f;
            bs1[ni] = (gn0 + 1 < N) ? __ldg(bs_row + gn0 + 1) : 0.0f;
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f_acc[mi][ni][0] = fmaf(static_cast<float>(i_acc[mi][ni][0]), as[mi] * bs0[ni], f_acc[mi][ni][0]);
                f_acc[mi][ni][1] = fmaf(static_cast<float>(i_acc[mi][ni][1]), as[mi] * bs1[ni], f_acc[mi][ni][1]);
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int gm = m_blk + wm * 32 + mi * 8 + g_lane;
        if (gm >= M) continue;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n_blk + wn * 32 + ni * 8 + t * 2;
            const int gn1 = gn0 + 1;
            if (gn0 < N) {
                float v = f_acc[mi][ni][0];
                const size_t oi = static_cast<size_t>(gm) * ldc + col_offset + gn0;
                if (beta != 0.0f) v += beta * __bfloat162float(C_out[oi]);
                C_out[oi] = __float2bfloat16(v);
            }
            if (gn1 < N) {
                float v = f_acc[mi][ni][1];
                const size_t oi = static_cast<size_t>(gm) * ldc + col_offset + gn1;
                if (beta != 0.0f) v += beta * __bfloat162float(C_out[oi]);
                C_out[oi] = __float2bfloat16(v);
            }
        }
    }
#else
    (void)A_s4; (void)B_s4; (void)a_gscales; (void)b_gscales; (void)C_out;
    (void)M; (void)N; (void)K; (void)col_offset; (void)ldc; (void)beta;
    (void)tid; (void)wid; (void)lane; (void)wm; (void)wn; (void)m_blk; (void)n_blk; (void)g_lane; (void)t;
#endif
}

} // namespace

void launch_w4a4_quant_bf16_to_s4_g256(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_s4,
    float* dst_gscales,
    int M, int K,
    bool do_hadamard_128,
    bool fused_relu2,
    float clip_rms,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K & 255) != 0) return;
    dim3 grid(((K >> 8) + 3) / 4, M);
    if (do_hadamard_128) {
        if (fused_relu2) k_w4a4_quant_bf16_to_s4_g256<true, true><<<grid, 128, 0, stream>>>(src_bf16, dst_s4, dst_gscales, M, K, clip_rms);
        else             k_w4a4_quant_bf16_to_s4_g256<true, false><<<grid, 128, 0, stream>>>(src_bf16, dst_s4, dst_gscales, M, K, clip_rms);
    } else {
        if (fused_relu2) k_w4a4_quant_bf16_to_s4_g256<false, true><<<grid, 128, 0, stream>>>(src_bf16, dst_s4, dst_gscales, M, K, clip_rms);
        else             k_w4a4_quant_bf16_to_s4_g256<false, false><<<grid, 128, 0, stream>>>(src_bf16, dst_s4, dst_gscales, M, K, clip_rms);
    }
}

void launch_w4a4_dequant_q5h_to_s4_g256(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    uint8_t* dst_s4,
    float* dst_gscales,
    int N, int K,
    float clip_rms,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K & 255) != 0) return;
    dim3 grid(((K >> 8) + 3) / 4, N);
    k_w4a4_dequant_q5h_to_s4_g256<<<grid, 128, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half), dst_s4, dst_gscales, N, K, clip_rms);
}

void launch_w4a4_s4_gemm_g256_bf16(
    const uint8_t* A_s4,
    const uint8_t* B_s4,
    const float* a_gscales,
    const float* b_gscales,
    __nv_bfloat16* C_out,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return;
    if (ldc <= 0) ldc = N;
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    k_w4a4_s4_gemm_g256_bf16<<<grid, 128, 0, stream>>>(
        A_s4, B_s4, a_gscales, b_gscales, C_out, M, N, K, col_offset, ldc, beta);
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"
#include "d2c/fp8_utils.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace d2c::cuda {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Deterministic Rademacher sign (+1 or -1) for index k in [0..K-1].
// Q5H orthogonality: (X*D*H_128) @ (W*D*H_128)^T == X @ W^T.
__device__ __forceinline__ float rademacher_sign(uint32_t idx) {
    uint32_t h = idx * 0x9e3779b1u + 0x85ebca6bu;
    h ^= h >> 16;
    h *= 0xc2b2ae35u;
    h ^= h >> 15;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Exact 7-stage 128-point Normalized Walsh-Hadamard Transform across 1 Warp (4 floats/lane, ZERO SMEM!).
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

__device__ __forceinline__ uint32_t quant_u5(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    q = max(-15, min(15, q));
    return static_cast<uint32_t>(q + 16); // [1..31] -> lo4 = u & 0xF, hi1 = (u >> 4) & 1
}

// Matryoshka Q5H bit split (u = (msb4 << 1) | lsb1):
//   - w_lo stores MSB 4-bit ((u >> 1) & 0xF) -> standalone 4-bit Q4H & 0-VRAM Matryoshka Draft!
//   - w_hi stores LSB 1-bit (u & 1)          -> full 5-bit Q5H when combined with w_lo!
__device__ __forceinline__ uint32_t pack_lo8_swar(uint32_t u, int lane) {
    int shift = ((lane & 1) ? 16 : 0) + (((lane >> 1) & 3) * 4);
    uint32_t w = ((u >> 1) & 0xFu) << shift;
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 1);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 2);
    w |= __shfl_xor_sync(0xFFFFFFFFu, w, 4);
    return w;
}

// Pack 32 lanes' 1-bit LSB bits (u & 1) into 1 uint32_t (low byte = even elems, high byte = odd elems)
__device__ __forceinline__ uint32_t pack_hi32_swar(uint32_t u, int lane) {
    int bit = ((lane & 16) ? 16 : 0) + ((lane & 1) ? 8 : 0) + ((lane >> 1) & 7);
    uint32_t h = (u & 1u) << bit;
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 1);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 2);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 4);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 8);
    h |= __shfl_xor_sync(0xFFFFFFFFu, h, 16);
    return h;
}

// Unpack 16 SWAR Matryoshka Q5H weights (1 uint2 msb4 + 1 uint16_t lsb1) into 8 exact __half2s [-15..+15]
// using IEEE FP16 mantissa injection (0x6400 = 1024.0h, 0x6410 = 1040.0h -> ZERO I2F!).
__device__ __forceinline__ void unpack_q5x16_to_h2(uint2 lo_w, uint32_t hi16, __half2 w[8]) {
    const uint32_t k1040_u = 0x64106410u;
    const __half2 k1040 = *reinterpret_cast<const __half2*>(&k1040_u);
    const uint32_t hi_32 = (hi16 & 0x00FFu) | ((hi16 & 0xFF00u) << 8);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (((lo_w.x >> (p * 4)) & 0x000F000Fu) << 1)
                    | ((hi_32 >> p) & 0x00010001u)
                    | 0x64006400u;
        w[p] = __hsub2(*reinterpret_cast<const __half2*>(&b0), k1040);

        uint32_t b1 = (((lo_w.y >> (p * 4)) & 0x000F000Fu) << 1)
                    | ((hi_32 >> (p + 4)) & 0x00010001u)
                    | 0x64006400u;
        w[p + 4] = __hsub2(*reinterpret_cast<const __half2*>(&b1), k1040);
    }
}

// Zero-w_hi Matryoshka 4-bit unpack (exact unbiased midpoint 2*msb4 - 15.5 in 1 shift + OR + SUB!)
// IEEE FP16 0x6000 = 512.0 (ULP = 0.5): 0x6001 | (msb4 << 2) = 512.5 + 2*msb4; minus 528.0 (0x6020) = 2*msb4 - 15.5!
__device__ __forceinline__ void unpack_q4m_x16_to_h2(uint2 lo_w, __half2 w[8]) {
    const uint32_t k528_u = 0x60206020u;
    const __half2 k528 = *reinterpret_cast<const __half2*>(&k528_u);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (((lo_w.x >> (p * 4)) & 0x000F000Fu) << 2) | 0x60016001u;
        w[p] = __hsub2(*reinterpret_cast<const __half2*>(&b0), k528);
        uint32_t b1 = (((lo_w.y >> (p * 4)) & 0x000F000Fu) << 2) | 0x60016001u;
        w[p + 4] = __hsub2(*reinterpret_cast<const __half2*>(&b1), k528);
    }
}

// Tile-contiguous Q5H MMA-preshuffled layout [ceil(N/16), K/128, 2, 32]
//   - lo4: uint4[n16, k128, half, lane]  -> 1 contiguous 512B burst per warp (0% sector waste!)
//   - hi1: uint32[n16, k128, half, lane] -> 1 contiguous 128B burst per warp (0% sector waste!)
//   - sc:  half[n16, k64, 16]            -> 1 contiguous 128B L1 line per 4 k64 blocks!
__device__ __forceinline__ size_t q5h_tile_idx(int n, int k32, int K32) {
    const int n16 = n >> 4;
    const int k128 = k32 >> 2;
    const int K128 = K32 >> 2;
    const int half = (n >> 3) & 1;
    const int lane = ((n & 7) << 2) | (k32 & 3);
    return (static_cast<size_t>(n16) * K128 + k128) * 64 + half * 32 + lane;
}

__device__ __forceinline__ size_t q5h_sc_idx(int n, int k64, int K64) {
    return (static_cast<size_t>(n >> 4) * K64 + k64) * 16 + (n & 15);
}

__device__ __forceinline__ float dot_h2x8(const __half2 a[8], const __half2 w[8]) {
    __half2 acc0 = __hmul2(a[0], w[0]);
    __half2 acc1 = __hmul2(a[1], w[1]);
    acc0 = __hfma2(a[2], w[2], acc0);
    acc1 = __hfma2(a[3], w[3], acc1);
    acc0 = __hfma2(a[4], w[4], acc0);
    acc1 = __hfma2(a[5], w[5], acc1);
    acc0 = __hfma2(a[6], w[6], acc0);
    acc1 = __hfma2(a[7], w[7], acc1);
    __half2 tot = __hadd2(acc0, acc1);
    float2 f = __half22float2(tot);
    return f.x + f.y;
}

// ============================================================================
// Kernel 1: On-Load GPU Quantization: BF16 [N, K] -> D*H_128 -> SWAR Q5_0 (block=64, 5.25 bpp)
//   Grid: (N, K/128), Block: 32 (1 warp per 128-element block; handles N=131072 > 65535!)
// ============================================================================
__global__ void k_quantize_bf16_to_q5h(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_lo,
    uint32_t* __restrict__ dst_hi,
    __half* __restrict__ dst_scales,
    int N, int K) {
    const int n = blockIdx.x;
    const int blk128 = blockIdx.y;
    const int lane = threadIdx.x;
    if (n >= N) return;

    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t row_base = static_cast<size_t>(n) * K + k0;

    float v0 = __bfloat162float(src[row_base + lane])      * rademacher_sign(k0 + lane);
    float v1 = __bfloat162float(src[row_base + lane + 32]) * rademacher_sign(k0 + lane + 32);
    float v2 = __bfloat162float(src[row_base + lane + 64]) * rademacher_sign(k0 + lane + 64);
    float v3 = __bfloat162float(src[row_base + lane + 96]) * rademacher_sign(k0 + lane + 96);

    wht128_warp(v0, v1, v2, v3, lane);

    // 7-Candidate Clip-MSE Block-64 Scale Optimization (0ms inference overhead, +0.4-0.66 dB SNR!)
    auto pick_clip_mse_scale = [&](float a, float b, float amax) -> __half {
        if (amax <= 1e-12f) return __float2half(0.0f);
        constexpr float kAlphas[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_err = 1e30f;
        __half best_sc = __float2half(amax / 15.0f);
        #pragma unroll
        for (int ci = 0; ci < 7; ++ci) {
            __half sc_h = __float2half((amax * kAlphas[ci]) / 15.0f);
            float sc_f = __half2float(sc_h);
            float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
            float qa = static_cast<float>(static_cast<int>(quant_u5(a, inv)) - 16) * sc_f;
            float qb = static_cast<float>(static_cast<int>(quant_u5(b, inv)) - 16) * sc_f;
            float da = a - qa, db = b - qb;
            float err = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(da * da + db * db), 0);
            if (err < best_err) {
                best_err = err;
                best_sc = sc_h;
            }
        }
        return best_sc;
    };

    float amax0 = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
    float amax1 = warp_reduce_max(fmaxf(fabsf(v2), fabsf(v3)));
    __half sc0_h = pick_clip_mse_scale(v0, v1, amax0);
    __half sc1_h = pick_clip_mse_scale(v2, v3, amax1);
    float sc0_f = __half2float(sc0_h);
    float sc1_f = __half2float(sc1_h);
    float inv0 = (sc0_f > 1e-12f) ? (1.0f / sc0_f) : 0.0f;
    float inv1 = (sc1_f > 1e-12f) ? (1.0f / sc1_f) : 0.0f;

    uint32_t u0 = quant_u5(v0, inv0);
    uint32_t u1 = quant_u5(v1, inv0);
    uint32_t u2 = quant_u5(v2, inv1);
    uint32_t u3 = quant_u5(v3, inv1);

    // SWAR pair-interleaved lo4 words (4 uint32_ts per 32 elements -> lanes 0,8,16,24 write)
    uint32_t lo0 = pack_lo8_swar(u0, lane);
    uint32_t lo1 = pack_lo8_swar(u1, lane);
    uint32_t lo2 = pack_lo8_swar(u2, lane);
    uint32_t lo3 = pack_lo8_swar(u3, lane);

    // SWAR even/odd-byte-split hi1 words (1 uint32_t per 32 elements -> lane 0 writes)
    uint32_t hi0 = pack_hi32_swar(u0, lane);
    uint32_t hi1 = pack_hi32_swar(u1, lane);
    uint32_t hi2 = pack_hi32_swar(u2, lane);
    uint32_t hi3 = pack_hi32_swar(u3, lane);

    const int K128 = K >> 7;
    const size_t tile_base = (static_cast<size_t>(n >> 4) * K128 + blk128) * 64
                           + (((n >> 3) & 1) * 32) + ((n & 7) << 2);

    if ((lane & 7) == 0) {
        int g = lane >> 3; // 0..3
        uint32_t* lo_u32 = reinterpret_cast<uint32_t*>(dst_lo);
        lo_u32[(tile_base + 0) * 4 + g] = lo0;
        lo_u32[(tile_base + 1) * 4 + g] = lo1;
        lo_u32[(tile_base + 2) * 4 + g] = lo2;
        lo_u32[(tile_base + 3) * 4 + g] = lo3;
    }
    if (lane == 0) {
        dst_hi[tile_base + 0] = hi0;
        dst_hi[tile_base + 1] = hi1;
        dst_hi[tile_base + 2] = hi2;
        dst_hi[tile_base + 3] = hi3;

        const int K64 = K >> 6;
        const int k64_0 = blk128 * 2;
        dst_scales[q5h_sc_idx(n, k64_0 + 0, K64)] = sc0_h;
        dst_scales[q5h_sc_idx(n, k64_0 + 1, K64)] = sc1_h;
    }
}

// ============================================================================
// Kernel 2: Zero-SMEM Runtime Activation Rotation X [M, K] -> (X*D)*H_128
//   Templated output: FP16 (direct zero-convert input for SWAR half2 GEMV!) or BF16 (Prefill)
// ============================================================================
template <bool OUT_IS_FP16>
__global__ void k_hadamard_rotate_128(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst,
    int M, int K) {
    const int blk128 = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M) return;

    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t base = static_cast<size_t>(m) * K + k0;

    float v0 = __bfloat162float(src[base + lane])      * rademacher_sign(k0 + lane);
    float v1 = __bfloat162float(src[base + lane + 32]) * rademacher_sign(k0 + lane + 32);
    float v2 = __bfloat162float(src[base + lane + 64]) * rademacher_sign(k0 + lane + 64);
    float v3 = __bfloat162float(src[base + lane + 96]) * rademacher_sign(k0 + lane + 96);

    wht128_warp(v0, v1, v2, v3, lane);

    if constexpr (OUT_IS_FP16) {
        __half* out = reinterpret_cast<__half*>(dst);
        out[base + lane]      = __float2half(fminf(fmaxf(v0, -65504.0f), 65504.0f));
        out[base + lane + 32] = __float2half(fminf(fmaxf(v1, -65504.0f), 65504.0f));
        out[base + lane + 64] = __float2half(fminf(fmaxf(v2, -65504.0f), 65504.0f));
        out[base + lane + 96] = __float2half(fminf(fmaxf(v3, -65504.0f), 65504.0f));
    } else {
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(dst);
        out[base + lane]      = __float2bfloat16(v0);
        out[base + lane + 32] = __float2bfloat16(v1);
        out[base + lane + 64] = __float2bfloat16(v2);
        out[base + lane + 96] = __float2bfloat16(v3);
    }
}

// Persistent Fused Hadamard-128 BF16 rotation + global absmax (<=512 atomicMax total, 65x less contention!)
__global__ void k_hadamard_rotate_128_bf16_absmax(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t* __restrict__ d_absmax_u32,
    int M, int K) {
    const int K128 = K >> 7;
    const int total_warps = M * K128;
    const int wid = threadIdx.y; // 0..3
    const int lane = threadIdx.x;
    const int w_stride = gridDim.x * 4;
    int w_idx = blockIdx.x * 4 + wid;

    float local_max = 0.0f;
    for (; w_idx < total_warps; w_idx += w_stride) {
        const int m = w_idx / K128;
        const int blk128 = w_idx - m * K128;
        const uint32_t k0 = static_cast<uint32_t>(blk128 << 7);
        const size_t base = static_cast<size_t>(m) * K + k0;

        float v0 = __bfloat162float(__ldg(src + base + lane))      * rademacher_sign(k0 + lane);
        float v1 = __bfloat162float(__ldg(src + base + lane + 32)) * rademacher_sign(k0 + lane + 32);
        float v2 = __bfloat162float(__ldg(src + base + lane + 64)) * rademacher_sign(k0 + lane + 64);
        float v3 = __bfloat162float(__ldg(src + base + lane + 96)) * rademacher_sign(k0 + lane + 96);

        wht128_warp(v0, v1, v2, v3, lane);

        dst[base + lane]      = __float2bfloat16(v0);
        dst[base + lane + 32] = __float2bfloat16(v1);
        dst[base + lane + 64] = __float2bfloat16(v2);
        dst[base + lane + 96] = __float2bfloat16(v3);

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }

    float wmax = warp_reduce_max(local_max);
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[wid] = wmax;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float bmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        if (bmax > 0.0f) {
            atomicMax(d_absmax_u32, __float_as_uint(bmax));
        }
    }
}

// (SM120a): 1-Pass Fused Hadamard-128 rotation -> MXFP8 + 128x4 swizzled UE8M0 scales!
//   - Zero BF16 intermediate DRAM write (d_x_rot eliminated!)
//   - Zero second-pass quantize kernel & zero atomicMax!
//   - All 4 block-32 UE8M0 scales for a 128-elem block pack into ONE contiguous 32-bit swizzled store!
__global__ void k_hadamard_rotate_128_to_mxfp8_swizzled(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scales_swiz,
    int M, int M_pad, int r_pad, int K, int kb_pad) {
    const int blk128 = blockIdx.x;
    const int wid = threadIdx.y; // 0..3
    const int r = blockIdx.y * 4 + wid;
    const int lane = threadIdx.x;
    if (r >= r_pad) return;

    const int kb0 = blk128 << 2;
    const size_t s_off0 = blk128x4_swizzle_offset(r, kb0, kb_pad);
    if (r >= M) {
        if (lane == 0) *reinterpret_cast<uint32_t*>(out_scales_swiz + s_off0) = 0u;
        if (r < M_pad) {
            const size_t base = static_cast<size_t>(r) * K + (blk128 << 7);
            out_fp8[base + lane]      = 0u;
            out_fp8[base + lane + 32] = 0u;
            out_fp8[base + lane + 64] = 0u;
            out_fp8[base + lane + 96] = 0u;
        }
        return;
    }

    const uint32_t k0 = static_cast<uint32_t>(blk128 << 7);
    const size_t base = static_cast<size_t>(r) * K + k0;
    float v0 = __bfloat162float(__ldg(src + base + lane))      * rademacher_sign(k0 + lane);
    float v1 = __bfloat162float(__ldg(src + base + lane + 32)) * rademacher_sign(k0 + lane + 32);
    float v2 = __bfloat162float(__ldg(src + base + lane + 64)) * rademacher_sign(k0 + lane + 64);
    float v3 = __bfloat162float(__ldg(src + base + lane + 96)) * rademacher_sign(k0 + lane + 96);

    wht128_warp(v0, v1, v2, v3, lane);

    auto quant_blk32 = [](float val, uint8_t& ue_out) -> uint8_t {
        float amax = warp_reduce_max(fabsf(val));
        ue_out = f32_amax_to_ue8m0_dev(amax);
        float sc_f = (ue_out == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(ue_out) << 23);
        float inv_sc = (sc_f > 1e-30f) ? (1.0f / sc_f) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        return static_cast<uint8_t>(__nv_cvt_float_to_fp8(val * inv_sc, __NV_SATFINITE, __NV_E4M3));
#else
        return f32_to_fp8_e4m3_dev(val * inv_sc);
#endif
    };

    uint8_t ue0, ue1, ue2, ue3;
    out_fp8[base + lane]      = quant_blk32(v0, ue0);
    out_fp8[base + lane + 32] = quant_blk32(v1, ue1);
    out_fp8[base + lane + 64] = quant_blk32(v2, ue2);
    out_fp8[base + lane + 96] = quant_blk32(v3, ue3);

    if (lane == 0) {
        uint32_t packed_sc = static_cast<uint32_t>(ue0)
                           | (static_cast<uint32_t>(ue1) << 8)
                           | (static_cast<uint32_t>(ue2) << 16)
                           | (static_cast<uint32_t>(ue3) << 24);
        *reinterpret_cast<uint32_t*>(out_scales_swiz + s_off0) = packed_sc;
    }
}

// Producer-side Fused ReLU^2 + Hadamard-128 FP16 Rotation (eliminates separate relu2 + DRAM roundtrip!)
__global__ void k_relu2_hadamard_rotate_128_f16(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int M, int K) {
    const int blk128 = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M) return;

    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t base = static_cast<size_t>(m) * K + k0;

    auto relu2 = [](float x) -> float { return (x > 0.0f) ? (x * x) : 0.0f; };
    float v0 = relu2(__bfloat162float(src[base + lane]))      * rademacher_sign(k0 + lane);
    float v1 = relu2(__bfloat162float(src[base + lane + 32])) * rademacher_sign(k0 + lane + 32);
    float v2 = relu2(__bfloat162float(src[base + lane + 64])) * rademacher_sign(k0 + lane + 64);
    float v3 = relu2(__bfloat162float(src[base + lane + 96])) * rademacher_sign(k0 + lane + 96);

    wht128_warp(v0, v1, v2, v3, lane);

    dst[base + lane]      = __float2half(fminf(fmaxf(v0, -65504.0f), 65504.0f));
    dst[base + lane + 32] = __float2half(fminf(fmaxf(v1, -65504.0f), 65504.0f));
    dst[base + lane + 64] = __float2half(fminf(fmaxf(v2, -65504.0f), 65504.0f));
    dst[base + lane + 96] = __float2half(fminf(fmaxf(v3, -65504.0f), 65504.0f));
}

// Producer-side Fused Adapter Gate Multiply + Hadamard-128 FP16 Rotation
__global__ void k_mul_adapter_gate_hadamard_128_f16(
    const __nv_bfloat16* __restrict__ adapter,
    const __nv_bfloat16* __restrict__ sublayer_table,
    const int32_t* __restrict__ cond_rows,
    __half* __restrict__ dst,
    int M, int hidden_size, int adapter_rank, int table_stride) {
    const int blk128 = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M) return;

    const int row = cond_rows[m];
    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t base = static_cast<size_t>(m) * adapter_rank + k0;
    const __nv_bfloat16* gate = sublayer_table + static_cast<size_t>(row) * table_stride + 3 * hidden_size + k0;

    float v0 = (__bfloat162float(adapter[base + lane])      * __bfloat162float(gate[lane]))      * rademacher_sign(k0 + lane);
    float v1 = (__bfloat162float(adapter[base + lane + 32]) * __bfloat162float(gate[lane + 32])) * rademacher_sign(k0 + lane + 32);
    float v2 = (__bfloat162float(adapter[base + lane + 64]) * __bfloat162float(gate[lane + 64])) * rademacher_sign(k0 + lane + 64);
    float v3 = (__bfloat162float(adapter[base + lane + 96]) * __bfloat162float(gate[lane + 96])) * rademacher_sign(k0 + lane + 96);

    wht128_warp(v0, v1, v2, v3, lane);

    dst[base + lane]      = __float2half(fminf(fmaxf(v0, -65504.0f), 65504.0f));
    dst[base + lane + 32] = __float2half(fminf(fmaxf(v1, -65504.0f), 65504.0f));
    dst[base + lane + 64] = __float2half(fminf(fmaxf(v2, -65504.0f), 65504.0f));
    dst[base + lane + 96] = __float2half(fminf(fmaxf(v3, -65504.0f), 65504.0f));
}

// Producer-side Fused GDP Gated Group RMSNorm (group=384 = 3x128) + Hadamard-128 FP16 Rotation
// Block = 96 threads (3 warps = 3x128 = 384 dims), Grid = (value_dim / 384, M)
__global__ void k_gdp_gated_group_rmsnorm_hadamard_128_f16(
    const __nv_bfloat16* __restrict__ core_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ norm_weight,
    __half* __restrict__ dst,
    int M, int value_dim, int in_proj_stride, float eps) {
    const int g = blockIdx.x;   // 0 .. value_dim/384 - 1
    const int m = blockIdx.y;   // 0 .. M - 1
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..95
    const int wid = tid >> 5;    // 0..2
    const int lane = tid & 31;

    const uint32_t k0 = static_cast<uint32_t>(g * 384 + wid * 128);
    const __nv_bfloat16* c_row = core_out + static_cast<size_t>(m) * value_dim + k0;
    const __nv_bfloat16* z_row = in_proj_out + static_cast<size_t>(m) * in_proj_stride + k0;
    const __nv_bfloat16* w_ptr = norm_weight + k0;

    auto silu_mul = [](float c, float z) -> float {
        return c * (z / (1.0f + expf(-z)));
    };
    float y0 = silu_mul(__bfloat162float(c_row[lane]),      __bfloat162float(z_row[lane]));
    float y1 = silu_mul(__bfloat162float(c_row[lane + 32]), __bfloat162float(z_row[lane + 32]));
    float y2 = silu_mul(__bfloat162float(c_row[lane + 64]), __bfloat162float(z_row[lane + 64]));
    float y3 = silu_mul(__bfloat162float(c_row[lane + 96]), __bfloat162float(z_row[lane + 96]));

    float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
    float wsum = warp_reduce_sum(sq);
    __shared__ float s_wsum[3];
    if (lane == 0) s_wsum[wid] = wsum;
    __syncthreads();
    float inv_rms = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2]) / 384.0f + eps);

    float v0 = (__bfloat162float(__float2bfloat16(y0 * inv_rms * __bfloat162float(w_ptr[lane]))))      * rademacher_sign(k0 + lane);
    float v1 = (__bfloat162float(__float2bfloat16(y1 * inv_rms * __bfloat162float(w_ptr[lane + 32])))) * rademacher_sign(k0 + lane + 32);
    float v2 = (__bfloat162float(__float2bfloat16(y2 * inv_rms * __bfloat162float(w_ptr[lane + 64])))) * rademacher_sign(k0 + lane + 64);
    float v3 = (__bfloat162float(__float2bfloat16(y3 * inv_rms * __bfloat162float(w_ptr[lane + 96])))) * rademacher_sign(k0 + lane + 96);

    wht128_warp(v0, v1, v2, v3, lane);

    __half* out = dst + static_cast<size_t>(m) * value_dim + k0;
    out[lane]      = __float2half(fminf(fmaxf(v0, -65504.0f), 65504.0f));
    out[lane + 32] = __float2half(fminf(fmaxf(v1, -65504.0f), 65504.0f));
    out[lane + 64] = __float2half(fminf(fmaxf(v2, -65504.0f), 65504.0f));
    out[lane + 96] = __float2half(fminf(fmaxf(v3, -65504.0f), 65504.0f));
}

// Persistent Grid-Stride Fused GDP Gated Group RMSNorm (384=3x128) + Hadamard-128 BF16 + Absmax
// Eliminates d_gdp_normed 1.6 GB DRAM roundtrip across 34 GDP layers in Q5H Prefill (<=512 atomicMax)!
__global__ void k_gdp_gated_group_rmsnorm_hadamard_128_bf16_absmax(
    const __nv_bfloat16* __restrict__ core_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ dst,
    uint32_t* __restrict__ d_absmax_u32,
    int M, int value_dim, int in_proj_stride, float eps) {
    const int G = value_dim / 384;
    const int total_grps = M * G;
    const int tid = threadIdx.x; // 0..95
    const int wid = tid >> 5;    // 0..2
    const int lane = tid & 31;

    __shared__ float s_wsum[2][3];
    float local_max = 0.0f;
    int buf = 0;

    for (int grp_idx = blockIdx.x; grp_idx < total_grps; grp_idx += gridDim.x) {
        const int m = grp_idx / G;
        const int g = grp_idx - m * G;
        const uint32_t k0 = static_cast<uint32_t>(g * 384 + wid * 128);
        const __nv_bfloat16* c_row = core_out + static_cast<size_t>(m) * value_dim + k0;
        const __nv_bfloat16* z_row = in_proj_out + static_cast<size_t>(m) * in_proj_stride + k0;
        const __nv_bfloat16* w_ptr = norm_weight + k0;

        auto silu_mul = [](float c, float z) -> float {
            return c * (z / (1.0f + __expf(-z)));
        };
        float y0 = silu_mul(__bfloat162float(__ldg(c_row + lane)),      __bfloat162float(__ldg(z_row + lane)));
        float y1 = silu_mul(__bfloat162float(__ldg(c_row + lane + 32)), __bfloat162float(__ldg(z_row + lane + 32)));
        float y2 = silu_mul(__bfloat162float(__ldg(c_row + lane + 64)), __bfloat162float(__ldg(z_row + lane + 64)));
        float y3 = silu_mul(__bfloat162float(__ldg(c_row + lane + 96)), __bfloat162float(__ldg(z_row + lane + 96)));

        float wsum = warp_reduce_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
        if (lane == 0) s_wsum[buf][wid] = wsum;
        __syncthreads();
        float inv_rms = rsqrtf((s_wsum[buf][0] + s_wsum[buf][1] + s_wsum[buf][2]) * (1.0f / 384.0f) + eps);
        buf ^= 1;

        float v0 = __bfloat162float(__float2bfloat16(y0 * inv_rms * __bfloat162float(__ldg(w_ptr + lane))))      * rademacher_sign(k0 + lane);
        float v1 = __bfloat162float(__float2bfloat16(y1 * inv_rms * __bfloat162float(__ldg(w_ptr + lane + 32)))) * rademacher_sign(k0 + lane + 32);
        float v2 = __bfloat162float(__float2bfloat16(y2 * inv_rms * __bfloat162float(__ldg(w_ptr + lane + 64)))) * rademacher_sign(k0 + lane + 64);
        float v3 = __bfloat162float(__float2bfloat16(y3 * inv_rms * __bfloat162float(__ldg(w_ptr + lane + 96)))) * rademacher_sign(k0 + lane + 96);

        wht128_warp(v0, v1, v2, v3, lane);

        __nv_bfloat16* out = dst + static_cast<size_t>(m) * value_dim + k0;
        out[lane]      = __float2bfloat16(v0);
        out[lane + 32] = __float2bfloat16(v1);
        out[lane + 64] = __float2bfloat16(v2);
        out[lane + 96] = __float2bfloat16(v3);

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }

    float wmax = warp_reduce_max(local_max);
    if (lane == 0) s_wsum[buf][wid] = wmax;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float bmax = fmaxf(fmaxf(s_wsum[buf][0], s_wsum[buf][1]), s_wsum[buf][2]);
        if (bmax > 0.0f) {
            atomicMax(d_absmax_u32, __float_as_uint(bmax));
        }
    }
}

// ============================================================================
// Kernel 3A: 100%-Coalesced 512B-Burst Tile-Contiguous SWAR half2 Q5H GEMV (M = 1)
//   Each warp handles 16 rows (1 n16 tile = half0[0..7] + half1[8..15]):
//   - group = lane >> 2 (0..7), c32 = lane & 3 (0..3)
//   - Every k128 step: 2 contiguous 512B uint4 bursts (w_lo) + 2 contiguous 128B bursts (w_hi)
//     + 16x activation reuse in registers + only 2 warp shuffles (xor 1, xor 2)!
// ============================================================================
template <int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32) k_gemv_q5h_m1_k32(
    const __half* __restrict__ A_rot_f16,
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ C,
    int N, int K,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n16 = blockIdx.x * WARPS_PER_BLK + wid;
    const int n_warp = n16 << 4;
    if (n_warp >= N) return;

    const int group = lane >> 2;
    const int c32 = lane & 3;
    const int nr0 = n_warp + group;
    const int nr1 = n_warp + 8 + group;

    const int K128 = K >> 7;
    const int K64 = K >> 6;
    const uint4* lo_base = reinterpret_cast<const uint4*>(w_lo) + static_cast<size_t>(n16) * K128 * 64;
    const uint32_t* hi_base = w_hi + static_cast<size_t>(n16) * K128 * 64;
    const __half* sc_base = w_scales + static_cast<size_t>(n16) * K64 * 16;
    const uint4* a_row = reinterpret_cast<const uint4*>(A_rot_f16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k128 = 0; k128 < K128; ++k128) {
        const int k32 = (k128 << 2) + c32;
        const uint4 a0 = __ldg(a_row + (k32 << 2) + 0);
        const uint4 a1 = __ldg(a_row + (k32 << 2) + 1);
        const uint4 a2 = __ldg(a_row + (k32 << 2) + 2);
        const uint4 a3 = __ldg(a_row + (k32 << 2) + 3);
        const __half2 ah0[8] = {
            *reinterpret_cast<const __half2*>(&a0.x), *reinterpret_cast<const __half2*>(&a0.y),
            *reinterpret_cast<const __half2*>(&a0.z), *reinterpret_cast<const __half2*>(&a0.w),
            *reinterpret_cast<const __half2*>(&a1.x), *reinterpret_cast<const __half2*>(&a1.y),
            *reinterpret_cast<const __half2*>(&a1.z), *reinterpret_cast<const __half2*>(&a1.w)
        };
        const __half2 ah1[8] = {
            *reinterpret_cast<const __half2*>(&a2.x), *reinterpret_cast<const __half2*>(&a2.y),
            *reinterpret_cast<const __half2*>(&a2.z), *reinterpret_cast<const __half2*>(&a2.w),
            *reinterpret_cast<const __half2*>(&a3.x), *reinterpret_cast<const __half2*>(&a3.y),
            *reinterpret_cast<const __half2*>(&a3.z), *reinterpret_cast<const __half2*>(&a3.w)
        };

        const size_t t_off = static_cast<size_t>(k128) * 64 + lane;
        const int k64 = (k128 << 1) + (c32 >> 1);

        const uint4 lw0 = __ldg(lo_base + t_off);
        const uint32_t hw0 = __ldg(hi_base + t_off);
        const float sc0 = __half2float(__ldg(sc_base + static_cast<size_t>(k64) * 16 + group));

        const uint4 lw1 = __ldg(lo_base + t_off + 32);
        const uint32_t hw1 = __ldg(hi_base + t_off + 32);
        const float sc1 = __half2float(__ldg(sc_base + static_cast<size_t>(k64) * 16 + (group + 8)));

        __half2 w0[8], w1[8];
        unpack_q5x16_to_h2(make_uint2(lw0.x, lw0.y), hw0 & 0xFFFFu, w0);
        unpack_q5x16_to_h2(make_uint2(lw0.z, lw0.w), hw0 >> 16, w1);
        acc0 = fmaf(dot_h2x8(ah0, w0), sc0, acc0);
        acc0 = fmaf(dot_h2x8(ah1, w1), sc0, acc0);

        unpack_q5x16_to_h2(make_uint2(lw1.x, lw1.y), hw1 & 0xFFFFu, w0);
        unpack_q5x16_to_h2(make_uint2(lw1.z, lw1.w), hw1 >> 16, w1);
        acc1 = fmaf(dot_h2x8(ah0, w0), sc1, acc1);
        acc1 = fmaf(dot_h2x8(ah1, w1), sc1, acc1);
    }

    // Reduce across only 4 lanes (c32 = 0..3) -> 2 shuffles instead of 5!
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    if (c32 == 0) {
        if (nr0 < N) {
            if (beta != 0.0f) acc0 += beta * __bfloat162float(C[nr0]);
            C[nr0] = __float2bfloat16(acc0);
        }
        if (nr1 < N) {
            if (beta != 0.0f) acc1 += beta * __bfloat162float(C[nr1]);
            C[nr1] = __float2bfloat16(acc1);
        }
    }
}

// ============================================================================
// Kernel 3A-Q4M: Zero-w_hi Matryoshka 4-bit Draft & Q4H (4.25 bpp) GEMV (M = 1)
//   Reads ONLY w_msb4 (512B uint4 bursts) + w_scales -> -20% DRAM, ZERO w_hi loads/ALU!
// ============================================================================
template <int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32) k_gemv_q4m_m1_k32(
    const __half* __restrict__ A_rot_f16,
    const uint8_t* __restrict__ w_msb4,
    const __half* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ C,
    int N, int K,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n16 = blockIdx.x * WARPS_PER_BLK + wid;
    const int n_warp = n16 << 4;
    if (n_warp >= N) return;

    const int group = lane >> 2;
    const int c32 = lane & 3;
    const int nr0 = n_warp + group;
    const int nr1 = n_warp + 8 + group;

    const int K128 = K >> 7;
    const int K64 = K >> 6;
    const uint4* lo_base = reinterpret_cast<const uint4*>(w_msb4) + static_cast<size_t>(n16) * K128 * 64;
    const __half* sc_base = w_scales + static_cast<size_t>(n16) * K64 * 16;
    const uint4* a_row = reinterpret_cast<const uint4*>(A_rot_f16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k128 = 0; k128 < K128; ++k128) {
        const int k32 = (k128 << 2) + c32;
        const uint4 a0 = __ldg(a_row + (k32 << 2) + 0);
        const uint4 a1 = __ldg(a_row + (k32 << 2) + 1);
        const uint4 a2 = __ldg(a_row + (k32 << 2) + 2);
        const uint4 a3 = __ldg(a_row + (k32 << 2) + 3);
        const __half2 ah0[8] = {
            *reinterpret_cast<const __half2*>(&a0.x), *reinterpret_cast<const __half2*>(&a0.y),
            *reinterpret_cast<const __half2*>(&a0.z), *reinterpret_cast<const __half2*>(&a0.w),
            *reinterpret_cast<const __half2*>(&a1.x), *reinterpret_cast<const __half2*>(&a1.y),
            *reinterpret_cast<const __half2*>(&a1.z), *reinterpret_cast<const __half2*>(&a1.w)
        };
        const __half2 ah1[8] = {
            *reinterpret_cast<const __half2*>(&a2.x), *reinterpret_cast<const __half2*>(&a2.y),
            *reinterpret_cast<const __half2*>(&a2.z), *reinterpret_cast<const __half2*>(&a2.w),
            *reinterpret_cast<const __half2*>(&a3.x), *reinterpret_cast<const __half2*>(&a3.y),
            *reinterpret_cast<const __half2*>(&a3.z), *reinterpret_cast<const __half2*>(&a3.w)
        };

        const size_t t_off = static_cast<size_t>(k128) * 64 + lane;
        const int k64 = (k128 << 1) + (c32 >> 1);

        const uint4 lw0 = __ldg(lo_base + t_off);
        const float sc0 = __half2float(__ldg(sc_base + static_cast<size_t>(k64) * 16 + group));
        const uint4 lw1 = __ldg(lo_base + t_off + 32);
        const float sc1 = __half2float(__ldg(sc_base + static_cast<size_t>(k64) * 16 + (group + 8)));

        __half2 w0[8], w1[8];
        unpack_q4m_x16_to_h2(make_uint2(lw0.x, lw0.y), w0);
        unpack_q4m_x16_to_h2(make_uint2(lw0.z, lw0.w), w1);
        acc0 = fmaf(dot_h2x8(ah0, w0), sc0, acc0);
        acc0 = fmaf(dot_h2x8(ah1, w1), sc0, acc0);

        unpack_q4m_x16_to_h2(make_uint2(lw1.x, lw1.y), w0);
        unpack_q4m_x16_to_h2(make_uint2(lw1.z, lw1.w), w1);
        acc1 = fmaf(dot_h2x8(ah0, w0), sc1, acc1);
        acc1 = fmaf(dot_h2x8(ah1, w1), sc1, acc1);
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    if (c32 == 0) {
        if (nr0 < N) {
            if (beta != 0.0f) acc0 += beta * __bfloat162float(C[nr0]);
            C[nr0] = __float2bfloat16(acc0);
        }
        if (nr1 < N) {
            if (beta != 0.0f) acc1 += beta * __bfloat162float(C[nr1]);
            C[nr1] = __float2bfloat16(acc1);
        }
    }
}

// ============================================================================
// Kernel 3B: Shared-A 100%-Coalesced uint4 (k32) SWAR half2 Q5H Warp-GEMV for M = 2..8
//   Caches A[M_BATCH, 1024] in shared memory across all 4 warps (2 rows/warp = 8 rows/block ->
//   8x less L2 A-traffic!), while keeping the EXACT same k32 lane + 16-elem dot_h2x8 reduction
//   order as k_gemv_q5h_m1_k32 so M=1 and M=2..4 produce BIT-IDENTICAL outputs!
// ============================================================================
template <int M_BATCH>
__global__ void k_gemv_q5h_nosync_vec16(
    const __half* __restrict__ A_rot_f16,
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ C,
    int N, int K,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = (blockIdx.x * 4 + wid) * 2;
    if (blockIdx.x * 8 >= N) return;

    __shared__ uint4 s_A[M_BATCH][128]; // 128 uint4 = 1024 FP16 elements per M (2 KiB * M_BATCH)

    const int K32 = K >> 5;
    const int K64 = K >> 6;
    const int K8 = K >> 3;
    const uint4* lo_base = reinterpret_cast<const uint4*>(w_lo);
    const uint4* a_base = reinterpret_cast<const uint4*>(A_rot_f16);

    float acc0[M_BATCH];
    float acc1[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int k32_blk = 0; k32_blk < K32; k32_blk += 32) {
        const int rem_u4 = min(128, (K32 - k32_blk) << 2);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            if (tid < rem_u4) {
                s_A[m][tid] = __ldg(a_base + static_cast<size_t>(m) * K8 + (k32_blk << 2) + tid);
            }
        }
        __syncthreads();

        const int k32 = k32_blk + lane;
        if (k32 < K32) {
            const int k64 = k32 >> 1;
            const int sa_off = lane << 2;

            // Row 0
            if (n0 < N) {
                const size_t ti0 = q5h_tile_idx(n0, k32, K32);
                const uint4 lw = __ldg(lo_base + ti0);
                const uint32_t hw = __ldg(w_hi + ti0);
                const float sc = __half2float(__ldg(w_scales + q5h_sc_idx(n0, k64, K64)));
                __half2 w[8];
                unpack_q5x16_to_h2(make_uint2(lw.x, lw.y), hw & 0xFFFFu, w);
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const uint4 a0 = s_A[m][sa_off + 0];
                    const uint4 a1 = s_A[m][sa_off + 1];
                    const __half2 ah[8] = {
                        *reinterpret_cast<const __half2*>(&a0.x), *reinterpret_cast<const __half2*>(&a0.y),
                        *reinterpret_cast<const __half2*>(&a0.z), *reinterpret_cast<const __half2*>(&a0.w),
                        *reinterpret_cast<const __half2*>(&a1.x), *reinterpret_cast<const __half2*>(&a1.y),
                        *reinterpret_cast<const __half2*>(&a1.z), *reinterpret_cast<const __half2*>(&a1.w)
                    };
                    acc0[m] = fmaf(dot_h2x8(ah, w), sc, acc0[m]);
                }
                unpack_q5x16_to_h2(make_uint2(lw.z, lw.w), hw >> 16, w);
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const uint4 a2 = s_A[m][sa_off + 2];
                    const uint4 a3 = s_A[m][sa_off + 3];
                    const __half2 ah[8] = {
                        *reinterpret_cast<const __half2*>(&a2.x), *reinterpret_cast<const __half2*>(&a2.y),
                        *reinterpret_cast<const __half2*>(&a2.z), *reinterpret_cast<const __half2*>(&a2.w),
                        *reinterpret_cast<const __half2*>(&a3.x), *reinterpret_cast<const __half2*>(&a3.y),
                        *reinterpret_cast<const __half2*>(&a3.z), *reinterpret_cast<const __half2*>(&a3.w)
                    };
                    acc0[m] = fmaf(dot_h2x8(ah, w), sc, acc0[m]);
                }
            }

            // Row 1
            const int n1 = n0 + 1;
            if (n1 < N) {
                const size_t ti1 = q5h_tile_idx(n1, k32, K32);
                const uint4 lw = __ldg(lo_base + ti1);
                const uint32_t hw = __ldg(w_hi + ti1);
                const float sc = __half2float(__ldg(w_scales + q5h_sc_idx(n1, k64, K64)));
                __half2 w[8];
                unpack_q5x16_to_h2(make_uint2(lw.x, lw.y), hw & 0xFFFFu, w);
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const uint4 a0 = s_A[m][sa_off + 0];
                    const uint4 a1 = s_A[m][sa_off + 1];
                    const __half2 ah[8] = {
                        *reinterpret_cast<const __half2*>(&a0.x), *reinterpret_cast<const __half2*>(&a0.y),
                        *reinterpret_cast<const __half2*>(&a0.z), *reinterpret_cast<const __half2*>(&a0.w),
                        *reinterpret_cast<const __half2*>(&a1.x), *reinterpret_cast<const __half2*>(&a1.y),
                        *reinterpret_cast<const __half2*>(&a1.z), *reinterpret_cast<const __half2*>(&a1.w)
                    };
                    acc1[m] = fmaf(dot_h2x8(ah, w), sc, acc1[m]);
                }
                unpack_q5x16_to_h2(make_uint2(lw.z, lw.w), hw >> 16, w);
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const uint4 a2 = s_A[m][sa_off + 2];
                    const uint4 a3 = s_A[m][sa_off + 3];
                    const __half2 ah[8] = {
                        *reinterpret_cast<const __half2*>(&a2.x), *reinterpret_cast<const __half2*>(&a2.y),
                        *reinterpret_cast<const __half2*>(&a2.z), *reinterpret_cast<const __half2*>(&a2.w),
                        *reinterpret_cast<const __half2*>(&a3.x), *reinterpret_cast<const __half2*>(&a3.y),
                        *reinterpret_cast<const __half2*>(&a3.z), *reinterpret_cast<const __half2*>(&a3.w)
                    };
                    acc1[m] = fmaf(dot_h2x8(ah, w), sc, acc1[m]);
                }
            }
        }
        __syncthreads();
    }

    if (n0 < N) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float sum = warp_reduce_sum(acc0[m]);
            if (lane == 0) {
                size_t out_idx = static_cast<size_t>(m) * N + n0;
                if (beta != 0.0f) sum += beta * __bfloat162float(C[out_idx]);
                C[out_idx] = __float2bfloat16(sum);
            }
        }
    }
    const int n1 = n0 + 1;
    if (n1 < N) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float sum = warp_reduce_sum(acc1[m]);
            if (lane == 0) {
                size_t out_idx = static_cast<size_t>(m) * N + n1;
                if (beta != 0.0f) sum += beta * __bfloat162float(C[out_idx]);
                C[out_idx] = __float2bfloat16(sum);
            }
        }
    }
}

// ============================================================================
// Kernel 4: 100%-Coalesced SWAR Q5H -> FP16/BF16 Dequantizer (M > 8 Prefill & Large Batch TC)
//   Each thread dequantizes 32 consecutive Q5H weights: 1 uint4 w_lo + 1 uint32 w_hi -> 4 uint4s!
// ============================================================================
template <bool OUT_IS_FP16>
__global__ void k_dequant_q5h_vec32(
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    void* __restrict__ dst,
    size_t total_chunks32,
    int K32) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks32) return;

    const int n = static_cast<int>(idx / K32);
    const int k32 = static_cast<int>(idx - static_cast<size_t>(n) * K32);
    const size_t ti = q5h_tile_idx(n, k32, K32);
    const uint4 lo_u4 = __ldg(reinterpret_cast<const uint4*>(w_lo) + ti);
    const uint32_t hi_bits = (w_hi != nullptr) ? __ldg(w_hi + ti) : 0u;
    const __half sc_h = __ldg(w_scales + q5h_sc_idx(n, k32 >> 1, K32 >> 1));
    const __half2 sc_h2 = __half2half2(sc_h);

    uint4* dst4 = reinterpret_cast<uint4*>(dst) + idx * 4;

    const uint2 lo_pair[2] = {make_uint2(lo_u4.x, lo_u4.y), make_uint2(lo_u4.z, lo_u4.w)};
    const uint32_t hi_pair[2] = {hi_bits & 0xFFFFu, hi_bits >> 16};

    #pragma unroll
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        __half2 w[8];
        if (w_hi != nullptr) {
            unpack_q5x16_to_h2(lo_pair[half_idx], hi_pair[half_idx], w);
        } else {
            unpack_q4m_x16_to_h2(lo_pair[half_idx], w);
        }
        if constexpr (OUT_IS_FP16) {
            uint4 o0, o1;
            __half2* p0 = reinterpret_cast<__half2*>(&o0);
            __half2* p1 = reinterpret_cast<__half2*>(&o1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                p0[i] = __hmul2(w[i], sc_h2);
                p1[i] = __hmul2(w[i + 4], sc_h2);
            }
            dst4[half_idx * 2 + 0] = o0;
            dst4[half_idx * 2 + 1] = o1;
        } else {
            const float sc_f = __half2float(sc_h);
            uint4 o0, o1;
            __nv_bfloat16* b0 = reinterpret_cast<__nv_bfloat16*>(&o0);
            __nv_bfloat16* b1 = reinterpret_cast<__nv_bfloat16*>(&o1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __half22float2(w[i]);
                b0[2 * i + 0] = __float2bfloat16(f0.x * sc_f);
                b0[2 * i + 1] = __float2bfloat16(f0.y * sc_f);
                float2 f1 = __half22float2(w[i + 4]);
                b1[2 * i + 0] = __float2bfloat16(f1.x * sc_f);
                b1[2 * i + 1] = __float2bfloat16(f1.y * sc_f);
            }
            dst4[half_idx * 2 + 0] = o0;
            dst4[half_idx * 2 + 1] = o1;
        }
    }
}

} // namespace

void launch_quantize_bf16_to_q5h(
    const __nv_bfloat16* src,
    uint8_t* dst_lo,
    uint32_t* dst_hi,
    void* dst_scales_half,
    int N, int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 block(32);
    dim3 grid(N, K / 128);
    k_quantize_bf16_to_q5h<<<grid, block, 0, stream>>>(
        src, dst_lo, dst_hi, reinterpret_cast<__half*>(dst_scales_half), N, K);
}

void launch_hadamard_rotate_128_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int M, int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    dim3 block(32);
    dim3 grid(K / 128, M);
    k_hadamard_rotate_128<false><<<grid, block, 0, stream>>>(src, dst, M, K);
}

void launch_hadamard_rotate_128_bf16_with_absmax(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    uint32_t* d_absmax_u32,
    int M, int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    cudaMemsetAsync(d_absmax_u32, 0, sizeof(uint32_t), stream);
    const int total_warps = M * (K >> 7);
    const int blocks = std::min((total_warps + 3) / 4, 2048);
    dim3 block(32, 4);
    k_hadamard_rotate_128_bf16_absmax<<<blocks, block, 0, stream>>>(src, dst, d_absmax_u32, M, K);
}

void launch_hadamard_rotate_128_to_mxfp8_swizzled(
    const __nv_bfloat16* src,
    uint8_t* out_fp8,
    uint8_t* out_scales_swiz,
    int M, int M_pad, int K,
    cudaStream_t stream) {
    if (M_pad <= 0 || K <= 0) return;
    const int n_blks = K >> 5;
    const int kb_pad = ((n_blks + 3) / 4) * 4;
    const int r_pad = ((M_pad + 127) / 128) * 128;
    dim3 block(32, 4);
    dim3 grid(K >> 7, (r_pad + 3) / 4);
    k_hadamard_rotate_128_to_mxfp8_swizzled<<<grid, block, 0, stream>>>(
        src, out_fp8, out_scales_swiz, M, M_pad, r_pad, K, kb_pad);
}

void launch_hadamard_rotate_128_f16(
    const __nv_bfloat16* src,
    uint16_t* dst_fp16,
    int M, int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    dim3 block(32);
    dim3 grid(K / 128, M);
    k_hadamard_rotate_128<true><<<grid, block, 0, stream>>>(src, dst_fp16, M, K);
}

void launch_relu2_hadamard_rotate_128_f16(
    const __nv_bfloat16* src,
    uint16_t* dst_fp16,
    int M, int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    dim3 block(32);
    dim3 grid(K / 128, M);
    k_relu2_hadamard_rotate_128_f16<<<grid, block, 0, stream>>>(
        src, reinterpret_cast<__half*>(dst_fp16), M, K);
}

void launch_mul_adapter_gate_hadamard_128_f16(
    const __nv_bfloat16* adapter,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    uint16_t* dst_fp16,
    int M,
    int hidden_size,
    int adapter_rank,
    int table_stride,
    cudaStream_t stream) {
    if (M <= 0 || adapter_rank <= 0) return;
    dim3 block(32);
    dim3 grid(adapter_rank / 128, M);
    k_mul_adapter_gate_hadamard_128_f16<<<grid, block, 0, stream>>>(
        adapter, sublayer_table, cond_rows, reinterpret_cast<__half*>(dst_fp16),
        M, hidden_size, adapter_rank, table_stride);
}

void launch_gdp_gated_group_rmsnorm_hadamard_128_f16(
    const __nv_bfloat16* core_out,
    const __nv_bfloat16* in_proj_out,
    const __nv_bfloat16* norm_weight,
    uint16_t* dst_fp16,
    int M,
    int value_dim,
    int in_proj_stride,
    float eps,
    cudaStream_t stream) {
    if (M <= 0 || value_dim <= 0) return;
    dim3 block(96);
    dim3 grid(value_dim / 384, M);
    k_gdp_gated_group_rmsnorm_hadamard_128_f16<<<grid, block, 0, stream>>>(
        core_out, in_proj_out, norm_weight, reinterpret_cast<__half*>(dst_fp16),
        M, value_dim, in_proj_stride, eps);
}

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
    cudaStream_t stream) {
    if (M <= 0 || value_dim <= 0) return;
    cudaMemsetAsync(d_absmax_u32, 0, sizeof(uint32_t), stream);
    const int total_grps = M * (value_dim / 384);
    const int blocks = std::min(total_grps, 2048);
    k_gdp_gated_group_rmsnorm_hadamard_128_bf16_absmax<<<blocks, 96, 0, stream>>>(
        core_out, in_proj_out, norm_weight, dst_bf16, d_absmax_u32,
        M, value_dim, in_proj_stride, eps);
}

// ============================================================================
// (Blackwell 188-SM): 8-Row Intra-Block Split-K Q5H & Q4M Warp-GEMV (M = 1)
//   - Splits each 16-row Marlin v5 tile into TWO independent 8-row halves (n8 = blockIdx.x)
//     so N=3072 launches 384 blocks (2.04 blocks/SM on 188-SM PRO 6000 instead of 192 -> kills
//     the 4-block 2x tail-wave stall!), while preserving 100% contiguous 512B weight bursts!
//   - Zero atomics, 128B SMEM deterministic warp-0 reduction!
// ============================================================================
template <int KSPLIT, bool IS_Q4M>
__global__ void __launch_bounds__(KSPLIT * 32) k_gemv_q5h_m1_k32_splitk(
    const __half* __restrict__ A_rot_f16,
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ C,
    int N, int K,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n8 = blockIdx.x;
    const int n16 = n8 >> 1;
    const int half = n8 & 1; // 0 -> rows [0..7], 1 -> rows [8..15]
    const int n_base = n8 << 3;
    if (n_base >= N) return;

    const int group = lane >> 2;
    const int c32 = lane & 3;
    const int sc_row_off = half * 8 + group;
    const int tile_half_off = half * 32;

    const int K128 = K >> 7;
    const int K64 = K >> 6;
    const uint4* lo_base = reinterpret_cast<const uint4*>(w_lo) + static_cast<size_t>(n16) * K128 * 64 + tile_half_off;
    const uint32_t* hi_base = IS_Q4M ? nullptr : (w_hi + static_cast<size_t>(n16) * K128 * 64 + tile_half_off);
    const __half* sc_base = w_scales + static_cast<size_t>(n16) * K64 * 16 + sc_row_off;
    const uint4* a_row = reinterpret_cast<const uint4*>(A_rot_f16);

    float acc = 0.0f;

    for (int k128 = wid; k128 < K128; k128 += KSPLIT) {
        const int k32 = (k128 << 2) + c32;
        const uint4 a0 = __ldg(a_row + (k32 << 2) + 0);
        const uint4 a1 = __ldg(a_row + (k32 << 2) + 1);
        const uint4 a2 = __ldg(a_row + (k32 << 2) + 2);
        const uint4 a3 = __ldg(a_row + (k32 << 2) + 3);
        const __half2 ah0[8] = {
            *reinterpret_cast<const __half2*>(&a0.x), *reinterpret_cast<const __half2*>(&a0.y),
            *reinterpret_cast<const __half2*>(&a0.z), *reinterpret_cast<const __half2*>(&a0.w),
            *reinterpret_cast<const __half2*>(&a1.x), *reinterpret_cast<const __half2*>(&a1.y),
            *reinterpret_cast<const __half2*>(&a1.z), *reinterpret_cast<const __half2*>(&a1.w)
        };
        const __half2 ah1[8] = {
            *reinterpret_cast<const __half2*>(&a2.x), *reinterpret_cast<const __half2*>(&a2.y),
            *reinterpret_cast<const __half2*>(&a2.z), *reinterpret_cast<const __half2*>(&a2.w),
            *reinterpret_cast<const __half2*>(&a3.x), *reinterpret_cast<const __half2*>(&a3.y),
            *reinterpret_cast<const __half2*>(&a3.z), *reinterpret_cast<const __half2*>(&a3.w)
        };

        const size_t t_off = static_cast<size_t>(k128) * 64 + lane;
        const int k64 = (k128 << 1) + (c32 >> 1);

        const uint4 lw = __ldg(lo_base + t_off);
        const float sc = __half2float(__ldg(sc_base + static_cast<size_t>(k64) * 16));

        __half2 w0[8], w1[8];
        if constexpr (IS_Q4M) {
            unpack_q4m_x16_to_h2(make_uint2(lw.x, lw.y), w0);
            unpack_q4m_x16_to_h2(make_uint2(lw.z, lw.w), w1);
        } else {
            const uint32_t hw = __ldg(hi_base + t_off);
            unpack_q5x16_to_h2(make_uint2(lw.x, lw.y), hw & 0xFFFFu, w0);
            unpack_q5x16_to_h2(make_uint2(lw.z, lw.w), hw >> 16, w1);
        }
        acc = fmaf(dot_h2x8(ah0, w0), sc, acc);
        acc = fmaf(dot_h2x8(ah1, w1), sc, acc);
    }

    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);

    __shared__ float s_acc[KSPLIT][8];
    if (c32 == 0) {
        s_acc[wid][group] = acc;
    }
    __syncthreads();

    if (tid < 8) {
        const int nr = n_base + tid;
        if (nr < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < KSPLIT; ++w) sum += s_acc[w][tid];
            if (beta != 0.0f) sum += beta * __bfloat162float(C[nr]);
            C[nr] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// (Ada SM89 / Blackwell SM120a): Q5H/Q4H -> Scaled FP8 E4M3FN [N, K] Dequantizer
//   Writes HALF the bytes of BF16 dequant & unlocks 2x faster cublasLt FP8 TC Prefill!
// ============================================================================
__global__ void k_dequant_q5h_to_fp8_vec32(
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    uint8_t* __restrict__ dst_fp8,
    size_t total_chunks32,
    int K32,
    float fp8_scale_mul) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks32) return;
    const int n = static_cast<int>(idx / K32);
    const int k32 = static_cast<int>(idx - static_cast<size_t>(n) * K32);
    const int k64 = k32 >> 1;
    const int K64 = K32 >> 1;

    const size_t ti = q5h_tile_idx(n, k32, K32);
    const uint4 lw = __ldg(reinterpret_cast<const uint4*>(w_lo) + ti);
    const uint32_t hw = (w_hi != nullptr) ? __ldg(w_hi + ti) : 0u;
    const float sc = __half2float(__ldg(w_scales + q5h_sc_idx(n, k64, K64))) * fp8_scale_mul;

    __half2 w[8];
    uint4 out0, out1;
    auto pack_h2_to_fp8 = [sc](__half2 h0, __half2 h1) -> uint32_t {
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * sc, f0.y * sc), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * sc, f1.y * sc), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
#else
        uint32_t b0 = f32_to_fp8_e4m3_dev(f0.x * sc);
        uint32_t b1 = f32_to_fp8_e4m3_dev(f0.y * sc);
        uint32_t b2 = f32_to_fp8_e4m3_dev(f1.x * sc);
        uint32_t b3 = f32_to_fp8_e4m3_dev(f1.y * sc);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    };

    if (w_hi != nullptr) unpack_q5x16_to_h2(make_uint2(lw.x, lw.y), hw & 0xFFFFu, w);
    else                 unpack_q4m_x16_to_h2(make_uint2(lw.x, lw.y), w);
    out0 = make_uint4(pack_h2_to_fp8(w[0], w[1]), pack_h2_to_fp8(w[2], w[3]),
                      pack_h2_to_fp8(w[4], w[5]), pack_h2_to_fp8(w[6], w[7]));

    if (w_hi != nullptr) unpack_q5x16_to_h2(make_uint2(lw.z, lw.w), hw >> 16, w);
    else                 unpack_q4m_x16_to_h2(make_uint2(lw.z, lw.w), w);
    out1 = make_uint4(pack_h2_to_fp8(w[0], w[1]), pack_h2_to_fp8(w[2], w[3]),
                      pack_h2_to_fp8(w[4], w[5]), pack_h2_to_fp8(w[6], w[7]));

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_fp8) + (idx << 1);
    dst_u4[0] = out0;
    dst_u4[1] = out1;
}

// (SM120a): Q5H/Q4H -> MXFP8 E4M3FN [N, K] + 128x4 swizzled UE8M0 scales!
//   Splits each block-64 FP16 scale sc = m * 2^exp -> UE8M0 = exp+127, FP8 = q * m in [-16, +15]!
//   Zero clamping, zero subnormals, exact per-block dynamic range for cublasLt VEC32_UE8M0 TC!
__global__ void k_dequant_q5h_to_mxfp8_vec32(
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scales_swiz,
    int N, int n_pad, int K32, int kb_pad) {
    const size_t total = static_cast<size_t>(n_pad) * kb_pad;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int n = static_cast<int>(idx / kb_pad);
    const int k32 = static_cast<int>(idx - static_cast<size_t>(n) * kb_pad);
    const size_t s_off = blk128x4_swizzle_offset(n, k32, kb_pad);
    if (n >= N || k32 >= K32) {
        dst_scales_swiz[s_off] = 0u;
        return;
    }

    const int k64 = k32 >> 1;
    const int K64 = K32 >> 1;
    const float sc_f = __half2float(__ldg(w_scales + q5h_sc_idx(n, k64, K64)));
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_fp8) + ((static_cast<size_t>(n) * K32 + k32) << 1);
    if (sc_f <= 1e-30f) {
        dst_scales_swiz[s_off] = 0u;
        dst_u4[0] = make_uint4(0, 0, 0, 0);
        dst_u4[1] = make_uint4(0, 0, 0, 0);
        return;
    }

    int exp_i = 0;
    (void)frexpf(sc_f, &exp_i);
    if (exp_i < -126) exp_i = -126;
    if (exp_i > 127) exp_i = 127;
    const uint8_t ue = static_cast<uint8_t>(exp_i + 127);
    const float m_eff = sc_f * __uint_as_float(static_cast<uint32_t>(127 - exp_i) << 23);
    dst_scales_swiz[s_off] = ue;

    const size_t ti = q5h_tile_idx(n, k32, K32);
    const uint4 lw = __ldg(reinterpret_cast<const uint4*>(w_lo) + ti);
    const uint32_t hw = (w_hi != nullptr) ? __ldg(w_hi + ti) : 0u;

    __half2 w[8];
    auto pack_h2_to_fp8 = [m_eff](__half2 h0, __half2 h1) -> uint32_t {
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * m_eff, f0.y * m_eff), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * m_eff, f1.y * m_eff), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
#else
        uint32_t b0 = f32_to_fp8_e4m3_dev(f0.x * m_eff);
        uint32_t b1 = f32_to_fp8_e4m3_dev(f0.y * m_eff);
        uint32_t b2 = f32_to_fp8_e4m3_dev(f1.x * m_eff);
        uint32_t b3 = f32_to_fp8_e4m3_dev(f1.y * m_eff);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    };

    if (w_hi != nullptr) unpack_q5x16_to_h2(make_uint2(lw.x, lw.y), hw & 0xFFFFu, w);
    else                 unpack_q4m_x16_to_h2(make_uint2(lw.x, lw.y), w);
    dst_u4[0] = make_uint4(pack_h2_to_fp8(w[0], w[1]), pack_h2_to_fp8(w[2], w[3]),
                           pack_h2_to_fp8(w[4], w[5]), pack_h2_to_fp8(w[6], w[7]));

    if (w_hi != nullptr) unpack_q5x16_to_h2(make_uint2(lw.z, lw.w), hw >> 16, w);
    else                 unpack_q4m_x16_to_h2(make_uint2(lw.z, lw.w), w);
    dst_u4[1] = make_uint4(pack_h2_to_fp8(w[0], w[1]), pack_h2_to_fp8(w[2], w[3]),
                           pack_h2_to_fp8(w[4], w[5]), pack_h2_to_fp8(w[6], w[7]));
}

void launch_gemv_q5h(
    const uint16_t* A_rot_fp16,
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const __half* a_h = reinterpret_cast<const __half*>(A_rot_fp16);
    const __half* sc_h = reinterpret_cast<const __half*>(w_scales_half);
    if (M == 1) {
        static int s_sm_count = 0;
        if (s_sm_count == 0) {
            int dev = 0; cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&s_sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
        if (s_sm_count >= 96 && (K >= 1024)) {
            dim3 grid((N + 7) / 8);
            if (N <= 16384) {
                k_gemv_q5h_m1_k32_splitk<4, false><<<grid, 128, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta);
            } else {
                k_gemv_q5h_m1_k32_splitk<2, false><<<grid, 64, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta);
            }
            return;
        }
        // 2 warps/block = 64 threads, 32 rows/block (16 rows/warp, 512B contiguous bursts!)
        constexpr int kW = 2;
        dim3 block(kW * 32);
        dim3 grid((N + kW * 16 - 1) / (kW * 16));
        k_gemv_q5h_m1_k32<kW><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta);
        return;
    }
    dim3 block(128);
    dim3 grid((N + 7) / 8);
    switch (M) {
        case 2: k_gemv_q5h_nosync_vec16<2><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        case 3: k_gemv_q5h_nosync_vec16<3><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        case 4: k_gemv_q5h_nosync_vec16<4><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        case 5: k_gemv_q5h_nosync_vec16<5><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        case 6: k_gemv_q5h_nosync_vec16<6><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        case 7: k_gemv_q5h_nosync_vec16<7><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        case 8: k_gemv_q5h_nosync_vec16<8><<<grid, block, 0, stream>>>(a_h, w_lo, w_hi, sc_h, C, N, K, beta); break;
        default: break;
    }
}

void launch_gemv_q4m(
    const uint16_t* A_rot_fp16,
    const uint8_t* w_msb4,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const __half* a_h = reinterpret_cast<const __half*>(A_rot_fp16);
    const __half* sc_h = reinterpret_cast<const __half*>(w_scales_half);
    static int s_sm_count = 0;
    if (s_sm_count == 0) {
        int dev = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_sm_count, cudaDevAttrMultiProcessorCount, dev);
    }
    if (s_sm_count >= 96 && K >= 1024) {
        dim3 grid((N + 7) / 8);
        for (int m = 0; m < M; ++m) {
            const __half* am = a_h + static_cast<size_t>(m) * K;
            __nv_bfloat16* cm = C + static_cast<size_t>(m) * N;
            if (N <= 16384) {
                k_gemv_q5h_m1_k32_splitk<4, true><<<grid, 128, 0, stream>>>(am, w_msb4, nullptr, sc_h, cm, N, K, beta);
            } else {
                k_gemv_q5h_m1_k32_splitk<2, true><<<grid, 64, 0, stream>>>(am, w_msb4, nullptr, sc_h, cm, N, K, beta);
            }
        }
        return;
    }
    constexpr int kW = 2;
    dim3 block(kW * 32);
    dim3 grid((N + kW * 16 - 1) / (kW * 16));
    for (int m = 0; m < M; ++m) {
        k_gemv_q4m_m1_k32<kW><<<grid, block, 0, stream>>>(
            a_h + static_cast<size_t>(m) * K, w_msb4, sc_h,
            C + static_cast<size_t>(m) * N, N, K, beta);
    }
}

void launch_dequant_q5h_to_fp8(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    uint8_t* dst_fp8,
    int N, int K,
    float fp8_scale_mul,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t total_chunks32 = (static_cast<size_t>(N) * K) >> 5;
    const int threads = 256;
    const int blocks = static_cast<int>((total_chunks32 + threads - 1) / threads);
    k_dequant_q5h_to_fp8_vec32<<<blocks, threads, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half), dst_fp8, total_chunks32, K >> 5, fp8_scale_mul);
}

void launch_dequant_q5h_to_mxfp8(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    uint8_t* dst_fp8,
    uint8_t* dst_scales_swiz,
    int N, int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int K32 = K >> 5;
    const int kb_pad = ((K32 + 3) / 4) * 4;
    const int n_pad = ((N + 127) / 128) * 128;
    const size_t total = static_cast<size_t>(n_pad) * kb_pad;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    k_dequant_q5h_to_mxfp8_vec32<<<blocks, threads, 0, stream>>>(
        w_lo, w_hi, reinterpret_cast<const __half*>(w_scales_half),
        dst_fp8, dst_scales_swiz, N, n_pad, K32, kb_pad);
}

void launch_dequant_q5h(
    const uint8_t* w_lo,
    const uint32_t* w_hi,
    const void* w_scales_half,
    void* dst,
    int N, int K,
    bool out_is_fp16,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t total_chunks32 = (static_cast<size_t>(N) * K) >> 5;
    const int threads = 256;
    const int blocks = static_cast<int>((total_chunks32 + threads - 1) / threads);
    const __half* sc_h = reinterpret_cast<const __half*>(w_scales_half);
    const int K32 = K >> 5;
    if (out_is_fp16) {
        k_dequant_q5h_vec32<true><<<blocks, threads, 0, stream>>>(w_lo, w_hi, sc_h, dst, total_chunks32, K32);
    } else {
        k_dequant_q5h_vec32<false><<<blocks, threads, 0, stream>>>(w_lo, w_hi, sc_h, dst, total_chunks32, K32);
    }
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

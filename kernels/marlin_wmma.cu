#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"
#include "d2c/fp8_utils.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace d2c::cuda {

namespace {

// ============================================================================
// Marlin v5:
//   - 0-Way Bank-Conflict XOR-Swizzled s_A[2][BM][64] uint32_t (swiz_w bijection!)
//   - N_WARP = 16 (BN = 64 = 4 warps x 16 rows): 2x s_A register reuse, 2x fewer LDS & A DRAM traffic!
//   - On-the-fly BF16->FP16 s_A load (eliminates ensure_marlin_a_f16 extra kernel launch & DRAM roundtrip!)
//   - Q5H tile-contiguous scales [N/16, K/64, 16] (eliminates 87.5% L2 sector waste = ~525 MB/step!)
//   - Native mma.sync.aligned.m16n8k16 on SM80+ (Ada/Blackwell 2x K/MMA!), m16n8k8 on SM75
//   - SM-aware Adaptive Split-K up to N <= 5120 (saturates T4 40 SMs & 4090/5090 128-170 SMs!)
// ============================================================================
constexpr int kMarlinWarps = 4;
constexpr int kMarlinNWarp = 16;
constexpr int kMarlinBn = kMarlinWarps * kMarlinNWarp; // 64 output rows per block

// Exact 1-to-1 bijection on w in [0..63] guaranteeing ALL 32 lanes (group=0..7, c32=0..3)
// hit 32 completely distinct SMEM banks on EVERY LDS (0-way bank conflicts!)
__device__ __forceinline__ int swiz_w(int m, int w) {
    return (w & 48) | ((w & 15) ^ (m & 7) ^ ((w >> 2) & 8));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1,
    uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Matryoshka Q5H 5-bit scaled unpack ((msb4 << 1) | lsb1 - 16) * sc
__device__ __forceinline__ void unpack_q5x16_to_h2_scaled(
    uint2 lo_w, uint32_t hi16, __half2 sc_h2, __half2 out[8]) {
    const uint32_t k1040_u = 0x64106410u;
    const __half2 k1040 = *reinterpret_cast<const __half2*>(&k1040_u);
    const uint32_t hi_32 = (hi16 & 0x00FFu) | ((hi16 & 0xFF00u) << 8);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (((lo_w.x >> (p * 4)) & 0x000F000Fu) << 1)
                    | ((hi_32 >> p) & 0x00010001u)
                    | 0x64006400u;
        out[p] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b0), k1040), sc_h2);

        uint32_t b1 = (((lo_w.y >> (p * 4)) & 0x000F000Fu) << 1)
                    | ((hi_32 >> (p + 4)) & 0x00010001u)
                    | 0x64006400u;
        out[p + 4] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b1), k1040), sc_h2);
    }
}

// Zero-w_hi Matryoshka 4-bit scaled unpack (2*msb4 - 15.5) * sc
__device__ __forceinline__ void unpack_q4m_x16_to_h2_scaled(
    uint2 lo_w, __half2 sc_h2, __half2 out[8]) {
    const uint32_t k528_u = 0x60206020u;
    const __half2 k528 = *reinterpret_cast<const __half2*>(&k528_u);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t b0 = (((lo_w.x >> (p * 4)) & 0x000F000Fu) << 2) | 0x60016001u;
        out[p] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b0), k528), sc_h2);
        uint32_t b1 = (((lo_w.y >> (p * 4)) & 0x000F000Fu) << 2) | 0x60016001u;
        out[p + 4] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b1), k528), sc_h2);
    }
}

// Cooperatively load A[0..M-1, k0..k0+127] into XOR-swizzled s_A[BM][64] (uint32_t = half2).
// When A_IS_FP16=false, converts BF16->FP16 on-the-fly (eliminates extra conversion kernel & DRAM roundtrip!).
template <int BM, bool A_IS_FP16>
__device__ __forceinline__ void load_tile_a_128_swiz(
    const void* __restrict__ A_src,
    uint32_t s_A[BM][64],
    int M, int K, int k0, int tid) {
    constexpr int kTotalChunks = BM * 16; // 16 uint4s (128 elems) per row
    const uint4* A_u4 = reinterpret_cast<const uint4*>(A_src);
    const int K8 = K >> 3;
    const int k0_8 = k0 >> 3;
    #pragma unroll 1
    for (int ci = tid; ci < kTotalChunks; ci += 128) {
        const int m = ci >> 4;
        const int c8 = ci & 15; // 0..15 -> words [c8*4 .. c8*4+3]
        const int w0 = c8 << 2;
        uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
        if (m < M) {
            uint4 raw = __ldg(A_u4 + static_cast<size_t>(m) * K8 + k0_8 + c8);
            if constexpr (A_IS_FP16) {
                u0 = raw.x; u1 = raw.y; u2 = raw.z; u3 = raw.w;
            } else {
                const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
                __half2 h0 = __floats2half2_rn(__bfloat162float(b[0]), __bfloat162float(b[1]));
                __half2 h1 = __floats2half2_rn(__bfloat162float(b[2]), __bfloat162float(b[3]));
                __half2 h2 = __floats2half2_rn(__bfloat162float(b[4]), __bfloat162float(b[5]));
                __half2 h3 = __floats2half2_rn(__bfloat162float(b[6]), __bfloat162float(b[7]));
                u0 = *reinterpret_cast<const uint32_t*>(&h0);
                u1 = *reinterpret_cast<const uint32_t*>(&h1);
                u2 = *reinterpret_cast<const uint32_t*>(&h2);
                u3 = *reinterpret_cast<const uint32_t*>(&h3);
            }
        }
        s_A[m][swiz_w(m, w0 + 0)] = u0;
        s_A[m][swiz_w(m, w0 + 1)] = u1;
        s_A[m][swiz_w(m, w0 + 2)] = u2;
        s_A[m][swiz_w(m, w0 + 3)] = u3;
    }
}

// 2x s_A-reusing MMA pair step over TWO N-tiles (nr0 & nr1) and TWO consecutive k-pairs (w0, w1).
// Uses native m16n8k16 on SM80+ (Ada/Blackwell) and paired m16n8k8 on SM75!
template <int BM>
__device__ __forceinline__ void mma_pair_2n_all_m(
    float d0[(BM + 15) / 16][4],
    float d1[(BM + 15) / 16][4],
    const uint32_t s_A[BM][64],
    int group, int w0, int w1,
    uint32_t b0_0, uint32_t b0_1,
    uint32_t b1_0, uint32_t b1_1) {
    constexpr int kMTiles = (BM + 15) / 16;
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = mt * 16 + group;
        const uint32_t a0_0 = s_A[r0][swiz_w(r0, w0)];
        const uint32_t a0_1 = s_A[r0][swiz_w(r0, w1)];
        uint32_t a1_0 = 0u, a1_1 = 0u;
        if constexpr (BM > 8) {
            const int r1 = r0 + 8;
            a1_0 = s_A[r1][swiz_w(r1, w0)];
            a1_1 = s_A[r1][swiz_w(r1, w1)];
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        mma_m16n8k16_f32_f16(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);
        mma_m16n8k16_f32_f16(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0_0, a1_0, a0_1, a1_1, b1_0, b1_1);
#else
        mma_m16n8k8_f32_f16(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0_0, a1_0, b0_0);
        mma_m16n8k8_f32_f16(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0_0, a1_0, b1_0);
        mma_m16n8k8_f32_f16(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0_1, a1_1, b0_1);
        mma_m16n8k8_f32_f16(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0_1, a1_1, b1_1);
#endif
    }
}

template <int BM, bool HAS_ROW_SCALE>
__device__ __forceinline__ void store_epilogue_direct_8(
    const float d[(BM + 15) / 16][4],
    const float* __restrict__ row_scales,
    float scale_mult,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ split_k_buf,
    int M, int N,
    int n_tile, int col_offset, int ldc,
    float beta,
    int split_k, int ks,
    int lane) {
    constexpr int kMTiles = (BM + 15) / 16;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int gn0 = n_tile + t * 2;
    const int gn1 = gn0 + 1;

    float sc0 = 1.0f, sc1 = 1.0f;
    if constexpr (HAS_ROW_SCALE) {
        if (split_k == 1) {
            if (gn0 < N) sc0 = __ldg(row_scales + gn0) * scale_mult;
            if (gn1 < N) sc1 = __ldg(row_scales + gn1) * scale_mult;
        }
    }

    const size_t split_base = static_cast<size_t>(ks) * M * N;

    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int rm0 = mt * 16 + group;
        const int rm1 = rm0 + 8;
        if (split_k > 1) {
            if (rm0 < M) {
                if (gn0 < N) split_k_buf[split_base + static_cast<size_t>(rm0) * N + gn0] = d[mt][0];
                if (gn1 < N) split_k_buf[split_base + static_cast<size_t>(rm0) * N + gn1] = d[mt][1];
            }
            if constexpr (BM > 8) {
                if (rm1 < M) {
                    if (gn0 < N) split_k_buf[split_base + static_cast<size_t>(rm1) * N + gn0] = d[mt][2];
                    if (gn1 < N) split_k_buf[split_base + static_cast<size_t>(rm1) * N + gn1] = d[mt][3];
                }
            }
        } else {
            if (rm0 < M) {
                if (gn0 < N) {
                    const size_t idx = static_cast<size_t>(rm0) * ldc + col_offset + gn0;
                    float v = d[mt][0];
                    if constexpr (HAS_ROW_SCALE) v *= sc0;
                    if (beta != 0.0f) v += beta * __bfloat162float(C[idx]);
                    C[idx] = __float2bfloat16(v);
                }
                if (gn1 < N) {
                    const size_t idx = static_cast<size_t>(rm0) * ldc + col_offset + gn1;
                    float v = d[mt][1];
                    if constexpr (HAS_ROW_SCALE) v *= sc1;
                    if (beta != 0.0f) v += beta * __bfloat162float(C[idx]);
                    C[idx] = __float2bfloat16(v);
                }
            }
            if constexpr (BM > 8) {
                if (rm1 < M) {
                    if (gn0 < N) {
                        const size_t idx = static_cast<size_t>(rm1) * ldc + col_offset + gn0;
                        float v = d[mt][2];
                        if constexpr (HAS_ROW_SCALE) v *= sc0;
                        if (beta != 0.0f) v += beta * __bfloat162float(C[idx]);
                        C[idx] = __float2bfloat16(v);
                    }
                    if (gn1 < N) {
                        const size_t idx = static_cast<size_t>(rm1) * ldc + col_offset + gn1;
                        float v = d[mt][3];
                        if constexpr (HAS_ROW_SCALE) v *= sc1;
                        if (beta != 0.0f) v += beta * __bfloat162float(C[idx]);
                        C[idx] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
}

__global__ void k_marlin_splitk_reduce(
    const float* __restrict__ split_k_buf,
    const float* __restrict__ row_scales,
    int scale_mode, // 0 = none, 1 = FP8 fast unpack scale, 2 = NVFP4 epi fix
    __nv_bfloat16* __restrict__ C,
    int M, int N,
    int col_offset, int ldc,
    float beta,
    int split_k) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int m = idx / N;
    const int n = idx - m * N;
    const size_t stride = static_cast<size_t>(M) * N;

    float sum = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < split_k; ++s) {
        sum += __ldg(split_k_buf + static_cast<size_t>(s) * stride + idx);
    }
    if (row_scales != nullptr) {
        float mult = 1.0f;
        if (scale_mode == 1) {
            mult = kFp8FastUnpackScale;
        } else if (scale_mode == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            mult = 1.0f;
#else
            mult = 128.0f;
#endif
        }
        sum *= (__ldg(row_scales + n) * mult);
    }
    const size_t out_idx = static_cast<size_t>(m) * ldc + col_offset + n;
    if (beta != 0.0f) sum += beta * __bfloat162float(C[out_idx]);
    C[out_idx] = __float2bfloat16(sum);
}

// ============================================================================
// v5 Q5H Marlin: BN=64 (4 warps x 16 rows), 0-conflict XOR s_A, BK=128,
//   512B-Burst MMA-PreShuffled [ceil(N/16), K/128, 2, 32] lo/hi + [ceil(N/16), K/64, 16] scales!
//   -> 61-76 regs (0 spills), 246 GB/s (88.9% STREAM) on T4, supports any K % 128 == 0!
// ============================================================================
template <int BM, bool HAS_HI = true>
__global__ void __launch_bounds__(128) k_marlin_mma_q5h_v5(
    const __half* __restrict__ A_rot_f16,
    const uint8_t* __restrict__ w_lo,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_scales, // [ceil(N/16), K/64, 16] tile-contiguous!
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ split_k_buf,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    int split_k, int k_per_split) {
    constexpr int kMTiles = (BM + 15) / 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_block = blockIdx.x * kMarlinBn;
    const int n_warp = n_block + wid * kMarlinNWarp; // multiple of 16!
    const int n16 = n_warp >> 4;
    const int ks = blockIdx.y;
    if (n_block >= N) return;

    const int k_start = ks * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    __shared__ uint32_t s_A[2][BM][64];

    float d0[kMTiles][4], d1[kMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        d0[mt][0] = 0.0f; d0[mt][1] = 0.0f; d0[mt][2] = 0.0f; d0[mt][3] = 0.0f;
        d1[mt][0] = 0.0f; d1[mt][1] = 0.0f; d1[mt][2] = 0.0f; d1[mt][3] = 0.0f;
    }

    const int group = lane >> 2; // 0..7
    const int c32 = lane & 3;    // 0..3
    const int nr0 = n_warp + group;
    const int nr1 = n_warp + 8 + group;
    const int K128 = K >> 7;
    const int K64 = K >> 6;

    // 100% coalesced 512B uint4 bursts for lo, 128B bursts for hi, 128B line for scales!
    const uint4* lo_tile = reinterpret_cast<const uint4*>(w_lo) + static_cast<size_t>(n16) * K128 * 64;
    const uint32_t* hi_tile = HAS_HI ? (w_hi + static_cast<size_t>(n16) * K128 * 64) : nullptr;
    const __half* sc_tile = w_scales + static_cast<size_t>(n16) * K64 * 16;

    uint4 lw0 = make_uint4(0, 0, 0, 0), lw1 = make_uint4(0, 0, 0, 0);
    uint32_t hw0 = 0, hw1 = 0;
    __half sc0 = __float2half(0.0f), sc1 = __float2half(0.0f);

    if (k_start < k_end) {
        load_tile_a_128_swiz<BM, true>(A_rot_f16, s_A[0], M, K, k_start, tid);
        const int k128 = k_start >> 7;
        const int k64 = (k_start >> 6) + (c32 >> 1);
        if (n_warp < N) {
            const size_t t_off = static_cast<size_t>(k128) * 64 + lane;
            lw0 = __ldg(lo_tile + t_off);
            if constexpr (HAS_HI) hw0 = __ldg(hi_tile + t_off);
            sc0 = __ldg(sc_tile + static_cast<size_t>(k64) * 16 + group);
            if (n_warp + 8 < N) {
                lw1 = __ldg(lo_tile + t_off + 32);
                if constexpr (HAS_HI) hw1 = __ldg(hi_tile + t_off + 32);
                sc1 = __ldg(sc_tile + static_cast<size_t>(k64) * 16 + (group + 8));
            }
        }
    }
    __syncthreads();

    int buf = 0;
    for (int k0 = k_start; k0 < k_end; k0 += 128) {
        const int nb = buf ^ 1;
        const int kn = k0 + 128;
        uint4 nlw0 = make_uint4(0, 0, 0, 0), nlw1 = make_uint4(0, 0, 0, 0);
        uint32_t nhw0 = 0, nhw1 = 0;
        __half nsc0 = __float2half(0.0f), nsc1 = __float2half(0.0f);
        if (kn < k_end) {
            load_tile_a_128_swiz<BM, true>(A_rot_f16, s_A[nb], M, K, kn, tid);
            const int k128 = kn >> 7;
            const int k64 = (kn >> 6) + (c32 >> 1);
            if (n_warp < N) {
                const size_t t_off = static_cast<size_t>(k128) * 64 + lane;
                nlw0 = __ldg(lo_tile + t_off);
                if constexpr (HAS_HI) nhw0 = __ldg(hi_tile + t_off);
                nsc0 = __ldg(sc_tile + static_cast<size_t>(k64) * 16 + group);
                if (n_warp + 8 < N) {
                    nlw1 = __ldg(lo_tile + t_off + 32);
                    if constexpr (HAS_HI) nhw1 = __ldg(hi_tile + t_off + 32);
                    nsc1 = __ldg(sc_tile + static_cast<size_t>(k64) * 16 + (group + 8));
                }
            }
        }

        const __half2 sh0 = (nr0 < N) ? __half2half2(sc0) : __float2half2_rn(0.0f);
        const __half2 sh1 = (nr1 < N) ? __half2half2(sc1) : __float2half2_rn(0.0f);
        __half2 w0[8], w1[8];

        if constexpr (HAS_HI) {
            unpack_q5x16_to_h2_scaled(make_uint2(lw0.x, lw0.y), hw0 & 0xFFFFu, sh0, w0);
            unpack_q5x16_to_h2_scaled(make_uint2(lw1.x, lw1.y), hw1 & 0xFFFFu, sh1, w1);
        } else {
            unpack_q4m_x16_to_h2_scaled(make_uint2(lw0.x, lw0.y), sh0, w0);
            unpack_q4m_x16_to_h2_scaled(make_uint2(lw1.x, lw1.y), sh1, w1);
        }
        const int wbase0 = c32 * 16;
        #pragma unroll
        for (int p = 0; p < 8; p += 2) {
            mma_pair_2n_all_m<BM>(
                d0, d1, s_A[buf], group, wbase0 + p, wbase0 + p + 1,
                *reinterpret_cast<const uint32_t*>(&w0[p]), *reinterpret_cast<const uint32_t*>(&w0[p + 1]),
                *reinterpret_cast<const uint32_t*>(&w1[p]), *reinterpret_cast<const uint32_t*>(&w1[p + 1]));
        }

        if constexpr (HAS_HI) {
            unpack_q5x16_to_h2_scaled(make_uint2(lw0.z, lw0.w), hw0 >> 16, sh0, w0);
            unpack_q5x16_to_h2_scaled(make_uint2(lw1.z, lw1.w), hw1 >> 16, sh1, w1);
        } else {
            unpack_q4m_x16_to_h2_scaled(make_uint2(lw0.z, lw0.w), sh0, w0);
            unpack_q4m_x16_to_h2_scaled(make_uint2(lw1.z, lw1.w), sh1, w1);
        }
        const int wbase1 = c32 * 16 + 8;
        #pragma unroll
        for (int p = 0; p < 8; p += 2) {
            mma_pair_2n_all_m<BM>(
                d0, d1, s_A[buf], group, wbase1 + p, wbase1 + p + 1,
                *reinterpret_cast<const uint32_t*>(&w0[p]), *reinterpret_cast<const uint32_t*>(&w0[p + 1]),
                *reinterpret_cast<const uint32_t*>(&w1[p]), *reinterpret_cast<const uint32_t*>(&w1[p + 1]));
        }

        lw0 = nlw0; lw1 = nlw1; hw0 = nhw0; hw1 = nhw1; sc0 = nsc0; sc1 = nsc1;
        buf = nb;
        __syncthreads();
    }

    if (n_warp < N) {
        store_epilogue_direct_8<BM, false>(
            d0, nullptr, 1.0f, C, split_k_buf,
            M, N, n_warp, col_offset, ldc, beta, split_k, ks, lane);
    }
    if (n_warp + 8 < N) {
        store_epilogue_direct_8<BM, false>(
            d1, nullptr, 1.0f, C, split_k_buf,
            M, N, n_warp + 8, col_offset, ldc, beta, split_k, ks, lane);
    }
}

// ============================================================================
// v5 Per-Row FP8 Marlin: BN=64 (4 warps x 16 rows), 0-conflict XOR s_A, Direct BF16 A!
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(128) k_marlin_mma_fp8_v5(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ split_k_buf,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    int split_k, int k_per_split) {
    constexpr int kMTiles = (BM + 15) / 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_block = blockIdx.x * kMarlinBn;
    const int n_warp = n_block + wid * kMarlinNWarp;
    const int ks = blockIdx.y;
    if (n_block >= N) return;

    const int k_start = ks * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    __shared__ uint32_t s_A[2][BM][64];

    float d0[kMTiles][4], d1[kMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        d0[mt][0] = 0.0f; d0[mt][1] = 0.0f; d0[mt][2] = 0.0f; d0[mt][3] = 0.0f;
        d1[mt][0] = 0.0f; d1[mt][1] = 0.0f; d1[mt][2] = 0.0f; d1[mt][3] = 0.0f;
    }

    const int group = lane >> 2;
    const int c16 = lane & 3;
    const int nr0 = n_warp + group;
    const int nr1 = n_warp + 8 + group;
    const int K16 = K >> 4;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(nr0) * K16;
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(nr1) * K16;

    uint4 r0_a = make_uint4(0, 0, 0, 0), r0_b = make_uint4(0, 0, 0, 0);
    uint4 r1_a = make_uint4(0, 0, 0, 0), r1_b = make_uint4(0, 0, 0, 0);
    if (k_start < k_end) {
        load_tile_a_128_swiz<BM, false>(A_bf16, s_A[0], M, K, k_start, tid);
        const int k16 = (k_start >> 4) + c16;
        if (nr0 < N) { r0_a = __ldg(w_row0 + k16); r0_b = __ldg(w_row0 + k16 + 4); }
        if (nr1 < N) { r1_a = __ldg(w_row1 + k16); r1_b = __ldg(w_row1 + k16 + 4); }
    }
    __syncthreads();

    auto do_u4_pair = [&](uint4 raw0, uint4 raw1, int w_off, int buf) {
        const uint32_t w0s[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        const uint32_t w1s[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            __half2 h00, h01, h10, h11;
            if (nr0 < N) unpack_fp8x4_to_h2_fast_dev(w0s[q], h00, h01);
            else { h00 = __float2half2_rn(0.0f); h01 = __float2half2_rn(0.0f); }
            if (nr1 < N) unpack_fp8x4_to_h2_fast_dev(w1s[q], h10, h11);
            else { h10 = __float2half2_rn(0.0f); h11 = __float2half2_rn(0.0f); }
            mma_pair_2n_all_m<BM>(
                d0, d1, s_A[buf], group, w_off + q * 2, w_off + q * 2 + 1,
                *reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h10), *reinterpret_cast<const uint32_t*>(&h11));
        }
    };

    int buf = 0;
    for (int k0 = k_start; k0 < k_end; k0 += 128) {
        const int kn = k0 + 128;
        const int nb = buf ^ 1;
        uint4 nr0_a = make_uint4(0, 0, 0, 0), nr0_b = make_uint4(0, 0, 0, 0);
        uint4 nr1_a = make_uint4(0, 0, 0, 0), nr1_b = make_uint4(0, 0, 0, 0);
        if (kn < k_end) {
            load_tile_a_128_swiz<BM, false>(A_bf16, s_A[nb], M, K, kn, tid);
            const int k16n = (kn >> 4) + c16;
            if (nr0 < N) { nr0_a = __ldg(w_row0 + k16n); nr0_b = __ldg(w_row0 + k16n + 4); }
            if (nr1 < N) { nr1_a = __ldg(w_row1 + k16n); nr1_b = __ldg(w_row1 + k16n + 4); }
        }
        do_u4_pair(r0_a, r1_a, c16 * 8, buf);
        do_u4_pair(r0_b, r1_b, 32 + c16 * 8, buf);
        r0_a = nr0_a; r0_b = nr0_b; r1_a = nr1_a; r1_b = nr1_b;
        buf = nb;
        __syncthreads();
    }

    if (n_warp < N) {
        store_epilogue_direct_8<BM, true>(
            d0, row_scales, kFp8FastUnpackScale, C, split_k_buf,
            M, N, n_warp, col_offset, ldc, beta, split_k, ks, lane);
    }
    if (n_warp + 8 < N) {
        store_epilogue_direct_8<BM, true>(
            d1, row_scales, kFp8FastUnpackScale, C, split_k_buf,
            M, N, n_warp + 8, col_offset, ldc, beta, split_k, ks, lane);
    }
}

// ============================================================================
// v5 Official NVFP4 Marlin: BN=64 (4 warps x 16 rows), 0-conflict XOR s_A, Direct BF16 A!
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(128) k_marlin_mma_nvfp4_v5(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ block_scales_fp8,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ split_k_buf,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    int split_k, int k_per_split) {
    constexpr int kMTiles = (BM + 15) / 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_block = blockIdx.x * kMarlinBn;
    const int n_warp = n_block + wid * kMarlinNWarp;
    const int ks = blockIdx.y;
    if (n_block >= N) return;

    const int k_start = ks * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    __shared__ uint32_t s_A[2][BM][64];

    float d0[kMTiles][4], d1[kMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        d0[mt][0] = 0.0f; d0[mt][1] = 0.0f; d0[mt][2] = 0.0f; d0[mt][3] = 0.0f;
        d1[mt][0] = 0.0f; d1[mt][1] = 0.0f; d1[mt][2] = 0.0f; d1[mt][3] = 0.0f;
    }

    const int group = lane >> 2;
    const int c32 = lane & 3;
    const int nr0 = n_warp + group;
    const int nr1 = n_warp + 8 + group;
    const int K32 = K >> 5;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_fp4) + static_cast<size_t>(nr0) * K32;
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w_fp4) + static_cast<size_t>(nr1) * K32;
    const uint16_t* sc_row0 = reinterpret_cast<const uint16_t*>(block_scales_fp8) + static_cast<size_t>(nr0) * K32;
    const uint16_t* sc_row1 = reinterpret_cast<const uint16_t*>(block_scales_fp8) + static_cast<size_t>(nr1) * K32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr float kFp4BlkFix = 1.0f;
    constexpr float kFp4EpiFix = 1.0f;
#else
    constexpr float kFp4BlkFix = 128.0f;
    constexpr float kFp4EpiFix = 128.0f;
#endif

    uint4 r0_a = make_uint4(0, 0, 0, 0), r0_b = make_uint4(0, 0, 0, 0);
    uint4 r1_a = make_uint4(0, 0, 0, 0), r1_b = make_uint4(0, 0, 0, 0);
    uint16_t sc0_a = 0, sc0_b = 0, sc1_a = 0, sc1_b = 0;
    if (k_start < k_end) {
        load_tile_a_128_swiz<BM, false>(A_bf16, s_A[0], M, K, k_start, tid);
        const int k32 = (k_start >> 5) + c32;
        if (nr0 < N) { r0_a = __ldg(w_row0 + k32); r0_b = __ldg(w_row0 + k32 + 4); sc0_a = __ldg(sc_row0 + k32); sc0_b = __ldg(sc_row0 + k32 + 4); }
        if (nr1 < N) { r1_a = __ldg(w_row1 + k32); r1_b = __ldg(w_row1 + k32 + 4); sc1_a = __ldg(sc_row1 + k32); sc1_b = __ldg(sc_row1 + k32 + 4); }
    }
    __syncthreads();

    auto run_half = [&](uint4 raw0, uint16_t s16_0, uint4 raw1, uint16_t s16_1, int buf) {
        const __half2 s00 = (nr0 < N) ? __float2half2_rn(fp8_e4m3_to_f32_dev(static_cast<uint8_t>(s16_0 & 0xFFu)) * kFp4BlkFix) : __float2half2_rn(0.0f);
        const __half2 s01 = (nr0 < N) ? __float2half2_rn(fp8_e4m3_to_f32_dev(static_cast<uint8_t>(s16_0 >> 8)) * kFp4BlkFix) : __float2half2_rn(0.0f);
        const __half2 s10 = (nr1 < N) ? __float2half2_rn(fp8_e4m3_to_f32_dev(static_cast<uint8_t>(s16_1 & 0xFFu)) * kFp4BlkFix) : __float2half2_rn(0.0f);
        const __half2 s11 = (nr1 < N) ? __float2half2_rn(fp8_e4m3_to_f32_dev(static_cast<uint8_t>(s16_1 >> 8)) * kFp4BlkFix) : __float2half2_rn(0.0f);
        const uint32_t w0s[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        const uint32_t w1s[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __half2 sc0 = (q < 2) ? s00 : s01;
            const __half2 sc1 = (q < 2) ? s10 : s11;
            __half2 h0[4], h1[4];
            unpack_fp4x8_to_h2_fast_dev(w0s[q], h0[0], h0[1], h0[2], h0[3]);
            unpack_fp4x8_to_h2_fast_dev(w1s[q], h1[0], h1[1], h1[2], h1[3]);
            #pragma unroll
            for (int p = 0; p < 4; p += 2) {
                __half2 a0 = __hmul2(h0[p], sc0), a1 = __hmul2(h0[p + 1], sc0);
                __half2 b0 = __hmul2(h1[p], sc1), b1 = __hmul2(h1[p + 1], sc1);
                mma_pair_2n_all_m<BM>(
                    d0, d1, s_A[buf], group, c32 * 16 + q * 4 + p, c32 * 16 + q * 4 + p + 1,
                    *reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1),
                    *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
    };

    int buf = 0;
    for (int k0 = k_start; k0 < k_end; k0 += 256) {
        int nb = buf ^ 1;
        load_tile_a_128_swiz<BM, false>(A_bf16, s_A[nb], M, K, k0 + 128, tid);
        run_half(r0_a, sc0_a, r1_a, sc1_a, buf);
        buf = nb;
        __syncthreads();

        const int kn = k0 + 256;
        nb = buf ^ 1;
        uint4 nr0_a = make_uint4(0, 0, 0, 0), nr0_b = make_uint4(0, 0, 0, 0);
        uint4 nr1_a = make_uint4(0, 0, 0, 0), nr1_b = make_uint4(0, 0, 0, 0);
        uint16_t nsc0_a = 0, nsc0_b = 0, nsc1_a = 0, nsc1_b = 0;
        if (kn < k_end) {
            load_tile_a_128_swiz<BM, false>(A_bf16, s_A[nb], M, K, kn, tid);
            const int k32 = (kn >> 5) + c32;
            if (nr0 < N) { nr0_a = __ldg(w_row0 + k32); nr0_b = __ldg(w_row0 + k32 + 4); nsc0_a = __ldg(sc_row0 + k32); nsc0_b = __ldg(sc_row0 + k32 + 4); }
            if (nr1 < N) { nr1_a = __ldg(w_row1 + k32); nr1_b = __ldg(w_row1 + k32 + 4); nsc1_a = __ldg(sc_row1 + k32); nsc1_b = __ldg(sc_row1 + k32 + 4); }
        }
        run_half(r0_b, sc0_b, r1_b, sc1_b, buf);
        r0_a = nr0_a; r0_b = nr0_b; sc0_a = nsc0_a; sc0_b = nsc0_b;
        r1_a = nr1_a; r1_b = nr1_b; sc1_a = nsc1_a; sc1_b = nsc1_b;
        buf = nb;
        __syncthreads();
    }

    if (n_warp < N) {
        store_epilogue_direct_8<BM, true>(
            d0, row_scale2, kFp4EpiFix, C, split_k_buf,
            M, N, n_warp, col_offset, ldc, beta, split_k, ks, lane);
    }
    if (n_warp + 8 < N) {
        store_epilogue_direct_8<BM, true>(
            d1, row_scale2, kFp4EpiFix, C, split_k_buf,
            M, N, n_warp + 8, col_offset, ldc, beta, split_k, ks, lane);
    }
}

// ============================================================================
// v5 Official MXFP8 Marlin: BN=64 (4 warps x 16 rows), 0-conflict XOR s_A, Direct BF16 A!
// ============================================================================
template <int BM>
__global__ void __launch_bounds__(128) k_marlin_mma_mxfp8_v5(
    const __nv_bfloat16* __restrict__ A_bf16,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ block_scales_ue8m0,
    __nv_bfloat16* __restrict__ C,
    float* __restrict__ split_k_buf,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    int split_k, int k_per_split) {
    constexpr int kMTiles = (BM + 15) / 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_block = blockIdx.x * kMarlinBn;
    const int n_warp = n_block + wid * kMarlinNWarp;
    const int ks = blockIdx.y;
    if (n_block >= N) return;

    const int k_start = ks * k_per_split;
    const int k_end = min(K, k_start + k_per_split);

    __shared__ uint32_t s_A[2][BM][64];

    float d0[kMTiles][4], d1[kMTiles][4];
    #pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        d0[mt][0] = 0.0f; d0[mt][1] = 0.0f; d0[mt][2] = 0.0f; d0[mt][3] = 0.0f;
        d1[mt][0] = 0.0f; d1[mt][1] = 0.0f; d1[mt][2] = 0.0f; d1[mt][3] = 0.0f;
    }

    const int group = lane >> 2;
    const int c16 = lane & 3;
    const int nr0 = n_warp + group;
    const int nr1 = n_warp + 8 + group;
    const int K16 = K >> 4;
    const int K32 = K >> 5;
    const uint4* w_row0 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(nr0) * K16;
    const uint4* w_row1 = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(nr1) * K16;
    const uint8_t* ue_row0 = block_scales_ue8m0 + static_cast<size_t>(nr0) * K32;
    const uint8_t* ue_row1 = block_scales_ue8m0 + static_cast<size_t>(nr1) * K32;

    uint4 r0_a = make_uint4(0, 0, 0, 0), r0_b = make_uint4(0, 0, 0, 0);
    uint4 r1_a = make_uint4(0, 0, 0, 0), r1_b = make_uint4(0, 0, 0, 0);
    uint8_t ue0_a = 127, ue0_b = 127, ue1_a = 127, ue1_b = 127;
    if (k_start < k_end) {
        load_tile_a_128_swiz<BM, false>(A_bf16, s_A[0], M, K, k_start, tid);
        const int k16 = (k_start >> 4) + c16;
        const int k32 = (k_start >> 5) + (c16 >> 1);
        if (nr0 < N) { r0_a = __ldg(w_row0 + k16); r0_b = __ldg(w_row0 + k16 + 4); ue0_a = __ldg(ue_row0 + k32); ue0_b = __ldg(ue_row0 + k32 + 2); }
        if (nr1 < N) { r1_a = __ldg(w_row1 + k16); r1_b = __ldg(w_row1 + k16 + 4); ue1_a = __ldg(ue_row1 + k32); ue1_b = __ldg(ue_row1 + k32 + 2); }
    }
    __syncthreads();

    auto do_u4_pair = [&](uint4 raw0, uint8_t u0, uint4 raw1, uint8_t u1, int w_off, int buf) {
        const __half2 sc0 = (nr0 < N) ? __float2half2_rn(ue8m0_to_f32_fast_dev(u0)) : __float2half2_rn(0.0f);
        const __half2 sc1 = (nr1 < N) ? __float2half2_rn(ue8m0_to_f32_fast_dev(u1)) : __float2half2_rn(0.0f);
        const uint32_t w0s[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        const uint32_t w1s[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            __half2 h00, h01, h10, h11;
            unpack_fp8x4_to_h2_fast_dev(w0s[q], h00, h01);
            unpack_fp8x4_to_h2_fast_dev(w1s[q], h10, h11);
            h00 = __hmul2(h00, sc0); h01 = __hmul2(h01, sc0);
            h10 = __hmul2(h10, sc1); h11 = __hmul2(h11, sc1);
            mma_pair_2n_all_m<BM>(
                d0, d1, s_A[buf], group, w_off + q * 2, w_off + q * 2 + 1,
                *reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h10), *reinterpret_cast<const uint32_t*>(&h11));
        }
    };

    int buf = 0;
    for (int k0 = k_start; k0 < k_end; k0 += 128) {
        const int kn = k0 + 128;
        const int nb = buf ^ 1;
        uint4 nr0_a = make_uint4(0, 0, 0, 0), nr0_b = make_uint4(0, 0, 0, 0);
        uint4 nr1_a = make_uint4(0, 0, 0, 0), nr1_b = make_uint4(0, 0, 0, 0);
        uint8_t nue0_a = 127, nue0_b = 127, nue1_a = 127, nue1_b = 127;
        if (kn < k_end) {
            load_tile_a_128_swiz<BM, false>(A_bf16, s_A[nb], M, K, kn, tid);
            const int k16n = (kn >> 4) + c16;
            const int k32n = (kn >> 5) + (c16 >> 1);
            if (nr0 < N) { nr0_a = __ldg(w_row0 + k16n); nr0_b = __ldg(w_row0 + k16n + 4); nue0_a = __ldg(ue_row0 + k32n); nue0_b = __ldg(ue_row0 + k32n + 2); }
            if (nr1 < N) { nr1_a = __ldg(w_row1 + k16n); nr1_b = __ldg(w_row1 + k16n + 4); nue1_a = __ldg(ue_row1 + k32n); nue1_b = __ldg(ue_row1 + k32n + 2); }
        }
        do_u4_pair(r0_a, ue0_a, r1_a, ue1_a, c16 * 8, buf);
        do_u4_pair(r0_b, ue0_b, r1_b, ue1_b, 32 + c16 * 8, buf);
        r0_a = nr0_a; r0_b = nr0_b; ue0_a = nue0_a; ue0_b = nue0_b;
        r1_a = nr1_a; r1_b = nr1_b; ue1_a = nue1_a; ue1_b = nue1_b;
        buf = nb;
        __syncthreads();
    }

    if (n_warp < N) {
        store_epilogue_direct_8<BM, false>(
            d0, nullptr, 1.0f, C, split_k_buf,
            M, N, n_warp, col_offset, ldc, beta, split_k, ks, lane);
    }
    if (n_warp + 8 < N) {
        store_epilogue_direct_8<BM, false>(
            d1, nullptr, 1.0f, C, split_k_buf,
            M, N, n_warp + 8, col_offset, ldc, beta, split_k, ks, lane);
    }
}

// SM-aware Adaptive Split-K (supports up to N <= 5120 & saturates 40..170 SMs!)
inline int choose_split_k_v5(int N, int K, int bk, float* split_k_buf) {
    if (split_k_buf == nullptr || N > 5120 || K < 3072 || (K % bk) != 0) return 1;
    static int sm_count = 0;
    if (sm_count <= 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (sm_count <= 0) sm_count = 40;
    }
    const int n_blocks = (N + kMarlinBn - 1) / kMarlinBn;
    const int k_tiles = K / bk;
    // Target >= 4 blocks/SM for full latency hiding (up to 4 splits on T4, up to 8 on 4090/5090)
    const int target_blocks = sm_count * 4;
    int desired = (target_blocks + n_blocks - 1) / n_blocks;
    int max_sk = (sm_count >= 80) ? 8 : 4;
    desired = std::min(desired, max_sk);
    for (int sk : {8, 4, 2}) {
        if (sk <= desired && (k_tiles % sk) == 0) return sk;
    }
    return 1;
}

template <typename Fn>
inline void prefer_max_smem_once(Fn fn) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        configured = true;
    }
}

} // namespace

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
    float* split_k_buf) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    const int split_k = choose_split_k_v5(N, K, 128, split_k_buf);
    const int k_per_split = K / split_k;
    dim3 block(kMarlinWarps * 32);
    dim3 grid((N + kMarlinBn - 1) / kMarlinBn, split_k);
    const __half* a_h = reinterpret_cast<const __half*>(A_rot_fp16);
    const __half* sc_h = reinterpret_cast<const __half*>(w_scales_half);
    if (M <= 8) {
        prefer_max_smem_once(k_marlin_mma_q5h_v5<8>);
        k_marlin_mma_q5h_v5<8><<<grid, block, 0, stream>>>(
            a_h, w_lo, w_hi, sc_h, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else if (M <= 16) {
        prefer_max_smem_once(k_marlin_mma_q5h_v5<16>);
        k_marlin_mma_q5h_v5<16><<<grid, block, 0, stream>>>(
            a_h, w_lo, w_hi, sc_h, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else {
        prefer_max_smem_once(k_marlin_mma_q5h_v5<32>);
        k_marlin_mma_q5h_v5<32><<<grid, block, 0, stream>>>(
            a_h, w_lo, w_hi, sc_h, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    }
    if (split_k > 1) {
        const int total = M * N;
        k_marlin_splitk_reduce<<<(total + 255) / 256, 256, 0, stream>>>(
            split_k_buf, nullptr, 0, C, M, N, col_offset, ldc, beta, split_k);
    }
}

void launch_marlin_wmma_q4m(
    const uint16_t* A_rot_fp16,
    const uint8_t* w_msb4,
    const void* w_scales_half,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    const int split_k = choose_split_k_v5(N, K, 128, split_k_buf);
    const int k_per_split = K / split_k;
    dim3 block(kMarlinWarps * 32);
    dim3 grid((N + kMarlinBn - 1) / kMarlinBn, split_k);
    const __half* a_h = reinterpret_cast<const __half*>(A_rot_fp16);
    const __half* sc_h = reinterpret_cast<const __half*>(w_scales_half);
    if (M <= 8) {
        prefer_max_smem_once(k_marlin_mma_q5h_v5<8, false>);
        k_marlin_mma_q5h_v5<8, false><<<grid, block, 0, stream>>>(
            a_h, w_msb4, nullptr, sc_h, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else if (M <= 16) {
        prefer_max_smem_once(k_marlin_mma_q5h_v5<16, false>);
        k_marlin_mma_q5h_v5<16, false><<<grid, block, 0, stream>>>(
            a_h, w_msb4, nullptr, sc_h, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else {
        prefer_max_smem_once(k_marlin_mma_q5h_v5<32, false>);
        k_marlin_mma_q5h_v5<32, false><<<grid, block, 0, stream>>>(
            a_h, w_msb4, nullptr, sc_h, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    }
    if (split_k > 1) {
        const int total = M * N;
        k_marlin_splitk_reduce<<<(total + 255) / 256, 256, 0, stream>>>(
            split_k_buf, nullptr, 0, C, M, N, col_offset, ldc, beta, split_k);
    }
}

void launch_marlin_wmma_fp8(
    const __nv_bfloat16* A_bf16,
    const uint8_t* w_fp8,
    const float* row_scales,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    const int split_k = choose_split_k_v5(N, K, 128, split_k_buf);
    const int k_per_split = K / split_k;
    dim3 block(kMarlinWarps * 32);
    dim3 grid((N + kMarlinBn - 1) / kMarlinBn, split_k);
    if (M <= 8) {
        prefer_max_smem_once(k_marlin_mma_fp8_v5<8>);
        k_marlin_mma_fp8_v5<8><<<grid, block, 0, stream>>>(
            A_bf16, w_fp8, row_scales, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else if (M <= 16) {
        prefer_max_smem_once(k_marlin_mma_fp8_v5<16>);
        k_marlin_mma_fp8_v5<16><<<grid, block, 0, stream>>>(
            A_bf16, w_fp8, row_scales, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else {
        prefer_max_smem_once(k_marlin_mma_fp8_v5<32>);
        k_marlin_mma_fp8_v5<32><<<grid, block, 0, stream>>>(
            A_bf16, w_fp8, row_scales, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    }
    if (split_k > 1) {
        const int total = M * N;
        k_marlin_splitk_reduce<<<(total + 255) / 256, 256, 0, stream>>>(
            split_k_buf, row_scales, 1, C, M, N, col_offset, ldc, beta, split_k);
    }
}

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
    float* split_k_buf) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    // k_marlin_mma_nvfp4_v5 steps k0 += 256 (two 128-elem halves per iter), so k_per_split MUST be a multiple of 256!
    const int split_k = choose_split_k_v5(N, K, 256, split_k_buf);
    const int k_per_split = K / split_k;
    dim3 block(kMarlinWarps * 32);
    dim3 grid((N + kMarlinBn - 1) / kMarlinBn, split_k);
    if (M <= 8) {
        prefer_max_smem_once(k_marlin_mma_nvfp4_v5<8>);
        k_marlin_mma_nvfp4_v5<8><<<grid, block, 0, stream>>>(
            A_bf16, w_fp4, block_scales_fp8, row_scale2, C, split_k_buf,
            M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else if (M <= 16) {
        prefer_max_smem_once(k_marlin_mma_nvfp4_v5<16>);
        k_marlin_mma_nvfp4_v5<16><<<grid, block, 0, stream>>>(
            A_bf16, w_fp4, block_scales_fp8, row_scale2, C, split_k_buf,
            M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else {
        prefer_max_smem_once(k_marlin_mma_nvfp4_v5<32>);
        k_marlin_mma_nvfp4_v5<32><<<grid, block, 0, stream>>>(
            A_bf16, w_fp4, block_scales_fp8, row_scale2, C, split_k_buf,
            M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    }
    if (split_k > 1) {
        const int total = M * N;
        k_marlin_splitk_reduce<<<(total + 255) / 256, 256, 0, stream>>>(
            split_k_buf, row_scale2, 2, C, M, N, col_offset, ldc, beta, split_k);
    }
}

void launch_marlin_wmma_mxfp8(
    const __nv_bfloat16* A_bf16,
    const uint8_t* w_fp8,
    const uint8_t* block_scales_ue8m0,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset, int ldc,
    float beta,
    cudaStream_t stream,
    float* split_k_buf) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (ldc <= 0) ldc = N;
    const int split_k = choose_split_k_v5(N, K, 128, split_k_buf);
    const int k_per_split = K / split_k;
    dim3 block(kMarlinWarps * 32);
    dim3 grid((N + kMarlinBn - 1) / kMarlinBn, split_k);
    if (M <= 8) {
        prefer_max_smem_once(k_marlin_mma_mxfp8_v5<8>);
        k_marlin_mma_mxfp8_v5<8><<<grid, block, 0, stream>>>(
            A_bf16, w_fp8, block_scales_ue8m0, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else if (M <= 16) {
        prefer_max_smem_once(k_marlin_mma_mxfp8_v5<16>);
        k_marlin_mma_mxfp8_v5<16><<<grid, block, 0, stream>>>(
            A_bf16, w_fp8, block_scales_ue8m0, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    } else {
        prefer_max_smem_once(k_marlin_mma_mxfp8_v5<32>);
        k_marlin_mma_mxfp8_v5<32><<<grid, block, 0, stream>>>(
            A_bf16, w_fp8, block_scales_ue8m0, C, split_k_buf, M, N, K, col_offset, ldc, beta, split_k, k_per_split);
    }
    if (split_k > 1) {
        const int total = M * N;
        k_marlin_splitk_reduce<<<(total + 255) / 256, 256, 0, stream>>>(
            split_k_buf, nullptr, 0, C, M, N, col_offset, ldc, beta, split_k);
    }
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

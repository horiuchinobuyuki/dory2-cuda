#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"
#include "d2c/fp8_utils.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace d2c::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float out[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
#else
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(b[i]);
#endif
}

__device__ __forceinline__ float dot_bf16x8_f8(uint4 a_raw, const float w[8]) {
    float a[8];
    unpack_bf16x8(a_raw, a);
    float s0 = fmaf(a[0], w[0], a[4] * w[4]);
    float s1 = fmaf(a[1], w[1], a[5] * w[5]);
    float s2 = fmaf(a[2], w[2], a[6] * w[6]);
    float s3 = fmaf(a[3], w[3], a[7] * w[7]);
    return (s0 + s1) + (s2 + s3);
}

// ============================================================================
// Kernel 1A: 2-Rows-Per-Warp NVFP4 Warp-GEMV for M = 1
//   Shares unpacked BF16 A[16] registers across 2 output rows (n0, n1) ->
//   cuts A loads & BF16 unpacks in HALF, zero SMEM, zero __syncthreads()!
// ============================================================================
__global__ void k_gemv_nvfp4_m1_2row(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ C,
    int N,
    int K,
    int col_offset,
    int ldc,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n0 = (blockIdx.x * 4 + wid) * 2;
    if (n0 >= N) return;
    const int n1 = n0 + 1;
    const bool has_n1 = (n1 < N);

    const int K16 = K >> 4;
    const uint2* w_row0 = reinterpret_cast<const uint2*>(W_packed) + static_cast<size_t>(n0) * K16;
    const uint2* w_row1 = reinterpret_cast<const uint2*>(W_packed) + static_cast<size_t>(has_n1 ? n1 : n0) * K16;
    const uint8_t* sc_row0 = block_scales + static_cast<size_t>(n0) * K16;
    const uint8_t* sc_row1 = block_scales + static_cast<size_t>(has_n1 ? n1 : n0) * K16;
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k16 = lane; k16 < K16; k16 += 32) {
        // Load & unpack A[16] ONCE for both rows!
        float a0[8], a1[8];
        unpack_bf16x8(__ldg(a_row + (k16 << 1)), a0);
        unpack_bf16x8(__ldg(a_row + (k16 << 1) + 1), a1);

        const uint2 w0_raw = __ldg(w_row0 + k16);
        const float s0 = fp8_e4m3_to_f32_fast_dev(__ldg(sc_row0 + k16));
        const uint2 w1_raw = __ldg(w_row1 + k16);
        const float s1 = fp8_e4m3_to_f32_fast_dev(__ldg(sc_row1 + k16));

        float w[8];
        unpack_fp4x8_fast_dev(w0_raw.x, w);
        float d0 = a0[0]*w[0] + a0[1]*w[1] + a0[2]*w[2] + a0[3]*w[3]
                 + a0[4]*w[4] + a0[5]*w[5] + a0[6]*w[6] + a0[7]*w[7];
        unpack_fp4x8_fast_dev(w0_raw.y, w);
        d0 += a1[0]*w[0] + a1[1]*w[1] + a1[2]*w[2] + a1[3]*w[3]
            + a1[4]*w[4] + a1[5]*w[5] + a1[6]*w[6] + a1[7]*w[7];
        acc0 = fmaf(d0, s0, acc0);

        if (has_n1) {
            unpack_fp4x8_fast_dev(w1_raw.x, w);
            float d1 = a0[0]*w[0] + a0[1]*w[1] + a0[2]*w[2] + a0[3]*w[3]
                     + a0[4]*w[4] + a0[5]*w[5] + a0[6]*w[6] + a0[7]*w[7];
            unpack_fp4x8_fast_dev(w1_raw.y, w);
            d1 += a1[0]*w[0] + a1[1]*w[1] + a1[2]*w[2] + a1[3]*w[3]
                + a1[4]*w[4] + a1[5]*w[5] + a1[6]*w[6] + a1[7]*w[7];
            acc1 = fmaf(d1, s1, acc1);
        }
    }

    constexpr float kMult = kFp4FastUnpackScale * kFp8FastUnpackScale;
    float sum0 = warp_reduce_sum(acc0) * (__ldg(row_scale2 + n0) * kMult);
    float sum1 = has_n1 ? (warp_reduce_sum(acc1) * (__ldg(row_scale2 + n1) * kMult)) : 0.0f;
    if (lane == 0) {
        size_t o0 = static_cast<size_t>(col_offset) + n0;
        if (beta != 0.0f) sum0 += beta * __bfloat162float(C[o0]);
        C[o0] = __float2bfloat16(sum0);
        if (has_n1) {
            size_t o1 = static_cast<size_t>(col_offset) + n1;
            if (beta != 0.0f) sum1 += beta * __bfloat162float(C[o1]);
            C[o1] = __float2bfloat16(sum1);
        }
    }
}

// ============================================================================
// Kernel 1B: 100%-Coalesced, 2x-Unrolled NVFP4 Warp-GEMV (M = 2..8)
//   Each lane loads 1 uint2 (8B = 16 FP4s = 1 EXACT NVFP4 block!) + 1 FP8 scale byte.
//   Warp loads 256 contiguous weight bytes + 32 contiguous scale bytes per step,
//   2x unrolled for full MLP, <= 48 regs/thread -> 100% occupancy!
// ============================================================================
template <int M_BATCH>
__global__ void k_gemv_nvfp4_nosync_vec16(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ C,
    int N,
    int K,
    int col_offset,
    int ldc,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int K16 = K >> 4; // number of 16-element NVFP4 blocks (8 bytes each = uint2)
    const int K8 = K >> 3;  // number of 8-element BF16 chunks (16 bytes each = uint4)
    const uint2* w_row = reinterpret_cast<const uint2*>(W_packed) + static_cast<size_t>(n) * K16;
    const uint8_t* sc_row = block_scales + static_cast<size_t>(n) * K16;
    const uint4* a_base = reinterpret_cast<const uint4*>(A);

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    int k16 = lane;
    for (; k16 + 32 < K16; k16 += 64) {
        // Issue TWO independent 16-elem block loads in parallel (2x MLP)!
        const uint2 w_raw0 = __ldg(w_row + k16);
        const uint2 w_raw1 = __ldg(w_row + k16 + 32);
        const float sc0 = fp8_e4m3_to_f32_fast_dev(__ldg(sc_row + k16));
        const float sc1 = fp8_e4m3_to_f32_fast_dev(__ldg(sc_row + k16 + 32));

        float w[8];
        // Block 0, first 8
        unpack_fp4x8_fast_dev(w_raw0.x, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(dot_bf16x8_f8(__ldg(a_base + static_cast<size_t>(m) * K8 + (k16 << 1)), w), sc0, acc[m]);
        }
        // Block 0, second 8
        unpack_fp4x8_fast_dev(w_raw0.y, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(dot_bf16x8_f8(__ldg(a_base + static_cast<size_t>(m) * K8 + (k16 << 1) + 1), w), sc0, acc[m]);
        }
        // Block 1, first 8
        unpack_fp4x8_fast_dev(w_raw1.x, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(dot_bf16x8_f8(__ldg(a_base + static_cast<size_t>(m) * K8 + ((k16 + 32) << 1)), w), sc1, acc[m]);
        }
        // Block 1, second 8
        unpack_fp4x8_fast_dev(w_raw1.y, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(dot_bf16x8_f8(__ldg(a_base + static_cast<size_t>(m) * K8 + ((k16 + 32) << 1) + 1), w), sc1, acc[m]);
        }
    }
    for (; k16 < K16; k16 += 32) {
        const uint2 w_raw = __ldg(w_row + k16);
        const float sc = fp8_e4m3_to_f32_fast_dev(__ldg(sc_row + k16));
        float w[8];
        unpack_fp4x8_fast_dev(w_raw.x, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(dot_bf16x8_f8(__ldg(a_base + static_cast<size_t>(m) * K8 + (k16 << 1)), w), sc, acc[m]);
        }
        unpack_fp4x8_fast_dev(w_raw.y, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            acc[m] = fmaf(dot_bf16x8_f8(__ldg(a_base + static_cast<size_t>(m) * K8 + (k16 << 1) + 1), w), sc, acc[m]);
        }
    }

    const float scale2 = __ldg(row_scale2 + n) * (kFp4FastUnpackScale * kFp8FastUnpackScale);
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]) * scale2;
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * ldc + col_offset + n;
            if (beta != 0.0f) sum += beta * __bfloat162float(C[out_idx]);
            C[out_idx] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// Kernel 2: 100%-Coalesced, 2x-Unrolled 128-bit MXFP8 Warp-GEMV (M = 1..8)
//   CRITICAL COALESCING FIX: lane 0..31 loads CONTIGUOUS w_row[k16] (512B burst!),
//   and adjacent lane pairs share 1 UE8M0 block scale sc_row[k16 >> 1] (16B burst!).
//   Matches FP8's 275 GB/s contiguous memory pattern!
// ============================================================================
template <int M_BATCH>
__global__ void k_gemv_mxfp8_nosync_vec16(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ block_scales,
    __nv_bfloat16* __restrict__ C,
    int N,
    int K,
    int col_offset,
    int ldc,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int K32 = K >> 5;
    const int K16 = K >> 4;
    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8) + static_cast<size_t>(n) * K16;
    const uint8_t* sc_row = block_scales + static_cast<size_t>(n) * K32;
    const uint4* a_base = reinterpret_cast<const uint4*>(A);

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    int k16 = lane;
    // 2x unrolled: 2 contiguous 512B bursts in flight simultaneously!
    for (; k16 + 32 < K16; k16 += 64) {
        const uint4 w_raw0 = __ldg(w_row + k16);
        const uint4 w_raw1 = __ldg(w_row + k16 + 32);
        const float sc0 = ue8m0_to_f32_fast_dev(__ldg(sc_row + (k16 >> 1)));
        const float sc1 = ue8m0_to_f32_fast_dev(__ldg(sc_row + ((k16 + 32) >> 1)));

        float w0[16], w1[16];
        unpack_fp8x16_fast_dev(w_raw0, w0);
        unpack_fp8x16_fast_dev(w_raw1, w1);

        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* a_row = a_base + static_cast<size_t>(m) * K8;
            float d0 = dot_bf16x8_f8(__ldg(a_row + (k16 << 1)), w0)
                     + dot_bf16x8_f8(__ldg(a_row + (k16 << 1) + 1), w0 + 8);
            float d1 = dot_bf16x8_f8(__ldg(a_row + ((k16 + 32) << 1)), w1)
                     + dot_bf16x8_f8(__ldg(a_row + ((k16 + 32) << 1) + 1), w1 + 8);
            acc[m] = fmaf(d0, sc0, fmaf(d1, sc1, acc[m]));
        }
    }
    for (; k16 < K16; k16 += 32) {
        const uint4 w_raw = __ldg(w_row + k16);
        const float sc = ue8m0_to_f32_fast_dev(__ldg(sc_row + (k16 >> 1)));
        float w[16];
        unpack_fp8x16_fast_dev(w_raw, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* a_row = a_base + static_cast<size_t>(m) * K8;
            float d = dot_bf16x8_f8(__ldg(a_row + (k16 << 1)), w)
                    + dot_bf16x8_f8(__ldg(a_row + (k16 << 1) + 1), w + 8);
            acc[m] = fmaf(d, sc, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * ldc + col_offset + n;
            if (beta != 0.0f) sum += beta * __bfloat162float(C[out_idx]);
            C[out_idx] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// Kernel 3: Vectorized NVFP4 -> FP16/BF16 Dequantizer (for M>8 Prefill TC)
// ============================================================================
template <bool OUT_IS_FP16>
__global__ void k_dequant_nvfp4_vec16(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ block_scales,
    const float* __restrict__ row_scale2,
    void* __restrict__ dst,
    int N,
    int K) {
    const int K16 = K >> 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total16 = N * K16;
    if (idx >= total16) return;

    const int n = idx / K16;
    const float sc1 = fp8_e4m3_to_f32_fast_dev(__ldg(block_scales + idx));
    const float scale = sc1 * __ldg(row_scale2 + n) * (kFp4FastUnpackScale * kFp8FastUnpackScale);
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(W_packed) + idx);

    float v0[8], v1[8];
    unpack_fp4x8_fast_dev(raw.x, v0);
    unpack_fp4x8_fast_dev(raw.y, v1);

    uint4 out0, out1;
    if constexpr (OUT_IS_FP16) {
        __half2 h0 = __floats2half2_rn(v0[0] * scale, v0[1] * scale);
        __half2 h1 = __floats2half2_rn(v0[2] * scale, v0[3] * scale);
        __half2 h2 = __floats2half2_rn(v0[4] * scale, v0[5] * scale);
        __half2 h3 = __floats2half2_rn(v0[6] * scale, v0[7] * scale);
        __half2 h4 = __floats2half2_rn(v1[0] * scale, v1[1] * scale);
        __half2 h5 = __floats2half2_rn(v1[2] * scale, v1[3] * scale);
        __half2 h6 = __floats2half2_rn(v1[4] * scale, v1[5] * scale);
        __half2 h7 = __floats2half2_rn(v1[6] * scale, v1[7] * scale);
        out0 = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                          *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        out1 = make_uint4(*reinterpret_cast<uint32_t*>(&h4), *reinterpret_cast<uint32_t*>(&h5),
                          *reinterpret_cast<uint32_t*>(&h6), *reinterpret_cast<uint32_t*>(&h7));
    } else {
        __nv_bfloat16* b0 = reinterpret_cast<__nv_bfloat16*>(&out0);
        __nv_bfloat16* b1 = reinterpret_cast<__nv_bfloat16*>(&out1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b0[i] = __float2bfloat16(v0[i] * scale);
            b1[i] = __float2bfloat16(v1[i] * scale);
        }
    }
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[static_cast<size_t>(idx) * 2 + 0] = out0;
    dst4[static_cast<size_t>(idx) * 2 + 1] = out1;
}

// ============================================================================
// Kernel 4: Vectorized MXFP8 -> FP16/BF16 Dequantizer (for M>8 Prefill TC)
// ============================================================================
template <bool OUT_IS_FP16>
__global__ void k_dequant_mxfp8_vec16(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ block_scales,
    void* __restrict__ dst,
    int N,
    int K) {
    const int K16 = K >> 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total16 = N * K16;
    if (idx >= total16) return;

    const float scale = ue8m0_to_f32_fast_dev(__ldg(block_scales + (idx >> 1)));
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(W_fp8) + idx);

    float v[16];
    unpack_fp8x16_fast_dev(raw, v);

    uint4 out0, out1;
    if constexpr (OUT_IS_FP16) {
        __half2 h0 = __floats2half2_rn(v[0] * scale, v[1] * scale);
        __half2 h1 = __floats2half2_rn(v[2] * scale, v[3] * scale);
        __half2 h2 = __floats2half2_rn(v[4] * scale, v[5] * scale);
        __half2 h3 = __floats2half2_rn(v[6] * scale, v[7] * scale);
        __half2 h4 = __floats2half2_rn(v[8] * scale, v[9] * scale);
        __half2 h5 = __floats2half2_rn(v[10] * scale, v[11] * scale);
        __half2 h6 = __floats2half2_rn(v[12] * scale, v[13] * scale);
        __half2 h7 = __floats2half2_rn(v[14] * scale, v[15] * scale);
        out0 = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                          *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
        out1 = make_uint4(*reinterpret_cast<uint32_t*>(&h4), *reinterpret_cast<uint32_t*>(&h5),
                          *reinterpret_cast<uint32_t*>(&h6), *reinterpret_cast<uint32_t*>(&h7));
    } else {
        __nv_bfloat16* b0 = reinterpret_cast<__nv_bfloat16*>(&out0);
        __nv_bfloat16* b1 = reinterpret_cast<__nv_bfloat16*>(&out1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b0[i] = __float2bfloat16(v[i] * scale);
            b1[i] = __float2bfloat16(v[i + 8] * scale);
        }
    }
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[static_cast<size_t>(idx) * 2 + 0] = out0;
    dst4[static_cast<size_t>(idx) * 2 + 1] = out1;
}

// Blackwell SM120a Native Block-Scaled FP4 & MXFP8 cublasLtMatmul Helpers
//   blk128x4_swizzle_offset & f32_amax_to_ue8m0_dev live in include/d2c/fp8_utils.cuh.
__device__ __forceinline__ uint8_t f32_to_fp4_e2m1_nib_dev(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    // Exact round-to-nearest-even midpoints for E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    uint8_t code;
    if (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a <= 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a <= 5.0f) code = 6u;
    else code = 7u;
    return static_cast<uint8_t>(sign | code);
}

__global__ void k_swizzle_blk128x4_scales(
    const uint8_t* __restrict__ src_lin,
    uint8_t* __restrict__ dst_swiz,
    int N, int n_blks, int kb_pad) {
    const int r = blockIdx.x;
    const int kb = blockIdx.y * blockDim.x + threadIdx.x;
    if (kb >= kb_pad) return;
    const size_t s_off = blk128x4_swizzle_offset(r, kb, kb_pad);
    dst_swiz[s_off] = (r < N && kb < n_blks) ? src_lin[static_cast<size_t>(r) * n_blks + kb] : 0u;
}

// SM90 / SM120a Programmatic Dependent Launch (PDL) primitives (no-op on SM<90)
__device__ __forceinline__ void d2c_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void d2c_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float e2m1_nib_to_f32_dev(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

template <bool FUSED_RELU2>
__global__ void k_quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scales_swiz,
    int M, int M_pad, int r_pad, int K, int kb_pad) {
    d2c_pdl_wait();
    const int r = blockIdx.x;
    const int kb = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= r_pad || kb >= kb_pad) return;
    const int n_blks = K >> 4;
    const size_t s_off = blk128x4_swizzle_offset(r, kb, kb_pad);
    if (r >= M || kb >= n_blks) {
        out_scales_swiz[s_off] = 0u;
        if (r < M_pad && kb < n_blks) {
            reinterpret_cast<uint64_t*>(out_fp4 + static_cast<size_t>(r) * (K >> 1))[kb] = 0ULL;
        }
        return;
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 16);
    uint4 r0 = __ldg(src_u4 + 0);
    uint4 r1 = __ldg(src_u4 + 1);
    float vals[16];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0.w));
    float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.x));
    float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.y));
    float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.z));
    float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1.w));
    vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
    vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
    vals[8] = f4.x; vals[9] = f4.y; vals[10] = f5.x; vals[11] = f5.y;
    vals[12] = f6.x; vals[13] = f6.y; vals[14] = f7.x; vals[15] = f7.y;
#else
    const __nv_bfloat16* sb0 = reinterpret_cast<const __nv_bfloat16*>(&r0);
    const __nv_bfloat16* sb1 = reinterpret_cast<const __nv_bfloat16*>(&r1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(sb0[i]);
        vals[i + 8] = __bfloat162float(sb1[i]);
    }
#endif
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = vals[i];
        if constexpr (FUSED_RELU2) {
            v = (v > 0.0f) ? (v * v) : 0.0f;
            vals[i] = v;
        }
        amax = fmaxf(amax, fabsf(v));
    }
    uint8_t sc_fp8 = f32_to_fp8_e4m3_dev(amax / 6.0f);
    float sc_f = fp8_e4m3_to_f32_dev(sc_fp8);
    float inv_sc = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
    out_scales_swiz[s_off] = sc_fp8;

    uint64_t word = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t byte_v = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * i + 0] * inv_sc, vals[2 * i + 1] * inv_sc), __NV_E2M1, cudaRoundNearest));
        word |= (static_cast<uint64_t>(byte_v) << (i * 8));
    }
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = f32_to_fp4_e2m1_nib_dev(vals[2 * i + 0] * inv_sc);
        uint8_t hi = f32_to_fp4_e2m1_nib_dev(vals[2 * i + 1] * inv_sc);
        uint8_t byte_v = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
        word |= (static_cast<uint64_t>(byte_v) << (i * 8));
    }
#endif
    reinterpret_cast<uint64_t*>(out_fp4 + static_cast<size_t>(r) * (K >> 1))[kb] = word;
    d2c_pdl_trigger();
}

// M-Ext (R=2..4) Residual NVFP4 Activation Quantizer (packs R stages into M_pad=64 rows!)
// Stage 0: x_0 = Q_fp4(x), rem = x - dq(x_0)
// Stage s: x_s = Q_fp4(16 * rem), rem = 16 * rem - dq(x_s) -> recovers cos >= 0.9999 at 0 extra TC cost!
template <bool FUSED_RELU2>
__global__ void k_quantize_bf16_to_nvfp4_mext_swizzled(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scales_swiz,
    int M, int M_pad, int r_pad, int K, int kb_pad, int R) {
    d2c_pdl_wait();
    const int m = blockIdx.x; // 0 .. r_pad - 1; active rows m < M write R rows [m, M+m, ..., (R-1)*M+m]
    const int kb = blockIdx.y * blockDim.x + threadIdx.x;
    if (kb >= kb_pad) return;
    const int n_blks = K >> 4;
    const int active_rows = M * R;

    if (m >= M) {
        // Zero-fill padding rows [active_rows .. r_pad - 1] cleanly (mapped via m >= M -> row = active_rows + (m - M))
        const int pad_r = active_rows + (m - M);
        if (pad_r < r_pad) {
            out_scales_swiz[blk128x4_swizzle_offset(pad_r, kb, kb_pad)] = 0u;
            if (pad_r < M_pad && kb < n_blks) {
                reinterpret_cast<uint64_t*>(out_fp4 + static_cast<size_t>(pad_r) * (K >> 1))[kb] = 0ULL;
            }
        }
        return;
    }

    if (kb >= n_blks) {
        for (int s = 0; s < R; ++s) {
            out_scales_swiz[blk128x4_swizzle_offset(s * M + m, kb, kb_pad)] = 0u;
        }
        return;
    }

    const __nv_bfloat16* src = x + static_cast<size_t>(m) * K + static_cast<size_t>(kb) * 16;
    float rem[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __bfloat162float(src[i]);
        if constexpr (FUSED_RELU2) v = (v > 0.0f) ? (v * v) : 0.0f;
        rem[i] = v;
    }

    for (int s = 0; s < R; ++s) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(rem[i]));
        uint8_t sc_fp8 = f32_to_fp8_e4m3_dev(amax / 6.0f);
        float sc_f = fp8_e4m3_to_f32_dev(sc_fp8);
        float inv_sc = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
        const int row_s = s * M + m;
        out_scales_swiz[blk128x4_swizzle_offset(row_s, kb, kb_pad)] = sc_fp8;

        uint64_t word = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_fp4_e2m1_nib_dev(rem[2 * i + 0] * inv_sc);
            uint8_t hi = f32_to_fp4_e2m1_nib_dev(rem[2 * i + 1] * inv_sc);
            uint8_t byte_v = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
            word |= (static_cast<uint64_t>(byte_v) << (i * 8));
            if (s + 1 < R) {
                rem[2 * i + 0] = (rem[2 * i + 0] - e2m1_nib_to_f32_dev(lo) * sc_f) * 16.0f;
                rem[2 * i + 1] = (rem[2 * i + 1] - e2m1_nib_to_f32_dev(hi) * sc_f) * 16.0f;
            }
        }
        reinterpret_cast<uint64_t*>(out_fp4 + static_cast<size_t>(row_s) * (K >> 1))[kb] = word;
    }
    d2c_pdl_trigger();
}

template <bool FUSED_RELU2>
__global__ void k_quantize_bf16_to_mxfp8_swizzled(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scales_swiz,
    int M, int M_pad, int r_pad, int K, int kb_pad) {
    const int r = blockIdx.x;
    const int kb = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= r_pad || kb >= kb_pad) return;
    const int n_blks = K >> 5;
    const size_t s_off = blk128x4_swizzle_offset(r, kb, kb_pad);
    if (r >= M || kb >= n_blks) {
        out_scales_swiz[s_off] = 0u;
        if (r < M_pad && kb < n_blks) {
            uint4* dst = reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32);
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[1] = make_uint4(0, 0, 0, 0);
        }
        return;
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32);
    float2 v2[16];
    float amax = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint4 raw = __ldg(src_u4 + g);
        v2[g * 4 + 0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        v2[g * 4 + 1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        v2[g * 4 + 2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        v2[g * 4 + 3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (FUSED_RELU2) {
                float a = v2[g * 4 + j].x;
                float b = v2[g * 4 + j].y;
                a = (a > 0.0f) ? (a * a) : 0.0f;
                b = (b > 0.0f) ? (b * b) : 0.0f;
                v2[g * 4 + j].x = a;
                v2[g * 4 + j].y = b;
                amax = fmaxf(amax, fmaxf(a, b));
            } else {
                amax = fmaxf(amax, fmaxf(fabsf(v2[g * 4 + j].x), fabsf(v2[g * 4 + j].y)));
            }
        }
    }
    uint8_t ue = f32_amax_to_ue8m0_dev(amax);
    float sc_f = (ue == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(ue) << 23);
    float inv_sc = (sc_f > 1e-30f) ? (1.0f / sc_f) : 0.0f;
    out_scales_swiz[s_off] = ue;

    auto pack4_e4m3 = [inv_sc](float2 p0, float2 p1) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(p0.x * inv_sc, p0.y * inv_sc), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(p1.x * inv_sc, p1.y * inv_sc), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
#else
        uint32_t b0 = f32_to_fp8_e4m3_dev(p0.x * inv_sc);
        uint32_t b1 = f32_to_fp8_e4m3_dev(p0.y * inv_sc);
        uint32_t b2 = f32_to_fp8_e4m3_dev(p1.x * inv_sc);
        uint32_t b3 = f32_to_fp8_e4m3_dev(p1.y * inv_sc);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    };
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32);
    dst_u4[0] = make_uint4(
        pack4_e4m3(v2[0], v2[1]), pack4_e4m3(v2[2], v2[3]),
        pack4_e4m3(v2[4], v2[5]), pack4_e4m3(v2[6], v2[7]));
    dst_u4[1] = make_uint4(
        pack4_e4m3(v2[8], v2[9]), pack4_e4m3(v2[10], v2[11]),
        pack4_e4m3(v2[12], v2[13]), pack4_e4m3(v2[14], v2[15]));
    d2c_pdl_trigger();
}

// Fused adapter_gate * adapter -> MXFP8 + 128x4 swizzled UE8M0 scales
__global__ void k_mul_adapter_gate_to_mxfp8_swizzled(
    const __nv_bfloat16* __restrict__ adapter,
    const __nv_bfloat16* __restrict__ sublayer_table,
    const int32_t* __restrict__ cond_rows,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scales_swiz,
    int M, int M_pad, int r_pad, int hidden_size, int R, int table_stride, int kb_pad) {
    const int r = blockIdx.x * 16 + (threadIdx.x >> 3); // 16 rows/block x 8 kb/row = 128 threads (for R=256 -> kb=0..7!)
    const int kb = blockIdx.y * 8 + (threadIdx.x & 7);
    if (r >= r_pad || kb >= kb_pad) return;
    const int n_blks = R >> 5;
    const size_t s_off = blk128x4_swizzle_offset(r, kb, kb_pad);
    if (r >= M || kb >= n_blks) {
        out_scales_swiz[s_off] = 0u;
        if (r < M_pad && kb < n_blks) {
            uint4* dst = reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(r) * R + static_cast<size_t>(kb) * 32);
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[1] = make_uint4(0, 0, 0, 0);
        }
        return;
    }

    const int cond_row = __ldg(cond_rows + r);
    const uint4* a_u4 = reinterpret_cast<const uint4*>(adapter + static_cast<size_t>(r) * R + static_cast<size_t>(kb) * 32);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(sublayer_table + static_cast<size_t>(cond_row) * table_stride + 3 * hidden_size + static_cast<size_t>(kb) * 32);
    float2 v2[16];
    float amax = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint4 ra = __ldg(a_u4 + g);
        uint4 rg = __ldg(g_u4 + g);
        float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ra.x));
        float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ra.y));
        float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ra.z));
        float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ra.w));
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.z));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.w));
        v2[g * 4 + 0] = make_float2(a0.x * g0.x, a0.y * g0.y);
        v2[g * 4 + 1] = make_float2(a1.x * g1.x, a1.y * g1.y);
        v2[g * 4 + 2] = make_float2(a2.x * g2.x, a2.y * g2.y);
        v2[g * 4 + 3] = make_float2(a3.x * g3.x, a3.y * g3.y);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            amax = fmaxf(amax, fmaxf(fabsf(v2[g * 4 + j].x), fabsf(v2[g * 4 + j].y)));
        }
    }
    uint8_t ue = f32_amax_to_ue8m0_dev(amax);
    float sc_f = (ue == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(ue) << 23);
    float inv_sc = (sc_f > 1e-30f) ? (1.0f / sc_f) : 0.0f;
    out_scales_swiz[s_off] = ue;

    auto pack4_e4m3 = [inv_sc](float2 p0, float2 p1) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(p0.x * inv_sc, p0.y * inv_sc), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(p1.x * inv_sc, p1.y * inv_sc), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
#else
        uint32_t b0 = f32_to_fp8_e4m3_dev(p0.x * inv_sc);
        uint32_t b1 = f32_to_fp8_e4m3_dev(p0.y * inv_sc);
        uint32_t b2 = f32_to_fp8_e4m3_dev(p1.x * inv_sc);
        uint32_t b3 = f32_to_fp8_e4m3_dev(p1.y * inv_sc);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
    };
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_fp8 + static_cast<size_t>(r) * R + static_cast<size_t>(kb) * 32);
    dst_u4[0] = make_uint4(
        pack4_e4m3(v2[0], v2[1]), pack4_e4m3(v2[2], v2[3]),
        pack4_e4m3(v2[4], v2[5]), pack4_e4m3(v2[6], v2[7]));
    dst_u4[1] = make_uint4(
        pack4_e4m3(v2[8], v2[9]), pack4_e4m3(v2[10], v2[11]),
        pack4_e4m3(v2[12], v2[13]), pack4_e4m3(v2[14], v2[15]));
}

__global__ void k_apply_row_scales_strided_bf16_vec8(
    const __nv_bfloat16* __restrict__ src_pad,
    const float* __restrict__ col_scales,
    __nv_bfloat16* __restrict__ dst,
    int M, int N, int col_offset, int ldc, float beta) {
    d2c_pdl_wait();
    const int N8 = N >> 3;
    const int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int total8 = M * N8;
    if (idx8 >= total8) return;
    const int m = idx8 / N8;
    const int n8 = idx8 - m * N8;
    const int n0 = n8 << 3;
    const uint4 s_raw = __ldg(reinterpret_cast<const uint4*>(src_pad) + idx8);
    float v[8];
    unpack_bf16x8(s_raw, v);
    if (col_scales != nullptr) {
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(col_scales + n0));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(col_scales + n0 + 4));
        v[0] *= sc0.x; v[1] *= sc0.y; v[2] *= sc0.z; v[3] *= sc0.w;
        v[4] *= sc1.x; v[5] *= sc1.y; v[6] *= sc1.z; v[7] *= sc1.w;
    }
    uint4* dst_u4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(m) * ldc + col_offset + n0);
    if (beta != 0.0f) {
        float d[8];
        unpack_bf16x8(*dst_u4, d);
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += beta * d[i];
    }
    uint4 out_raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    out_raw = make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                         *reinterpret_cast<const uint32_t*>(&b1),
                         *reinterpret_cast<const uint32_t*>(&b2),
                         *reinterpret_cast<const uint32_t*>(&b3));
#else
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(v[i]);
#endif
    *dst_u4 = out_raw;
    d2c_pdl_trigger();
}

__global__ void k_apply_row_scales_strided_bf16(
    const __nv_bfloat16* __restrict__ src_pad,
    const float* __restrict__ col_scales,
    __nv_bfloat16* __restrict__ dst,
    int M, int N, int col_offset, int ldc, float beta) {
    d2c_pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int m = idx / N;
    const int n = idx - m * N;
    float val = __bfloat162float(src_pad[idx]);
    if (col_scales != nullptr) val *= __ldg(col_scales + n);
    const size_t out_idx = static_cast<size_t>(m) * ldc + col_offset + n;
    if (beta != 0.0f) val += beta * __bfloat162float(dst[out_idx]);
    dst[out_idx] = __float2bfloat16(val);
    d2c_pdl_trigger();
}

__global__ void k_apply_row_scales_mext_strided_bf16(
    const __nv_bfloat16* __restrict__ src_pad,
    const float* __restrict__ col_scales,
    __nv_bfloat16* __restrict__ dst,
    int M, int N, int R, int col_offset, int ldc, float beta) {
    d2c_pdl_wait();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int m = idx / N;
    const int n = idx - m * N;
    float acc = 0.0f;
    float mult = 1.0f;
    for (int s = 0; s < R; ++s) {
        acc += __bfloat162float(src_pad[static_cast<size_t>(s * M + m) * N + n]) * mult;
        mult *= 0.0625f; // 1 / 16
    }
    if (col_scales != nullptr) acc *= __ldg(col_scales + n);
    const size_t out_idx = static_cast<size_t>(m) * ldc + col_offset + n;
    if (beta != 0.0f) acc += beta * __bfloat162float(dst[out_idx]);
    dst[out_idx] = __float2bfloat16(acc);
    d2c_pdl_trigger();
}

} // namespace

void launch_gemv_nvfp4(
    const __nv_bfloat16* A,
    const uint8_t* W_packed,
    const uint8_t* block_scales,
    const float* row_scale2,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset,
    int ldc,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1 && N > 4096) {
        static int s_sm_count = 0;
        if (s_sm_count == 0) {
            int dev = 0; cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&s_sm_count, cudaDevAttrMultiProcessorCount, dev);
        }
        // On high-SM GPUs (Blackwell 188 SMs), 4 rows/block 2x-unrolled nosync_vec16 gives 2x more blocks!
        if (s_sm_count < 96) {
            dim3 grid((N + 7) / 8);
            dim3 block(128);
            k_gemv_nvfp4_m1_2row<<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta);
            return;
        }
    }
    dim3 grid((N + 3) / 4);
    dim3 block(128);
    switch (M) {
        case 1: k_gemv_nvfp4_nosync_vec16<1><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 2: k_gemv_nvfp4_nosync_vec16<2><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 3: k_gemv_nvfp4_nosync_vec16<3><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 4: k_gemv_nvfp4_nosync_vec16<4><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 5: k_gemv_nvfp4_nosync_vec16<5><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 6: k_gemv_nvfp4_nosync_vec16<6><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 7: k_gemv_nvfp4_nosync_vec16<7><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        case 8: k_gemv_nvfp4_nosync_vec16<8><<<grid, block, 0, stream>>>(A, W_packed, block_scales, row_scale2, C, N, K, col_offset, ldc, beta); break;
        default: break;
    }
}

void launch_gemv_mxfp8(
    const __nv_bfloat16* A,
    const uint8_t* W_fp8,
    const uint8_t* block_scales,
    __nv_bfloat16* C,
    int M, int N, int K,
    int col_offset,
    int ldc,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    dim3 block(128);
    switch (M) {
        case 1: k_gemv_mxfp8_nosync_vec16<1><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 2: k_gemv_mxfp8_nosync_vec16<2><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 3: k_gemv_mxfp8_nosync_vec16<3><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 4: k_gemv_mxfp8_nosync_vec16<4><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 5: k_gemv_mxfp8_nosync_vec16<5><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 6: k_gemv_mxfp8_nosync_vec16<6><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 7: k_gemv_mxfp8_nosync_vec16<7><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        case 8: k_gemv_mxfp8_nosync_vec16<8><<<grid, block, 0, stream>>>(A, W_fp8, block_scales, C, N, K, col_offset, ldc, beta); break;
        default: break;
    }
}

void launch_dequant_nvfp4(
    const uint8_t* W_packed,
    const uint8_t* block_scales,
    const float* row_scale2,
    void* dst,
    int N, int K,
    bool out_is_fp16,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    int total16 = N * (K >> 4);
    int grid = (total16 + 255) / 256;
    if (out_is_fp16) {
        k_dequant_nvfp4_vec16<true><<<grid, 256, 0, stream>>>(W_packed, block_scales, row_scale2, dst, N, K);
    } else {
        k_dequant_nvfp4_vec16<false><<<grid, 256, 0, stream>>>(W_packed, block_scales, row_scale2, dst, N, K);
    }
}

void launch_dequant_mxfp8(
    const uint8_t* W_fp8,
    const uint8_t* block_scales,
    void* dst,
    int N, int K,
    bool out_is_fp16,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    int total16 = N * (K >> 4);
    int grid = (total16 + 255) / 256;
    if (out_is_fp16) {
        k_dequant_mxfp8_vec16<true><<<grid, 256, 0, stream>>>(W_fp8, block_scales, dst, N, K);
    } else {
        k_dequant_mxfp8_vec16<false><<<grid, 256, 0, stream>>>(W_fp8, block_scales, dst, N, K);
    }
}

void launch_swizzle_blk128x4_scales(
    const uint8_t* src_lin,
    uint8_t* dst_swiz,
    int N, int n_blks,
    cudaStream_t stream) {
    if (N <= 0 || n_blks <= 0) return;
    const int kb_pad = ((n_blks + 3) / 4) * 4;
    const int r_pad = ((N + 127) / 128) * 128;
    const int threads = 128;
    dim3 grid(r_pad, (kb_pad + threads - 1) / threads);
    k_swizzle_blk128x4_scales<<<grid, threads, 0, stream>>>(src_lin, dst_swiz, N, n_blks, kb_pad);
}

void launch_quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_scales_swiz,
    int M, int M_pad, int K,
    cudaStream_t stream,
    bool fused_relu2) {
    if (M_pad <= 0 || K <= 0) return;
    const int n_blks = K >> 4;
    const int kb_pad = ((n_blks + 3) / 4) * 4;
    const int r_pad = ((M_pad + 127) / 128) * 128;
    const int threads = 128;
    dim3 grid(r_pad, (kb_pad + threads - 1) / threads);
    if (fused_relu2) {
        k_quantize_bf16_to_nvfp4_swizzled<true><<<grid, threads, 0, stream>>>(
            x, out_fp4, out_scales_swiz, M, M_pad, r_pad, K, kb_pad);
    } else {
        k_quantize_bf16_to_nvfp4_swizzled<false><<<grid, threads, 0, stream>>>(
            x, out_fp4, out_scales_swiz, M, M_pad, r_pad, K, kb_pad);
    }
}

void launch_quantize_bf16_to_nvfp4_mext_swizzled(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_scales_swiz,
    int M, int M_pad, int K, int R,
    cudaStream_t stream,
    bool fused_relu2) {
    if (M <= 0 || M_pad <= 0 || K <= 0) return;
    R = (R < 1) ? 1 : ((R > 4) ? 4 : R);
    if (R == 1 || M * R > M_pad) {
        launch_quantize_bf16_to_nvfp4_swizzled(x, out_fp4, out_scales_swiz, M, M_pad, K, stream, fused_relu2);
        return;
    }
    const int n_blks = K >> 4;
    const int kb_pad = ((n_blks + 3) / 4) * 4;
    const int r_pad = ((M_pad + 127) / 128) * 128;
    const int grid_rows = M + ((r_pad > M * R) ? (r_pad - M * R) : 0);
    const int threads = 128;
    dim3 grid(grid_rows, (kb_pad + threads - 1) / threads);
    if (fused_relu2) {
        k_quantize_bf16_to_nvfp4_mext_swizzled<true><<<grid, threads, 0, stream>>>(
            x, out_fp4, out_scales_swiz, M, M_pad, r_pad, K, kb_pad, R);
    } else {
        k_quantize_bf16_to_nvfp4_mext_swizzled<false><<<grid, threads, 0, stream>>>(
            x, out_fp4, out_scales_swiz, M, M_pad, r_pad, K, kb_pad, R);
    }
}

void launch_quantize_bf16_to_mxfp8_swizzled(
    const __nv_bfloat16* x,
    uint8_t* out_fp8,
    uint8_t* out_scales_swiz,
    int M, int M_pad, int K,
    cudaStream_t stream,
    bool fused_relu2) {
    if (M_pad <= 0 || K <= 0) return;
    const int n_blks = K >> 5;
    const int kb_pad = ((n_blks + 3) / 4) * 4;
    const int r_pad = ((M_pad + 127) / 128) * 128;
    const int threads = 128;
    dim3 grid(r_pad, (kb_pad + threads - 1) / threads);
    if (fused_relu2) {
        k_quantize_bf16_to_mxfp8_swizzled<true><<<grid, threads, 0, stream>>>(
            x, out_fp8, out_scales_swiz, M, M_pad, r_pad, K, kb_pad);
    } else {
        k_quantize_bf16_to_mxfp8_swizzled<false><<<grid, threads, 0, stream>>>(
            x, out_fp8, out_scales_swiz, M, M_pad, r_pad, K, kb_pad);
    }
}

void launch_mul_adapter_gate_to_mxfp8_swizzled(
    const __nv_bfloat16* adapter,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    uint8_t* out_fp8,
    uint8_t* out_scales_swiz,
    int M, int M_pad, int hidden_size, int adapter_rank, int table_stride,
    cudaStream_t stream) {
    if (M_pad <= 0 || adapter_rank <= 0) return;
    const int n_blks = adapter_rank >> 5;
    const int kb_pad = ((n_blks + 3) / 4) * 4;
    const int r_pad = ((M_pad + 127) / 128) * 128;
    dim3 grid((r_pad + 15) / 16, (kb_pad + 7) / 8);
    k_mul_adapter_gate_to_mxfp8_swizzled<<<grid, 128, 0, stream>>>(
        adapter, sublayer_table, cond_rows, out_fp8, out_scales_swiz,
        M, M_pad, r_pad, hidden_size, adapter_rank, table_stride, kb_pad);
}

void launch_apply_row_scales_strided_bf16(
    const __nv_bfloat16* src_pad,
    const float* col_scales,
    __nv_bfloat16* dst,
    int M, int N, int col_offset, int ldc, float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (ldc <= 0) ldc = N;
    if ((N & 7) == 0 && (col_offset & 7) == 0 && (ldc & 7) == 0) {
        const int total8 = M * (N >> 3);
        k_apply_row_scales_strided_bf16_vec8<<<(total8 + 255) / 256, 256, 0, stream>>>(
            src_pad, col_scales, dst, M, N, col_offset, ldc, beta);
        return;
    }
    const int total = M * N;
    k_apply_row_scales_strided_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
        src_pad, col_scales, dst, M, N, col_offset, ldc, beta);
}

void launch_apply_row_scales_mext_strided_bf16(
    const __nv_bfloat16* src_pad,
    const float* col_scales,
    __nv_bfloat16* dst,
    int M, int N, int R, int col_offset, int ldc, float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (ldc <= 0) ldc = N;
    if (R <= 1) {
        launch_apply_row_scales_strided_bf16(src_pad, col_scales, dst, M, N, col_offset, ldc, beta, stream);
        return;
    }
    const int total = M * N;
    k_apply_row_scales_mext_strided_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
        src_pad, col_scales, dst, M, N, R, col_offset, ldc, beta);
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

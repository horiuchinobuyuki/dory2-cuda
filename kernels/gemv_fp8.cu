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

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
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

// ---- Kernel 1: On-GPU Row-wise BF16 -> FP8 E4M3FN Weight Quantization ----
__global__ void k_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* __restrict__ src, // [N, K] BF16
    uint8_t* __restrict__ dst,             // [N, K] FP8 E4M3FN
    float* __restrict__ row_scales,        // [N] FP32
    int K) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* row_in = src + static_cast<size_t>(n) * K;
    uint8_t* row_out = dst + static_cast<size_t>(n) * K;

    float local_max = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(__bfloat162float(row_in[k]));
        if (v > local_max) local_max = v;
    }

    __shared__ float s_max[8];
    float wmax = warp_reduce_max(local_max);
    if (lane == 0) s_max[wid] = wmax;
    __syncthreads();

    if (tid == 0) {
        float rmax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) rmax = fmaxf(rmax, s_max[i]);
        float scale = fmaxf(rmax / 448.0f, 1e-8f);
        s_max[0] = scale;
        row_scales[n] = scale;
    }
    __syncthreads();

    const float inv_scale = 1.0f / s_max[0];
    for (int k = tid; k < K; k += blockDim.x) {
        row_out[k] = f32_to_fp8_e4m3_dev(__bfloat162float(row_in[k]) * inv_scale);
    }
}

// ---- Kernel 2: 128-bit Bit-Exact Zero-SMEM FP8 E4M3FN -> FP16/BF16 Dequantizer ----
// Each thread reads 1 uint4 (16 FP8 bytes) -> unpacks via 3-op half2 trick -> writes 2 uint4s!
template <bool OUT_IS_FP16>
__global__ void k_dequant_fp8_rowwise_vec16(
    const uint8_t* __restrict__ src,      // [N, K] (K % 16 == 0)
    const float* __restrict__ row_scales, // [N]
    void* __restrict__ dst,               // [N, K] FP16 or BF16
    int N,
    int K) {
    const int K16 = K >> 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total16 = N * K16;
    if (idx >= total16) return;

    const int n = idx / K16;
    const float scale = __ldg(row_scales + n) * kFp8FastUnpackScale;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src) + idx);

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

// ---- Kernel 3 (Issue #2 + #17): Parallel 256-Block Vectorized BF16 -> FP8 E4M3FN Quantizer ----
// Uses d_scale_and_absmax[0] = final scale (FP32), d_scale_and_absmax[1] = atomicMax u32 scratch!
template <bool FUSED_RELU2>
__global__ void k_absmax_bf16_reduce_parallel(
    const __nv_bfloat16* __restrict__ src,
    uint32_t* __restrict__ d_absmax_u32,
    int numel) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    float mx = 0.0f;

    const int n8 = numel >> 3;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    for (int i = gtid; i < n8; i += stride) {
        float v[8];
        unpack_bf16x8(__ldg(src8 + i), v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float val = v[j];
            if constexpr (FUSED_RELU2) {
                val = (val > 0.0f) ? (val * val) : 0.0f;
            }
            float a = fabsf(val);
            if (a > mx) mx = a;
        }
    }
    const int tail_start = n8 << 3;
    for (int i = tail_start + gtid; i < numel; i += stride) {
        float val = __bfloat162float(src[i]);
        if constexpr (FUSED_RELU2) {
            val = (val > 0.0f) ? (val * val) : 0.0f;
        }
        float a = fabsf(val);
        if (a > mx) mx = a;
    }

    __shared__ float s_max[8];
    float wmax = warp_reduce_max(mx);
    if (lane == 0) s_max[wid] = wmax;
    __syncthreads();
    if (tid == 0) {
        float bmax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, s_max[i]);
        // Positive IEEE-754 float bit pattern is monotonically ordered!
        atomicMax(d_absmax_u32, __float_as_uint(bmax));
    }
}

template <bool FUSED_RELU2>
__global__ void k_quantize_bf16_to_fp8_tensor_vec8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ d_scale,
    const uint32_t* __restrict__ d_absmax_u32,
    int numel) {
    const float absmax = __uint_as_float(__ldg(d_absmax_u32));
    const float scale = fmaxf(absmax / 448.0f, 1e-8f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale = scale;
    }
    const float inv_scale = 1.0f / scale;

    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = numel >> 3;
    if (gtid < n8) {
        float v[8];
        unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(src) + gtid), v);
        if constexpr (FUSED_RELU2) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = (v[j] > 0.0f) ? (v[j] * v[j]) : 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t lo0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_scale, v[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_scale, v[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        uint32_t lo1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv_scale, v[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv_scale, v[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        uint32_t p0 = lo0 | (hi0 << 16);
        uint32_t p1 = lo1 | (hi1 << 16);
#else
        uint32_t p0 = static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[0] * inv_scale))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[1] * inv_scale)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[2] * inv_scale)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[3] * inv_scale)) << 24);
        uint32_t p1 = static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[4] * inv_scale))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[5] * inv_scale)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[6] * inv_scale)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(v[7] * inv_scale)) << 24);
#endif
        reinterpret_cast<uint2*>(dst)[gtid] = make_uint2(p0, p1);
    } else if (gtid == n8) {
        for (int i = (n8 << 3); i < numel; ++i) {
            float val = __bfloat162float(src[i]);
            if constexpr (FUSED_RELU2) val = (val > 0.0f) ? (val * val) : 0.0f;
            dst[i] = f32_to_fp8_e4m3_dev(val * inv_scale);
        }
    }
}

__global__ void k_apply_row_scales_bf16_vec8(
    __nv_bfloat16* __restrict__ C,
    const float* __restrict__ row_scales,
    int M,
    int N) {
    const int N8 = N >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N8) return;
    const int n8 = idx % N8;
    const int n0 = n8 << 3;
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(row_scales + n0));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(row_scales + n0 + 4));
    uint4 raw = reinterpret_cast<const uint4*>(C)[idx];
    float v[8];
    unpack_bf16x8(raw, v);
    v[0] *= sc0.x; v[1] *= sc0.y; v[2] *= sc0.z; v[3] *= sc0.w;
    v[4] *= sc1.x; v[5] *= sc1.y; v[6] *= sc1.z; v[7] *= sc1.w;
    uint4 out;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out);
    #pragma unroll
    for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16(v[j]);
    reinterpret_cast<uint4*>(C)[idx] = out;
}

__global__ void k_apply_row_scales_bf16(
    __nv_bfloat16* __restrict__ C,
    const float* __restrict__ row_scales,
    int M,
    int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;
    if (idx >= total) return;
    const int n = idx % N;
    float v = __bfloat162float(C[idx]) * __ldg(row_scales + n);
    C[idx] = __float2bfloat16(v);
}

// ---- Kernel 4: Zero-Sync, Zero-SMEM, 2x-Unrolled 128-bit FP8 E4M3FN Warp-GEMV (M = 1..8) ----
// Uses hardware cvt.rn.f16x2.e4m3x2 on SM89+ and 3-op bit-exact half2 trick on SM75/SM80:
// ZERO shared memory, ZERO bank conflicts, ZERO __syncthreads(), 32 weights/lane (1024 weights/warp/iter)!
template <int M_BATCH>
__global__ void k_gemv_fp8_nosync_vec16(
    const __nv_bfloat16* __restrict__ A,   // [M, K] BF16
    const uint8_t* __restrict__ B,         // [N, K] FP8 E4M3FN (K % 16 == 0)
    const float* __restrict__ row_scales,  // [N] FP32
    __nv_bfloat16* __restrict__ C,         // [M, N] BF16
    int N,
    int K,
    float beta) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int K16 = K >> 4;
    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(B) + static_cast<size_t>(n) * K16;
    const uint4* a_base = reinterpret_cast<const uint4*>(A);

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    int k16 = lane;
    for (; k16 + 32 < K16; k16 += 64) {
        uint4 w_raw0 = __ldg(w_row + k16);
        uint4 w_raw1 = __ldg(w_row + k16 + 32);
        float w0[16], w1[16];
        unpack_fp8x16_fast_dev(w_raw0, w0);
        unpack_fp8x16_fast_dev(w_raw1, w1);

        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* a_row = a_base + static_cast<size_t>(m) * K8;
            float a00[8], a01[8], a10[8], a11[8];
            unpack_bf16x8(__ldg(a_row + (k16 << 1)), a00);
            unpack_bf16x8(__ldg(a_row + (k16 << 1) + 1), a01);
            unpack_bf16x8(__ldg(a_row + ((k16 + 32) << 1)), a10);
            unpack_bf16x8(__ldg(a_row + ((k16 + 32) << 1) + 1), a11);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s0 = fmaf(a00[j], w0[j], s0);
                s1 = fmaf(a01[j], w0[j + 8], s1);
                s2 = fmaf(a10[j], w1[j], s2);
                s3 = fmaf(a11[j], w1[j + 8], s3);
            }
            acc[m] += (s0 + s1) + (s2 + s3);
        }
    }
    for (; k16 < K16; k16 += 32) {
        uint4 w_raw = __ldg(w_row + k16);
        float w[16];
        unpack_fp8x16_fast_dev(w_raw, w);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const uint4* a_row = a_base + static_cast<size_t>(m) * K8;
            float a0[8], a1[8];
            unpack_bf16x8(__ldg(a_row + (k16 << 1)), a0);
            unpack_bf16x8(__ldg(a_row + (k16 << 1) + 1), a1);
            float sum = acc[m];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum = fmaf(a0[j], w[j], sum);
                sum = fmaf(a1[j], w[j + 8], sum);
            }
            acc[m] = sum;
        }
    }

    const float scale = __ldg(row_scales + n) * kFp8FastUnpackScale;
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]) * scale;
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * N + n;
            if (beta != 0.0f) sum += beta * __bfloat162float(C[out_idx]);
            C[out_idx] = __float2bfloat16(sum);
        }
    }
}

} // namespace

void launch_quantize_bf16_to_fp8_rowwise(
    const __nv_bfloat16* src,
    uint8_t* dst,
    float* row_scales,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    k_quantize_bf16_to_fp8_rowwise<<<N, 256, 0, stream>>>(src, dst, row_scales, K);
}

void launch_dequant_fp8_rowwise(
    const uint8_t* src,
    const float* row_scales,
    void* dst,
    int N,
    int K,
    bool out_is_fp16,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    int total16 = N * (K >> 4);
    int grid = (total16 + 255) / 256;
    if (out_is_fp16) {
        k_dequant_fp8_rowwise_vec16<true><<<grid, 256, 0, stream>>>(src, row_scales, dst, N, K);
    } else {
        k_dequant_fp8_rowwise_vec16<false><<<grid, 256, 0, stream>>>(src, row_scales, dst, N, K);
    }
}

void launch_quantize_bf16_to_fp8_tensor(
    const __nv_bfloat16* src,
    uint8_t* dst,
    float* d_scale,
    int numel,
    cudaStream_t stream,
    bool fused_relu2) {
    if (numel <= 0) return;
    // d_scale points to 2 floats: [0] = output scale, [1] = u32 atomicMax scratch
    uint32_t* d_absmax_u32 = reinterpret_cast<uint32_t*>(d_scale + 1);
    cudaMemsetAsync(d_absmax_u32, 0, sizeof(uint32_t), stream);
    int n8 = (numel + 7) >> 3;
    int red_blocks = std::min(256, std::max(1, (n8 + 255) / 256));
    int q_blocks = std::max(1, (n8 + 255) / 256);
    if (fused_relu2) {
        k_absmax_bf16_reduce_parallel<true><<<red_blocks, 256, 0, stream>>>(src, d_absmax_u32, numel);
        k_quantize_bf16_to_fp8_tensor_vec8<true><<<q_blocks, 256, 0, stream>>>(
            src, dst, d_scale, d_absmax_u32, numel);
    } else {
        k_absmax_bf16_reduce_parallel<false><<<red_blocks, 256, 0, stream>>>(src, d_absmax_u32, numel);
        k_quantize_bf16_to_fp8_tensor_vec8<false><<<q_blocks, 256, 0, stream>>>(
            src, dst, d_scale, d_absmax_u32, numel);
    }
}

void launch_quantize_bf16_to_fp8_tensor_preabsmax(
    const __nv_bfloat16* src,
    uint8_t* dst,
    float* d_scale,
    int numel,
    cudaStream_t stream) {
    if (numel <= 0) return;
    const uint32_t* d_absmax_u32 = reinterpret_cast<const uint32_t*>(d_scale + 1);
    int n8 = (numel + 7) >> 3;
    int q_blocks = std::max(1, (n8 + 255) / 256);
    k_quantize_bf16_to_fp8_tensor_vec8<false><<<q_blocks, 256, 0, stream>>>(
        src, dst, d_scale, d_absmax_u32, numel);
}

void launch_apply_row_scales_bf16(
    __nv_bfloat16* C,
    const float* row_scales,
    int M,
    int N,
    cudaStream_t stream) {
    int total = M * N;
    if (total <= 0) return;
    if ((N & 7) == 0) {
        int total8 = M * (N >> 3);
        k_apply_row_scales_bf16_vec8<<<(total8 + 255) / 256, 256, 0, stream>>>(C, row_scales, M, N);
    } else {
        k_apply_row_scales_bf16<<<(total + 255) / 256, 256, 0, stream>>>(C, row_scales, M, N);
    }
}

void launch_gemv_fp8(
    const __nv_bfloat16* A,
    const uint8_t* B,
    const float* row_scales,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 3) / 4);
    dim3 block(128);
    switch (M) {
        case 1: k_gemv_fp8_nosync_vec16<1><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 2: k_gemv_fp8_nosync_vec16<2><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 3: k_gemv_fp8_nosync_vec16<3><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 4: k_gemv_fp8_nosync_vec16<4><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 5: k_gemv_fp8_nosync_vec16<5><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 6: k_gemv_fp8_nosync_vec16<6><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 7: k_gemv_fp8_nosync_vec16<7><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        case 8: k_gemv_fp8_nosync_vec16<8><<<grid, block, 0, stream>>>(A, B, row_scales, C, N, K, beta); break;
        default: break;
    }
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

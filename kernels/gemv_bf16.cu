#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"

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

__device__ __forceinline__ void unpack_fp16x8(uint4 raw, float out[8]) {
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

// Stage B3-ext Kernel 1:
// Shared-memory-A tiled + 2x-unrolled 128-bit Warp-GEMV for M = 1..8, general N > 512.
// 4 warps/block (128 threads), 1 warp per output row (4 rows/block), K_TILE = 512 floats (64 uint4s).
// Shared memory per block: M_BATCH * 512 * 4 bytes (2 KiB @ M=1, 8 KiB @ M=4, 16 KiB @ M=8).
// Each warp issues TWO 128-bit weight loads in flight per tile (256 bits/lane = 512 elems/iter)
// and reuses unpacked A[0..M-1] from shared memory across all 4 warps with zero redundant A loads!
template <int M_BATCH, bool WEIGHT_IS_FP16>
__global__ void k_gemv_bf16_smem_vec8(
    const __nv_bfloat16* __restrict__ A, // [M, K] BF16
    const void* __restrict__ B,          // [N, K] BF16 or FP16
    __nv_bfloat16* __restrict__ C,       // [M, N] BF16
    int N,
    int K,
    float beta) {
    constexpr int K_TILE = 512;
    constexpr int K_TILE8 = K_TILE / 8; // 64 uint4s

    const int tid = threadIdx.x;        // 0..127
    const int wid = tid >> 5;           // 0..3
    const int lane = tid & 31;          // 0..31
    const int n = blockIdx.x * 4 + wid;
    const bool valid_row = (n < N);

    const int K8 = K >> 3;
    const uint4* a_base = reinterpret_cast<const uint4*>(A);
    const uint4* w_row = reinterpret_cast<const uint4*>(B) + static_cast<size_t>(valid_row ? n : 0) * K8;

    __shared__ float4 s_lo[M_BATCH][K_TILE8];
    __shared__ float4 s_hi[M_BATCH][K_TILE8];

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int tile_k8 = 0; tile_k8 < K8; tile_k8 += K_TILE8) {
        const int remain8 = K8 - tile_k8;
        const int tile_len8 = (remain8 < K_TILE8) ? remain8 : K_TILE8;

        // Cooperative load + unpack of A[0..M_BATCH-1, tile_k8..tile_k8+tile_len8)
        // Stored split into s_lo/s_hi so lane 0..31 float4 reads are 100% bank-conflict-free!
        const int total_vecs = M_BATCH * tile_len8;
        for (int idx = tid; idx < total_vecs; idx += 128) {
            int m = idx / tile_len8;
            int j8 = idx - m * tile_len8;
            uint4 a_raw = __ldg(a_base + static_cast<size_t>(m) * K8 + tile_k8 + j8);
            float a_vals[8];
            unpack_bf16x8(a_raw, a_vals);
            s_lo[m][j8] = make_float4(a_vals[0], a_vals[1], a_vals[2], a_vals[3]);
            s_hi[m][j8] = make_float4(a_vals[4], a_vals[5], a_vals[6], a_vals[7]);
        }
        __syncthreads();

        if (valid_row) {
            if (tile_len8 == K_TILE8) {
                // Full 512-elem tile: issue BOTH 128-bit weight loads in parallel (2x MLP)!
                uint4 w_raw0 = __ldg(w_row + tile_k8 + lane);
                uint4 w_raw1 = __ldg(w_row + tile_k8 + lane + 32);
                float w0[8], w1[8];
                if constexpr (WEIGHT_IS_FP16) {
                    unpack_fp16x8(w_raw0, w0);
                    unpack_fp16x8(w_raw1, w1);
                } else {
                    unpack_bf16x8(w_raw0, w0);
                    unpack_bf16x8(w_raw1, w1);
                }
                const int j0 = lane;
                const int j1 = lane + 32;
                #pragma unroll
                for (int m = 0; m < M_BATCH; ++m) {
                    const float4 a0_lo = s_lo[m][j0];
                    const float4 a0_hi = s_hi[m][j0];
                    const float4 a1_lo = s_lo[m][j1];
                    const float4 a1_hi = s_hi[m][j1];
                    float sum = acc[m];
                    sum = fmaf(a0_lo.x, w0[0], sum);
                    sum = fmaf(a0_lo.y, w0[1], sum);
                    sum = fmaf(a0_lo.z, w0[2], sum);
                    sum = fmaf(a0_lo.w, w0[3], sum);
                    sum = fmaf(a0_hi.x, w0[4], sum);
                    sum = fmaf(a0_hi.y, w0[5], sum);
                    sum = fmaf(a0_hi.z, w0[6], sum);
                    sum = fmaf(a0_hi.w, w0[7], sum);
                    sum = fmaf(a1_lo.x, w1[0], sum);
                    sum = fmaf(a1_lo.y, w1[1], sum);
                    sum = fmaf(a1_lo.z, w1[2], sum);
                    sum = fmaf(a1_lo.w, w1[3], sum);
                    sum = fmaf(a1_hi.x, w1[4], sum);
                    sum = fmaf(a1_hi.y, w1[5], sum);
                    sum = fmaf(a1_hi.z, w1[6], sum);
                    sum = fmaf(a1_hi.w, w1[7], sum);
                    acc[m] = sum;
                }
            } else {
                // Partial tail tile (e.g. K = 256 -> tile_len8 = 32)
                for (int j8 = lane; j8 < tile_len8; j8 += 32) {
                    uint4 w_raw = __ldg(w_row + tile_k8 + j8);
                    float w[8];
                    if constexpr (WEIGHT_IS_FP16) {
                        unpack_fp16x8(w_raw, w);
                    } else {
                        unpack_bf16x8(w_raw, w);
                    }
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float4 a_lo = s_lo[m][j8];
                        const float4 a_hi = s_hi[m][j8];
                        float sum = acc[m];
                        sum = fmaf(a_lo.x, w[0], sum);
                        sum = fmaf(a_lo.y, w[1], sum);
                        sum = fmaf(a_lo.z, w[2], sum);
                        sum = fmaf(a_lo.w, w[3], sum);
                        sum = fmaf(a_hi.x, w[4], sum);
                        sum = fmaf(a_hi.y, w[5], sum);
                        sum = fmaf(a_hi.z, w[6], sum);
                        sum = fmaf(a_hi.w, w[7], sum);
                        acc[m] = sum;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t out_idx = static_cast<size_t>(m) * N + n;
                if (beta != 0.0f) {
                    sum += beta * __bfloat162float(C[out_idx]);
                }
                C[out_idx] = __float2bfloat16(sum);
            }
        }
    }
}

// Stage B3-ext Kernel 2:
// High-occupancy 4-warps-per-row Split-K GEMV for small-N projections (N <= 512, e.g. loop adapter down_proj N=256, K=3072).
// Launches N blocks (4x more blocks/SM!) and optionally fuses adapter_gate multiply directly on output store!
template <int M_BATCH, bool WEIGHT_IS_FP16>
__global__ void k_gemv_bf16_small_n_splitk(
    const __nv_bfloat16* __restrict__ A,
    const void* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int N,
    int K,
    float beta,
    const __nv_bfloat16* __restrict__ gate_table,
    const int32_t* __restrict__ cond_rows,
    int gate_col_offset,
    int gate_table_stride) {
    const int n = blockIdx.x;
    if (n >= N) return;

    const int tid = threadIdx.x; // 0..127 (4 warps all cooperating on row n)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(B) + static_cast<size_t>(n) * K8;
    const uint4* a_base = reinterpret_cast<const uint4*>(A);

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int k8 = tid; k8 < K8; k8 += 128) {
        uint4 w_raw = __ldg(w_row + k8);
        float w[8];
        if constexpr (WEIGHT_IS_FP16) {
            unpack_fp16x8(w_raw, w);
        } else {
            unpack_bf16x8(w_raw, w);
        }
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            uint4 a_raw = __ldg(a_base + static_cast<size_t>(m) * K8 + k8);
            float a[8];
            unpack_bf16x8(a_raw, a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[m] = fmaf(a[j], w[j], acc[m]);
            }
        }
    }

    __shared__ float s_red[M_BATCH][4];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float wsum = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[m][wid] = wsum;
    }
    __syncthreads();

    if (tid < M_BATCH) {
        const int m = tid;
        float sum = s_red[m][0] + s_red[m][1] + s_red[m][2] + s_red[m][3];
        size_t out_idx = static_cast<size_t>(m) * N + n;
        if (beta != 0.0f) {
            sum += beta * __bfloat162float(C[out_idx]);
        }
        if (gate_table != nullptr) {
            // Match separate bf16(sum) followed by bf16(h * gate)
            float h_bf16 = __bfloat162float(__float2bfloat16(sum));
            int row = cond_rows[m];
            float g = __bfloat162float(gate_table[static_cast<size_t>(row) * gate_table_stride + gate_col_offset + n]);
            sum = h_bf16 * g;
        }
        C[out_idx] = __float2bfloat16(sum);
    }
}

// Zero-sync, zero-smem 2x-unrolled 128-bit Warp-GEMV for M = 3..4.
// Avoids __syncthreads() and shared-memory overhead when M*K_TILE grows, while reusing each
// weight load across all M batch rows in registers!
template <int M_BATCH, bool WEIGHT_IS_FP16>
__global__ void k_gemv_bf16_nosync_vec8(
    const __nv_bfloat16* __restrict__ A,
    const void* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int N,
    int K,
    float beta) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(B) + static_cast<size_t>(n) * K8;
    const uint4* a_base = reinterpret_cast<const uint4*>(A);

    float acc[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    int k8 = lane;
    for (; k8 + 32 < K8; k8 += 64) {
        uint4 w_raw0 = __ldg(w_row + k8);
        uint4 w_raw1 = __ldg(w_row + k8 + 32);
        float w0[8], w1[8];
        if constexpr (WEIGHT_IS_FP16) {
            unpack_fp16x8(w_raw0, w0);
            unpack_fp16x8(w_raw1, w1);
        } else {
            unpack_bf16x8(w_raw0, w0);
            unpack_bf16x8(w_raw1, w1);
        }
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            uint4 a_raw0 = __ldg(a_base + static_cast<size_t>(m) * K8 + k8);
            uint4 a_raw1 = __ldg(a_base + static_cast<size_t>(m) * K8 + k8 + 32);
            float a0[8], a1[8];
            unpack_bf16x8(a_raw0, a0);
            unpack_bf16x8(a_raw1, a1);
            float sum = acc[m];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(a0[j], w0[j], sum);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(a1[j], w1[j], sum);
            acc[m] = sum;
        }
    }
    for (; k8 < K8; k8 += 32) {
        uint4 w_raw = __ldg(w_row + k8);
        float w[8];
        if constexpr (WEIGHT_IS_FP16) {
            unpack_fp16x8(w_raw, w);
        } else {
            unpack_bf16x8(w_raw, w);
        }
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            uint4 a_raw = __ldg(a_base + static_cast<size_t>(m) * K8 + k8);
            float a[8];
            unpack_bf16x8(a_raw, a);
            float sum = acc[m];
            #pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(a[j], w[j], sum);
            acc[m] = sum;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * N + n;
            if (beta != 0.0f) {
                sum += beta * __bfloat162float(C[out_idx]);
            }
            C[out_idx] = __float2bfloat16(sum);
        }
    }
}

template <bool WEIGHT_IS_FP16>
void dispatch_gemv_m(
    const __nv_bfloat16* A,
    const void* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    cudaStream_t stream,
    const __nv_bfloat16* gate_table,
    const int32_t* cond_rows,
    int gate_col_offset,
    int gate_table_stride) {
    dim3 block(128);
    if (N <= 512 || gate_table != nullptr) {
        dim3 grid(N);
        switch (M) {
            case 1: k_gemv_bf16_small_n_splitk<1, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta, gate_table, cond_rows, gate_col_offset, gate_table_stride); break;
            case 2: k_gemv_bf16_small_n_splitk<2, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta, gate_table, cond_rows, gate_col_offset, gate_table_stride); break;
            case 3: k_gemv_bf16_small_n_splitk<3, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta, gate_table, cond_rows, gate_col_offset, gate_table_stride); break;
            case 4: k_gemv_bf16_small_n_splitk<4, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta, gate_table, cond_rows, gate_col_offset, gate_table_stride); break;
            default: break;
        }
        return;
    }

    dim3 grid((N + 3) / 4);
    switch (M) {
        case 1: k_gemv_bf16_nosync_vec8<1, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta); break;
        case 2: k_gemv_bf16_nosync_vec8<2, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta); break;
        case 3: k_gemv_bf16_nosync_vec8<3, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta); break;
        case 4: k_gemv_bf16_nosync_vec8<4, WEIGHT_IS_FP16><<<grid, block, 0, stream>>>(A, B, C, N, K, beta); break;
        default: break;
    }
}

} // namespace

void launch_gemv_bf16(
    const __nv_bfloat16* A,
    const void* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    bool weight_is_fp16,
    cudaStream_t stream,
    const __nv_bfloat16* gate_table,
    const int32_t* cond_rows,
    int gate_col_offset,
    int gate_table_stride) {
    if (M <= 0 || M > 4 || N <= 0 || K <= 0 || (K & 7) != 0) return;
    if (weight_is_fp16) {
        dispatch_gemv_m<true>(A, B, C, M, N, K, beta, stream, gate_table, cond_rows, gate_col_offset, gate_table_stride);
    } else {
        dispatch_gemv_m<false>(A, B, C, M, N, K, beta, stream, gate_table, cond_rows, gate_col_offset, gate_table_stride);
    }
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

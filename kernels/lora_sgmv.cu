#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"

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

// Multi-LoRA SGMV/BGMV Kernel 1 (Shrink):
//   mid[t, r] = sum_k X[t, k] * A_aid[r, k]  (FP32 accum)
// Grid: (max_rank, T), Block: 128 (4 warps along K with 128-bit uint4 loads).
// Zero work when token_adapter_ids[t] == 0 or A_ptrs[aid] == nullptr or r >= ranks[aid].
__global__ void k_lora_shrink_sgmv_bf16(
    const __nv_bfloat16* __restrict__ X,               // [T, K]
    const __nv_bfloat16* const* __restrict__ A_ptrs,   // [num_slots] -> each [R, K] BF16
    const int32_t* __restrict__ adapter_ranks,         // [num_slots]
    const uint32_t* __restrict__ token_adapter_ids,    // [T] (0 = base model)
    float* __restrict__ mid,                           // [T, max_rank] FP32
    int K,
    int max_rank,
    int num_adapter_slots) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const uint32_t aid = token_adapter_ids[t];
    if (aid == 0 || static_cast<int>(aid) >= num_adapter_slots) return;

    const int rank = adapter_ranks[aid];
    const __nv_bfloat16* A = A_ptrs[aid];
    if (A == nullptr || r >= rank) return;

    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int K8 = K >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(t) * K8;
    const uint4* a_row = reinterpret_cast<const uint4*>(A) + static_cast<size_t>(r) * K8;

    float acc = 0.0f;
    for (int k8 = tid; k8 < K8; k8 += 128) {
        float xv[8], av[8];
        unpack_bf16x8(__ldg(x_row + k8), xv);
        unpack_bf16x8(__ldg(a_row + k8), av);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(xv[j], av[j], acc);
    }

    __shared__ float s_red[4];
    float wsum = warp_reduce_sum(acc);
    if (lane == 0) s_red[wid] = wsum;
    __syncthreads();

    if (tid == 0) {
        mid[static_cast<size_t>(t) * max_rank + r] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

// Multi-LoRA SGMV/BGMV Kernel 2 (Expand + Scaled Add):
//   Y[t, n] = bf16(Y[t, n] + scale[aid] * sum_{r=0..rank-1} mid[t, r] * B_aid[r, n])
// B_aid is stored transposed as [R, N] BF16 for 100% coalesced reads across n!
// Grid: ((N + 255) / 256, T), Block: 256.
__global__ void k_lora_expand_add_sgmv_bf16(
    const float* __restrict__ mid,                     // [T, max_rank] FP32
    const __nv_bfloat16* const* __restrict__ B_ptrs,   // [num_slots] -> each [R, N] BF16
    const int32_t* __restrict__ adapter_ranks,         // [num_slots]
    const float* __restrict__ adapter_scales,          // [num_slots] (alpha / rank)
    const uint32_t* __restrict__ token_adapter_ids,    // [T]
    __nv_bfloat16* __restrict__ Y,                     // [T, N] (in-place add!)
    int N,
    int col_offset,
    int y_stride,
    int max_rank,
    int num_adapter_slots) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const uint32_t aid = token_adapter_ids[t];
    if (aid == 0 || static_cast<int>(aid) >= num_adapter_slots) return;

    const int rank = adapter_ranks[aid];
    const __nv_bfloat16* B = B_ptrs[aid];
    if (B == nullptr || rank <= 0) return;

    __shared__ float s_mid[128];
    const float scale = adapter_scales[aid];
    if (threadIdx.x < rank) {
        s_mid[threadIdx.x] = mid[static_cast<size_t>(t) * max_rank + threadIdx.x] * scale;
    }
    __syncthreads();

    if (n >= N) return;

    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        float b_val = __bfloat162float(__ldg(B + static_cast<size_t>(r) * N + n));
        acc = fmaf(s_mid[r], b_val, acc);
    }

    size_t y_idx = static_cast<size_t>(t) * y_stride + col_offset + n;
    Y[y_idx] = __float2bfloat16(__bfloat162float(Y[y_idx]) + acc);
}

} // namespace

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
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || max_rank <= 0 || num_adapter_slots <= 1) return;
    dim3 g_shrink(max_rank, num_tokens);
    dim3 b_shrink(128);
    k_lora_shrink_sgmv_bf16<<<g_shrink, b_shrink, 0, stream>>>(
        X, d_A_ptrs, d_adapter_ranks, d_token_adapter_ids, d_lora_mid,
        K, max_rank, num_adapter_slots);

    dim3 g_expand((N + 255) / 256, num_tokens);
    dim3 b_expand(256);
    k_lora_expand_add_sgmv_bf16<<<g_expand, b_expand, 0, stream>>>(
        d_lora_mid, d_B_ptrs, d_adapter_ranks, d_adapter_scales, d_token_adapter_ids,
        Y, N, col_offset, y_stride, max_rank, num_adapter_slots);
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

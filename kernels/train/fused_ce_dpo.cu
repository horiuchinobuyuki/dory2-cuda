#if D2C_USE_CUDA

#include "d2c/train/cuda_train_kernels.cuh"

#include <cmath>
#include <cstdint>

namespace d2c::train::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nwarps) ? smem[lane] : -1e30f;
        t = warp_reduce_max(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nwarps) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    return smem[0];
}

__global__ void k_gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    int M_valid, int H) {
    const int m = blockIdx.x;
    if (m >= M_valid) return;
    const int src_row = row_indices[m];
    const __nv_bfloat16* s = src + static_cast<size_t>(src_row) * H;
    __nv_bfloat16* d = dst + static_cast<size_t>(m) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) d[i] = s[i];
}

__global__ void k_scatter_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    __nv_bfloat16* __restrict__ dst,
    int M_valid, int H) {
    const int m = blockIdx.x;
    if (m >= M_valid) return;
    const int dst_row = row_indices[m];
    const __nv_bfloat16* s = src + static_cast<size_t>(m) * H;
    __nv_bfloat16* d = dst + static_cast<size_t>(dst_row) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) d[i] = s[i];
}

__global__ void k_chunked_lse_init(float* lse_m, float* lse_sum, float* tgt_logit, int M_valid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M_valid) {
        lse_m[i] = -1e30f;
        lse_sum[i] = 0.0f;
        tgt_logit[i] = 0.0f;
    }
}

__global__ void k_chunked_lse_update_bf16(
    const __nv_bfloat16* __restrict__ logits_tile,
    const int32_t* __restrict__ valid_labels,
    float* __restrict__ lse_m,
    float* __restrict__ lse_sum,
    float* __restrict__ tgt_logit,
    int M_valid, int v0, int V_chunk) {
    const int m = blockIdx.x;
    if (m >= M_valid) return;
    const __nv_bfloat16* row = logits_tile + static_cast<size_t>(m) * V_chunk;
    const int32_t tgt = valid_labels[m];

    float local_m = -1e30f;
    for (int j = threadIdx.x; j < V_chunk; j += blockDim.x) {
        float v = __bfloat162float(row[j]);
        if (v > local_m) local_m = v;
    }
    float tile_m = block_reduce_max(local_m);
    float old_m = lse_m[m];
    float new_m = fmaxf(old_m, tile_m);

    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < V_chunk; j += blockDim.x) {
        local_sum += expf(__bfloat162float(row[j]) - new_m);
    }
    float tile_sum = block_reduce_sum(local_sum);

    if (threadIdx.x == 0) {
        lse_sum[m] = lse_sum[m] * expf(old_m - new_m) + tile_sum;
        lse_m[m] = new_m;
        if (tgt >= v0 && tgt < v0 + V_chunk) {
            tgt_logit[m] = __bfloat162float(row[tgt - v0]);
        }
    }
}

__global__ void k_finalize_lse_logp(
    const float* __restrict__ lse_m,
    const float* __restrict__ lse_sum,
    const float* __restrict__ tgt_logit,
    float* __restrict__ lse_out,
    float* __restrict__ token_logp_out,
    int M_valid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M_valid) {
        float lse = lse_m[i] + logf(fmaxf(lse_sum[i], 1e-30f));
        lse_out[i] = lse;
        token_logp_out[i] = tgt_logit[i] - lse;
    }
}

__global__ void k_chunked_softmax_grad_bf16(
    const __nv_bfloat16* __restrict__ logits_tile,
    const int32_t* __restrict__ valid_labels,
    const float* __restrict__ lse,
    const float* __restrict__ token_grad_scale, // dL/d(logp_m)
    __nv_bfloat16* __restrict__ d_logits_tile,
    int M_valid, int v0, int V_chunk) {
    const int m = blockIdx.x;
    if (m >= M_valid) return;
    const __nv_bfloat16* src = logits_tile + static_cast<size_t>(m) * V_chunk;
    __nv_bfloat16* dst = d_logits_tile + static_cast<size_t>(m) * V_chunk;
    const int32_t tgt = valid_labels[m];
    const float row_lse = lse[m];
    // d(logp)/d(logit_v) = 1_{v==tgt} - p_v  =>  dL/d(logit_v) = (-dL/d(logp)) * (p_v - 1_{v==tgt})
    const float neg_gs = -token_grad_scale[m];

    for (int j = threadIdx.x; j < V_chunk; j += blockDim.x) {
        float p = expf(__bfloat162float(src[j]) - row_lse);
        float indicator = (v0 + j == tgt) ? 1.0f : 0.0f;
        dst[j] = __float2bfloat16(neg_gs * (p - indicator));
    }
}

} // namespace

void launch_gather_rows_bf16(
    const __nv_bfloat16* src, const int32_t* row_indices,
    __nv_bfloat16* dst, int M_valid, int H, cudaStream_t stream) {
    if (M_valid <= 0 || H <= 0) return;
    k_gather_rows_bf16<<<M_valid, 256, 0, stream>>>(src, row_indices, dst, M_valid, H);
}

void launch_scatter_rows_bf16(
    const __nv_bfloat16* src, const int32_t* row_indices,
    __nv_bfloat16* dst, int M_valid, int H, cudaStream_t stream) {
    if (M_valid <= 0 || H <= 0) return;
    k_scatter_rows_bf16<<<M_valid, 256, 0, stream>>>(src, row_indices, dst, M_valid, H);
}

void launch_chunked_lse_init(
    float* lse_m, float* lse_sum, float* tgt_logit, int M_valid, cudaStream_t stream) {
    if (M_valid <= 0) return;
    k_chunked_lse_init<<<(M_valid + 255) / 256, 256, 0, stream>>>(lse_m, lse_sum, tgt_logit, M_valid);
}

void launch_chunked_lse_update_bf16(
    const __nv_bfloat16* logits_tile, const int32_t* valid_labels,
    float* lse_m, float* lse_sum, float* tgt_logit,
    int M_valid, int v0, int V_chunk, cudaStream_t stream) {
    if (M_valid <= 0 || V_chunk <= 0) return;
    k_chunked_lse_update_bf16<<<M_valid, 256, 0, stream>>>(
        logits_tile, valid_labels, lse_m, lse_sum, tgt_logit, M_valid, v0, V_chunk);
}

void launch_finalize_lse_logp(
    const float* lse_m, const float* lse_sum, const float* tgt_logit,
    float* lse_out, float* token_logp_out, int M_valid, cudaStream_t stream) {
    if (M_valid <= 0) return;
    k_finalize_lse_logp<<<(M_valid + 255) / 256, 256, 0, stream>>>(
        lse_m, lse_sum, tgt_logit, lse_out, token_logp_out, M_valid);
}

void launch_chunked_softmax_grad_bf16(
    const __nv_bfloat16* logits_tile, const int32_t* valid_labels,
    const float* lse, const float* token_grad_scale,
    __nv_bfloat16* d_logits_tile, int M_valid, int v0, int V_chunk, cudaStream_t stream) {
    if (M_valid <= 0 || V_chunk <= 0) return;
    k_chunked_softmax_grad_bf16<<<M_valid, 256, 0, stream>>>(
        logits_tile, valid_labels, lse, token_grad_scale, d_logits_tile, M_valid, v0, V_chunk);
}

} // namespace d2c::train::cuda

#endif // D2C_USE_CUDA

#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <cmath>
#include <cfloat>

namespace d2c::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) out = warp_reduce_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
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

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *reinterpret_cast<__nv_bfloat162*>(&out.x) = __floats2bfloat162_rn(in[0], in[1]);
    *reinterpret_cast<__nv_bfloat162*>(&out.y) = __floats2bfloat162_rn(in[2], in[3]);
    *reinterpret_cast<__nv_bfloat162*>(&out.z) = __floats2bfloat162_rn(in[4], in[5]);
    *reinterpret_cast<__nv_bfloat162*>(&out.w) = __floats2bfloat162_rn(in[6], in[7]);
#else
    __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = __float2bfloat16(in[i]);
#endif
    return out;
}

__device__ __forceinline__ float round_bf16_dev(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

} // namespace

// 128-bit vectorized embed lookup (D must be multiple of 8; Dory2 D=3072)
__global__ void k_embed_lookup_bf16_vec8(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int D8) {
    int m = blockIdx.x;
    int32_t tid = token_ids[m];
    const uint4* src = reinterpret_cast<const uint4*>(table) + static_cast<size_t>(tid) * D8;
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<size_t>(m) * D8;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        dst[i] = src[i];
    }
}

void launch_embed_lookup_bf16(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    k_embed_lookup_bf16_vec8<<<num_tokens, 128, 0, stream>>>(embed_table, token_ids, out, hidden_size >> 3);
}

// Single-pass 128-bit register-resident RMSNorm for D=3072 (384 uint4s -> 128 threads x 3 uint4s = 24 floats/thread)
__global__ void k_rmsnorm_bf16_d3072(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    float eps) {
    constexpr int D = 3072;
    constexpr int D8 = D / 8; // 384
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127

    const uint4* xm = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(m) * D8;
    const uint4* wm = reinterpret_cast<const uint4*>(w);
    uint4* om = reinterpret_cast<uint4*>(out) + static_cast<size_t>(m) * D8;

    float xv[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        unpack_bf16x8(xm[idx], xv[c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum_sq = fmaf(xv[c][j], xv[c][j], sum_sq);
    }

    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(D) + eps);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float wv[8], ov[8];
        unpack_bf16x8(__ldg(wm + idx), wv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n_bf16 = round_bf16_dev(xv[c][j] * rstd);
            ov[j] = n_bf16 * wv[j];
        }
        om[idx] = pack_bf16x8(ov);
    }
}

__global__ void k_rmsnorm_bf16_generic(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps) {
    int m = blockIdx.x;
    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* om = out + static_cast<size_t>(m) * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xm[d]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq);
    float rstd = rsqrtf(total_sq / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float n_bf16 = round_bf16_dev(__bfloat162float(xm[d]) * rstd);
        om[d] = __float2bfloat16(n_bf16 * __bfloat162float(w[d]));
    }
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (hidden_size == 3072) {
        k_rmsnorm_bf16_d3072<<<num_tokens, 128, 0, stream>>>(x, weight, out, eps);
    } else {
        k_rmsnorm_bf16_generic<<<num_tokens, 256, 0, stream>>>(x, weight, out, hidden_size, eps);
    }
}

// Single-pass 128-bit register-resident RMSNorm + FiLM for D=3072
__global__ void k_rmsnorm_film_bf16_d3072(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ sublayer_table,
    const int32_t* __restrict__ cond_rows,
    __nv_bfloat16* __restrict__ out,
    int table_stride,
    float eps) {
    constexpr int D = 3072;
    constexpr int D8 = D / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = cond_rows[m];

    const uint4* xm = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(m) * D8;
    const uint4* wm = reinterpret_cast<const uint4*>(norm_w);
    const uint4* scale = reinterpret_cast<const uint4*>(sublayer_table + static_cast<size_t>(row) * table_stride);
    const uint4* shift = scale + D8;
    uint4* om = reinterpret_cast<uint4*>(out) + static_cast<size_t>(m) * D8;

    float xv[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        unpack_bf16x8(xm[idx], xv[c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum_sq = fmaf(xv[c][j], xv[c][j], sum_sq);
    }

    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(D) + eps);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float wv[8], sc[8], sh[8], ov[8];
        unpack_bf16x8(__ldg(wm + idx), wv);
        unpack_bf16x8(__ldg(scale + idx), sc);
        unpack_bf16x8(__ldg(shift + idx), sh);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n_bf16 = round_bf16_dev(xv[c][j] * rstd);
            float nw = round_bf16_dev(n_bf16 * wv[j]);
            ov[j] = fmaf(sc[j], nw, sh[j]);
        }
        om[idx] = pack_bf16x8(ov);
    }
}

void launch_rmsnorm_film_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int table_stride,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)hidden_size;
    k_rmsnorm_film_bf16_d3072<<<num_tokens, 128, 0, stream>>>(
        x, norm_weight, sublayer_table, cond_rows, out, table_stride, eps);
}

// Fused Residual Add + Next RMSNorm (Input Block boundaries i -> i+1)
__global__ void k_add_residual_rmsnorm_bf16_d3072(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ normed_out,
    float eps) {
    constexpr int D = 3072;
    constexpr int D8 = D / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    uint4* hm = reinterpret_cast<uint4*>(hidden) + static_cast<size_t>(m) * D8;
    const uint4* mm = reinterpret_cast<const uint4*>(mixer_out) + static_cast<size_t>(m) * D8;
    const uint4* wm = reinterpret_cast<const uint4*>(next_norm_w);
    uint4* om = reinterpret_cast<uint4*>(normed_out) + static_cast<size_t>(m) * D8;

    float xv[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float hv[8], mv[8];
        unpack_bf16x8(hm[idx], hv);
        unpack_bf16x8(mm[idx], mv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = round_bf16_dev(hv[j] + mv[j]);
            xv[c][j] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        hm[idx] = pack_bf16x8(xv[c]);
    }

    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(D) + eps);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float wv[8], ov[8];
        unpack_bf16x8(__ldg(wm + idx), wv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n_bf16 = round_bf16_dev(xv[c][j] * rstd);
            ov[j] = n_bf16 * wv[j];
        }
        om[idx] = pack_bf16x8(ov);
    }
}

void launch_add_residual_rmsnorm_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* next_norm_weight,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)hidden_size;
    k_add_residual_rmsnorm_bf16_d3072<<<num_tokens, 128, 0, stream>>>(
        hidden, mixer_out, next_norm_weight, normed_out, eps);
}

// Fused Gated Residual Add + Next RMSNorm (Layer 51 -> norm_f)
__global__ void k_add_gated_residual_rmsnorm_bf16_d3072(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ cur_table,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const int32_t* __restrict__ cond_rows,
    __nv_bfloat16* __restrict__ normed_out,
    int table_stride,
    float eps) {
    constexpr int D = 3072;
    constexpr int D8 = D / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = cond_rows[m];

    uint4* hm = reinterpret_cast<uint4*>(hidden) + static_cast<size_t>(m) * D8;
    const uint4* mm = reinterpret_cast<const uint4*>(mixer_out) + static_cast<size_t>(m) * D8;
    const uint4* gate = reinterpret_cast<const uint4*>(cur_table + static_cast<size_t>(row) * table_stride) + 2 * D8;
    const uint4* wm = reinterpret_cast<const uint4*>(next_norm_w);
    uint4* om = reinterpret_cast<uint4*>(normed_out) + static_cast<size_t>(m) * D8;

    float xv[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float hv[8], mv[8], gv[8];
        unpack_bf16x8(hm[idx], hv);
        unpack_bf16x8(mm[idx], mv);
        unpack_bf16x8(__ldg(gate + idx), gv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float prod = round_bf16_dev(mv[j] * gv[j]);
            float v = round_bf16_dev(hv[j] + prod);
            xv[c][j] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        hm[idx] = pack_bf16x8(xv[c]);
    }

    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(D) + eps);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float wv[8], ov[8];
        unpack_bf16x8(__ldg(wm + idx), wv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n_bf16 = round_bf16_dev(xv[c][j] * rstd);
            ov[j] = n_bf16 * wv[j];
        }
        om[idx] = pack_bf16x8(ov);
    }
}

void launch_add_gated_residual_rmsnorm_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* cur_sublayer_table,
    const __nv_bfloat16* next_norm_weight,
    const int32_t* cond_rows,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    int table_stride,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)hidden_size;
    k_add_gated_residual_rmsnorm_bf16_d3072<<<num_tokens, 128, 0, stream>>>(
        hidden, mixer_out, cur_sublayer_table, next_norm_weight, cond_rows, normed_out, table_stride, eps);
}

// Fused Gated Residual Add + Next RMSNorm + FiLM (Recurrent 14..36 & Output 38..50 boundaries)
__global__ void k_add_gated_residual_rmsnorm_film_bf16_d3072(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ cur_table,
    const __nv_bfloat16* __restrict__ next_norm_w,
    const __nv_bfloat16* __restrict__ next_table,
    const int32_t* __restrict__ cond_rows,
    __nv_bfloat16* __restrict__ normed_out,
    int table_stride,
    float eps) {
    constexpr int D = 3072;
    constexpr int D8 = D / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = cond_rows[m];

    uint4* hm = reinterpret_cast<uint4*>(hidden) + static_cast<size_t>(m) * D8;
    const uint4* mm = reinterpret_cast<const uint4*>(mixer_out) + static_cast<size_t>(m) * D8;
    const uint4* gate = reinterpret_cast<const uint4*>(cur_table + static_cast<size_t>(row) * table_stride) + 2 * D8;
    const uint4* wm = reinterpret_cast<const uint4*>(next_norm_w);
    const uint4* scale = reinterpret_cast<const uint4*>(next_table + static_cast<size_t>(row) * table_stride);
    const uint4* shift = scale + D8;
    uint4* om = reinterpret_cast<uint4*>(normed_out) + static_cast<size_t>(m) * D8;

    float xv[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float hv[8], mv[8], gv[8];
        unpack_bf16x8(hm[idx], hv);
        unpack_bf16x8(mm[idx], mv);
        unpack_bf16x8(__ldg(gate + idx), gv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float prod = round_bf16_dev(mv[j] * gv[j]);
            float v = round_bf16_dev(hv[j] + prod);
            xv[c][j] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        hm[idx] = pack_bf16x8(xv[c]);
    }

    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(D) + eps);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float wv[8], sc[8], sh[8], ov[8];
        unpack_bf16x8(__ldg(wm + idx), wv);
        unpack_bf16x8(__ldg(scale + idx), sc);
        unpack_bf16x8(__ldg(shift + idx), sh);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n_bf16 = round_bf16_dev(xv[c][j] * rstd);
            float nw = round_bf16_dev(n_bf16 * wv[j]);
            ov[j] = fmaf(sc[j], nw, sh[j]);
        }
        om[idx] = pack_bf16x8(ov);
    }
}

void launch_add_gated_residual_rmsnorm_film_bf16(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* cur_sublayer_table,
    const __nv_bfloat16* next_norm_weight,
    const __nv_bfloat16* next_sublayer_table,
    const int32_t* cond_rows,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size,
    int table_stride,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)hidden_size;
    k_add_gated_residual_rmsnorm_film_bf16_d3072<<<num_tokens, 128, 0, stream>>>(
        hidden, mixer_out, cur_sublayer_table, next_norm_weight, next_sublayer_table,
        cond_rows, normed_out, table_stride, eps);
}

__global__ void k_mul_adapter_gate_bf16(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ sublayer_table,
    const int32_t* __restrict__ cond_rows,
    int D,
    int R,
    int table_stride) {
    int m = blockIdx.x;
    int row = cond_rows[m];
    __nv_bfloat16* hm = h + static_cast<size_t>(m) * R;
    const __nv_bfloat16* ag = sublayer_table + static_cast<size_t>(row) * table_stride + 3 * D;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        hm[r] = __float2bfloat16(__bfloat162float(hm[r]) * __bfloat162float(ag[r]));
    }
}

void launch_mul_adapter_gate_bf16(
    __nv_bfloat16* adapter_hidden,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    int num_tokens,
    int hidden_size,
    int adapter_rank,
    int table_stride,
    cudaStream_t stream) {
    if (num_tokens <= 0 || adapter_rank <= 0) return;
    int threads = (adapter_rank <= 256) ? 256 : 512;
    k_mul_adapter_gate_bf16<<<num_tokens, threads, 0, stream>>>(
        adapter_hidden, sublayer_table, cond_rows, hidden_size, adapter_rank, table_stride);
}

__global__ void k_add_residual_bf16_vec8(
    uint4* __restrict__ dst,
    const uint4* __restrict__ src,
    int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        float d[8], s[8], o[8];
        unpack_bf16x8(dst[i], d);
        unpack_bf16x8(src[i], s);
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = d[j] + s[j];
        dst[i] = pack_bf16x8(o);
    }
}

void launch_add_residual_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    int num_elems,
    cudaStream_t stream) {
    if (num_elems <= 0) return;
    int n8 = num_elems >> 3;
    k_add_residual_bf16_vec8<<<(n8 + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), n8);
}

__global__ void k_add_gated_residual_bf16_vec8(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ sublayer_table,
    const int32_t* __restrict__ cond_rows,
    int D8,
    int table_stride) {
    int m = blockIdx.x;
    int row = cond_rows[m];
    uint4* dm = reinterpret_cast<uint4*>(dst) + static_cast<size_t>(m) * D8;
    const uint4* sm = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(m) * D8;
    const uint4* gate = reinterpret_cast<const uint4*>(sublayer_table + static_cast<size_t>(row) * table_stride) + 2 * D8;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float dv[8], sv[8], gv[8], ov[8];
        unpack_bf16x8(dm[i], dv);
        unpack_bf16x8(sm[i], sv);
        unpack_bf16x8(__ldg(gate + i), gv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float prod = round_bf16_dev(sv[j] * gv[j]);
            ov[j] = dv[j] + prod;
        }
        dm[i] = pack_bf16x8(ov);
    }
}

void launch_add_gated_residual_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    const __nv_bfloat16* sublayer_table,
    const int32_t* cond_rows,
    int num_tokens,
    int hidden_size,
    int table_stride,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    k_add_gated_residual_bf16_vec8<<<num_tokens, 128, 0, stream>>>(
        dst, src, sublayer_table, cond_rows, hidden_size >> 3, table_stride);
}

__global__ void k_loop_seam_entry_bf16_d3072(
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ input_h,
    const __nv_bfloat16* __restrict__ entry_norm_w,
    const __nv_bfloat16* __restrict__ seam_table,
    const int32_t* __restrict__ cond_rows,
    __nv_bfloat16* __restrict__ loop_input_out,
    __nv_bfloat16* __restrict__ x_out,
    int loop_idx,
    float eps) {
    constexpr int D = 3072;
    constexpr int D8 = D / 8;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    const uint4* st = reinterpret_cast<const uint4*>(state) + static_cast<size_t>(m) * D8;
    const uint4* ih = reinterpret_cast<const uint4*>(input_h) + static_cast<size_t>(m) * D8;
    uint4* li = reinterpret_cast<uint4*>(loop_input_out) + static_cast<size_t>(m) * D8;
    uint4* xo = reinterpret_cast<uint4*>(x_out) + static_cast<size_t>(m) * D8;

    if (loop_idx == 0) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int idx = tid + c * 128;
            float sv[8], iv[8], ov[8];
            unpack_bf16x8(st[idx], sv);
            unpack_bf16x8(ih[idx], iv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = sv[j] + iv[j];
            uint4 pk = pack_bf16x8(ov);
            li[idx] = pk;
            xo[idx] = pk;
        }
        return;
    }

    float lv[3][8], iv_reg[3][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float sv[8];
        unpack_bf16x8(st[idx], sv);
        unpack_bf16x8(ih[idx], iv_reg[c]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = round_bf16_dev(sv[j] + iv_reg[c][j]);
            lv[c][j] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
        li[idx] = pack_bf16x8(lv[c]);
    }

    float rstd = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(D) + eps);

    const int row = cond_rows[m];
    const uint4* es = reinterpret_cast<const uint4*>(seam_table) + static_cast<size_t>(row) * (4 * D8);
    const uint4* eb = es + D8;
    const uint4* im = es + 3 * D8;
    const uint4* enw = reinterpret_cast<const uint4*>(entry_norm_w);

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int idx = tid + c * 128;
        float wv[8], esv[8], ebv[8], imv[8], ov[8];
        unpack_bf16x8(__ldg(enw + idx), wv);
        unpack_bf16x8(__ldg(es + idx), esv);
        unpack_bf16x8(__ldg(eb + idx), ebv);
        unpack_bf16x8(__ldg(im + idx), imv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n_bf16 = round_bf16_dev(lv[c][j] * rstd);
            float en = round_bf16_dev(n_bf16 * wv[j]);
            float y = fmaf(esv[j], en, ebv[j]);
            ov[j] = fmaf(imv[j], iv_reg[c][j], y);
        }
        xo[idx] = pack_bf16x8(ov);
    }
}

void launch_loop_seam_entry_bf16(
    const __nv_bfloat16* state,
    const __nv_bfloat16* input_h,
    const __nv_bfloat16* entry_norm_weight,
    const __nv_bfloat16* seam_table,
    const int32_t* cond_rows,
    __nv_bfloat16* loop_input_out,
    __nv_bfloat16* x_out,
    int num_tokens,
    int hidden_size,
    int loop_idx,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)hidden_size;
    k_loop_seam_entry_bf16_d3072<<<num_tokens, 128, 0, stream>>>(
        state, input_h, entry_norm_weight, seam_table, cond_rows,
        loop_input_out, x_out, loop_idx, eps);
}

__global__ void k_state_update_and_seam_exit_bf16_vec8(
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ su_logits,
    const __nv_bfloat16* __restrict__ su_bias,
    const float* __restrict__ base_alpha_raw,
    const __nv_bfloat16* __restrict__ seam_table,
    const int32_t* __restrict__ cond_rows,
    const int32_t* __restrict__ token_loop_counts,
    int D8,
    int loop_idx) {
    int m = blockIdx.x;
    if (token_loop_counts[m] <= loop_idx) return;

    int row = cond_rows[m];
    uint4* st = reinterpret_cast<uint4*>(state) + static_cast<size_t>(m) * D8;
    const uint4* xm = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(m) * D8;
    const uint4* lm = reinterpret_cast<const uint4*>(su_logits) + static_cast<size_t>(m) * D8;
    const uint4* sb = reinterpret_cast<const uint4*>(su_bias);
    const uint4* eg = reinterpret_cast<const uint4*>(seam_table) + static_cast<size_t>(row) * (4 * D8) + 2 * D8;

    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        float sv[8], xv[8], lv[8], bv[8], egv[8], ov[8];
        unpack_bf16x8(st[i], sv);
        unpack_bf16x8(xm[i], xv);
        unpack_bf16x8(lm[i], lv);
        unpack_bf16x8(__ldg(sb + i), bv);
        unpack_bf16x8(__ldg(eg + i), egv);
        const float* alpha_ptr = base_alpha_raw + i * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float logit = lv[j] + bv[j];
            float beta = sigmoid_dev(logit) * softplus_dev(alpha_ptr[j]);
            float ns = round_bf16_dev(sv[j] + beta * (xv[j] - sv[j]));
            ov[j] = sv[j] + egv[j] * (ns - sv[j]);
        }
        st[i] = pack_bf16x8(ov);
    }
}

void launch_state_update_and_seam_exit_bf16(
    __nv_bfloat16* state,
    const __nv_bfloat16* x,
    const __nv_bfloat16* su_logits,
    const __nv_bfloat16* su_bias,
    const float* base_alpha_raw_f32,
    const __nv_bfloat16* seam_table,
    const int32_t* cond_rows,
    const int32_t* token_loop_counts,
    int num_tokens,
    int hidden_size,
    int loop_idx,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    k_state_update_and_seam_exit_bf16_vec8<<<num_tokens, 128, 0, stream>>>(
        state, x, su_logits, su_bias, base_alpha_raw_f32,
        seam_table, cond_rows, token_loop_counts, hidden_size >> 3, loop_idx);
}

__global__ void k_relu2_inplace_bf16_vec8(uint4* __restrict__ x, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        float v[8];
        unpack_bf16x8(x[i], v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = (v[j] > 0.0f) ? (v[j] * v[j]) : 0.0f;
        }
        x[i] = pack_bf16x8(v);
    }
}

void launch_relu2_inplace_bf16(__nv_bfloat16* x, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    int n8 = num_elems >> 3;
    k_relu2_inplace_bf16_vec8<<<(n8 + 255) / 256, 256, 0, stream>>>(reinterpret_cast<uint4*>(x), n8);
}

// Fast 128-bit vectorized GPU-side Argmax over BF16 logits [B, vocab_size] -> out_ids [B]
__global__ void k_argmax_bf16_vec8(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const int V8 = vocab_size >> 3;
    const uint4* row = reinterpret_cast<const uint4*>(logits) + static_cast<size_t>(b) * V8;

    float best_val = -FLT_MAX;
    int32_t best_idx = 0;

    for (int i8 = tid; i8 < V8; i8 += blockDim.x) {
        float vals[8];
        unpack_bf16x8(row[i8], vals);
        const int32_t base = i8 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = vals[j];
            int32_t idx = base + j;
            if (v > best_val || (v == best_val && idx < best_idx)) {
                best_val = v;
                best_idx = idx;
            }
        }
    }

    // Warp reduce (max val, tie-break smallest idx)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_val, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    if (lane == 0) {
        s_val[wid] = best_val;
        s_idx[wid] = best_idx;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < num_warps) ? s_val[lane] : -FLT_MAX;
        int32_t idx = (lane < num_warps) ? s_idx[lane] : vocab_size;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[b] = idx;
    }
}

void launch_argmax_bf16(
    const __nv_bfloat16* logits_bf16,
    int32_t* out_ids,
    int batch_size,
    int vocab_size,
    cudaStream_t stream) {
    if (batch_size <= 0 || vocab_size <= 0) return;
    k_argmax_bf16_vec8<<<batch_size, 512, 0, stream>>>(logits_bf16, out_ids, vocab_size);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_bf16_to_f32(const __nv_bfloat16* src, float* dst, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    k_bf16_to_f32<<<(num_elems + 255) / 256, 256, 0, stream>>>(src, dst, num_elems);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    k_f32_to_bf16<<<(num_elems + 255) / 256, 256, 0, stream>>>(src, dst, num_elems);
}

__global__ void k_bf16_to_fp16_vec8(const uint4* __restrict__ src, uint4* __restrict__ dst, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        float v[8];
        unpack_bf16x8(src[i], v);
        uint4 out;
        __half* h = reinterpret_cast<__half*>(&out);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            h[j] = __float2half(fminf(fmaxf(v[j], -65504.0f), 65504.0f));
        }
        dst[i] = out;
    }
}

__global__ void k_bf16_to_fp16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(src[i]);
        v = fminf(fmaxf(v, -65504.0f), 65504.0f);
        dst[i] = __float2half(v);
    }
}

void launch_bf16_to_fp16(const __nv_bfloat16* src, void* dst_half, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    if ((num_elems & 7) == 0) {
        int n8 = num_elems >> 3;
        k_bf16_to_fp16_vec8<<<(n8 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst_half), n8);
    } else {
        k_bf16_to_fp16<<<(num_elems + 255) / 256, 256, 0, stream>>>(src, static_cast<__half*>(dst_half), num_elems);
    }
}

__global__ void k_fp16_to_bf16_vec8(const uint4* __restrict__ src, uint4* __restrict__ dst, int n8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4 raw = src[i];
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        dst[i] = pack_bf16x8(v);
    }
}

__global__ void k_fp16_to_bf16(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__half2float(src[i]));
}

void launch_fp16_to_bf16(const void* src_half, __nv_bfloat16* dst, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    if ((num_elems & 7) == 0) {
        int n8 = num_elems >> 3;
        k_fp16_to_bf16_vec8<<<(n8 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(src_half), reinterpret_cast<uint4*>(dst), n8);
    } else {
        k_fp16_to_bf16<<<(num_elems + 255) / 256, 256, 0, stream>>>(static_cast<const __half*>(src_half), dst, num_elems);
    }
}

__global__ void k_fp16_to_bf16_strided(
    const __half* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int N, int dst_ldc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx < total) {
        int m = idx / N;
        int n = idx - m * N;
        dst[static_cast<size_t>(m) * dst_ldc + n] = __float2bfloat16(__half2float(src[idx]));
    }
}

void launch_fp16_to_bf16_strided(const void* src_half, __nv_bfloat16* dst, int M, int N, int dst_ldc, cudaStream_t stream) {
    int total = M * N;
    if (total <= 0) return;
    if (dst_ldc == N) {
        launch_fp16_to_bf16(src_half, dst, total, stream);
        return;
    }
    k_fp16_to_bf16_strided<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const __half*>(src_half), dst, M, N, dst_ldc);
}

// Single-launch 128-bit uint4 Batched D2D Copy (replaces 92-448 cudaMemcpyAsync calls in loop_draft!)
__global__ void k_memcpy_batch_u4(
    void* const* __restrict__ dsts,
    const void* const* __restrict__ srcs,
    size_t num_u4) {
    const int copy_idx = blockIdx.y;
    uint4* dst = reinterpret_cast<uint4*>(dsts[copy_idx]);
    const uint4* src = reinterpret_cast<const uint4*>(srcs[copy_idx]);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_u4; i += stride) {
        dst[i] = __ldg(src + i);
    }
}

void launch_memcpy_batch_u4(
    void* const* d_dsts,
    const void* const* d_srcs,
    size_t num_u4,
    int num_copies,
    cudaStream_t stream) {
    if (num_copies <= 0 || num_u4 == 0) return;
    int blks_x = static_cast<int>(std::min<size_t>(32, (num_u4 + 255) / 256));
    if (blks_x < 1) blks_x = 1;
    dim3 grid(blks_x, num_copies);
    k_memcpy_batch_u4<<<grid, 256, 0, stream>>>(d_dsts, d_srcs, num_u4);
}

// ============================================================================
// GPU 64-Bin Histogram + Top-K / Top-P Multinomial Sampler (512 thr/row)
//   - Eliminates B x 512 KiB FP32 logits D2H over PCIe (returns ONLY 4*B bytes!)
//   - Exact greedy argmax when temp <= 0.0f
//   - 64-bin negative-log-likelihood histogram over u = (max - x) / T in [0, 16]
//     (bin width 0.25 nats -> captures 99.99999% mass) with O(V) parallel scan!
// ============================================================================
__global__ void k_sample_top_k_top_p_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    constexpr int BINS = 64;
    constexpr float kMaxU = 16.0f;
    constexpr float kBinScale = static_cast<float>(BINS - 1) / kMaxU; // 63 / 16

    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..511
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5; // 16

    const __nv_bfloat16* row = logits + static_cast<size_t>(b) * vocab_size;
    const float temp = temps[b];
    const float top_p = fminf(fmaxf(top_ps[b], 1e-6f), 1.0f);
    const int top_k = top_ks[b];

    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    __shared__ float s_bin_mass[BINS];
    __shared__ uint32_t s_bin_cnt[BINS];
    __shared__ float s_warp_sum[32];
    __shared__ float s_cutoff_u;
    __shared__ float s_trunc_mass;
    __shared__ float s_target_r;
    __shared__ int32_t s_chosen;

    // Pass 1: Max logit & argmax (vectorized uint4 8x BF16)
    float best_v = -FLT_MAX;
    int32_t best_i = vocab_size;
    const int v8 = vocab_size >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i = tid; i < v8; i += blockDim.x) {
        float x[8];
        unpack_bf16x8(__ldg(row8 + i), x);
        int base = i << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (x[j] > best_v || (x[j] == best_v && (base + j) < best_i)) {
                best_v = x[j];
                best_i = base + j;
            }
        }
    }
    for (int i = (v8 << 3) + tid; i < vocab_size; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < num_warps) ? s_val[lane] : -FLT_MAX;
        int32_t idx = (lane < num_warps) ? s_idx[lane] : vocab_size;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { s_val[0] = v; s_idx[0] = idx; }
    }
    __syncthreads();

    const float max_logit = s_val[0];
    const int32_t argmax_id = s_idx[0];
    if (temp <= 0.0f || top_k == 1) {
        if (tid == 0) out_ids[b] = argmax_id;
        return;
    }

    // Pass 2: 64-bin probability-mass & count histogram
    if (tid < BINS) {
        s_bin_mass[tid] = 0.0f;
        s_bin_cnt[tid] = 0u;
    }
    __syncthreads();

    const float inv_t = 1.0f / temp;
    float local_sum = 0.0f;
    for (int i = tid; i < v8; i += blockDim.x) {
        float x[8];
        unpack_bf16x8(__ldg(row8 + i), x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float u = (max_logit - x[j]) * inv_t;
            if (u < kMaxU) {
                float p = expf(-u);
                local_sum += p;
                int bin = min(BINS - 1, max(0, static_cast<int>(u * kBinScale)));
                atomicAdd(&s_bin_mass[bin], p);
                atomicAdd(&s_bin_cnt[bin], 1u);
            }
        }
    }
    for (int i = (v8 << 3) + tid; i < vocab_size; i += blockDim.x) {
        float u = (max_logit - __bfloat162float(row[i])) * inv_t;
        if (u < kMaxU) {
            float p = expf(-u);
            local_sum += p;
            int bin = min(BINS - 1, max(0, static_cast<int>(u * kBinScale)));
            atomicAdd(&s_bin_mass[bin], p);
            atomicAdd(&s_bin_cnt[bin], 1u);
        }
    }
    // Block-reduce total sum
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) s_warp_sum[wid] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float total_z = 0.0f;
        for (int w = 0; w < num_warps; ++w) total_z += s_warp_sum[w];
        float target_mass = total_z * top_p;
        float cum_m = 0.0f;
        uint32_t cum_c = 0u;
        int cut_bin = BINS - 1;
        for (int bin = 0; bin < BINS; ++bin) {
            cum_m += s_bin_mass[bin];
            cum_c += s_bin_cnt[bin];
            cut_bin = bin;
            if (cum_m >= target_mass || (top_k > 0 && static_cast<int>(cum_c) >= top_k)) break;
        }
        s_cutoff_u = (static_cast<float>(cut_bin + 1)) / kBinScale;
        s_trunc_mass = fmaxf(cum_m, 1e-12f);
        // SplitMix64 uniform [0, 1) from per-row seed
        uint64_t z = seeds[b] + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u01 = static_cast<float>((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        s_target_r = u01 * s_trunc_mass;
        s_chosen = argmax_id;
    }
    __syncthreads();

    // Pass 3: Exact parallel prefix-sum multinomial draw over tokens with u <= cutoff_u
    const float cutoff_u = s_cutoff_u;
    const float target_r = s_target_r;
    // Step 3a: Compute per-thread mass in its strided subset, then exclusive scan across 512 threads!
    float thr_mass = 0.0f;
    for (int i = tid; i < v8; i += blockDim.x) {
        float x[8];
        unpack_bf16x8(__ldg(row8 + i), x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float u = (max_logit - x[j]) * inv_t;
            if (u <= cutoff_u) thr_mass += expf(-u);
        }
    }
    for (int i = (v8 << 3) + tid; i < vocab_size; i += blockDim.x) {
        float u = (max_logit - __bfloat162float(row[i])) * inv_t;
        if (u <= cutoff_u) thr_mass += expf(-u);
    }

    // Intra-warp inclusive scan
    float w_scan = thr_mass;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
        if (lane >= off) w_scan += up;
    }
    if (lane == 31) s_warp_sum[wid] = w_scan;
    __syncthreads();
    if (wid == 0) {
        float ws = (lane < num_warps) ? s_warp_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < num_warps) s_warp_sum[lane] = ws;
    }
    __syncthreads();

    float warp_base = (wid > 0) ? s_warp_sum[wid - 1] : 0.0f;
    float thr_end = warp_base + w_scan;
    float thr_start = thr_end - thr_mass;

    if (thr_start <= target_r && target_r < thr_end) {
        float acc = thr_start;
        int32_t pick = argmax_id;
        bool found = false;
        for (int i = tid; i < v8 && !found; i += blockDim.x) {
            float x[8];
            unpack_bf16x8(__ldg(row8 + i), x);
            int base = i << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float u = (max_logit - x[j]) * inv_t;
                if (u <= cutoff_u) {
                    acc += expf(-u);
                    if (acc >= target_r && !found) {
                        pick = base + j;
                        found = true;
                    }
                }
            }
        }
        if (!found) {
            for (int i = (v8 << 3) + tid; i < vocab_size; i += blockDim.x) {
                float u = (max_logit - __bfloat162float(row[i])) * inv_t;
                if (u <= cutoff_u) {
                    acc += expf(-u);
                    if (acc >= target_r) {
                        pick = i;
                        break;
                    }
                }
            }
        }
        s_chosen = pick;
    }
    __syncthreads();
    if (tid == 0) out_ids[b] = s_chosen;
}

void launch_sample_top_k_top_p_bf16(
    const __nv_bfloat16* logits_bf16,
    const float* d_temps,
    const float* d_top_ps,
    const int32_t* d_top_ks,
    const uint64_t* d_seeds,
    int32_t* out_ids,
    int batch_size,
    int vocab_size,
    cudaStream_t stream) {
    if (batch_size <= 0 || vocab_size <= 0) return;
    k_sample_top_k_top_p_bf16<<<batch_size, 512, 0, stream>>>(
        logits_bf16, d_temps, d_top_ps, d_top_ks, d_seeds, out_ids, vocab_size);
}

// ============================================================================
// GPU Coalesced Block Gather/Scatter for 256K Host Swap DMA
//   Packs scattered physical KV blocks into a contiguous GPU staging slab so
//   Host Swap executes as 1 coalesced PCIe DMA instead of 196K individual calls!
// ============================================================================
__global__ void k_pack_blocks_u4(
    uint4* __restrict__ dst_contiguous,
    const uint4* __restrict__ src_pool,
    const int32_t* __restrict__ block_ids,
    size_t u4_per_block) {
    const int bi = blockIdx.y;
    const int32_t phys = block_ids[bi];
    uint4* dst = dst_contiguous + static_cast<size_t>(bi) * u4_per_block;
    const uint4* src = src_pool + static_cast<size_t>(phys) * u4_per_block;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < u4_per_block; i += stride) {
        dst[i] = __ldg(src + i);
    }
}

__global__ void k_unpack_blocks_u4(
    uint4* __restrict__ dst_pool,
    const uint4* __restrict__ src_contiguous,
    const int32_t* __restrict__ block_ids,
    size_t u4_per_block) {
    const int bi = blockIdx.y;
    const int32_t phys = block_ids[bi];
    uint4* dst = dst_pool + static_cast<size_t>(phys) * u4_per_block;
    const uint4* src = src_contiguous + static_cast<size_t>(bi) * u4_per_block;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < u4_per_block; i += stride) {
        dst[i] = __ldg(src + i);
    }
}

void launch_pack_blocks_u4(
    uint4* dst_contiguous,
    const uint4* src_pool,
    const int32_t* d_block_ids,
    int num_blocks,
    size_t u4_per_block,
    cudaStream_t stream) {
    if (num_blocks <= 0 || u4_per_block == 0) return;
    int bx = static_cast<int>(std::min<size_t>(16, (u4_per_block + 255) / 256));
    if (bx < 1) bx = 1;
    k_pack_blocks_u4<<<dim3(bx, num_blocks), 256, 0, stream>>>(
        dst_contiguous, src_pool, d_block_ids, u4_per_block);
}

void launch_unpack_blocks_u4(
    uint4* dst_pool,
    const uint4* src_contiguous,
    const int32_t* d_block_ids,
    int num_blocks,
    size_t u4_per_block,
    cudaStream_t stream) {
    if (num_blocks <= 0 || u4_per_block == 0) return;
    int bx = static_cast<int>(std::min<size_t>(16, (u4_per_block + 255) / 256));
    if (bx < 1) bx = 1;
    k_unpack_blocks_u4<<<dim3(bx, num_blocks), 256, 0, stream>>>(
        dst_pool, src_contiguous, d_block_ids, u4_per_block);
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

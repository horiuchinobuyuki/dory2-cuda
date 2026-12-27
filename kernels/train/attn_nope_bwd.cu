#if D2C_USE_CUDA

#include "d2c/train/cuda_train_kernels.cuh"

#include <cmath>
#include <cstdint>

namespace d2c::train::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// 1 warp (32 lanes x 4 dims = 128 = HD) per (q, hq)
// Exact online softmax forward saving FP32 LSE[q, hq] with Tree-Causal mask!
__global__ void k_nope_attn_fwd_train_hd128(
    const __nv_bfloat16* __restrict__ qkv,
    const int32_t* __restrict__ doc_ids,
    const int8_t* __restrict__ branch_ids,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int T, int HQ, int HKV) {
    constexpr int HD = 128;
    const int q = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (q >= T || hq >= HQ) return;

    const int gqa = HQ / HKV;
    const int hkv = hq / gqa;
    const int q_size = HQ * HD;
    const int kv_size = HKV * HD;
    const int qkv_stride = q_size + 2 * kv_size;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const int d0 = lane * 4;

    const __nv_bfloat16* qp = qkv + static_cast<size_t>(q) * qkv_stride + hq * HD + d0;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(qp[i]);

    const int q_doc = doc_ids ? doc_ids[q] : 0;
    const int8_t q_br = branch_ids ? branch_ids[q] : 0;

    float m = -1e30f;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = 0; k <= q; ++k) {
        if (doc_ids && doc_ids[k] != q_doc) continue;
        if (branch_ids) {
            int8_t bk = branch_ids[k];
            if (bk != 0 && bk != q_br) continue;
        }
        const __nv_bfloat16* kp = qkv + static_cast<size_t>(k) * qkv_stride + q_size + hkv * HD + d0;
        const __nv_bfloat16* vp = kp + kv_size;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot = fmaf(qv[i], __bfloat162float(kp[i]), dot);
        dot = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0) * scale;

        float new_m = fmaxf(m, dot);
        float alpha = expf(m - new_m);
        float p = expf(dot - new_m);
        l = l * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i] = fmaf(p, __bfloat162float(vp[i]), acc[i] * alpha);
        }
        m = new_m;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (lane == 0) {
        LSE[static_cast<size_t>(q) * HQ + hq] = m + logf(fmaxf(l, 1e-30f));
    }
    __nv_bfloat16* op = O + (static_cast<size_t>(q) * HQ + hq) * HD + d0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = __float2bfloat16(acc[i] * inv_l);
}

// Precompute Di[q, hq] = sum_d dO[q, hq, d] * O[q, hq, d]
__global__ void k_nope_attn_bwd_di_hd128(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ O,
    float* __restrict__ Di,
    int T, int HQ) {
    constexpr int HD = 128;
    const int q = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;
    if (q >= T || hq >= HQ) return;
    const size_t base = (static_cast<size_t>(q) * HQ + hq) * HD + lane * 4;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s = fmaf(__bfloat162float(dO[base + i]), __bfloat162float(O[base + i]), s);
    }
    s = warp_reduce_sum(s);
    if (lane == 0) Di[static_cast<size_t>(q) * HQ + hq] = s;
}

// Zero-atomic exact dQ kernel: 1 warp per (q, hq)
__global__ void k_nope_attn_bwd_dq_hd128(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ LSE,
    const float* __restrict__ Di,
    const int32_t* __restrict__ doc_ids,
    const int8_t* __restrict__ branch_ids,
    __nv_bfloat16* __restrict__ d_qkv,
    int T, int HQ, int HKV) {
    constexpr int HD = 128;
    const int q = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;
    if (q >= T || hq >= HQ) return;

    const int gqa = HQ / HKV;
    const int hkv = hq / gqa;
    const int q_size = HQ * HD;
    const int kv_size = HKV * HD;
    const int qkv_stride = q_size + 2 * kv_size;
    const float scale = 0.08838834764831845f;
    const int d0 = lane * 4;

    const __nv_bfloat16* qp  = qkv + static_cast<size_t>(q) * qkv_stride + hq * HD + d0;
    const __nv_bfloat16* dop = dO + (static_cast<size_t>(q) * HQ + hq) * HD + d0;
    float qv[4], dov[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i]  = __bfloat162float(qp[i]);
        dov[i] = __bfloat162float(dop[i]);
    }
    const float lse_q = LSE[static_cast<size_t>(q) * HQ + hq];
    const float di_q  = Di[static_cast<size_t>(q) * HQ + hq];
    const int q_doc   = doc_ids ? doc_ids[q] : 0;
    const int8_t q_br = branch_ids ? branch_ids[q] : 0;

    float dqv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k <= q; ++k) {
        if (doc_ids && doc_ids[k] != q_doc) continue;
        if (branch_ids) {
            int8_t bk = branch_ids[k];
            if (bk != 0 && bk != q_br) continue;
        }
        const __nv_bfloat16* kp = qkv + static_cast<size_t>(k) * qkv_stride + q_size + hkv * HD + d0;
        const __nv_bfloat16* vp = kp + kv_size;
        float kv[4];
        float s = 0.0f, dp = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] = __bfloat162float(kp[i]);
            s  = fmaf(qv[i], kv[i], s);
            dp = fmaf(dov[i], __bfloat162float(vp[i]), dp);
        }
        s  = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(s), 0) * scale;
        dp = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dp), 0);
        float p  = expf(s - lse_q);
        float ds = p * (dp - di_q) * scale;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dqv[i] = fmaf(ds, kv[i], dqv[i]);
    }

    __nv_bfloat16* dqp = d_qkv + static_cast<size_t>(q) * qkv_stride + hq * HD + d0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dqp[i] = __float2bfloat16(dqv[i]);
}

// Zero-atomic deterministic exact dK, dV kernel: 1 warp per (k, hkv)
__global__ void k_nope_attn_bwd_dkv_hd128(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ LSE,
    const float* __restrict__ Di,
    const int32_t* __restrict__ doc_ids,
    const int8_t* __restrict__ branch_ids,
    __nv_bfloat16* __restrict__ d_qkv,
    int T, int HQ, int HKV) {
    constexpr int HD = 128;
    const int k = blockIdx.x;
    const int hkv = blockIdx.y;
    const int lane = threadIdx.x;
    if (k >= T || hkv >= HKV) return;

    const int gqa = HQ / HKV;
    const int q_size = HQ * HD;
    const int kv_size = HKV * HD;
    const int qkv_stride = q_size + 2 * kv_size;
    const float scale = 0.08838834764831845f;
    const int d0 = lane * 4;

    const __nv_bfloat16* kp = qkv + static_cast<size_t>(k) * qkv_stride + q_size + hkv * HD + d0;
    const __nv_bfloat16* vp = kp + kv_size;
    float kv[4], vv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[i] = __bfloat162float(kp[i]);
        vv[i] = __bfloat162float(vp[i]);
    }
    const int k_doc   = doc_ids ? doc_ids[k] : 0;
    const int8_t k_br = branch_ids ? branch_ids[k] : 0;

    float dkv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dvv[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int q = k; q < T; ++q) {
        if (doc_ids && doc_ids[q] != k_doc) break; // packed docs are contiguous!
        if (branch_ids) {
            int8_t bq = branch_ids[q];
            if (k_br != 0 && k_br != bq) continue;
        }
        const __nv_bfloat16* q_row = qkv + static_cast<size_t>(q) * qkv_stride;
        for (int g = 0; g < gqa; ++g) {
            const int hq = hkv * gqa + g;
            const __nv_bfloat16* qp  = q_row + hq * HD + d0;
            const __nv_bfloat16* dop = dO + (static_cast<size_t>(q) * HQ + hq) * HD + d0;
            float qv[4], dov[4];
            float s = 0.0f, dp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i]  = __bfloat162float(qp[i]);
                dov[i] = __bfloat162float(dop[i]);
                s  = fmaf(qv[i], kv[i], s);
                dp = fmaf(dov[i], vv[i], dp);
            }
            s  = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(s), 0) * scale;
            dp = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dp), 0);
            float p  = expf(s - LSE[static_cast<size_t>(q) * HQ + hq]);
            float ds = p * (dp - Di[static_cast<size_t>(q) * HQ + hq]) * scale;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dvv[i] = fmaf(p, dov[i], dvv[i]);
                dkv[i] = fmaf(ds, qv[i], dkv[i]);
            }
        }
    }

    __nv_bfloat16* dkp = d_qkv + static_cast<size_t>(k) * qkv_stride + q_size + hkv * HD + d0;
    __nv_bfloat16* dvp = dkp + kv_size;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dkp[i] = __float2bfloat16(dkv[i]);
        dvp[i] = __float2bfloat16(dvv[i]);
    }
}

} // namespace

void launch_nope_attn_fwd_train_bf16(
    const __nv_bfloat16* qkv,
    const int32_t* doc_ids,
    const int8_t* branch_ids,
    __nv_bfloat16* attn_out,
    float* lse_out,
    int T, int HQ, int HKV, int HD, cudaStream_t stream) {
    if (T <= 0 || HQ <= 0 || HKV <= 0) return;
    (void)HD;
    dim3 grid(T, HQ);
    k_nope_attn_fwd_train_hd128<<<grid, 32, 0, stream>>>(
        qkv, doc_ids, branch_ids, attn_out, lse_out, T, HQ, HKV);
}

void launch_nope_attn_bwd_bf16(
    const __nv_bfloat16* dO,
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* O,
    const float* lse,
    const int32_t* doc_ids,
    const int8_t* branch_ids,
    __nv_bfloat16* d_qkv,
    float* d_di_scratch,
    int T, int HQ, int HKV, int HD, cudaStream_t stream) {
    if (T <= 0 || HQ <= 0 || HKV <= 0) return;
    (void)HD;
    dim3 grid_q(T, HQ);
    dim3 grid_kv(T, HKV);
    k_nope_attn_bwd_di_hd128<<<grid_q, 32, 0, stream>>>(dO, O, d_di_scratch, T, HQ);
    k_nope_attn_bwd_dq_hd128<<<grid_q, 32, 0, stream>>>(
        dO, qkv, lse, d_di_scratch, doc_ids, branch_ids, d_qkv, T, HQ, HKV);
    k_nope_attn_bwd_dkv_hd128<<<grid_kv, 32, 0, stream>>>(
        dO, qkv, lse, d_di_scratch, doc_ids, branch_ids, d_qkv, T, HQ, HKV);
}

} // namespace d2c::train::cuda

#endif // D2C_USE_CUDA

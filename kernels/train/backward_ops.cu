#if D2C_USE_CUDA

#include "d2c/train/cuda_train_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace d2c::train::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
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

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_rmsnorm_fwd_train_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int H, float eps) {
    const int t = blockIdx.x;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* yt = y + static_cast<size_t>(t) * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xt[i]);
        ss = fmaf(v, v, ss);
    }
    float total = block_reduce_sum(ss);
    float rstd = rsqrtf(total / static_cast<float>(H) + eps);
    if (threadIdx.x == 0 && rstd_out) rstd_out[t] = rstd;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(xt[i]) * rstd * __bfloat162float(__ldg(w + i));
        yt[i] = __float2bfloat16(v);
    }
}

__global__ void k_rmsnorm_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ dx,
    int H, bool accumulate_dx) {
    const int t = blockIdx.x;
    const __nv_bfloat16* dyt = dy + static_cast<size_t>(t) * H;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* dxt = dx + static_cast<size_t>(t) * H;
    const float r = rstd[t];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float g = __bfloat162float(dyt[i]) * __bfloat162float(__ldg(w + i));
        dot = fmaf(g, __bfloat162float(xt[i]), dot);
    }
    float total_dot = block_reduce_sum(dot);
    float coeff = total_dot * r * r / static_cast<float>(H);

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float g = __bfloat162float(dyt[i]) * __bfloat162float(__ldg(w + i));
        float val = (g - __bfloat162float(xt[i]) * coeff) * r;
        if (accumulate_dx) val += __bfloat162float(dxt[i]);
        dxt[i] = __float2bfloat16(val);
    }
}

__global__ void k_relu2_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ pre,
    __nv_bfloat16* __restrict__ dx,
    int numel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float p = __bfloat162float(pre[idx]);
    float val = (p > 0.0f) ? (__bfloat162float(dy[idx]) * 2.0f * p) : 0.0f;
    dx[idx] = __float2bfloat16(val);
}

__global__ void k_loop_film_fwd_train_bf16(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ cond_row_ptr,
    __nv_bfloat16* __restrict__ y_film,
    int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int h = idx % H;
    float sc = __bfloat162float(__ldg(cond_row_ptr + h));
    float sh = __bfloat162float(__ldg(cond_row_ptr + H + h));
    y_film[idx] = __float2bfloat16(sc * __bfloat162float(normed[idx]) + sh);
}

__global__ void k_loop_adapter_gate_mul_bf16(
    __nv_bfloat16* __restrict__ mid,
    const __nv_bfloat16* __restrict__ adapter_gate,
    int T, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * R) return;
    const int r = idx % R;
    mid[idx] = __float2bfloat16(__bfloat162float(mid[idx]) * __bfloat162float(__ldg(adapter_gate + r)));
}

__global__ void k_loop_film_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy_film,
    const __nv_bfloat16* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ d_normed,
    int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int h = idx % H;
    d_normed[idx] = __float2bfloat16(__bfloat162float(dy_film[idx]) * __bfloat162float(__ldg(scale_ptr + h)));
}

__global__ void k_gated_residual_fwd_train_bf16(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ mixer_out,
    const __nv_bfloat16* __restrict__ gate_ptr,
    int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int h = idx % H;
    float g = __bfloat162float(__ldg(gate_ptr + h));
    hidden[idx] = __float2bfloat16(__bfloat162float(hidden[idx]) + g * __bfloat162float(mixer_out[idx]));
}

__global__ void k_gated_residual_bwd_bf16(
    const __nv_bfloat16* __restrict__ d_hidden,
    const __nv_bfloat16* __restrict__ gate_ptr,
    __nv_bfloat16* __restrict__ d_mixer_out,
    int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int h = idx % H;
    d_mixer_out[idx] = __float2bfloat16(__bfloat162float(d_hidden[idx]) * __bfloat162float(__ldg(gate_ptr + h)));
}

__global__ void k_loop_seam_fwd_train_bf16(
    const __nv_bfloat16* __restrict__ loop_input,
    const __nv_bfloat16* __restrict__ input_h,
    const __nv_bfloat16* __restrict__ entry_norm_w,
    const __nv_bfloat16* __restrict__ seam_row_ptr, // [entry_scale(H), entry_shift(H), exit_gate(H), input_mix(H)]
    __nv_bfloat16* __restrict__ x_out,
    float* __restrict__ rstd_out,
    int H, float eps) {
    const int t = blockIdx.x;
    const __nv_bfloat16* li = loop_input + static_cast<size_t>(t) * H;
    const __nv_bfloat16* ih = input_h + static_cast<size_t>(t) * H;
    __nv_bfloat16* xo = x_out + static_cast<size_t>(t) * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(li[i]);
        ss = fmaf(v, v, ss);
    }
    float rstd = rsqrtf(block_reduce_sum(ss) / static_cast<float>(H) + eps);
    if (threadIdx.x == 0) rstd_out[t] = rstd;

    const __nv_bfloat16* es  = seam_row_ptr + 0 * H;
    const __nv_bfloat16* esh = seam_row_ptr + 1 * H;
    const __nv_bfloat16* im  = seam_row_ptr + 3 * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float enw = entry_norm_w ? __bfloat162float(__ldg(entry_norm_w + i)) : 1.0f;
        float en = (__bfloat162float(li[i]) * rstd) * enw;
        float v = __bfloat162float(__ldg(es + i)) * en
                + __bfloat162float(__ldg(esh + i))
                + __bfloat162float(__ldg(im + i)) * __bfloat162float(ih[i]);
        xo[i] = __float2bfloat16(v);
    }
}

__global__ void k_loop_seam_bwd_bf16(
    const __nv_bfloat16* __restrict__ dx_out,
    const __nv_bfloat16* __restrict__ loop_input,
    const __nv_bfloat16* __restrict__ entry_norm_w,
    const __nv_bfloat16* __restrict__ seam_row_ptr,
    const float* __restrict__ rstd,
    __nv_bfloat16* __restrict__ d_loop_input,
    __nv_bfloat16* __restrict__ d_input_h,
    int H) {
    const int t = blockIdx.x;
    const __nv_bfloat16* dx = dx_out + static_cast<size_t>(t) * H;
    const __nv_bfloat16* li = loop_input + static_cast<size_t>(t) * H;
    __nv_bfloat16* dli = d_loop_input + static_cast<size_t>(t) * H;
    __nv_bfloat16* dih = d_input_h + static_cast<size_t>(t) * H;
    const __nv_bfloat16* es = seam_row_ptr + 0 * H;
    const __nv_bfloat16* im = seam_row_ptr + 3 * H;
    const float r = rstd[t];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float d = __bfloat162float(dx[i]);
        float enw = entry_norm_w ? __bfloat162float(__ldg(entry_norm_w + i)) : 1.0f;
        float g = d * __bfloat162float(__ldg(es + i)) * enw;
        dot = fmaf(g, __bfloat162float(li[i]), dot);
    }
    float coeff = block_reduce_sum(dot) * r * r / static_cast<float>(H);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float d = __bfloat162float(dx[i]);
        float enw = entry_norm_w ? __bfloat162float(__ldg(entry_norm_w + i)) : 1.0f;
        float g = d * __bfloat162float(__ldg(es + i)) * enw;
        float add_li = (g - __bfloat162float(li[i]) * coeff) * r;
        float add_ih = d * __bfloat162float(__ldg(im + i));
        dli[i] = __float2bfloat16(__bfloat162float(dli[i]) + add_li);
        dih[i] = __float2bfloat16(__bfloat162float(dih[i]) + add_ih);
    }
}

__global__ void k_state_update_fwd_train_bf16(
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_lin,
    const __nv_bfloat16* __restrict__ b_su,
    const float* __restrict__ base_alpha_raw,
    const __nv_bfloat16* __restrict__ exit_gate,
    __nv_bfloat16* __restrict__ new_state,
    float* __restrict__ saved_alpha,
    int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int h = idx % H;
    float gl = __bfloat162float(gate_lin[idx]) + (b_su ? __bfloat162float(__ldg(b_su + h)) : 0.0f);
    float base_sp = softplus_dev(__ldg(base_alpha_raw + h));
    float a = sigmoid_dev(gl) * base_sp;
    saved_alpha[idx] = a;
    float eg = __bfloat162float(__ldg(exit_gate + h));
    float st = __bfloat162float(state[idx]);
    float xv = __bfloat162float(x[idx]);
    new_state[idx] = __float2bfloat16(st + eg * a * (xv - st));
}

__global__ void k_state_update_bwd_bf16(
    const __nv_bfloat16* __restrict__ d_new_state,
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ base_alpha_raw,
    const __nv_bfloat16* __restrict__ exit_gate,
    const float* __restrict__ saved_alpha,
    __nv_bfloat16* __restrict__ d_state,
    __nv_bfloat16* __restrict__ d_x,
    __nv_bfloat16* __restrict__ d_gate_lin,
    int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * H) return;
    const int h = idx % H;
    float dns = __bfloat162float(d_new_state[idx]);
    float st = __bfloat162float(state[idx]);
    float xv = __bfloat162float(x[idx]);
    float a = saved_alpha[idx];
    float eg = __bfloat162float(__ldg(exit_gate + h));
    float eff = eg * a;
    d_x[idx] = __float2bfloat16(dns * eff);
    d_state[idx] = __float2bfloat16(__bfloat162float(d_state[idx]) + dns * (1.0f - eff));

    float base_sp = softplus_dev(__ldg(base_alpha_raw + h));
    float sig = (base_sp > 1e-12f) ? (a / base_sp) : 0.0f;
    float d_gl = dns * (xv - st) * eg * base_sp * sig * (1.0f - sig);
    d_gate_lin[idx] = __float2bfloat16(d_gl);
}

__global__ void k_add_bf16(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int numel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void k_add_two_bf16(__nv_bfloat16* __restrict__ dst,
                               const __nv_bfloat16* __restrict__ a,
                               const __nv_bfloat16* __restrict__ b, int numel) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numel) dst[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

// Stateless counter-based deterministic dropout (0 extra VRAM, identical on recompute!)
__global__ void k_lora_dropout_bf16(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int numel, float dropout_p, float inv_keep, uint64_t seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    uint64_t z = seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = static_cast<float>(z & 0xFFFFFFu) * (1.0f / 16777216.0f);
    out[idx] = (u < dropout_p) ? __float2bfloat16(0.0f) : __float2bfloat16(__bfloat162float(in[idx]) * inv_keep);
}

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

__device__ __forceinline__ float rademacher_sign_train(uint32_t idx) {
    uint32_t h = idx * 0x9e3779b1u + 0x85ebca6bu;
    h ^= h >> 16;
    h *= 0xc2b2ae35u;
    h ^= h >> 15;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wht128_warp_train(float& v0, float& v1, float& v2, float& v3, int lane) {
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

__global__ void k_hadamard_unrotate_128_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int K, bool accumulate) {
    const int blk128 = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (m >= M) return;

    const uint32_t k0 = static_cast<uint32_t>(blk128 * 128);
    const size_t base = static_cast<size_t>(m) * K + k0;

    float v0 = __bfloat162float(src[base + lane]);
    float v1 = __bfloat162float(src[base + lane + 32]);
    float v2 = __bfloat162float(src[base + lane + 64]);
    float v3 = __bfloat162float(src[base + lane + 96]);

    wht128_warp_train(v0, v1, v2, v3, lane);

    v0 *= rademacher_sign_train(k0 + lane);
    v1 *= rademacher_sign_train(k0 + lane + 32);
    v2 *= rademacher_sign_train(k0 + lane + 64);
    v3 *= rademacher_sign_train(k0 + lane + 96);

    if (accumulate) {
        dst[base + lane]      = __float2bfloat16(__bfloat162float(dst[base + lane]) + v0);
        dst[base + lane + 32] = __float2bfloat16(__bfloat162float(dst[base + lane + 32]) + v1);
        dst[base + lane + 64] = __float2bfloat16(__bfloat162float(dst[base + lane + 64]) + v2);
        dst[base + lane + 96] = __float2bfloat16(__bfloat162float(dst[base + lane + 96]) + v3);
    } else {
        dst[base + lane]      = __float2bfloat16(v0);
        dst[base + lane + 32] = __float2bfloat16(v1);
        dst[base + lane + 64] = __float2bfloat16(v2);
        dst[base + lane + 96] = __float2bfloat16(v3);
    }
}

__global__ void k_grad_norm_sq_f32(const float* __restrict__ g, float* __restrict__ out, size_t n) {
    float acc = 0.0f;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = g[i];
        acc = fmaf(v, v, acc);
    }
    float bsum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out, bsum);
}

__global__ void k_adamw_fp32_to_bf16_step(
    float* __restrict__ master,
    __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    size_t n,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float grad_scale,
    float inv_bc1, float inv_bc2) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i] * grad_scale;
    float w = master[i];
    float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    float m_hat = m * inv_bc1;
    float v_hat = v * inv_bc2;
    w = w * (1.0f - lr * weight_decay) - lr * m_hat / (sqrtf(v_hat) + eps);
    master[i] = w;
    w_bf16[i] = __float2bfloat16(w);
}

} // namespace

void launch_rmsnorm_fwd_train_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* y, float* rstd, int T, int H, float eps, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    k_rmsnorm_fwd_train_bf16<<<T, 256, 0, stream>>>(x, w, y, rstd, H, eps);
}

void launch_rmsnorm_bwd_bf16(
    const __nv_bfloat16* dy, const __nv_bfloat16* x, const __nv_bfloat16* w, const float* rstd,
    __nv_bfloat16* dx, int T, int H, bool accumulate_dx, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    k_rmsnorm_bwd_bf16<<<T, 256, 0, stream>>>(dy, x, w, rstd, dx, H, accumulate_dx);
}

void launch_relu2_bwd_bf16(
    const __nv_bfloat16* dy, const __nv_bfloat16* pre_relu2,
    __nv_bfloat16* dx, int numel, cudaStream_t stream) {
    if (numel <= 0) return;
    k_relu2_bwd_bf16<<<(numel + 255) / 256, 256, 0, stream>>>(dy, pre_relu2, dx, numel);
}

void launch_loop_film_fwd_train_bf16(
    const __nv_bfloat16* normed, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    __nv_bfloat16* y_film, int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const int total = T * H;
    k_loop_film_fwd_train_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
        normed, cond_table + static_cast<size_t>(cond_row) * cond_stride, y_film, T, H);
}

void launch_loop_adapter_gate_mul_bf16(
    __nv_bfloat16* mid, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    int T, int H, int R, cudaStream_t stream) {
    if (T <= 0 || R <= 0) return;
    const int total = T * R;
    const __nv_bfloat16* ag = cond_table + static_cast<size_t>(cond_row) * cond_stride + 3 * H;
    k_loop_adapter_gate_mul_bf16<<<(total + 255) / 256, 256, 0, stream>>>(mid, ag, T, R);
}

void launch_loop_film_bwd_bf16(
    const __nv_bfloat16* dy_film, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    __nv_bfloat16* d_normed, int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const int total = T * H;
    const __nv_bfloat16* sc = cond_table + static_cast<size_t>(cond_row) * cond_stride;
    k_loop_film_bwd_bf16<<<(total + 255) / 256, 256, 0, stream>>>(dy_film, sc, d_normed, T, H);
}

void launch_gated_residual_fwd_train_bf16(
    __nv_bfloat16* hidden, const __nv_bfloat16* mixer_out,
    const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const int total = T * H;
    const __nv_bfloat16* gate = cond_table + static_cast<size_t>(cond_row) * cond_stride + 2 * H;
    k_gated_residual_fwd_train_bf16<<<(total + 255) / 256, 256, 0, stream>>>(hidden, mixer_out, gate, T, H);
}

void launch_gated_residual_bwd_bf16(
    const __nv_bfloat16* d_hidden, const __nv_bfloat16* cond_table, int cond_row, int cond_stride,
    __nv_bfloat16* d_mixer_out, int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const int total = T * H;
    const __nv_bfloat16* gate = cond_table + static_cast<size_t>(cond_row) * cond_stride + 2 * H;
    k_gated_residual_bwd_bf16<<<(total + 255) / 256, 256, 0, stream>>>(d_hidden, gate, d_mixer_out, T, H);
}

void launch_loop_seam_fwd_train_bf16(
    const __nv_bfloat16* loop_input, const __nv_bfloat16* input_h,
    const __nv_bfloat16* entry_norm_w,
    const __nv_bfloat16* seam_table, int seam_row,
    __nv_bfloat16* x_out, float* rstd_out, int T, int H, float eps, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    k_loop_seam_fwd_train_bf16<<<T, 256, 0, stream>>>(
        loop_input, input_h, entry_norm_w,
        seam_table + static_cast<size_t>(seam_row) * (4 * H), x_out, rstd_out, H, eps);
}

void launch_loop_seam_bwd_bf16(
    const __nv_bfloat16* dx_out, const __nv_bfloat16* loop_input,
    const __nv_bfloat16* entry_norm_w,
    const __nv_bfloat16* seam_table, int seam_row, const float* rstd,
    __nv_bfloat16* d_loop_input, __nv_bfloat16* d_input_h, int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    k_loop_seam_bwd_bf16<<<T, 256, 0, stream>>>(
        dx_out, loop_input, entry_norm_w,
        seam_table + static_cast<size_t>(seam_row) * (4 * H),
        rstd, d_loop_input, d_input_h, H);
}

void launch_state_update_fwd_train_bf16(
    const __nv_bfloat16* state, const __nv_bfloat16* x, const __nv_bfloat16* gate_lin,
    const __nv_bfloat16* b_su, const float* base_alpha_raw,
    const __nv_bfloat16* seam_table, int seam_row,
    __nv_bfloat16* new_state, float* saved_alpha, int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const int total = T * H;
    const __nv_bfloat16* exit_gate = seam_table + static_cast<size_t>(seam_row) * (4 * H) + 2 * H;
    k_state_update_fwd_train_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
        state, x, gate_lin, b_su, base_alpha_raw, exit_gate, new_state, saved_alpha, T, H);
}

void launch_state_update_bwd_bf16(
    const __nv_bfloat16* d_new_state, const __nv_bfloat16* state, const __nv_bfloat16* x,
    const float* base_alpha_raw, const __nv_bfloat16* seam_table, int seam_row,
    const float* saved_alpha,
    __nv_bfloat16* d_state, __nv_bfloat16* d_x, __nv_bfloat16* d_gate_lin,
    int T, int H, cudaStream_t stream) {
    if (T <= 0 || H <= 0) return;
    const int total = T * H;
    const __nv_bfloat16* exit_gate = seam_table + static_cast<size_t>(seam_row) * (4 * H) + 2 * H;
    k_state_update_bwd_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
        d_new_state, state, x, base_alpha_raw, exit_gate, saved_alpha, d_state, d_x, d_gate_lin, T, H);
}

void launch_add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int numel, cudaStream_t stream) {
    if (numel <= 0) return;
    k_add_bf16<<<(numel + 255) / 256, 256, 0, stream>>>(dst, src, numel);
}

void launch_add_two_bf16(__nv_bfloat16* dst, const __nv_bfloat16* a, const __nv_bfloat16* b,
                         int numel, cudaStream_t stream) {
    if (numel <= 0) return;
    k_add_two_bf16<<<(numel + 255) / 256, 256, 0, stream>>>(dst, a, b, numel);
}

void launch_lora_dropout_bf16(
    const __nv_bfloat16* in, __nv_bfloat16* out,
    int numel, float dropout_p, uint64_t seed, cudaStream_t stream) {
    if (numel <= 0) return;
    if (dropout_p <= 0.0f) {
        if (in != out) cudaMemcpyAsync(out, in, static_cast<size_t>(numel) * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream);
        return;
    }
    float inv_keep = 1.0f / (1.0f - dropout_p);
    k_lora_dropout_bf16<<<(numel + 255) / 256, 256, 0, stream>>>(in, out, numel, dropout_p, inv_keep, seed);
}

void launch_hadamard_unrotate_128_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* out, int M, int K, bool accumulate, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    dim3 block(32);
    dim3 grid(K / 128, M);
    k_hadamard_unrotate_128_bf16<<<grid, block, 0, stream>>>(x, out, M, K, accumulate);
}

void launch_grad_norm_sq_f32(const float* grad, float* d_norm_sq_out, size_t numel, cudaStream_t stream) {
    if (numel == 0) return;
    int blocks = static_cast<int>(std::min<size_t>(256, (numel + 255) / 256));
    k_grad_norm_sq_f32<<<blocks, 256, 0, stream>>>(grad, d_norm_sq_out, numel);
}

void launch_adamw_fp32_to_bf16_step(
    float* master_fp32, __nv_bfloat16* w_bf16,
    const float* grad_fp32, float* m_fp32, float* v_fp32,
    size_t numel, float lr, float beta1, float beta2, float eps,
    float weight_decay, float grad_scale, int step, cudaStream_t stream) {
    if (numel == 0) return;
    float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(step)));
    float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step)));
    int blocks = static_cast<int>((numel + 255) / 256);
    k_adamw_fp32_to_bf16_step<<<blocks, 256, 0, stream>>>(
        master_fp32, w_bf16, grad_fp32, m_fp32, v_fp32, numel,
        lr, beta1, beta2, eps, weight_decay, grad_scale, inv_bc1, inv_bc2);
}

} // namespace d2c::train::cuda

#endif // D2C_USE_CUDA

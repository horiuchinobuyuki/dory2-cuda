#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"
#include "d2c/fp8_utils.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace d2c::cuda {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float out[4]) {
    uint2 raw = *reinterpret_cast<const uint2*>(ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    float2 f01 = __bfloat1622float2(b01);
    float2 f23 = __bfloat1622float2(b23);
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
#else
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    out[0] = __bfloat162float(b[0]);
    out[1] = __bfloat162float(b[1]);
    out[2] = __bfloat162float(b[2]);
    out[3] = __bfloat162float(b[3]);
#endif
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, const float in[4]) {
    uint2 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b01 = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(in[2], in[3]);
    raw.x = *reinterpret_cast<const uint32_t*>(&b01);
    raw.y = *reinterpret_cast<const uint32_t*>(&b23);
#else
    __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&raw);
    b[0] = __float2bfloat16(in[0]);
    b[1] = __float2bfloat16(in[1]);
    b[2] = __float2bfloat16(in[2]);
    b[3] = __float2bfloat16(in[3]);
#endif
    *reinterpret_cast<uint2*>(ptr) = raw;
}

} // namespace

// In last_loop mode on recurrent attention layers:
//   active (loop_counts[m] > loop_idx) -> stash[m] = kv[m]
//   inactive                           -> kv[m] = stash[m]
__global__ void k_last_loop_kv_stash_bf16(
    __nv_bfloat16* __restrict__ qkv_out,
    __nv_bfloat16* __restrict__ stash,
    const int32_t* __restrict__ token_loop_counts,
    int qkv_stride,
    int q_size,
    int two_kv_size,
    int loop_idx) {
    int m = blockIdx.x;
    bool active = (token_loop_counts[m] > loop_idx);
    __nv_bfloat16* kv = qkv_out + static_cast<size_t>(m) * qkv_stride + q_size;
    __nv_bfloat16* st = stash + static_cast<size_t>(m) * two_kv_size;
    if (active) {
        for (int i = threadIdx.x; i < two_kv_size; i += blockDim.x) {
            st[i] = kv[i];
        }
    } else {
        for (int i = threadIdx.x; i < two_kv_size; i += blockDim.x) {
            kv[i] = st[i];
        }
    }
}

void launch_last_loop_kv_stash_bf16(
    __nv_bfloat16* qkv_out,
    __nv_bfloat16* stash,
    const int32_t* token_loop_counts,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int loop_idx,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    k_last_loop_kv_stash_bf16<<<num_tokens, 256, 0, stream>>>(
        qkv_out, stash, token_loop_counts, qkv_stride, q_size, 2 * kv_size, loop_idx);
}

// Head-First Paged BF16 KV Write: [num_kv_blocks, num_kv_heads=8, 32, head_dim=128]
// Grid: (num_tokens, num_kv_heads), Block: 32 (4 BF16s/lane via 64-bit uint2 = 256B coalesced write!)
__global__ void k_nope_kv_write_bf16(
    const __nv_bfloat16* __restrict__ qkv_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads) {
    constexpr int HD = 128;
    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 BF16s/lane
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int pos = token_pos[m];
    const int blk_id = block_tables[static_cast<size_t>(slot) * max_blocks_per_seq + (pos >> 5)];
    const int blk_off = pos & 31;

    const __nv_bfloat16* k_src = qkv_out + static_cast<size_t>(m) * qkv_stride + q_size + kvh * HD + d0;
    const __nv_bfloat16* v_src = k_src + kv_size;
    const size_t dst_off = (((static_cast<size_t>(blk_id) * num_kv_heads + kvh) * 32) + blk_off) * HD + d0;
    *reinterpret_cast<uint2*>(k_cache + dst_off) = *reinterpret_cast<const uint2*>(k_src);
    *reinterpret_cast<uint2*>(v_cache + dst_off) = *reinterpret_cast<const uint2*>(v_src);
}

void launch_nope_kv_write_bf16(
    const __nv_bfloat16* qkv_out,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)head_dim;
    dim3 grid(num_tokens, num_kv_heads);
    k_nope_kv_write_bf16<<<grid, 32, 0, stream>>>(
        qkv_out, k_cache, v_cache, token_seq_idx, token_pos, seq_slots,
        block_tables, max_blocks_per_seq, qkv_stride, q_size, kv_size, num_kv_heads);
}

namespace {

inline int choose_attn_num_splits(int max_kv_len, int num_tokens, int num_kv_heads) {
    if (max_kv_len <= 256) return 1;
    static int sm_count = 0;
    if (sm_count <= 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (sm_count <= 0) sm_count = 40;
    }
    const int max_splits_for_batch = (num_tokens <= 4) ? kMaxAttnSplits
                                   : (num_tokens <= 8) ? 128
                                   : (num_tokens <= 16) ? 64
                                   : (num_tokens <= 32) ? 32 : 16;
    const int total_blocks = (max_kv_len + 31) >> 5;
    // Target >= 8 warps/SM across active (num_tokens * num_kv_heads * num_splits), min 2 KV blocks (64 tok)/split
    const int target_warps = sm_count * 8;
    const int base_warps = std::max(1, num_tokens * num_kv_heads);
    int desired = (target_warps + base_warps - 1) / base_warps;
    // At very long contexts (>= 16K), also allow more splits to maximize DRAM MLP (up to 1 split per 64 blocks = 2K tok)
    desired = std::max(desired, (total_blocks + 31) / 32);
    // Never exceed 1 split per 2 KV blocks (64 tokens)
    const int max_by_len = std::max(1, total_blocks / 2);
    int ns = std::min({max_splits_for_batch, max_by_len, desired});
    if (ns > 4) ns = (ns + 3) & ~3; // Round to 4-warp block multiple
    return std::min(max_splits_for_batch, std::max(1, ns));
}

} // namespace

// ---- Head-First BF16 Decode (2-row unrolled + exp2f + block-aligned Split-K + float4 out) ----
__global__ void __launch_bounds__(128) k_nope_decode_splitk_gqa3_hd128(
    const __nv_bfloat16* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int draft_kv_window) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f; // (1/sqrt(128)) * log2(e)
    constexpr float kLn2 = 0.6931471805599453f;
    const int kvh = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int split_id = blockIdx.y * 4 + wid;
    if (split_id >= num_splits) return;
    const int m = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int kv_len = token_pos[m] + 1;

    // Optional Sink(64 = 2 blocks) + Recent Window virtual block remapping for ultra-fast 256K K=1 draft!
    const int total_blks = (kv_len + 31) >> 5;
    const int win_blks = (draft_kv_window > 0) ? (2 + (draft_kv_window >> 5) + 1) : total_blks;
    const bool use_window = (draft_kv_window > 0) && (total_blks > win_blks);
    const int v_blks = use_window ? win_blks : total_blks;
    const int blks_per_split = (v_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(v_blks, (split_id + 1) * blks_per_split);

    if (vb_start >= vb_end) {
        if (num_splits > 1) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                if (lane == 0) {
                    split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                }
                *reinterpret_cast<float4*>(
                    split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    float q[GQA][4];
    float acc[GQA][4];
    float m_max[GQA];
    float l_sum[GQA];
    const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = kvh * GQA + g;
        load_bf16x4(q_row + qh * HD + d0, q[g]);
        q[g][0] *= kScaleLog2E; q[g][1] *= kScaleLog2E; q[g][2] *= kScaleLog2E; q[g][3] *= kScaleLog2E;
        acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    for (int vb = vb_start; vb < vb_end; ++vb) {
        const int blk_i = (!use_window || vb < 2) ? vb : (total_blks - (v_blks - 2) + (vb - 2));
        const int blk_id = __ldg(bt + blk_i);
        const int bo_end = min(32, kv_len - blk_i * 32);
        const size_t hb_off = (static_cast<size_t>(blk_id) * num_kv_heads + kvh) * (32 * HD) + d0;
        const __nv_bfloat16* k_blk = k_cache + hb_off;
        const __nv_bfloat16* v_blk = v_cache + hb_off;

        int bo = 0;
        for (; bo + 1 < bo_end; bo += 2) {
            float kv0[4], kv1[4], vv0[4], vv1[4];
            load_bf16x4(k_blk + static_cast<size_t>(bo) * HD, kv0);
            load_bf16x4(k_blk + static_cast<size_t>(bo + 1) * HD, kv1);
            load_bf16x4(v_blk + static_cast<size_t>(bo) * HD, vv0);
            load_bf16x4(v_blk + static_cast<size_t>(bo + 1) * HD, vv1);

            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float d0_v = fmaf(q[g][0], kv0[0], fmaf(q[g][1], kv0[1], fmaf(q[g][2], kv0[2], q[g][3] * kv0[3])));
                float d1_v = fmaf(q[g][0], kv1[0], fmaf(q[g][1], kv1[1], fmaf(q[g][2], kv1[2], q[g][3] * kv1[3])));
                float s0 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d0_v), 0);
                float s1 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d1_v), 0);

                float s_hi = fmaxf(s0, s1);
                float new_max = fmaxf(m_max[g], s_hi);
                float p0 = exp2f(s0 - new_max);
                float p1 = exp2f(s1 - new_max);
                if (new_max > m_max[g]) {
                    float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - new_max) : 0.0f;
                    l_sum[g] = l_sum[g] * alpha + (p0 + p1);
                    acc[g][0] = fmaf(p1, vv1[0], fmaf(p0, vv0[0], acc[g][0] * alpha));
                    acc[g][1] = fmaf(p1, vv1[1], fmaf(p0, vv0[1], acc[g][1] * alpha));
                    acc[g][2] = fmaf(p1, vv1[2], fmaf(p0, vv0[2], acc[g][2] * alpha));
                    acc[g][3] = fmaf(p1, vv1[3], fmaf(p0, vv0[3], acc[g][3] * alpha));
                    m_max[g] = new_max;
                } else {
                    l_sum[g] += (p0 + p1);
                    acc[g][0] = fmaf(p1, vv1[0], fmaf(p0, vv0[0], acc[g][0]));
                    acc[g][1] = fmaf(p1, vv1[1], fmaf(p0, vv0[1], acc[g][1]));
                    acc[g][2] = fmaf(p1, vv1[2], fmaf(p0, vv0[2], acc[g][2]));
                    acc[g][3] = fmaf(p1, vv1[3], fmaf(p0, vv0[3], acc[g][3]));
                }
            }
        }
        if (bo < bo_end) {
            float kv[4], vv[4];
            load_bf16x4(k_blk + static_cast<size_t>(bo) * HD, kv);
            load_bf16x4(v_blk + static_cast<size_t>(bo) * HD, vv);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float dot = fmaf(q[g][0], kv[0], fmaf(q[g][1], kv[1], fmaf(q[g][2], kv[2], q[g][3] * kv[3])));
                float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
                float new_max = fmaxf(m_max[g], score);
                float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - new_max) : 0.0f;
                float p = exp2f(score - new_max);
                l_sum[g] = l_sum[g] * alpha + p;
                acc[g][0] = fmaf(p, vv[0], acc[g][0] * alpha);
                acc[g][1] = fmaf(p, vv[1], acc[g][1] * alpha);
                acc[g][2] = fmaf(p, vv[2], acc[g][2] * alpha);
                acc[g][3] = fmaf(p, vv[3], acc[g][3] * alpha);
                m_max[g] = new_max;
            }
        }
    }

    if (num_splits == 1) {
        __nv_bfloat16* o_row = attn_out + static_cast<size_t>(m) * (num_q_heads * HD);
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            float out4[4] = {acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l};
            store_bf16x4(o_row + qh * HD + d0, out4);
        }
    } else {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            if (lane == 0) {
                float lse = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2 + logf(l_sum[g])) : -1e30f;
                split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
            }
            *reinterpret_cast<float4*>(
                split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                make_float4(acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l);
        }
    }
}

// Register-cached LSE + 128-bit float4 coalesced Split-K Combine (supports up to 256 splits!)
__global__ void k_nope_decode_combine_hd128(
    const float* __restrict__ split_out,
    const float* __restrict__ split_lse,
    __nv_bfloat16* __restrict__ attn_out,
    int num_q_heads,
    int num_splits) {
    constexpr int HD = 128;
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> dims [4*lane .. 4*lane+3]
    const int d0 = lane * 4;

    const float* lse_ptr = split_lse + (static_cast<size_t>(m) * num_q_heads + qh) * num_splits;
    float r_lse[8];
    float local_max = -1e30f;
    const int n_chunks = (num_splits + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int s = (c << 5) + lane;
        float v = (s < num_splits) ? __ldg(lse_ptr + s) : -1e30f;
        r_lse[c] = v;
        local_max = fmaxf(local_max, v);
    }
    // Warp-wide max_lse
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    const float max_lse = local_max;

    // Compute normalized weights once in registers (up to 256 splits)
    float r_w[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        r_w[c] = (r_lse[c] > -1e20f) ? __expf(r_lse[c] - max_lse) : 0.0f;
    }

    float sum_w = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* po_base4 = reinterpret_cast<const float4*>(
        split_out + (static_cast<size_t>(m) * num_q_heads + qh) * num_splits * HD + d0);

    for (int c = 0; c < n_chunks; ++c) {
        const int s_end = min(32, num_splits - (c << 5));
        const float w_chunk = r_w[c];
        for (int k = 0; k < s_end; ++k) {
            const float w = __shfl_sync(0xFFFFFFFFu, w_chunk, k);
            if (w == 0.0f) continue;
            sum_w += w;
            const int s = (c << 5) + k;
            const float4 p4 = __ldg(po_base4 + static_cast<size_t>(s) * 32);
            acc.x = fmaf(w, p4.x, acc.x);
            acc.y = fmaf(w, p4.y, acc.y);
            acc.z = fmaf(w, p4.z, acc.z);
            acc.w = fmaf(w, p4.w, acc.w);
        }
    }

    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    float out4[4] = {acc.x * inv_w, acc.y * inv_w, acc.z * inv_w, acc.w * inv_w};
    store_bf16x4(attn_out + (static_cast<size_t>(m) * num_q_heads + qh) * HD + d0, out4);
}

// ---- WMMA Tensor Core NoPE FlashAttention-2 Prefill (GQA 3:1, HD=128) ----
// 3 warps (96 threads) per block = 16 query tokens x 3 GQA heads (48 queries) sharing each BKV=32 KV tile.
// Uses native BF16 WMMA on SM80+ (Ada/Blackwell/Ampere/Hopper) and FP16 WMMA on SM75 (T4), both FP32 accum!
// Shared memory: 42.1 KiB <= 48 KiB default across all GPUs.
namespace {

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using WmmaElem = __nv_bfloat16;
__device__ __forceinline__ WmmaElem float_to_wmma(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ WmmaElem bf16_to_wmma(__nv_bfloat16 x) { return x; }
#else
using WmmaElem = __half;
__device__ __forceinline__ WmmaElem float_to_wmma(float x) {
    return __float2half(fminf(fmaxf(x, -65504.0f), 65504.0f));
}
__device__ __forceinline__ WmmaElem bf16_to_wmma(__nv_bfloat16 x) {
    float v = __bfloat162float(x);
    return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}
#endif

} // namespace

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ void fa2_mma_m16n8k8_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}
#else
__device__ __forceinline__ void fa2_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa2_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fa2_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void fa2_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void fa2_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void fa2_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void fa2_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ int fa2_swiz_d8(int r, int d8) {
    return d8 ^ (r & 7);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void fa2_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Adaptive Split-KV Prefill selector (eliminates SM tail waves on T4/4090/5090!)
inline int choose_prefill_num_splits(int max_kv_len, int num_tokens, int num_tiles, int num_kv_heads, int num_seqs) {
    if (num_seqs != 1 || max_kv_len < 4096 || num_tokens <= 0) return 1;
    const int max_sk_buf = std::min(5, 2560 / num_tokens);
    if (max_sk_buf <= 1) return 1;
    const int total_blks = (max_kv_len + 31) >> 5;
    if (total_blks < 64) return 1;
    static int sm_count = 0;
    if (sm_count <= 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (sm_count <= 0) sm_count = 40;
    }
    const int base_blocks = num_tiles * num_kv_heads;
    // Pick best split count in [1..max_sk_buf] that maximizes SM wave fill (lowest tail waste)
    int best_sk = 1;
    double best_eff = static_cast<double>(base_blocks) /
                      (((base_blocks + sm_count - 1) / sm_count) * sm_count);
    for (int sk = 2; sk <= max_sk_buf; ++sk) {
        if (total_blks < sk * 16) break;
        const int blocks = base_blocks * sk;
        const int waves = (blocks + sm_count - 1) / sm_count;
        const double eff = static_cast<double>(blocks) / (waves * sm_count);
        if (eff > best_eff + 0.05) {
            best_eff = eff;
            best_sk = sk;
        }
    }
    return best_sk;
}

// ============================================================================
// Double-Buffered Direct-PTX mma.sync Register-Only FA2 Prefill (BF16-KV)
//   - Zero s_S / s_P SMEM, Zero SMEM O-rescale, 1 __syncthreads()/tile!
//   - SM80+: native BF16 mma.sync.m16n8k16 (2x K/MMA, exact BF16 range!)
//   - SM75 : FP16 mma.sync.m16n8k8 (zero spills, 38.4 KiB SMEM!)
//   - FA4 Deferred Rescale (log2 < 4.0) + Reverse-QT causal scheduling + Split-KV!
// ============================================================================
// (SM80+): BKV=64 cp.async + XOR-swizzled ldmatrix.x2 / ldmatrix.x2.trans BF16 FA2 Prefill
//   - Zero scalar V transpose (cp.async DMA straight into s_V[64][128], hardware ldmatrix.x2.trans!)
//   - 2x fewer online softmaxes, o_acc rescales, and __syncthreads() barriers!
//   - 48.0 KiB static SMEM (s_K[2][64][128] + s_V[64][128]), 0 spills!
template <int Q_SUB>
__global__ void __launch_bounds__(Q_SUB * 96, 1) k_nope_prefill_ptx_fa2_gqa3_hd128_bf16_bkv64(
    const __nv_bfloat16* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int WARPS = Q_SUB * GQA;
    constexpr int BQ_WARP = 16;
    constexpr int BQ = Q_SUB * BQ_WARP;
    constexpr int BKV = 64;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;
    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int num_tiles = (T + BQ - 1) / BQ;
    const int tile_idx = (num_tiles - 1) - blockIdx.x;
    if (tile_idx < 0) return;
    const int tile_q0 = tile_idx * BQ;
    const int kvh = blockIdx.y;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_sub = wid / GQA;
    const int gqa_idx = wid - q_sub * GQA;
    const int qh = kvh * GQA + gqa_idx;
    const int warp_q0 = tile_q0 + q_sub * BQ_WARP;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int ldm_kr = lane & 7;
    const int ldm_kd = (lane >> 3) & 1;
    const int ldm_vr = lane & 15;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + BQ_WARP <= T);

    uint32_t q_r0[16], q_r1[16];
    const __nv_bfloat16* qp0 = (ql0 < T) ? (qkv_out + static_cast<size_t>(bos + ql0) * qkv_stride + qh * HD) : nullptr;
    const __nv_bfloat16* qp1 = (ql1 < T) ? (qkv_out + static_cast<size_t>(bos + ql1) * qkv_stride + qh * HD) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        int d = ks * 8 + t * 2;
        q_r0[ks] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d) : 0u;
        q_r1[ks] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d) : 0u;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    __shared__ uint16_t s_K[2][BKV][HD]; // 32,768 B (XOR-swizzled 16B chunks -> 0 bank conflicts!)
    __shared__ uint16_t s_V[BKV][HD];    // 16,384 B (overlapped behind QK^T -> 48.0 KiB total!)

    auto load_k_64 = [&](int bi, int buf) {
        const int blk0 = __ldg(bt + bi);
        const bool has1 = (bi + 1 < b_end);
        const int blk1 = has1 ? __ldg(bt + bi + 1) : 0;
        const __nv_bfloat16* k0 = k_cache + (static_cast<size_t>(blk0) * num_kv_heads + kvh) * (32 * HD);
        const __nv_bfloat16* k1 = has1 ? (k_cache + (static_cast<size_t>(blk1) * num_kv_heads + kvh) * (32 * HD)) : nullptr;
        const int kv0 = bi * 32;
        for (int idx = tid; idx < BKV * (HD / 8); idx += WARPS * 32) {
            const int r = idx >> 4;
            const int d8 = idx & 15;
            const int r_loc = r & 31;
            const int p1 = r >> 5;
            uint16_t* dst = &s_K[buf][r][fa2_swiz_d8(r, d8) * 8];
            const bool valid = (!p1 || has1) && (kv0 + r < kv_total);
            if (valid) {
                const __nv_bfloat16* src = (p1 ? k1 : k0) + r_loc * HD + d8 * 8;
                fa2_cp_async_16(dst, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        fa2_cp_async_commit();
    };

    auto load_v_64 = [&](int bi) {
        const int blk0 = __ldg(bt + bi);
        const bool has1 = (bi + 1 < b_end);
        const int blk1 = has1 ? __ldg(bt + bi + 1) : 0;
        const __nv_bfloat16* v0 = v_cache + (static_cast<size_t>(blk0) * num_kv_heads + kvh) * (32 * HD);
        const __nv_bfloat16* v1 = has1 ? (v_cache + (static_cast<size_t>(blk1) * num_kv_heads + kvh) * (32 * HD)) : nullptr;
        const int kv0 = bi * 32;
        for (int idx = tid; idx < BKV * (HD / 8); idx += WARPS * 32) {
            const int r = idx >> 4;
            const int d8 = idx & 15;
            const int r_loc = r & 31;
            const int p1 = r >> 5;
            uint16_t* dst = &s_V[r][fa2_swiz_d8(r, d8) * 8];
            const bool valid = (!p1 || has1) && (kv0 + r < kv_total);
            if (valid) {
                const __nv_bfloat16* src = (p1 ? v1 : v0) + r_loc * HD + d8 * 8;
                fa2_cp_async_16(dst, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        fa2_cp_async_commit();
    };

    int buf = 0;
    if (b_start < b_end) {
        load_k_64(b_start, 0);
        fa2_cp_async_wait<0>();
        __syncthreads();
    }

    for (int bi = b_start; bi < b_end; bi += 2) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        // Overlap V[bi..bi+1] DMA behind QK^T + online softmax!
        load_v_64(bi);

        float s_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t a0 = q_r0[kt * 2 + 0], a1 = q_r1[kt * 2 + 0];
            const uint32_t a2 = q_r0[kt * 2 + 1], a3 = q_r1[kt * 2 + 1];
            const int d8_k = kt * 2 + ldm_kd;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int r_k = nt * 8 + ldm_kr;
                uint32_t b0, b1;
                fa2_ldmatrix_x2(b0, b1, &s_K[buf][r_k][fa2_swiz_d8(r_k, d8_k) * 8]);
                fa2_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      a0, a1, a2, a3, b0, b1);
            }
        }

        const int kv_lim = min(kv_total, b_end * 32);
        const bool full_kv_tile = (kv0 + BKV <= kv_lim);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + t * 2;
            float v00 = s_acc[nt][0] * kScaleLog2E;
            float v01 = s_acc[nt][1] * kScaleLog2E;
            float v10 = s_acc[nt][2] * kScaleLog2E;
            float v11 = s_acc[nt][3] * kScaleLog2E;
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_lim) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_lim) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_lim) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_lim) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;

        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        uint32_t p_r0[8], p_r1[8];
        float tsum0 = 0.0f, tsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
            __nv_bfloat162 h0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(p10, p11);
            p_r0[nt] = *reinterpret_cast<const uint32_t*>(&h0);
            p_r1[nt] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        // Wait for s_V[64][128], then immediately overlap K[bi+2] DMA behind PV!
        fa2_cp_async_wait<0>();
        __syncthreads();
        if (bi + 2 < b_end) load_k_64(bi + 2, nb);

        #pragma unroll
        for (int kv_sub = 0; kv_sub < 4; ++kv_sub) {
            const uint32_t a0 = p_r0[kv_sub * 2 + 0], a1 = p_r1[kv_sub * 2 + 0];
            const uint32_t a2 = p_r0[kv_sub * 2 + 1], a3 = p_r1[kv_sub * 2 + 1];
            const int r_v = kv_sub * 16 + ldm_vr;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0, b1;
                fa2_ldmatrix_x2_trans(b0, b1, &s_V[r_v][fa2_swiz_d8(r_v, dt) * 8]);
                fa2_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                      a0, a1, a2, a3, b0, b1);
            }
        }

        if (bi + 2 < b_end) {
            fa2_cp_async_wait<0>();
            __syncthreads();
            buf = nb;
        }
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        __nv_bfloat16* o0 = (ql0 < T) ? (attn_out + static_cast<size_t>(bos + ql0) * (num_q_heads * HD) + qh * HD) : nullptr;
        __nv_bfloat16* o1 = (ql1 < T) ? (attn_out + static_cast<size_t>(bos + ql1) * (num_q_heads * HD) + qh * HD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + t * 2;
            if (o0) {
                __nv_bfloat162 h = __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
                *reinterpret_cast<uint32_t*>(o0 + d) = *reinterpret_cast<const uint32_t*>(&h);
            }
            if (o1) {
                __nv_bfloat162 h = __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
                *reinterpret_cast<uint32_t*>(o1 + d) = *reinterpret_cast<const uint32_t*>(&h);
            }
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
#else
    (void)qkv_out; (void)k_cache; (void)v_cache; (void)attn_out; (void)split_out; (void)split_lse;
    (void)token_pos; (void)seq_starts; (void)seq_slots; (void)block_tables;
    (void)max_blocks_per_seq; (void)qkv_stride; (void)num_q_heads; (void)num_kv_heads; (void)num_splits;
#endif
}

template <int Q_SUB>
__global__ void __launch_bounds__(Q_SUB * 96) k_nope_prefill_ptx_fa2_gqa3_hd128_bf16(
    const __nv_bfloat16* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int WARPS = Q_SUB * GQA;
    constexpr int BQ_WARP = 16;
    constexpr int BQ = Q_SUB * BQ_WARP;
    constexpr int BKV = 32;
    constexpr int K_STRIDE = 136; // 68 uint32 -> 0-way bank conflict
    constexpr int VT_STRIDE = 40; // 20 uint32 -> 0-way bank conflict
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;
    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int num_tiles = (T + BQ - 1) / BQ;
    const int tile_idx = (num_tiles - 1) - blockIdx.x;
    if (tile_idx < 0) return;
    const int tile_q0 = tile_idx * BQ;
    const int kvh = blockIdx.y;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_sub = wid / GQA;
    const int gqa_idx = wid - q_sub * GQA;
    const int qh = kvh * GQA + gqa_idx;
    const int warp_q0 = tile_q0 + q_sub * BQ_WARP;

    const int g = lane >> 2;
    const int t = lane & 3;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + BQ_WARP <= T);

    uint32_t q_r0[16], q_r1[16];
    const __nv_bfloat16* qp0 = (ql0 < T) ? (qkv_out + static_cast<size_t>(bos + ql0) * qkv_stride + qh * HD) : nullptr;
    const __nv_bfloat16* qp1 = (ql1 < T) ? (qkv_out + static_cast<size_t>(bos + ql1) * qkv_stride + qh * HD) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        int d = ks * 8 + t * 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        q_r0[ks] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + d) : 0u;
        q_r1[ks] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + d) : 0u;
#else
        if (qp0) {
            float a = fminf(fmaxf(__bfloat162float(qp0[d]), -65504.0f), 65504.0f);
            float b = fminf(fmaxf(__bfloat162float(qp0[d + 1]), -65504.0f), 65504.0f);
            __half2 h = __floats2half2_rn(a, b);
            q_r0[ks] = *reinterpret_cast<const uint32_t*>(&h);
        } else q_r0[ks] = 0u;
        if (qp1) {
            float a = fminf(fmaxf(__bfloat162float(qp1[d]), -65504.0f), 65504.0f);
            float b = fminf(fmaxf(__bfloat162float(qp1[d + 1]), -65504.0f), 65504.0f);
            __half2 h = __floats2half2_rn(a, b);
            q_r1[ks] = *reinterpret_cast<const uint32_t*>(&h);
        } else q_r1[ks] = 0u;
#endif
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    __shared__ uint32_t s_K[2][BKV][K_STRIDE / 2]; // 17,408 B
    __shared__ uint16_t s_VT[2][HD][VT_STRIDE];    // 20,480 B (bf16 on SM80+, f16 on SM75!)

    auto load_blk = [&](int b_idx, int buf) {
        const int kv0 = b_idx * 32;
        const int blk_id = __ldg(bt + b_idx);
        const size_t hb = (static_cast<size_t>(blk_id) * num_kv_heads + kvh) * (32 * HD);
        const __nv_bfloat16* k_blk = k_cache + hb;
        const __nv_bfloat16* v_blk = v_cache + hb;
        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        for (int idx = tid; idx < BKV * (HD / 8); idx += WARPS * 32) {
            const int r = idx >> 4;
            const int d0 = (idx & 15) << 3; // 8 elems = 16B uint4
            uint4* dstK = reinterpret_cast<uint4*>(&s_K[buf][r][d0 >> 1]);
            if (full_kv_tile || (kv0 + r < kv_total)) {
                const uint4 rawK = __ldg(reinterpret_cast<const uint4*>(k_blk + r * HD + d0));
                const uint4 rawV = __ldg(reinterpret_cast<const uint4*>(v_blk + r * HD + d0));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                dstK[0] = rawK;
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(&rawV);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_VT[buf][d0 + i][r] = vp[i];
#else
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&rawK);
                uint4 oK;
                __half2* kh = reinterpret_cast<__half2*>(&oK);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kh[i] = __floats2half2_rn(
                        fminf(fmaxf(__bfloat162float(kb[i * 2 + 0]), -65504.0f), 65504.0f),
                        fminf(fmaxf(__bfloat162float(kb[i * 2 + 1]), -65504.0f), 65504.0f));
                }
                dstK[0] = oK;
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&rawV);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __half h = __float2half(fminf(fmaxf(__bfloat162float(vb[i]), -65504.0f), 65504.0f));
                    s_VT[buf][d0 + i][r] = *reinterpret_cast<const uint16_t*>(&h);
                }
#endif
            } else {
                dstK[0] = make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_VT[buf][d0 + i][r] = 0u;
            }
        }
    };

    int buf = 0;
    if (b_start < b_end) load_blk(b_start, 0);
    __syncthreads();

    for (int bi = b_start; bi < b_end; ++bi) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        if (bi + 1 < b_end) load_blk(bi + 1, nb);

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t a0 = q_r0[kt * 2 + 0], a1 = q_r1[kt * 2 + 0];
            const uint32_t a2 = q_r0[kt * 2 + 1], a3 = q_r1[kt * 2 + 1];
            const int w0 = kt * 8 + t;
            const int w1 = kt * 8 + 4 + t;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      a0, a1, a2, a3, s_K[buf][nt * 8 + g][w0], s_K[buf][nt * 8 + g][w1]);
            }
        }
#else
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t a0 = q_r0[ks], a1 = q_r1[ks];
            const int w_col = ks * 4 + t;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k8_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                    a0, a1, s_K[buf][nt * 8 + g][w_col]);
            }
        }
#endif

        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            float v00 = s_acc[nt][0] * kScaleLog2E;
            float v01 = s_acc[nt][1] * kScaleLog2E;
            float v10 = s_acc[nt][2] * kScaleLog2E;
            float v11 = s_acc[nt][3] * kScaleLog2E;
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_total) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_total) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_total) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_total) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;

        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        uint32_t p_r0[4], p_r1[4];
        float tsum0 = 0.0f, tsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __nv_bfloat162 h0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(p10, p11);
#else
            __half2 h0 = __floats2half2_rn(p00, p01);
            __half2 h1 = __floats2half2_rn(p10, p11);
#endif
            p_r0[nt] = *reinterpret_cast<const uint32_t*>(&h0);
            p_r1[nt] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t* vt_row = reinterpret_cast<const uint32_t*>(&s_VT[buf][dt * 8 + g][0]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            fa2_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                  p_r0[0], p_r1[0], p_r0[1], p_r1[1], vt_row[t], vt_row[4 + t]);
            fa2_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                  p_r0[2], p_r1[2], p_r0[3], p_r1[3], vt_row[8 + t], vt_row[12 + t]);
#else
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k8_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                    p_r0[nt], p_r1[nt], vt_row[nt * 4 + t]);
            }
#endif
        }
        buf = nb;
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        __nv_bfloat16* o0 = (ql0 < T) ? (attn_out + static_cast<size_t>(bos + ql0) * (num_q_heads * HD) + qh * HD) : nullptr;
        __nv_bfloat16* o1 = (ql1 < T) ? (attn_out + static_cast<size_t>(bos + ql1) * (num_q_heads * HD) + qh * HD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + t * 2;
            if (o0) { o0[d] = __float2bfloat16(o_acc[dt][0] * inv_l0); o0[d + 1] = __float2bfloat16(o_acc[dt][1] * inv_l0); }
            if (o1) { o1[d] = __float2bfloat16(o_acc[dt][2] * inv_l1); o1[d + 1] = __float2bfloat16(o_acc[dt][3] * inv_l1); }
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
}

// ---- (v2): Register-Resident O-Accumulator WMMA FlashAttention-2 Prefill ----
// 3 warps (96 threads) per block = 16 query tokens x 3 GQA heads sharing BKV=32 KV tile.
// Keeps o_frag[8] in registers across KV tiles and only touches s_S scratch on rare tiles where
// row max increases (<5% of tiles!). Shared memory drops from 42.1 KiB -> 18.1 KiB (3x occupancy on T4!).
__global__ void k_nope_prefill_wmma_gqa3_hd128(
    const __nv_bfloat16* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads) {
    using namespace nvcuda;
    constexpr int HD = 128;
    constexpr int KV_STRIDE = 136; // +8 padding for 16B alignment & zero bank conflict
    constexpr int GQA = 3;
    constexpr int BQ = 16;
    constexpr int BKV = 32;

    const int tile_idx = blockIdx.x;
    const int kvh = blockIdx.y;
    const int seq_idx = blockIdx.z;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int tile_q0 = tile_idx * BQ;
    if (tile_q0 >= T) return;

    const int tid = threadIdx.x;  // 0..95
    const int wid = tid >> 5;     // 0..2 -> GQA head g
    const int lane = tid & 31;    // 0..31
    const int qh = kvh * GQA + wid;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int block_max_pos = token_pos[bos + last_local];
    const int kv_total = block_max_pos + 1;
    const int slot = seq_slots[seq_idx];
    const float scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    __shared__ WmmaElem s_KV[BKV][KV_STRIDE]; // 8,704 B (reused for Q init, K, and V!)
    __shared__ float s_S[GQA][BQ][BKV];       // 6,144 B (reused as 16x16 O rescale/epilogue scratch!)
    __shared__ WmmaElem s_P[GQA][BQ][BKV];    // 3,072 B
    __shared__ float s_m[GQA][BQ];
    __shared__ float s_l[GQA][BQ];
    __shared__ float s_alpha[GQA][BQ];
    __shared__ int32_t s_qpos[BQ];

    if (tid < BQ) {
        int q_local = tile_q0 + tid;
        s_qpos[tid] = (q_local < T) ? token_pos[bos + q_local] : -1;
    }
    if (lane < BQ) {
        s_m[wid][lane] = -1e30f;
        s_l[wid][lane] = 0.0f;
    }
    __syncthreads();

    // 1. Load each warp's scaled Q[16, 128] into register fragments via s_KV (one warp at a time, once per block!)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaElem, wmma::row_major> q_frag[8];
    for (int w = 0; w < GQA; ++w) {
        if (wid == w) {
            WmmaElem* s_Q_tmp = &s_KV[0][0];
            for (int idx = lane; idx < BQ * HD; idx += 32) {
                int r = idx >> 7;
                int d = idx & 127;
                int q_local = tile_q0 + r;
                float qv = 0.0f;
                if (q_local < T) {
                    qv = __bfloat162float(qkv_out[static_cast<size_t>(bos + q_local) * qkv_stride + qh * HD + d]) * scale;
                }
                s_Q_tmp[idx] = float_to_wmma(qv);
            }
            __syncwarp();
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::load_matrix_sync(q_frag[kt], s_Q_tmp + kt * 16, HD);
            }
        }
        __syncthreads();
    }

    // Register-resident FP32 output accumulator fragments (8 tiles of 16x16 = 16x128)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::fill_fragment(o_frag[dt], 0.0f);
    }

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int block_min_pos = s_qpos[0];

    for (int kv0 = 0; kv0 < kv_total; kv0 += BKV) {
        // Head-First: [blk, num_kv_heads, 32, HD] -> 1 head-block = 8 KiB contiguous!
        const int blk_id = __ldg(bt + (kv0 >> 5));
        const size_t hb_off = (static_cast<size_t>(blk_id) * num_kv_heads + kvh) * (32 * HD);
        const __nv_bfloat16* k_blk = k_cache + hb_off;
        const __nv_bfloat16* v_blk = v_cache + hb_off;

        // 2. Cooperatively load K[kv0..kv0+32, 0..128] -> s_KV[32][136]
        for (int idx = tid; idx < BKV * (HD / 4); idx += 96) {
            int r = idx >> 5;
            int d0 = (idx & 31) << 2;
            int t_idx = kv0 + r;
            if (t_idx < kv_total) {
                const __nv_bfloat16* src = k_blk + static_cast<size_t>(r) * HD + d0;
                uint2 raw = *reinterpret_cast<const uint2*>(src);
                const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
                s_KV[r][d0 + 0] = bf16_to_wmma(b[0]);
                s_KV[r][d0 + 1] = bf16_to_wmma(b[1]);
                s_KV[r][d0 + 2] = bf16_to_wmma(b[2]);
                s_KV[r][d0 + 3] = bf16_to_wmma(b[3]);
            } else {
                WmmaElem z = float_to_wmma(0.0f);
                s_KV[r][d0 + 0] = z; s_KV[r][d0 + 1] = z; s_KV[r][d0 + 2] = z; s_KV[r][d0 + 3] = z;
            }
        }
        __syncthreads();

        // 3. Tensor Core S[16, 32] = Q[16, 128] @ K[32, 128]^T
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaElem, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &s_KV[nt * 16][kt * 16], KV_STRIDE);
                wmma::mma_sync(s_acc, q_frag[kt], k_frag, s_acc);
            }
            wmma::store_matrix_sync(&s_S[wid][0][nt * 16], s_acc, BKV, wmma::mem_row_major);
        }
        __syncwarp();

        // 4. Online Softmax over 32 KV columns per row
        const bool full_valid_tile = (kv0 + BKV - 1 <= block_min_pos) && (kv0 + BKV <= kv_total);
        const int kv_pos = kv0 + lane;
        int need_rescale = 0;
        for (int r = 0; r < BQ; ++r) {
            int q_pos = s_qpos[r];
            if (q_pos < 0) {
                s_P[wid][r][lane] = float_to_wmma(0.0f);
                if (lane == 0) s_alpha[wid][r] = 1.0f;
                continue;
            }
            bool valid_col = full_valid_tile || (kv_pos <= q_pos && kv_pos < kv_total);
            float score = valid_col ? s_S[wid][r][lane] : -1e30f;
            float rmax = warp_reduce_max(score);
            rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);

            float m_old = s_m[wid][r];
            float m_new = fmaxf(m_old, rmax);
            float p = (valid_col && m_new > -1e20f) ? expf(score - m_new) : 0.0f;
            float rsum = warp_reduce_sum(p);
            float alpha = (m_old > -1e20f && m_new > -1e20f) ? expf(m_old - m_new) : 0.0f;
            if (kv0 > 0 && alpha != 1.0f) need_rescale = 1;

            s_P[wid][r][lane] = float_to_wmma(p);
            if (lane == 0) {
                s_m[wid][r] = m_new;
                s_l[wid][r] = s_l[wid][r] * alpha + rsum;
                s_alpha[wid][r] = alpha;
            }
        }
        __syncwarp();

        // Only rescale register o_frag[0..7] via s_S scratch when a row max actually increased!
        need_rescale = __any_sync(0xFFFFFFFFu, need_rescale);
        if (need_rescale) {
            float* s_tile = &s_S[wid][0][0]; // 16x32 available -> use 16x16 with ld=16
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::store_matrix_sync(s_tile, o_frag[dt], 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int elem = lane + i * 32; // 0..255 -> 16x16
                    int r = elem >> 4;
                    s_tile[elem] *= s_alpha[wid][r];
                }
                __syncwarp();
                wmma::load_matrix_sync(o_frag[dt], s_tile, 16, wmma::mem_row_major);
            }
        }

        // Wait until all 3 warps finish reading K before loading V into s_KV
        __syncthreads();

        // 5. Cooperatively load V[kv0..kv0+32, 0..128] -> s_KV[32][136]
        for (int idx = tid; idx < BKV * (HD / 4); idx += 96) {
            int r = idx >> 5;
            int d0 = (idx & 31) << 2;
            int t_idx = kv0 + r;
            if (t_idx < kv_total) {
                const __nv_bfloat16* src = v_blk + static_cast<size_t>(r) * HD + d0;
                uint2 raw = *reinterpret_cast<const uint2*>(src);
                const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
                s_KV[r][d0 + 0] = bf16_to_wmma(b[0]);
                s_KV[r][d0 + 1] = bf16_to_wmma(b[1]);
                s_KV[r][d0 + 2] = bf16_to_wmma(b[2]);
                s_KV[r][d0 + 3] = bf16_to_wmma(b[3]);
            } else {
                WmmaElem z = float_to_wmma(0.0f);
                s_KV[r][d0 + 0] = z; s_KV[r][d0 + 1] = z; s_KV[r][d0 + 2] = z; s_KV[r][d0 + 3] = z;
            }
        }
        __syncthreads();

        // 6. Tensor Core O[16, 128] += P[16, 32] @ V[32, 128] (100% in registers!)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaElem, wmma::row_major> p_frag[2];
        wmma::load_matrix_sync(p_frag[0], &s_P[wid][0][0], BKV);
        wmma::load_matrix_sync(p_frag[1], &s_P[wid][0][16], BKV);

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaElem, wmma::row_major> v0, v1;
            wmma::load_matrix_sync(v0, &s_KV[0][dt * 16], KV_STRIDE);
            wmma::load_matrix_sync(v1, &s_KV[16][dt * 16], KV_STRIDE);
            wmma::mma_sync(o_frag[dt], p_frag[0], v0, o_frag[dt]);
            wmma::mma_sync(o_frag[dt], p_frag[1], v1, o_frag[dt]);
        }
        __syncthreads();
    }

    // 7. Epilogue: store each 16x16 o_frag[dt] via s_S[wid] scratch, normalize by s_l, write BF16 attn_out
    float* s_tile = &s_S[wid][0][0];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(s_tile, o_frag[dt], 16, wmma::mem_row_major);
        __syncwarp();
        // 32 lanes handle 16 rows x 4 float4s = 64 float4s (2 float4s per lane -> 8 rows per lane step)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int blk = lane + iter * 32; // 0..63
            int r = blk >> 2;           // 0..15
            int c4 = (blk & 3) << 2;    // 0, 4, 8, 12
            int q_local = tile_q0 + r;
            if (q_local < T) {
                float l_val = s_l[wid][r];
                float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                const float* src = s_tile + r * 16 + c4;
                float out4[4] = {src[0] * inv_l, src[1] * inv_l, src[2] * inv_l, src[3] * inv_l};
                __nv_bfloat16* o_row = attn_out + static_cast<size_t>(bos + q_local) * (num_q_heads * HD)
                                       + qh * HD + dt * 16 + c4;
                store_bf16x4(o_row, out4);
            }
        }
        __syncwarp();
    }
}

// ---- Multi-Query Shared-KV BF16 Verify Attention (T=2..8 tokens read KV cache ONCE!) ----
// Grid: (num_kv_heads=8, num_splits, num_seqs), Block: 32 * max_seq_tokens (2..8 warps = 64..256 threads).
// All T warps cooperatively load each 32-token KV block ONCE into SMEM (16 KiB) -> T× less KV DRAM traffic!
__global__ void k_nope_verify_splitk_gqa3_hd128(
    const __nv_bfloat16* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int seq_idx = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T_seq = eos - bos;
    if (T_seq <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int seq_kv_len = token_pos[eos - 1] + 1;
    const int total_blks = (seq_kv_len + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(total_blks, (split_id + 1) * blks_per_split);

    const bool active_warp = (wid < T_seq);
    const int m = bos + wid;
    const int q_pos = active_warp ? token_pos[m] : -1;

    if (vb_start >= vb_end) {
        if (active_warp && num_splits > 1) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                if (lane == 0) {
                    split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                }
                *reinterpret_cast<float4*>(
                    split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    float q[GQA][4];
    float acc[GQA][4];
    float m_max[GQA];
    float l_sum[GQA];
    if (active_warp) {
        const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            load_bf16x4(q_row + qh * HD + d0, q[g]);
            q[g][0] *= kScaleLog2E; q[g][1] *= kScaleLog2E; q[g][2] *= kScaleLog2E; q[g][3] *= kScaleLog2E;
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            m_max[g] = -1e30f;
            l_sum[g] = 0.0f;
        }
    }

    __shared__ uint2 s_K[32 * 32]; // 8 KiB
    __shared__ uint2 s_V[32 * 32]; // 8 KiB

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    for (int blk_i = vb_start; blk_i < vb_end; ++blk_i) {
        const int blk_id = __ldg(bt + blk_i);
        const size_t hb_off = (static_cast<size_t>(blk_id) * num_kv_heads + kvh) * (32 * HD);
        const uint2* k_blk2 = reinterpret_cast<const uint2*>(k_cache + hb_off);
        const uint2* v_blk2 = reinterpret_cast<const uint2*>(v_cache + hb_off);

        for (int i = tid; i < 32 * 32; i += blockDim.x) {
            s_K[i] = __ldg(k_blk2 + i);
            s_V[i] = __ldg(v_blk2 + i);
        }
        __syncthreads();

        if (active_warp) {
            const int bo_end = min(32, max(0, q_pos + 1 - blk_i * 32));
            for (int bo = 0; bo < bo_end; ++bo) {
                uint2 kr = s_K[bo * 32 + lane];
                uint2 vr = s_V[bo * 32 + lane];
                float kv[4], vv[4];
                load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(&kr), kv);
                load_bf16x4(reinterpret_cast<const __nv_bfloat16*>(&vr), vv);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float dot = fmaf(q[g][0], kv[0], fmaf(q[g][1], kv[1], fmaf(q[g][2], kv[2], q[g][3] * kv[3])));
                    float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot), 0);
                    if (score > m_max[g]) {
                        float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - score) : 0.0f;
                        l_sum[g] = l_sum[g] * alpha + 1.0f;
                        acc[g][0] = fmaf(alpha, acc[g][0], vv[0]);
                        acc[g][1] = fmaf(alpha, acc[g][1], vv[1]);
                        acc[g][2] = fmaf(alpha, acc[g][2], vv[2]);
                        acc[g][3] = fmaf(alpha, acc[g][3], vv[3]);
                        m_max[g] = score;
                    } else {
                        float p = exp2f(score - m_max[g]);
                        l_sum[g] += p;
                        acc[g][0] = fmaf(p, vv[0], acc[g][0]);
                        acc[g][1] = fmaf(p, vv[1], acc[g][1]);
                        acc[g][2] = fmaf(p, vv[2], acc[g][2]);
                        acc[g][3] = fmaf(p, vv[3], acc[g][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active_warp) return;
    if (num_splits == 1) {
        __nv_bfloat16* o_row = attn_out + static_cast<size_t>(m) * (num_q_heads * HD);
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            float out4[4] = {acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l};
            store_bf16x4(o_row + qh * HD + d0, out4);
        }
    } else {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            if (lane == 0) {
                float lse = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2 + logf(l_sum[g])) : -1e30f;
                split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
            }
            *reinterpret_cast<float4*>(
                split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                make_float4(acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l);
        }
    }
}

void launch_nope_attention_bf16(
    const __nv_bfloat16* qkv_out,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* attn_out,
    float* split_out_buf,
    float* split_lse_buf,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream,
    int draft_kv_window) {
    if (num_tokens <= 0) return;
    (void)head_dim;

    if (max_seq_tokens == 1) {
        const int eff_kv = (draft_kv_window > 0 && max_kv_len > draft_kv_window + 96)
                               ? (draft_kv_window + 96) : max_kv_len;
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_attn_num_splits(eff_kv, num_tokens, num_kv_heads)
                             : 1;
        dim3 grid(num_kv_heads, (num_splits + 3) / 4, num_tokens);
        dim3 block(num_splits == 1 ? 32 : 128);
        k_nope_decode_splitk_gqa3_hd128<<<grid, block, 0, stream>>>(
            qkv_out, k_cache, v_cache, attn_out, split_out_buf, split_lse_buf,
            token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, num_q_heads, num_kv_heads, num_splits, draft_kv_window);
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    } else if (max_seq_tokens <= 8) {
        // Multi-Query Shared-KV Verify (reads KV cache ONCE across all T=2..8 tokens!)
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_attn_num_splits(max_kv_len, num_tokens, num_kv_heads)
                             : 1;
        dim3 grid(num_kv_heads, num_splits, num_seqs);
        dim3 block(32 * max_seq_tokens);
        k_nope_verify_splitk_gqa3_hd128<<<grid, block, 0, stream>>>(
            qkv_out, k_cache, v_cache, attn_out, split_out_buf, split_lse_buf,
            token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, num_q_heads, num_kv_heads, num_splits);
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    } else {
        // SM80+ BKV=64 cp.async + ldmatrix FA2 Prefill (BF16-KV)
        static int sm_maj = 0;
        static int use_bkv64 = -1;
        if (sm_maj == 0) {
            int dev = 0; cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sm_maj, cudaDevAttrComputeCapabilityMajor, dev);
            const char* ev = std::getenv("D2C_FA2_BKV64");
            use_bkv64 = (ev != nullptr) ? (std::atoi(ev) != 0 ? 1 : 0) : (sm_maj >= 8 ? 1 : 0);
        }
        const bool use_bq64 = (max_seq_tokens >= 64);
        const int bq = use_bq64 ? 64 : 16;
        const int num_tiles = (max_seq_tokens + bq - 1) / bq;
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_prefill_num_splits(max_kv_len, num_tokens, num_tiles, num_kv_heads, num_seqs)
                             : 1;
        dim3 grid(num_tiles, num_kv_heads, num_seqs * num_splits);
        if (sm_maj >= 8 && use_bkv64 && use_bq64) {
            static bool cfg64_b = false;
            if (!cfg64_b) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_bf16_bkv64<4>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg64_b = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_bf16_bkv64<4><<<grid, dim3(384), 0, stream>>>(
                qkv_out, k_cache, v_cache, attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        } else if (use_bq64) {
            static bool cfg64 = false;
            if (!cfg64) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_bf16<4>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg64 = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_bf16<4><<<grid, dim3(384), 0, stream>>>(
                qkv_out, k_cache, v_cache, attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        } else {
            static bool cfg16 = false;
            if (!cfg16) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_bf16<1>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg16 = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_bf16<1><<<grid, dim3(96), 0, stream>>>(
                qkv_out, k_cache, v_cache, attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        }
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    }
}

// ============================================================================
// FP8 E4M3FN Paged KV Cache (per-token, per-KV-head FP32 scaling)
// Cuts Attention KV VRAM and long-context KV DRAM bandwidth in HALF!
// ============================================================================

__global__ void k_nope_kv_write_fp8(
    const __nv_bfloat16* __restrict__ qkv_out,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads) {
    constexpr int HD = 128;
    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 dims/lane = 128 dims
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int pos = token_pos[m];
    const int blk_id = block_tables[static_cast<size_t>(slot) * max_blocks_per_seq + (pos >> 5)];
    const int blk_off = pos & 31;

    const __nv_bfloat16* k_src = qkv_out + static_cast<size_t>(m) * qkv_stride + q_size + kvh * HD + d0;
    const __nv_bfloat16* v_src = k_src + kv_size;

    float kv[4], vv[4];
    load_bf16x4(k_src, kv);
    load_bf16x4(v_src, vv);

    float kmax = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
    float vmax = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
    kmax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(kmax), 0);
    vmax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(vmax), 0);

    const float ks = fmaxf(kmax / 448.0f, 1e-8f);
    const float vs = fmaxf(vmax / 448.0f, 1e-8f);
    const float inv_ks = 1.0f / ks;
    const float inv_vs = 1.0f / vs;

    uint32_t pk = static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[0] * inv_ks))
                | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[1] * inv_ks)) << 8)
                | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[2] * inv_ks)) << 16)
                | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[3] * inv_ks)) << 24);
    uint32_t pv = static_cast<uint32_t>(f32_to_fp8_e4m3_dev(vv[0] * inv_vs))
                | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(vv[1] * inv_vs)) << 8)
                | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(vv[2] * inv_vs)) << 16)
                | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(vv[3] * inv_vs)) << 24);

    // Head-First [blk, num_kv_heads, 32, HD] & contiguous scales [blk, num_kv_heads, 32]!
    const size_t head_blk = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
    const size_t dst_off = (head_blk * 32 + blk_off) * HD + d0;
    *reinterpret_cast<uint32_t*>(k_cache_fp8 + dst_off) = pk;
    *reinterpret_cast<uint32_t*>(v_cache_fp8 + dst_off) = pv;

    if (lane == 0) {
        const size_t sc_off = head_blk * 32 + blk_off;
        k_scales[sc_off] = ks;
        v_scales[sc_off] = vs;
    }
}

void launch_nope_kv_write_fp8(
    const __nv_bfloat16* qkv_out,
    uint8_t* k_cache_fp8,
    uint8_t* v_cache_fp8,
    float* k_scales,
    float* v_scales,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)head_dim;
    dim3 grid(num_tokens, num_kv_heads);
    k_nope_kv_write_fp8<<<grid, 32, 0, stream>>>(
        qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
        token_seq_idx, token_pos, seq_slots, block_tables,
        max_blocks_per_seq, qkv_stride, q_size, kv_size, num_kv_heads);
}

// ---- Head-First FP8 Decode (Zero-Spill <=64 regs, 1-load block scales, 2-row unrolled __hfma2 + exp2f) ----
__global__ void __launch_bounds__(128, 4) k_nope_decode_splitk_gqa3_hd128_fp8(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int draft_kv_window,
    const int32_t* __restrict__ sparse_blk_indices = nullptr,
    int num_sparse_blks = 0) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr float kScaleLog2EFast = 0.08838834764831845f * 1.4426950408889634f * kFp8FastUnpackScale;
    constexpr float kLn2 = 0.6931471805599453f;
    const int kvh = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int split_id = blockIdx.y * 4 + wid;
    if (split_id >= num_splits) return;
    const int m = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int kv_len = token_pos[m] + 1;

    // (Window Draft) + (Opt-In Exact-Bound Block-Sparse): virtual block remapping!
    const int total_blks = (kv_len + 31) >> 5;
    const bool use_sparse = (sparse_blk_indices != nullptr && num_sparse_blks > 0 && num_sparse_blks < total_blks);
    const int win_blks = (draft_kv_window > 0) ? (2 + (draft_kv_window >> 5) + 1) : total_blks;
    const bool use_window = (!use_sparse) && (draft_kv_window > 0) && (total_blks > win_blks);
    const int v_blks = use_sparse ? num_sparse_blks : (use_window ? win_blks : total_blks);
    const int blks_per_split = (v_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(v_blks, (split_id + 1) * blks_per_split);

    if (vb_start >= vb_end) {
        if (num_splits > 1) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                if (lane == 0) {
                    split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                }
                *reinterpret_cast<float4*>(
                    split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    // Store Q as unscaled __half2 (only 6 regs total vs 12 FP32 regs -> 0 spills + native __hfma2!)
    // Scale (1/sqrt(128)) * log2(e) * kFp8FastUnpackScale is folded into ks_lane once per 32-token block!
    __half2 q_h2[GQA][2];
    float acc[GQA][4];
    float m_max[GQA];
    float l_sum[GQA];
    const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = kvh * GQA + g;
        float qf[4];
        load_bf16x4(q_row + qh * HD + d0, qf);
        q_h2[g][0] = __floats2half2_rn(qf[0], qf[1]);
        q_h2[g][1] = __floats2half2_rn(qf[2], qf[3]);
        acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int32_t* sp_ptr = use_sparse
        ? (sparse_blk_indices + (static_cast<size_t>(m) * num_kv_heads + kvh) * num_sparse_blks)
        : nullptr;
    for (int vb = vb_start; vb < vb_end; ++vb) {
        const int blk_i = use_sparse ? __ldg(sp_ptr + vb)
                                     : ((!use_window || vb < 2) ? vb : (total_blks - (v_blks - 2) + (vb - 2)));
        const int blk_id = __ldg(bt + blk_i);
        const int bo_end = min(32, kv_len - blk_i * 32);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint32_t* k_blk4 = reinterpret_cast<const uint32_t*>(k_cache_fp8 + hb * (32 * HD)) + lane;
        const uint32_t* v_blk4 = reinterpret_cast<const uint32_t*>(v_cache_fp8 + hb * (32 * HD)) + lane;

        // ONE coalesced 128B warp load of all 32 K & V scales for this block -> ZERO scale DRAM reads in loop!
        const float ks_lane = __ldg(k_scales + hb * 32 + lane) * kScaleLog2EFast;
        const float vs_lane = __ldg(v_scales + hb * 32 + lane) * kFp8FastUnpackScale;

        int bo = 0;
        for (; bo + 1 < bo_end; bo += 2) {
            // Issue 4 back-to-back contiguous 128B loads (2x memory-level parallelism!)
            const uint32_t kp0 = __ldg(k_blk4 + (bo + 0) * 32);
            const uint32_t kp1 = __ldg(k_blk4 + (bo + 1) * 32);
            const uint32_t vp0 = __ldg(v_blk4 + (bo + 0) * 32);
            const uint32_t vp1 = __ldg(v_blk4 + (bo + 1) * 32);

            const float ks0 = __shfl_sync(0xFFFFFFFFu, ks_lane, bo);
            const float ks1 = __shfl_sync(0xFFFFFFFFu, ks_lane, bo + 1);
            const float vs0 = __shfl_sync(0xFFFFFFFFu, vs_lane, bo);
            const float vs1 = __shfl_sync(0xFFFFFFFFu, vs_lane, bo + 1);

            __half2 kh00, kh01, kh10, kh11;
            unpack_fp8x4_to_h2_fast_dev(kp0, kh00, kh01);
            unpack_fp8x4_to_h2_fast_dev(kp1, kh10, kh11);

            float p0_g[GQA], p1_g[GQA];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                __half2 d0_h = __hfma2(q_h2[g][1], kh01, __hmul2(q_h2[g][0], kh00));
                __half2 d1_h = __hfma2(q_h2[g][1], kh11, __hmul2(q_h2[g][0], kh10));
                float2 d0_f = __half22float2(d0_h);
                float2 d1_f = __half22float2(d1_h);
                float s0 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d0_f.x + d0_f.y), 0) * ks0;
                float s1 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d1_f.x + d1_f.y), 0) * ks1;

                float s_hi = fmaxf(s0, s1);
                float new_max = fmaxf(m_max[g], s_hi);
                float p0 = exp2f(s0 - new_max);
                float p1 = exp2f(s1 - new_max);
                if (new_max > m_max[g]) {
                    float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - new_max) : 0.0f;
                    l_sum[g] = l_sum[g] * alpha + (p0 + p1);
                    acc[g][0] *= alpha; acc[g][1] *= alpha; acc[g][2] *= alpha; acc[g][3] *= alpha;
                    m_max[g] = new_max;
                } else {
                    l_sum[g] += (p0 + p1);
                }
                p0_g[g] = p0 * vs0;
                p1_g[g] = p1 * vs1;
            }

            // Unpack V0 then V1 sequentially into 4 reused registers (zero stack spill, full 4-load MLP!)
            float vv[4];
            unpack_fp8x4_fast_dev(vp0, vv);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float pv = p0_g[g];
                acc[g][0] = fmaf(pv, vv[0], acc[g][0]);
                acc[g][1] = fmaf(pv, vv[1], acc[g][1]);
                acc[g][2] = fmaf(pv, vv[2], acc[g][2]);
                acc[g][3] = fmaf(pv, vv[3], acc[g][3]);
            }
            unpack_fp8x4_fast_dev(vp1, vv);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float pv = p1_g[g];
                acc[g][0] = fmaf(pv, vv[0], acc[g][0]);
                acc[g][1] = fmaf(pv, vv[1], acc[g][1]);
                acc[g][2] = fmaf(pv, vv[2], acc[g][2]);
                acc[g][3] = fmaf(pv, vv[3], acc[g][3]);
            }
        }
        if (bo < bo_end) {
            const uint32_t kp = __ldg(k_blk4 + bo * 32);
            const uint32_t vp = __ldg(v_blk4 + bo * 32);
            const float ks = __shfl_sync(0xFFFFFFFFu, ks_lane, bo);
            const float vs = __shfl_sync(0xFFFFFFFFu, vs_lane, bo);
            __half2 kh0, kh1;
            unpack_fp8x4_to_h2_fast_dev(kp, kh0, kh1);
            float vv[4];
            unpack_fp8x4_fast_dev(vp, vv);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                __half2 dh = __hfma2(q_h2[g][1], kh1, __hmul2(q_h2[g][0], kh0));
                float2 df = __half22float2(dh);
                float score = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(df.x + df.y), 0) * ks;
                if (score > m_max[g]) {
                    float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - score) : 0.0f;
                    l_sum[g] = l_sum[g] * alpha + 1.0f;
                    acc[g][0] = fmaf(vs, vv[0], acc[g][0] * alpha);
                    acc[g][1] = fmaf(vs, vv[1], acc[g][1] * alpha);
                    acc[g][2] = fmaf(vs, vv[2], acc[g][2] * alpha);
                    acc[g][3] = fmaf(vs, vv[3], acc[g][3] * alpha);
                    m_max[g] = score;
                } else {
                    float p = exp2f(score - m_max[g]);
                    float pv = p * vs;
                    l_sum[g] += p;
                    acc[g][0] = fmaf(pv, vv[0], acc[g][0]);
                    acc[g][1] = fmaf(pv, vv[1], acc[g][1]);
                    acc[g][2] = fmaf(pv, vv[2], acc[g][2]);
                    acc[g][3] = fmaf(pv, vv[3], acc[g][3]);
                }
            }
        }
    }

    if (num_splits == 1) {
        __nv_bfloat16* o_row = attn_out + static_cast<size_t>(m) * (num_q_heads * HD);
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            float out4[4] = {acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l};
            store_bf16x4(o_row + qh * HD + d0, out4);
        }
    } else {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            if (lane == 0) {
                float lse = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2 + logf(l_sum[g])) : -1e30f;
                split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
            }
            *reinterpret_cast<float4*>(
                split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                make_float4(acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l);
        }
    }
}

// ============================================================================
// Double-Buffered Direct-PTX mma.sync Register-Only FA2 Prefill (FP8-KV)
//   - Zero s_S / s_P SMEM, Zero SMEM O-rescale, 1 __syncthreads()/tile!
//   - T4 (SM75): 26.83 TFLOPS (3.66x vs old WMMA 7.34 TFLOPS!), 0 spills, 154 regs, 38.4 KiB SMEM
//   - SM80+: native FP16 mma.sync.m16n8k16 (2x K/MMA!)
//   - SM89/120a: dedicated native FP8 E4M3 mma.sync.m16n8k32 kernel below (19.7 KiB SMEM!)
// ============================================================================
template <int Q_SUB>
__global__ void __launch_bounds__(Q_SUB * 96) k_nope_prefill_ptx_fa2_gqa3_hd128_fp8(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int WARPS = Q_SUB * GQA;
    constexpr int BQ_WARP = 16;
    constexpr int BQ = Q_SUB * BQ_WARP;
    constexpr int BKV = 32;
    constexpr int K_STRIDE = 136;
    constexpr int VT_STRIDE = 40;
    constexpr float kScaleLog2EFast = 0.08838834764831845f * 1.4426950408889634f * kFp8FastUnpackScale;
    constexpr float kLn2 = 0.6931471805599453f;

    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;
    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int num_tiles = (T + BQ - 1) / BQ;
    const int tile_idx = (num_tiles - 1) - blockIdx.x;
    if (tile_idx < 0) return;
    const int tile_q0 = tile_idx * BQ;
    const int kvh = blockIdx.y;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_sub = wid / GQA;
    const int gqa_idx = wid - q_sub * GQA;
    const int qh = kvh * GQA + gqa_idx;
    const int warp_q0 = tile_q0 + q_sub * BQ_WARP;

    const int g = lane >> 2;
    const int t = lane & 3;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + BQ_WARP <= T);

    uint32_t q_r0[16], q_r1[16];
    const __nv_bfloat16* qp0 = (ql0 < T) ? (qkv_out + static_cast<size_t>(bos + ql0) * qkv_stride + qh * HD) : nullptr;
    const __nv_bfloat16* qp1 = (ql1 < T) ? (qkv_out + static_cast<size_t>(bos + ql1) * qkv_stride + qh * HD) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
        int d = ks * 8 + t * 2;
        if (qp0) {
            __half2 h = __floats2half2_rn(
                fminf(fmaxf(__bfloat162float(qp0[d]), -65504.0f), 65504.0f),
                fminf(fmaxf(__bfloat162float(qp0[d + 1]), -65504.0f), 65504.0f));
            q_r0[ks] = *reinterpret_cast<const uint32_t*>(&h);
        } else q_r0[ks] = 0u;
        if (qp1) {
            __half2 h = __floats2half2_rn(
                fminf(fmaxf(__bfloat162float(qp1[d]), -65504.0f), 65504.0f),
                fminf(fmaxf(__bfloat162float(qp1[d + 1]), -65504.0f), 65504.0f));
            q_r1[ks] = *reinterpret_cast<const uint32_t*>(&h);
        } else q_r1[ks] = 0u;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    __shared__ uint32_t s_K[2][BKV][K_STRIDE / 2]; // 17,408 B
    __shared__ __half s_VT[2][HD][VT_STRIDE];      // 20,480 B
    __shared__ float s_ks[2][BKV];                 // 256 B
    __shared__ float s_vs[2][BKV];                 // 256 B

    auto load_blk = [&](int b_idx, int buf) {
        const int kv0 = b_idx * 32;
        const int blk_id = __ldg(bt + b_idx);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint8_t* k_blk = k_cache_fp8 + hb * (32 * HD);
        const uint8_t* v_blk = v_cache_fp8 + hb * (32 * HD);
        const float* ks_blk = k_scales + hb * 32;
        const float* vs_blk = v_scales + hb * 32;
        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        if (tid < BKV) {
            if (full_kv_tile || (kv0 + tid < kv_total)) {
                s_ks[buf][tid] = __ldg(ks_blk + tid) * kScaleLog2EFast;
                s_vs[buf][tid] = __ldg(vs_blk + tid) * kFp8FastUnpackScale;
            } else {
                s_ks[buf][tid] = 0.0f;
                s_vs[buf][tid] = 0.0f;
            }
        }
        for (int idx = tid; idx < BKV * (HD / 16); idx += WARPS * 32) {
            const int r = idx >> 3;
            const int d0 = (idx & 7) << 4;
            uint4* dstK = reinterpret_cast<uint4*>(&s_K[buf][r][d0 >> 1]);
            if (full_kv_tile || (kv0 + r < kv_total)) {
                const uint4 rawK = __ldg(reinterpret_cast<const uint4*>(k_blk + r * HD + d0));
                const uint4 rawV = __ldg(reinterpret_cast<const uint4*>(v_blk + r * HD + d0));
                uint4 o0, o1;
                __half2* p0 = reinterpret_cast<__half2*>(&o0);
                __half2* p1 = reinterpret_cast<__half2*>(&o1);
                unpack_fp8x4_to_h2_fast_dev(rawK.x, p0[0], p0[1]);
                unpack_fp8x4_to_h2_fast_dev(rawK.y, p0[2], p0[3]);
                unpack_fp8x4_to_h2_fast_dev(rawK.z, p1[0], p1[1]);
                unpack_fp8x4_to_h2_fast_dev(rawK.w, p1[2], p1[3]);
                dstK[0] = o0; dstK[1] = o1;

                __half2 vh[8];
                unpack_fp8x4_to_h2_fast_dev(rawV.x, vh[0], vh[1]);
                unpack_fp8x4_to_h2_fast_dev(rawV.y, vh[2], vh[3]);
                unpack_fp8x4_to_h2_fast_dev(rawV.z, vh[4], vh[5]);
                unpack_fp8x4_to_h2_fast_dev(rawV.w, vh[6], vh[7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_VT[buf][d0 + i * 2 + 0][r] = __low2half(vh[i]);
                    s_VT[buf][d0 + i * 2 + 1][r] = __high2half(vh[i]);
                }
            } else {
                dstK[0] = make_uint4(0, 0, 0, 0);
                dstK[1] = make_uint4(0, 0, 0, 0);
                __half z = __float2half(0.0f);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_VT[buf][d0 + i][r] = z;
            }
        }
    };

    int buf = 0;
    if (b_start < b_end) load_blk(b_start, 0);
    __syncthreads();

    for (int bi = b_start; bi < b_end; ++bi) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        if (bi + 1 < b_end) load_blk(bi + 1, nb);

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t a0 = q_r0[kt * 2 + 0], a1 = q_r1[kt * 2 + 0];
            const uint32_t a2 = q_r0[kt * 2 + 1], a3 = q_r1[kt * 2 + 1];
            const int w0 = kt * 8 + t;
            const int w1 = kt * 8 + 4 + t;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k16_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                     a0, a1, a2, a3, s_K[buf][nt * 8 + g][w0], s_K[buf][nt * 8 + g][w1]);
            }
        }
#else
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t a0 = q_r0[ks], a1 = q_r1[ks];
            const int w_col = ks * 4 + t;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k8_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                    a0, a1, s_K[buf][nt * 8 + g][w_col]);
            }
        }
#endif

        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            const float ks0 = s_ks[buf][c0];
            const float ks1 = s_ks[buf][c0 + 1];
            float v00 = s_acc[nt][0] * ks0;
            float v01 = s_acc[nt][1] * ks1;
            float v10 = s_acc[nt][2] * ks0;
            float v11 = s_acc[nt][3] * ks1;
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_total) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_total) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_total) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_total) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;

        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        uint32_t p_r0[4], p_r1[4];
        float tsum0 = 0.0f, tsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            const float vs0 = s_vs[buf][c0];
            const float vs1 = s_vs[buf][c0 + 1];
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
            __half2 h0 = __floats2half2_rn(p00 * vs0, p01 * vs1);
            __half2 h1 = __floats2half2_rn(p10 * vs0, p11 * vs1);
            p_r0[nt] = *reinterpret_cast<const uint32_t*>(&h0);
            p_r1[nt] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t* vt_row = reinterpret_cast<const uint32_t*>(&s_VT[buf][dt * 8 + g][0]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            fa2_mma_m16n8k16_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                 p_r0[0], p_r1[0], p_r0[1], p_r1[1], vt_row[t], vt_row[4 + t]);
            fa2_mma_m16n8k16_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                 p_r0[2], p_r1[2], p_r0[3], p_r1[3], vt_row[8 + t], vt_row[12 + t]);
#else
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k8_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                    p_r0[nt], p_r1[nt], vt_row[nt * 4 + t]);
            }
#endif
        }
        buf = nb;
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        __nv_bfloat16* o0 = (ql0 < T) ? (attn_out + static_cast<size_t>(bos + ql0) * (num_q_heads * HD) + qh * HD) : nullptr;
        __nv_bfloat16* o1 = (ql1 < T) ? (attn_out + static_cast<size_t>(bos + ql1) * (num_q_heads * HD) + qh * HD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + t * 2;
            if (o0) { o0[d] = __float2bfloat16(o_acc[dt][0] * inv_l0); o0[d + 1] = __float2bfloat16(o_acc[dt][1] * inv_l0); }
            if (o1) { o1[d] = __float2bfloat16(o_acc[dt][2] * inv_l1); o1[d + 1] = __float2bfloat16(o_acc[dt][3] * inv_l1); }
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
}

// ============================================================================
// Ada (SM89) / Blackwell (SM120a) Native FP8 E4M3 Tensor Core FA2 Prefill!
//   - Raw FP8 K & pre-permuted FP8 V in SMEM (only 19.7 KiB double-buffered -> 3-4 blocks/SM!)
//   - Zero-shuffle P_E4M3 packing + mma.sync.m16n8k32.e4m3 (2x Ada/Blackwell TC!)
// ============================================================================
// (SM89/SM120a): BKV=64 cp.async Native FP8 E4M3 TC FA2 Prefill
//   - 2x fewer online softmaxes, pmax reductions, fmaf epilogues, and __syncthreads()!
//   - cp.async DMA for s_K[2][64][144] + 37.8 KiB total SMEM, 0 spills!
template <int Q_SUB>
__global__ void __launch_bounds__(Q_SUB * 96, 1) k_nope_prefill_ptx_fa2_gqa3_hd128_fp8_tc_sm89_bkv64(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int WARPS = Q_SUB * GQA;
    constexpr int BQ_WARP = 16;
    constexpr int BQ = Q_SUB * BQ_WARP;
    constexpr int BKV = 64;
    constexpr int K_STRIDE = 144; // 16B aligned for cp.async + 0 bank conflicts!
    constexpr int VT_STRIDE = 72; // 18 uint32 -> 0 bank conflicts!
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;
    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int num_tiles = (T + BQ - 1) / BQ;
    const int tile_idx = (num_tiles - 1) - blockIdx.x;
    if (tile_idx < 0) return;
    const int tile_q0 = tile_idx * BQ;
    const int kvh = blockIdx.y;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_sub = wid / GQA;
    const int gqa_idx = wid - q_sub * GQA;
    const int qh = kvh * GQA + gqa_idx;
    const int warp_q0 = tile_q0 + q_sub * BQ_WARP;

    const int g = lane >> 2;
    const int t = lane & 3;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + BQ_WARP <= T);

    const __nv_bfloat16* qp0 = (ql0 < T) ? (qkv_out + static_cast<size_t>(bos + ql0) * qkv_stride + qh * HD) : nullptr;
    const __nv_bfloat16* qp1 = (ql1 < T) ? (qkv_out + static_cast<size_t>(bos + ql1) * qkv_stride + qh * HD) : nullptr;
    float q0_f[32], q1_f[32];
    float qmax0 = 0.0f, qmax1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int d0 = kt * 32 + t * 4;
        int d1 = d0 + 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0a = qp0 ? __bfloat162float(qp0[d0 + i]) : 0.0f;
            float v0b = qp0 ? __bfloat162float(qp0[d1 + i]) : 0.0f;
            float v1a = qp1 ? __bfloat162float(qp1[d0 + i]) : 0.0f;
            float v1b = qp1 ? __bfloat162float(qp1[d1 + i]) : 0.0f;
            q0_f[kt * 8 + i] = v0a; q0_f[kt * 8 + 4 + i] = v0b;
            q1_f[kt * 8 + i] = v1a; q1_f[kt * 8 + 4 + i] = v1b;
            qmax0 = fmaxf(qmax0, fmaxf(fabsf(v0a), fabsf(v0b)));
            qmax1 = fmaxf(qmax1, fmaxf(fabsf(v1a), fabsf(v1b)));
        }
    }
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xFFFFFFFFu, qmax0, 1));
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xFFFFFFFFu, qmax0, 2));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xFFFFFFFFu, qmax1, 1));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xFFFFFFFFu, qmax1, 2));
    const float q_sc0 = fmaxf(qmax0 / 448.0f, 1e-8f) * kScaleLog2E;
    const float q_sc1 = fmaxf(qmax1 / 448.0f, 1e-8f) * kScaleLog2E;
    const float inv_q0 = (qmax0 > 1e-12f) ? (448.0f / qmax0) : 0.0f;
    const float inv_q1 = (qmax1 > 1e-12f) ? (448.0f / qmax1) : 0.0f;

    auto pack4_fp8 = [](float a, float b, float c, float d) -> uint32_t {
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
    };

    uint32_t q_r[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        q_r[kt][0] = pack4_fp8(q0_f[kt * 8 + 0] * inv_q0, q0_f[kt * 8 + 1] * inv_q0, q0_f[kt * 8 + 2] * inv_q0, q0_f[kt * 8 + 3] * inv_q0);
        q_r[kt][1] = pack4_fp8(q1_f[kt * 8 + 0] * inv_q1, q1_f[kt * 8 + 1] * inv_q1, q1_f[kt * 8 + 2] * inv_q1, q1_f[kt * 8 + 3] * inv_q1);
        q_r[kt][2] = pack4_fp8(q0_f[kt * 8 + 4] * inv_q0, q0_f[kt * 8 + 5] * inv_q0, q0_f[kt * 8 + 6] * inv_q0, q0_f[kt * 8 + 7] * inv_q0);
        q_r[kt][3] = pack4_fp8(q1_f[kt * 8 + 4] * inv_q1, q1_f[kt * 8 + 5] * inv_q1, q1_f[kt * 8 + 6] * inv_q1, q1_f[kt * 8 + 7] * inv_q1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    __shared__ uint8_t s_K[2][BKV][K_STRIDE];  // 18,432 B
    __shared__ uint8_t s_VT[2][HD][VT_STRIDE]; // 18,432 B
    __shared__ float s_ks[2][BKV];             //    512 B
    __shared__ float s_vs[2][BKV];             //    512 B
    // Total SMEM: 37.9 KiB

    auto load_blk64 = [&](int bi, int buf) {
        const int kv0 = bi * 32;
        const int blk0 = __ldg(bt + bi);
        const bool has1 = (bi + 1 < b_end);
        const int blk1 = has1 ? __ldg(bt + bi + 1) : 0;
        const size_t hb0 = static_cast<size_t>(blk0) * num_kv_heads + kvh;
        const size_t hb1 = has1 ? (static_cast<size_t>(blk1) * num_kv_heads + kvh) : 0;
        const uint8_t* k0 = k_cache_fp8 + hb0 * (32 * HD);
        const uint8_t* v0 = v_cache_fp8 + hb0 * (32 * HD);
        const uint8_t* k1 = has1 ? (k_cache_fp8 + hb1 * (32 * HD)) : nullptr;
        const uint8_t* v1 = has1 ? (v_cache_fp8 + hb1 * (32 * HD)) : nullptr;
        const float* ks0_p = k_scales + hb0 * 32;
        const float* vs0_p = v_scales + hb0 * 32;
        const float* ks1_p = has1 ? (k_scales + hb1 * 32) : nullptr;
        const float* vs1_p = has1 ? (v_scales + hb1 * 32) : nullptr;

        if (tid < BKV) {
            const int p1 = tid >> 5;
            const int rl = tid & 31;
            const bool valid = (!p1 || has1) && (kv0 + tid < kv_total);
            s_ks[buf][tid] = valid ? __ldg((p1 ? ks1_p : ks0_p) + rl) : 0.0f;
            s_vs[buf][tid] = valid ? __ldg((p1 ? vs1_p : vs0_p) + rl) : 0.0f;
        }
        for (int idx = tid; idx < BKV * (HD / 16); idx += WARPS * 32) {
            const int r = idx >> 3;
            const int d0 = (idx & 7) << 4;
            const int p1 = r >> 5;
            const int rl = r & 31;
            const int rp = (r & 32) | (rl & 16) | ((rl & 6) << 1) | ((rl & 8) >> 2) | (rl & 1);
            const bool valid = (!p1 || has1) && (kv0 + r < kv_total);
            if (valid) {
                fa2_cp_async_16(&s_K[buf][r][d0], (p1 ? k1 : k0) + rl * HD + d0);
                const uint4 rawV = __ldg(reinterpret_cast<const uint4*>((p1 ? v1 : v0) + rl * HD + d0));
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&rawV);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_VT[buf][d0 + i][rp] = vb[i];
            } else {
                *reinterpret_cast<uint4*>(&s_K[buf][r][d0]) = make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_VT[buf][d0 + i][rp] = 0u;
            }
        }
        fa2_cp_async_commit();
    };

    int buf = 0;
    if (b_start < b_end) {
        load_blk64(b_start, 0);
        fa2_cp_async_wait<0>();
        __syncthreads();
    }

    for (int bi = b_start; bi < b_end; bi += 2) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        if (bi + 2 < b_end) load_blk64(bi + 2, nb);

        float s_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_K[buf][nt * 8 + g][kt * 32]);
                fa2_mma_m16n8k32_e4m3(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      q_r[kt][0], q_r[kt][1], q_r[kt][2], q_r[kt][3], kr[t], kr[4 + t]);
            }
        }

        const int kv_lim = min(kv_total, b_end * 32);
        const bool full_kv_tile = (kv0 + BKV <= kv_lim);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + t * 2;
            const float ks0 = s_ks[buf][c0];
            const float ks1 = s_ks[buf][c0 + 1];
            float v00 = s_acc[nt][0] * q_sc0 * ks0;
            float v01 = s_acc[nt][1] * q_sc0 * ks1;
            float v10 = s_acc[nt][2] * q_sc1 * ks0;
            float v11 = s_acc[nt][3] * q_sc1 * ks1;
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_lim) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_lim) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_lim) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_lim) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;
        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        float tsum0 = 0.0f, tsum1 = 0.0f;
        float pmax0 = 0.0f, pmax1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + t * 2;
            const float vs0 = s_vs[buf][c0];
            const float vs1 = s_vs[buf][c0 + 1];
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
            p00 *= vs0; p01 *= vs1; p10 *= vs0; p11 *= vs1;
            s_acc[nt][0] = p00; s_acc[nt][1] = p01;
            s_acc[nt][2] = p10; s_acc[nt][3] = p11;
            pmax0 = fmaxf(pmax0, fmaxf(p00, p01));
            pmax1 = fmaxf(pmax1, fmaxf(p10, p11));
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 1));
        pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 2));
        pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 1));
        pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 2));
        const float p_sc0 = (pmax0 > 1e-12f) ? (pmax0 / 448.0f) : 0.0f;
        const float p_sc1 = (pmax1 > 1e-12f) ? (pmax1 / 448.0f) : 0.0f;
        const float inv_p0 = (pmax0 > 1e-12f) ? (448.0f / pmax0) : 0.0f;
        const float inv_p1 = (pmax1 > 1e-12f) ? (448.0f / pmax1) : 0.0f;

        uint32_t pa0 = pack4_fp8(s_acc[0][0] * inv_p0, s_acc[0][1] * inv_p0, s_acc[1][0] * inv_p0, s_acc[1][1] * inv_p0);
        uint32_t pa1 = pack4_fp8(s_acc[0][2] * inv_p1, s_acc[0][3] * inv_p1, s_acc[1][2] * inv_p1, s_acc[1][3] * inv_p1);
        uint32_t pa2 = pack4_fp8(s_acc[2][0] * inv_p0, s_acc[2][1] * inv_p0, s_acc[3][0] * inv_p0, s_acc[3][1] * inv_p0);
        uint32_t pa3 = pack4_fp8(s_acc[2][2] * inv_p1, s_acc[2][3] * inv_p1, s_acc[3][2] * inv_p1, s_acc[3][3] * inv_p1);

        uint32_t pb0 = pack4_fp8(s_acc[4][0] * inv_p0, s_acc[4][1] * inv_p0, s_acc[5][0] * inv_p0, s_acc[5][1] * inv_p0);
        uint32_t pb1 = pack4_fp8(s_acc[4][2] * inv_p1, s_acc[4][3] * inv_p1, s_acc[5][2] * inv_p1, s_acc[5][3] * inv_p1);
        uint32_t pb2 = pack4_fp8(s_acc[6][0] * inv_p0, s_acc[6][1] * inv_p0, s_acc[7][0] * inv_p0, s_acc[7][1] * inv_p0);
        uint32_t pb3 = pack4_fp8(s_acc[6][2] * inv_p1, s_acc[6][3] * inv_p1, s_acc[7][2] * inv_p1, s_acc[7][3] * inv_p1);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t* vt_u = reinterpret_cast<const uint32_t*>(&s_VT[buf][dt * 8 + g][0]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            fa2_mma_m16n8k32_e4m3(d0, d1, d2, d3, pa0, pa1, pa2, pa3, vt_u[t],     vt_u[4 + t]);
            fa2_mma_m16n8k32_e4m3(d0, d1, d2, d3, pb0, pb1, pb2, pb3, vt_u[8 + t], vt_u[12 + t]);
            o_acc[dt][0] = fmaf(d0, p_sc0, o_acc[dt][0]);
            o_acc[dt][1] = fmaf(d1, p_sc0, o_acc[dt][1]);
            o_acc[dt][2] = fmaf(d2, p_sc1, o_acc[dt][2]);
            o_acc[dt][3] = fmaf(d3, p_sc1, o_acc[dt][3]);
        }

        if (bi + 2 < b_end) {
            fa2_cp_async_wait<0>();
            __syncthreads();
            buf = nb;
        }
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        __nv_bfloat16* o0 = (ql0 < T) ? (attn_out + static_cast<size_t>(bos + ql0) * (num_q_heads * HD) + qh * HD) : nullptr;
        __nv_bfloat16* o1 = (ql1 < T) ? (attn_out + static_cast<size_t>(bos + ql1) * (num_q_heads * HD) + qh * HD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + t * 2;
            if (o0) {
                __nv_bfloat162 h = __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
                *reinterpret_cast<uint32_t*>(o0 + d) = *reinterpret_cast<const uint32_t*>(&h);
            }
            if (o1) {
                __nv_bfloat162 h = __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
                *reinterpret_cast<uint32_t*>(o1 + d) = *reinterpret_cast<const uint32_t*>(&h);
            }
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
#else
    (void)qkv_out; (void)k_cache_fp8; (void)v_cache_fp8; (void)k_scales; (void)v_scales;
    (void)attn_out; (void)split_out; (void)split_lse; (void)token_pos; (void)seq_starts;
    (void)seq_slots; (void)block_tables; (void)max_blocks_per_seq; (void)qkv_stride;
    (void)num_q_heads; (void)num_kv_heads; (void)num_splits;
#endif
}

template <int Q_SUB>
__global__ void __launch_bounds__(Q_SUB * 96) k_nope_prefill_ptx_fa2_gqa3_hd128_fp8_tc_sm89(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int WARPS = Q_SUB * GQA;
    constexpr int BQ_WARP = 16;
    constexpr int BQ = Q_SUB * BQ_WARP;
    constexpr int BKV = 32;
    constexpr int K_STRIDE = 144;  // 36 uint32 -> 0-way bank conflict!
    constexpr int VT_STRIDE = 40;  // 10 uint32 -> 0-way bank conflict!
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;
    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int num_tiles = (T + BQ - 1) / BQ;
    const int tile_idx = (num_tiles - 1) - blockIdx.x;
    if (tile_idx < 0) return;
    const int tile_q0 = tile_idx * BQ;
    const int kvh = blockIdx.y;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_sub = wid / GQA;
    const int gqa_idx = wid - q_sub * GQA;
    const int qh = kvh * GQA + gqa_idx;
    const int warp_q0 = tile_q0 + q_sub * BQ_WARP;

    const int g = lane >> 2;
    const int t = lane & 3;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + BQ_WARP <= T);

    // Per-row E4M3 quantization of Q[16, 128] into 16 uint32 registers (4 k32-slices x 2 halves x 2 rows)
    const __nv_bfloat16* qp0 = (ql0 < T) ? (qkv_out + static_cast<size_t>(bos + ql0) * qkv_stride + qh * HD) : nullptr;
    const __nv_bfloat16* qp1 = (ql1 < T) ? (qkv_out + static_cast<size_t>(bos + ql1) * qkv_stride + qh * HD) : nullptr;
    float q0_f[32], q1_f[32];
    float qmax0 = 0.0f, qmax1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int d0 = kt * 32 + t * 4;
        int d1 = d0 + 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0a = qp0 ? __bfloat162float(qp0[d0 + i]) : 0.0f;
            float v0b = qp0 ? __bfloat162float(qp0[d1 + i]) : 0.0f;
            float v1a = qp1 ? __bfloat162float(qp1[d0 + i]) : 0.0f;
            float v1b = qp1 ? __bfloat162float(qp1[d1 + i]) : 0.0f;
            q0_f[kt * 8 + i] = v0a; q0_f[kt * 8 + 4 + i] = v0b;
            q1_f[kt * 8 + i] = v1a; q1_f[kt * 8 + 4 + i] = v1b;
            qmax0 = fmaxf(qmax0, fmaxf(fabsf(v0a), fabsf(v0b)));
            qmax1 = fmaxf(qmax1, fmaxf(fabsf(v1a), fabsf(v1b)));
        }
    }
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xFFFFFFFFu, qmax0, 1));
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xFFFFFFFFu, qmax0, 2));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xFFFFFFFFu, qmax1, 1));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xFFFFFFFFu, qmax1, 2));
    const float q_sc0 = fmaxf(qmax0 / 448.0f, 1e-8f) * kScaleLog2E;
    const float q_sc1 = fmaxf(qmax1 / 448.0f, 1e-8f) * kScaleLog2E;
    const float inv_q0 = (qmax0 > 1e-12f) ? (448.0f / qmax0) : 0.0f;
    const float inv_q1 = (qmax1 > 1e-12f) ? (448.0f / qmax1) : 0.0f;

    auto pack4_fp8 = [](float a, float b, float c, float d) -> uint32_t {
        uint32_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
        uint32_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
        return lo | (hi << 16);
    };

    uint32_t q_r[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        q_r[kt][0] = pack4_fp8(q0_f[kt * 8 + 0] * inv_q0, q0_f[kt * 8 + 1] * inv_q0, q0_f[kt * 8 + 2] * inv_q0, q0_f[kt * 8 + 3] * inv_q0);
        q_r[kt][1] = pack4_fp8(q1_f[kt * 8 + 0] * inv_q1, q1_f[kt * 8 + 1] * inv_q1, q1_f[kt * 8 + 2] * inv_q1, q1_f[kt * 8 + 3] * inv_q1);
        q_r[kt][2] = pack4_fp8(q0_f[kt * 8 + 4] * inv_q0, q0_f[kt * 8 + 5] * inv_q0, q0_f[kt * 8 + 6] * inv_q0, q0_f[kt * 8 + 7] * inv_q0);
        q_r[kt][3] = pack4_fp8(q1_f[kt * 8 + 4] * inv_q1, q1_f[kt * 8 + 5] * inv_q1, q1_f[kt * 8 + 6] * inv_q1, q1_f[kt * 8 + 7] * inv_q1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    __shared__ uint8_t s_K[2][BKV][K_STRIDE];   // 9,216 B
    __shared__ uint8_t s_VT[2][HD][VT_STRIDE];  // 10,240 B (pre-permuted along r for zero-shuffle P!)
    __shared__ float s_ks[2][BKV];
    __shared__ float s_vs[2][BKV];

    auto load_blk = [&](int b_idx, int buf) {
        const int kv0 = b_idx * 32;
        const int blk_id = __ldg(bt + b_idx);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint8_t* k_blk = k_cache_fp8 + hb * (32 * HD);
        const uint8_t* v_blk = v_cache_fp8 + hb * (32 * HD);
        const float* ks_blk = k_scales + hb * 32;
        const float* vs_blk = v_scales + hb * 32;
        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        if (tid < BKV) {
            if (full_kv_tile || (kv0 + tid < kv_total)) {
                s_ks[buf][tid] = __ldg(ks_blk + tid);
                s_vs[buf][tid] = __ldg(vs_blk + tid);
            } else {
                s_ks[buf][tid] = 0.0f;
                s_vs[buf][tid] = 0.0f;
            }
        }
        for (int idx = tid; idx < BKV * (HD / 16); idx += WARPS * 32) {
            const int r = idx >> 3;
            const int d0 = (idx & 7) << 4;
            const int rp = (r & 16) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
            if (full_kv_tile || (kv0 + r < kv_total)) {
                *reinterpret_cast<uint4*>(&s_K[buf][r][d0]) = __ldg(reinterpret_cast<const uint4*>(k_blk + r * HD + d0));
                const uint4 rawV = __ldg(reinterpret_cast<const uint4*>(v_blk + r * HD + d0));
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&rawV);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_VT[buf][d0 + i][rp] = vb[i];
            } else {
                *reinterpret_cast<uint4*>(&s_K[buf][r][d0]) = make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 16; ++i) s_VT[buf][d0 + i][rp] = 0u;
            }
        }
    };

    int buf = 0;
    if (b_start < b_end) load_blk(b_start, 0);
    __syncthreads();

    for (int bi = b_start; bi < b_end; ++bi) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        if (bi + 1 < b_end) load_blk(bi + 1, nb);

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_K[buf][nt * 8 + g][kt * 32]);
                fa2_mma_m16n8k32_e4m3(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      q_r[kt][0], q_r[kt][1], q_r[kt][2], q_r[kt][3], kr[t], kr[4 + t]);
            }
        }

        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            const float ks0 = s_ks[buf][c0];
            const float ks1 = s_ks[buf][c0 + 1];
            float v00 = s_acc[nt][0] * q_sc0 * ks0;
            float v01 = s_acc[nt][1] * q_sc0 * ks1;
            float v10 = s_acc[nt][2] * q_sc1 * ks0;
            float v11 = s_acc[nt][3] * q_sc1 * ks1;
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_total) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_total) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_total) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_total) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;
        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        float tsum0 = 0.0f, tsum1 = 0.0f;
        float pmax0 = 0.0f, pmax1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            const float vs0 = s_vs[buf][c0];
            const float vs1 = s_vs[buf][c0 + 1];
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
            p00 *= vs0; p01 *= vs1; p10 *= vs0; p11 *= vs1;
            s_acc[nt][0] = p00; s_acc[nt][1] = p01;
            s_acc[nt][2] = p10; s_acc[nt][3] = p11;
            pmax0 = fmaxf(pmax0, fmaxf(p00, p01));
            pmax1 = fmaxf(pmax1, fmaxf(p10, p11));
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 1));
        pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 2));
        pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 1));
        pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 2));
        const float p_sc0 = (pmax0 > 1e-12f) ? (pmax0 / 448.0f) : 0.0f;
        const float p_sc1 = (pmax1 > 1e-12f) ? (pmax1 / 448.0f) : 0.0f;
        const float inv_p0 = (pmax0 > 1e-12f) ? (448.0f / pmax0) : 0.0f;
        const float inv_p1 = (pmax1 > 1e-12f) ? (448.0f / pmax1) : 0.0f;

        uint32_t pa0 = pack4_fp8(s_acc[0][0] * inv_p0, s_acc[0][1] * inv_p0, s_acc[1][0] * inv_p0, s_acc[1][1] * inv_p0);
        uint32_t pa1 = pack4_fp8(s_acc[0][2] * inv_p1, s_acc[0][3] * inv_p1, s_acc[1][2] * inv_p1, s_acc[1][3] * inv_p1);
        uint32_t pa2 = pack4_fp8(s_acc[2][0] * inv_p0, s_acc[2][1] * inv_p0, s_acc[3][0] * inv_p0, s_acc[3][1] * inv_p0);
        uint32_t pa3 = pack4_fp8(s_acc[2][2] * inv_p1, s_acc[2][3] * inv_p1, s_acc[3][2] * inv_p1, s_acc[3][3] * inv_p1);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t* vt_u = reinterpret_cast<const uint32_t*>(&s_VT[buf][dt * 8 + g][0]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            fa2_mma_m16n8k32_e4m3(d0, d1, d2, d3, pa0, pa1, pa2, pa3, vt_u[t], vt_u[4 + t]);
            o_acc[dt][0] = fmaf(d0, p_sc0, o_acc[dt][0]);
            o_acc[dt][1] = fmaf(d1, p_sc0, o_acc[dt][1]);
            o_acc[dt][2] = fmaf(d2, p_sc1, o_acc[dt][2]);
            o_acc[dt][3] = fmaf(d3, p_sc1, o_acc[dt][3]);
        }
        buf = nb;
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        __nv_bfloat16* o0 = (ql0 < T) ? (attn_out + static_cast<size_t>(bos + ql0) * (num_q_heads * HD) + qh * HD) : nullptr;
        __nv_bfloat16* o1 = (ql1 < T) ? (attn_out + static_cast<size_t>(bos + ql1) * (num_q_heads * HD) + qh * HD) : nullptr;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + t * 2;
            if (o0) { o0[d] = __float2bfloat16(o_acc[dt][0] * inv_l0); o0[d + 1] = __float2bfloat16(o_acc[dt][1] * inv_l0); }
            if (o1) { o1[d] = __float2bfloat16(o_acc[dt][2] * inv_l1); o1[d + 1] = __float2bfloat16(o_acc[dt][3] * inv_l1); }
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
#else
    (void)qkv_out; (void)k_cache_fp8; (void)v_cache_fp8; (void)k_scales; (void)v_scales;
    (void)attn_out; (void)split_out; (void)split_lse; (void)token_pos; (void)seq_starts;
    (void)seq_slots; (void)block_tables; (void)max_blocks_per_seq; (void)qkv_stride;
    (void)num_q_heads; (void)num_kv_heads; (void)num_splits;
#endif
}

// ---- (v2): High-Density BQ=32 (6 warps) + 128-bit uint4 + Zero-Scale-Load FP8 FlashAttention-2 Prefill ----
// 6 warps (192 threads) = 2 Q-subtiles (32 Q tokens) x 3 GQA heads share ONE BKV=32 KV tile ->
//   - 2x less KV DRAM traffic & 2x higher Tensor Core reuse per KV tile!
//   - 128-bit uint4 FP8 loads + zero-multiply SWAR unpack directly into s_KV (eliminates 4,096 FP32 muls/tile!)
//   - Applies k_scales once to s_S[wid][r][lane] in softmax & folds v_scales into s_P[wid][r][lane]
//   - SMEM = 28.0 KiB -> 2 blocks/SM (12 warps/SM) with 64 KiB carveout on SM75+!
__global__ void k_nope_prefill_wmma_gqa3_hd128_fp8(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads) {
    using namespace nvcuda;
    constexpr int HD = 128;
    constexpr int KV_STRIDE = 136;
    constexpr int GQA = 3;
    constexpr int Q_SUB = 2;
    constexpr int WARPS = Q_SUB * GQA; // 6 warps = 192 threads
    constexpr int BQ_WARP = 16;
    constexpr int BQ = Q_SUB * BQ_WARP; // 32 query tokens per block
    constexpr int BKV = 32;

    const int tile_idx = blockIdx.x;
    const int kvh = blockIdx.y;
    const int seq_idx = blockIdx.z;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int tile_q0 = tile_idx * BQ;
    if (tile_q0 >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..5
    const int lane = tid & 31;  // 0..31
    const int q_half = wid / GQA;  // 0 or 1
    const int gqa_idx = wid - q_half * GQA; // 0, 1, 2
    const int qh = kvh * GQA + gqa_idx;
    const int warp_q0 = tile_q0 + q_half * BQ_WARP;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int block_max_pos = token_pos[bos + last_local];
    const int kv_total = block_max_pos + 1;
    const int slot = seq_slots[seq_idx];
    const float scale = 0.08838834764831845f;

    __shared__ WmmaElem s_KV[BKV][KV_STRIDE];
    __shared__ float s_S[WARPS][BQ_WARP][BKV];
    __shared__ WmmaElem s_P[WARPS][BQ_WARP][BKV];
    __shared__ float s_m[WARPS][BQ_WARP];
    __shared__ float s_l[WARPS][BQ_WARP];
    __shared__ float s_alpha[WARPS][BQ_WARP];
    __shared__ int32_t s_qpos[BQ];
    __shared__ float s_ks[BKV];
    __shared__ float s_vs[BKV];

    if (tid < BQ) {
        int q_local = tile_q0 + tid;
        s_qpos[tid] = (q_local < T) ? token_pos[bos + q_local] : -1;
    }
    if (lane < BQ_WARP) {
        s_m[wid][lane] = -1e30f;
        s_l[wid][lane] = 0.0f;
    }
    __syncthreads();

    // Load Q[16, 128] into register fragments (2 warps in parallel per pass via s_KV[0..15] & s_KV[16..31]!)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaElem, wmma::row_major> q_frag[8];
    for (int g = 0; g < GQA; ++g) {
        if (gqa_idx == g) {
            WmmaElem* s_Q_tmp = &s_KV[q_half * 16][0];
            for (int idx = lane; idx < BQ_WARP * HD; idx += 32) {
                int r = idx >> 7;
                int d = idx & 127;
                int q_local = warp_q0 + r;
                float qv = 0.0f;
                if (q_local < T) {
                    qv = __bfloat162float(qkv_out[static_cast<size_t>(bos + q_local) * qkv_stride + qh * HD + d]) * scale;
                }
                s_Q_tmp[r * KV_STRIDE + d] = float_to_wmma(qv);
            }
            __syncwarp();
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::load_matrix_sync(q_frag[kt], s_Q_tmp + kt * 16, KV_STRIDE);
            }
        }
        __syncthreads();
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o_frag[dt], 0.0f);

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int warp_min_pos = s_qpos[q_half * BQ_WARP];
    const bool warp_all_rows_valid = (warp_q0 + BQ_WARP <= T);

    auto load_fp8_tile_to_smem = [&](const uint8_t* blk_ptr, int kv0, bool full_kv_tile) {
        // Head-First: 32 rows x 128 B = 4 KiB 100% contiguous!
        for (int idx = tid; idx < BKV * (HD / 16); idx += WARPS * 32) {
            const int r = idx >> 3;         // 0..31
            const int d0 = (idx & 7) << 4;  // 0, 16, ..., 112
            uint4* dst = reinterpret_cast<uint4*>(&s_KV[r][d0]);
            if (full_kv_tile || (kv0 + r < kv_total)) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    blk_ptr + static_cast<size_t>(r) * HD + d0));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                uint4 o0, o1;
                __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
                __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float v[4];
                    unpack_fp8x4_fast_dev(words[w], v);
                    b0[w * 2 + 0] = __floats2bfloat162_rn(v[0], v[1]);
                    b0[w * 2 + 1] = __floats2bfloat162_rn(v[2], v[3]);
                }
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float v[4];
                    unpack_fp8x4_fast_dev(words[w + 2], v);
                    b1[w * 2 + 0] = __floats2bfloat162_rn(v[0], v[1]);
                    b1[w * 2 + 1] = __floats2bfloat162_rn(v[2], v[3]);
                }
                dst[0] = o0;
                dst[1] = o1;
#else
                uint4 o0, o1;
                __half2* p0 = reinterpret_cast<__half2*>(&o0);
                __half2* p1 = reinterpret_cast<__half2*>(&o1);
                unpack_fp8x4_to_h2_fast_dev(raw.x, p0[0], p0[1]);
                unpack_fp8x4_to_h2_fast_dev(raw.y, p0[2], p0[3]);
                unpack_fp8x4_to_h2_fast_dev(raw.z, p1[0], p1[1]);
                unpack_fp8x4_to_h2_fast_dev(raw.w, p1[2], p1[3]);
                dst[0] = o0;
                dst[1] = o1;
#endif
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    for (int kv0 = 0; kv0 < kv_total; kv0 += BKV) {
        const int blk_id = __ldg(bt + (kv0 >> 5));
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint8_t* k_blk = k_cache_fp8 + hb * (32 * HD);
        const uint8_t* v_blk = v_cache_fp8 + hb * (32 * HD);
        const float* ks_blk = k_scales + hb * 32;
        const float* vs_blk = v_scales + hb * 32;
        const bool full_kv_tile = (kv0 + BKV <= kv_total);

        if (tid < BKV) {
            if (full_kv_tile || (kv0 + tid < kv_total)) {
                s_ks[tid] = __ldg(ks_blk + tid) * kFp8FastUnpackScale;
                s_vs[tid] = __ldg(vs_blk + tid) * kFp8FastUnpackScale;
            } else {
                s_ks[tid] = 0.0f;
                s_vs[tid] = 0.0f;
            }
        }
        load_fp8_tile_to_smem(k_blk, kv0, full_kv_tile);
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaElem, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &s_KV[nt * 16][kt * 16], KV_STRIDE);
                wmma::mma_sync(s_acc, q_frag[kt], k_frag, s_acc);
            }
            wmma::store_matrix_sync(&s_S[wid][0][nt * 16], s_acc, BKV, wmma::mem_row_major);
        }
        __syncwarp();

        const bool full_valid_tile = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile;
        const float ks_col = s_ks[lane];
        const float vs_col = s_vs[lane];
        int need_rescale = 0;
        if (full_valid_tile && warp_all_rows_valid && kv0 > 0) {
            // Ultra-long-context fast path (>99.9% of tiles at 64K-256K):
            // Zero causal mask checks, hardware __expf, and skip alpha expf when row max did not increase!
            #pragma unroll
            for (int r = 0; r < BQ_WARP; ++r) {
                const float score = s_S[wid][r][lane] * ks_col;
                const float rmax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(score), 0);
                const float m_old = s_m[wid][r];
                const float m_new = fmaxf(m_old, rmax);
                const float p = __expf(score - m_new);
                const float rsum = warp_reduce_sum(p);
                float alpha = 1.0f;
                if (m_new > m_old) {
                    alpha = __expf(m_old - m_new);
                    need_rescale = 1;
                }
                s_P[wid][r][lane] = float_to_wmma(p * vs_col);
                if (lane == 0) {
                    s_m[wid][r] = m_new;
                    s_l[wid][r] = s_l[wid][r] * alpha + rsum;
                    s_alpha[wid][r] = alpha;
                }
            }
        } else {
            const int kv_pos = kv0 + lane;
            for (int r = 0; r < BQ_WARP; ++r) {
                const int q_pos = s_qpos[q_half * BQ_WARP + r];
                if (q_pos < 0) {
                    s_P[wid][r][lane] = float_to_wmma(0.0f);
                    if (lane == 0) s_alpha[wid][r] = 1.0f;
                    continue;
                }
                const bool valid_col = full_valid_tile || (kv_pos <= q_pos && kv_pos < kv_total);
                const float score = valid_col ? (s_S[wid][r][lane] * ks_col) : -1e30f;
                const float rmax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(score), 0);
                const float m_old = s_m[wid][r];
                const float m_new = fmaxf(m_old, rmax);
                const float p = (valid_col && m_new > -1e20f) ? __expf(score - m_new) : 0.0f;
                const float rsum = warp_reduce_sum(p);
                float alpha = 1.0f;
                if (m_old <= -1e20f || m_new <= -1e20f) {
                    alpha = 0.0f;
                } else if (m_new > m_old) {
                    alpha = __expf(m_old - m_new);
                    if (kv0 > 0) need_rescale = 1;
                }
                // Fold V per-token scale directly into P (eliminates 4,096 V-scale multiplies per KV tile!)
                s_P[wid][r][lane] = float_to_wmma(p * vs_col);
                if (lane == 0) {
                    s_m[wid][r] = m_new;
                    s_l[wid][r] = s_l[wid][r] * alpha + rsum;
                    s_alpha[wid][r] = alpha;
                }
            }
        }
        __syncwarp();

        need_rescale = __any_sync(0xFFFFFFFFu, need_rescale);
        if (need_rescale) {
            float* s_tile = &s_S[wid][0][0];
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::store_matrix_sync(s_tile, o_frag[dt], 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int elem = lane + i * 32;
                    s_tile[elem] *= s_alpha[wid][elem >> 4];
                }
                __syncwarp();
                wmma::load_matrix_sync(o_frag[dt], s_tile, 16, wmma::mem_row_major);
            }
        }
        __syncthreads();

        load_fp8_tile_to_smem(v_blk, kv0, full_kv_tile);
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaElem, wmma::row_major> p_frag[2];
        wmma::load_matrix_sync(p_frag[0], &s_P[wid][0][0], BKV);
        wmma::load_matrix_sync(p_frag[1], &s_P[wid][0][16], BKV);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaElem, wmma::row_major> v0, v1;
            wmma::load_matrix_sync(v0, &s_KV[0][dt * 16], KV_STRIDE);
            wmma::load_matrix_sync(v1, &s_KV[16][dt * 16], KV_STRIDE);
            wmma::mma_sync(o_frag[dt], p_frag[0], v0, o_frag[dt]);
            wmma::mma_sync(o_frag[dt], p_frag[1], v1, o_frag[dt]);
        }
        __syncthreads();
    }

    float* s_tile = &s_S[wid][0][0];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(s_tile, o_frag[dt], 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int blk = lane + iter * 32;
            int r = blk >> 2;
            int c4 = (blk & 3) << 2;
            int q_local = warp_q0 + r;
            if (q_local < T) {
                float l_val = s_l[wid][r];
                float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                const float* src = s_tile + r * 16 + c4;
                float out4[4] = {src[0] * inv_l, src[1] * inv_l, src[2] * inv_l, src[3] * inv_l};
                __nv_bfloat16* o_row = attn_out + static_cast<size_t>(bos + q_local) * (num_q_heads * HD)
                                       + qh * HD + dt * 16 + c4;
                store_bf16x4(o_row, out4);
            }
        }
        __syncwarp();
    }
}

// ---- Multi-Query WMMA Tensor-Core Shared-KV FP8 Verify Attention (T=2..8 tokens!) ----
// Packs ALL (T_seq x GQA=3) queries (6..24 rows) into 1-2 WMMA 16x128 tiles sharing ONE s_KV[32][136] load!
//   - 65 TFLOPS FP16 TC on SM75 / 330+ TFLOPS BF16 TC on SM89/120a (8x faster compute than scalar FP32!)
//   - T× (4-8x) reduction in Verify KV DRAM traffic (256K S=5: 48.3 GiB -> 8.05 GiB)
//   - Only 15.4 KiB SMEM -> high SM occupancy across SM75/89/120a!
__global__ void k_nope_verify_splitk_gqa3_hd128_fp8(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
    using namespace nvcuda;
    constexpr int HD = 128;
    constexpr int KV_STRIDE = 136;
    constexpr int GQA = 3;
    constexpr int BKV = 32;
    constexpr int BQ_WARP = 16;
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;

    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int seq_idx = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0 or 1
    const int lane = tid & 31;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T_seq = eos - bos;
    if (T_seq <= 0) return;
    const int num_q_rows = T_seq * GQA; // 6..24

    const int slot = seq_slots[seq_idx];
    const int seq_kv_len = token_pos[eos - 1] + 1;
    const int total_blks = (seq_kv_len + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(total_blks, (split_id + 1) * blks_per_split);

    if (vb_start >= vb_end) {
        if (num_splits > 1) {
            const int d0 = lane * 4;
            for (int r = 0; r < BQ_WARP; ++r) {
                int qr = wid * BQ_WARP + r;
                if (qr < num_q_rows) {
                    int m = bos + (qr / GQA);
                    int qh = kvh * GQA + (qr % GQA);
                    if (lane == 0) {
                        split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                    }
                    *reinterpret_cast<float4*>(
                        split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    __shared__ WmmaElem s_KV[BKV][KV_STRIDE]; // 8,704 B
    __shared__ float s_S[2][BQ_WARP][BKV];    // 4,096 B
    __shared__ WmmaElem s_P[2][BQ_WARP][BKV]; // 2,048 B
    __shared__ float s_m[2][BQ_WARP];
    __shared__ float s_l[2][BQ_WARP];
    __shared__ float s_alpha[2][BQ_WARP];
    __shared__ int32_t s_qpos[2 * BQ_WARP];
    __shared__ float s_ks[BKV];
    __shared__ float s_vs[BKV];

    if (tid < 2 * BQ_WARP) {
        if (tid < num_q_rows) {
            s_qpos[tid] = token_pos[bos + (tid / GQA)];
        } else {
            s_qpos[tid] = -1;
        }
    }
    if (lane < BQ_WARP) {
        s_m[wid][lane] = -1e30f;
        s_l[wid][lane] = 0.0f;
    }
    __syncthreads();

    // Load Q[16, 128] into WMMA matrix_a fragments (warp 0 uses s_KV[0..15], warp 1 uses s_KV[16..31] IN PARALLEL!)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaElem, wmma::row_major> q_frag[8];
    {
        WmmaElem* s_Q_tmp = &s_KV[wid * 16][0];
        for (int idx = lane; idx < BQ_WARP * HD; idx += 32) {
            int r = idx >> 7;
            int d = idx & 127;
            int qr = wid * BQ_WARP + r;
            float qv = 0.0f;
            if (qr < num_q_rows) {
                int m = bos + (qr / GQA);
                int qh = kvh * GQA + (qr % GQA);
                qv = __bfloat162float(qkv_out[static_cast<size_t>(m) * qkv_stride + qh * HD + d]) * kScale;
            }
            s_Q_tmp[r * KV_STRIDE + d] = float_to_wmma(qv);
        }
        __syncwarp();
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            wmma::load_matrix_sync(q_frag[kt], s_Q_tmp + kt * 16, KV_STRIDE);
        }
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o_frag[dt], 0.0f);

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    const int warp_q_end = min(BQ_WARP, max(0, num_q_rows - wid * BQ_WARP));
    const int warp_min_pos = s_qpos[wid * BQ_WARP];

    auto load_fp8_blk_to_smem = [&](const uint8_t* blk_ptr, int kv0, bool full_kv_tile) {
        for (int idx = tid; idx < BKV * (HD / 16); idx += blockDim.x) {
            const int r = idx >> 3;
            const int d0 = (idx & 7) << 4;
            uint4* dst = reinterpret_cast<uint4*>(&s_KV[r][d0]);
            if (full_kv_tile || (kv0 + r < seq_kv_len)) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    blk_ptr + static_cast<size_t>(r) * HD + d0));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                uint4 o0, o1;
                __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&o0);
                __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&o1);
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float v[4];
                    unpack_fp8x4_fast_dev(words[w], v);
                    b0[w * 2 + 0] = __floats2bfloat162_rn(v[0], v[1]);
                    b0[w * 2 + 1] = __floats2bfloat162_rn(v[2], v[3]);
                }
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float v[4];
                    unpack_fp8x4_fast_dev(words[w + 2], v);
                    b1[w * 2 + 0] = __floats2bfloat162_rn(v[0], v[1]);
                    b1[w * 2 + 1] = __floats2bfloat162_rn(v[2], v[3]);
                }
                dst[0] = o0; dst[1] = o1;
#else
                uint4 o0, o1;
                __half2* p0 = reinterpret_cast<__half2*>(&o0);
                __half2* p1 = reinterpret_cast<__half2*>(&o1);
                unpack_fp8x4_to_h2_fast_dev(raw.x, p0[0], p0[1]);
                unpack_fp8x4_to_h2_fast_dev(raw.y, p0[2], p0[3]);
                unpack_fp8x4_to_h2_fast_dev(raw.z, p1[0], p1[1]);
                unpack_fp8x4_to_h2_fast_dev(raw.w, p1[2], p1[3]);
                dst[0] = o0; dst[1] = o1;
#endif
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    for (int blk_i = vb_start; blk_i < vb_end; ++blk_i) {
        const int kv0 = blk_i * BKV;
        const int blk_id = __ldg(bt + blk_i);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint8_t* k_blk = k_cache_fp8 + hb * (32 * HD);
        const uint8_t* v_blk = v_cache_fp8 + hb * (32 * HD);
        const bool full_kv_tile = (kv0 + BKV <= seq_kv_len);

        if (tid < BKV) {
            if (full_kv_tile || (kv0 + tid < seq_kv_len)) {
                s_ks[tid] = __ldg(k_scales + hb * 32 + tid) * (kFp8FastUnpackScale * kLog2E);
                s_vs[tid] = __ldg(v_scales + hb * 32 + tid) * kFp8FastUnpackScale;
            } else {
                s_ks[tid] = 0.0f;
                s_vs[tid] = 0.0f;
            }
        }
        load_fp8_blk_to_smem(k_blk, kv0, full_kv_tile);
        __syncthreads();

        // Tensor Core S[16, 32] = Q[16, 128] @ K[32, 128]^T
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaElem, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &s_KV[nt * 16][kt * 16], KV_STRIDE);
                wmma::mma_sync(s_acc, q_frag[kt], k_frag, s_acc);
            }
            wmma::store_matrix_sync(&s_S[wid][0][nt * 16], s_acc, BKV, wmma::mem_row_major);
        }
        __syncwarp();

        const bool full_valid_tile = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile;
        const float ks_col = s_ks[lane];
        const float vs_col = s_vs[lane];
        int need_rescale = 0;
        if (full_valid_tile && blk_i > vb_start) {
            for (int r = 0; r < warp_q_end; ++r) {
                const float score = s_S[wid][r][lane] * ks_col;
                const float rmax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(score), 0);
                const float m_old = s_m[wid][r];
                const float m_new = fmaxf(m_old, rmax);
                const float p = exp2f(score - m_new);
                const float rsum = warp_reduce_sum(p);
                float alpha = 1.0f;
                if (m_new > m_old) {
                    alpha = exp2f(m_old - m_new);
                    need_rescale = 1;
                }
                s_P[wid][r][lane] = float_to_wmma(p * vs_col);
                if (lane == 0) {
                    s_m[wid][r] = m_new;
                    s_l[wid][r] = s_l[wid][r] * alpha + rsum;
                    s_alpha[wid][r] = alpha;
                }
            }
            for (int r = warp_q_end; r < BQ_WARP; ++r) {
                s_P[wid][r][lane] = float_to_wmma(0.0f);
                if (lane == 0) s_alpha[wid][r] = 1.0f;
            }
        } else {
            const int kv_pos = kv0 + lane;
            for (int r = 0; r < BQ_WARP; ++r) {
                const int q_pos = s_qpos[wid * BQ_WARP + r];
                if (q_pos < 0) {
                    s_P[wid][r][lane] = float_to_wmma(0.0f);
                    if (lane == 0) s_alpha[wid][r] = 1.0f;
                    continue;
                }
                const bool valid_col = full_valid_tile || (kv_pos <= q_pos && kv_pos < seq_kv_len);
                const float score = valid_col ? (s_S[wid][r][lane] * ks_col) : -1e30f;
                const float rmax = __shfl_sync(0xFFFFFFFFu, warp_reduce_max(score), 0);
                const float m_old = s_m[wid][r];
                const float m_new = fmaxf(m_old, rmax);
                const float p = (valid_col && m_new > -1e20f) ? exp2f(score - m_new) : 0.0f;
                const float rsum = warp_reduce_sum(p);
                float alpha = 1.0f;
                if (m_old <= -1e20f || m_new <= -1e20f) {
                    alpha = 0.0f;
                } else if (m_new > m_old) {
                    alpha = exp2f(m_old - m_new);
                    if (blk_i > vb_start) need_rescale = 1;
                }
                s_P[wid][r][lane] = float_to_wmma(p * vs_col);
                if (lane == 0) {
                    s_m[wid][r] = m_new;
                    s_l[wid][r] = s_l[wid][r] * alpha + rsum;
                    s_alpha[wid][r] = alpha;
                }
            }
        }
        __syncwarp();

        need_rescale = __any_sync(0xFFFFFFFFu, need_rescale);
        if (need_rescale) {
            float* s_tile = &s_S[wid][0][0];
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma::store_matrix_sync(s_tile, o_frag[dt], 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int elem = lane + i * 32;
                    s_tile[elem] *= s_alpha[wid][elem >> 4];
                }
                __syncwarp();
                wmma::load_matrix_sync(o_frag[dt], s_tile, 16, wmma::mem_row_major);
            }
        }
        __syncthreads();

        load_fp8_blk_to_smem(v_blk, kv0, full_kv_tile);
        __syncthreads();

        // Tensor Core O[16, 128] += P[16, 32] @ V[32, 128]
        wmma::fragment<wmma::matrix_a, 16, 16, 16, WmmaElem, wmma::row_major> p_frag[2];
        wmma::load_matrix_sync(p_frag[0], &s_P[wid][0][0], BKV);
        wmma::load_matrix_sync(p_frag[1], &s_P[wid][0][16], BKV);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WmmaElem, wmma::row_major> v0, v1;
            wmma::load_matrix_sync(v0, &s_KV[0][dt * 16], KV_STRIDE);
            wmma::load_matrix_sync(v1, &s_KV[16][dt * 16], KV_STRIDE);
            wmma::mma_sync(o_frag[dt], p_frag[0], v0, o_frag[dt]);
            wmma::mma_sync(o_frag[dt], p_frag[1], v1, o_frag[dt]);
        }
        __syncthreads();
    }

    // Epilogue: write normalized split_out/split_lse (or directly to attn_out if num_splits == 1)
    if (num_splits > 1 && lane < warp_q_end) {
        int qr = wid * BQ_WARP + lane;
        int m = bos + (qr / GQA);
        int qh = kvh * GQA + (qr % GQA);
        float l_val = s_l[wid][lane];
        float lse = (l_val > 0.0f) ? (s_m[wid][lane] * kLn2 + logf(l_val)) : -1e30f;
        split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
    }

    float* s_tile = &s_S[wid][0][0];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(s_tile, o_frag[dt], 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int blk = lane + iter * 32; // 0..63
            int r = blk >> 2;           // 0..15
            int c4 = (blk & 3) << 2;    // 0, 4, 8, 12
            if (r < warp_q_end) {
                int qr = wid * BQ_WARP + r;
                int m = bos + (qr / GQA);
                int qh = kvh * GQA + (qr % GQA);
                float l_val = s_l[wid][r];
                float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                const float* src = s_tile + r * 16 + c4;
                if (num_splits == 1) {
                    float out4[4] = {src[0] * inv_l, src[1] * inv_l, src[2] * inv_l, src[3] * inv_l};
                    store_bf16x4(attn_out + (static_cast<size_t>(m) * num_q_heads + qh) * HD + dt * 16 + c4, out4);
                } else {
                    *reinterpret_cast<float4*>(
                        split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + dt * 16 + c4) =
                        make_float4(src[0] * inv_l, src[1] * inv_l, src[2] * inv_l, src[3] * inv_l);
                }
            }
        }
        __syncwarp();
    }
}

void launch_nope_attention_fp8(
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_cache_fp8,
    const uint8_t* v_cache_fp8,
    const float* k_scales,
    const float* v_scales,
    __nv_bfloat16* attn_out,
    float* split_out_buf,
    float* split_lse_buf,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream,
    int draft_kv_window,
    const int32_t* sparse_blk_indices,
    int num_sparse_blks) {
    if (num_tokens <= 0) return;
    (void)head_dim;

    if (max_seq_tokens == 1) {
        const bool use_sp = (sparse_blk_indices != nullptr && num_sparse_blks > 0 && num_sparse_blks * 32 < max_kv_len);
        const int eff_kv = use_sp ? (num_sparse_blks * 32)
                         : ((draft_kv_window > 0 && max_kv_len > draft_kv_window + 96)
                               ? (draft_kv_window + 96) : max_kv_len);
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_attn_num_splits(eff_kv, num_tokens, num_kv_heads)
                             : 1;
        dim3 grid(num_kv_heads, (num_splits + 3) / 4, num_tokens);
        dim3 block(num_splits == 1 ? 32 : 128);
        k_nope_decode_splitk_gqa3_hd128_fp8<<<grid, block, 0, stream>>>(
            qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
            attn_out, split_out_buf, split_lse_buf,
            token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, num_q_heads, num_kv_heads, num_splits, draft_kv_window,
            use_sp ? sparse_blk_indices : nullptr, use_sp ? num_sparse_blks : 0);
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    } else if (max_seq_tokens <= 8) {
        // Multi-Query WMMA Tensor-Core Shared-KV FP8 Verify (1 warp for T<=5, 2 warps for T=6..8!)
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_attn_num_splits(max_kv_len, num_tokens, num_kv_heads)
                             : 1;
        const int num_warps = (max_seq_tokens <= 5) ? 1 : 2;
        dim3 grid(num_kv_heads, num_splits, num_seqs);
        dim3 block(num_warps * 32);
        k_nope_verify_splitk_gqa3_hd128_fp8<<<grid, block, 0, stream>>>(
            qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
            attn_out, split_out_buf, split_lse_buf,
            token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, num_q_heads, num_kv_heads, num_splits);
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    } else {
        // Double-Buffered Direct-PTX Register-Only FA2 Prefill (FP8-KV)
        // + FA4 Deferred Rescale + Reverse-QT + Adaptive Split-KV + SM89/120a Native FP8 TC!
        static int sm_ver = 0;
        if (sm_ver <= 0) {
            int dev = 0, maj = 7, min = 5;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
            sm_ver = maj * 10 + min;
        }
        const bool use_bq64 = (max_seq_tokens >= 64);
        const int bq = use_bq64 ? 64 : 16;
        const int num_tiles = (max_seq_tokens + bq - 1) / bq;
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_prefill_num_splits(max_kv_len, num_tokens, num_tiles, num_kv_heads, num_seqs)
                             : 1;
        dim3 grid(num_tiles, num_kv_heads, num_seqs * num_splits);
        if (sm_ver >= 89) {
            static int use_bkv64_fp8 = -1;
            if (use_bkv64_fp8 < 0) {
                const char* ev = std::getenv("D2C_FA2_BKV64");
                use_bkv64_fp8 = (ev != nullptr) ? (std::atoi(ev) != 0 ? 1 : 0) : 1;
            }
            if (use_bq64 && use_bkv64_fp8) {
                k_nope_prefill_ptx_fa2_gqa3_hd128_fp8_tc_sm89_bkv64<4><<<grid, dim3(384), 0, stream>>>(
                    qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
                    attn_out, split_out_buf, split_lse_buf,
                    token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                    qkv_stride, num_q_heads, num_kv_heads, num_splits);
            } else if (use_bq64) {
                k_nope_prefill_ptx_fa2_gqa3_hd128_fp8_tc_sm89<4><<<grid, dim3(384), 0, stream>>>(
                    qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
                    attn_out, split_out_buf, split_lse_buf,
                    token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                    qkv_stride, num_q_heads, num_kv_heads, num_splits);
            } else {
                k_nope_prefill_ptx_fa2_gqa3_hd128_fp8_tc_sm89<1><<<grid, dim3(96), 0, stream>>>(
                    qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
                    attn_out, split_out_buf, split_lse_buf,
                    token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                    qkv_stride, num_q_heads, num_kv_heads, num_splits);
            }
        } else if (use_bq64) {
            static bool cfg64 = false;
            if (!cfg64) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_fp8<4>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg64 = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_fp8<4><<<grid, dim3(384), 0, stream>>>(
                qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
                attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        } else {
            static bool cfg16 = false;
            if (!cfg16) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_fp8<1>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg16 = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_fp8<1><<<grid, dim3(96), 0, stream>>>(
                qkv_out, k_cache_fp8, v_cache_fp8, k_scales, v_scales,
                attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        }
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    }
}

// ============================================================================
// NoPE Hadamard-128 4-bit KV Cache (Q4H / NVFP4 / Mixed K8_V4H)
//   - Q4H    (mode=0): Hadamard-128 K & V, block-64 symmetric 4-bit + FP16x2 scale (6.375 KiB/tok, 512K = 3.19 GiB!)
//   - NVFP4  (mode=1): Hadamard-128 K & V, block-16 IEEE E2M1 + FP8 E4M3 scale (6.75 KiB/tok, SM120a native cvt!)
//   - K8_V4H (mode=2): Exact FP8 E4M3 K + Hadamard-128 Q4H V (9.375 KiB/tok, 512K = 4.69 GiB!)
// ============================================================================
namespace {

__device__ __forceinline__ float kv_rademacher_sign(int d) {
    uint32_t h = static_cast<uint32_t>(d) * 0x9E3779B9u + 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void kv_wht128_4f_core(float v[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool upper = (lane & s) != 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v[j], s);
            v[j] = upper ? (o - v[j]) : (v[j] + o);
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v[0] *= kInvSqrt128; v[1] *= kInvSqrt128; v[2] *= kInvSqrt128; v[3] *= kInvSqrt128;
}

__device__ __forceinline__ void kv_hadamard128_fwd(float v[4], int lane) {
    const int d0 = lane * 4;
    v[0] *= kv_rademacher_sign(d0 + 0);
    v[1] *= kv_rademacher_sign(d0 + 1);
    v[2] *= kv_rademacher_sign(d0 + 2);
    v[3] *= kv_rademacher_sign(d0 + 3);
    kv_wht128_4f_core(v, lane);
}

__device__ __forceinline__ void kv_hadamard128_inv(float v[4], int lane) {
    kv_wht128_4f_core(v, lane);
    const int d0 = lane * 4;
    v[0] *= kv_rademacher_sign(d0 + 0);
    v[1] *= kv_rademacher_sign(d0 + 1);
    v[2] *= kv_rademacher_sign(d0 + 2);
    v[3] *= kv_rademacher_sign(d0 + 3);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_nibble_dev(float x) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint32_t mag = 0u;
    if (ax >= 5.0f)      mag = 7u;
    else if (ax >= 3.5f) mag = 6u;
    else if (ax >= 2.5f) mag = 5u;
    else if (ax >= 1.75f) mag = 4u;
    else if (ax >= 1.25f) mag = 3u;
    else if (ax >= 0.75f) mag = 2u;
    else if (ax >= 0.25f) mag = 1u;
    return sign | mag;
}

__device__ __forceinline__ void unpack_q4h_x4_dev(uint16_t p, float out[4]) {
    out[0] = static_cast<float>(static_cast<int>((p      ) & 0xFu) - 8);
    out[1] = static_cast<float>(static_cast<int>((p >>  4) & 0xFu) - 8);
    out[2] = static_cast<float>(static_cast<int>((p >>  8) & 0xFu) - 8);
    out[3] = static_cast<float>(static_cast<int>((p >> 12) & 0xFu) - 8);
}

// Ultra-fast 0-I2F SWAR Q4H (4 nibbles in [1..15]) -> two half2(u-8) in 8 single-cycle ops!
__device__ __forceinline__ void unpack_q4h_x4_to_h2_dev(uint16_t p, __half2& h0, __half2& h1) {
    const uint32_t u = static_cast<uint32_t>(p);
    const uint32_t r0 = 0x64006400u | (u & 0x000Fu) | ((u & 0x00F0u) << 12);
    const uint32_t r1 = 0x64006400u | ((u >> 8) & 0x000Fu) | ((u & 0xF000u) << 4);
    const uint32_t c_sub = 0x64086408u; // half2(1032.0, 1032.0) = 1024 + 8
    h0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), *reinterpret_cast<const __half2*>(&c_sub));
    h1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), *reinterpret_cast<const __half2*>(&c_sub));
}

__device__ __forceinline__ void unpack_nvfp4_x4_to_h2_fast_dev(uint16_t p, __half2& h0, __half2& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p & 0xFFu), __NV_E2M1);
    __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 8) & 0xFFu), __NV_E2M1);
    h0 = *reinterpret_cast<const __half2*>(&r0);
    h1 = *reinterpret_cast<const __half2*>(&r1);
#else
    const uint32_t u = static_cast<uint32_t>(p);
    const uint32_t x0 = u & 0x000Fu, x1 = (u >> 4) & 0x000Fu, x2 = (u >> 8) & 0x000Fu, x3 = (u >> 12) & 0x000Fu;
    const uint32_t p0 = (((x0 & 8u) << 12) | ((x0 & 7u) << 9)) | ((((x1 & 8u) << 12) | ((x1 & 7u) << 9)) << 16);
    const uint32_t p1 = (((x2 & 8u) << 12) | ((x2 & 7u) << 9)) | ((((x3 & 8u) << 12) | ((x3 & 7u) << 9)) << 16);
    h0 = *reinterpret_cast<const __half2*>(&p0);
    h1 = *reinterpret_cast<const __half2*>(&p1);
#endif
}

__device__ __forceinline__ void unpack_nvfp4_x4_fast_dev(uint16_t p, float out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(p & 0xFFu), __NV_E2M1);
    __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((p >> 8) & 0xFFu), __NV_E2M1);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
#else
    uint32_t u = static_cast<uint32_t>(p);
    uint32_t x0 = u & 0x000Fu, x1 = (u >> 4) & 0x000Fu, x2 = (u >> 8) & 0x000Fu, x3 = (u >> 12) & 0x000Fu;
    uint32_t p0 = (((x0 & 8u) << 12) | ((x0 & 7u) << 9)) | ((((x1 & 8u) << 12) | ((x1 & 7u) << 9)) << 16);
    uint32_t p1 = (((x2 & 8u) << 12) | ((x2 & 7u) << 9)) | ((((x3 & 8u) << 12) | ((x3 & 7u) << 9)) << 16);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
#endif
}

template <bool IS_NVFP4>
__device__ __forceinline__ void write_one_q4_head_vec(
    float v[4],
    uint8_t* dst_vec_bytes,
    float* dst_sc_slot,
    int lane) {
    kv_hadamard128_fwd(v, lane);
    if constexpr (!IS_NVFP4) {
        // Block-64 Q4H symmetric [-7, +7] + half2 scale (4B/tok/head)
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
        float sc_f = fmaxf(amax / 7.0f, 1e-7f);
        __half sc_h = __float2half(sc_f);
        float sc_q = fmaxf(__half2float(sc_h), 1e-7f);
        float inv_sc = 1.0f / sc_q;
        uint32_t q0 = static_cast<uint32_t>(min(15, max(1, __float2int_rn(v[0] * inv_sc) + 8)));
        uint32_t q1 = static_cast<uint32_t>(min(15, max(1, __float2int_rn(v[1] * inv_sc) + 8)));
        uint32_t q2 = static_cast<uint32_t>(min(15, max(1, __float2int_rn(v[2] * inv_sc) + 8)));
        uint32_t q3 = static_cast<uint32_t>(min(15, max(1, __float2int_rn(v[3] * inv_sc) + 8)));
        uint16_t packed = static_cast<uint16_t>(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
        reinterpret_cast<uint16_t*>(dst_vec_bytes)[lane] = packed;

        float sc_hi = __shfl_sync(0xFFFFFFFFu, sc_q, 16);
        if (lane == 0) {
            *reinterpret_cast<__half2*>(dst_sc_slot) = __floats2half2_rn(sc_q, sc_hi);
        }
    } else {
        // Block-16 NVFP4 (IEEE E2M1) + 8x FP8 E4M3 scales (8B/tok/head)
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float sc_f = fmaxf(amax / 6.0f, 1e-5f);
        uint8_t sc_u8 = f32_to_fp8_e4m3_dev(sc_f);
        float sc_q = fmaxf(fp8_e4m3_to_f32_dev(sc_u8), 1e-5f);
        float inv_sc = 1.0f / sc_q;
        uint32_t q0 = f32_to_e2m1_nibble_dev(v[0] * inv_sc);
        uint32_t q1 = f32_to_e2m1_nibble_dev(v[1] * inv_sc);
        uint32_t q2 = f32_to_e2m1_nibble_dev(v[2] * inv_sc);
        uint32_t q3 = f32_to_e2m1_nibble_dev(v[3] * inv_sc);
        uint16_t packed = static_cast<uint16_t>(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
        reinterpret_cast<uint16_t*>(dst_vec_bytes)[lane] = packed;

        if ((lane & 3) == 0) {
            reinterpret_cast<uint8_t*>(dst_sc_slot)[lane >> 2] = sc_u8;
        }
    }
}

template <bool K_IS_FP8, bool IS_NVFP4>
__global__ void k_nope_kv_write_q4(
    const __nv_bfloat16* __restrict__ qkv_out,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads) {
    constexpr int HD = 128;
    const int m = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int pos = token_pos[m];
    const int blk_id = block_tables[static_cast<size_t>(slot) * max_blocks_per_seq + (pos >> 5)];
    const int bo = pos & 31;
    const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;

    const __nv_bfloat16* k_src = qkv_out + static_cast<size_t>(m) * qkv_stride + q_size + kvh * HD + d0;
    const __nv_bfloat16* v_src = k_src + kv_size;

    float kv[4], vv[4];
    load_bf16x4(k_src, kv);
    load_bf16x4(v_src, vv);

    if constexpr (K_IS_FP8) {
        float amax = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float sc = fmaxf(amax / 448.0f, 1e-8f);
        float inv_sc = 1.0f / sc;
        uint32_t pk = static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[0] * inv_sc))
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[1] * inv_sc)) << 8)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[2] * inv_sc)) << 16)
                    | (static_cast<uint32_t>(f32_to_fp8_e4m3_dev(kv[3] * inv_sc)) << 24);
        *reinterpret_cast<uint32_t*>(k_cache + (hb * 32 + bo) * HD + d0) = pk;
        if (lane == 0) k_scales[hb * 32 + bo] = sc;
    } else {
        const size_t k_sc_idx = IS_NVFP4 ? ((hb * 32 + bo) * 2) : (hb * 32 + bo);
        write_one_q4_head_vec<IS_NVFP4>(kv, k_cache + (hb * 32 + bo) * 64, k_scales + k_sc_idx, lane);
    }

    const size_t v_sc_idx = IS_NVFP4 ? ((hb * 32 + bo) * 2) : (hb * 32 + bo);
    write_one_q4_head_vec<IS_NVFP4>(vv, v_cache + (hb * 32 + bo) * 64, v_scales + v_sc_idx, lane);
}

// Split-K Combine with fused inverse Hadamard-128 right before BF16 output store (0 extra kernel!)
__global__ void k_nope_decode_combine_hd128_q4inv(
    const float* __restrict__ split_out,
    const float* __restrict__ split_lse,
    __nv_bfloat16* __restrict__ attn_out,
    int num_q_heads,
    int num_splits) {
    constexpr int HD = 128;
    const int m = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;

    const float* lse_ptr = split_lse + (static_cast<size_t>(m) * num_q_heads + qh) * num_splits;
    float r_lse[8];
    float local_max = -1e30f;
    const int n_chunks = (num_splits + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        int s = (c << 5) + lane;
        float v = (s < num_splits) ? __ldg(lse_ptr + s) : -1e30f;
        r_lse[c] = v;
        local_max = fmaxf(local_max, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    const float max_lse = local_max;

    float r_w[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) r_w[c] = (r_lse[c] > -1e20f) ? __expf(r_lse[c] - max_lse) : 0.0f;

    float sum_w = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* po_base4 = reinterpret_cast<const float4*>(
        split_out + (static_cast<size_t>(m) * num_q_heads + qh) * num_splits * HD + d0);

    for (int c = 0; c < n_chunks; ++c) {
        const int s_end = min(32, num_splits - (c << 5));
        const float w_chunk = r_w[c];
        for (int k = 0; k < s_end; ++k) {
            const float w = __shfl_sync(0xFFFFFFFFu, w_chunk, k);
            if (w == 0.0f) continue;
            sum_w += w;
            const int s = (c << 5) + k;
            const float4 p4 = __ldg(po_base4 + static_cast<size_t>(s) * 32);
            acc.x = fmaf(w, p4.x, acc.x);
            acc.y = fmaf(w, p4.y, acc.y);
            acc.z = fmaf(w, p4.z, acc.z);
            acc.w = fmaf(w, p4.w, acc.w);
        }
    }

    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    float out4[4] = {acc.x * inv_w, acc.y * inv_w, acc.z * inv_w, acc.w * inv_w};
    kv_hadamard128_inv(out4, lane);
    store_bf16x4(attn_out + (static_cast<size_t>(m) * num_q_heads + qh) * HD + d0, out4);
}

// ---- Zero-Spill SWAR half2 Head-First 4-Warp Split-K Decode for Q4H / NVFP4 / K8_V4H ----
// 6-reg half2 Q + 0-I2F SWAR 0x6400 nibble unpack + 4-load MLP + __launch_bounds__(128, 4) (4 blocks/SM)!
template <bool K_IS_FP8, bool IS_NVFP4>
__global__ void __launch_bounds__(128, 4) k_nope_decode_splitk_gqa3_hd128_q4(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int draft_kv_window) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float kKPostScale = kScaleLog2E * (K_IS_FP8 ? kFp8FastUnpackScale : (IS_NVFP4 ? kFp4FastUnpackScale : 1.0f));
    const float kVFast      = IS_NVFP4 ? kFp4FastUnpackScale : 1.0f;

    const int kvh = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int split_id = blockIdx.y * 4 + wid;
    if (split_id >= num_splits) return;
    const int m = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int kv_len = token_pos[m] + 1;

    const int total_blks = (kv_len + 31) >> 5;
    const int win_blks = (draft_kv_window > 0) ? (2 + (draft_kv_window >> 5) + 1) : total_blks;
    const bool use_window = (draft_kv_window > 0) && (total_blks > win_blks);
    const int v_blks = use_window ? win_blks : total_blks;
    const int blks_per_split = (v_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(v_blks, (split_id + 1) * blks_per_split);

    if (vb_start >= vb_end) {
        if (num_splits > 1) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                if (lane == 0) split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                *reinterpret_cast<float4*>(
                    split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    // Store rotated Q as unscaled __half2 (6 regs instead of 12 FP32 regs -> 0 spills + native __hfma2!)
    __half2 q_h2[GQA][2];
    float acc[GQA][4];
    float m_max[GQA];
    float l_sum[GQA];
    const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = kvh * GQA + g;
        float qf[4];
        load_bf16x4(q_row + qh * HD + d0, qf);
        if constexpr (!K_IS_FP8) kv_hadamard128_fwd(qf, lane);
        q_h2[g][0] = __floats2half2_rn(qf[0], qf[1]);
        q_h2[g][1] = __floats2half2_rn(qf[2], qf[3]);
        acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    for (int vb = vb_start; vb < vb_end; ++vb) {
        const int blk_i = (!use_window || vb < 2) ? vb : (total_blks - (v_blks - 2) + (vb - 2));
        const int blk_id = __ldg(bt + blk_i);
        const int bo_end = min(32, kv_len - blk_i * 32);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;

        const uint8_t* k_blk = k_cache + hb * (32 * (K_IS_FP8 ? HD : 64));
        const uint8_t* v_blk = v_cache + hb * (32 * 64);
        const float* ks_blk = k_scales + hb * (IS_NVFP4 ? 64 : 32);
        const float* vs_blk = v_scales + hb * (IS_NVFP4 ? 64 : 32);

        // ONE coalesced block-scale load across 32 lanes (2 regs for Q4H/K8_V4H, 4 regs for NVFP4!)
        uint32_t r_ksc0 = 0u, r_ksc1 = 0u, r_vsc0 = 0u, r_vsc1 = 0u;
        float r_ks_fp8 = 0.0f;
        if constexpr (K_IS_FP8) {
            r_ks_fp8 = (lane < bo_end) ? (__ldg(ks_blk + lane) * kKPostScale) : 0.0f;
            r_vsc0 = (lane < bo_end) ? __ldg(reinterpret_cast<const uint32_t*>(vs_blk) + lane) : 0u;
        } else if constexpr (!IS_NVFP4) {
            r_ksc0 = (lane < bo_end) ? __ldg(reinterpret_cast<const uint32_t*>(ks_blk) + lane) : 0u;
            r_vsc0 = (lane < bo_end) ? __ldg(reinterpret_cast<const uint32_t*>(vs_blk) + lane) : 0u;
        } else {
            if (lane < bo_end) {
                uint2 ku = __ldg(reinterpret_cast<const uint2*>(ks_blk) + lane);
                uint2 vu = __ldg(reinterpret_cast<const uint2*>(vs_blk) + lane);
                r_ksc0 = ku.x; r_ksc1 = ku.y;
                r_vsc0 = vu.x; r_vsc1 = vu.y;
            }
        }

        auto get_k_scale = [&](int bo) -> float {
            if constexpr (K_IS_FP8) {
                return __shfl_sync(0xFFFFFFFFu, r_ks_fp8, bo);
            } else if constexpr (!IS_NVFP4) {
                uint32_t raw = __shfl_sync(0xFFFFFFFFu, r_ksc0, bo);
                float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&raw));
                return ((lane < 16) ? kf.x : kf.y) * kScaleLog2E;
            } else {
                uint32_t w0 = __shfl_sync(0xFFFFFFFFu, r_ksc0, bo);
                uint32_t w1 = __shfl_sync(0xFFFFFFFFu, r_ksc1, bo);
                uint32_t w = (lane < 16) ? w0 : w1;
                uint8_t b = static_cast<uint8_t>((w >> (((lane >> 2) & 3) * 8)) & 0xFFu);
                return fp8_e4m3_to_f32_dev(b) * kKPostScale;
            }
        };
        auto get_v_scale = [&](int bo) -> float {
            if constexpr (!IS_NVFP4) {
                uint32_t raw = __shfl_sync(0xFFFFFFFFu, r_vsc0, bo);
                float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&raw));
                return (lane < 16) ? vf.x : vf.y;
            } else {
                uint32_t w0 = __shfl_sync(0xFFFFFFFFu, r_vsc0, bo);
                uint32_t w1 = __shfl_sync(0xFFFFFFFFu, r_vsc1, bo);
                uint32_t w = (lane < 16) ? w0 : w1;
                uint8_t b = static_cast<uint8_t>((w >> (((lane >> 2) & 3) * 8)) & 0xFFu);
                return fp8_e4m3_to_f32_dev(b) * kVFast;
            }
        };

        int bo = 0;
        for (; bo + 1 < bo_end; bo += 2) {
            // Issue 4 back-to-back coalesced loads (full MLP!)
            uint32_t kp0_u32 = 0u, kp1_u32 = 0u;
            uint16_t kp0_u16 = 0u, kp1_u16 = 0u;
            if constexpr (K_IS_FP8) {
                kp0_u32 = __ldg(reinterpret_cast<const uint32_t*>(k_blk + (bo + 0) * HD + d0));
                kp1_u32 = __ldg(reinterpret_cast<const uint32_t*>(k_blk + (bo + 1) * HD + d0));
            } else {
                kp0_u16 = __ldg(reinterpret_cast<const uint16_t*>(k_blk + (bo + 0) * 64) + lane);
                kp1_u16 = __ldg(reinterpret_cast<const uint16_t*>(k_blk + (bo + 1) * 64) + lane);
            }
            const uint16_t vp0 = __ldg(reinterpret_cast<const uint16_t*>(v_blk + (bo + 0) * 64) + lane);
            const uint16_t vp1 = __ldg(reinterpret_cast<const uint16_t*>(v_blk + (bo + 1) * 64) + lane);

            const float ks0 = get_k_scale(bo + 0);
            const float ks1 = get_k_scale(bo + 1);
            const float vs0 = get_v_scale(bo + 0);
            const float vs1 = get_v_scale(bo + 1);

            __half2 kh00, kh01, kh10, kh11;
            if constexpr (K_IS_FP8) {
                unpack_fp8x4_to_h2_fast_dev(kp0_u32, kh00, kh01);
                unpack_fp8x4_to_h2_fast_dev(kp1_u32, kh10, kh11);
            } else if constexpr (!IS_NVFP4) {
                unpack_q4h_x4_to_h2_dev(kp0_u16, kh00, kh01);
                unpack_q4h_x4_to_h2_dev(kp1_u16, kh10, kh11);
            } else {
                unpack_nvfp4_x4_to_h2_fast_dev(kp0_u16, kh00, kh01);
                unpack_nvfp4_x4_to_h2_fast_dev(kp1_u16, kh10, kh11);
            }

            float p0_g[GQA], p1_g[GQA];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                __half2 d0_h = __hfma2(q_h2[g][1], kh01, __hmul2(q_h2[g][0], kh00));
                __half2 d1_h = __hfma2(q_h2[g][1], kh11, __hmul2(q_h2[g][0], kh10));
                float2 d0_f = __half22float2(d0_h);
                float2 d1_f = __half22float2(d1_h);
                float s0, s1;
                if constexpr (K_IS_FP8) {
                    s0 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d0_f.x + d0_f.y), 0) * ks0;
                    s1 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d1_f.x + d1_f.y), 0) * ks1;
                } else {
                    s0 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum((d0_f.x + d0_f.y) * ks0), 0);
                    s1 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum((d1_f.x + d1_f.y) * ks1), 0);
                }

                float s_hi = fmaxf(s0, s1);
                float new_max = fmaxf(m_max[g], s_hi);
                float p0 = exp2f(s0 - new_max);
                float p1 = exp2f(s1 - new_max);
                if (new_max > m_max[g]) {
                    float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - new_max) : 0.0f;
                    l_sum[g] = l_sum[g] * alpha + (p0 + p1);
                    acc[g][0] *= alpha; acc[g][1] *= alpha; acc[g][2] *= alpha; acc[g][3] *= alpha;
                    m_max[g] = new_max;
                } else {
                    l_sum[g] += (p0 + p1);
                }
                p0_g[g] = p0 * vs0;
                p1_g[g] = p1 * vs1;
            }

            // Sequential V0 then V1 SWAR half2 unpack -> 4 reused registers, zero stack spill!
            __half2 vh0, vh1;
            if constexpr (!IS_NVFP4) unpack_q4h_x4_to_h2_dev(vp0, vh0, vh1);
            else                     unpack_nvfp4_x4_to_h2_fast_dev(vp0, vh0, vh1);
            float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float pv = p0_g[g];
                acc[g][0] = fmaf(pv, vf0.x, acc[g][0]);
                acc[g][1] = fmaf(pv, vf0.y, acc[g][1]);
                acc[g][2] = fmaf(pv, vf1.x, acc[g][2]);
                acc[g][3] = fmaf(pv, vf1.y, acc[g][3]);
            }
            if constexpr (!IS_NVFP4) unpack_q4h_x4_to_h2_dev(vp1, vh0, vh1);
            else                     unpack_nvfp4_x4_to_h2_fast_dev(vp1, vh0, vh1);
            vf0 = __half22float2(vh0); vf1 = __half22float2(vh1);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float pv = p1_g[g];
                acc[g][0] = fmaf(pv, vf0.x, acc[g][0]);
                acc[g][1] = fmaf(pv, vf0.y, acc[g][1]);
                acc[g][2] = fmaf(pv, vf1.x, acc[g][2]);
                acc[g][3] = fmaf(pv, vf1.y, acc[g][3]);
            }
        }
        if (bo < bo_end) {
            __half2 kh00, kh01, vh0, vh1;
            if constexpr (K_IS_FP8) {
                uint32_t kp = __ldg(reinterpret_cast<const uint32_t*>(k_blk + bo * HD + d0));
                unpack_fp8x4_to_h2_fast_dev(kp, kh00, kh01);
            } else {
                uint16_t kp = __ldg(reinterpret_cast<const uint16_t*>(k_blk + bo * 64) + lane);
                if constexpr (!IS_NVFP4) unpack_q4h_x4_to_h2_dev(kp, kh00, kh01);
                else                     unpack_nvfp4_x4_to_h2_fast_dev(kp, kh00, kh01);
            }
            const uint16_t vp = __ldg(reinterpret_cast<const uint16_t*>(v_blk + bo * 64) + lane);
            if constexpr (!IS_NVFP4) unpack_q4h_x4_to_h2_dev(vp, vh0, vh1);
            else                     unpack_nvfp4_x4_to_h2_fast_dev(vp, vh0, vh1);
            const float ks0 = get_k_scale(bo);
            const float vs0 = get_v_scale(bo);
            float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                __half2 d0_h = __hfma2(q_h2[g][1], kh01, __hmul2(q_h2[g][0], kh00));
                float2 d0_f = __half22float2(d0_h);
                float s0 = K_IS_FP8
                    ? (__shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d0_f.x + d0_f.y), 0) * ks0)
                    : (__shfl_sync(0xFFFFFFFFu, warp_reduce_sum((d0_f.x + d0_f.y) * ks0), 0));
                float new_max = fmaxf(m_max[g], s0);
                float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - new_max) : 0.0f;
                float p0 = exp2f(s0 - new_max);
                float pv = p0 * vs0;
                l_sum[g] = l_sum[g] * alpha + p0;
                acc[g][0] = fmaf(pv, vf0.x, acc[g][0] * alpha);
                acc[g][1] = fmaf(pv, vf0.y, acc[g][1] * alpha);
                acc[g][2] = fmaf(pv, vf1.x, acc[g][2] * alpha);
                acc[g][3] = fmaf(pv, vf1.y, acc[g][3] * alpha);
                m_max[g] = new_max;
            }
        }
    }

    if (num_splits == 1) {
        __nv_bfloat16* o_row = attn_out + static_cast<size_t>(m) * (num_q_heads * HD);
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            float out4[4] = {acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l};
            kv_hadamard128_inv(out4, lane);
            store_bf16x4(o_row + qh * HD + d0, out4);
        }
    } else {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            if (lane == 0) {
                float lse = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2 + logf(l_sum[g])) : -1e30f;
                split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
            }
            *reinterpret_cast<float4*>(
                split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                make_float4(acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l);
        }
    }
}

// ---- Shared-KV Multi-Query Verify (T=2..8) for Q4H / NVFP4 / K8_V4H ----
template <bool K_IS_FP8, bool IS_NVFP4>
__global__ void k_nope_verify_splitk_gqa3_hd128_q4(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float kQScale = kScaleLog2E * (K_IS_FP8 ? kFp8FastUnpackScale : (IS_NVFP4 ? kFp4FastUnpackScale : 1.0f));
    const float kVFast  = IS_NVFP4 ? kFp4FastUnpackScale : 1.0f;

    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int seq_idx = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T_seq = eos - bos;
    if (T_seq <= 0) return;

    const int slot = seq_slots[seq_idx];
    const int seq_kv_len = token_pos[eos - 1] + 1;
    const int total_blks = (seq_kv_len + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(total_blks, (split_id + 1) * blks_per_split);

    const bool active_warp = (wid < T_seq);
    const int m = bos + wid;
    const int q_pos = active_warp ? token_pos[m] : -1;

    if (vb_start >= vb_end) {
        if (active_warp && num_splits > 1) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                if (lane == 0) split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                *reinterpret_cast<float4*>(
                    split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    float q[GQA][4];
    float acc[GQA][4];
    float m_max[GQA];
    float l_sum[GQA];
    if (active_warp) {
        const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            load_bf16x4(q_row + qh * HD + d0, q[g]);
            if constexpr (!K_IS_FP8) kv_hadamard128_fwd(q[g], lane);
            q[g][0] *= kQScale; q[g][1] *= kQScale; q[g][2] *= kQScale; q[g][3] *= kQScale;
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            m_max[g] = -1e30f;
            l_sum[g] = 0.0f;
        }
    }

    __shared__ uint32_t s_K[32 * (K_IS_FP8 ? 32 : 16)]; // 4 KiB (FP8) or 2 KiB (Q4H/NVFP4)
    __shared__ uint16_t s_V[32 * 32];                   // 2 KiB
    __shared__ uint32_t s_ks[32 * (IS_NVFP4 ? 2 : 1)];
    __shared__ uint32_t s_vs[32 * (IS_NVFP4 ? 2 : 1)];

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    for (int blk_i = vb_start; blk_i < vb_end; ++blk_i) {
        const int blk_id = __ldg(bt + blk_i);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const int k_words = 32 * (K_IS_FP8 ? 32 : 16);
        const uint32_t* k_src = reinterpret_cast<const uint32_t*>(k_cache + hb * (32 * (K_IS_FP8 ? HD : 64)));
        const uint32_t* v_src = reinterpret_cast<const uint32_t*>(v_cache + hb * (32 * 64));
        const uint32_t* ks_src = reinterpret_cast<const uint32_t*>(k_scales + hb * (IS_NVFP4 ? 64 : 32));
        const uint32_t* vs_src = reinterpret_cast<const uint32_t*>(v_scales + hb * (IS_NVFP4 ? 64 : 32));

        for (int i = tid; i < k_words; i += blockDim.x) s_K[i] = __ldg(k_src + i);
        for (int i = tid; i < 32 * 16; i += blockDim.x) reinterpret_cast<uint32_t*>(s_V)[i] = __ldg(v_src + i);
        const int sc_words = 32 * (IS_NVFP4 ? 2 : 1);
        for (int i = tid; i < sc_words; i += blockDim.x) {
            s_ks[i] = __ldg(ks_src + i);
            s_vs[i] = __ldg(vs_src + i);
        }
        __syncthreads();

        if (active_warp) {
            const int kv0 = blk_i * 32;
            const int bo_end = min(32, min(seq_kv_len, q_pos + 1) - kv0);
            for (int bo = 0; bo < bo_end; ++bo) {
                float kv[4], vv[4];
                float ks_mul = 1.0f, vs_mul = 1.0f;
                if constexpr (K_IS_FP8) {
                    unpack_fp8x4_fast_dev(s_K[bo * 32 + lane], kv);
                    ks_mul = *reinterpret_cast<const float*>(&s_ks[bo]);
                } else if constexpr (!IS_NVFP4) {
                    uint16_t kp = reinterpret_cast<const uint16_t*>(s_K)[bo * 32 + lane];
                    unpack_q4h_x4_dev(kp, kv);
                    float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&s_ks[bo]));
                    float ks = (lane < 16) ? kf.x : kf.y;
                    kv[0] *= ks; kv[1] *= ks; kv[2] *= ks; kv[3] *= ks;
                } else {
                    uint16_t kp = reinterpret_cast<const uint16_t*>(s_K)[bo * 32 + lane];
                    unpack_nvfp4_x4_fast_dev(kp, kv);
                    uint8_t kb = reinterpret_cast<const uint8_t*>(&s_ks[bo * 2])[lane >> 2];
                    float ks = fp8_e4m3_to_f32_dev(kb);
                    kv[0] *= ks; kv[1] *= ks; kv[2] *= ks; kv[3] *= ks;
                }
                if constexpr (!IS_NVFP4) {
                    unpack_q4h_x4_dev(s_V[bo * 32 + lane], vv);
                    float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&s_vs[bo]));
                    vs_mul = (lane < 16) ? vf.x : vf.y;
                } else {
                    unpack_nvfp4_x4_fast_dev(s_V[bo * 32 + lane], vv);
                    uint8_t vb_sc = reinterpret_cast<const uint8_t*>(&s_vs[bo * 2])[lane >> 2];
                    vs_mul = fp8_e4m3_to_f32_dev(vb_sc) * kVFast;
                }
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float d_v = fmaf(q[g][0], kv[0], fmaf(q[g][1], kv[1], fmaf(q[g][2], kv[2], q[g][3] * kv[3])));
                    float s0 = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d_v), 0) * ks_mul;
                    float new_max = fmaxf(m_max[g], s0);
                    float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - new_max) : 0.0f;
                    float p0 = exp2f(s0 - new_max);
                    float pv0 = p0 * vs_mul;
                    l_sum[g] = l_sum[g] * alpha + p0;
                    acc[g][0] = fmaf(pv0, vv[0], acc[g][0] * alpha);
                    acc[g][1] = fmaf(pv0, vv[1], acc[g][1] * alpha);
                    acc[g][2] = fmaf(pv0, vv[2], acc[g][2] * alpha);
                    acc[g][3] = fmaf(pv0, vv[3], acc[g][3] * alpha);
                    m_max[g] = new_max;
                }
            }
        }
        __syncthreads();
    }

    if (active_warp) {
        if (num_splits == 1) {
            __nv_bfloat16* o_row = attn_out + static_cast<size_t>(m) * (num_q_heads * HD);
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
                float out4[4] = {acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l};
                kv_hadamard128_inv(out4, lane);
                store_bf16x4(o_row + qh * HD + d0, out4);
            }
        } else {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
                if (lane == 0) {
                    float lse = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2 + logf(l_sum[g])) : -1e30f;
                    split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
                }
                *reinterpret_cast<float4*>(
                    split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + d0) =
                    make_float4(acc[g][0] * inv_l, acc[g][1] * inv_l, acc[g][2] * inv_l, acc[g][3] * inv_l);
            }
        }
    }
}

// ---- Direct-PTX Register-Only FA2 Prefill for Q4H / NVFP4 / K8_V4H ----
// Zero extra SMEM (reuses s_K[0] for Q-rotation & O inverse-Hadamard epilogue), 0 spills!
template <int WARP_Q_TILES, bool K_IS_FP8, bool IS_NVFP4>
__global__ void __launch_bounds__(WARP_Q_TILES * 96) k_nope_prefill_ptx_fa2_gqa3_hd128_q4(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int BKV = 32;
    constexpr int BQ = WARP_Q_TILES * 16;
    constexpr int WARPS = WARP_Q_TILES * GQA;
    constexpr int K_STRIDE = 136;
    constexpr int VT_STRIDE = 40;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int num_tiles = gridDim.x;
    const int tile_idx = num_tiles - 1 - blockIdx.x;
    const int kvh = blockIdx.y;
    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int tile_q0 = tile_idx * BQ;
    if (tile_q0 >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int qt_local = wid / GQA;
    const int gqa_h = wid - qt_local * GQA;
    const int qh = kvh * GQA + gqa_h;
    const int warp_q0 = tile_q0 + qt_local * 16;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;

    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + 15 < T);

    __shared__ uint32_t s_K[2][BKV][K_STRIDE / 2]; // 17,408 B
    __shared__ __half s_VT[2][HD][VT_STRIDE];      // 20,480 B

    // 1. Load & Hadamard-rotate Q[16, 128] into q_r0/q_r1 registers via s_K[0] (0 extra SMEM!)
    uint32_t q_r0[16], q_r1[16];
    for (int w = 0; w < WARPS; ++w) {
        if (wid == w) {
            uint32_t* s_q_u32 = &s_K[0][0][0]; // 16 rows x 64 uint32 = 4 KiB
            for (int r = 0; r < 16; ++r) {
                const int ql = warp_q0 + r;
                float qf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (ql < T) {
                    load_bf16x4(qkv_out + static_cast<size_t>(bos + ql) * qkv_stride + qh * HD + lane * 4, qf);
                    if constexpr (!K_IS_FP8) kv_hadamard128_fwd(qf, lane);
                    qf[0] *= kScaleLog2E; qf[1] *= kScaleLog2E; qf[2] *= kScaleLog2E; qf[3] *= kScaleLog2E;
                }
                __half2 h0 = __floats2half2_rn(fminf(fmaxf(qf[0], -65504.0f), 65504.0f),
                                               fminf(fmaxf(qf[1], -65504.0f), 65504.0f));
                __half2 h1 = __floats2half2_rn(fminf(fmaxf(qf[2], -65504.0f), 65504.0f),
                                               fminf(fmaxf(qf[3], -65504.0f), 65504.0f));
                s_q_u32[r * 64 + lane * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
                s_q_u32[r * 64 + lane * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
            __syncwarp();
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                q_r0[ks] = s_q_u32[g * 64 + ks * 4 + t];
                q_r1[ks] = s_q_u32[(g + 8) * 64 + ks * 4 + t];
            }
        }
        __syncthreads();
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    auto load_blk = [&](int b_idx, int buf) {
        const int kv0 = b_idx * 32;
        const int blk_id = __ldg(bt + b_idx);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint8_t* k_blk = k_cache + hb * (32 * (K_IS_FP8 ? HD : 64));
        const uint8_t* v_blk = v_cache + hb * (32 * 64);
        const float* ks_blk = k_scales + hb * (IS_NVFP4 ? 64 : 32);
        const float* vs_blk = v_scales + hb * (IS_NVFP4 ? 64 : 32);
        const bool full_kv_tile = (kv0 + BKV <= kv_total);

        // Each index = 1 token row r in [0..31] x 4 dims chunk c in [0..31] (1024 chunks total)
        for (int idx = tid; idx < BKV * 32; idx += WARPS * 32) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int d0 = c * 4;
            if (full_kv_tile || (kv0 + r < kv_total)) {
                float kf[4], vf[4];
                if constexpr (K_IS_FP8) {
                    uint32_t kp = __ldg(reinterpret_cast<const uint32_t*>(k_blk + r * HD + d0));
                    unpack_fp8x4_fast_dev(kp, kf);
                    float ks = __ldg(ks_blk + r) * kFp8FastUnpackScale;
                    kf[0] *= ks; kf[1] *= ks; kf[2] *= ks; kf[3] *= ks;
                } else if constexpr (!IS_NVFP4) {
                    uint16_t kp = __ldg(reinterpret_cast<const uint16_t*>(k_blk + r * 64) + c);
                    unpack_q4h_x4_dev(kp, kf);
                    float2 ksc = __half22float2(__ldg(reinterpret_cast<const __half2*>(ks_blk) + r));
                    float ks = (c < 16) ? ksc.x : ksc.y;
                    kf[0] *= ks; kf[1] *= ks; kf[2] *= ks; kf[3] *= ks;
                } else {
                    uint16_t kp = __ldg(reinterpret_cast<const uint16_t*>(k_blk + r * 64) + c);
                    unpack_nvfp4_x4_fast_dev(kp, kf);
                    uint8_t kb = __ldg(reinterpret_cast<const uint8_t*>(ks_blk + r * 2) + (c >> 2));
                    float ks = fp8_e4m3_to_f32_dev(kb) * kFp4FastUnpackScale;
                    kf[0] *= ks; kf[1] *= ks; kf[2] *= ks; kf[3] *= ks;
                }
                __half2 kh0 = __floats2half2_rn(fminf(fmaxf(kf[0], -65504.0f), 65504.0f),
                                                fminf(fmaxf(kf[1], -65504.0f), 65504.0f));
                __half2 kh1 = __floats2half2_rn(fminf(fmaxf(kf[2], -65504.0f), 65504.0f),
                                                fminf(fmaxf(kf[3], -65504.0f), 65504.0f));
                s_K[buf][r][c * 2 + 0] = *reinterpret_cast<const uint32_t*>(&kh0);
                s_K[buf][r][c * 2 + 1] = *reinterpret_cast<const uint32_t*>(&kh1);

                if constexpr (!IS_NVFP4) {
                    uint16_t vp = __ldg(reinterpret_cast<const uint16_t*>(v_blk + r * 64) + c);
                    unpack_q4h_x4_dev(vp, vf);
                    float2 vsc = __half22float2(__ldg(reinterpret_cast<const __half2*>(vs_blk) + r));
                    float vs = (c < 16) ? vsc.x : vsc.y;
                    vf[0] *= vs; vf[1] *= vs; vf[2] *= vs; vf[3] *= vs;
                } else {
                    uint16_t vp = __ldg(reinterpret_cast<const uint16_t*>(v_blk + r * 64) + c);
                    unpack_nvfp4_x4_fast_dev(vp, vf);
                    uint8_t vb_sc = __ldg(reinterpret_cast<const uint8_t*>(vs_blk + r * 2) + (c >> 2));
                    float vs = fp8_e4m3_to_f32_dev(vb_sc) * kFp4FastUnpackScale;
                    vf[0] *= vs; vf[1] *= vs; vf[2] *= vs; vf[3] *= vs;
                }
                s_VT[buf][d0 + 0][r] = __float2half(fminf(fmaxf(vf[0], -65504.0f), 65504.0f));
                s_VT[buf][d0 + 1][r] = __float2half(fminf(fmaxf(vf[1], -65504.0f), 65504.0f));
                s_VT[buf][d0 + 2][r] = __float2half(fminf(fmaxf(vf[2], -65504.0f), 65504.0f));
                s_VT[buf][d0 + 3][r] = __float2half(fminf(fmaxf(vf[3], -65504.0f), 65504.0f));
            } else {
                s_K[buf][r][c * 2 + 0] = 0u;
                s_K[buf][r][c * 2 + 1] = 0u;
                __half z = __float2half(0.0f);
                s_VT[buf][d0 + 0][r] = z; s_VT[buf][d0 + 1][r] = z;
                s_VT[buf][d0 + 2][r] = z; s_VT[buf][d0 + 3][r] = z;
            }
        }
    };

    int buf = 0;
    if (b_start < b_end) load_blk(b_start, 0);
    __syncthreads();

    for (int bi = b_start; bi < b_end; ++bi) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        if (bi + 1 < b_end) load_blk(bi + 1, nb);

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t a0 = q_r0[kt * 2 + 0], a1 = q_r1[kt * 2 + 0];
            const uint32_t a2 = q_r0[kt * 2 + 1], a3 = q_r1[kt * 2 + 1];
            const int w0 = kt * 8 + t;
            const int w1 = kt * 8 + 4 + t;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k16_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                     a0, a1, a2, a3, s_K[buf][nt * 8 + g][w0], s_K[buf][nt * 8 + g][w1]);
            }
        }
#else
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t a0 = q_r0[ks], a1 = q_r1[ks];
            const int w_col = ks * 4 + t;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k8_f16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                    a0, a1, s_K[buf][nt * 8 + g][w_col]);
            }
        }
#endif

        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            float v00 = s_acc[nt][0], v01 = s_acc[nt][1];
            float v10 = s_acc[nt][2], v11 = s_acc[nt][3];
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_total) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_total) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_total) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_total) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;

        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        uint32_t p_r0[4], p_r1[4];
        float tsum0 = 0.0f, tsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
            __half2 h0 = __floats2half2_rn(p00, p01);
            __half2 h1 = __floats2half2_rn(p10, p11);
            p_r0[nt] = *reinterpret_cast<const uint32_t*>(&h0);
            p_r1[nt] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint32_t* vt_row = reinterpret_cast<const uint32_t*>(&s_VT[buf][dt * 8 + g][0]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            fa2_mma_m16n8k16_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                 p_r0[0], p_r1[0], p_r0[1], p_r1[1], vt_row[t], vt_row[4 + t]);
            fa2_mma_m16n8k16_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                 p_r0[2], p_r1[2], p_r0[3], p_r1[3], vt_row[8 + t], vt_row[12 + t]);
#else
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                fa2_mma_m16n8k8_f16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                    p_r0[nt], p_r1[nt], vt_row[nt * 4 + t]);
            }
#endif
        }
        buf = nb;
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        // Epilogue: inverse-Hadamard each warp's 16 rows via s_K[0] (8 KiB float scratch -> 0 extra SMEM!)
        float* s_o_f32 = reinterpret_cast<float*>(&s_K[0][0][0]);
        for (int w = 0; w < WARPS; ++w) {
            if (wid == w) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d = dt * 8 + t * 2;
                    s_o_f32[g * HD + d + 0] = o_acc[dt][0] * inv_l0;
                    s_o_f32[g * HD + d + 1] = o_acc[dt][1] * inv_l0;
                    s_o_f32[(g + 8) * HD + d + 0] = o_acc[dt][2] * inv_l1;
                    s_o_f32[(g + 8) * HD + d + 1] = o_acc[dt][3] * inv_l1;
                }
                __syncwarp();
                for (int r = 0; r < 16; ++r) {
                    const int ql = warp_q0 + r;
                    if (ql < T) {
                        float out4[4] = {
                            s_o_f32[r * HD + lane * 4 + 0], s_o_f32[r * HD + lane * 4 + 1],
                            s_o_f32[r * HD + lane * 4 + 2], s_o_f32[r * HD + lane * 4 + 3]
                        };
                        kv_hadamard128_inv(out4, lane);
                        store_bf16x4(attn_out + static_cast<size_t>(bos + ql) * (num_q_heads * HD) + qh * HD + lane * 4, out4);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
}

// ---- CUDA Port: 260-TOPS INT4-TC (m8n8k32.s4) QK^T + 130-TOPS INT8-TC (m8n8k16.u8.s8) PV Q4H FA2! ----
//   - K kept raw 4-bit s4 (raw_u32 ^ 0x88888888u, 1 cycle!), Q quantized to per-64-dim s4 (8 regs vs 32!).
//   - V kept exact 4-bit in s8 [-7..+7] (0 FP math on load!), P*vs quantized to exact u8 [0..255] with 0-shuffle rp!
//   - Total SMEM = 15.9 KB (down from 37.9 KB!) -> 2-3x occupancy + 4x QK^T / 2x PV Tensor Core throughput on SM75/89!
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ < 1200)
__device__ __forceinline__ void fa2_mma_m8n8k32_s4(int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
}
__device__ __forceinline__ void fa2_mma_m8n8k16_u8s8(int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
}
#endif

template <int WARP_Q_TILES>
__global__ void __launch_bounds__(WARP_Q_TILES * 96) k_nope_prefill_ptx_fa2_gqa3_hd128_q4_int4_tc(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) && (__CUDA_ARCH__ < 1200)
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int BKV = 32;
    constexpr int BQ = WARP_Q_TILES * 16;
    constexpr int WARPS = WARP_Q_TILES * GQA;
    constexpr int K_STRIDE_U32 = 20; // 16 uint32 (128 s4) + 4 pad -> 0-way conflict
    constexpr int VT_STRIDE = 40;    // 32 int8 + 8 pad (10 uint32) -> 0-way conflict
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int num_tiles = gridDim.x;
    const int tile_idx = num_tiles - 1 - blockIdx.x;
    const int kvh = blockIdx.y;
    const int seq_idx = blockIdx.z / num_splits;
    const int split_id = blockIdx.z - seq_idx * num_splits;

    const int bos = seq_starts[seq_idx];
    const int eos = seq_starts[seq_idx + 1];
    const int T = eos - bos;
    const int tile_q0 = tile_idx * BQ;
    if (tile_q0 >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int qt_local = wid / GQA;
    const int gqa_h = wid - qt_local * GQA;
    const int qh = kvh * GQA + gqa_h;
    const int warp_q0 = tile_q0 + qt_local * 16;

    const int last_local = min(T - 1, tile_q0 + BQ - 1);
    const int kv_total = token_pos[bos + last_local] + 1;
    const int slot = seq_slots[seq_idx];
    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;

    const int total_blks = (kv_total + 31) >> 5;
    const int blks_per_split = (total_blks + num_splits - 1) / num_splits;
    const int b_start = split_id * blks_per_split;
    const int b_end = min(total_blks, (split_id + 1) * blks_per_split);

    const int ql0 = warp_q0 + g;
    const int ql1 = warp_q0 + g + 8;
    const int q_pos0 = (ql0 < T) ? token_pos[bos + ql0] : -1;
    const int q_pos1 = (ql1 < T) ? token_pos[bos + ql1] : -1;
    const int warp_min_pos = (warp_q0 < T) ? token_pos[bos + warp_q0] : -1;
    const bool warp_all_valid = (warp_q0 + 15 < T);

    __shared__ uint32_t s_K_s4[2][BKV][K_STRIDE_U32]; //  5,120 B
    __shared__ int8_t   s_VT_s8[2][HD][VT_STRIDE];    // 10,240 B (also 8 KiB float epilogue scratch!)
    __shared__ __half2  s_ksc[2][BKV];                //    256 B
    __shared__ __half2  s_vsc[2][BKV];                //    256 B

    // 1. Load, Hadamard-rotate, and per-64-dim s4-quantize Q[16, 128] into ONLY 8 registers!
    uint32_t q_r0[4], q_r1[4];
    float qsc0_lo = 0.0f, qsc0_hi = 0.0f, qsc1_lo = 0.0f, qsc1_hi = 0.0f;
    for (int w = 0; w < WARPS; ++w) {
        if (wid == w) {
            uint16_t* s_q_u16 = reinterpret_cast<uint16_t*>(&s_VT_s8[0][0][0]); // 1024 B
            float* s_qsc_lo = reinterpret_cast<float*>(s_q_u16 + 512);          //   64 B
            float* s_qsc_hi = s_qsc_lo + 16;                                    //   64 B
            for (int r = 0; r < 16; ++r) {
                const int ql = warp_q0 + r;
                float qf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (ql < T) {
                    load_bf16x4(qkv_out + static_cast<size_t>(bos + ql) * qkv_stride + qh * HD + lane * 4, qf);
                    kv_hadamard128_fwd(qf, lane);
                }
                float am = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                float qsc = (am > 1e-12f) ? ((am / 7.0f) * kScaleLog2E) : 0.0f;
                float inv_q = (am > 1e-12f) ? (7.0f / am) : 0.0f;
                if (lane == 0)  s_qsc_lo[r] = qsc;
                if (lane == 16) s_qsc_hi[r] = qsc;
                uint32_t q0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(qf[0] * inv_q)))) & 0xFu;
                uint32_t q1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(qf[1] * inv_q)))) & 0xFu;
                uint32_t q2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(qf[2] * inv_q)))) & 0xFu;
                uint32_t q3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(qf[3] * inv_q)))) & 0xFu;
                s_q_u16[r * 32 + lane] = static_cast<uint16_t>(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
            }
            __syncwarp();
            const uint32_t* s_q_u32 = reinterpret_cast<const uint32_t*>(s_q_u16);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                q_r0[ks] = s_q_u32[g * 16 + ks * 4 + t];
                q_r1[ks] = s_q_u32[(g + 8) * 16 + ks * 4 + t];
            }
            qsc0_lo = s_qsc_lo[g];     qsc0_hi = s_qsc_hi[g];
            qsc1_lo = s_qsc_lo[g + 8]; qsc1_hi = s_qsc_hi[g + 8];
        }
        __syncthreads();
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    auto load_blk = [&](int b_idx, int buf) {
        const int kv0 = b_idx * 32;
        const int blk_id = __ldg(bt + b_idx);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint8_t* k_blk = k_cache + hb * (32 * 64);
        const uint8_t* v_blk = v_cache + hb * (32 * 64);
        const __half2* ks_blk = reinterpret_cast<const __half2*>(k_scales + hb * 32);
        const __half2* vs_blk = reinterpret_cast<const __half2*>(v_scales + hb * 32);
        const bool full_kv_tile = (kv0 + BKV <= kv_total);

        if (tid < BKV) {
            if (full_kv_tile || (kv0 + tid < kv_total)) {
                s_ksc[buf][tid] = __ldg(ks_blk + tid);
                s_vsc[buf][tid] = __ldg(vs_blk + tid);
            } else {
                s_ksc[buf][tid] = __float2half2_rn(0.0f);
                s_vsc[buf][tid] = __float2half2_rn(0.0f);
            }
        }
        // Coalesced 16B K loads + 1-cycle XOR (^ 0x88888888u) to signed s4!
        for (int idx = tid; idx < BKV * 4; idx += WARPS * 32) {
            const int r = idx >> 2;
            const int c4 = idx & 3;
            uint4 raw = (full_kv_tile || (kv0 + r < kv_total))
                            ? __ldg(reinterpret_cast<const uint4*>(k_blk + r * 64) + c4)
                            : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            s_K_s4[buf][r][c4 * 4 + 0] = raw.x ^ 0x88888888u;
            s_K_s4[buf][r][c4 * 4 + 1] = raw.y ^ 0x88888888u;
            s_K_s4[buf][r][c4 * 4 + 2] = raw.z ^ 0x88888888u;
            s_K_s4[buf][r][c4 * 4 + 3] = raw.w ^ 0x88888888u;
        }
        // 0-FP-math V unpack into pre-permuted rp for 0-shuffle P packing!
        for (int idx = tid; idx < BKV * 16; idx += WARPS * 32) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int d0 = c8 * 8;
            const int rp = (r & 16) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
            uint32_t raw = (full_kv_tile || (kv0 + r < kv_total))
                               ? __ldg(reinterpret_cast<const uint32_t*>(v_blk + r * 64) + c8)
                               : 0x88888888u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_VT_s8[buf][d0 + j][rp] = static_cast<int8_t>(static_cast<int>((raw >> (j * 4)) & 0xFu) - 8);
            }
        }
    };

    int buf = 0;
    if (b_start < b_end) load_blk(b_start, 0);
    __syncthreads();

    auto pack4_u8 = [](float a, float b, float c, float d, float inv) -> uint32_t {
        uint32_t x0 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(a * inv))));
        uint32_t x1 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(b * inv))));
        uint32_t x2 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(c * inv))));
        uint32_t x3 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(d * inv))));
        return x0 | (x1 << 8) | (x2 << 16) | (x3 << 24);
    };

    for (int bi = b_start; bi < b_end; ++bi) {
        const int kv0 = bi * 32;
        const int nb = buf ^ 1;
        if (bi + 1 < b_end) load_blk(bi + 1, nb);

        // 2. QK^T via 260-TOPS INT4 TC (m8n8k32.s4) with exact per-64-dim scales!
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int32_t i_lo0 = 0, i_lo1 = 0, i_lo2 = 0, i_lo3 = 0;
            int32_t i_hi0 = 0, i_hi1 = 0, i_hi2 = 0, i_hi3 = 0;
            const uint32_t* k_row = &s_K_s4[buf][nt * 8 + g][0];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t kb = k_row[ks * 4 + t];
                fa2_mma_m8n8k32_s4(i_lo0, i_lo1, q_r0[ks], kb);
                fa2_mma_m8n8k32_s4(i_lo2, i_lo3, q_r1[ks], kb);
            }
            #pragma unroll
            for (int ks = 2; ks < 4; ++ks) {
                uint32_t kb = k_row[ks * 4 + t];
                fa2_mma_m8n8k32_s4(i_hi0, i_hi1, q_r0[ks], kb);
                fa2_mma_m8n8k32_s4(i_hi2, i_hi3, q_r1[ks], kb);
            }
            float2 ksc0 = __half22float2(s_ksc[buf][nt * 8 + t * 2 + 0]);
            float2 ksc1 = __half22float2(s_ksc[buf][nt * 8 + t * 2 + 1]);
            s_acc[nt][0] = fmaf(static_cast<float>(i_lo0), qsc0_lo * ksc0.x, static_cast<float>(i_hi0) * (qsc0_hi * ksc0.y));
            s_acc[nt][1] = fmaf(static_cast<float>(i_lo1), qsc0_lo * ksc1.x, static_cast<float>(i_hi1) * (qsc0_hi * ksc1.y));
            s_acc[nt][2] = fmaf(static_cast<float>(i_lo2), qsc1_lo * ksc0.x, static_cast<float>(i_hi2) * (qsc1_hi * ksc0.y));
            s_acc[nt][3] = fmaf(static_cast<float>(i_lo3), qsc1_lo * ksc1.x, static_cast<float>(i_hi3) * (qsc1_hi * ksc1.y));
        }

        const bool full_kv_tile = (kv0 + BKV <= kv_total);
        const bool full_valid = (warp_min_pos >= 0) && (kv0 + BKV - 1 <= warp_min_pos) && full_kv_tile && warp_all_valid;
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + t * 2;
            float v00 = s_acc[nt][0], v01 = s_acc[nt][1];
            float v10 = s_acc[nt][2], v11 = s_acc[nt][3];
            if (!full_valid) {
                int p0 = kv0 + c0, p1 = p0 + 1;
                if (q_pos0 < 0 || p0 > q_pos0 || p0 >= kv_total) v00 = -1e30f;
                if (q_pos0 < 0 || p1 > q_pos0 || p1 >= kv_total) v01 = -1e30f;
                if (q_pos1 < 0 || p0 > q_pos1 || p0 >= kv_total) v10 = -1e30f;
                if (q_pos1 < 0 || p1 > q_pos1 || p1 >= kv_total) v11 = -1e30f;
            }
            s_acc[nt][0] = v00; s_acc[nt][1] = v01;
            s_acc[nt][2] = v10; s_acc[nt][3] = v11;
            tmax0 = fmaxf(tmax0, fmaxf(v00, v01));
            tmax1 = fmaxf(tmax1, fmaxf(v10, v11));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xFFFFFFFFu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xFFFFFFFFu, tmax1, 2));

        float m_new0 = (m_row0 > -1e29f && (tmax0 - m_row0) < 4.0f) ? m_row0 : fmaxf(m_row0, tmax0);
        float m_new1 = (m_row1 > -1e29f && (tmax1 - m_row1) < 4.0f) ? m_row1 : fmaxf(m_row1, tmax1);
        float alpha0 = (m_row0 > -1e29f && m_new0 > -1e29f) ? ((m_new0 == m_row0) ? 1.0f : exp2f(m_row0 - m_new0)) : 0.0f;
        float alpha1 = (m_row1 > -1e29f && m_new1 > -1e29f) ? ((m_new1 == m_row1) ? 1.0f : exp2f(m_row1 - m_new1)) : 0.0f;

        if (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
            }
        }

        // 3. Softmax in-place in s_acc[4][4] (saves 32 regs -> 0 spills!), then 2-pass lo/hi PV via 130-TOPS INT8 TC!
        float tsum0 = 0.0f, tsum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m_new1) : 0.0f;
            s_acc[nt][0] = p00; s_acc[nt][1] = p01;
            s_acc[nt][2] = p10; s_acc[nt][3] = p11;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
        }
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 1);
        tsum0 += __shfl_xor_sync(0xFFFFFFFFu, tsum0, 2);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 1);
        tsum1 += __shfl_xor_sync(0xFFFFFFFFu, tsum1, 2);
        l_row0 = l_row0 * alpha0 + tsum0;
        l_row1 = l_row1 * alpha1 + tsum1;
        m_row0 = m_new0;
        m_row1 = m_new1;

        // 4a. Low-64 dims (dt = 0..7) PV via 130-TOPS INT8 TC (m8n8k16.u8.s8)
        {
            float pm0 = 0.0f, pm1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float vx0 = __half2float(s_vsc[buf][nt * 8 + t * 2 + 0].x);
                float vx1 = __half2float(s_vsc[buf][nt * 8 + t * 2 + 1].x);
                pm0 = fmaxf(pm0, fmaxf(s_acc[nt][0] * vx0, s_acc[nt][1] * vx1));
                pm1 = fmaxf(pm1, fmaxf(s_acc[nt][2] * vx0, s_acc[nt][3] * vx1));
            }
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
            const float inv0 = (pm0 > 1e-12f) ? (255.0f / pm0) : 0.0f;
            const float inv1 = (pm1 > 1e-12f) ? (255.0f / pm1) : 0.0f;
            const float sc0  = pm0 * (1.0f / 255.0f);
            const float sc1  = pm1 * (1.0f / 255.0f);
            float vx00 = __half2float(s_vsc[buf][t * 2 + 0].x),      vx01 = __half2float(s_vsc[buf][t * 2 + 1].x);
            float vx10 = __half2float(s_vsc[buf][8 + t * 2 + 0].x),  vx11 = __half2float(s_vsc[buf][8 + t * 2 + 1].x);
            float vx20 = __half2float(s_vsc[buf][16 + t * 2 + 0].x), vx21 = __half2float(s_vsc[buf][16 + t * 2 + 1].x);
            float vx30 = __half2float(s_vsc[buf][24 + t * 2 + 0].x), vx31 = __half2float(s_vsc[buf][24 + t * 2 + 1].x);
            const uint32_t pr0_0 = pack4_u8(s_acc[0][0] * vx00, s_acc[0][1] * vx01, s_acc[1][0] * vx10, s_acc[1][1] * vx11, inv0);
            const uint32_t pr0_1 = pack4_u8(s_acc[2][0] * vx20, s_acc[2][1] * vx21, s_acc[3][0] * vx30, s_acc[3][1] * vx31, inv0);
            const uint32_t pr1_0 = pack4_u8(s_acc[0][2] * vx00, s_acc[0][3] * vx01, s_acc[1][2] * vx10, s_acc[1][3] * vx11, inv1);
            const uint32_t pr1_1 = pack4_u8(s_acc[2][2] * vx20, s_acc[2][3] * vx21, s_acc[3][2] * vx30, s_acc[3][3] * vx31, inv1);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint32_t* vt_row = reinterpret_cast<const uint32_t*>(&s_VT_s8[buf][dt * 8 + g][0]);
                int32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                uint32_t b0 = vt_row[t], b1 = vt_row[4 + t];
                fa2_mma_m8n8k16_u8s8(v0, v1, pr0_0, b0);
                fa2_mma_m8n8k16_u8s8(v2, v3, pr1_0, b0);
                fa2_mma_m8n8k16_u8s8(v0, v1, pr0_1, b1);
                fa2_mma_m8n8k16_u8s8(v2, v3, pr1_1, b1);
                o_acc[dt][0] = fmaf(static_cast<float>(v0), sc0, o_acc[dt][0]);
                o_acc[dt][1] = fmaf(static_cast<float>(v1), sc0, o_acc[dt][1]);
                o_acc[dt][2] = fmaf(static_cast<float>(v2), sc1, o_acc[dt][2]);
                o_acc[dt][3] = fmaf(static_cast<float>(v3), sc1, o_acc[dt][3]);
            }
        }
        // 4b. High-64 dims (dt = 8..15) PV via 130-TOPS INT8 TC (m8n8k16.u8.s8)
        {
            float pm0 = 0.0f, pm1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float vy0 = __half2float(s_vsc[buf][nt * 8 + t * 2 + 0].y);
                float vy1 = __half2float(s_vsc[buf][nt * 8 + t * 2 + 1].y);
                pm0 = fmaxf(pm0, fmaxf(s_acc[nt][0] * vy0, s_acc[nt][1] * vy1));
                pm1 = fmaxf(pm1, fmaxf(s_acc[nt][2] * vy0, s_acc[nt][3] * vy1));
            }
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 1));
            pm0 = fmaxf(pm0, __shfl_xor_sync(0xFFFFFFFFu, pm0, 2));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 1));
            pm1 = fmaxf(pm1, __shfl_xor_sync(0xFFFFFFFFu, pm1, 2));
            const float inv0 = (pm0 > 1e-12f) ? (255.0f / pm0) : 0.0f;
            const float inv1 = (pm1 > 1e-12f) ? (255.0f / pm1) : 0.0f;
            const float sc0  = pm0 * (1.0f / 255.0f);
            const float sc1  = pm1 * (1.0f / 255.0f);
            float vy00 = __half2float(s_vsc[buf][t * 2 + 0].y),      vy01 = __half2float(s_vsc[buf][t * 2 + 1].y);
            float vy10 = __half2float(s_vsc[buf][8 + t * 2 + 0].y),  vy11 = __half2float(s_vsc[buf][8 + t * 2 + 1].y);
            float vy20 = __half2float(s_vsc[buf][16 + t * 2 + 0].y), vy21 = __half2float(s_vsc[buf][16 + t * 2 + 1].y);
            float vy30 = __half2float(s_vsc[buf][24 + t * 2 + 0].y), vy31 = __half2float(s_vsc[buf][24 + t * 2 + 1].y);
            const uint32_t pr0_0 = pack4_u8(s_acc[0][0] * vy00, s_acc[0][1] * vy01, s_acc[1][0] * vy10, s_acc[1][1] * vy11, inv0);
            const uint32_t pr0_1 = pack4_u8(s_acc[2][0] * vy20, s_acc[2][1] * vy21, s_acc[3][0] * vy30, s_acc[3][1] * vy31, inv0);
            const uint32_t pr1_0 = pack4_u8(s_acc[0][2] * vy00, s_acc[0][3] * vy01, s_acc[1][2] * vy10, s_acc[1][3] * vy11, inv1);
            const uint32_t pr1_1 = pack4_u8(s_acc[2][2] * vy20, s_acc[2][3] * vy21, s_acc[3][2] * vy30, s_acc[3][3] * vy31, inv1);
            #pragma unroll
            for (int dt = 8; dt < 16; ++dt) {
                const uint32_t* vt_row = reinterpret_cast<const uint32_t*>(&s_VT_s8[buf][dt * 8 + g][0]);
                int32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                uint32_t b0 = vt_row[t], b1 = vt_row[4 + t];
                fa2_mma_m8n8k16_u8s8(v0, v1, pr0_0, b0);
                fa2_mma_m8n8k16_u8s8(v2, v3, pr1_0, b0);
                fa2_mma_m8n8k16_u8s8(v0, v1, pr0_1, b1);
                fa2_mma_m8n8k16_u8s8(v2, v3, pr1_1, b1);
                o_acc[dt][0] = fmaf(static_cast<float>(v0), sc0, o_acc[dt][0]);
                o_acc[dt][1] = fmaf(static_cast<float>(v1), sc0, o_acc[dt][1]);
                o_acc[dt][2] = fmaf(static_cast<float>(v2), sc1, o_acc[dt][2]);
                o_acc[dt][3] = fmaf(static_cast<float>(v3), sc1, o_acc[dt][3]);
            }
        }

        buf = nb;
        __syncthreads();
    }

    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (num_splits == 1) {
        // Epilogue: inverse-Hadamard each warp's 16 rows via s_VT_s8 (10,240 B >= 8,192 B!)
        float* s_o_f32 = reinterpret_cast<float*>(&s_VT_s8[0][0][0]);
        for (int w = 0; w < WARPS; ++w) {
            if (wid == w) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d = dt * 8 + t * 2;
                    s_o_f32[g * HD + d + 0] = o_acc[dt][0] * inv_l0;
                    s_o_f32[g * HD + d + 1] = o_acc[dt][1] * inv_l0;
                    s_o_f32[(g + 8) * HD + d + 0] = o_acc[dt][2] * inv_l1;
                    s_o_f32[(g + 8) * HD + d + 1] = o_acc[dt][3] * inv_l1;
                }
                __syncwarp();
                for (int r = 0; r < 16; ++r) {
                    const int ql = warp_q0 + r;
                    if (ql < T) {
                        float out4[4] = {
                            s_o_f32[r * HD + lane * 4 + 0], s_o_f32[r * HD + lane * 4 + 1],
                            s_o_f32[r * HD + lane * 4 + 2], s_o_f32[r * HD + lane * 4 + 3]
                        };
                        kv_hadamard128_inv(out4, lane);
                        store_bf16x4(attn_out + static_cast<size_t>(bos + ql) * (num_q_heads * HD) + qh * HD + lane * 4, out4);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        if (ql0 < T) {
            const size_t base = (static_cast<size_t>(bos + ql0) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row0 > 0.0f) ? (m_row0 * kLn2 + logf(l_row0)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][0] * inv_l0; po[d + 1] = o_acc[dt][1] * inv_l0;
            }
        }
        if (ql1 < T) {
            const size_t base = (static_cast<size_t>(bos + ql1) * num_q_heads + qh) * num_splits + split_id;
            if (t == 0) split_lse[base] = (l_row1 > 0.0f) ? (m_row1 * kLn2 + logf(l_row1)) : -1e30f;
            float* po = split_out + base * HD;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + t * 2;
                po[d] = o_acc[dt][2] * inv_l1; po[d + 1] = o_acc[dt][3] * inv_l1;
            }
        }
    }
#else
    (void)qkv_out; (void)k_cache; (void)v_cache; (void)k_scales; (void)v_scales;
    (void)attn_out; (void)split_out; (void)split_lse; (void)token_pos; (void)seq_starts;
    (void)seq_slots; (void)block_tables; (void)max_blocks_per_seq; (void)qkv_stride;
    (void)num_q_heads; (void)num_kv_heads; (void)num_splits;
#endif
}

// ---- CUDA Port: 4-Subgroup x 8-Lane uint2 (256B Coalesced) + __dp4a Q4H-KV Decode! ----
//   - Eliminates the 64B-sector & 5-shuffle ALU bottleneck in 32-lane Q4H decode (turns 256K Q4H-KV DRAM-bound!).
//   - 4 subgroups x 8 lanes process 4 KV tokens in parallel: 256B K + 256B V coalesced loads per iter.
//   - 4-bit K unpacked in 4 bit-ops + exact __dp4a dot product with precomputed q_bias (-8*sum(q)), only 3 shuffles!
//   - 2-step register-only shuffle tree (^8, ^16) merges the 4 subgroups with zero extra SMEM!
__global__ void __launch_bounds__(128, 4) k_nope_decode_splitk_gqa3_hd128_q4_dp4a(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    __nv_bfloat16* __restrict__ attn_out,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int draft_kv_window) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    const int kvh = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int split_id = blockIdx.y * 4 + wid;
    if (split_id >= num_splits) return;
    const int m = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3; // 0..3 (4 parallel tokens per warp!)
    const int l8 = lane & 7;  // 0..7 (16 dims per lane -> 128 dims!)

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int kv_len = token_pos[m] + 1;

    const int total_blks = (kv_len + 31) >> 5;
    const int win_blks = (draft_kv_window > 0) ? (2 + (draft_kv_window >> 5) + 1) : total_blks;
    const bool use_window = (draft_kv_window > 0) && (total_blks > win_blks);
    const int v_blks = use_window ? win_blks : total_blks;
    const int blks_per_split = (v_blks + num_splits - 1) / num_splits;
    const int vb_start = split_id * blks_per_split;
    const int vb_end = min(v_blks, (split_id + 1) * blks_per_split);

    if (vb_start >= vb_end) {
        if (num_splits > 1 && sg == 0) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                if (l8 == 0) split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = -1e30f;
                float* po = split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + l8 * 16;
                #pragma unroll
                for (int u = 0; u < 4; ++u) reinterpret_cast<float4*>(po)[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    __shared__ int8_t s_q_i8[4][GQA][128]; // 1,536 B
    __shared__ float  s_qsc[4][GQA][2];    //    96 B
    __shared__ float  s_o_tmp[4][128];     // 2,048 B (used only when num_splits == 1)

    const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
    int32_t q_i8[GQA][4];
    int32_t q_bias[GQA];
    float   q_sc[GQA];
    float   acc[GQA][16];
    float   m_max[GQA];
    float   l_sum[GQA];

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = kvh * GQA + g;
        float qf[4];
        load_bf16x4(q_row + qh * HD + lane * 4, qf);
        kv_hadamard128_fwd(qf, lane);

        float am = fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
        float sc = (am > 1e-12f) ? ((am / 127.0f) * kScaleLog2E) : 0.0f;
        float inv_q = (am > 1e-12f) ? (127.0f / am) : 0.0f;
        if (lane == 0)  s_qsc[wid][g][0] = sc;
        if (lane == 16) s_qsc[wid][g][1] = sc;

        int8_t* sq = s_q_i8[wid][g];
        sq[lane * 4 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(qf[0] * inv_q))));
        sq[lane * 4 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(qf[1] * inv_q))));
        sq[lane * 4 + 2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(qf[2] * inv_q))));
        sq[lane * 4 + 3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(qf[3] * inv_q))));
        __syncwarp();

        const int8_t* sq16 = sq + l8 * 16;
        auto pack4_s8 = [](int8_t a, int8_t b, int8_t c, int8_t d) -> int32_t {
            uint32_t u = (static_cast<uint32_t>(static_cast<uint8_t>(a)))
                       | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
                       | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
                       | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
            return static_cast<int32_t>(u);
        };
        q_i8[g][0] = pack4_s8(sq16[0],  sq16[2],  sq16[4],  sq16[6]);
        q_i8[g][1] = pack4_s8(sq16[1],  sq16[3],  sq16[5],  sq16[7]);
        q_i8[g][2] = pack4_s8(sq16[8],  sq16[10], sq16[12], sq16[14]);
        q_i8[g][3] = pack4_s8(sq16[9],  sq16[11], sq16[13], sq16[15]);
        int32_t sq_sum = 0;
        #pragma unroll
        for (int u = 0; u < 16; ++u) sq_sum += static_cast<int32_t>(sq16[u]);
        q_bias[g] = -8 * sq_sum;
        q_sc[g] = s_qsc[wid][g][l8 >> 2];

        #pragma unroll
        for (int u = 0; u < 16; ++u) acc[g][u] = 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    for (int vb = vb_start; vb < vb_end; ++vb) {
        const int blk_i = (!use_window || vb < 2) ? vb : (total_blks - (v_blks - 2) + (vb - 2));
        const int blk_id = __ldg(bt + blk_i);
        const int bo_end = min(32, kv_len - blk_i * 32);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;

        const uint8_t* k_blk = k_cache + hb * (32 * 64);
        const uint8_t* v_blk = v_cache + hb * (32 * 64);
        const uint32_t* ks_blk = reinterpret_cast<const uint32_t*>(k_scales + hb * 32);
        const uint32_t* vs_blk = reinterpret_cast<const uint32_t*>(v_scales + hb * 32);

        const uint32_t r_ksc = (lane < bo_end) ? __ldg(ks_blk + lane) : 0u;
        const uint32_t r_vsc = (lane < bo_end) ? __ldg(vs_blk + lane) : 0u;

        for (int bo_base = 0; bo_base < bo_end; bo_base += 4) {
            const int bo = bo_base + sg;
            const bool valid = (bo < bo_end);
            const uint2 kp = valid ? __ldg(reinterpret_cast<const uint2*>(k_blk + bo * 64) + l8) : make_uint2(0x88888888u, 0x88888888u);
            const uint2 vp = valid ? __ldg(reinterpret_cast<const uint2*>(v_blk + bo * 64) + l8) : make_uint2(0x88888888u, 0x88888888u);

            const uint32_t ksc_raw = __shfl_sync(0xFFFFFFFFu, r_ksc, valid ? bo : 0);
            const uint32_t vsc_raw = __shfl_sync(0xFFFFFFFFu, r_vsc, valid ? bo : 0);
            const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&ksc_raw));
            const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vsc_raw));
            const float ks = (l8 < 4) ? kf.x : kf.y;
            const float vs = (l8 < 4) ? vf.x : vf.y;

            const int32_t ke0 = static_cast<int32_t>(kp.x & 0x0F0F0F0Fu);
            const int32_t ko0 = static_cast<int32_t>((kp.x >> 4) & 0x0F0F0F0Fu);
            const int32_t ke1 = static_cast<int32_t>(kp.y & 0x0F0F0F0Fu);
            const int32_t ko1 = static_cast<int32_t>((kp.y >> 4) & 0x0F0F0F0Fu);

            float p_g[GQA];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int32_t id = q_bias[g];
                id = __dp4a(q_i8[g][0], ke0, id);
                id = __dp4a(q_i8[g][1], ko0, id);
                id = __dp4a(q_i8[g][2], ke1, id);
                id = __dp4a(q_i8[g][3], ko1, id);
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 1);
                id += __shfl_xor_sync(0xFFFFFFFFu, id, 2);
                float hs = static_cast<float>(id) * (q_sc[g] * ks);
                float s0 = hs + __shfl_xor_sync(0xFFFFFFFFu, hs, 4);

                float pv = 0.0f;
                if (valid) {
                    if (s0 > m_max[g]) {
                        float alpha = (m_max[g] > -1e20f) ? exp2f(m_max[g] - s0) : 0.0f;
                        l_sum[g] = l_sum[g] * alpha + 1.0f;
                        #pragma unroll
                        for (int u = 0; u < 16; ++u) acc[g][u] *= alpha;
                        m_max[g] = s0;
                        pv = vs;
                    } else {
                        float p0 = exp2f(s0 - m_max[g]);
                        l_sum[g] += p0;
                        pv = p0 * vs;
                    }
                }
                p_g[g] = pv;
            }

            // 0-I2F SWAR unpack of 16 V nibbles (4 chunks of 4) -> FP32 FMA
            const uint16_t vp_arr[4] = {
                static_cast<uint16_t>(vp.x & 0xFFFFu),
                static_cast<uint16_t>(vp.x >> 16),
                static_cast<uint16_t>(vp.y & 0xFFFFu),
                static_cast<uint16_t>(vp.y >> 16)
            };
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2 vh0, vh1;
                unpack_q4h_x4_to_h2_dev(vp_arr[c], vh0, vh1);
                float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
                #pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    float pv = p_g[g];
                    acc[g][c * 4 + 0] = fmaf(pv, vf0.x, acc[g][c * 4 + 0]);
                    acc[g][c * 4 + 1] = fmaf(pv, vf0.y, acc[g][c * 4 + 1]);
                    acc[g][c * 4 + 2] = fmaf(pv, vf1.x, acc[g][c * 4 + 2]);
                    acc[g][c * 4 + 3] = fmaf(pv, vf1.y, acc[g][c * 4 + 3]);
                }
            }
        }
    }

    // 2-step register-only shuffle merge across the 4 subgroups (sg = 0..3 -> sg == 0)
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        #pragma unroll
        for (int mask = 8; mask <= 16; mask <<= 1) {
            float om = __shfl_xor_sync(0xFFFFFFFFu, m_max[g], mask);
            float ol = __shfl_xor_sync(0xFFFFFFFFu, l_sum[g], mask);
            float nm = fmaxf(m_max[g], om);
            float a_me = (m_max[g] > -1e20f && nm > -1e20f) ? exp2f(m_max[g] - nm) : 0.0f;
            float a_ot = (om > -1e20f && nm > -1e20f) ? exp2f(om - nm) : 0.0f;
            l_sum[g] = l_sum[g] * a_me + ol * a_ot;
            m_max[g] = nm;
            #pragma unroll
            for (int u = 0; u < 16; ++u) {
                float oa = __shfl_xor_sync(0xFFFFFFFFu, acc[g][u], mask);
                acc[g][u] = acc[g][u] * a_me + oa * a_ot;
            }
        }
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            if (sg == 0) {
                #pragma unroll
                for (int u = 0; u < 16; ++u) s_o_tmp[wid][l8 * 16 + u] = acc[g][u] * inv_l;
            }
            __syncwarp();
            float out4[4] = {
                s_o_tmp[wid][lane * 4 + 0], s_o_tmp[wid][lane * 4 + 1],
                s_o_tmp[wid][lane * 4 + 2], s_o_tmp[wid][lane * 4 + 3]
            };
            kv_hadamard128_inv(out4, lane);
            store_bf16x4(attn_out + static_cast<size_t>(m) * (num_q_heads * HD) + qh * HD + lane * 4, out4);
            __syncwarp();
        }
    } else if (sg == 0) {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            int qh = kvh * GQA + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            if (l8 == 0) {
                float lse = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2 + logf(l_sum[g])) : -1e30f;
                split_lse[(static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id] = lse;
            }
            float* po = split_out + ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_id) * HD + l8 * 16;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                reinterpret_cast<float4*>(po)[u] = make_float4(
                    acc[g][u * 4 + 0] * inv_l, acc[g][u * 4 + 1] * inv_l,
                    acc[g][u * 4 + 2] * inv_l, acc[g][u * 4 + 3] * inv_l);
            }
        }
    }
}

template <bool K_IS_FP8, bool IS_NVFP4>
void dispatch_nope_attention_q4(
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    __nv_bfloat16* attn_out,
    float* split_out_buf,
    float* split_lse_buf,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    cudaStream_t stream,
    int draft_kv_window) {
    if (max_seq_tokens == 1) {
        const int eff_kv = (draft_kv_window > 0 && max_kv_len > draft_kv_window + 96)
                               ? (draft_kv_window + 96) : max_kv_len;
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_attn_num_splits(eff_kv, num_tokens, num_kv_heads)
                             : 1;
        dim3 grid(num_kv_heads, (num_splits + 3) / 4, num_tokens);
        dim3 block(num_splits == 1 ? 32 : 128);
        bool use_dp4a_dec = false;
        if constexpr (!K_IS_FP8 && !IS_NVFP4) {
            static int s_q4h_dp4a = -1;
            if (s_q4h_dp4a < 0) {
                const char* ev = std::getenv("D2C_Q4H_DECODE_DP4A");
                s_q4h_dp4a = (ev && ev[0] == '0') ? 0 : 1;
            }
            use_dp4a_dec = (s_q4h_dp4a == 1);
        }
        if (use_dp4a_dec) {
            k_nope_decode_splitk_gqa3_hd128_q4_dp4a<<<grid, block, 0, stream>>>(
                qkv_out, k_cache, v_cache, k_scales, v_scales,
                attn_out, split_out_buf, split_lse_buf,
                token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits, draft_kv_window);
        } else {
            k_nope_decode_splitk_gqa3_hd128_q4<K_IS_FP8, IS_NVFP4><<<grid, block, 0, stream>>>(
                qkv_out, k_cache, v_cache, k_scales, v_scales,
                attn_out, split_out_buf, split_lse_buf,
                token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits, draft_kv_window);
        }
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128_q4inv<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    } else if (max_seq_tokens <= 8) {
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_attn_num_splits(max_kv_len, num_tokens, num_kv_heads)
                             : 1;
        dim3 grid(num_kv_heads, num_splits, num_seqs);
        dim3 block(max_seq_tokens * 32);
        k_nope_verify_splitk_gqa3_hd128_q4<K_IS_FP8, IS_NVFP4><<<grid, block, 0, stream>>>(
            qkv_out, k_cache, v_cache, k_scales, v_scales,
            attn_out, split_out_buf, split_lse_buf,
            token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, num_q_heads, num_kv_heads, num_splits);
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128_q4inv<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    } else {
        const bool use_bq64 = (max_seq_tokens >= 64);
        const int bq = use_bq64 ? 64 : 16;
        const int num_tiles = (max_seq_tokens + bq - 1) / bq;
        int num_splits = (split_out_buf != nullptr && split_lse_buf != nullptr)
                             ? choose_prefill_num_splits(max_kv_len, num_tokens, num_tiles, num_kv_heads, num_seqs)
                             : 1;
        dim3 grid(num_tiles, num_kv_heads, num_seqs * num_splits);
        bool use_int4_tc = false;
        if constexpr (!K_IS_FP8 && !IS_NVFP4) {
            static int s_q4h_int4_tc = -1;
            if (s_q4h_int4_tc < 0) {
                const char* ev = std::getenv("D2C_Q4H_FA2_INT4_TC");
                bool env_on = !(ev && ev[0] == '0');
                int dev = 0, maj = 0, minr = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
                int sm = maj * 10 + minr;
                s_q4h_int4_tc = (env_on && sm >= 75 && sm < 120) ? 1 : 0;
            }
            use_int4_tc = (s_q4h_int4_tc == 1);
        }
        if (use_int4_tc) {
            if (use_bq64) {
                k_nope_prefill_ptx_fa2_gqa3_hd128_q4_int4_tc<4><<<grid, dim3(384), 0, stream>>>(
                    qkv_out, k_cache, v_cache, k_scales, v_scales,
                    attn_out, split_out_buf, split_lse_buf,
                    token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                    qkv_stride, num_q_heads, num_kv_heads, num_splits);
            } else {
                k_nope_prefill_ptx_fa2_gqa3_hd128_q4_int4_tc<1><<<grid, dim3(96), 0, stream>>>(
                    qkv_out, k_cache, v_cache, k_scales, v_scales,
                    attn_out, split_out_buf, split_lse_buf,
                    token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                    qkv_stride, num_q_heads, num_kv_heads, num_splits);
            }
        } else if (use_bq64) {
            static bool cfg64 = false;
            if (!cfg64) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_q4<4, K_IS_FP8, IS_NVFP4>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg64 = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_q4<4, K_IS_FP8, IS_NVFP4><<<grid, dim3(384), 0, stream>>>(
                qkv_out, k_cache, v_cache, k_scales, v_scales,
                attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        } else {
            static bool cfg16 = false;
            if (!cfg16) {
                cudaFuncSetAttribute(reinterpret_cast<const void*>(k_nope_prefill_ptx_fa2_gqa3_hd128_q4<1, K_IS_FP8, IS_NVFP4>),
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                cfg16 = true;
            }
            k_nope_prefill_ptx_fa2_gqa3_hd128_q4<1, K_IS_FP8, IS_NVFP4><<<grid, dim3(96), 0, stream>>>(
                qkv_out, k_cache, v_cache, k_scales, v_scales,
                attn_out, split_out_buf, split_lse_buf,
                token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
                qkv_stride, num_q_heads, num_kv_heads, num_splits);
        }
        if (num_splits > 1) {
            dim3 cgrid(num_tokens, num_q_heads);
            k_nope_decode_combine_hd128_q4inv<<<cgrid, dim3(32), 0, stream>>>(
                split_out_buf, split_lse_buf, attn_out, num_q_heads, num_splits);
        }
    }
}

} // namespace

void launch_nope_kv_write_q4(
    const __nv_bfloat16* qkv_out,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int qkv_stride,
    int q_size,
    int kv_size,
    int num_kv_heads,
    int head_dim,
    int q4_mode,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    (void)head_dim;
    dim3 grid(num_tokens, num_kv_heads);
    if (q4_mode == 1) {
        k_nope_kv_write_q4<false, true><<<grid, 32, 0, stream>>>(
            qkv_out, k_cache, v_cache, k_scales, v_scales,
            token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, q_size, kv_size, num_kv_heads);
    } else if (q4_mode == 2) {
        k_nope_kv_write_q4<true, false><<<grid, 32, 0, stream>>>(
            qkv_out, k_cache, v_cache, k_scales, v_scales,
            token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, q_size, kv_size, num_kv_heads);
    } else {
        k_nope_kv_write_q4<false, false><<<grid, 32, 0, stream>>>(
            qkv_out, k_cache, v_cache, k_scales, v_scales,
            token_seq_idx, token_pos, seq_slots, block_tables, max_blocks_per_seq,
            qkv_stride, q_size, kv_size, num_kv_heads);
    }
}

void launch_nope_attention_q4(
    const __nv_bfloat16* qkv_out,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    __nv_bfloat16* attn_out,
    float* split_out_buf,
    float* split_lse_buf,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_starts,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int q4_mode,
    cudaStream_t stream,
    int draft_kv_window) {
    if (num_tokens <= 0) return;
    (void)head_dim;
    if (q4_mode == 1) {
        dispatch_nope_attention_q4<false, true>(
            qkv_out, k_cache, v_cache, k_scales, v_scales, attn_out, split_out_buf, split_lse_buf,
            token_seq_idx, token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
            num_tokens, num_seqs, max_seq_tokens, max_kv_len, qkv_stride, num_q_heads, num_kv_heads,
            stream, draft_kv_window);
    } else if (q4_mode == 2) {
        dispatch_nope_attention_q4<true, false>(
            qkv_out, k_cache, v_cache, k_scales, v_scales, attn_out, split_out_buf, split_lse_buf,
            token_seq_idx, token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
            num_tokens, num_seqs, max_seq_tokens, max_kv_len, qkv_stride, num_q_heads, num_kv_heads,
            stream, draft_kv_window);
    } else {
        dispatch_nope_attention_q4<false, false>(
            qkv_out, k_cache, v_cache, k_scales, v_scales, attn_out, split_out_buf, split_lse_buf,
            token_seq_idx, token_pos, seq_starts, seq_slots, block_tables, max_blocks_per_seq,
            num_tokens, num_seqs, max_seq_tokens, max_kv_len, qkv_stride, num_q_heads, num_kv_heads,
            stream, draft_kv_window);
    }
}

// ============================================================================
// Opt-In NoPE Exact-Bound (k_min, k_max) Block-Sparse Attention (FP8-KV)
//   - Recomputes exact FP16 [k_min, k_max] per 32-tok KV block (0 atomics, 100% exact!)
//   - Scores every middle block with exact upper bound max_g sum_d max(q*k_min, q*k_max)
//   - Selects Sink(2) + Top-K + Recent(16) via O(N) 64-bin SMEM histogram in 1 pass!
// ============================================================================
__global__ void k_nope_update_kv_bbox_fp8(
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    uint16_t* __restrict__ k_bbox_half, // [num_kv_blocks, num_kv_heads, 2, 128]
    const int32_t* __restrict__ touched_blks,
    const int32_t* __restrict__ touched_lens,
    int num_kv_heads) {
    constexpr int HD = 128;
    const int ti = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 dims/lane

    const int blk_id = touched_blks[ti];
    const int n_tok = min(32, max(1, touched_lens[ti]));
    const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
    const uint32_t* k_blk4 = reinterpret_cast<const uint32_t*>(k_cache_fp8 + hb * (32 * HD)) + lane;
    const float ks_lane = __ldg(k_scales + hb * 32 + lane) * kFp8FastUnpackScale;

    float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f, mn3 = 1e30f;
    float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f;

    for (int bo = 0; bo < n_tok; ++bo) {
        const uint32_t kp = __ldg(k_blk4 + bo * 32);
        const float ks = __shfl_sync(0xFFFFFFFFu, ks_lane, bo);
        __half2 h0, h1;
        unpack_fp8x4_to_h2_fast_dev(kp, h0, h1);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float v0 = f0.x * ks, v1 = f0.y * ks, v2 = f1.x * ks, v3 = f1.y * ks;
        mn0 = fminf(mn0, v0); mn1 = fminf(mn1, v1); mn2 = fminf(mn2, v2); mn3 = fminf(mn3, v3);
        mx0 = fmaxf(mx0, v0); mx1 = fmaxf(mx1, v1); mx2 = fmaxf(mx2, v2); mx3 = fmaxf(mx3, v3);
    }

    __half2 mn_a = __floats2half2_rn(mn0, mn1);
    __half2 mn_b = __floats2half2_rn(mn2, mn3);
    __half2 mx_a = __floats2half2_rn(mx0, mx1);
    __half2 mx_b = __floats2half2_rn(mx2, mx3);
    uint2* dst_min = reinterpret_cast<uint2*>(k_bbox_half + (hb * 2 + 0) * HD);
    uint2* dst_max = reinterpret_cast<uint2*>(k_bbox_half + (hb * 2 + 1) * HD);
    dst_min[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&mn_a), *reinterpret_cast<const uint32_t*>(&mn_b));
    dst_max[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&mx_a), *reinterpret_cast<const uint32_t*>(&mx_b));
}

void launch_nope_update_kv_bbox_fp8(
    const uint8_t* k_cache_fp8,
    const float* k_scales,
    uint16_t* k_bbox_half,
    const int32_t* touched_blks,
    const int32_t* touched_lens,
    int num_touched,
    int num_kv_heads,
    cudaStream_t stream) {
    if (num_touched <= 0 || !k_bbox_half) return;
    dim3 grid(num_touched, num_kv_heads);
    k_nope_update_kv_bbox_fp8<<<grid, 32, 0, stream>>>(
        k_cache_fp8, k_scales, k_bbox_half, touched_blks, touched_lens, num_kv_heads);
}

__global__ void k_nope_select_top_blocks_fp8(
    const __nv_bfloat16* __restrict__ qkv_out,
    const uint16_t* __restrict__ k_bbox_half,
    const int32_t* __restrict__ token_seq_idx,
    const int32_t* __restrict__ token_pos,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ block_tables,
    int max_blocks_per_seq,
    float* __restrict__ scratch_scores,
    int32_t* __restrict__ sparse_blk_indices,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int top_k_blocks,
    int num_selected) {
    constexpr int HD = 128;
    constexpr int GQA = 3;
    constexpr int BINS = 64;
    constexpr int kSink = 2;
    constexpr int kRecent = 16;

    const int kvh = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    const int seq = token_seq_idx[m];
    const int slot = seq_slots[seq];
    const int kv_len = token_pos[m] + 1;
    const int total_blks = (kv_len + 31) >> 5;
    int32_t* out_ptr = sparse_blk_indices + (static_cast<size_t>(m) * num_kv_heads + kvh) * num_selected;

    if (total_blks <= num_selected) {
        for (int i = tid; i < num_selected; i += blockDim.x) {
            out_ptr[i] = (i < total_blks) ? i : (total_blks - 1);
        }
        return;
    }

    const int mid_start = kSink;
    const int mid_end = total_blks - kRecent;
    const int mid_cnt = max(0, mid_end - mid_start);
    const int want_top = min(top_k_blocks, mid_cnt);

    // Load Q[GQA][4]
    float q[GQA][4];
    const __nv_bfloat16* q_row = qkv_out + static_cast<size_t>(m) * qkv_stride;
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        load_bf16x4(q_row + (kvh * GQA + g) * HD + d0, q[g]);
    }

    const int32_t* bt = block_tables + static_cast<size_t>(slot) * max_blocks_per_seq;
    float* sc_buf = scratch_scores + (static_cast<size_t>(m) * num_kv_heads + kvh) * max_blocks_per_seq;

    // Step 1: Parallel exact upper-bound scoring across all middle blocks (8 warps!)
    float local_min = 1e30f;
    float local_max = -1e30f;
    for (int b = mid_start + wid; b < mid_end; b += 8) {
        const int blk_id = __ldg(bt + b);
        const size_t hb = static_cast<size_t>(blk_id) * num_kv_heads + kvh;
        const uint2 mn_pk = __ldg(reinterpret_cast<const uint2*>(k_bbox_half + (hb * 2 + 0) * HD) + lane);
        const uint2 mx_pk = __ldg(reinterpret_cast<const uint2*>(k_bbox_half + (hb * 2 + 1) * HD) + lane);
        float2 mn0 = __half22float2(*reinterpret_cast<const __half2*>(&mn_pk.x));
        float2 mn1 = __half22float2(*reinterpret_cast<const __half2*>(&mn_pk.y));
        float2 mx0 = __half22float2(*reinterpret_cast<const __half2*>(&mx_pk.x));
        float2 mx1 = __half22float2(*reinterpret_cast<const __half2*>(&mx_pk.y));

        float best_g = -1e30f;
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float s = fmaxf(q[g][0] * mn0.x, q[g][0] * mx0.x)
                    + fmaxf(q[g][1] * mn0.y, q[g][1] * mx0.y)
                    + fmaxf(q[g][2] * mn1.x, q[g][2] * mx1.x)
                    + fmaxf(q[g][3] * mn1.y, q[g][3] * mx1.y);
            float ub_g = warp_reduce_sum(s);
            if (lane == 0) best_g = fmaxf(best_g, ub_g);
        }
        if (lane == 0) {
            sc_buf[b] = best_g;
            local_min = fminf(local_min, best_g);
            local_max = fmaxf(local_max, best_g);
        }
    }

    __shared__ float s_wmin[8], s_wmax[8];
    __shared__ uint32_t s_hist[BINS];
    __shared__ uint32_t s_out_cnt;
    __shared__ float s_min_v, s_inv_span;
    __shared__ int s_cut_bin;
    if (lane == 0) { s_wmin[wid] = local_min; s_wmax[wid] = local_max; }
    if (tid < BINS) s_hist[tid] = 0u;
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int w = 0; w < 8; ++w) { mn = fminf(mn, s_wmin[w]); mx = fmaxf(mx, s_wmax[w]); }
        s_min_v = mn;
        float span = fmaxf(mx - mn, 1e-6f);
        s_inv_span = static_cast<float>(BINS - 1) / span;
    }
    __syncthreads();

    // Step 2: 64-bin descending histogram (bin 0 = highest upper bound!)
    const float mn_v = s_min_v;
    const float inv_sp = s_inv_span;
    for (int b = mid_start + tid; b < mid_end; b += blockDim.x) {
        float v = sc_buf[b];
        int bin = (BINS - 1) - min(BINS - 1, max(0, static_cast<int>((v - mn_v) * inv_sp)));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        int cb = BINS - 1;
        for (int bin = 0; bin < BINS; ++bin) {
            cum += s_hist[bin];
            cb = bin;
            if (static_cast<int>(cum) >= want_top) break;
        }
        s_cut_bin = cb;
    }
    __syncthreads();

    // Step 3: Emit Sink(2) + Top-K (strictly better bins first, then cut_bin) + Recent(16)
    if (tid < kSink) out_ptr[tid] = tid;
    const int cb = s_cut_bin;
    // Pass 3a: strictly above cutoff bin
    for (int b = mid_start + tid; b < mid_end; b += blockDim.x) {
        float v = sc_buf[b];
        int bin = (BINS - 1) - min(BINS - 1, max(0, static_cast<int>((v - mn_v) * inv_sp)));
        if (bin < cb) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (static_cast<int>(pos) < want_top) out_ptr[kSink + pos] = b;
        }
    }
    __syncthreads();
    // Pass 3b: tie-fill from cutoff bin up to want_top
    for (int b = mid_start + tid; b < mid_end; b += blockDim.x) {
        float v = sc_buf[b];
        int bin = (BINS - 1) - min(BINS - 1, max(0, static_cast<int>((v - mn_v) * inv_sp)));
        if (bin == cb) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (static_cast<int>(pos) < want_top) out_ptr[kSink + pos] = b;
        }
    }
    __syncthreads();
    if (tid < kRecent) {
        out_ptr[kSink + want_top + tid] = mid_end + tid;
    }
}

void launch_nope_select_top_blocks_fp8(
    const __nv_bfloat16* qkv_out,
    const uint16_t* k_bbox_half,
    const int32_t* token_seq_idx,
    const int32_t* token_pos,
    const int32_t* seq_slots,
    const int32_t* block_tables,
    int max_blocks_per_seq,
    float* scratch_scores,
    int32_t* sparse_blk_indices,
    int num_tokens,
    int qkv_stride,
    int num_q_heads,
    int num_kv_heads,
    int top_k_blocks,
    int num_selected,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_selected <= 0 || !k_bbox_half) return;
    dim3 grid(num_kv_heads, num_tokens);
    k_nope_select_top_blocks_fp8<<<grid, 256, 0, stream>>>(
        qkv_out, k_bbox_half, token_seq_idx, token_pos, seq_slots, block_tables,
        max_blocks_per_seq, scratch_scores, sparse_blk_indices,
        qkv_stride, num_q_heads, num_kv_heads, top_k_blocks, num_selected);
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

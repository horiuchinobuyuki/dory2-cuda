#if D2C_USE_CUDA

#include "d2c/cuda_kernels.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdlib>

namespace d2c::cuda {

namespace {

constexpr int kChunkReal = 16;
constexpr int kChunkVirt = 48; // 16 real tokens x 3 Householder steps
constexpr int kHeadV = 32;
constexpr int kHeadK = 64;

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_dev(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_abs(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
using WyWmmaT = __nv_bfloat16;
__device__ __forceinline__ WyWmmaT wy_from_f32(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float wy_to_f32(WyWmmaT x) { return __bfloat162float(x); }

__device__ __forceinline__ uint32_t wy_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void wy_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void wy_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void wy_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void wy_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void wy_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void wy_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void wy_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wy_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#else
using WyWmmaT = __half;
__device__ __forceinline__ WyWmmaT wy_from_f32(float x) {
    return __float2half(fminf(fmaxf(x, -65504.0f), 65504.0f));
}
__device__ __forceinline__ float wy_to_f32(WyWmmaT x) { return __half2float(x); }
#endif

// ============================================================================
// Phase 1: HK=8 Precompute Kernel (12x less work than HV=96!)
//   Computes L2-normalized K[48,64], Q[16,64]*0.125, A_raw=K@K^T [48,48], M_raw=Q@K^T [16,48]
//   ONCE per key head HK=8 -> compact L2-hot tensors shared by all 12 value heads!
//   Grid: (total_chunks, HK=8), Block: 128 (4 warps)
// ============================================================================
__global__ void k_gdp_wy_precompute_hk(
    const __nv_bfloat16* __restrict__ conv_out, // [total_tokens, conv_dim]
    const int32_t* __restrict__ chunk_tok0,     // [total_chunks]
    const int32_t* __restrict__ chunk_len,      // [total_chunks]
    uint16_t* __restrict__ wy_K_norm_raw,       // [total_chunks, HK, 48, 64] WyWmmaT
    uint16_t* __restrict__ wy_Q_norm_raw,       // [total_chunks, HK, 16, 64] WyWmmaT
    float* __restrict__ wy_A_raw,               // [total_chunks, HK, 48, 48] FP32
    float* __restrict__ wy_M_raw,               // [total_chunks, HK, 16, 48] FP32
    int HV,
    int HK) {
    using namespace nvcuda;
    const int cidx = blockIdx.x;
    const int ih = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int tok0 = chunk_tok0[cidx];
    const int C_len = chunk_len[cidx];
    const int L_len = C_len * 3;
    const int VDIM = HV * kHeadV;
    const int KDIM = HK * kHeadK;
    const int conv_dim = 3 * VDIM + 4 * KDIM;

    __shared__ WyWmmaT s_Kw[kChunkVirt][kHeadK]; // 6,144 B
    __shared__ WyWmmaT s_Qw[kChunkReal][kHeadK]; // 2,048 B
    __shared__ float s_tile[4][16][16];          // 4,096 B

    const size_t hk_idx = static_cast<size_t>(cidx) * HK + ih;
    WyWmmaT* knorm_dst = reinterpret_cast<WyWmmaT*>(wy_K_norm_raw) + hk_idx * (kChunkVirt * kHeadK);
    WyWmmaT* qnorm_dst = reinterpret_cast<WyWmmaT*>(wy_Q_norm_raw) + hk_idx * (kChunkReal * kHeadK);

    // 1. L2-normalize K[48, 64] (4 warps x 12 rows)
    for (int i = wid; i < kChunkVirt; i += 4) {
        float k0 = 0.0f, k1 = 0.0f;
        if (i < L_len) {
            int t = i / 3;
            int s = i - t * 3;
            const __nv_bfloat16* p_k = conv_out + static_cast<size_t>(tok0 + t) * conv_dim
                                     + 3 * VDIM + s * KDIM + ih * kHeadK;
            k0 = __bfloat162float(p_k[lane]);
            k1 = __bfloat162float(p_k[lane + 32]);
            float norm_sq = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(k0 * k0 + k1 * k1), 0);
            float inv = rsqrtf(norm_sq + 1e-6f);
            k0 *= inv;
            k1 *= inv;
        }
        WyWmmaT kw0 = wy_from_f32(k0);
        WyWmmaT kw1 = wy_from_f32(k1);
        s_Kw[i][lane] = kw0;
        s_Kw[i][lane + 32] = kw1;
        knorm_dst[i * kHeadK + lane] = kw0;
        knorm_dst[i * kHeadK + lane + 32] = kw1;
    }

    // 2. L2-normalize Q[16, 64] * 0.125f (4 warps x 4 rows)
    for (int t = wid; t < kChunkReal; t += 4) {
        float q0 = 0.0f, q1 = 0.0f;
        if (t < C_len) {
            const __nv_bfloat16* p_q = conv_out + static_cast<size_t>(tok0 + t) * conv_dim
                                     + 3 * VDIM + 3 * KDIM + ih * kHeadK;
            q0 = __bfloat162float(p_q[lane]);
            q1 = __bfloat162float(p_q[lane + 32]);
            float norm_sq = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(q0 * q0 + q1 * q1), 0);
            float sc = rsqrtf(norm_sq + 1e-6f) * 0.125f;
            q0 *= sc;
            q1 *= sc;
        }
        WyWmmaT qw0 = wy_from_f32(q0);
        WyWmmaT qw1 = wy_from_f32(q1);
        s_Qw[t][lane] = qw0;
        s_Qw[t][lane + 32] = qw1;
        qnorm_dst[t * kHeadK + lane] = qw0;
        qnorm_dst[t * kHeadK + lane + 32] = qw1;
    }
    __syncthreads();

    // 3. WMMA A_raw[48, 48] = K @ K^T (6 lower-tri 16x16 tiles) + M_raw[16, 48] = Q @ K^T (3 tiles)
    float* A_dst = wy_A_raw + hk_idx * (kChunkVirt * kChunkVirt);
    float* M_dst = wy_M_raw + hk_idx * (kChunkReal * kChunkVirt);

    constexpr int kTriTiles[6][2] = {{0, 0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}};
    for (int ti = wid; ti < 6; ti += 4) {
        int mt = kTriTiles[ti][0];
        int nt = kTriTiles[ti][1];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> ka;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::col_major> kb;
            wmma::load_matrix_sync(ka, &s_Kw[mt * 16][kt * 16], kHeadK);
            wmma::load_matrix_sync(kb, &s_Kw[nt * 16][kt * 16], kHeadK);
            wmma::mma_sync(acc, ka, kb, acc);
        }
        wmma::store_matrix_sync(&s_tile[wid][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4;
            int c = idx & 15;
            A_dst[(mt * 16 + r) * kChunkVirt + (nt * 16 + c)] = s_tile[wid][r][c];
        }
        __syncwarp();
    }

    if (wid < 3) {
        int nt = wid;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> m_acc;
        wmma::fill_fragment(m_acc, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, &s_Qw[0][kt * 16], kHeadK);
            wmma::load_matrix_sync(k_frag, &s_Kw[nt * 16][kt * 16], kHeadK);
            wmma::mma_sync(m_acc, q_frag, k_frag, m_acc);
        }
        wmma::store_matrix_sync(&s_tile[wid][0][0], m_acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4;
            int c = idx & 15;
            M_dst[r * kChunkVirt + nt * 16 + c] = s_tile[wid][r][c];
        }
    }
}

// ============================================================================
// Phase 2: Single-Kernel Fused Register-H Chunked WY Tensor-Core GDP!
//   - Keeps FP32 H[32, 64] 100% in registers across ALL chunks (h_reg[16] per thread)!
//   - ZERO intermediate DRAM for W, U, H_chunks (25.4 GB -> 0 B at 4K)!
//   - Only 26.4 KiB SMEM (<= 32 KiB -> 2 blocks/SM on T4, 3-4 blocks/SM on Ada/Blackwell)!
//   - Supports both FP32 ssm_state and optional --ssm-fp16 (FP16 + per-head FP32 scale)!
// ============================================================================
template <bool SSM_FP16>
__global__ void __launch_bounds__(128, 2) k_gdp_wy_fused_reg_h(
    const __nv_bfloat16* __restrict__ conv_out,     // [total_tokens, conv_dim]
    const __nv_bfloat16* __restrict__ in_proj_out,  // [total_tokens, in_proj_stride]
    const float* __restrict__ A_log,                // [HV]
    const float* __restrict__ dt_bias,              // [HV]
    const uint16_t* __restrict__ wy_K_norm_raw,     // [total_chunks, HK, 48, 64]
    const uint16_t* __restrict__ wy_Q_norm_raw,     // [total_chunks, HK, 16, 64]
    const float* __restrict__ wy_A_raw,             // [total_chunks, HK, 48, 48]
    const float* __restrict__ wy_M_raw,             // [total_chunks, HK, 16, 48]
    const int32_t* __restrict__ chunk_tok0,         // [total_chunks]
    const int32_t* __restrict__ chunk_len,          // [total_chunks]
    const int32_t* __restrict__ seq_chunk_starts,   // [num_seqs + 1]
    const int32_t* __restrict__ seq_slots,          // [num_seqs]
    void* __restrict__ ssm_state_raw,               // FP32 or FP16 [num_slots, HV, K=64, V=32]
    float* __restrict__ ssm_scale,                  // [num_slots, HV] (used when SSM_FP16)
    __nv_bfloat16* __restrict__ core_out,           // [total_tokens, HV * 32]
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    using namespace nvcuda;
    const int hv = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int wid = tid >> 5;    // 0..3 -> K-slice [wid*16 .. wid*16+15]
    const int lane = tid & 31;   // 0..31 -> V-row iv

    const int c0 = seq_chunk_starts[seq_idx];
    const int c1 = seq_chunk_starts[seq_idx + 1];
    if (c0 >= c1) return;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * kHeadV;
    const int KDIM = HK * kHeadK;
    const int conv_dim = 3 * VDIM + 4 * KDIM;
    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);
    const int k_off = wid * 16;

    // Load FP32 H[32, 64] into registers ONCE (lane=v, k_off+j=k -> 16 regs/thread, 0 SMEM!)
    float h_reg[16];
    const size_t h_slot_off = (static_cast<size_t>(slot) * HV + hv) * (kHeadK * kHeadV);
    if constexpr (SSM_FP16) {
        const __half* h_src = reinterpret_cast<const __half*>(ssm_state_raw) + h_slot_off;
        const float sc = __ldg(ssm_scale + static_cast<size_t>(slot) * HV + hv);
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_reg[j] = __half2float(h_src[(k_off + j) * kHeadV + lane]) * sc;
    } else {
        const float* h_src = reinterpret_cast<const float*>(ssm_state_raw) + h_slot_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_reg[j] = h_src[(k_off + j) * kHeadV + lane];
    }

    // 26.4 KiB unioned SMEM (<= 32 KiB -> 2 blocks/SM on T4, 3-4 blocks/SM on Ada/Blackwell!)
    __shared__ union {
        float A[kChunkVirt][kChunkVirt];            // 9,216 B (Step A)
        struct {
            WyWmmaT W[kChunkVirt][kHeadK];          // 6,144 B (Steps B, C)
            WyWmmaT Hw[kHeadV][kHeadK];             // 4,096 B (Steps B, C; also 4x 16x16 float tiles in Step D!)
        } wh;
    } smem_wh;                                      // 10,240 B
    __shared__ float s_U[kChunkVirt][kHeadV];       //  6,144 B (K_scaled in Step B1 -> U -> U_delta)
    __shared__ union {
        struct {
            WyWmmaT Tw[kChunkVirt][kChunkVirt];     //  4,608 B
            float tile[4][16][16];                  //  4,096 B
            WyWmmaT blk[3][16][16];                 //  1,536 B
        } inv;                                      // 10,240 B (Steps A, B)
        struct {
            WyWmmaT Uw[kChunkVirt][kHeadV];         //  3,072 B
            WyWmmaT Qw[kChunkReal][kHeadK];         //  2,048 B
            WyWmmaT Mw[kChunkReal][kChunkVirt];     //  1,536 B
            float O[kChunkReal][kHeadV];            //  2,048 B
        } out;                                      //  8,704 B (Steps C, D)
    } smem_aux;                                     // 10,240 B
    __shared__ float s_G[kChunkVirt];               //    192 B
    __shared__ float s_beta[kChunkVirt];            //    192 B
    __shared__ float s_dec16[kChunkReal][kChunkReal]; // 1,024 B (only 120 expf() instead of 2,000!)

    const WyWmmaT* K_all = reinterpret_cast<const WyWmmaT*>(wy_K_norm_raw);
    const WyWmmaT* Q_all = reinterpret_cast<const WyWmmaT*>(wy_Q_norm_raw);

    for (int c = c0; c < c1; ++c) {
        const int tok0 = chunk_tok0[c];
        const int C_len = chunk_len[c];
        const int L_len = C_len * 3;
        const size_t hk_idx = static_cast<size_t>(c) * HK + ih;

        // ---- Step A: G[48], beta[48], A = beta*exp(G_i-G_j)*A_raw, Block-16 Parallel T = (I+A)^{-1} ----
        if (wid == 0) {
            float g_val = 0.0f;
            if (lane < C_len) {
                float a_val = __bfloat162float(in_proj_out[static_cast<size_t>(tok0 + lane) * in_proj_stride + a_col_offset + hv]);
                g_val = neg_A * softplus_dev(a_val + dt_b);
            }
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                float up = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
                if (lane >= off && lane < 16) g_val += up;
            }
            float last_g = __shfl_sync(0xFFFFFFFFu, g_val, C_len - 1);
            if (lane < kChunkReal) {
                float cv = (lane < C_len) ? g_val : last_g;
                s_G[3 * lane + 0] = cv;
                s_G[3 * lane + 1] = cv;
                s_G[3 * lane + 2] = cv;
            }
        } else if (wid == 1) {
            for (int i = lane; i < kChunkVirt; i += 32) {
                if (i < L_len) {
                    int t = i / 3;
                    int s = i - t * 3;
                    s_beta[i] = sigmoid_dev(__bfloat162float(
                        in_proj_out[static_cast<size_t>(tok0 + t) * in_proj_stride + b_col_offset + s * HV + hv]));
                } else {
                    s_beta[i] = 0.0f;
                }
            }
        }
        __syncthreads();

        // Precompute 16x16 real-token decay table ONCE (120 expf vs ~2,000 expf -> 16x less SFU work!)
        for (int idx = tid; idx < kChunkReal * kChunkReal; idx += 128) {
            int ti = idx >> 4;
            int tj = idx & 15;
            s_dec16[ti][tj] = (ti >= tj) ? expf(s_G[3 * ti] - s_G[3 * tj]) : 0.0f;
        }
        __syncthreads();

        const float* A_src = wy_A_raw + hk_idx * (kChunkVirt * kChunkVirt);
        for (int idx = tid; idx < kChunkVirt * kChunkVirt; idx += 128) {
            int i = idx / kChunkVirt;
            int j = idx - i * kChunkVirt;
            float a_val = (i > j && i < L_len) ? (s_beta[i] * s_dec16[i / 3][j / 3] * __ldg(A_src + idx)) : 0.0f;
            smem_wh.A[i][j] = a_val;
            smem_aux.inv.Tw[i][j] = wy_from_f32(0.0f);
        }
        __syncthreads();

        // Diagonal 16x16 inversions in parallel (Warps 0..2) + Off-diag pack (Warp 3)
        if (wid < 3) {
            const int b0 = wid * 16;
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                smem_aux.inv.tile[wid][r][col] = (r == col) ? 1.0f : 0.0f;
            }
            __syncwarp();
            for (int i = 1; i < 16; ++i) {
                if (lane < i) {
                    float sum = 0.0f;
                    for (int m = lane; m < i; ++m) sum = fmaf(smem_wh.A[b0 + i][b0 + m], smem_aux.inv.tile[wid][m][lane], sum);
                    smem_aux.inv.tile[wid][i][lane] = -sum;
                }
                __syncwarp();
            }
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                smem_aux.inv.Tw[b0 + r][b0 + col] = wy_from_f32((b0 + r < L_len && col <= r) ? smem_aux.inv.tile[wid][r][col] : 0.0f);
            }
        } else {
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                smem_aux.inv.blk[0][r][col] = wy_from_f32(smem_wh.A[16 + r][0 + col]);
                smem_aux.inv.blk[1][r][col] = wy_from_f32(smem_wh.A[32 + r][16 + col]);
                smem_aux.inv.blk[2][r][col] = wy_from_f32(smem_wh.A[32 + r][0 + col]);
            }
        }
        __syncthreads();

        if (wid < 3) {
            int t_blk = (wid == 1) ? 16 : 0;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> tf;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> pf;
            wmma::fill_fragment(pf, 0.0f);
            wmma::load_matrix_sync(af, &smem_aux.inv.blk[wid][0][0], 16);
            wmma::load_matrix_sync(tf, &smem_aux.inv.Tw[t_blk][t_blk], kChunkVirt);
            wmma::mma_sync(pf, af, tf, pf);
            wmma::store_matrix_sync(&smem_aux.inv.tile[wid][0][0], pf, 16, wmma::mem_row_major);
        }
        __syncthreads();
        if (wid == 0) {
            for (int idx = lane; idx < 256; idx += 32) (&smem_aux.inv.blk[0][0][0])[idx] = wy_from_f32((&smem_aux.inv.tile[0][0][0])[idx]);
        } else if (wid == 1) {
            for (int idx = lane; idx < 256; idx += 32) (&smem_aux.inv.blk[2][0][0])[idx] = wy_from_f32((&smem_aux.inv.tile[1][0][0])[idx]);
        }
        __syncthreads();

        if (wid < 2) {
            int tb = (wid == 0) ? 16 : 32;
            int p_slot = (wid == 0) ? 0 : 2;
            int dst_r = (wid == 0) ? 16 : 32;
            int dst_c = (wid == 0) ? 0 : 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> tf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> pf;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> outf;
            wmma::fill_fragment(outf, 0.0f);
            wmma::load_matrix_sync(tf, &smem_aux.inv.Tw[tb][tb], kChunkVirt);
            wmma::load_matrix_sync(pf, &smem_aux.inv.blk[p_slot][0][0], 16);
            wmma::mma_sync(outf, tf, pf, outf);
            wmma::store_matrix_sync(&smem_aux.inv.tile[wid][0][0], outf, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                smem_aux.inv.Tw[dst_r + r][dst_c + col] = wy_from_f32((dst_r + r < L_len) ? -smem_aux.inv.tile[wid][r][col] : 0.0f);
            }
        }
        __syncthreads();

        if (wid == 0 && L_len > 32) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> p20;
            wmma::load_matrix_sync(p20, &smem_aux.inv.tile[2][0][0], 16, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> a21;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> t10;
            wmma::load_matrix_sync(a21, &smem_aux.inv.blk[1][0][0], 16);
            wmma::load_matrix_sync(t10, &smem_aux.inv.Tw[16][0], kChunkVirt);
            wmma::mma_sync(p20, a21, t10, p20);
            wmma::store_matrix_sync(&smem_aux.inv.tile[2][0][0], p20, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) (&smem_aux.inv.blk[0][0][0])[idx] = wy_from_f32((&smem_aux.inv.tile[2][0][0])[idx]);
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> t22;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> p20w;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> t20;
            wmma::fill_fragment(t20, 0.0f);
            wmma::load_matrix_sync(t22, &smem_aux.inv.Tw[32][32], kChunkVirt);
            wmma::load_matrix_sync(p20w, &smem_aux.inv.blk[0][0][0], 16);
            wmma::mma_sync(t20, t22, p20w, t20);
            wmma::store_matrix_sync(&smem_aux.inv.tile[0][0][0], t20, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                smem_aux.inv.Tw[32 + r][col] = wy_from_f32((32 + r < L_len) ? -smem_aux.inv.tile[0][r][col] : 0.0f);
            }
        }
        __syncthreads();

        // ---- Step B: W[48,64] = T @ K_scaled (in smem_wh.wh.W) & U[48,32] = T @ V_scaled (in s_U) ----
        // B1: Load K_norm * beta * exp(G) into s_U (6,144 B == 48*64 WyWmmaT!)
        const uint4* K_src4 = reinterpret_cast<const uint4*>(K_all + hk_idx * (kChunkVirt * kHeadK));
        WyWmmaT* s_Ksc = reinterpret_cast<WyWmmaT*>(&s_U[0][0]);
        uint4* s_Ksc4 = reinterpret_cast<uint4*>(s_Ksc);
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
            int j = i >> 3;
            float sc = (j < L_len) ? (s_beta[j] * expf(s_G[j])) : 0.0f;
            uint4 raw = __ldg(K_src4 + i);
            const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
            uint4 out;
            WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(wy_to_f32(src[e]) * sc);
            s_Ksc4[i] = out;
        }
        // Simultaneously load V_scaled[48, 32] (3,072 B) into smem_wh.wh.Hw (4,096 B)!
        WyWmmaT* s_Vw = &smem_wh.wh.Hw[0][0];
        for (int idx = tid; idx < kChunkVirt * kHeadV; idx += 128) {
            int j = idx >> 5;
            int v = idx & 31;
            float val = 0.0f;
            if (j < L_len) {
                int t = j / 3, s = j - t * 3;
                val = __bfloat162float(conv_out[static_cast<size_t>(tok0 + t) * conv_dim + s * VDIM + hv * kHeadV + v]) * s_beta[j];
            }
            s_Vw[idx] = wy_from_f32(val);
        }
        __syncthreads();

        // WMMA W[48, 64] = Tw @ K_scaled -> smem_wh.wh.W
        for (int tile = wid; tile < 12; tile += 4) {
            int mt = tile >> 2, nt = tile & 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> w_acc;
            wmma::fill_fragment(w_acc, 0.0f);
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> t_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> k_frag;
                wmma::load_matrix_sync(t_frag, &smem_aux.inv.Tw[mt * 16][kt * 16], kChunkVirt);
                wmma::load_matrix_sync(k_frag, s_Ksc + (kt * 16) * kHeadK + nt * 16, kHeadK);
                wmma::mma_sync(w_acc, t_frag, k_frag, w_acc);
            }
            wmma::store_matrix_sync(&smem_aux.inv.tile[wid][0][0], w_acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                int gi = mt * 16 + r;
                smem_wh.wh.W[gi][nt * 16 + col] = wy_from_f32((gi < L_len) ? smem_aux.inv.tile[wid][r][col] : 0.0f);
            }
            __syncwarp();
        }
        __syncthreads();

        // WMMA U[48, 32] = Tw @ V_scaled -> s_U (negated directly for U_delta = -(W@H^T - U)!)
        for (int tile = wid; tile < 6; tile += 4) {
            int mt = tile >> 1, nt = tile & 1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> u_acc;
            wmma::fill_fragment(u_acc, 0.0f);
            for (int kt = 0; kt <= mt; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> t_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> v_frag;
                wmma::load_matrix_sync(t_frag, &smem_aux.inv.Tw[mt * 16][kt * 16], kChunkVirt);
                wmma::load_matrix_sync(v_frag, s_Vw + (kt * 16) * kHeadV + nt * 16, kHeadV);
                wmma::mma_sync(u_acc, t_frag, v_frag, u_acc);
            }
            wmma::store_matrix_sync(&smem_aux.inv.tile[wid][0][0], u_acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int r = idx >> 4, col = idx & 15;
                int gi = mt * 16 + r;
                s_U[gi][nt * 16 + col] = (gi < L_len) ? -smem_aux.inv.tile[wid][r][col] : 0.0f;
            }
            __syncwarp();
        }
        __syncthreads();

        // ---- Step C: Pack register H -> smem_wh.wh.Hw, U_delta = U - W @ H^T, O = exp(G)*(Q@H^T) + M@U_delta ----
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            smem_wh.wh.Hw[lane][k_off + j] = wy_from_f32(h_reg[j]);
        }
        // Load Q_norm & M_scaled into smem_aux.out (Tw/tile/blk now dead!)
        const uint4* Q_src4 = reinterpret_cast<const uint4*>(Q_all + hk_idx * (kChunkReal * kHeadK));
        uint4* s_Qw4 = reinterpret_cast<uint4*>(&smem_aux.out.Qw[0][0]);
        for (int i = tid; i < (kChunkReal * kHeadK) / 8; i += 128) s_Qw4[i] = __ldg(Q_src4 + i);
        const float* M_src = wy_M_raw + hk_idx * (kChunkReal * kChunkVirt);
        for (int idx = tid; idx < kChunkReal * kChunkVirt; idx += 128) {
            int t = idx / kChunkVirt, j = idx - t * kChunkVirt;
            float val = (t < C_len && j <= 3 * t + 2) ? (s_dec16[t][j / 3] * __ldg(M_src + idx)) : 0.0f;
            smem_aux.out.Mw[t][j] = wy_from_f32(val);
        }
        __syncthreads();

        // WMMA: s_U[48, 32] += W[48, 64] @ Hw[32, 64]^T  (6 tiles) + O[16, 32] = Qw @ Hw^T (2 tiles) -> 8 tiles across 4 warps!
        for (int tile = wid; tile < 8; tile += 4) {
            if (tile < 6) {
                int mt = tile >> 1, nt = tile & 1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::load_matrix_sync(acc, &s_U[mt * 16][nt * 16], kHeadV, wmma::mem_row_major);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> wf;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::col_major> hf;
                    wmma::load_matrix_sync(wf, &smem_wh.wh.W[mt * 16][kt * 16], kHeadK);
                    wmma::load_matrix_sync(hf, &smem_wh.wh.Hw[nt * 16][kt * 16], kHeadK);
                    wmma::mma_sync(acc, wf, hf, acc);
                }
                wmma::store_matrix_sync(&s_U[mt * 16][nt * 16], acc, kHeadV, wmma::mem_row_major);
            } else {
                int nt = tile - 6;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
                wmma::fill_fragment(o_acc, 0.0f);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> qf;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::col_major> hf;
                    wmma::load_matrix_sync(qf, &smem_aux.out.Qw[0][kt * 16], kHeadK);
                    wmma::load_matrix_sync(hf, &smem_wh.wh.Hw[nt * 16][kt * 16], kHeadK);
                    wmma::mma_sync(o_acc, qf, hf, o_acc);
                }
                wmma::store_matrix_sync(&smem_aux.out.O[0][nt * 16], o_acc, kHeadV, wmma::mem_row_major);
            }
        }
        __syncthreads();

        // Pack -s_U -> smem_aux.out.Uw & scale smem_aux.out.O by exp(G[3t+2]) & load K_dec -> smem_wh.wh.W!
        for (int idx = tid; idx < kChunkVirt * kHeadV; idx += 128) {
            int j = idx >> 5, v = idx & 31;
            smem_aux.out.Uw[j][v] = wy_from_f32((j < L_len) ? -s_U[j][v] : 0.0f);
        }
        for (int idx = tid; idx < kChunkReal * kHeadV; idx += 128) {
            int t = idx >> 5, v = idx & 31;
            smem_aux.out.O[t][v] = (t < C_len) ? (expf(s_G[3 * t + 2]) * smem_aux.out.O[t][v]) : 0.0f;
        }
        const int last_t = C_len - 1;
        uint4* s_W4 = reinterpret_cast<uint4*>(&smem_wh.wh.W[0][0]);
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
            int j = i >> 3;
            float sc = (j < L_len) ? s_dec16[last_t][j / 3] : 0.0f;
            uint4 raw = __ldg(K_src4 + i);
            const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
            uint4 out;
            WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(wy_to_f32(src[e]) * sc);
            s_W4[i] = out;
        }
        const float g_last = s_G[L_len - 1];
        __syncthreads();

        // ---- Step D: O += Mw @ Uw (Warps 0..1) AND Register H = dec*H + Uw^T @ K_dec (All 4 warps!) ----
        if (wid < 2) {
            int nt = wid;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
            wmma::load_matrix_sync(o_acc, &smem_aux.out.O[0][nt * 16], kHeadV, wmma::mem_row_major);
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> mf;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> uf;
                wmma::load_matrix_sync(mf, &smem_aux.out.Mw[0][kt * 16], kChunkVirt);
                wmma::load_matrix_sync(uf, &smem_aux.out.Uw[kt * 16][nt * 16], kHeadV);
                wmma::mma_sync(o_acc, mf, uf, o_acc);
            }
            wmma::store_matrix_sync(&smem_aux.out.O[0][nt * 16], o_acc, kHeadV, wmma::mem_row_major);
        }

        // Decay register H and add dH = Uw^T @ K_dec using smem_wh.wh.Hw (4,096 B) as 4 per-warp 16x16 float tiles!
        const float decay_chunk = expf(g_last);
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_reg[j] *= decay_chunk;

        float (*s_dh_tile)[16][16] = reinterpret_cast<float (*)[16][16]>(&smem_wh.wh.Hw[0][0]);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dh;
            wmma::fill_fragment(dh, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::col_major> ut;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> kd;
                wmma::load_matrix_sync(ut, &smem_aux.out.Uw[kt * 16][mt * 16], kHeadV);
                wmma::load_matrix_sync(kd, &smem_wh.wh.W[kt * 16][wid * 16], kHeadK);
                wmma::mma_sync(dh, ut, kd, dh);
            }
            wmma::store_matrix_sync(&s_dh_tile[wid][0][0], dh, 16, wmma::mem_row_major);
            __syncwarp();
            if ((lane >> 4) == mt) {
                const int r = lane & 15;
                #pragma unroll
                for (int j = 0; j < 16; ++j) h_reg[j] += s_dh_tile[wid][r][j];
            }
            __syncwarp();
        }
        __syncthreads();

        // Store core_out[tok0 .. tok0 + C_len - 1]
        for (int idx = tid; idx < kChunkReal * kHeadV; idx += 128) {
            int t = idx >> 5, v = idx & 31;
            if (t < C_len) {
                core_out[static_cast<size_t>(tok0 + t) * VDIM + hv * kHeadV + v] = __float2bfloat16(smem_aux.out.O[t][v]);
            }
        }
        __syncthreads();
    }

    // Store final H[32, 64] back to global memory ONCE!
    if constexpr (SSM_FP16) {
        float local_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) local_max = fmaxf(local_max, fabsf(h_reg[j]));
        float wmax = warp_reduce_max_abs(local_max);
        if (lane == 0) s_G[wid] = wmax;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_G[0], s_G[1]), fmaxf(s_G[2], s_G[3]));
        float new_sc = fmaxf(amax / 60000.0f, 1e-6f);
        float inv_sc = 1.0f / new_sc;
        __half* h_dst = reinterpret_cast<__half*>(ssm_state_raw) + h_slot_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_dst[(k_off + j) * kHeadV + lane] = __float2half(h_reg[j] * inv_sc);
        if (tid == 0) ssm_scale[static_cast<size_t>(slot) * HV + hv] = new_sc;
    } else {
        float* h_dst = reinterpret_cast<float*>(ssm_state_raw) + h_slot_off;
        #pragma unroll
        for (int j = 0; j < 16; ++j) h_dst[(k_off + j) * kHeadV + lane] = h_reg[j];
    }
}

// ============================================================================
// L2-Resident Sub-Waved 4-Stage Parallel FLA-Style Chunked WY Tensor-Core GDP!
//   - Sub-waved in <=32-chunk (512-tok) windows: W(18.9M)+U(9.4M)+H(12.6M) = 41 MiB ->
//     100% L2-CACHE-RESIDENT on Ada/Blackwell (96 MiB L2) across Stages 2 -> 3 -> 4!
//   - Stage 2 (prepare_wu): uint4 128-bit coalesced W & U[vh=0..1] stores + padded s_tile!
//   - Stage 3 (recur_h_v16): V=32 split into 2 independent V=16 blocks (192 blocks,
//     HALF the WMMAs, 8 regs/thread, 0 bank conflicts via padded SMEM, 100% lane utilization!)
//   - Stage 4 (output_o): 4 warps simultaneously compute O_inter + O_intra in 1 wave!
// ============================================================================

// Stage 2: Parallel across (sub_chunks, HV=96) -> computes G[16], W[48,64], U[2,48,16]
// (SM80+): Log-depth 4->8->16 block-triangular inversion + Direct PTX ldmatrix/mma.sync.m16n8k16
// (ZERO s_tile / s_out_t SMEM round-trips!) + uint4 vectorized V_scaled loads!
__global__ void __launch_bounds__(128, 4) k_gdp_wy_prepare_wu(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ in_proj_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const uint16_t* __restrict__ wy_K_norm_raw,
    const float* __restrict__ wy_A_raw,
    const int32_t* __restrict__ chunk_tok0,
    const int32_t* __restrict__ chunk_len,
    uint16_t* __restrict__ wy_W_raw,   // [sub_chunks, HV, 48, 64] WyWmmaT
    uint16_t* __restrict__ wy_U_raw,   // [sub_chunks, HV, 2, 48, 16] WyWmmaT (V-split contiguous!)
    float* __restrict__ wy_G_raw,      // [sub_chunks, HV, 16] FP32
    int c_base,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int HV,
    int HK) {
    using namespace nvcuda;
    const int lc = blockIdx.x;
    const int c = c_base + lc;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int tok0 = chunk_tok0[c];
    const int C_len = chunk_len[c];
    const int L_len = C_len * 3;
    const int ih = hv / (HV / HK);
    const int VDIM = HV * kHeadV;
    const int KDIM = HK * kHeadK;
    const int conv_dim = 3 * VDIM + 4 * KDIM;
    const float neg_A = -expf(__ldg(A_log + hv));
    const float dt_b = __ldg(dt_bias + hv);
    const size_t hk_idx = static_cast<size_t>(c) * HK + ih;
    const size_t hv_idx = static_cast<size_t>(lc) * HV + hv;

    __shared__ union {
        float A[kChunkVirt][kChunkVirt];        // 9,216 B
        struct {
            WyWmmaT Ksc[kChunkVirt][kHeadK];    // 6,144 B
            WyWmmaT Vsc[kChunkVirt][kHeadV];    // 3,072 B
        } kv;
    } smem_a;                                   // 9,216 B
    __shared__ WyWmmaT s_Tw[kChunkVirt][kChunkVirt]; // 4,608 B
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float s_T16[3][16][16];               // 3,072 B (diag inv + P20a)
    __shared__ WyWmmaT s_blk[4][16][16];             // 2,048 B (A10, A21, A20, P21)
#else
    __shared__ float s_tile[4][16][20];              // 5,120 B (+4 pad -> 0 bank conflicts!)
    __shared__ WyWmmaT s_blk[3][16][16];             // 1,536 B
    __shared__ WyWmmaT s_out_t[4][16][16];           // 2,048 B (for 100% coalesced uint4 stores!)
#endif
    __shared__ float s_G[kChunkVirt];                //   192 B
    __shared__ float s_beta[kChunkVirt];             //   192 B
    __shared__ float s_beta_expG[kChunkVirt];        //   192 B (16 expf instead of 384!)
    __shared__ float s_dec16[kChunkReal][kChunkReal];// 1,024 B
    // Total SMEM (SM80+): 20.5 KiB (4-5 blocks/SM!)

    if (wid == 0) {
        float g_val = 0.0f;
        if (lane < C_len) {
            float a_val = __bfloat162float(__ldg(in_proj_out + static_cast<size_t>(tok0 + lane) * in_proj_stride + a_col_offset + hv));
            g_val = neg_A * softplus_dev(a_val + dt_b);
        }
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (lane >= off && lane < 16) g_val += up;
        }
        float last_g = __shfl_sync(0xFFFFFFFFu, g_val, C_len - 1);
        if (lane < kChunkReal) {
            float cv = (lane < C_len) ? g_val : last_g;
            s_G[3 * lane + 0] = cv;
            s_G[3 * lane + 1] = cv;
            s_G[3 * lane + 2] = cv;
            wy_G_raw[hv_idx * kChunkReal + lane] = cv;
        }
    } else if (wid == 1) {
        for (int i = lane; i < kChunkVirt; i += 32) {
            if (i < L_len) {
                int t = (i * 0x5556) >> 16; // exact i / 3 for i in [0..47] (0 integer div!)
                int s = i - t * 3;
                s_beta[i] = sigmoid_dev(__bfloat162float(
                    __ldg(in_proj_out + static_cast<size_t>(tok0 + t) * in_proj_stride + b_col_offset + s * HV + hv)));
            } else {
                s_beta[i] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Precompute s_dec16[16][16] (120 __expf) AND s_beta_expG[48] (16 __expf) in parallel!
    if (tid < 128) {
        int ti = tid >> 4, tj = tid & 15;
        s_dec16[ti][tj] = (ti >= tj) ? __expf(s_G[3 * ti] - s_G[3 * tj]) : 0.0f;
        int ti2 = ti + 8;
        s_dec16[ti2][tj] = (ti2 >= tj) ? __expf(s_G[3 * ti2] - s_G[3 * tj]) : 0.0f;
    }
    if (tid < kChunkReal) {
        float eg = __expf(s_G[3 * tid]);
        s_beta_expG[3 * tid + 0] = s_beta[3 * tid + 0] * eg;
        s_beta_expG[3 * tid + 1] = s_beta[3 * tid + 1] * eg;
        s_beta_expG[3 * tid + 2] = s_beta[3 * tid + 2] * eg;
    }
    __syncthreads();

    // Zero-division lower-triangular A build + zero-init s_Tw!
    const float* A_src = wy_A_raw + hk_idx * (kChunkVirt * kChunkVirt);
    for (int i = wid; i < kChunkVirt; i += 4) {
        const int ti = (i * 0x5556) >> 16;
        const float bi = (i < L_len) ? s_beta[i] : 0.0f;
        const float* A_row = A_src + i * kChunkVirt;
        for (int j = lane; j < kChunkVirt; j += 32) {
            float a_val = 0.0f;
            if (j < i && i < L_len) {
                const int tj = (j * 0x5556) >> 16;
                a_val = bi * s_dec16[ti][tj] * __ldg(A_row + j);
            }
            smem_a.A[i][j] = a_val;
            s_Tw[i][j] = wy_from_f32(0.0f);
        }
    }
    __syncthreads();

    // Block-16 parallel lower-triangular inversion T = (I + A)^{-1}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Log-depth 4->8->16 Parallel Diagonal Inversion (Warps 0..2) + Off-diag pack (Warp 3)
    if (wid < 3) {
        const int b0 = wid * 16;
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_T16[wid][r][col] = (r == col) ? 1.0f : 0.0f;
        }
        __syncwarp();
        // Step 1: Four 4x4 exact diagonal blocks simultaneously (lanes 0..3)
        if (lane < 4) {
            const int q = lane * 4;
            const float a10 = smem_a.A[b0 + q + 1][b0 + q + 0];
            const float a20 = smem_a.A[b0 + q + 2][b0 + q + 0];
            const float a21 = smem_a.A[b0 + q + 2][b0 + q + 1];
            const float a30 = smem_a.A[b0 + q + 3][b0 + q + 0];
            const float a31 = smem_a.A[b0 + q + 3][b0 + q + 1];
            const float a32 = smem_a.A[b0 + q + 3][b0 + q + 2];
            const float t10 = -a10;
            const float t21 = -a21;
            const float t20 = fmaf(-a21, t10, -a20);
            const float t32 = -a32;
            const float t31 = fmaf(-a32, t21, -a31);
            const float t30 = fmaf(-a32, t20, fmaf(-a31, t10, -a30));
            s_T16[wid][q + 1][q + 0] = t10;
            s_T16[wid][q + 2][q + 0] = t20;
            s_T16[wid][q + 2][q + 1] = t21;
            s_T16[wid][q + 3][q + 0] = t30;
            s_T16[wid][q + 3][q + 1] = t31;
            s_T16[wid][q + 3][q + 2] = t32;
        }
        __syncwarp();
        // Step 2: Two 4x4 off-diag blocks (T_10 and T_32) across ALL 32 lanes!
        {
            const int blk = lane >> 4;
            const int loc = lane & 15;
            const int r = loc >> 2, col = loc & 3;
            const int ro = blk * 8 + 4, co = blk * 8;
            float p = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k >= col) p = fmaf(smem_a.A[b0 + ro + r][b0 + co + k], s_T16[wid][co + k][co + col], p);
            }
            s_T16[wid][ro + r][co + col] = p;
            __syncwarp();
            float tv = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k <= r) tv = fmaf(s_T16[wid][ro + r][ro + k], s_T16[wid][ro + k][co + col], tv);
            }
            __syncwarp();
            s_T16[wid][ro + r][co + col] = -tv;
        }
        __syncwarp();
        // Step 3: One 8x8 off-diag block (T[8..15][0..7]) across ALL 32 lanes (2 elems/lane)!
        {
            float p0 = 0.0f, p1 = 0.0f;
            const int r0 = lane >> 3, c0 = lane & 7;
            const int r1 = (lane + 32) >> 3, c1 = (lane + 32) & 7;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k >= c0) p0 = fmaf(smem_a.A[b0 + 8 + r0][b0 + k], s_T16[wid][k][c0], p0);
                if (k >= c1) p1 = fmaf(smem_a.A[b0 + 8 + r1][b0 + k], s_T16[wid][k][c1], p1);
            }
            s_T16[wid][8 + r0][c0] = p0;
            s_T16[wid][8 + r1][c1] = p1;
            __syncwarp();
            float t0 = 0.0f, t1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k <= r0) t0 = fmaf(s_T16[wid][8 + r0][8 + k], s_T16[wid][8 + k][c0], t0);
                if (k <= r1) t1 = fmaf(s_T16[wid][8 + r1][8 + k], s_T16[wid][8 + k][c1], t1);
            }
            __syncwarp();
            s_T16[wid][8 + r0][c0] = -t0;
            s_T16[wid][8 + r1][c1] = -t1;
        }
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_Tw[b0 + r][b0 + col] = wy_from_f32((b0 + r < L_len && col <= r) ? s_T16[wid][r][col] : 0.0f);
        }
    } else {
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_blk[0][r][col] = wy_from_f32(smem_a.A[16 + r][0 + col]);
            s_blk[1][r][col] = wy_from_f32(smem_a.A[32 + r][16 + col]);
            s_blk[2][r][col] = wy_from_f32(smem_a.A[32 + r][0 + col]);
        }
    }
    __syncthreads();

    const int g = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int ldm_ar = lane & 15;
    const int ldm_ac = (lane >> 4) * 8;

    // Direct PTX mma.sync.m16n8k16 for Off-Diagonal T10, T21, T20 (ZERO s_tile!)
    if (wid < 3) {
        const int t_blk = (wid == 1) ? 16 : 0;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        wy_ldmatrix_x4(a0, a1, a2, a3, &s_blk[wid][ldm_ar][ldm_ac]);
        wy_ldmatrix_x2_trans(b0, b1, &s_Tw[t_blk + ldm_ar][t_blk + 0]);
        wy_ldmatrix_x2_trans(b2, b3, &s_Tw[t_blk + ldm_ar][t_blk + 8]);
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        wy_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b2, b3);
        if (wid == 0) {
            *reinterpret_cast<uint32_t*>(&s_blk[0][g][t2])         = wy_pack_bf16x2(d0, d1);
            *reinterpret_cast<uint32_t*>(&s_blk[0][g + 8][t2])     = wy_pack_bf16x2(d2, d3);
            *reinterpret_cast<uint32_t*>(&s_blk[0][g][t2 + 8])     = wy_pack_bf16x2(e0, e1);
            *reinterpret_cast<uint32_t*>(&s_blk[0][g + 8][t2 + 8]) = wy_pack_bf16x2(e2, e3);
        } else if (wid == 1) {
            *reinterpret_cast<uint32_t*>(&s_blk[3][g][t2])         = wy_pack_bf16x2(d0, d1);
            *reinterpret_cast<uint32_t*>(&s_blk[3][g + 8][t2])     = wy_pack_bf16x2(d2, d3);
            *reinterpret_cast<uint32_t*>(&s_blk[3][g][t2 + 8])     = wy_pack_bf16x2(e0, e1);
            *reinterpret_cast<uint32_t*>(&s_blk[3][g + 8][t2 + 8]) = wy_pack_bf16x2(e2, e3);
        } else {
            s_T16[0][g][t2]         = d0; s_T16[0][g][t2 + 1]     = d1;
            s_T16[0][g + 8][t2]     = d2; s_T16[0][g + 8][t2 + 1] = d3;
            s_T16[0][g][t2 + 8]     = e0; s_T16[0][g][t2 + 9]     = e1;
            s_T16[0][g + 8][t2 + 8] = e2; s_T16[0][g + 8][t2 + 9] = e3;
        }
    }
    __syncthreads();

    if (wid < 2) {
        const int tb = (wid == 0) ? 16 : 32;
        const int p_slot = (wid == 0) ? 0 : 3;
        const int dst_r = (wid == 0) ? 16 : 32;
        const int dst_c = (wid == 0) ? 0 : 16;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        wy_ldmatrix_x4(a0, a1, a2, a3, &s_Tw[tb + ldm_ar][tb + ldm_ac]);
        wy_ldmatrix_x2_trans(b0, b1, &s_blk[p_slot][ldm_ar][0]);
        wy_ldmatrix_x2_trans(b2, b3, &s_blk[p_slot][ldm_ar][8]);
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        wy_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b2, b3);
        const bool m0 = (dst_r + g < L_len);
        const bool m1 = (dst_r + g + 8 < L_len);
        *reinterpret_cast<uint32_t*>(&s_Tw[dst_r + g][dst_c + t2])         = m0 ? wy_pack_bf16x2(-d0, -d1) : 0u;
        *reinterpret_cast<uint32_t*>(&s_Tw[dst_r + g + 8][dst_c + t2])     = m1 ? wy_pack_bf16x2(-d2, -d3) : 0u;
        *reinterpret_cast<uint32_t*>(&s_Tw[dst_r + g][dst_c + t2 + 8])     = m0 ? wy_pack_bf16x2(-e0, -e1) : 0u;
        *reinterpret_cast<uint32_t*>(&s_Tw[dst_r + g + 8][dst_c + t2 + 8]) = m1 ? wy_pack_bf16x2(-e2, -e3) : 0u;
    }
    __syncthreads();

    if (L_len > 32 && wid < 2) {
        const int nc = wid * 8;
        uint32_t a0, a1, a2, a3, b0, b1;
        wy_ldmatrix_x4(a0, a1, a2, a3, &s_blk[1][ldm_ar][ldm_ac]);
        wy_ldmatrix_x2_trans(b0, b1, &s_Tw[16 + ldm_ar][nc]);
        float d0 = s_T16[0][g][nc + t2],     d1 = s_T16[0][g][nc + t2 + 1];
        float d2 = s_T16[0][g + 8][nc + t2], d3 = s_T16[0][g + 8][nc + t2 + 1];
        wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        *reinterpret_cast<uint32_t*>(&s_blk[0][g][nc + t2])     = wy_pack_bf16x2(d0, d1);
        *reinterpret_cast<uint32_t*>(&s_blk[0][g + 8][nc + t2]) = wy_pack_bf16x2(d2, d3);
        __syncwarp();
        wy_ldmatrix_x4(a0, a1, a2, a3, &s_Tw[32 + ldm_ar][32 + ldm_ac]);
        wy_ldmatrix_x2_trans(b0, b1, &s_blk[0][ldm_ar][nc]);
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        wy_mma_m16n8k16_bf16(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
        const bool m0 = (32 + g < L_len);
        const bool m1 = (32 + g + 8 < L_len);
        *reinterpret_cast<uint32_t*>(&s_Tw[32 + g][nc + t2])     = m0 ? wy_pack_bf16x2(-o0, -o1) : 0u;
        *reinterpret_cast<uint32_t*>(&s_Tw[32 + g + 8][nc + t2]) = m1 ? wy_pack_bf16x2(-o2, -o3) : 0u;
    }
    __syncthreads();

    // Load K_scaled[48,64] (uint4!) and V_scaled[48,32] (uint4! 8x fewer LDG!) into smem_a.kv
    const uint4* K_src4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const WyWmmaT*>(wy_K_norm_raw) + hk_idx * (kChunkVirt * kHeadK));
    uint4* s_Ksc4 = reinterpret_cast<uint4*>(&smem_a.kv.Ksc[0][0]);
    for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
        int j = i >> 3;
        float sc = (j < L_len) ? s_beta_expG[j] : 0.0f;
        uint4 raw = __ldg(K_src4 + i);
        const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
        uint4 out;
        WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
        #pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(wy_to_f32(src[e]) * sc);
        s_Ksc4[i] = out;
    }
    uint4* s_Vsc4 = reinterpret_cast<uint4*>(&smem_a.kv.Vsc[0][0]);
    for (int i = tid; i < (kChunkVirt * kHeadV) / 8; i += 128) {
        int j = i >> 2;
        int v8 = i & 3;
        uint4 out = make_uint4(0, 0, 0, 0);
        if (j < L_len) {
            int t = (j * 0x5556) >> 16;
            int s = j - t * 3;
            const uint4* vp = reinterpret_cast<const uint4*>(
                conv_out + static_cast<size_t>(tok0 + t) * conv_dim + s * VDIM + hv * kHeadV);
            uint4 raw = __ldg(vp + v8);
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(&raw);
            WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
            const float b = s_beta[j];
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(__bfloat162float(src[e]) * b);
        }
        s_Vsc4[i] = out;
    }
    __syncthreads();

    // Direct PTX ldmatrix + mma.sync.m16n8k16 -> DIRECT GMEM STORE for W[48,64] & U[2,48,16]!
    WyWmmaT* W_dst = reinterpret_cast<WyWmmaT*>(wy_W_raw) + hv_idx * (kChunkVirt * kHeadK);
    WyWmmaT* U_dst = reinterpret_cast<WyWmmaT*>(wy_U_raw) + hv_idx * (kChunkVirt * kHeadV);

    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        const int nt = wid * 16;
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        float e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        for (int kt = 0; kt <= mt; ++kt) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            wy_ldmatrix_x4(a0, a1, a2, a3, &s_Tw[mt * 16 + ldm_ar][kt * 16 + ldm_ac]);
            wy_ldmatrix_x2_trans(b0, b1, &smem_a.kv.Ksc[kt * 16 + ldm_ar][nt + 0]);
            wy_ldmatrix_x2_trans(b2, b3, &smem_a.kv.Ksc[kt * 16 + ldm_ar][nt + 8]);
            wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            wy_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b2, b3);
        }
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const bool m0 = (r0 < L_len);
        const bool m1 = (r1 < L_len);
        *reinterpret_cast<uint32_t*>(W_dst + r0 * kHeadK + nt + t2)     = m0 ? wy_pack_bf16x2(d0, d1) : 0u;
        *reinterpret_cast<uint32_t*>(W_dst + r1 * kHeadK + nt + t2)     = m1 ? wy_pack_bf16x2(d2, d3) : 0u;
        *reinterpret_cast<uint32_t*>(W_dst + r0 * kHeadK + nt + 8 + t2) = m0 ? wy_pack_bf16x2(e0, e1) : 0u;
        *reinterpret_cast<uint32_t*>(W_dst + r1 * kHeadK + nt + 8 + t2) = m1 ? wy_pack_bf16x2(e2, e3) : 0u;
    }

    // Store U in [4, 48, 8] V8-split contiguous layout (matches k_gdp_wy_recur_h_v8 & output_o!)
    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        const int v8 = wid; // 0..3 -> cols [wid*8 .. wid*8+7]
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (int kt = 0; kt <= mt; ++kt) {
            uint32_t a0, a1, a2, a3, b0, b1;
            wy_ldmatrix_x4(a0, a1, a2, a3, &s_Tw[mt * 16 + ldm_ar][kt * 16 + ldm_ac]);
            wy_ldmatrix_x2_trans(b0, b1, &smem_a.kv.Vsc[kt * 16 + ldm_ar][v8 * 8]);
            wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const bool m0 = (r0 < L_len);
        const bool m1 = (r1 < L_len);
        WyWmmaT* u_v8 = U_dst + v8 * (kChunkVirt * 8);
        *reinterpret_cast<uint32_t*>(u_v8 + r0 * 8 + t2) = m0 ? wy_pack_bf16x2(d0, d1) : 0u;
        *reinterpret_cast<uint32_t*>(u_v8 + r1 * 8 + t2) = m1 ? wy_pack_bf16x2(d2, d3) : 0u;
    }
#else
    if (wid < 3) {
        const int b0 = wid * 16;
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_tile[wid][r][col] = (r == col) ? 1.0f : 0.0f;
        }
        __syncwarp();
        for (int i = 1; i < 16; ++i) {
            if (lane < i) {
                float sum = 0.0f;
                for (int m = lane; m < i; ++m) sum = fmaf(smem_a.A[b0 + i][b0 + m], s_tile[wid][m][lane], sum);
                s_tile[wid][i][lane] = -sum;
            }
            __syncwarp();
        }
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_Tw[b0 + r][b0 + col] = wy_from_f32((b0 + r < L_len && col <= r) ? s_tile[wid][r][col] : 0.0f);
        }
    } else {
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_blk[0][r][col] = wy_from_f32(smem_a.A[16 + r][0 + col]);
            s_blk[1][r][col] = wy_from_f32(smem_a.A[32 + r][16 + col]);
            s_blk[2][r][col] = wy_from_f32(smem_a.A[32 + r][0 + col]);
        }
    }
    __syncthreads();

    if (wid < 3) {
        int t_blk = (wid == 1) ? 16 : 0;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> tf;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pf;
        wmma::fill_fragment(pf, 0.0f);
        wmma::load_matrix_sync(af, &s_blk[wid][0][0], 16);
        wmma::load_matrix_sync(tf, &s_Tw[t_blk][t_blk], kChunkVirt);
        wmma::mma_sync(pf, af, tf, pf);
        wmma::store_matrix_sync(&s_tile[wid][0][0], pf, 20, wmma::mem_row_major);
    }
    __syncthreads();
    if (wid == 0) {
        for (int idx = lane; idx < 256; idx += 32) s_blk[0][idx >> 4][idx & 15] = wy_from_f32(s_tile[0][idx >> 4][idx & 15]);
    } else if (wid == 1) {
        for (int idx = lane; idx < 256; idx += 32) s_blk[2][idx >> 4][idx & 15] = wy_from_f32(s_tile[1][idx >> 4][idx & 15]);
    }
    __syncthreads();

    if (wid < 2) {
        int tb = (wid == 0) ? 16 : 32;
        int p_slot = (wid == 0) ? 0 : 2;
        int dst_r = (wid == 0) ? 16 : 32;
        int dst_c = (wid == 0) ? 0 : 16;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> tf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> pf;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> outf;
        wmma::fill_fragment(outf, 0.0f);
        wmma::load_matrix_sync(tf, &s_Tw[tb][tb], kChunkVirt);
        wmma::load_matrix_sync(pf, &s_blk[p_slot][0][0], 16);
        wmma::mma_sync(outf, tf, pf, outf);
        wmma::store_matrix_sync(&s_tile[wid][0][0], outf, 20, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_Tw[dst_r + r][dst_c + col] = wy_from_f32((dst_r + r < L_len) ? -s_tile[wid][r][col] : 0.0f);
        }
    }
    __syncthreads();

    if (wid == 0 && L_len > 32) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> p20;
        wmma::load_matrix_sync(p20, &s_tile[2][0][0], 20, wmma::mem_row_major);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> a21;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> t10;
        wmma::load_matrix_sync(a21, &s_blk[1][0][0], 16);
        wmma::load_matrix_sync(t10, &s_Tw[16][0], kChunkVirt);
        wmma::mma_sync(p20, a21, t10, p20);
        wmma::store_matrix_sync(&s_tile[2][0][0], p20, 20, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) s_blk[0][idx >> 4][idx & 15] = wy_from_f32(s_tile[2][idx >> 4][idx & 15]);
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> t22;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> p20w;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> t20;
        wmma::fill_fragment(t20, 0.0f);
        wmma::load_matrix_sync(t22, &s_Tw[32][32], kChunkVirt);
        wmma::load_matrix_sync(p20w, &s_blk[0][0][0], 16);
        wmma::mma_sync(t20, t22, p20w, t20);
        wmma::store_matrix_sync(&s_tile[0][0][0], t20, 20, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            s_Tw[32 + r][col] = wy_from_f32((32 + r < L_len) ? -s_tile[0][r][col] : 0.0f);
        }
    }
    __syncthreads();

    // Load K_scaled[48,64] using precomputed s_beta_expG (ZERO expf!) and V_scaled[48,32] into smem_a.kv
    const uint4* K_src4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const WyWmmaT*>(wy_K_norm_raw) + hk_idx * (kChunkVirt * kHeadK));
    uint4* s_Ksc4 = reinterpret_cast<uint4*>(&smem_a.kv.Ksc[0][0]);
    for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
        int j = i >> 3;
        float sc = (j < L_len) ? s_beta_expG[j] : 0.0f;
        uint4 raw = __ldg(K_src4 + i);
        const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
        uint4 out;
        WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
        #pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(wy_to_f32(src[e]) * sc);
        s_Ksc4[i] = out;
    }
    for (int idx = tid; idx < kChunkVirt * kHeadV; idx += 128) {
        int j = idx >> 5, v = idx & 31;
        float val = 0.0f;
        if (j < L_len) {
            int t = (j * 0x5556) >> 16;
            int s = j - t * 3;
            val = __bfloat162float(__ldg(conv_out + static_cast<size_t>(tok0 + t) * conv_dim + s * VDIM + hv * kHeadV + v)) * s_beta[j];
        }
        smem_a.kv.Vsc[j][v] = wy_from_f32(val);
    }
    __syncthreads();

    // Perfectly load-balanced coalesced uint4 stores for W[48,64] (12 tiles) + V-split U[2,48,16] (6 tiles)!
    // Every warp does exactly 1 mt=2 W tile + 1 mt=1 W tile + 1 mt=0 W tile + balanced U tiles!
    WyWmmaT* W_dst = reinterpret_cast<WyWmmaT*>(wy_W_raw) + hv_idx * (kChunkVirt * kHeadK);
    WyWmmaT* U_dst = reinterpret_cast<WyWmmaT*>(wy_U_raw) + hv_idx * (kChunkVirt * kHeadV);

    #pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        const int nt = wid; // 0..3 -> 100% balanced across all 4 warps!
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> w_acc;
        wmma::fill_fragment(w_acc, 0.0f);
        for (int kt = 0; kt <= mt; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> tf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> kf;
            wmma::load_matrix_sync(tf, &s_Tw[mt * 16][kt * 16], kChunkVirt);
            wmma::load_matrix_sync(kf, &smem_a.kv.Ksc[kt * 16][nt * 16], kHeadK);
            wmma::mma_sync(w_acc, tf, kf, w_acc);
        }
        wmma::store_matrix_sync(&s_tile[wid][0][0], w_acc, 20, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            int gi = mt * 16 + r;
            s_out_t[wid][r][col] = wy_from_f32((gi < L_len) ? s_tile[wid][r][col] : 0.0f);
        }
        __syncwarp();
        const int r = lane >> 1;
        const int c8 = lane & 1;
        reinterpret_cast<uint4*>(W_dst + (mt * 16 + r) * kHeadK + nt * 16)[c8] =
            *reinterpret_cast<const uint4*>(&s_out_t[wid][r][c8 * 8]);
        __syncwarp();
    }
    // 6 U tiles: assign heaviest mt=2 (2 tiles) + mt=1 (2 tiles) in wave 1, mt=0 (2 tiles) in wave 2!
    for (int ut = wid; ut < 6; ut += 4) {
        int mt = 2 - (ut >> 1);
        int vh = ut & 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> u_acc;
        wmma::fill_fragment(u_acc, 0.0f);
        for (int kt = 0; kt <= mt; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> tf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> vf;
            wmma::load_matrix_sync(tf, &s_Tw[mt * 16][kt * 16], kChunkVirt);
            wmma::load_matrix_sync(vf, &smem_a.kv.Vsc[kt * 16][vh * 16], kHeadV);
            wmma::mma_sync(u_acc, tf, vf, u_acc);
        }
        wmma::store_matrix_sync(&s_tile[wid][0][0], u_acc, 20, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = idx >> 4, col = idx & 15;
            int gi = mt * 16 + r;
            s_out_t[wid][r][col] = wy_from_f32((gi < L_len) ? s_tile[wid][r][col] : 0.0f);
        }
        __syncwarp();
        const uint4* src4 = reinterpret_cast<const uint4*>(&s_out_t[wid][0][0]);
        uint4* dst4 = reinterpret_cast<uint4*>(U_dst + vh * (kChunkVirt * 16) + mt * 256);
        dst4[lane] = src4[lane];
        __syncwarp();
    }
#endif
}

// (SM80+): V=8 Split (384 blocks = 2.04 blocks/SM on 188-SM Blackwell!)
//   Direct PTX ldmatrix + mma.sync.m16n8k16 with Register-Direct H^T[64, 8] (4 FP32 regs/thread!):
//   - ZERO s_U FP32 SMEM, ZERO dh_tile SMEM -> ONLY 8.5 KiB SMEM!
//   - HALF the mma.sync ops per chunk (4 + 3 = 7 m16n8k16 vs 14 for V=16)!
//   - H^T stays 100% in mma D-fragment registers across all chunks -> ZERO SMEM round-trips!
__global__ void __launch_bounds__(128, 6) k_gdp_wy_recur_h_v8(
    const uint16_t* __restrict__ wy_K_norm_raw,
    const uint16_t* __restrict__ wy_W_raw,
    uint16_t* __restrict__ wy_U_raw,          // IN: U[sub, HV, 4, 48, 8], OUT: U_delta
    const float* __restrict__ wy_G_raw,       // [sub, HV, 16]
    uint16_t* __restrict__ wy_H_raw,          // OUT: H_c[sub, HV, 4, 8, 64] (== [sub, HV, 32, 64]!)
    const int32_t* __restrict__ chunk_len,
    const int32_t* __restrict__ seq_slots,
    void* __restrict__ ssm_state_raw,
    int c_begin,
    int sub_chunks,
    int HV,
    int HK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int hv = blockIdx.x >> 2;
    const int v8 = blockIdx.x & 3;   // 0..3 -> V[v8*8 .. v8*8+7]
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;        // 0..3 -> K[wid*16 .. wid*16+15]
    const int lane = tid & 31;
    const int g = lane >> 2;         // 0..7
    const int t2 = (lane & 3) * 2;   // 0, 2, 4, 6
    const int v0 = v8 * 8;
    const int k0 = wid * 16;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);

    // Load H^T[64, 8] directly into mma.sync.m16n8k16 D-fragment registers (ONLY 4 FP32 regs/thread!)
    const size_t h_slot_off = (static_cast<size_t>(slot) * HV + hv) * (kHeadK * kHeadV);
    const float* h_src = reinterpret_cast<const float*>(ssm_state_raw) + h_slot_off;
    float h0 = h_src[(k0 + g)     * kHeadV + v0 + t2];
    float h1 = h_src[(k0 + g)     * kHeadV + v0 + t2 + 1];
    float h2 = h_src[(k0 + g + 8) * kHeadV + v0 + t2];
    float h3 = h_src[(k0 + g + 8) * kHeadV + v0 + t2 + 1];

    // Total SMEM: ONLY 8,064 bytes (<= 8 KiB -> 10+ blocks/SM!)
    __shared__ WyWmmaT s_W[kChunkVirt][kHeadK]; // 6,144 B (W -> K_dec)
    __shared__ WyWmmaT s_Hw[8][kHeadK];         // 1,024 B (H[8, 64] BF16)
    __shared__ WyWmmaT s_Uw[kChunkVirt][8];     //   768 B (U -> U_delta)
    __shared__ float s_G[kChunkReal];           //    64 B
    __shared__ float s_dec_end[kChunkReal];     //    64 B

    const WyWmmaT* K_all = reinterpret_cast<const WyWmmaT*>(wy_K_norm_raw);
    const WyWmmaT* W_all = reinterpret_cast<const WyWmmaT*>(wy_W_raw);
    WyWmmaT* U_all = reinterpret_cast<WyWmmaT*>(wy_U_raw);
    WyWmmaT* H_all = reinterpret_cast<WyWmmaT*>(wy_H_raw);

    const int ldm_ar = lane & 15;
    const int ldm_ac = (lane >> 4) * 8;
    const int ldm_br = lane & 7;
    const int ldm_bc = ((lane >> 3) & 1) * 8;
    const int ldm_tr = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_tc = ((lane >> 3) & 1) * 8;

    for (int lc = 0; lc < sub_chunks; ++lc) {
        const int c = c_begin + lc;
        const int C_len = chunk_len[c];
        const int L_len = C_len * 3;
        const size_t hk_idx = static_cast<size_t>(c) * HK + ih;
        const size_t hv_idx = static_cast<size_t>(lc) * HV + hv;
        const size_t u_base = hv_idx * (kChunkVirt * kHeadV) + v8 * (kChunkVirt * 8);
        const size_t h_base = hv_idx * (kHeadV * kHeadK) + v8 * (8 * kHeadK);

        if (tid < kChunkReal) {
            s_G[tid] = __ldg(wy_G_raw + hv_idx * kChunkReal + tid);
        }
        // Pack register H^T[64, 8] -> s_Hw[8, 64] BF16 (4 scalar BF16 stores/thread)
        s_Hw[t2    ][k0 + g    ] = __float2bfloat16(h0);
        s_Hw[t2 + 1][k0 + g    ] = __float2bfloat16(h1);
        s_Hw[t2    ][k0 + g + 8] = __float2bfloat16(h2);
        s_Hw[t2 + 1][k0 + g + 8] = __float2bfloat16(h3);

        const uint4* W_src4 = reinterpret_cast<const uint4*>(W_all + hv_idx * (kChunkVirt * kHeadK));
        uint4* s_W4 = reinterpret_cast<uint4*>(&s_W[0][0]);
        #pragma unroll
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) s_W4[i] = __ldg(W_src4 + i);

        if (tid < (kChunkVirt * 8) / 8) {
            reinterpret_cast<uint4*>(&s_Uw[0][0])[tid] = __ldg(reinterpret_cast<const uint4*>(U_all + u_base) + tid);
        }
        __syncthreads();

        // Coalesced 128-bit store of H_c[8, 64] -> wy_H (64 uint4s -> tid < 64) + s_dec_end!
        if (tid < (8 * kHeadK) / 8) {
            reinterpret_cast<uint4*>(H_all + h_base)[tid] = reinterpret_cast<const uint4*>(&s_Hw[0][0])[tid];
        }
        const float g_last = s_G[C_len - 1];
        if (tid < kChunkReal) {
            s_dec_end[tid] = (tid < C_len) ? __expf(g_last - s_G[tid]) : 0.0f;
        }

        // WMMA #1 (Warps 0..2): U_delta[48, 8] = U - W @ H^T directly in registers! (ONLY 4 mma.sync/warp!)
        if (wid < 3) {
            const int r0 = wid * 16 + g;
            const int r1 = r0 + 8;
            float d0 = -__bfloat162float(s_Uw[r0][t2    ]);
            float d1 = -__bfloat162float(s_Uw[r0][t2 + 1]);
            float d2 = -__bfloat162float(s_Uw[r1][t2    ]);
            float d3 = -__bfloat162float(s_Uw[r1][t2 + 1]);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a0, a1, a2, a3, b0, b1;
                wy_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid * 16 + ldm_ar][kt * 16 + ldm_ac]);
                wy_ldmatrix_x2(b0, b1, &s_Hw[ldm_br][kt * 16 + ldm_bc]);
                wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t p0 = (r0 < L_len) ? wy_pack_bf16x2(-d0, -d1) : 0u;
            const uint32_t p1 = (r1 < L_len) ? wy_pack_bf16x2(-d2, -d3) : 0u;
            *reinterpret_cast<uint32_t*>(&s_Uw[r0][t2])       = p0;
            *reinterpret_cast<uint32_t*>(&s_Uw[r1][t2])       = p1;
            *reinterpret_cast<uint32_t*>(U_all + u_base + r0 * 8 + t2) = p0;
            *reinterpret_cast<uint32_t*>(U_all + u_base + r1 * 8 + t2) = p1;
        }
        __syncthreads();

        // Load K_dec[48, 64] -> s_W[48, 64] (zero integer division!)
        const uint4* K_src4 = reinterpret_cast<const uint4*>(K_all + hk_idx * (kChunkVirt * kHeadK));
        #pragma unroll
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
            int j = i >> 3;
            float sc = (j < L_len) ? s_dec_end[(j * 0x5556) >> 16] : 0.0f;
            uint4 raw = __ldg(K_src4 + i);
            const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
            uint4 out;
            WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(wy_to_f32(src[e]) * sc);
            s_W4[i] = out;
        }
        __syncthreads();

        // WMMA #2 (ALL 4 WARPS): H^T[64, 8] = exp(g_last)*H^T + K_dec^T @ U_delta DIRECTLY IN h0..h3!
        const float decay_chunk = __expf(g_last);
        h0 *= decay_chunk; h1 *= decay_chunk; h2 *= decay_chunk; h3 *= decay_chunk;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            uint32_t a0, a1, a2, a3, b0, b1;
            wy_ldmatrix_x4_trans(a0, a1, a2, a3, &s_W[kt * 16 + ldm_tr][k0 + ldm_tc]);
            wy_ldmatrix_x2_trans(b0, b1, &s_Uw[kt * 16 + ldm_ar][0]);
            wy_mma_m16n8k16_bf16(h0, h1, h2, h3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    // Store final H^T[64, 8] back to global ssm_state_raw!
    float* h_dst = reinterpret_cast<float*>(ssm_state_raw) + h_slot_off;
    h_dst[(k0 + g)     * kHeadV + v0 + t2    ] = h0;
    h_dst[(k0 + g)     * kHeadV + v0 + t2 + 1] = h1;
    h_dst[(k0 + g + 8) * kHeadV + v0 + t2    ] = h2;
    h_dst[(k0 + g + 8) * kHeadV + v0 + t2 + 1] = h3;
#else
    (void)wy_K_norm_raw; (void)wy_W_raw; (void)wy_U_raw; (void)wy_G_raw;
    (void)wy_H_raw; (void)chunk_len; (void)seq_slots; (void)ssm_state_raw;
    (void)c_begin; (void)sub_chunks; (void)HV; (void)HK;
#endif
}

// Stage 3 (SM75 fallback): V-Split (V=16) L2-Hot Zero-Bank-Conflict Pure-WMMA Chunk State Recurrence!
//   Grid: (HV * 2 = 192, num_seqs), Block: 128 (4 warps) -> ONLY 7 WMMAs/chunk, 8 regs/thr, 100% lane util!
template <bool SSM_FP16>
__global__ void __launch_bounds__(128, 4) k_gdp_wy_recur_h_v16(
    const uint16_t* __restrict__ wy_K_norm_raw,
    const uint16_t* __restrict__ wy_W_raw,
    uint16_t* __restrict__ wy_U_raw,          // IN: U[sub, HV, 2, 48, 16], OUT: U_delta
    const float* __restrict__ wy_G_raw,       // [sub, HV, 16]
    uint16_t* __restrict__ wy_H_raw,          // OUT: H_c[sub, HV, 2, 16, 64]
    const int32_t* __restrict__ chunk_len,
    const int32_t* __restrict__ seq_slots,
    void* __restrict__ ssm_state_raw,
    float* __restrict__ ssm_scale,
    int c_begin,
    int sub_chunks,
    int HV,
    int HK) {
    using namespace nvcuda;
    const int hv = blockIdx.x >> 1;
    const int vh = blockIdx.x & 1;   // 0 -> V[0..15], 1 -> V[16..31]
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v_loc = lane & 15;     // 0..15
    const int k_sub = lane >> 4;     // 0..1
    const int v_abs = vh * 16 + v_loc;
    const int k_off = wid * 16 + k_sub * 8; // 0..56 step 8

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);

    float h_reg[8];
    const size_t h_slot_off = (static_cast<size_t>(slot) * HV + hv) * (kHeadK * kHeadV);
    if constexpr (SSM_FP16) {
        const __half* h_src = reinterpret_cast<const __half*>(ssm_state_raw) + h_slot_off;
        const float sc = __ldg(ssm_scale + static_cast<size_t>(slot) * HV + hv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) h_reg[j] = __half2float(h_src[(k_off + j) * kHeadV + v_abs]) * sc;
    } else {
        const float* h_src = reinterpret_cast<const float*>(ssm_state_raw) + h_slot_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) h_reg[j] = h_src[(k_off + j) * kHeadV + v_abs];
    }

    // Padded SMEM -> ZERO 32-way bank conflicts! Total: 15.9 KiB (4+ blocks/SM!)
    __shared__ WyWmmaT s_W[kChunkVirt][kHeadK];    // 6,144 B (W -> K_dec)
    __shared__ union {
        WyWmmaT Hw[16][72];                        // 2,304 B (+8 bf16 pad -> valid WMMA ld=72!)
        float dh_tile[4][16][20];                  // 5,120 B (+4 float pad -> 0 bank conflicts!)
    } smem_h;                                      // 5,120 B
    __shared__ float s_U[kChunkVirt][20];          // 3,840 B (+4 float pad -> valid WMMA ld=20!)
    __shared__ WyWmmaT s_Uw[kChunkVirt][16];       // 1,536 B
    __shared__ float s_G[kChunkReal];              //    64 B
    __shared__ float s_dec_end[kChunkReal];        //    64 B

    const WyWmmaT* K_all = reinterpret_cast<const WyWmmaT*>(wy_K_norm_raw);
    const WyWmmaT* W_all = reinterpret_cast<const WyWmmaT*>(wy_W_raw);
    WyWmmaT* U_all = reinterpret_cast<WyWmmaT*>(wy_U_raw);
    WyWmmaT* H_all = reinterpret_cast<WyWmmaT*>(wy_H_raw);

    for (int lc = 0; lc < sub_chunks; ++lc) {
        const int c = c_begin + lc;
        const int C_len = chunk_len[c];
        const int L_len = C_len * 3;
        const size_t hk_idx = static_cast<size_t>(c) * HK + ih;
        const size_t hv_idx = static_cast<size_t>(lc) * HV + hv;
        const size_t u_base = hv_idx * (kChunkVirt * kHeadV) + vh * (kChunkVirt * 16);
        const size_t h_base = hv_idx * (kHeadV * kHeadK) + vh * (16 * kHeadK);

        if (tid < kChunkReal) {
            s_G[tid] = __ldg(wy_G_raw + hv_idx * kChunkReal + tid);
        }
        // Pack H -> padded s_Hw[16][72] AND directly store contiguous uint4 -> wy_H!
        {
            uint4 h_pack;
            WyWmmaT* hp = reinterpret_cast<WyWmmaT*>(&h_pack);
            #pragma unroll
            for (int j = 0; j < 8; ++j) hp[j] = wy_from_f32(h_reg[j]);
            *reinterpret_cast<uint4*>(&smem_h.Hw[v_loc][k_off]) = h_pack;
            reinterpret_cast<uint4*>(H_all + h_base)[v_loc * 8 + (k_off >> 3)] = h_pack;
        }
        const uint4* W_src4 = reinterpret_cast<const uint4*>(W_all + hv_idx * (kChunkVirt * kHeadK));
        uint4* s_W4 = reinterpret_cast<uint4*>(&s_W[0][0]);
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) s_W4[i] = __ldg(W_src4 + i);

        const uint4* U_src4 = reinterpret_cast<const uint4*>(U_all + u_base);
        for (int i = tid; i < (kChunkVirt * 16) / 8; i += 128) {
            int r = i >> 1, c8 = (i & 1) * 8;
            uint4 raw = __ldg(U_src4 + i);
            const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
            float* dst = &s_U[r][c8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = -wy_to_f32(src[e]);
        }
        __syncthreads();

        const float g_last = s_G[C_len - 1];
        if (tid < kChunkReal) {
            s_dec_end[tid] = (tid < C_len) ? expf(g_last - s_G[tid]) : 0.0f;
        }

        // WMMA #1: ONLY 3 tiles (warps 0..2) for s_U[48,16] += W[48,64] @ Hw[16,64]^T (= -U_delta)!
        if (wid < 3) {
            int mt = wid;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(acc, &s_U[mt * 16][0], 20, wmma::mem_row_major);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> wf;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::col_major> hf;
                wmma::load_matrix_sync(wf, &s_W[mt * 16][kt * 16], kHeadK);
                wmma::load_matrix_sync(hf, &smem_h.Hw[0][kt * 16], 72);
                wmma::mma_sync(acc, wf, hf, acc);
            }
            wmma::store_matrix_sync(&s_U[mt * 16][0], acc, 20, wmma::mem_row_major);
        }
        __syncthreads();

        // Pack U_delta = -s_U -> s_Uw & write back to wy_U; load K_dec -> s_W
        uint4* U_dst4 = reinterpret_cast<uint4*>(U_all + u_base);
        uint4* s_Uw4 = reinterpret_cast<uint4*>(&s_Uw[0][0]);
        for (int i = tid; i < (kChunkVirt * 16) / 8; i += 128) {
            int r = i >> 1, c8 = (i & 1) * 8;
            const float* src = &s_U[r][c8];
            uint4 out;
            WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32((r < L_len) ? -src[e] : 0.0f);
            s_Uw4[i] = out;
            U_dst4[i] = out;
        }
        // Zero integer division in K_dec scaling!
        const uint4* K_src4 = reinterpret_cast<const uint4*>(K_all + hk_idx * (kChunkVirt * kHeadK));
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
            int j = i >> 3;
            float sc = (j < L_len) ? s_dec_end[(j * 0x5556) >> 16] : 0.0f;
            uint4 raw = __ldg(K_src4 + i);
            const WyWmmaT* src = reinterpret_cast<const WyWmmaT*>(&raw);
            uint4 out;
            WyWmmaT* dst = reinterpret_cast<WyWmmaT*>(&out);
            #pragma unroll
            for (int e = 0; e < 8; ++e) dst[e] = wy_from_f32(wy_to_f32(src[e]) * sc);
            s_W4[i] = out;
        }
        __syncthreads();

        // WMMA #2: ONLY 1 tile/warp (all 4 warps = 100% lane utilization!): H = dec*H + U_delta^T @ K_dec!
        const float decay_chunk = expf(g_last);
        #pragma unroll
        for (int j = 0; j < 8; ++j) h_reg[j] *= decay_chunk;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> dh;
        wmma::fill_fragment(dh, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::col_major> ut;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> kd;
            wmma::load_matrix_sync(ut, &s_Uw[kt * 16][0], 16);
            wmma::load_matrix_sync(kd, &s_W[kt * 16][wid * 16], kHeadK);
            wmma::mma_sync(dh, ut, kd, dh);
        }
        wmma::store_matrix_sync(&smem_h.dh_tile[wid][0][0], dh, 20, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 8; ++j) h_reg[j] += smem_h.dh_tile[wid][v_loc][k_sub * 8 + j];
        __syncthreads();
    }

    if constexpr (!SSM_FP16) {
        float* h_dst = reinterpret_cast<float*>(ssm_state_raw) + h_slot_off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) h_dst[(k_off + j) * kHeadV + v_abs] = h_reg[j];
    }
}

// Stage 4: Parallel Output across (sub_chunks, HV=96) -> O = exp(G)*(Q@H^T) + M@U_delta
// (SM80+): Direct PTX mma.sync.m16n8k16 register-fused O_inter + O_intra (ZERO s_O SMEM!)
__global__ void __launch_bounds__(128, 6) k_gdp_wy_output_o(
    const uint16_t* __restrict__ wy_Q_norm_raw,
    const float* __restrict__ wy_M_raw,
    const uint16_t* __restrict__ wy_H_raw,       // [sub, HV, 2, 16, 64]
    const uint16_t* __restrict__ wy_U_delta_raw, // [sub, HV, 2, 48, 16]
    const float* __restrict__ wy_G_raw,
    const int32_t* __restrict__ chunk_tok0,
    const int32_t* __restrict__ chunk_len,
    __nv_bfloat16* __restrict__ core_out,
    int c_base,
    int HV,
    int HK) {
    using namespace nvcuda;
    const int lc = blockIdx.x;
    const int c = c_base + lc;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int tok0 = chunk_tok0[c];
    const int C_len = chunk_len[c];
    const int ih = hv / (HV / HK);
    const int VDIM = HV * kHeadV;
    const size_t hk_idx = static_cast<size_t>(c) * HK + ih;
    const size_t hv_idx = static_cast<size_t>(lc) * HV + hv;

    __shared__ WyWmmaT s_Qw[kChunkReal][kHeadK];    // 2,048 B
    __shared__ WyWmmaT s_Hw[kHeadV][kHeadK];        // 4,096 B
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ WyWmmaT s_Uw[4][kChunkVirt][8];      // 3,072 B (V8-split contiguous!)
#else
    __shared__ WyWmmaT s_Uw[2][kChunkVirt][16];     // 3,072 B
#endif
    __shared__ WyWmmaT s_Mw[kChunkReal][kChunkVirt];// 1,536 B
    __shared__ float s_G[kChunkReal];               //    64 B
    __shared__ float s_expG[kChunkReal];            //    64 B
    __shared__ float s_dec16[kChunkReal][kChunkReal];// 1,024 B
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    __shared__ float s_O_inter[kChunkReal][kHeadV];
    __shared__ float s_O_intra[kChunkReal][kHeadV];
#endif

    if (tid < kChunkReal) {
        float g = __ldg(wy_G_raw + hv_idx * kChunkReal + tid);
        s_G[tid] = g;
        s_expG[tid] = __expf(g);
    }

    const uint4* Q_src4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const WyWmmaT*>(wy_Q_norm_raw) + hk_idx * (kChunkReal * kHeadK));
    uint4* s_Qw4 = reinterpret_cast<uint4*>(&s_Qw[0][0]);
    for (int i = tid; i < (kChunkReal * kHeadK) / 8; i += 128) s_Qw4[i] = __ldg(Q_src4 + i);

    const uint4* H_src4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const WyWmmaT*>(wy_H_raw) + hv_idx * (kHeadV * kHeadK));
    uint4* s_Hw4 = reinterpret_cast<uint4*>(&s_Hw[0][0]);
    for (int i = tid; i < (kHeadV * kHeadK) / 8; i += 128) s_Hw4[i] = __ldg(H_src4 + i);

    const uint4* U_src4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const WyWmmaT*>(wy_U_delta_raw) + hv_idx * (kChunkVirt * kHeadV));
    uint4* s_Uw4 = reinterpret_cast<uint4*>(&s_Uw[0][0][0]);
    for (int i = tid; i < (kChunkVirt * kHeadV) / 8; i += 128) s_Uw4[i] = __ldg(U_src4 + i);
    __syncthreads();

    {
        int ti = tid >> 4, tj = tid & 15;
        s_dec16[ti][tj] = (ti >= tj) ? __expf(s_G[ti] - s_G[tj]) : 0.0f;
        int ti2 = ti + 8;
        s_dec16[ti2][tj] = (ti2 >= tj) ? __expf(s_G[ti2] - s_G[tj]) : 0.0f;
    }
    __syncthreads();

    const float* M_src = wy_M_raw + hk_idx * (kChunkReal * kChunkVirt);
    for (int idx = tid; idx < kChunkReal * kChunkVirt; idx += 128) {
        int t = idx / kChunkVirt, j = idx - t * kChunkVirt;
        float val = (t < C_len && j <= 3 * t + 2) ? (s_dec16[t][(j * 0x5556) >> 16] * __ldg(M_src + idx)) : 0.0f;
        s_Mw[t][j] = wy_from_f32(val);
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int v8 = wid;
    const int v_col0 = wid * 8;
    const int ldm_ar = lane & 15;
    const int ldm_ac = (lane >> 4) * 8;
    const int ldm_br = lane & 7;
    const int ldm_bc = ((lane >> 3) & 1) * 8;

    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        uint32_t a0, a1, a2, a3, b0, b1;
        wy_ldmatrix_x4(a0, a1, a2, a3, &s_Qw[ldm_ar][kt * 16 + ldm_ac]);
        wy_ldmatrix_x2(b0, b1, &s_Hw[v_col0 + ldm_br][kt * 16 + ldm_bc]);
        wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    const int g = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const float eg0 = s_expG[g];
    const float eg1 = s_expG[g + 8];
    d0 *= eg0; d1 *= eg0;
    d2 *= eg1; d3 *= eg1;

    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        uint32_t a0, a1, a2, a3, b0, b1;
        wy_ldmatrix_x4(a0, a1, a2, a3, &s_Mw[ldm_ar][kt * 16 + ldm_ac]);
        wy_ldmatrix_x2_trans(b0, b1, &s_Uw[v8][kt * 16 + ldm_ar][0]);
        wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    if (g < C_len) {
        *reinterpret_cast<uint32_t*>(core_out + static_cast<size_t>(tok0 + g) * VDIM + hv * kHeadV + v_col0 + t2) =
            wy_pack_bf16x2(d0, d1);
    }
    if (g + 8 < C_len) {
        *reinterpret_cast<uint32_t*>(core_out + static_cast<size_t>(tok0 + g + 8) * VDIM + hv * kHeadV + v_col0 + t2) =
            wy_pack_bf16x2(d2, d3);
    }
#else
    (void)lane;
    if (wid < 2) {
        int vh = wid;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
        wmma::fill_fragment(o_acc, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> qf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::col_major> hf;
            wmma::load_matrix_sync(qf, &s_Qw[0][kt * 16], kHeadK);
            wmma::load_matrix_sync(hf, &s_Hw[vh * 16][kt * 16], kHeadK);
            wmma::mma_sync(o_acc, qf, hf, o_acc);
        }
        wmma::store_matrix_sync(&s_O_inter[0][vh * 16], o_acc, kHeadV, wmma::mem_row_major);
    } else {
        int vh = wid - 2;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
        wmma::fill_fragment(o_acc, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, WyWmmaT, wmma::row_major> mf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, WyWmmaT, wmma::row_major> uf;
            wmma::load_matrix_sync(mf, &s_Mw[0][kt * 16], kChunkVirt);
            wmma::load_matrix_sync(uf, &s_Uw[vh][kt * 16][0], 16);
            wmma::mma_sync(o_acc, mf, uf, o_acc);
        }
        wmma::store_matrix_sync(&s_O_intra[0][vh * 16], o_acc, kHeadV, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < kChunkReal * kHeadV; idx += 128) {
        int t = idx >> 5, v = idx & 31;
        if (t < C_len) {
            float val = fmaf(s_expG[t], s_O_inter[t][v], s_O_intra[t][v]);
            core_out[static_cast<size_t>(tok0 + t) * VDIM + hv * kHeadV + v] = __float2bfloat16(val);
        }
    }
#endif
}

// ============================================================================
// Pure cp.async Double-Buffered Register-Direct Recurrence (SM80+)
//   - Keeps serial loop 100% minimal (NO output_o / dec16 / M inside serial chain!)
//   - Double-buffered cp.async hides L2 latency for W, U, G (next chunk) AND K (cur chunk)
//     behind Tensor Core mma.sync.m16n8k16!
//   - Hardware __hmul2 BF16x2 in-place K_dec scaling (4x fewer ALU ops than fp32 scalar!)
//   - Only 3 __syncthreads() per chunk (down from 4), 21.2 KiB SMEM -> 4 blocks/SM!
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_gdp_wy_recur_h_v8_pipe(
    const uint16_t* __restrict__ wy_K_norm_raw,
    const uint16_t* __restrict__ wy_W_raw,
    uint16_t* __restrict__ wy_U_raw,          // IN: U[sub, HV, 4, 48, 8], OUT: U_delta
    const float* __restrict__ wy_G_raw,       // [sub, HV, 16]
    uint16_t* __restrict__ wy_H_raw,          // OUT: H_c[sub, HV, 4, 8, 64]
    const int32_t* __restrict__ chunk_len,
    const int32_t* __restrict__ seq_slots,
    void* __restrict__ ssm_state_raw,
    int c_begin,
    int sub_chunks,
    int HV,
    int HK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int hv = blockIdx.x >> 2;
    const int v8 = blockIdx.x & 3;
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int slot = seq_slots[seq_idx];
    const int ih = hv / (HV / HK);
    const int g = lane >> 2;
    const int t2 = (lane & 3) * 2;
    const int v0 = v8 * 8;
    const int k0 = wid * 16;

    const size_t h_slot_off = (static_cast<size_t>(slot) * HV + hv) * (kHeadK * kHeadV);
    const float* h_src = reinterpret_cast<const float*>(ssm_state_raw) + h_slot_off;
    float h0 = h_src[(k0 + g)     * kHeadV + v0 + t2];
    float h1 = h_src[(k0 + g)     * kHeadV + v0 + t2 + 1];
    float h2 = h_src[(k0 + g + 8) * kHeadV + v0 + t2];
    float h3 = h_src[(k0 + g + 8) * kHeadV + v0 + t2 + 1];

    __shared__ WyWmmaT s_W[2][kChunkVirt][kHeadK]; // 12,288 B
    __shared__ WyWmmaT s_K[kChunkVirt][kHeadK];    //  6,144 B
    __shared__ WyWmmaT s_Uw[2][kChunkVirt][8];     //  1,536 B
    __shared__ WyWmmaT s_Hw[8][kHeadK];            //  1,024 B
    __shared__ float s_G[2][kChunkReal];           //    128 B
    __shared__ __nv_bfloat162 s_dec_end2[kChunkReal]; // 64 B
    // Total SMEM: 21,184 B (20.7 KiB -> 4 blocks/SM on Blackwell!)

    const WyWmmaT* K_all = reinterpret_cast<const WyWmmaT*>(wy_K_norm_raw);
    const WyWmmaT* W_all = reinterpret_cast<const WyWmmaT*>(wy_W_raw);
    WyWmmaT* U_all = reinterpret_cast<WyWmmaT*>(wy_U_raw);
    WyWmmaT* H_all = reinterpret_cast<WyWmmaT*>(wy_H_raw);

    const int ldm_ar = lane & 15;
    const int ldm_ac = (lane >> 4) * 8;
    const int ldm_br = lane & 7;
    const int ldm_bc = ((lane >> 3) & 1) * 8;
    const int ldm_tr = ((lane >> 4) * 8) + (lane & 7);
    const int ldm_tc = ((lane >> 3) & 1) * 8;

    auto prefetch_wug = [&](int lc_p, int buf) {
        const size_t hv_p = static_cast<size_t>(lc_p) * HV + hv;
        const WyWmmaT* w_src = W_all + hv_p * (kChunkVirt * kHeadK);
        #pragma unroll
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
            wy_cp_async_16(&s_W[buf][0][0] + i * 8, w_src + i * 8);
        }
        if (tid < (kChunkVirt * 8) / 8) {
            const WyWmmaT* u_src = U_all + hv_p * (kChunkVirt * kHeadV) + v8 * (kChunkVirt * 8);
            wy_cp_async_16(&s_Uw[buf][0][0] + tid * 8, u_src + tid * 8);
        }
        if (tid < 4) {
            wy_cp_async_16(&s_G[buf][tid * 4], wy_G_raw + hv_p * kChunkReal + tid * 4);
        }
        wy_cp_async_commit();
    };

    prefetch_wug(0, 0);
    wy_cp_async_wait<0>();
    __syncthreads();

    for (int lc = 0; lc < sub_chunks; ++lc) {
        const int cur = lc & 1;
        const int nxt = cur ^ 1;
        const int c = c_begin + lc;
        const int C_len = chunk_len[c];
        const int L_len = C_len * 3;
        const size_t hk_idx = static_cast<size_t>(c) * HK + ih;
        const size_t hv_idx = static_cast<size_t>(lc) * HV + hv;
        const size_t u_base = hv_idx * (kChunkVirt * kHeadV) + v8 * (kChunkVirt * 8);
        const size_t h_base = hv_idx * (kHeadV * kHeadK) + v8 * (8 * kHeadK);

        // Step 1: Launch cp.async for K[lc] while packing H_c -> s_Hw and computing s_dec_end2!
        {
            const WyWmmaT* k_src = K_all + hk_idx * (kChunkVirt * kHeadK);
            #pragma unroll
            for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
                wy_cp_async_16(&s_K[0][0] + i * 8, k_src + i * 8);
            }
            wy_cp_async_commit();
        }
        s_Hw[t2    ][k0 + g    ] = __float2bfloat16(h0);
        s_Hw[t2 + 1][k0 + g    ] = __float2bfloat16(h1);
        s_Hw[t2    ][k0 + g + 8] = __float2bfloat16(h2);
        s_Hw[t2 + 1][k0 + g + 8] = __float2bfloat16(h3);

        const float g_last = s_G[cur][C_len - 1];
        if (tid < kChunkReal) {
            float sc = (tid < C_len) ? __expf(g_last - s_G[cur][tid]) : 0.0f;
            s_dec_end2[tid] = __float2bfloat162_rn(sc);
        }
        __syncthreads();

        // Step 2: Store H_c -> wy_H (64 uint4s) + WMMA #1 (Warps 0..2) while K[lc] flies via cp.async!
        if (wid == 3) {
            // Warp 3 (32 lanes x 2 uint4s = 64 uint4s) writes H_c -> wy_H while Warps 0..2 run WMMA #1!
            uint4* h_dst4 = reinterpret_cast<uint4*>(H_all + h_base);
            const uint4* h_src4 = reinterpret_cast<const uint4*>(&s_Hw[0][0]);
            h_dst4[lane]      = h_src4[lane];
            h_dst4[lane + 32] = h_src4[lane + 32];
        } else {
            const int r0 = wid * 16 + g;
            const int r1 = r0 + 8;
            float d0 = -__bfloat162float(s_Uw[cur][r0][t2    ]);
            float d1 = -__bfloat162float(s_Uw[cur][r0][t2 + 1]);
            float d2 = -__bfloat162float(s_Uw[cur][r1][t2    ]);
            float d3 = -__bfloat162float(s_Uw[cur][r1][t2 + 1]);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a0, a1, a2, a3, b0, b1;
                wy_ldmatrix_x4(a0, a1, a2, a3, &s_W[cur][wid * 16 + ldm_ar][kt * 16 + ldm_ac]);
                wy_ldmatrix_x2(b0, b1, &s_Hw[ldm_br][kt * 16 + ldm_bc]);
                wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t p0 = (r0 < L_len) ? wy_pack_bf16x2(-d0, -d1) : 0u;
            const uint32_t p1 = (r1 < L_len) ? wy_pack_bf16x2(-d2, -d3) : 0u;
            *reinterpret_cast<uint32_t*>(&s_Uw[cur][r0][t2])       = p0;
            *reinterpret_cast<uint32_t*>(&s_Uw[cur][r1][t2])       = p1;
            *reinterpret_cast<uint32_t*>(U_all + u_base + r0 * 8 + t2) = p0;
            *reinterpret_cast<uint32_t*>(U_all + u_base + r1 * 8 + t2) = p1;
        }

        // Step 3: Wait for THIS thread's K[lc], kick off cp.async for lc+1, BF16x2 scale s_K!
        wy_cp_async_wait<0>();
        if (lc + 1 < sub_chunks) {
            prefetch_wug(lc + 1, nxt);
        }
        uint4* s_K4 = reinterpret_cast<uint4*>(&s_K[0][0]);
        const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0f);
        #pragma unroll
        for (int i = tid; i < (kChunkVirt * kHeadK) / 8; i += 128) {
            int j = i >> 3;
            __nv_bfloat162 sc2 = (j < L_len) ? s_dec_end2[(j * 0x5556) >> 16] : zero2;
            uint4 raw = s_K4[i];
            __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&raw);
            v2[0] = __hmul2(v2[0], sc2);
            v2[1] = __hmul2(v2[1], sc2);
            v2[2] = __hmul2(v2[2], sc2);
            v2[3] = __hmul2(v2[3], sc2);
            s_K4[i] = raw;
        }
        __syncthreads();

        // Step 4: WMMA #2 (All 4 warps) while lc+1's W, U, G fly via cp.async!
        const float decay_chunk = __expf(g_last);
        h0 *= decay_chunk; h1 *= decay_chunk; h2 *= decay_chunk; h3 *= decay_chunk;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            uint32_t a0, a1, a2, a3, b0, b1;
            wy_ldmatrix_x4_trans(a0, a1, a2, a3, &s_K[kt * 16 + ldm_tr][k0 + ldm_tc]);
            wy_ldmatrix_x2_trans(b0, b1, &s_Uw[cur][kt * 16 + ldm_ar][0]);
            wy_mma_m16n8k16_bf16(h0, h1, h2, h3, a0, a1, a2, a3, b0, b1);
        }

        if (lc + 1 < sub_chunks) {
            wy_cp_async_wait<0>();
            __syncthreads();
        }
    }

    float* h_dst = reinterpret_cast<float*>(ssm_state_raw) + h_slot_off;
    h_dst[(k0 + g)     * kHeadV + v0 + t2    ] = h0;
    h_dst[(k0 + g)     * kHeadV + v0 + t2 + 1] = h1;
    h_dst[(k0 + g + 8) * kHeadV + v0 + t2    ] = h2;
    h_dst[(k0 + g + 8) * kHeadV + v0 + t2 + 1] = h3;
#else
    (void)wy_K_norm_raw; (void)wy_W_raw; (void)wy_U_raw; (void)wy_G_raw;
    (void)wy_H_raw; (void)chunk_len; (void)seq_slots; (void)ssm_state_raw;
    (void)c_begin; (void)sub_chunks; (void)HV; (void)HK;
#endif
}

} // namespace

void launch_gdp_fused_wy_prefill_bf16(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* in_proj_out,
    const float* A_log_f32,
    const float* dt_bias_f32,
    void* ssm_state_raw,
    float* ssm_scale,
    bool ssm_fp16,
    __nv_bfloat16* core_out,
    const int32_t* chunk_tok0,
    const int32_t* chunk_len,
    const int32_t* seq_chunk_starts,
    const int32_t* seq_slots,
    uint16_t* wy_K_norm_raw,
    uint16_t* wy_Q_norm_raw,
    float* wy_A_raw,
    float* wy_M_raw,
    int num_seqs,
    int total_chunks,
    int in_proj_stride,
    int b_col_offset,
    int a_col_offset,
    int num_v_heads,
    int num_k_heads,
    cudaStream_t stream,
    uint16_t* wy_W_raw,
    uint16_t* wy_U_raw,
    float* wy_G_raw,
    uint16_t* wy_H_raw) {
    if (num_seqs <= 0 || total_chunks <= 0) return;

    dim3 g1(total_chunks, num_k_heads);
    dim3 b1(128);
    k_gdp_wy_precompute_hk<<<g1, b1, 0, stream>>>(
        conv_out, chunk_tok0, chunk_len,
        wy_K_norm_raw, wy_Q_norm_raw, wy_A_raw, wy_M_raw,
        num_v_heads, num_k_heads);

    if (!ssm_fp16 && num_seqs == 1 &&
        wy_W_raw != nullptr && wy_U_raw != nullptr && wy_G_raw != nullptr && wy_H_raw != nullptr) {
        static int sm_major = -1;
        static int use_pipe = -1;
        if (sm_major < 0) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
            const char* env_p = std::getenv("D2C_WY_PIPE");
            use_pipe = (env_p != nullptr) ? (std::atoi(env_p) != 0 ? 1 : 0) : (sm_major >= 8 ? 1 : 0);
        }
        // Live Blackwell A/B: 32-chunk subwave (41 MiB) leaves >85 MiB L2 for conv_out/in_proj_out
        // and beats 64-chunk by 1.2 ms @ 4K and 6.7 ms @ 16K!
        constexpr int kSubWave = 32;
        for (int c_base = 0; c_base < total_chunks; c_base += kSubWave) {
            const int sub = (total_chunks - c_base < kSubWave) ? (total_chunks - c_base) : kSubWave;
            dim3 g_par(sub, num_v_heads);
            k_gdp_wy_prepare_wu<<<g_par, b1, 0, stream>>>(
                conv_out, in_proj_out, A_log_f32, dt_bias_f32,
                wy_K_norm_raw, wy_A_raw, chunk_tok0, chunk_len,
                wy_W_raw, wy_U_raw, wy_G_raw, c_base,
                in_proj_stride, b_col_offset, a_col_offset,
                num_v_heads, num_k_heads);

            if (sm_major >= 8) {
                dim3 g_rec(num_v_heads * 4, 1);
                if (use_pipe) {
                    k_gdp_wy_recur_h_v8_pipe<<<g_rec, b1, 0, stream>>>(
                        wy_K_norm_raw, wy_W_raw, wy_U_raw, wy_G_raw, wy_H_raw,
                        chunk_len, seq_slots, ssm_state_raw,
                        c_base, sub, num_v_heads, num_k_heads);
                } else {
                    k_gdp_wy_recur_h_v8<<<g_rec, b1, 0, stream>>>(
                        wy_K_norm_raw, wy_W_raw, wy_U_raw, wy_G_raw, wy_H_raw,
                        chunk_len, seq_slots, ssm_state_raw,
                        c_base, sub, num_v_heads, num_k_heads);
                }
            } else {
                dim3 g_rec(num_v_heads * 2, 1);
                k_gdp_wy_recur_h_v16<false><<<g_rec, b1, 0, stream>>>(
                    wy_K_norm_raw, wy_W_raw, wy_U_raw, wy_G_raw, wy_H_raw,
                    chunk_len, seq_slots, ssm_state_raw, nullptr,
                    c_base, sub, num_v_heads, num_k_heads);
            }

            k_gdp_wy_output_o<<<g_par, b1, 0, stream>>>(
                wy_Q_norm_raw, wy_M_raw, wy_H_raw, wy_U_raw, wy_G_raw,
                chunk_tok0, chunk_len, core_out, c_base, num_v_heads, num_k_heads);
        }
        return;
    }

    static bool carved = false;
    if (!carved) {
        cudaFuncSetAttribute(k_gdp_wy_fused_reg_h<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_gdp_wy_fused_reg_h<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        carved = true;
    }

    dim3 g2(num_v_heads, num_seqs);
    if (ssm_fp16) {
        k_gdp_wy_fused_reg_h<true><<<g2, b1, 0, stream>>>(
            conv_out, in_proj_out, A_log_f32, dt_bias_f32,
            wy_K_norm_raw, wy_Q_norm_raw, wy_A_raw, wy_M_raw,
            chunk_tok0, chunk_len, seq_chunk_starts, seq_slots,
            ssm_state_raw, ssm_scale, core_out,
            in_proj_stride, b_col_offset, a_col_offset,
            num_v_heads, num_k_heads);
    } else {
        k_gdp_wy_fused_reg_h<false><<<g2, b1, 0, stream>>>(
            conv_out, in_proj_out, A_log_f32, dt_bias_f32,
            wy_K_norm_raw, wy_Q_norm_raw, wy_A_raw, wy_M_raw,
            chunk_tok0, chunk_len, seq_chunk_starts, seq_slots,
            ssm_state_raw, ssm_scale, core_out,
            in_proj_stride, b_col_offset, a_col_offset,
            num_v_heads, num_k_heads);
    }
}


} // namespace d2c::cuda

#endif // D2C_USE_CUDA

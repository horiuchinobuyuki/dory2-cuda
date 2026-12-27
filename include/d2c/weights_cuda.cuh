#pragma once

#if D2C_USE_CUDA

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

#include "d2c/config.hpp"
#include "d2c/safetensors.hpp"

namespace d2c::cuda {

enum class LinearQuantKind {
    BF16,
    FP8_ROW, // per-row FP32 scale + F8_E4M3 [N, K]
    MXFP8,   // OCP block-32 UE8M0 scale [N, K/32] + F8_E4M3 [N, K]
    NVFP4,    // Blackwell block-16 FP8 scale [N, K/16] + per-row FP32 scale_2 [N] + U8 [N, K/2]
    Q5H,      // Hadamard-128 rotated 4+1-bit Q5_0 (block=64, 5.25 bpp)
    Q5_0_COL, // Unrotated column-major [K, N] Q5_0 (block=64 along N, 5.25 bpp) for lossless sparse ReLU^2!
};

struct Bf16LinearWeight {
    int N = 0; // out_features
    int K = 0; // in_features
    int col_offset = 0; // Slice offset inside parent fused projection (0 for standalone)
    LinearQuantKind quant = LinearQuantKind::BF16;
    bool is_col_major = false; // true when weight is stored transposed [K, N] for coalesced sparse AXPY!

    __nv_bfloat16* d_weight = nullptr;  // BF16/FP16 [N, K]
    uint8_t* d_weight_fp8 = nullptr;    // FP8_ROW/MXFP8 [N, K], NVFP4 [N, K/2], or Q5H w_lo [N, K/2]
    uint8_t* d_block_scales = nullptr;  // MXFP8 UE8M0 [N, K/32] or NVFP4 F8_E4M3 [N, K/16]
    uint32_t* d_q5h_hi = nullptr;       // Q5H packed 1-bit high plane [N, K/32]
    void* d_q5h_scales = nullptr;       // Q5H FP16 scales [N, K/64]
    float* d_row_scales = nullptr;      // FP8_ROW [N] or NVFP4 per-row scale_2 [N]
    bool has_uniform_row_scale = false; // True for MXFP8 (1.0) or NVFP4 with single scalar scale_2 -> direct cublasLt alpha!
    float uniform_row_scale = 1.0f;
    bool is_fp8 = false;                // Kept true for FP8_ROW backward compat

    // When a fused projection (gdp_in_proj / attn_qkv_proj) mixes NVFP4/MXFP8/BF16 across
    // sub-projections in official searched-3p5gb, adjacent same-format runs live here!
    std::vector<Bf16LinearWeight> sub_weights;

    void free_gpu() {
        for (auto& sw : sub_weights) sw.free_gpu();
        sub_weights.clear();
        if (d_weight) {
            cudaFree(d_weight);
            d_weight = nullptr;
        }
        if (d_weight_fp8) {
            cudaFree(d_weight_fp8);
            d_weight_fp8 = nullptr;
        }
        if (d_block_scales) {
            cudaFree(d_block_scales);
            d_block_scales = nullptr;
        }
        if (d_q5h_hi) {
            cudaFree(d_q5h_hi);
            d_q5h_hi = nullptr;
        }
        if (d_q5h_scales) {
            cudaFree(d_q5h_scales);
            d_q5h_scales = nullptr;
        }
        if (d_row_scales) {
            cudaFree(d_row_scales);
            d_row_scales = nullptr;
        }
        is_fp8 = false;
        is_col_major = false;
        quant = LinearQuantKind::BF16;
        col_offset = 0;
        N = 0;
        K = 0;
    }
};

struct LayerWeightsGpu {
    LayerType type = LayerType::MLP;
    __nv_bfloat16* d_norm = nullptr; // [hidden]

    // GDP (linear_attention)
    Bf16LinearWeight gdp_in_proj;   // Fused [z(3072); v(9216); k(1536); q(512); b(288); a(96)] = [14720, 3072]
    __nv_bfloat16* d_conv1d = nullptr; // [11264, 4] BF16
    float* d_A_log = nullptr;          // [96] FP32
    float* d_dt_bias = nullptr;        // [96] FP32
    __nv_bfloat16* d_gdp_norm = nullptr; // [3072] BF16
    Bf16LinearWeight gdp_out_proj;  // [3072, 3072]

    // Full Attention (NoPE GQA 24Q/8KV, hd=128)
    Bf16LinearWeight attn_qkv_proj; // Fused [q(3072); k(1024); v(1024)] = [5120, 3072]
    Bf16LinearWeight attn_o_proj;   // [3072, 3072]

    // MLP (ReLU^2)
    Bf16LinearWeight mlp_up_proj;   // [12288, 3072]
    Bf16LinearWeight mlp_down_proj; // [3072, 12288]

    // Loop Conditioning (layers >= n_input_layers)
    bool has_loop_cond = false;
    __nv_bfloat16* d_cond_table = nullptr; // Precomputed [14, 3*hidden + adapter_rank] BF16
    Bf16LinearWeight cond_down_proj;       // [adapter_rank=256, hidden=3072]
    Bf16LinearWeight cond_up_proj;         // [hidden=3072, adapter_rank=256]

    void free_gpu();
};

struct ModelWeightsGpu {
    __nv_bfloat16* d_embed_tokens = nullptr; // [vocab, hidden] BF16 (nullptr when offloaded to CPU!)
    uint16_t* h_embed_tokens_pinned = nullptr; // CPU-offloaded [vocab, hidden] BF16 (+768 MiB GPU VRAM!)
    int embed_vocab = 0;
    int embed_hidden = 0;
    __nv_bfloat16* d_norm_f = nullptr;       // [hidden] BF16
    Bf16LinearWeight lm_head;                // [vocab, hidden] BF16

    // Loop Seam & State Update
    __nv_bfloat16* d_seam_entry_norm = nullptr; // [hidden] BF16
    __nv_bfloat16* d_seam_table = nullptr;      // Precomputed [14, 4*hidden] BF16
    Bf16LinearWeight state_update_proj;         // [hidden, hidden] BF16
    __nv_bfloat16* d_state_update_bias = nullptr; // [hidden] BF16
    float* d_base_alpha_raw = nullptr;          // [hidden] FP32

    std::vector<LayerWeightsGpu> layers;
    size_t total_gpu_bytes = 0;
    bool has_quantized_weights = false;

    void load_bf16_from_safetensors(
        const SafetensorsStore& store,
        const Dory2Config& cfg,
        cudaStream_t stream);

    // Convert 52 layers' mixer linear projections + state_update_proj + lm_head to per-row FP8 E4M3FN on GPU
    void quantize_linear_weights_fp8(cudaStream_t stream);

    // On-load GPU Hadamard-128 Matryoshka Q5H (5.25 bpp), Q5H_HQ (~5.5 bpp), or Q4H (4.25 bpp)
    void quantize_linear_weights_q5h(bool hq_mode, cudaStream_t stream, bool q4_mode = false);

    // Offload 768 MiB embed_tokens to pinned host RAM (+65K FP8 KV slots on T4!)
    void offload_embed_to_cpu(cudaStream_t stream);

    // Transpose BF16 mlp_down_proj weights [N, K] -> [K, N] for 100% lossless sparse AXPY
    void prepare_sparse_mlp_down_bf16(cudaStream_t stream);

    void free_gpu();
    ~ModelWeightsGpu() { free_gpu(); }
};

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

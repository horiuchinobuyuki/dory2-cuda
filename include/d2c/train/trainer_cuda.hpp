#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "d2c/config.hpp"
#include "d2c/train/adapter.hpp"
#include "d2c/train/dataset.hpp"
#include "d2c/train/train_config.hpp"

#if D2C_USE_CUDA
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "d2c/train/cuda_train_kernels.cuh"
#include "d2c/weights_cuda.cuh"
#endif

namespace d2c::train {

struct StepMetrics {
    int step = 0;
    int num_loops = 1;
    double loss = 0.0;
    double kl_loss = 0.0;
    double reward_margin = 0.0;
    double reward_acc = 0.0;
    double grad_norm = 0.0;
    float lr = 0.0f;
    int tokens = 0;
    int effective_tokens = 0;
    double step_ms = 0.0;
    double tok_per_sec = 0.0;
    double eff_tok_per_sec = 0.0;
    double vram_gib = 0.0;
};

#if D2C_USE_CUDA

class CudaTrainer {
public:
    CudaTrainer() = default;
    ~CudaTrainer();
    CudaTrainer(const CudaTrainer&) = delete;
    CudaTrainer& operator=(const CudaTrainer&) = delete;

    void init(const Dory2Config& model_cfg, const TrainConfig& train_cfg);
    void free_all();

    // Zero accumulated FP32 LoRA gradients
    void zero_grad();

    // Precompute frozen reference (LoRA-OFF) logps once before training loop (--precompute-ref)
    void precompute_dpo_ref_logps(std::vector<PrefixSharedDpoItem>& items, int num_loops);
    void precompute_sft_ref_logps(std::vector<PackedSftBatch>& batches, int num_loops);

    // Run 1 SFT packed micro-batch (forward + chunked CE/KL + K-loop BPTT backward, accumulates LoRA grads)
    double run_sft_microbatch(const PackedSftBatch& batch, int num_loops, float loss_scale,
                              double* out_kl = nullptr, bool eval_only = false);

    // Run 1 Prefix-Sharing DPO / SimPO / APO micro-batch (accumulates LoRA grads)
    double run_dpo_microbatch(const PrefixSharedDpoItem& item, int num_loops, float loss_scale,
                              double* out_margin = nullptr, double* out_acc = nullptr,
                              double* out_kl = nullptr);

    // Clip global grad norm & run fused FP32 AdamW -> BF16 update on all LoRA parameters
    double optimizer_step(float lr);

    // Export current GPU LoRA weights (+ optional companion .d2co optimizer state & PEFT dir)
    bool save_checkpoint(const std::string& d2ca_path, uint64_t step,
                         const std::string& peft_dir = "", std::string* err = nullptr);
    bool load_checkpoint(const std::string& d2ca_path, uint64_t* out_step = nullptr,
                         std::string* err = nullptr);

    // Built-in GPU self-verification: compares ALL CUDA backward kernels against CPU math_ref!
    int run_cuda_grad_parity_selftest();

    // End-to-end 52-layer full-model directional finite-difference gradient check (K=1, K=2, DPO)!
    int run_full_model_grad_check(int num_loops);

    const Dory2Config& model_cfg() const { return model_cfg_; }
    const TrainConfig& train_cfg() const { return train_cfg_; }
    size_t trainable_params() const { return total_lora_params_; }
    double allocated_vram_gib() const;

private:
    struct GpuLoraSlot {
        int layer_idx = 0;
        LoraModuleId mod_id = LoraModuleId::GdpInProj;
        int N = 0;
        int K = 0;
        int r = 0;
        size_t a_offset = 0; // element offset into flat master/grad/m/v/bf16 buffers
        size_t b_offset = 0;
    };

    void init_lora_buffers();
    void ensure_token_buffers(int T, int total_ckpts, int num_branch_slots);

    // Unified quantized/BF16 linear forward & backward (with optional LoRA injection!)
    void linear_fwd(const __nv_bfloat16* X, const d2c::cuda::Bf16LinearWeight& W,
                    __nv_bfloat16* Y, int T, float beta,
                    const GpuLoraSlot* lora, bool lora_enabled, uint64_t drop_seed);

    void linear_bwd(const __nv_bfloat16* dY, const __nv_bfloat16* X,
                    const d2c::cuda::Bf16LinearWeight& W,
                    __nv_bfloat16* dX, int T, float dx_beta,
                    const GpuLoraSlot* lora, uint64_t drop_seed);

    void gemm_bf16_raw(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                       int M, int N, int K, float alpha, float beta,
                       bool trans_a, bool trans_b, int lda, int ldb, int ldc);

    void gemm_f32_accum(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C_f32,
                        int M, int N, int K, float alpha, float beta,
                        bool trans_a, bool trans_b);

    void run_layer_fwd(int layer_idx, __nv_bfloat16* d_hidden, int T,
                       const int32_t* d_doc_ids, const int8_t* d_branch_ids,
                       const std::vector<d2c::train::cuda::GdpSegmentDesc>& gdp_segs,
                       int cond_row, bool lora_enabled, uint64_t step_seed,
                       bool save_for_bwd);

    void run_layer_bwd(int layer_idx, const __nv_bfloat16* d_layer_in, __nv_bfloat16* d_grad_h, int T,
                       const int32_t* d_doc_ids, const int8_t* d_branch_ids,
                       const std::vector<d2c::train::cuda::GdpSegmentDesc>& gdp_segs,
                       int cond_row, uint64_t step_seed);

    void forward_model(const int32_t* h_input_ids, int T, int num_loops,
                       const int32_t* h_doc_ids, const int8_t* h_branch_ids,
                       const std::vector<d2c::train::cuda::GdpSegmentDesc>& gdp_segs,
                       bool lora_enabled, bool save_ckpts, uint64_t step_seed);

    void backward_model(int T, int num_loops,
                        const std::vector<d2c::train::cuda::GdpSegmentDesc>& gdp_segs,
                        uint64_t step_seed);

    // Compute per-token logp for compacted valid rows via 131K chunked LM head (Pass 1)
    void lm_head_pass1_logp(const int32_t* h_valid_rows, const int32_t* h_valid_labels,
                            int M_valid, std::vector<float>& out_logp);

    // Compute dH for compacted valid rows via 131K chunked LM head (Pass 2) and scatter into d_grad_h_
    void lm_head_pass2_grad(const int32_t* h_valid_rows, const int32_t* h_valid_labels,
                            const float* h_token_grad_scale, int M_valid, int T);

    Dory2Config model_cfg_;
    TrainConfig train_cfg_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    void* d_cublas_ws_ = nullptr;
    bool use_fp16_gemm_ = false; // SM75 T4 FP16 Tensor Core GEMM

    d2c::cuda::ModelWeightsGpu weights_;
    int buf_branch_cap_ = 0;

    // Flat GPU LoRA arrays (100% contiguous -> 1 kernel call for grad norm & AdamW!)
    std::vector<GpuLoraSlot> lora_slots_;
    std::vector<std::vector<int>> lora_lookup_; // [num_layers][6] -> slot index or -1
    size_t total_lora_params_ = 0;
    float* d_lora_master_ = nullptr;
    __nv_bfloat16* d_lora_bf16_ = nullptr;
    float* d_lora_grad_ = nullptr;
    float* d_lora_m_ = nullptr;
    float* d_lora_v_ = nullptr;
    float* d_grad_norm_sq_ = nullptr;
    int opt_step_ = 0;
    uint64_t rng_step_ = 0;

    // Sequence buffers (sized lazily once to max T)
    int buf_T_cap_ = 0;
    int buf_ckpt_cap_ = 0;
    int32_t* d_token_ids_ = nullptr;
    int32_t* d_doc_ids_ = nullptr;
    int8_t*  d_branch_ids_ = nullptr;
    __nv_bfloat16* d_hidden_ = nullptr;
    __nv_bfloat16* d_input_h_ = nullptr;
    __nv_bfloat16* d_final_h_ = nullptr;
    float* d_final_rstd_ = nullptr;
    __nv_bfloat16* d_grad_h_ = nullptr;
    __nv_bfloat16* d_grad_input_h_ = nullptr;
    __nv_bfloat16* d_grad_loop_in_ = nullptr;
    __nv_bfloat16* d_grad_state_ = nullptr;
    __nv_bfloat16* d_grad_gate_lin_ = nullptr;
    __nv_bfloat16* d_su_logits_ = nullptr;

    // Layer-input checkpoints across K_max loops + loop boundary checkpoints
    std::vector<__nv_bfloat16*> d_layer_in_ckpts_;
    std::vector<__nv_bfloat16*> d_loop_state_ckpts_;
    std::vector<__nv_bfloat16*> d_loop_in_ckpts_;
    std::vector<__nv_bfloat16*> d_loop_x_out_ckpts_;
    std::vector<float*> d_seam_rstd_ckpts_;
    std::vector<float*> d_su_alpha_ckpts_;

    // Single-layer recompute & backward scratch (reused across all 52 layers!)
    __nv_bfloat16* d_normed_ = nullptr;
    float* d_layer_rstd_ = nullptr;
    __nv_bfloat16* d_y_film_ = nullptr;
    __nv_bfloat16* d_cond_mid_ = nullptr;
    __nv_bfloat16* d_y_in_ = nullptr;
    __nv_bfloat16* d_mixer_out_ = nullptr;
    __nv_bfloat16* d_d_mixer_out_ = nullptr;
    __nv_bfloat16* d_d_y_in_ = nullptr;
    __nv_bfloat16* d_d_y_film_ = nullptr;
    __nv_bfloat16* d_d_normed_ = nullptr;

    // Mixer intermediates (aliased / sized for max(gdp_in=14720, mlp=12288, qkv=5120))
    __nv_bfloat16* d_proj_buf_ = nullptr;
    __nv_bfloat16* d_d_proj_buf_ = nullptr;
    __nv_bfloat16* d_conv_out_ = nullptr;
    __nv_bfloat16* d_conv_pre_silu_ = nullptr;
    __nv_bfloat16* d_d_conv_out_ = nullptr;
    __nv_bfloat16* d_core_out_ = nullptr;
    __nv_bfloat16* d_d_core_out_ = nullptr;
    __nv_bfloat16* d_gdp_norm_out_ = nullptr;
    float* d_attn_lse_ = nullptr;
    float* d_attn_di_ = nullptr;
    float* d_ssm_ckpts_ = nullptr;
    float* d_branch_states_ = nullptr;
    float* d_branch_d_states_ = nullptr;
    float* d_chunk_hist_ = nullptr;
    float* d_conv_f32_scratch_ = nullptr;

    // LoRA & quantized dequant scratch
    __nv_bfloat16* d_lora_drop_ = nullptr;
    __nv_bfloat16* d_lora_mid_ = nullptr;
    __nv_bfloat16* d_lora_dmid_ = nullptr;
    __nv_bfloat16* d_x_rot_ = nullptr;
    uint16_t* d_dequant_w_ = nullptr;
    size_t dequant_w_cap_ = 0;
    uint16_t* d_fp16_a_ = nullptr;
    uint16_t* d_fp16_b_ = nullptr;
    uint16_t* d_fp16_c_ = nullptr;
    size_t fp16_a_cap_ = 0;
    size_t fp16_b_cap_ = 0;
    size_t fp16_c_cap_ = 0;

    // Chunked 131K CE / DPO buffers
    int32_t* d_valid_rows_ = nullptr;
    int32_t* d_valid_labels_ = nullptr;
    __nv_bfloat16* d_valid_h_ = nullptr;
    __nv_bfloat16* d_valid_dh_ = nullptr;
    __nv_bfloat16* d_logits_tile_ = nullptr;
    float* d_lse_m_ = nullptr;
    float* d_lse_sum_ = nullptr;
    float* d_tgt_logit_ = nullptr;
    float* d_lse_final_ = nullptr;
    float* d_token_logp_ = nullptr;
    float* d_token_grad_scale_ = nullptr;
};

#endif // D2C_USE_CUDA

} // namespace d2c::train

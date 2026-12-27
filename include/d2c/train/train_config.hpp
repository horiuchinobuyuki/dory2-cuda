#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "d2c/config.hpp"

namespace d2c::train {

enum class TrainObjective {
    SFT,      // Assistant-only masked Cross-Entropy (+ optional unified KL)
    DPO,      // Direct Preference Optimization (+ optional RPO/CPO SFT regularizer & KL)
    SimPO,    // Reference-free length-normalized Simple Preference Optimization
    ApoZero,  // Anchored Preference Optimization Zero (prevents chosen likelihood drop)
    ApoDown,  // Anchored Preference Optimization Down
};

enum class KlType {
    K3 = 0, // Schulman non-negative low-variance: r - 1 - log(r), r = ref/pi
    K2 = 1, // Quadratic: 0.5 * (log pi - log ref)^2
    K1 = 2, // Linear: log pi - log ref
};

enum class KlRefMode {
    Auto = 0,   // Use cached ref_logp if present, else online LoRA-OFF pass (0 extra VRAM)
    Online = 1, // Always compute online LoRA-OFF reference
    Cached = 2, // Require/use precomputed ref_logp from dataset
};

enum class LrScheduler {
    Cosine = 0,
    Wsd = 1, // Warmup -> Stable -> Linear decay
};

enum class TrainMode {
    QLoRA, // Frozen quantized (NVFP4/Q5H/FP8) or BF16 base + trainable BF16/FP32 LoRA
};

// Matches d2c-server's exact 6 kLoraProjTypes ordering!
enum LoraTargetMask : uint32_t {
    kLoraGdpIn   = 1u << 0, // in_proj   (GDP: 3072 -> 14720)
    kLoraGdpOut  = 1u << 1, // out_proj  (GDP: 3072 -> 3072)
    kLoraAttnQkv = 1u << 2, // qkv_proj  (Attn: 3072 -> 5120)
    kLoraAttnO   = 1u << 3, // o_proj    (Attn: 3072 -> 3072)
    kLoraMlpUp   = 1u << 4, // up_proj   (MLP: 3072 -> 12288)
    kLoraMlpDown = 1u << 5, // down_proj (MLP: 12288 -> 3072)
    kLoraGdp     = kLoraGdpIn | kLoraGdpOut,
    kLoraAttn    = kLoraAttnQkv | kLoraAttnO,
    kLoraMlp     = kLoraMlpUp | kLoraMlpDown,
    kLoraAll     = kLoraGdp | kLoraAttn | kLoraMlp,
};

struct TrainConfig {
    // Paths
    std::string model_dir;          // HF dir (BF16 or official NVFP4-3p5gb checkpoint)
    std::string tokenizer_dir;      // Optional separate tokenizer.json dir (falls back to model_dir)
    std::string dataset_path;       // SFT or DPO JSONL
    std::string eval_dataset_path;  // Optional held-out eval JSONL
    std::string output_path;        // Output .d2ca path (companion .d2co saved automatically)
    std::string export_peft_dir;    // Optional PEFT dir (adapter_model.safetensors + adapter_config.json)
    std::string resume_adapter;     // Optional existing .d2ca (+ .d2co) to resume training
    std::string metrics_jsonl_path; // Optional per-step metrics JSONL

    // Core training mode & quantized base precision
    TrainObjective objective = TrainObjective::SFT;
    TrainMode mode = TrainMode::QLoRA;
    WeightPrecision base_precision = WeightPrecision::OfficialMixedNvfp4;
    RecurrentKvCacheMode kv_mode = RecurrentKvCacheMode::PerLoop;

    // Dory 2.0 Elastic Latent Recurrence training controls
    int train_loops_min = 1; // Sample K uniformly from [train_loops_min, train_loops_max] per step
    int train_loops_max = 1; // Set min==max (e.g. 1, 2, or 4) for fixed-K training
    bool enable_thinking_template = false; // Chat template option for raw messages

    // LoRA hyperparameters
    int lora_rank = 16;
    float lora_alpha = 32.0f;
    float lora_dropout = 0.0f;
    uint32_t lora_targets = kLoraAll;
    std::vector<int> layers_to_transform; // Empty = all 52 layers
    bool use_rslora = false;              // alpha / sqrt(r) if true, else alpha / r

    // Sequence & batching
    int max_seq_len = 4096;
    int micro_batch_tokens = 4096;
    int grad_accum_steps = 4;
    bool pack_sequences = true;
    bool train_all_assistant_turns = false;
    bool prefix_sharing_dpo = true;
    int max_prefix_branches = 8;
    int min_shared_prefix = 64;
    int gdp_ckpt_stride = 64; // Save GDP SSM checkpoint every C tokens for low-VRAM backward

    // Optimizer & LR schedule (FP32 AdamW on LoRA weights)
    float learning_rate = 2e-4f;
    float min_lr_ratio = 0.1f;
    LrScheduler lr_scheduler = LrScheduler::Cosine;
    float wsd_decay_ratio = 0.15f;
    float weight_decay = 0.01f;
    float adam_beta1 = 0.9f;
    float adam_beta2 = 0.95f;
    float adam_eps = 1e-8f;
    float max_grad_norm = 1.0f;
    int warmup_steps = 10;
    int max_steps = 200;
    bool max_steps_explicit = false;
    int epochs = 1;
    uint64_t seed = 42;

    // DPO / SimPO / APO / RPO hyperparameters
    float dpo_beta = 0.1f;
    float dpo_label_smoothing = 0.0f;
    float dpo_sft_weight = 0.0f; // Auxiliary NLL on chosen (RPO / CPO)
    float simpo_gamma = 0.5f;
    bool use_cached_ref_logp = true;
    bool precompute_ref = false; // Precompute frozen reference logp once before step 1 (zero ref pass per step!)

    // Unified KL regularization across SFT / DPO / SimPO / APO
    float kl_beta = 0.0f;
    KlType kl_type = KlType::K3;
    KlRefMode kl_ref = KlRefMode::Auto;
    float kl_clip = 4.0f;

    // Operational controls
    int log_every = 1;
    int save_every = 100;
    int eval_every = 0;
    bool vram_plan_only = false;
    double gpu_vram_gb = 15.0;

    float lora_scaling() const;
    bool layer_is_trainable(int layer_idx) const;
    bool validate(std::string* err = nullptr) const;
};

struct TrainVramEstimate {
    size_t base_weights_bytes = 0;
    size_t lora_weights_bytes = 0;
    size_t lora_opt_grad_bytes = 0;
    size_t act_ckpt_bytes = 0;
    size_t scratch_bytes = 0;
    size_t total_bytes = 0;
    size_t trainable_params = 0;
};

TrainVramEstimate estimate_train_vram(const Dory2Config& model_cfg, const TrainConfig& train_cfg);

const char* train_objective_name(TrainObjective obj);
TrainObjective parse_train_objective(const std::string& s);
const char* kl_type_name(KlType t);
KlType parse_kl_type(const std::string& s);
uint32_t parse_lora_target_modules(const std::string& csv);
std::vector<int> parse_layers_spec(const std::string& spec, int num_layers);
float compute_scheduled_lr(const TrainConfig& cfg, int step, int total_steps);

} // namespace d2c::train

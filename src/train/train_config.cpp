#include "d2c/train/train_config.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace d2c::train {

float TrainConfig::lora_scaling() const {
    if (lora_rank <= 0) return 0.0f;
    return use_rslora
               ? (lora_alpha / std::sqrt(static_cast<float>(lora_rank)))
               : (lora_alpha / static_cast<float>(lora_rank));
}

bool TrainConfig::layer_is_trainable(int layer_idx) const {
    if (layers_to_transform.empty()) return true;
    return std::find(layers_to_transform.begin(), layers_to_transform.end(), layer_idx) !=
           layers_to_transform.end();
}

bool TrainConfig::validate(std::string* err) const {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (lora_rank <= 0 || lora_rank > 256) return fail("lora_rank must be in 1..256");
    if (lora_targets == 0) return fail("lora_targets must enable at least one module");
    if (train_loops_min < 1 || train_loops_max > 4 || train_loops_min > train_loops_max) {
        return fail("train_loops_min/max must satisfy 1 <= min <= max <= 4");
    }
    if (max_seq_len < 16 || max_seq_len > 262144) return fail("max_seq_len must be in 16..262144");
    if (micro_batch_tokens < 16) return fail("micro_batch_tokens must be >= 16");
    if (grad_accum_steps < 1) return fail("grad_accum_steps must be >= 1");
    if (learning_rate <= 0.0f) return fail("learning_rate must be > 0");
    if (gdp_ckpt_stride < 1) return fail("gdp_ckpt_stride must be >= 1");
    if (dpo_beta <= 0.0f) return fail("dpo_beta must be > 0");
    if (kl_beta < 0.0f) return fail("kl_beta must be >= 0");
    return true;
}

const char* train_objective_name(TrainObjective obj) {
    switch (obj) {
        case TrainObjective::SFT:     return "sft";
        case TrainObjective::DPO:     return "dpo";
        case TrainObjective::SimPO:   return "simpo";
        case TrainObjective::ApoZero: return "apo-zero";
        case TrainObjective::ApoDown: return "apo-down";
    }
    return "sft";
}

TrainObjective parse_train_objective(const std::string& s) {
    if (s == "sft") return TrainObjective::SFT;
    if (s == "dpo") return TrainObjective::DPO;
    if (s == "simpo") return TrainObjective::SimPO;
    if (s == "apo-zero" || s == "apo_zero") return TrainObjective::ApoZero;
    if (s == "apo-down" || s == "apo_down") return TrainObjective::ApoDown;
    throw std::runtime_error("Unknown train objective: " + s);
}

const char* kl_type_name(KlType t) {
    switch (t) {
        case KlType::K3: return "k3";
        case KlType::K2: return "k2";
        case KlType::K1: return "k1";
    }
    return "k3";
}

KlType parse_kl_type(const std::string& s) {
    if (s == "k3") return KlType::K3;
    if (s == "k2") return KlType::K2;
    if (s == "k1") return KlType::K1;
    throw std::runtime_error("Unknown kl_type: " + s);
}

uint32_t parse_lora_target_modules(const std::string& csv) {
    if (csv.empty() || csv == "all" || csv == "all-linear") return kLoraAll;
    uint32_t mask = 0;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        if (tok.empty()) continue;
        if (tok == "all" || tok == "all-linear") mask |= kLoraAll;
        else if (tok == "gdp") mask |= kLoraGdp;
        else if (tok == "attn" || tok == "attention") mask |= kLoraAttn;
        else if (tok == "mlp") mask |= kLoraMlp;
        else if (tok == "in_proj" || tok == "gdp_in_proj") mask |= kLoraGdpIn;
        else if (tok == "out_proj" || tok == "gdp_out_proj") mask |= kLoraGdpOut;
        else if (tok == "qkv_proj" || tok == "attn_qkv_proj" || tok == "q_proj" || tok == "k_proj" || tok == "v_proj") mask |= kLoraAttnQkv;
        else if (tok == "o_proj" || tok == "attn_o_proj") mask |= kLoraAttnO;
        else if (tok == "up_proj" || tok == "mlp_up_proj") mask |= kLoraMlpUp;
        else if (tok == "down_proj" || tok == "mlp_down_proj") mask |= kLoraMlpDown;
        else throw std::runtime_error("Unknown LoRA target module: " + tok);
    }
    return mask;
}

std::vector<int> parse_layers_spec(const std::string& spec, int num_layers) {
    std::vector<int> out;
    if (spec.empty() || spec == "all") return out;
    std::stringstream ss(spec);
    std::string part;
    while (std::getline(ss, part, ',')) {
        auto dash = part.find('-');
        if (dash != std::string::npos) {
            int lo = std::stoi(part.substr(0, dash));
            int hi = std::stoi(part.substr(dash + 1));
            for (int l = lo; l <= hi; ++l) {
                if (l >= 0 && l < num_layers) out.push_back(l);
            }
        } else {
            int l = std::stoi(part);
            if (l >= 0 && l < num_layers) out.push_back(l);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

float compute_scheduled_lr(const TrainConfig& cfg, int step, int total_steps) {
    total_steps = std::max(1, total_steps);
    int warmup = std::max(0, std::min(cfg.warmup_steps, total_steps));
    if (warmup > 0 && step < warmup) {
        return cfg.learning_rate * (static_cast<float>(step + 1) / static_cast<float>(warmup));
    }
    float min_lr = cfg.learning_rate * std::clamp(cfg.min_lr_ratio, 0.0f, 1.0f);
    if (total_steps <= warmup) return cfg.learning_rate;
    float progress = static_cast<float>(step - warmup) / static_cast<float>(std::max(1, total_steps - warmup));
    progress = std::clamp(progress, 0.0f, 1.0f);

    if (cfg.lr_scheduler == LrScheduler::Wsd) {
        float decay_frac = std::clamp(cfg.wsd_decay_ratio, 0.01f, 0.99f);
        float stable_end = 1.0f - decay_frac;
        if (progress <= stable_end) return cfg.learning_rate;
        float dp = (progress - stable_end) / decay_frac;
        return cfg.learning_rate + (min_lr - cfg.learning_rate) * dp;
    }
    // Cosine decay
    constexpr double kPi = 3.14159265358979323846;
    float cosine = 0.5f * (1.0f + static_cast<float>(std::cos(kPi * progress)));
    return min_lr + (cfg.learning_rate - min_lr) * cosine;
}

TrainVramEstimate estimate_train_vram(const Dory2Config& model_cfg, const TrainConfig& train_cfg) {
    TrainVramEstimate est;
    // 1. Frozen base weights
    switch (train_cfg.base_precision) {
        case WeightPrecision::BF16:
            est.base_weights_bytes = static_cast<size_t>(7.67 * 1024.0 * 1024.0 * 1024.0);
            break;
        case WeightPrecision::FP8:
            est.base_weights_bytes = static_cast<size_t>(4.19 * 1024.0 * 1024.0 * 1024.0);
            break;
        case WeightPrecision::Q5H:
            est.base_weights_bytes = static_cast<size_t>(3.05 * 1024.0 * 1024.0 * 1024.0);
            break;
        case WeightPrecision::Q5H_HQ:
            est.base_weights_bytes = static_cast<size_t>(3.35 * 1024.0 * 1024.0 * 1024.0);
            break;
        case WeightPrecision::Q4H:
            est.base_weights_bytes = static_cast<size_t>(2.67 * 1024.0 * 1024.0 * 1024.0);
            break;
        case WeightPrecision::OfficialMixedNvfp4:
        default:
            est.base_weights_bytes = static_cast<size_t>(3.18 * 1024.0 * 1024.0 * 1024.0);
            break;
    }

    // 2. Trainable LoRA parameters (exact sum across trainable layers & modules)
    const int H = model_cfg.hidden_size;
    const int I = model_cfg.intermediate_size;
    const int q_size = model_cfg.num_attention_heads * model_cfg.head_dim;
    const int kv_size = model_cfg.num_key_value_heads * model_cfg.head_dim;
    const int qkv_dim = q_size + 2 * kv_size;
    const int gdp_in = model_cfg.gdp_in_proj_dim();
    const int gdp_val = model_cfg.gdp_value_dim();
    const size_t r = static_cast<size_t>(train_cfg.lora_rank);

    size_t params = 0;
    for (int l = 0; l < model_cfg.num_hidden_layers; ++l) {
        if (!train_cfg.layer_is_trainable(l)) continue;
        auto lt = model_cfg.layer_types[l];
        if (lt == LayerType::LinearAttention) {
            if (train_cfg.lora_targets & kLoraGdpIn)  params += r * (H + gdp_in);
            if (train_cfg.lora_targets & kLoraGdpOut) params += r * (gdp_val + H);
        } else if (lt == LayerType::FullAttention) {
            if (train_cfg.lora_targets & kLoraAttnQkv) params += r * (H + qkv_dim);
            if (train_cfg.lora_targets & kLoraAttnO)   params += r * (q_size + H);
        } else {
            if (train_cfg.lora_targets & kLoraMlpUp)   params += r * (H + I);
            if (train_cfg.lora_targets & kLoraMlpDown) params += r * (I + H);
        }
    }
    est.trainable_params = params;
    est.lora_weights_bytes = params * 2ULL;       // BF16 weights on GPU
    est.lora_opt_grad_bytes = params * 16ULL;     // FP32 master (4B) + grad (4B) + m (4B) + v (4B)

    // 3. Activation checkpoints across K_max loops (layer inputs + loop boundaries + GDP checkpoints)
    const size_t T = static_cast<size_t>(train_cfg.micro_batch_tokens);
    const int Kmax = train_cfg.train_loops_max;
    const size_t eff_layers = static_cast<size_t>(model_cfg.n_input_layers)
                            + static_cast<size_t>(Kmax) * model_cfg.n_recurrent_layers
                            + static_cast<size_t>(model_cfg.n_output_layers);
    // Input hidden per effective layer [T, H] BF16 + K loop states/inputs
    est.act_ckpt_bytes = (eff_layers + static_cast<size_t>(Kmax) * 3 + 2) * T * H * 2ULL;

    // 4. 1-layer recompute scratch + GDP SSM checkpoints + Chunked CE (V_chunk=4096)
    const size_t n_gdp_ckpts = (T + train_cfg.gdp_ckpt_stride - 1) / train_cfg.gdp_ckpt_stride + 1;
    const size_t gdp_ckpt_bytes = n_gdp_ckpts * static_cast<size_t>(model_cfg.linear_num_value_heads)
                                * model_cfg.linear_key_head_dim * model_cfg.linear_value_head_dim * sizeof(float);
    const size_t layer_scratch = T * static_cast<size_t>(gdp_in) * 6ULL // fwd/bwd intermediates
                               + T * 4096ULL * 2ULL                     // Chunked CE logits tile
                               + 256ULL * 1024 * 1024;                  // dequant tile + cuBLAS ws
    est.scratch_bytes = gdp_ckpt_bytes + layer_scratch;

    est.total_bytes = est.base_weights_bytes + est.lora_weights_bytes
                    + est.lora_opt_grad_bytes + est.act_ckpt_bytes + est.scratch_bytes;
    return est;
}

} // namespace d2c::train

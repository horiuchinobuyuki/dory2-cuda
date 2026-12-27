#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "d2c/config.hpp"
#include "d2c/train/train_config.hpp"

namespace d2c::train {

// Native Dory 2.0 CUDA Adapter (.d2ca) binary format:
//   [D2caHeader (64 bytes)]
//   [D2caTensorEntry x num_tensors (40 bytes each)]
//   [64-byte aligned raw BF16 (uint16_t) tensor payloads]
//
// Companion optimizer state (.d2co) stores exact FP32 master weights + AdamW (m, v) + step
// for bit-exact training resumption.
//
// In addition, save_peft_dir() writes standard HuggingFace PEFT adapter_model.safetensors
// + adapter_config.json directly in C++20 (zero Python!) using the exact tensor names
// consumed by d2c-server's CudaInferenceEngine::load_lora_adapter_safetensors()!

static constexpr uint32_t kD2caMagic   = 0x41433244u; // "D2CA" little-endian
static constexpr uint32_t kD2caVersion = 1u;
static constexpr uint32_t kD2coMagic   = 0x4F433244u; // "D2CO" little-endian
static constexpr uint32_t kD2coVersion = 1u;

struct D2caHeader {
    uint32_t magic = kD2caMagic;
    uint32_t version = kD2caVersion;
    uint32_t n_layers = 0;
    uint32_t d_model = 0;
    uint32_t lora_rank = 0;
    float    lora_alpha = 0.0f;
    float    lora_scaling = 0.0f;
    uint32_t target_mask = 0;
    uint32_t num_tensors = 0;
    uint32_t reserved0 = 0;
    uint64_t base_fingerprint = 0;
    uint64_t step = 0;
    uint64_t reserved1 = 0;
};
static_assert(sizeof(D2caHeader) == 64, "D2caHeader must be 64 bytes");

// Exact match to d2c-server's kLoraProjTypes = 6
enum class LoraModuleId : uint16_t {
    GdpInProj   = 0, // "in_proj"
    GdpOutProj  = 1, // "out_proj"
    AttnQkvProj = 2, // "qkv_proj"
    AttnOProj   = 3, // "o_proj"
    MlpUpProj   = 4, // "up_proj"
    MlpDownProj = 5, // "down_proj"
};

const char* lora_module_peft_name(LoraModuleId id);

struct D2caTensorEntry {
    uint16_t layer_idx = 0;
    uint16_t module_id = 0; // LoraModuleId
    uint8_t  is_b = 0;      // 0 = lora_A [r, K], 1 = lora_B [N, r]
    uint8_t  dtype = 1;     // 1 = BF16
    uint16_t reserved = 0;
    uint32_t dim0 = 1;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
};
static_assert(sizeof(D2caTensorEntry) == 40, "D2caTensorEntry must be 40 bytes");

struct LoraTensorData {
    D2caTensorEntry meta;
    std::vector<uint16_t> bf16_data;
};

struct LoraAdapter {
    D2caHeader header;
    std::vector<LoraTensorData> tensors;

    // Kaiming-uniform A, zero-initialized B so initial delta W == 0!
    static LoraAdapter initialize(
        const Dory2Config& model_cfg,
        const TrainConfig& train_cfg,
        uint64_t base_fingerprint = 0);

    size_t total_params() const;
    size_t total_bf16_bytes() const;

    bool save(const std::string& path, std::string* err = nullptr) const;
    static bool load(const std::string& path, LoraAdapter& out, std::string* err = nullptr);

    // Pure C++20 PEFT export: writes adapter_model.safetensors (BF16) + adapter_config.json
    // Directly loadable by d2c-server::load_lora_adapter_safetensors() and HF PEFT!
    bool save_peft_dir(
        const std::string& dir_path,
        const std::string& base_model_name = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        std::string* err = nullptr) const;
};

struct LoraOptimizerState {
    uint64_t step = 0;
    std::vector<float> master_fp32;
    std::vector<float> m_fp32;
    std::vector<float> v_fp32;

    bool save(const std::string& path, std::string* err = nullptr) const;
    static bool load(const std::string& path, LoraOptimizerState& out, std::string* err = nullptr);
};

// Exact IEEE-754 BF16 conversions
uint16_t fp32_to_bf16_rne(float x);
float    bf16_to_fp32(uint16_t h);

} // namespace d2c::train

#include "d2c/train/adapter.hpp"
#include "d2c/json.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>

namespace d2c::train {

uint16_t fp32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_fp32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

const char* lora_module_peft_name(LoraModuleId id) {
    switch (id) {
        case LoraModuleId::GdpInProj:   return "in_proj";
        case LoraModuleId::GdpOutProj:  return "out_proj";
        case LoraModuleId::AttnQkvProj: return "qkv_proj";
        case LoraModuleId::AttnOProj:   return "o_proj";
        case LoraModuleId::MlpUpProj:   return "up_proj";
        case LoraModuleId::MlpDownProj: return "down_proj";
    }
    return "in_proj";
}

LoraAdapter LoraAdapter::initialize(
    const Dory2Config& model_cfg,
    const TrainConfig& train_cfg,
    uint64_t base_fingerprint) {
    LoraAdapter ad;
    ad.header.magic = kD2caMagic;
    ad.header.version = kD2caVersion;
    ad.header.n_layers = static_cast<uint32_t>(model_cfg.num_hidden_layers);
    ad.header.d_model = static_cast<uint32_t>(model_cfg.hidden_size);
    ad.header.lora_rank = static_cast<uint32_t>(train_cfg.lora_rank);
    ad.header.lora_alpha = train_cfg.lora_alpha;
    ad.header.lora_scaling = train_cfg.lora_scaling();
    ad.header.target_mask = train_cfg.lora_targets;
    ad.header.base_fingerprint = base_fingerprint;
    ad.header.step = 0;

    std::mt19937_64 rng(train_cfg.seed);
    const int H = model_cfg.hidden_size;
    const int I = model_cfg.intermediate_size;
    const int q_size = model_cfg.num_attention_heads * model_cfg.head_dim;
    const int kv_size = model_cfg.num_key_value_heads * model_cfg.head_dim;
    const int qkv_dim = q_size + 2 * kv_size;
    const int gdp_in = model_cfg.gdp_in_proj_dim();
    const int gdp_val = model_cfg.gdp_value_dim();
    const int r = train_cfg.lora_rank;

    auto add_pair = [&](int l, LoraModuleId mid, int N, int K) {
        // Kaiming-uniform A: U(-bound, bound), bound = sqrt(1 / K) (standard PEFT init!)
        const float bound = 1.0f / std::sqrt(static_cast<float>(K));
        std::uniform_real_distribution<float> dist(-bound, bound);

        LoraTensorData tA;
        tA.meta.layer_idx = static_cast<uint16_t>(l);
        tA.meta.module_id = static_cast<uint16_t>(mid);
        tA.meta.is_b = 0;
        tA.meta.dtype = 1;
        tA.meta.dim0 = 1;
        tA.meta.rows = static_cast<uint32_t>(r);
        tA.meta.cols = static_cast<uint32_t>(K);
        tA.bf16_data.resize(static_cast<size_t>(r) * K);
        for (size_t i = 0; i < tA.bf16_data.size(); ++i) {
            tA.bf16_data[i] = fp32_to_bf16_rne(dist(rng));
        }
        tA.meta.byte_size = tA.bf16_data.size() * sizeof(uint16_t);
        ad.tensors.push_back(std::move(tA));

        // Zero-initialized B so initial delta W = B @ A == 0!
        LoraTensorData tB;
        tB.meta.layer_idx = static_cast<uint16_t>(l);
        tB.meta.module_id = static_cast<uint16_t>(mid);
        tB.meta.is_b = 1;
        tB.meta.dtype = 1;
        tB.meta.dim0 = 1;
        tB.meta.rows = static_cast<uint32_t>(N);
        tB.meta.cols = static_cast<uint32_t>(r);
        tB.bf16_data.assign(static_cast<size_t>(N) * r, 0u);
        tB.meta.byte_size = tB.bf16_data.size() * sizeof(uint16_t);
        ad.tensors.push_back(std::move(tB));
    };

    for (int l = 0; l < model_cfg.num_hidden_layers; ++l) {
        if (!train_cfg.layer_is_trainable(l)) continue;
        auto lt = model_cfg.layer_types[l];
        if (lt == LayerType::LinearAttention) {
            if (train_cfg.lora_targets & kLoraGdpIn)  add_pair(l, LoraModuleId::GdpInProj, gdp_in, H);
            if (train_cfg.lora_targets & kLoraGdpOut) add_pair(l, LoraModuleId::GdpOutProj, H, gdp_val);
        } else if (lt == LayerType::FullAttention) {
            if (train_cfg.lora_targets & kLoraAttnQkv) add_pair(l, LoraModuleId::AttnQkvProj, qkv_dim, H);
            if (train_cfg.lora_targets & kLoraAttnO)   add_pair(l, LoraModuleId::AttnOProj, H, q_size);
        } else {
            if (train_cfg.lora_targets & kLoraMlpUp)   add_pair(l, LoraModuleId::MlpUpProj, I, H);
            if (train_cfg.lora_targets & kLoraMlpDown) add_pair(l, LoraModuleId::MlpDownProj, H, I);
        }
    }
    ad.header.num_tensors = static_cast<uint32_t>(ad.tensors.size());
    return ad;
}

size_t LoraAdapter::total_params() const {
    size_t n = 0;
    for (const auto& t : tensors) n += t.bf16_data.size();
    return n;
}

size_t LoraAdapter::total_bf16_bytes() const {
    return total_params() * sizeof(uint16_t);
}

bool LoraAdapter::save(const std::string& path, std::string* err) const {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Cannot open for write: " + path;
        return false;
    }

    D2caHeader hdr = header;
    hdr.magic = kD2caMagic;
    hdr.version = kD2caVersion;
    hdr.num_tensors = static_cast<uint32_t>(tensors.size());

    uint64_t offset = sizeof(D2caHeader) + tensors.size() * sizeof(D2caTensorEntry);
    auto align64 = [](uint64_t v) { return (v + 63ULL) & ~63ULL; };
    offset = align64(offset);

    std::vector<D2caTensorEntry> entries;
    entries.reserve(tensors.size());
    for (const auto& t : tensors) {
        D2caTensorEntry e = t.meta;
        e.byte_offset = offset;
        e.byte_size = t.bf16_data.size() * sizeof(uint16_t);
        entries.push_back(e);
        offset = align64(offset + e.byte_size);
    }

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!entries.empty()) {
        ofs.write(reinterpret_cast<const char*>(entries.data()), entries.size() * sizeof(D2caTensorEntry));
    }

    static const char zeros[64]{};
    uint64_t cur = sizeof(D2caHeader) + entries.size() * sizeof(D2caTensorEntry);
    for (size_t i = 0; i < tensors.size(); ++i) {
        uint64_t pad = entries[i].byte_offset - cur;
        if (pad > 0) {
            ofs.write(zeros, static_cast<std::streamsize>(pad));
            cur += pad;
        }
        if (entries[i].byte_size > 0) {
            ofs.write(reinterpret_cast<const char*>(tensors[i].bf16_data.data()),
                      static_cast<std::streamsize>(entries[i].byte_size));
            cur += entries[i].byte_size;
        }
    }
    if (!ofs.good()) {
        if (err) *err = "Write failed for " + path;
        return false;
    }
    return true;
}

bool LoraAdapter::load(const std::string& path, LoraAdapter& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Cannot open for read: " + path;
        return false;
    }
    D2caHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != kD2caMagic || hdr.version != kD2caVersion) {
        if (err) *err = "Invalid .d2ca header in " + path;
        return false;
    }
    std::vector<D2caTensorEntry> entries(hdr.num_tensors);
    if (hdr.num_tensors > 0) {
        ifs.read(reinterpret_cast<char*>(entries.data()), entries.size() * sizeof(D2caTensorEntry));
        if (!ifs) {
            if (err) *err = "Truncated .d2ca entries in " + path;
            return false;
        }
    }
    out.header = hdr;
    out.tensors.clear();
    out.tensors.resize(hdr.num_tensors);
    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        out.tensors[i].meta = entries[i];
        out.tensors[i].bf16_data.resize(entries[i].byte_size / sizeof(uint16_t));
        ifs.seekg(static_cast<std::streamoff>(entries[i].byte_offset), std::ios::beg);
        if (entries[i].byte_size > 0) {
            ifs.read(reinterpret_cast<char*>(out.tensors[i].bf16_data.data()),
                     static_cast<std::streamsize>(entries[i].byte_size));
            if (!ifs) {
                if (err) *err = "Truncated .d2ca tensor payload in " + path;
                return false;
            }
        }
    }
    return true;
}

bool LoraAdapter::save_peft_dir(
    const std::string& dir_path,
    const std::string& base_model_name,
    std::string* err) const {
    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    if (ec) {
        if (err) *err = "Cannot create PEFT directory: " + dir_path;
        return false;
    }

    // 1. Write adapter_model.safetensors (exact keys read by d2c-server & HF PEFT!)
    JsonValue::Object hdr_obj;
    JsonValue::Object meta_obj;
    meta_obj["format"] = "pt";
    hdr_obj["__metadata__"] = JsonValue(std::move(meta_obj));

    uint64_t cur_off = 0;
    std::set<std::string> target_mod_set;
    std::set<int> layer_set;

    for (const auto& t : tensors) {
        const char* pname = lora_module_peft_name(static_cast<LoraModuleId>(t.meta.module_id));
        target_mod_set.insert(pname);
        layer_set.insert(static_cast<int>(t.meta.layer_idx));

        std::string key = "base_model.model.model.layers." + std::to_string(t.meta.layer_idx)
                        + ".mixer." + pname + "." + (t.meta.is_b ? "lora_B" : "lora_A") + ".weight";
        const uint64_t nbytes = t.bf16_data.size() * sizeof(uint16_t);
        JsonValue::Object entry;
        entry["dtype"] = "BF16";
        JsonValue::Array shape;
        shape.push_back(static_cast<int64_t>(t.meta.rows));
        shape.push_back(static_cast<int64_t>(t.meta.cols));
        entry["shape"] = JsonValue(std::move(shape));
        JsonValue::Array offs;
        offs.push_back(static_cast<int64_t>(cur_off));
        offs.push_back(static_cast<int64_t>(cur_off + nbytes));
        entry["data_offsets"] = JsonValue(std::move(offs));
        hdr_obj[key] = JsonValue(std::move(entry));
        cur_off += nbytes;
    }

    std::string hdr_json = JsonValue(std::move(hdr_obj)).dump();
    // Pad JSON header with spaces to 8-byte alignment (safetensors best practice)
    while ((hdr_json.size() & 7u) != 0) hdr_json.push_back(' ');

    const std::string st_path = (std::filesystem::path(dir_path) / "adapter_model.safetensors").string();
    std::ofstream ofs(st_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Cannot write " + st_path;
        return false;
    }
    uint64_t hdr_len = static_cast<uint64_t>(hdr_json.size());
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
    for (const auto& t : tensors) {
        if (!t.bf16_data.empty()) {
            ofs.write(reinterpret_cast<const char*>(t.bf16_data.data()),
                      static_cast<std::streamsize>(t.bf16_data.size() * sizeof(uint16_t)));
        }
    }
    if (!ofs.good()) {
        if (err) *err = "Failed writing safetensors payload to " + st_path;
        return false;
    }

    // 2. Write adapter_config.json (PEFT-compatible metadata)
    JsonValue::Object cfg_obj;
    cfg_obj["peft_type"] = "LORA";
    cfg_obj["task_type"] = "CAUSAL_LM";
    cfg_obj["base_model_name_or_path"] = base_model_name;
    cfg_obj["r"] = static_cast<int64_t>(header.lora_rank);
    cfg_obj["lora_alpha"] = static_cast<double>(header.lora_alpha);
    cfg_obj["lora_dropout"] = 0.0;
    cfg_obj["bias"] = "none";
    cfg_obj["fan_in_fan_out"] = false;
    JsonValue::Array tmods;
    for (const auto& m : target_mod_set) tmods.push_back(m);
    cfg_obj["target_modules"] = JsonValue(std::move(tmods));
    if (layer_set.size() < header.n_layers) {
        JsonValue::Array larr;
        for (int l : layer_set) larr.push_back(static_cast<int64_t>(l));
        cfg_obj["layers_to_transform"] = JsonValue(std::move(larr));
    }

    const std::string cfg_path = (std::filesystem::path(dir_path) / "adapter_config.json").string();
    std::ofstream cfs(cfg_path, std::ios::trunc);
    if (!cfs) {
        if (err) *err = "Cannot write " + cfg_path;
        return false;
    }
    cfs << JsonValue(std::move(cfg_obj)).dump() << "\n";
    return cfs.good();
}

bool LoraOptimizerState::save(const std::string& path, std::string* err) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Cannot open .d2co for write: " + path;
        return false;
    }
    uint32_t magic = kD2coMagic;
    uint32_t ver = kD2coVersion;
    uint64_t n = master_fp32.size();
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&step), sizeof(step));
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));
    if (n > 0) {
        ofs.write(reinterpret_cast<const char*>(master_fp32.data()), static_cast<std::streamsize>(n * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(m_fp32.data()), static_cast<std::streamsize>(n * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(v_fp32.data()), static_cast<std::streamsize>(n * sizeof(float)));
    }
    if (!ofs.good()) {
        if (err) *err = "Failed writing .d2co: " + path;
        return false;
    }
    return true;
}

bool LoraOptimizerState::load(const std::string& path, LoraOptimizerState& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Cannot open .d2co for read: " + path;
        return false;
    }
    uint32_t magic = 0, ver = 0;
    uint64_t n = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    ifs.read(reinterpret_cast<char*>(&out.step), sizeof(out.step));
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!ifs || magic != kD2coMagic || ver != kD2coVersion) {
        if (err) *err = "Invalid .d2co header: " + path;
        return false;
    }
    out.master_fp32.resize(n);
    out.m_fp32.resize(n);
    out.v_fp32.resize(n);
    if (n > 0) {
        ifs.read(reinterpret_cast<char*>(out.master_fp32.data()), static_cast<std::streamsize>(n * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(out.m_fp32.data()), static_cast<std::streamsize>(n * sizeof(float)));
        ifs.read(reinterpret_cast<char*>(out.v_fp32.data()), static_cast<std::streamsize>(n * sizeof(float)));
    }
    if (!ifs) {
        if (err) *err = "Truncated .d2co file: " + path;
        return false;
    }
    return true;
}

} // namespace d2c::train

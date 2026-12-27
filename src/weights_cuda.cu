#if D2C_USE_CUDA

#include "d2c/weights_cuda.cuh"
#include "d2c/cuda_kernels.cuh"
#include "d2c/engine.hpp"
#include "d2c/fp8_utils.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace d2c::cuda {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    // Round-to-nearest-even matching IEEE / CUDA __float2bfloat16
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

inline float round_bf16(float f) {
    return bf16_bits_to_f32(f32_to_bf16_bits(f));
}

// Read any 1D/2D BF16, F32, MXFP8, or NVFP4 tensor into host FP32 vector
std::vector<float> read_tensor_f32(const SafetensorsStore& store, const std::string& name) {
    const auto& tv = store.get(name);
    if (tv.dtype == TensorDType::F32) {
        const size_t n = tv.numel();
        std::vector<float> out(n);
        std::memcpy(out.data(), tv.data, n * sizeof(float));
        return out;
    }
    if (tv.dtype == TensorDType::BF16) {
        const size_t n = tv.numel();
        std::vector<float> out(n);
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(p[i]);
        return out;
    }
    if (tv.dtype == TensorDType::F8_E4M3 && tv.shape.size() == 2 && store.has(name + "_scale")) {
        const size_t N = static_cast<size_t>(tv.shape[0]);
        const size_t K = static_cast<size_t>(tv.shape[1]);
        const auto& sc = store.get(name + "_scale");
        const size_t K32 = K / 32;
        std::vector<float> out(N * K);
        for (size_t n = 0; n < N; ++n) {
            for (size_t k = 0; k < K; ++k) {
                float w = fp8_e4m3_to_f32_host(tv.data[n * K + k]);
                float s = ue8m0_to_f32_host(sc.data[n * K32 + (k >> 5)]);
                out[n * K + k] = w * s;
            }
        }
        return out;
    }
    if (tv.dtype == TensorDType::U8 && tv.shape.size() == 2 &&
        store.has(name + "_scale") && store.has(name + "_scale_2")) {
        const size_t N = static_cast<size_t>(tv.shape[0]);
        const size_t K_half = static_cast<size_t>(tv.shape[1]);
        const size_t K = K_half * 2;
        const size_t K16 = K / 16;
        const auto& sc1 = store.get(name + "_scale");
        const auto& sc2_tv = store.get(name + "_scale_2");
        float sc2 = 1.0f;
        std::memcpy(&sc2, sc2_tv.data, sizeof(float));
        std::vector<float> out(N * K);
        for (size_t n = 0; n < N; ++n) {
            for (size_t kh = 0; kh < K_half; ++kh) {
                uint8_t byte = tv.data[n * K_half + kh];
                size_t k0 = kh * 2;
                float s1 = fp8_e4m3_to_f32_host(sc1.data[n * K16 + (k0 >> 4)]) * sc2;
                out[n * K + k0]     = fp4_e2m1_to_f32_host(byte & 0xFu) * s1;
                out[n * K + k0 + 1] = fp4_e2m1_to_f32_host((byte >> 4) & 0xFu) * s1;
            }
        }
        return out;
    }
    throw std::runtime_error("Unsupported dtype for " + name + ": " + dtype_name(tv.dtype));
}

// Host linear y = W @ x + b in FP32, rounded to BF16 (used once at load for 14 tiny loop conditioning rows)
std::vector<float> host_linear_bf16(
    const std::vector<float>& x,
    const std::vector<float>& w, // [N, K]
    const std::vector<float>& b, // [N]
    int N,
    int K) {
    std::vector<float> y(static_cast<size_t>(N), 0.0f);
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        const float* row = w.data() + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) {
            acc += row[k] * x[k];
        }
        acc += b[n];
        y[n] = round_bf16(acc);
    }
    return y;
}

__nv_bfloat16* upload_bf16_tensor(
    const SafetensorsStore& store,
    const std::string& name,
    size_t& bytes_acc,
    cudaStream_t stream) {
    const auto& tv = store.get(name);
    const size_t n = tv.numel();
    const size_t nbytes = n * sizeof(__nv_bfloat16);
    __nv_bfloat16* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, nbytes) != cudaSuccess) {
        throw std::runtime_error("CUDA OOM allocating " + name);
    }
    if (tv.dtype == TensorDType::BF16) {
        cudaMemcpyAsync(d_ptr, tv.data, nbytes, cudaMemcpyHostToDevice, stream);
    } else if (tv.dtype == TensorDType::F32) {
        std::vector<uint16_t> tmp(n);
        const auto* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = f32_to_bf16_bits(src[i]);
        cudaMemcpy(d_ptr, tmp.data(), nbytes, cudaMemcpyHostToDevice);
    } else {
        cudaFree(d_ptr);
        throw std::runtime_error("Unsupported dtype for BF16 upload " + name + ": " + dtype_name(tv.dtype));
    }
    bytes_acc += nbytes;
    return d_ptr;
}

float* upload_f32_tensor(
    const SafetensorsStore& store,
    const std::string& name,
    size_t& bytes_acc) {
    auto host = read_tensor_f32(store, name);
    const size_t nbytes = host.size() * sizeof(float);
    float* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, nbytes) != cudaSuccess) {
        throw std::runtime_error("CUDA OOM allocating F32 " + name);
    }
    cudaMemcpy(d_ptr, host.data(), nbytes, cudaMemcpyHostToDevice);
    bytes_acc += nbytes;
    return d_ptr;
}

LinearQuantKind detect_linear_format(const SafetensorsStore& store, const std::string& name) {
    const auto& tv = store.get(name);
    if (tv.dtype == TensorDType::U8 && store.has(name + "_scale") && store.has(name + "_scale_2")) {
        return LinearQuantKind::NVFP4;
    }
    if (tv.dtype == TensorDType::F8_E4M3 && store.has(name + "_scale")) {
        return LinearQuantKind::MXFP8;
    }
    return LinearQuantKind::BF16;
}

void upload_linear_bf16(
    const SafetensorsStore& store,
    const std::string& name,
    Bf16LinearWeight& out,
    size_t& bytes_acc,
    bool& any_quant,
    cudaStream_t stream) {
    const auto& tv = store.get(name);
    if (tv.shape.size() != 2) {
        throw std::runtime_error("Expected 2D matrix for " + name);
    }
    const auto fmt = detect_linear_format(store, name);
    out.quant = fmt;
    out.col_offset = 0;
    if (fmt == LinearQuantKind::BF16) {
        out.N = static_cast<int>(tv.shape[0]);
        out.K = static_cast<int>(tv.shape[1]);
        out.d_weight = upload_bf16_tensor(store, name, bytes_acc, stream);
        return;
    }
    any_quant = true;
    if (fmt == LinearQuantKind::MXFP8) {
        out.N = static_cast<int>(tv.shape[0]);
        out.K = static_cast<int>(tv.shape[1]);
        const auto& sc = store.get(name + "_scale");
        if (cudaMalloc(&out.d_weight_fp8, tv.nbytes) != cudaSuccess ||
            cudaMalloc(&out.d_block_scales, sc.nbytes) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating MXFP8 " + name);
        }
        cudaMemcpyAsync(out.d_weight_fp8, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(out.d_block_scales, sc.data, sc.nbytes, cudaMemcpyHostToDevice, stream);
        out.has_uniform_row_scale = true;
        out.uniform_row_scale = 1.0f;
        bytes_acc += tv.nbytes + sc.nbytes;
        return;
    }
    out.N = static_cast<int>(tv.shape[0]);
    out.K = static_cast<int>(tv.shape[1]) * 2;
    const auto& sc1 = store.get(name + "_scale");
    const auto& sc2_tv = store.get(name + "_scale_2");
    float sc2 = 1.0f;
    std::memcpy(&sc2, sc2_tv.data, sizeof(float));
    out.has_uniform_row_scale = true;
    out.uniform_row_scale = sc2;
    std::vector<float> row_sc2(static_cast<size_t>(out.N), sc2);
    if (cudaMalloc(&out.d_weight_fp8, tv.nbytes) != cudaSuccess ||
        cudaMalloc(&out.d_block_scales, sc1.nbytes) != cudaSuccess ||
        cudaMalloc(&out.d_row_scales, static_cast<size_t>(out.N) * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("CUDA OOM allocating NVFP4 " + name);
    }
    cudaMemcpyAsync(out.d_weight_fp8, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(out.d_block_scales, sc1.data, sc1.nbytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpy(out.d_row_scales, row_sc2.data(), row_sc2.size() * sizeof(float), cudaMemcpyHostToDevice);
    bytes_acc += tv.nbytes + sc1.nbytes + row_sc2.size() * sizeof(float);
}

void upload_same_format_run(
    const SafetensorsStore& store,
    const std::vector<std::string>& names,
    LinearQuantKind fmt,
    int col_offset,
    Bf16LinearWeight& out,
    size_t& bytes_acc,
    cudaStream_t stream) {
    int total_N = 0;
    int K = -1;
    for (const auto& name : names) {
        const auto& tv = store.get(name);
        int n = static_cast<int>(tv.shape[0]);
        int k = static_cast<int>(tv.shape[1]) * (fmt == LinearQuantKind::NVFP4 ? 2 : 1);
        if (K < 0) K = k;
        else if (K != k) throw std::runtime_error("Mismatched K in fused concat: " + name);
        total_N += n;
    }
    out.N = total_N;
    out.K = K;
    out.col_offset = col_offset;
    out.quant = fmt;

    if (fmt == LinearQuantKind::BF16) {
        size_t total_bytes = static_cast<size_t>(total_N) * K * sizeof(__nv_bfloat16);
        if (cudaMalloc(&out.d_weight, total_bytes) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating fused BF16 " + names.front());
        }
        size_t row_off = 0;
        for (const auto& name : names) {
            const auto& tv = store.get(name);
            cudaMemcpyAsync(out.d_weight + row_off * K, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream);
            row_off += static_cast<size_t>(tv.shape[0]);
        }
        bytes_acc += total_bytes;
        return;
    }
    if (fmt == LinearQuantKind::MXFP8) {
        size_t w_bytes = static_cast<size_t>(total_N) * K;
        size_t sc_bytes = static_cast<size_t>(total_N) * (K / 32);
        if (cudaMalloc(&out.d_weight_fp8, w_bytes) != cudaSuccess ||
            cudaMalloc(&out.d_block_scales, sc_bytes) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating fused MXFP8 " + names.front());
        }
        size_t row_off = 0;
        for (const auto& name : names) {
            const auto& tv = store.get(name);
            const auto& sc = store.get(name + "_scale");
            cudaMemcpyAsync(out.d_weight_fp8 + row_off * K, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(out.d_block_scales + row_off * (K / 32), sc.data, sc.nbytes, cudaMemcpyHostToDevice, stream);
            row_off += static_cast<size_t>(tv.shape[0]);
        }
        out.has_uniform_row_scale = true;
        out.uniform_row_scale = 1.0f;
        bytes_acc += w_bytes + sc_bytes;
        return;
    }
    size_t w_bytes = static_cast<size_t>(total_N) * (K / 2);
    size_t sc1_bytes = static_cast<size_t>(total_N) * (K / 16);
    std::vector<float> row_sc2(static_cast<size_t>(total_N), 1.0f);
    if (cudaMalloc(&out.d_weight_fp8, w_bytes) != cudaSuccess ||
        cudaMalloc(&out.d_block_scales, sc1_bytes) != cudaSuccess ||
        cudaMalloc(&out.d_row_scales, static_cast<size_t>(total_N) * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("CUDA OOM allocating fused NVFP4 " + names.front());
    }
    size_t row_off = 0;
    bool all_same_sc2 = true;
    float first_sc2 = 0.0f;
    float min_sc2 = 1e30f;
    float max_sc2 = 0.0f;
    bool have_first_sc2 = false;
    for (const auto& name : names) {
        const auto& sc2_tv = store.get(name + "_scale_2");
        float sc2 = 1.0f;
        std::memcpy(&sc2, sc2_tv.data, sizeof(float));
        if (!have_first_sc2) { first_sc2 = sc2; have_first_sc2 = true; }
        else if (sc2 != first_sc2) { all_same_sc2 = false; }
        if (sc2 < min_sc2) min_sc2 = sc2;
        if (sc2 > max_sc2) max_sc2 = sc2;
    }
    // Unify concatenated NVFP4 weight_scale_2 (e.g. gdp_in_proj / qkv) by folding ratio
    // sc2_i / max_sc2 <= 1.0 into FP8 block scales -> enables zero-copy direct_c (-4.4 ms @ 4K)!
    const bool unify_sc2 = !all_same_sc2 && have_first_sc2 && min_sc2 > 0.0f && (max_sc2 / min_sc2) <= 16.0f;
    const float unified_sc2 = unify_sc2 ? max_sc2 : first_sc2;
    std::vector<uint8_t> sc1_rescaled;
    for (const auto& name : names) {
        const auto& tv = store.get(name);
        const auto& sc1 = store.get(name + "_scale");
        const auto& sc2_tv = store.get(name + "_scale_2");
        float sc2 = 1.0f;
        std::memcpy(&sc2, sc2_tv.data, sizeof(float));
        size_t n_sub = static_cast<size_t>(tv.shape[0]);
        cudaMemcpyAsync(out.d_weight_fp8 + row_off * (K / 2), tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream);
        if (unify_sc2 && sc2 != max_sc2) {
            const float ratio = sc2 / max_sc2;
            sc1_rescaled.resize(sc1.nbytes);
            for (size_t bi = 0; bi < sc1.nbytes; ++bi) {
                float s1 = fp8_e4m3_to_f32_host(sc1.data[bi]) * ratio;
                sc1_rescaled[bi] = f32_to_fp8_e4m3_host(s1);
            }
            cudaMemcpy(out.d_block_scales + row_off * (K / 16), sc1_rescaled.data(), sc1.nbytes, cudaMemcpyHostToDevice);
            for (size_t r = 0; r < n_sub; ++r) row_sc2[row_off + r] = max_sc2;
        } else {
            cudaMemcpyAsync(out.d_block_scales + row_off * (K / 16), sc1.data, sc1.nbytes, cudaMemcpyHostToDevice, stream);
            for (size_t r = 0; r < n_sub; ++r) row_sc2[row_off + r] = sc2;
        }
        row_off += n_sub;
    }
    out.has_uniform_row_scale = have_first_sc2 && (all_same_sc2 || unify_sc2);
    out.uniform_row_scale = out.has_uniform_row_scale ? unified_sc2 : 1.0f;
    cudaMemcpy(out.d_row_scales, row_sc2.data(), row_sc2.size() * sizeof(float), cudaMemcpyHostToDevice);
    bytes_acc += w_bytes + sc1_bytes + row_sc2.size() * sizeof(float);
}

void upload_concat_linear_bf16(
    const SafetensorsStore& store,
    const std::vector<std::string>& names,
    Bf16LinearWeight& out,
    size_t& bytes_acc,
    bool& any_quant,
    cudaStream_t stream) {
    struct Run {
        LinearQuantKind fmt;
        int col_offset;
        std::vector<std::string> names;
    };
    std::vector<Run> runs;
    int total_N = 0;
    int K = -1;
    for (const auto& name : names) {
        auto fmt = detect_linear_format(store, name);
        if (fmt != LinearQuantKind::BF16) any_quant = true;
        const auto& tv = store.get(name);
        int n = static_cast<int>(tv.shape[0]);
        int k = static_cast<int>(tv.shape[1]) * (fmt == LinearQuantKind::NVFP4 ? 2 : 1);
        if (K < 0) K = k;
        if (runs.empty() || runs.back().fmt != fmt) {
            runs.push_back(Run{fmt, total_N, {name}});
        } else {
            runs.back().names.push_back(name);
        }
        total_N += n;
    }
    if (runs.size() == 1) {
        upload_same_format_run(store, runs[0].names, runs[0].fmt, 0, out, bytes_acc, stream);
        return;
    }
    out.N = total_N;
    out.K = K;
    out.quant = LinearQuantKind::BF16;
    out.sub_weights.resize(runs.size());
    for (size_t i = 0; i < runs.size(); ++i) {
        upload_same_format_run(store, runs[i].names, runs[i].fmt, runs[i].col_offset,
                               out.sub_weights[i], bytes_acc, stream);
    }
}

__nv_bfloat16* upload_host_f32_as_bf16(
    const std::vector<float>& host,
    size_t& bytes_acc) {
    const size_t n = host.size();
    std::vector<uint16_t> bf16(n);
    for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16_bits(host[i]);
    const size_t nbytes = n * sizeof(__nv_bfloat16);
    __nv_bfloat16* d_ptr = nullptr;
    if (cudaMalloc(&d_ptr, nbytes) != cudaSuccess) {
        throw std::runtime_error("CUDA OOM allocating precomputed table");
    }
    cudaMemcpy(d_ptr, bf16.data(), nbytes, cudaMemcpyHostToDevice);
    bytes_acc += nbytes;
    return d_ptr;
}

} // namespace

void LayerWeightsGpu::free_gpu() {
    if (d_norm) { cudaFree(d_norm); d_norm = nullptr; }
    gdp_in_proj.free_gpu();
    if (d_conv1d) { cudaFree(d_conv1d); d_conv1d = nullptr; }
    if (d_A_log) { cudaFree(d_A_log); d_A_log = nullptr; }
    if (d_dt_bias) { cudaFree(d_dt_bias); d_dt_bias = nullptr; }
    if (d_gdp_norm) { cudaFree(d_gdp_norm); d_gdp_norm = nullptr; }
    gdp_out_proj.free_gpu();
    attn_qkv_proj.free_gpu();
    attn_o_proj.free_gpu();
    mlp_up_proj.free_gpu();
    mlp_down_proj.free_gpu();
    if (d_cond_table) { cudaFree(d_cond_table); d_cond_table = nullptr; }
    cond_down_proj.free_gpu();
    cond_up_proj.free_gpu();
}

void ModelWeightsGpu::free_gpu() {
    if (d_embed_tokens) { cudaFree(d_embed_tokens); d_embed_tokens = nullptr; }
    if (h_embed_tokens_pinned) { cudaFreeHost(h_embed_tokens_pinned); h_embed_tokens_pinned = nullptr; }
    embed_vocab = 0;
    embed_hidden = 0;
    if (d_norm_f) { cudaFree(d_norm_f); d_norm_f = nullptr; }
    lm_head.free_gpu();
    if (d_seam_entry_norm) { cudaFree(d_seam_entry_norm); d_seam_entry_norm = nullptr; }
    if (d_seam_table) { cudaFree(d_seam_table); d_seam_table = nullptr; }
    state_update_proj.free_gpu();
    if (d_state_update_bias) { cudaFree(d_state_update_bias); d_state_update_bias = nullptr; }
    if (d_base_alpha_raw) { cudaFree(d_base_alpha_raw); d_base_alpha_raw = nullptr; }
    for (auto& l : layers) l.free_gpu();
    layers.clear();
    total_gpu_bytes = 0;
    has_quantized_weights = false;
}

void ModelWeightsGpu::load_bf16_from_safetensors(
    const SafetensorsStore& store,
    const Dory2Config& cfg,
    cudaStream_t stream) {
    free_gpu();

    d_embed_tokens = upload_bf16_tensor(store, "model.embed_tokens.weight", total_gpu_bytes, stream);
    embed_vocab = cfg.vocab_size;
    embed_hidden = cfg.hidden_size;
    d_norm_f = upload_bf16_tensor(store, "model.norm_f.weight", total_gpu_bytes, stream);
    upload_linear_bf16(store, "lm_head.weight", lm_head, total_gpu_bytes, has_quantized_weights, stream);

    // State update & seam entry norm
    d_seam_entry_norm = upload_bf16_tensor(store, "model.loop_seam.entry_norm.weight", total_gpu_bytes, stream);
    upload_linear_bf16(store, "model.state_update.proj.weight", state_update_proj, total_gpu_bytes, has_quantized_weights, stream);
    d_state_update_bias = upload_bf16_tensor(store, "model.state_update.proj.bias", total_gpu_bytes, stream);
    d_base_alpha_raw = upload_f32_tensor(store, "model.state_update.base_alpha_raw", total_gpu_bytes);

    // Precompute the 14 loop conditioning vectors c(progress, budget) in exact BF16 arithmetic
    const int cond_dim = cfg.loop_conditioning_hidden_size;
    const int max_loops = cfg.n_recurrent_loops;
    const int kmax = cfg.loop_conditioning_max_loops;
    const int total_rows = Dory2Config::total_loop_table_rows(max_loops);

    auto lc_w0 = read_tensor_f32(store, "model.loop_conditioner.mlp.0.weight");
    auto lc_b0 = read_tensor_f32(store, "model.loop_conditioner.mlp.0.bias");
    auto lc_w2 = read_tensor_f32(store, "model.loop_conditioner.mlp.2.weight");
    auto lc_b2 = read_tensor_f32(store, "model.loop_conditioner.mlp.2.bias");

    std::vector<std::vector<float>> cond_vecs;
    std::vector<int> cond_steps;
    cond_vecs.reserve(static_cast<size_t>(total_rows));
    cond_steps.reserve(static_cast<size_t>(total_rows));

    for (int k = 1; k <= max_loops; ++k) {
        float budget = static_cast<float>(std::min(k, kmax)) / static_cast<float>(kmax);
        for (int t = 0; t <= k; ++t) {
            float progress = (t < k) ? (static_cast<float>(t + 1) / static_cast<float>(k)) : 1.0f;
            auto emb_p = compute_sinusoidal_embedding(progress, cond_dim);
            auto emb_b = compute_sinusoidal_embedding(budget, cond_dim);
            std::vector<float> inp(static_cast<size_t>(2 * cond_dim));
            for (int j = 0; j < cond_dim; ++j) {
                inp[j] = round_bf16(emb_p[j]);
                inp[cond_dim + j] = round_bf16(emb_b[j]);
            }
            auto h = host_linear_bf16(inp, lc_w0, lc_b0, cond_dim, 2 * cond_dim);
            for (int j = 0; j < cond_dim; ++j) {
                float v = h[j];
                h[j] = round_bf16(v * sigmoid_f32(v)); // SiLU
            }
            auto c = host_linear_bf16(h, lc_w2, lc_b2, cond_dim, cond_dim);
            cond_vecs.push_back(std::move(c));
            cond_steps.push_back(t);
        }
    }

    // Build packed seam table: [total_rows, 4 * hidden] = [entry_scale, entry_shift, exit_gate, input_mix]
    const int H = cfg.hidden_size;
    auto eg_w = read_tensor_f32(store, "model.loop_seam.entry_gamma.weight");
    auto eg_b = read_tensor_f32(store, "model.loop_seam.entry_gamma.bias");
    auto eb_w = read_tensor_f32(store, "model.loop_seam.entry_beta.weight");
    auto eb_b = read_tensor_f32(store, "model.loop_seam.entry_beta.bias");
    auto xg_w = read_tensor_f32(store, "model.loop_seam.exit_gate.weight");
    auto xg_b = read_tensor_f32(store, "model.loop_seam.exit_gate.bias");
    auto im_w = read_tensor_f32(store, "model.loop_seam.input_mix.weight");
    auto im_b = read_tensor_f32(store, "model.loop_seam.input_mix.bias");

    std::vector<float> seam_host(static_cast<size_t>(total_rows) * 4 * H, 0.0f);
    for (int r = 0; r < total_rows; ++r) {
        const auto& c = cond_vecs[r];
        float prior = (cond_steps[r] == 0) ? 1.0f : 0.0f;
        auto es = host_linear_bf16(c, eg_w, eg_b, H, cond_dim);
        auto eb = host_linear_bf16(c, eb_w, eb_b, H, cond_dim);
        auto xg = host_linear_bf16(c, xg_w, xg_b, H, cond_dim);
        auto im = host_linear_bf16(c, im_w, im_b, H, cond_dim);
        float* dst = seam_host.data() + static_cast<size_t>(r) * 4 * H;
        for (int d = 0; d < H; ++d) {
            dst[d] = round_bf16(1.0f + es[d]);
            dst[H + d] = eb[d];
            dst[2 * H + d] = round_bf16(prior + xg[d]);
            dst[3 * H + d] = im[d];
        }
    }
    d_seam_table = upload_host_f32_as_bf16(seam_host, total_gpu_bytes);

    // Load all 52 layers
    layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    const int R = cfg.loop_adapter_rank;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& lw = layers[i];
        lw.type = cfg.layer_types[i];
        const std::string lp = "model.layers." + std::to_string(i);
        lw.d_norm = upload_bf16_tensor(store, lp + ".norm.weight", total_gpu_bytes, stream);

        if (lw.type == LayerType::LinearAttention) {
            // Fuse z, v, k, q, b, a into single in_proj [14720, 3072] (or contiguous same-format runs!)
            upload_concat_linear_bf16(
                store,
                {lp + ".mixer.z_proj.weight",
                 lp + ".mixer.v_proj.weight",
                 lp + ".mixer.k_proj.weight",
                 lp + ".mixer.q_proj.weight",
                 lp + ".mixer.b_proj.weight",
                 lp + ".mixer.a_proj.weight"},
                lw.gdp_in_proj,
                total_gpu_bytes,
                has_quantized_weights,
                stream);
            // Upload conv1d.weight transposed [C, 4] -> [4, C] for 100% coalesced GPU reads
            {
                const auto& tv = store.get(lp + ".mixer.conv1d.weight");
                const int C = static_cast<int>(tv.shape[0]);
                const int W = static_cast<int>(tv.numel() / C);
                auto f32 = read_tensor_f32(store, lp + ".mixer.conv1d.weight");
                std::vector<float> trans(f32.size());
                for (int c = 0; c < C; ++c) {
                    for (int w = 0; w < W; ++w) {
                        trans[static_cast<size_t>(w) * C + c] = f32[static_cast<size_t>(c) * W + w];
                    }
                }
                lw.d_conv1d = upload_host_f32_as_bf16(trans, total_gpu_bytes);
            }
            lw.d_A_log = upload_f32_tensor(store, lp + ".mixer.A_log", total_gpu_bytes);
            lw.d_dt_bias = upload_f32_tensor(store, lp + ".mixer.dt_bias", total_gpu_bytes);
            lw.d_gdp_norm = upload_bf16_tensor(store, lp + ".mixer.norm.weight", total_gpu_bytes, stream);
            upload_linear_bf16(store, lp + ".mixer.out_proj.weight", lw.gdp_out_proj, total_gpu_bytes, has_quantized_weights, stream);
        } else if (lw.type == LayerType::FullAttention) {
            upload_concat_linear_bf16(
                store,
                {lp + ".mixer.q_proj.weight",
                 lp + ".mixer.k_proj.weight",
                 lp + ".mixer.v_proj.weight"},
                lw.attn_qkv_proj,
                total_gpu_bytes,
                has_quantized_weights,
                stream);
            upload_linear_bf16(store, lp + ".mixer.o_proj.weight", lw.attn_o_proj, total_gpu_bytes, has_quantized_weights, stream);
        } else {
            upload_linear_bf16(store, lp + ".mixer.up_proj.weight", lw.mlp_up_proj, total_gpu_bytes, has_quantized_weights, stream);
            upload_linear_bf16(store, lp + ".mixer.down_proj.weight", lw.mlp_down_proj, total_gpu_bytes, has_quantized_weights, stream);
        }

        if (i >= cfg.n_input_layers) {
            lw.has_loop_cond = true;
            const std::string cp = lp + ".loop_conditioning";
            upload_linear_bf16(store, cp + ".down_proj.weight", lw.cond_down_proj, total_gpu_bytes, has_quantized_weights, stream);
            upload_linear_bf16(store, cp + ".up_proj.weight", lw.cond_up_proj, total_gpu_bytes, has_quantized_weights, stream);

            auto gm_w = read_tensor_f32(store, cp + ".gamma_head.weight");
            auto gm_b = read_tensor_f32(store, cp + ".gamma_head.bias");
            auto bt_w = read_tensor_f32(store, cp + ".beta_head.weight");
            auto bt_b = read_tensor_f32(store, cp + ".beta_head.bias");
            auto gt_w = read_tensor_f32(store, cp + ".gate_head.weight");
            auto gt_b = read_tensor_f32(store, cp + ".gate_head.bias");
            auto ag_w = read_tensor_f32(store, cp + ".adapter_gate.weight");
            auto ag_b = read_tensor_f32(store, cp + ".adapter_gate.bias");

            const int stride = 3 * H + R;
            std::vector<float> tbl_host(static_cast<size_t>(total_rows) * stride, 0.0f);
            for (int r = 0; r < total_rows; ++r) {
                const auto& c = cond_vecs[r];
                auto sc = host_linear_bf16(c, gm_w, gm_b, H, cond_dim);
                auto sh = host_linear_bf16(c, bt_w, bt_b, H, cond_dim);
                auto gt = host_linear_bf16(c, gt_w, gt_b, H, cond_dim);
                auto ag = host_linear_bf16(c, ag_w, ag_b, R, cond_dim);
                float* dst = tbl_host.data() + static_cast<size_t>(r) * stride;
                for (int d = 0; d < H; ++d) {
                    dst[d] = round_bf16(1.0f + sc[d]);
                    dst[H + d] = sh[d];
                    dst[2 * H + d] = round_bf16(1.0f + gt[d]);
                }
                for (int j = 0; j < R; ++j) {
                    dst[3 * H + j] = ag[j];
                }
            }
            lw.d_cond_table = upload_host_f32_as_bf16(tbl_host, total_gpu_bytes);
        }
    }

    cudaStreamSynchronize(stream);
}

void ModelWeightsGpu::quantize_linear_weights_fp8(cudaStream_t stream) {
    auto quant_one = [&](Bf16LinearWeight& w) {
        if (!w.d_weight || w.quant != LinearQuantKind::BF16 || !w.sub_weights.empty() || w.N <= 0 || w.K <= 0) return;
        const size_t numel = static_cast<size_t>(w.N) * w.K;
        if (cudaMalloc(&w.d_weight_fp8, numel * sizeof(uint8_t)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating FP8 weight");
        }
        if (cudaMalloc(&w.d_row_scales, static_cast<size_t>(w.N) * sizeof(float)) != cudaSuccess) {
            cudaFree(w.d_weight_fp8);
            w.d_weight_fp8 = nullptr;
            throw std::runtime_error("CUDA OOM allocating FP8 row scales");
        }
        launch_quantize_bf16_to_fp8_rowwise(w.d_weight, w.d_weight_fp8, w.d_row_scales, w.N, w.K, stream);
        cudaStreamSynchronize(stream);
        cudaFree(w.d_weight);
        w.d_weight = nullptr;
        w.is_fp8 = true;
        w.quant = LinearQuantKind::FP8_ROW;
        has_quantized_weights = true;
        const size_t freed = numel * sizeof(__nv_bfloat16);
        const size_t added = numel * sizeof(uint8_t) + static_cast<size_t>(w.N) * sizeof(float);
        total_gpu_bytes = total_gpu_bytes - freed + added;
    };

    auto quant_fp8_col = [&](Bf16LinearWeight& w) {
        if (!w.d_weight || w.quant != LinearQuantKind::BF16 || !w.sub_weights.empty() || w.N <= 0 || w.K <= 0) return;
        const size_t numel = static_cast<size_t>(w.N) * w.K;
        __nv_bfloat16* tmp_kn = nullptr;
        if (cudaMalloc(&tmp_kn, numel * sizeof(__nv_bfloat16)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating temp transpose buffer for FP8_COL");
        }
        launch_transpose_bf16_nk_to_kn(w.d_weight, tmp_kn, w.N, w.K, stream);
        if (cudaMalloc(&w.d_weight_fp8, numel * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc(&w.d_row_scales, static_cast<size_t>(w.K) * sizeof(float)) != cudaSuccess) {
            cudaFree(tmp_kn);
            throw std::runtime_error("CUDA OOM allocating FP8_COL weight");
        }
        // Row-wise FP8 on [K, N] gives per-input-neuron scale_k [K] -> 0 scale loads inside sparse N loop!
        launch_quantize_bf16_to_fp8_rowwise(tmp_kn, w.d_weight_fp8, w.d_row_scales, w.K, w.N, stream);
        cudaStreamSynchronize(stream);
        cudaFree(tmp_kn);
        cudaFree(w.d_weight);
        w.d_weight = nullptr;
        w.is_fp8 = true;
        w.is_col_major = true;
        w.quant = LinearQuantKind::FP8_ROW;
        has_quantized_weights = true;
        const size_t freed = numel * sizeof(__nv_bfloat16);
        const size_t added = numel * sizeof(uint8_t) + static_cast<size_t>(w.K) * sizeof(float);
        total_gpu_bytes = total_gpu_bytes - freed + added;
    };

    quant_one(lm_head);
    quant_one(state_update_proj);
    for (auto& lw : layers) {
        quant_one(lw.gdp_in_proj);
        quant_one(lw.gdp_out_proj);
        quant_one(lw.attn_qkv_proj);
        quant_one(lw.attn_o_proj);
        quant_one(lw.mlp_up_proj);
        // Column-major [K, N] FP8 for 100% lossless ReLU^2 sparse AXPY (~88-91% exact zeros!)
        if ((lw.mlp_down_proj.N % 64) == 0 && (lw.mlp_down_proj.K % 64) == 0) {
            quant_fp8_col(lw.mlp_down_proj);
        } else {
            quant_one(lw.mlp_down_proj);
        }
        // Note (live A/B): keep cond_down_proj [256,3072] & cond_up_proj [3072,256] in BF16/FP16
        // so the Split-K fused adapter_gate GEMV stays active (quantizing them regressed T4 K=4 by -7%!).
    }
    cudaStreamSynchronize(stream);
}

void ModelWeightsGpu::offload_embed_to_cpu(cudaStream_t stream) {
    if (!d_embed_tokens || h_embed_tokens_pinned != nullptr || embed_vocab <= 0 || embed_hidden <= 0) return;
    const size_t bytes = static_cast<size_t>(embed_vocab) * embed_hidden * sizeof(uint16_t);
    if (cudaMallocHost(&h_embed_tokens_pinned, bytes) != cudaSuccess) {
        throw std::runtime_error("CUDA OOM allocating pinned host embed_tokens");
    }
    cudaMemcpyAsync(h_embed_tokens_pinned, d_embed_tokens, bytes, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_embed_tokens);
    d_embed_tokens = nullptr;
    if (total_gpu_bytes >= bytes) total_gpu_bytes -= bytes;
}

void ModelWeightsGpu::quantize_linear_weights_q5h(bool hq_mode, cudaStream_t stream, bool q4_mode) {
    auto quant_q5h = [&](Bf16LinearWeight& w) {
        if (!w.d_weight || w.quant != LinearQuantKind::BF16 || !w.sub_weights.empty() ||
            w.N <= 0 || w.K <= 0 || (w.K % 128) != 0) return;
        const size_t n_pad16 = ((static_cast<size_t>(w.N) + 15) / 16) * 16;
        const size_t lo_bytes = n_pad16 * (w.K / 2);
        const size_t hi_bytes = n_pad16 * (w.K / 32) * sizeof(uint32_t);
        const size_t sc_bytes = n_pad16 * (w.K / 64) * 2ULL; // FP16 [ceil(N/16), K/64, 16]
        if (cudaMalloc(&w.d_weight_fp8, lo_bytes) != cudaSuccess ||
            cudaMalloc(&w.d_q5h_hi, hi_bytes) != cudaSuccess ||
            cudaMalloc(&w.d_q5h_scales, sc_bytes) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating Q5H weight");
        }
        if (n_pad16 > static_cast<size_t>(w.N)) {
            cudaMemsetAsync(w.d_weight_fp8, 0, lo_bytes, stream);
            cudaMemsetAsync(w.d_q5h_hi, 0, hi_bytes, stream);
            cudaMemsetAsync(w.d_q5h_scales, 0, sc_bytes, stream);
        }
        launch_quantize_bf16_to_q5h(w.d_weight, w.d_weight_fp8, w.d_q5h_hi, w.d_q5h_scales, w.N, w.K, stream);
        cudaStreamSynchronize(stream);
        const size_t freed = static_cast<size_t>(w.N) * w.K * sizeof(__nv_bfloat16);
        cudaFree(w.d_weight);
        w.d_weight = nullptr;
        size_t kept_hi = hi_bytes;
        if (q4_mode) {
            // Q4H (4.25 bpp): drop the Matryoshka LSB 1-bit plane -> -20% weight VRAM & DRAM!
            cudaFree(w.d_q5h_hi);
            w.d_q5h_hi = nullptr;
            kept_hi = 0;
        }
        w.quant = LinearQuantKind::Q5H;
        has_quantized_weights = true;
        total_gpu_bytes = total_gpu_bytes - freed + (lo_bytes + kept_hi + sc_bytes);
    };

    auto quant_fp8 = [&](Bf16LinearWeight& w) {
        if (!w.d_weight || w.quant != LinearQuantKind::BF16 || !w.sub_weights.empty() || w.N <= 0 || w.K <= 0) return;
        const size_t numel = static_cast<size_t>(w.N) * w.K;
        if (cudaMalloc(&w.d_weight_fp8, numel) != cudaSuccess ||
            cudaMalloc(&w.d_row_scales, static_cast<size_t>(w.N) * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating Q5H_HQ FP8 weight");
        }
        launch_quantize_bf16_to_fp8_rowwise(w.d_weight, w.d_weight_fp8, w.d_row_scales, w.N, w.K, stream);
        cudaStreamSynchronize(stream);
        cudaFree(w.d_weight);
        w.d_weight = nullptr;
        w.is_fp8 = true;
        w.quant = LinearQuantKind::FP8_ROW;
        has_quantized_weights = true;
        total_gpu_bytes = total_gpu_bytes - numel * 2 + (numel + static_cast<size_t>(w.N) * sizeof(float));
    };

    auto quant_q5_col = [&](Bf16LinearWeight& w) {
        if (!w.d_weight || w.quant != LinearQuantKind::BF16 || !w.sub_weights.empty() ||
            w.N <= 0 || w.K <= 0 || (w.N % 64) != 0) return;
        const size_t numel = static_cast<size_t>(w.N) * w.K;
        __nv_bfloat16* tmp_kn = nullptr;
        if (cudaMalloc(&tmp_kn, numel * sizeof(__nv_bfloat16)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM allocating temp transpose buffer for Q5_0_COL");
        }
        launch_transpose_bf16_nk_to_kn(w.d_weight, tmp_kn, w.N, w.K, stream);
        const size_t lo_bytes = static_cast<size_t>(w.K) * (w.N / 2);
        const size_t hi_bytes = static_cast<size_t>(w.K) * (w.N / 32) * sizeof(uint32_t);
        const size_t sc_bytes = static_cast<size_t>(w.K) * (w.N / 64) * 2ULL; // FP16
        if (cudaMalloc(&w.d_weight_fp8, lo_bytes) != cudaSuccess ||
            cudaMalloc(&w.d_q5h_hi, hi_bytes) != cudaSuccess ||
            cudaMalloc(&w.d_q5h_scales, sc_bytes) != cudaSuccess) {
            cudaFree(tmp_kn);
            throw std::runtime_error("CUDA OOM allocating Q5_0_COL weight");
        }
        launch_quantize_bf16_to_q5_col(tmp_kn, w.d_weight_fp8, w.d_q5h_hi, w.d_q5h_scales, w.K, w.N, stream);
        cudaStreamSynchronize(stream);
        cudaFree(tmp_kn);
        const size_t freed = numel * sizeof(__nv_bfloat16);
        cudaFree(w.d_weight);
        w.d_weight = nullptr;
        w.quant = LinearQuantKind::Q5_0_COL;
        w.is_col_major = true;
        has_quantized_weights = true;
        total_gpu_bytes = total_gpu_bytes - freed + (lo_bytes + hi_bytes + sc_bytes);
    };

    if (hq_mode) {
        quant_fp8(lm_head);
        quant_fp8(state_update_proj);
    } else {
        quant_q5h(lm_head);
        quant_q5h(state_update_proj);
    }
    for (auto& lw : layers) {
        quant_q5h(lw.gdp_in_proj);
        quant_q5h(lw.gdp_out_proj);
        quant_q5h(lw.attn_qkv_proj);
        quant_q5h(lw.attn_o_proj);
        quant_q5h(lw.mlp_up_proj);
        // Unrotated column-major [K, N] Q5_0 for 100% lossless ReLU^2 sparse AXPY!
        if ((lw.mlp_down_proj.N % 64) == 0 && (lw.mlp_down_proj.K % 64) == 0) {
            quant_q5_col(lw.mlp_down_proj);
        } else {
            quant_q5h(lw.mlp_down_proj);
        }
        // Note (live A/B): keep cond_down_proj & cond_up_proj in BF16/FP16 for Split-K fused adapter_gate GEMV!
    }
    cudaStreamSynchronize(stream);
}

void ModelWeightsGpu::prepare_sparse_mlp_down_bf16(cudaStream_t stream) {
    for (auto& lw : layers) {
        auto& w = lw.mlp_down_proj;
        if (!w.d_weight || w.quant != LinearQuantKind::BF16 || !w.sub_weights.empty() ||
            w.is_col_major || w.N <= 0 || w.K <= 0 || (w.N % 64) != 0) continue;
        const size_t numel = static_cast<size_t>(w.N) * w.K;
        __nv_bfloat16* dst_kn = nullptr;
        if (cudaMalloc(&dst_kn, numel * sizeof(__nv_bfloat16)) != cudaSuccess) {
            throw std::runtime_error("CUDA OOM transposing BF16 mlp_down_proj to column-major");
        }
        launch_transpose_bf16_nk_to_kn(w.d_weight, dst_kn, w.N, w.K, stream);
        cudaStreamSynchronize(stream);
        cudaFree(w.d_weight);
        w.d_weight = dst_kn;
        w.is_col_major = true;
    }
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

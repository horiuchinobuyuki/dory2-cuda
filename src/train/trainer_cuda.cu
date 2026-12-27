#if D2C_USE_CUDA

#include "d2c/train/trainer_cuda.hpp"
#include "d2c/train/cuda_train_kernels.cuh"
#include "d2c/train/math_ref.hpp"
#include "d2c/cuda_kernels.cuh"
#include "d2c/safetensors.hpp"

#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace d2c::train {

namespace {

constexpr int kGdpCkptStride = 16;
constexpr int kLmVocabChunk  = 8192; // Divisible by 128; 4096*8192*2 = 64 MiB logits tile

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS error (") + what + "): code=" + std::to_string(static_cast<int>(st)));
    }
}

template <typename T>
T* alloc_gpu(size_t count, const char* name) {
    if (count == 0) return nullptr;
    T* p = nullptr;
    cudaError_t err = cudaMalloc(&p, count * sizeof(T));
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA OOM allocating ") + name + " (" +
                                 std::to_string(count * sizeof(T) / (1024.0 * 1024.0)) + " MiB): " +
                                 cudaGetErrorString(err));
    }
    return p;
}

template <typename T>
void free_gpu(T*& p) {
    if (p) {
        cudaFree(p);
        p = nullptr;
    }
}

// Build topological GDP segment descriptors for packed SFT, Tree-Prefix SFT, and Prefix-Sharing DPO!
std::vector<cuda::GdpSegmentDesc> build_gdp_segments(
    const std::vector<int32_t>& doc_ids,
    const std::vector<int8_t>& branch_ids,
    int ckpt_stride,
    int* out_total_ckpts,
    int* out_branch_slots) {
    const int T = static_cast<int>(doc_ids.size());
    std::vector<cuda::GdpSegmentDesc> segs;
    if (T == 0) {
        *out_total_ckpts = 0;
        *out_branch_slots = 0;
        return segs;
    }

    // Identify which doc_ids have child branches (branch_id > 0)
    std::unordered_map<int32_t, bool> doc_has_branches;
    for (int t = 0; t < T; ++t) {
        if (branch_ids[t] > 0) doc_has_branches[doc_ids[t]] = true;
    }

    std::unordered_map<int32_t, int32_t> prefix_end_tok;
    std::unordered_map<int32_t, int32_t> prefix_state_slot;
    int next_slot = 0;
    int ckpt_cursor = 0;

    int t = 0;
    while (t < T) {
        int32_t d = doc_ids[t];
        int8_t b = branch_ids[t];
        int start = t;
        while (t < T && doc_ids[t] == d && branch_ids[t] == b) ++t;
        int len = t - start;

        cuda::GdpSegmentDesc seg;
        seg.tok_start = start;
        seg.tok_len = len;
        seg.ckpt_offset = ckpt_cursor;
        ckpt_cursor += (len + ckpt_stride - 1) / ckpt_stride;

        if (b == 0) {
            seg.parent_tok_end = -1;
            seg.init_state_slot = -1;
            if (doc_has_branches[d]) {
                seg.save_state_slot = next_slot++;
                prefix_end_tok[d] = start + len - 1;
                prefix_state_slot[d] = seg.save_state_slot;
            } else {
                seg.save_state_slot = -1;
            }
        } else {
            auto it = prefix_state_slot.find(d);
            if (it != prefix_state_slot.end()) {
                seg.parent_tok_end = prefix_end_tok[d];
                seg.init_state_slot = it->second;
            } else {
                seg.parent_tok_end = -1;
                seg.init_state_slot = -1;
            }
            seg.save_state_slot = -1;
        }
        segs.push_back(seg);
    }

    *out_total_ckpts = ckpt_cursor;
    *out_branch_slots = next_slot;
    return segs;
}

std::vector<float> download_bf16_vec(const __nv_bfloat16* d_ptr, size_t n, cudaStream_t stream) {
    std::vector<uint16_t> raw(n);
    check_cuda(cudaMemcpyAsync(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "dl_bf16");
    check_cuda(cudaStreamSynchronize(stream), "sync_dl_bf16");
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(raw[i]);
    return out;
}

void upload_bf16_vec(__nv_bfloat16* d_ptr, const std::vector<float>& src, cudaStream_t stream) {
    std::vector<uint16_t> raw(src.size());
    for (size_t i = 0; i < src.size(); ++i) raw[i] = fp32_to_bf16_rne(src[i]);
    check_cuda(cudaMemcpyAsync(d_ptr, raw.data(), raw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "ul_bf16");
}

} // namespace

CudaTrainer::~CudaTrainer() {
    free_all();
}

void CudaTrainer::free_all() {
    if (stream_) cudaStreamSynchronize(stream_);

    for (auto*& p : d_layer_in_ckpts_) free_gpu(p);
    d_layer_in_ckpts_.clear();
    for (auto*& p : d_loop_state_ckpts_) free_gpu(p);
    d_loop_state_ckpts_.clear();
    for (auto*& p : d_loop_in_ckpts_) free_gpu(p);
    d_loop_in_ckpts_.clear();
    for (auto*& p : d_loop_x_out_ckpts_) free_gpu(p);
    d_loop_x_out_ckpts_.clear();
    for (auto*& p : d_seam_rstd_ckpts_) free_gpu(p);
    d_seam_rstd_ckpts_.clear();
    for (auto*& p : d_su_alpha_ckpts_) free_gpu(p);
    d_su_alpha_ckpts_.clear();

    free_gpu(d_token_ids_);
    free_gpu(d_doc_ids_);
    free_gpu(d_branch_ids_);
    free_gpu(d_hidden_);
    free_gpu(d_input_h_);
    free_gpu(d_final_h_);
    free_gpu(d_final_rstd_);
    free_gpu(d_grad_h_);
    free_gpu(d_grad_input_h_);
    free_gpu(d_grad_loop_in_);
    free_gpu(d_grad_state_);
    free_gpu(d_grad_gate_lin_);
    free_gpu(d_su_logits_);

    free_gpu(d_normed_);
    free_gpu(d_layer_rstd_);
    free_gpu(d_y_film_);
    free_gpu(d_cond_mid_);
    free_gpu(d_y_in_);
    free_gpu(d_mixer_out_);
    free_gpu(d_d_mixer_out_);
    free_gpu(d_d_y_in_);
    free_gpu(d_d_y_film_);
    free_gpu(d_d_normed_);

    free_gpu(d_proj_buf_);
    free_gpu(d_d_proj_buf_);
    free_gpu(d_conv_out_);
    free_gpu(d_conv_pre_silu_);
    free_gpu(d_d_conv_out_);
    free_gpu(d_core_out_);
    free_gpu(d_d_core_out_);
    free_gpu(d_gdp_norm_out_);
    free_gpu(d_attn_lse_);
    free_gpu(d_attn_di_);
    free_gpu(d_ssm_ckpts_);
    free_gpu(d_branch_states_);
    free_gpu(d_branch_d_states_);
    free_gpu(d_chunk_hist_);
    free_gpu(d_conv_f32_scratch_);

    free_gpu(d_lora_drop_);
    free_gpu(d_lora_mid_);
    free_gpu(d_lora_dmid_);
    free_gpu(d_x_rot_);
    free_gpu(d_dequant_w_);
    dequant_w_cap_ = 0;
    free_gpu(d_fp16_a_);
    free_gpu(d_fp16_b_);
    free_gpu(d_fp16_c_);
    fp16_a_cap_ = fp16_b_cap_ = fp16_c_cap_ = 0;

    free_gpu(d_valid_rows_);
    free_gpu(d_valid_labels_);
    free_gpu(d_valid_h_);
    free_gpu(d_valid_dh_);
    free_gpu(d_logits_tile_);
    free_gpu(d_lse_m_);
    free_gpu(d_lse_sum_);
    free_gpu(d_tgt_logit_);
    free_gpu(d_lse_final_);
    free_gpu(d_token_logp_);
    free_gpu(d_token_grad_scale_);

    free_gpu(d_lora_master_);
    free_gpu(d_lora_bf16_);
    free_gpu(d_lora_grad_);
    free_gpu(d_lora_m_);
    free_gpu(d_lora_v_);
    free_gpu(d_grad_norm_sq_);

    weights_.free_gpu();

    if (d_cublas_ws_) { cudaFree(d_cublas_ws_); d_cublas_ws_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }

    buf_T_cap_ = 0;
    buf_ckpt_cap_ = 0;
    buf_branch_cap_ = 0;
}

double CudaTrainer::allocated_vram_gib() const {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

void CudaTrainer::init(const Dory2Config& model_cfg, const TrainConfig& train_cfg) {
    free_all();
    model_cfg_ = model_cfg;
    train_cfg_ = train_cfg;

    int dev = 0;
    cudaDeviceProp prop{};
    check_cuda(cudaGetDevice(&dev), "get_device");
    check_cuda(cudaGetDeviceProperties(&prop, dev), "get_device_props");
    use_fp16_gemm_ = (prop.major < 8);

    std::cout << "[d2c-train] GPU: " << prop.name << " (SM " << prop.major << "." << prop.minor
              << ", " << (prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) << " GiB, GEMM="
              << (use_fp16_gemm_ ? "FP16-TC(SM75)" : "BF16-TC(SM80+)") << ")\n";

    check_cuda(cudaStreamCreate(&stream_), "stream_create");
    check_cublas(cublasCreate(&cublas_), "cublas_create");
    check_cublas(cublasSetStream(cublas_, stream_), "cublas_set_stream");
    check_cuda(cudaMalloc(&d_cublas_ws_, 16ULL * 1024 * 1024), "cublas_ws");
    check_cublas(cublasSetWorkspace(cublas_, d_cublas_ws_, 16ULL * 1024 * 1024), "cublas_set_ws");

    // Load frozen base weights in requested precision
    SafetensorsStore store;
    store.open(train_cfg_.model_dir);
    weights_.load_bf16_from_safetensors(store, model_cfg_, stream_);

    if (!weights_.has_quantized_weights) {
        if (train_cfg_.base_precision == WeightPrecision::FP8) {
            weights_.quantize_linear_weights_fp8(stream_);
        } else if (train_cfg_.base_precision == WeightPrecision::Q5H) {
            weights_.quantize_linear_weights_q5h(false, stream_, false);
        } else if (train_cfg_.base_precision == WeightPrecision::Q5H_HQ) {
            weights_.quantize_linear_weights_q5h(true, stream_, false);
        } else if (train_cfg_.base_precision == WeightPrecision::Q4H) {
            weights_.quantize_linear_weights_q5h(false, stream_, true);
        }
    }
    check_cuda(cudaStreamSynchronize(stream_), "sync_weights");

    std::cout << "[d2c-train] Frozen base loaded: " << weight_precision_name(train_cfg_.base_precision)
              << " (" << (weights_.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB GPU weights, "
              << "VRAM used=" << allocated_vram_gib() << " GiB)\n";

    init_lora_buffers();
}

void CudaTrainer::init_lora_buffers() {
    lora_slots_.clear();
    lora_lookup_.assign(model_cfg_.num_hidden_layers, std::vector<int>(6, -1));
    total_lora_params_ = 0;

    const int H = model_cfg_.hidden_size;
    const int I = model_cfg_.intermediate_size;
    const int r = train_cfg_.lora_rank;
    const int attn_q_dim = model_cfg_.num_attention_heads * model_cfg_.head_dim;
    const int attn_qkv_dim = (model_cfg_.num_attention_heads + 2 * model_cfg_.num_key_value_heads) * model_cfg_.head_dim;

    auto add_slot = [&](int layer_idx, LoraModuleId mid, int N, int K) {
        if ((train_cfg_.lora_targets & (1u << static_cast<uint32_t>(mid))) == 0) return;
        GpuLoraSlot s;
        s.layer_idx = layer_idx;
        s.mod_id = mid;
        s.N = N;
        s.K = K;
        s.r = r;
        s.a_offset = total_lora_params_;
        total_lora_params_ += static_cast<size_t>(r) * K;
        s.b_offset = total_lora_params_;
        total_lora_params_ += static_cast<size_t>(N) * r;
        int idx = static_cast<int>(lora_slots_.size());
        lora_slots_.push_back(s);
        lora_lookup_[layer_idx][static_cast<int>(mid)] = idx;
    };

    for (int l = 0; l < model_cfg_.num_hidden_layers; ++l) {
        if (!train_cfg_.layer_is_trainable(l)) continue;
        LayerType lt = model_cfg_.layer_types[l];
        if (lt == LayerType::LinearAttention) {
            add_slot(l, LoraModuleId::GdpInProj, model_cfg_.gdp_in_proj_dim(), H);
            add_slot(l, LoraModuleId::GdpOutProj, H, model_cfg_.gdp_value_dim());
        } else if (lt == LayerType::FullAttention) {
            add_slot(l, LoraModuleId::AttnQkvProj, attn_qkv_dim, H);
            add_slot(l, LoraModuleId::AttnOProj, H, attn_q_dim);
        } else {
            add_slot(l, LoraModuleId::MlpUpProj, I, H);
            add_slot(l, LoraModuleId::MlpDownProj, H, I);
        }
    }

    if (total_lora_params_ == 0) {
        throw std::runtime_error("No LoRA slots configured! Check --target-modules and --layers-to-transform.");
    }

    // Kaiming uniform A, zero B (standard LoRA init)
    std::mt19937 rng(train_cfg_.seed);
    std::vector<float> h_master(total_lora_params_, 0.0f);
    for (const auto& s : lora_slots_) {
        float bound = std::sqrt(1.0f / static_cast<float>(s.K));
        std::uniform_real_distribution<float> dist(-bound, bound);
        for (size_t i = 0; i < static_cast<size_t>(s.r) * s.K; ++i) {
            h_master[s.a_offset + i] = dist(rng);
        }
    }

    d_lora_master_ = alloc_gpu<float>(total_lora_params_, "lora_master");
    d_lora_bf16_   = alloc_gpu<__nv_bfloat16>(total_lora_params_, "lora_bf16");
    d_lora_grad_   = alloc_gpu<float>(total_lora_params_, "lora_grad");
    d_lora_m_      = alloc_gpu<float>(total_lora_params_, "lora_m");
    d_lora_v_      = alloc_gpu<float>(total_lora_params_, "lora_v");
    d_grad_norm_sq_ = alloc_gpu<float>(1, "grad_norm_sq");

    check_cuda(cudaMemcpyAsync(d_lora_master_, h_master.data(), total_lora_params_ * sizeof(float),
                               cudaMemcpyHostToDevice, stream_), "ul_lora_master");
    d2c::cuda::launch_f32_to_bf16(d_lora_master_, d_lora_bf16_, static_cast<int>(total_lora_params_), stream_);
    check_cuda(cudaMemsetAsync(d_lora_grad_, 0, total_lora_params_ * sizeof(float), stream_), "zero_lora_grad");
    check_cuda(cudaMemsetAsync(d_lora_m_, 0, total_lora_params_ * sizeof(float), stream_), "zero_lora_m");
    check_cuda(cudaMemsetAsync(d_lora_v_, 0, total_lora_params_ * sizeof(float), stream_), "zero_lora_v");
    check_cuda(cudaStreamSynchronize(stream_), "sync_lora_init");

    std::cout << "[d2c-train] Trainable LoRA: " << lora_slots_.size() << " matrices, "
              << total_lora_params_ << " params (" << (total_lora_params_ / 1e6) << "M, rank=" << r
              << ", alpha=" << train_cfg_.lora_alpha << ")\n";
}

void CudaTrainer::ensure_token_buffers(int T, int total_ckpts, int num_branch_slots) {
    const int H = model_cfg_.hidden_size;
    const int R_cond = model_cfg_.loop_adapter_rank;
    const int HV = model_cfg_.linear_num_value_heads;
    const int K_gdp = model_cfg_.linear_key_head_dim;
    const int V_gdp = model_cfg_.linear_value_head_dim;
    const int M_hh = model_cfg_.linear_num_householder;
    const int attn_qkv_dim = (model_cfg_.num_attention_heads + 2 * model_cfg_.num_key_value_heads) * model_cfg_.head_dim;
    const int max_proj = std::max({model_cfg_.gdp_in_proj_dim(), model_cfg_.intermediate_size, attn_qkv_dim});
    const int conv_dim = model_cfg_.gdp_conv_dim();
    const int val_dim = model_cfg_.gdp_value_dim();
    const int HQ = model_cfg_.num_attention_heads;
    const int max_loops = std::max(1, train_cfg_.train_loops_max);
    const int total_exec_layers = model_cfg_.n_input_layers + max_loops * model_cfg_.n_recurrent_layers + model_cfg_.n_output_layers;

    if (T > buf_T_cap_) {
        for (auto*& p : d_layer_in_ckpts_) free_gpu(p);
        for (auto*& p : d_loop_state_ckpts_) free_gpu(p);
        for (auto*& p : d_loop_in_ckpts_) free_gpu(p);
        for (auto*& p : d_loop_x_out_ckpts_) free_gpu(p);
        for (auto*& p : d_seam_rstd_ckpts_) free_gpu(p);
        for (auto*& p : d_su_alpha_ckpts_) free_gpu(p);

        free_gpu(d_token_ids_); free_gpu(d_doc_ids_); free_gpu(d_branch_ids_);
        free_gpu(d_hidden_); free_gpu(d_input_h_); free_gpu(d_final_h_); free_gpu(d_final_rstd_);
        free_gpu(d_grad_h_); free_gpu(d_grad_input_h_); free_gpu(d_grad_loop_in_);
        free_gpu(d_grad_state_); free_gpu(d_grad_gate_lin_); free_gpu(d_su_logits_);
        free_gpu(d_normed_); free_gpu(d_layer_rstd_); free_gpu(d_y_film_); free_gpu(d_cond_mid_);
        free_gpu(d_y_in_); free_gpu(d_mixer_out_); free_gpu(d_d_mixer_out_);
        free_gpu(d_d_y_in_); free_gpu(d_d_y_film_); free_gpu(d_d_normed_);
        free_gpu(d_proj_buf_); free_gpu(d_d_proj_buf_);
        free_gpu(d_conv_out_); free_gpu(d_conv_pre_silu_); free_gpu(d_d_conv_out_);
        free_gpu(d_core_out_); free_gpu(d_d_core_out_); free_gpu(d_gdp_norm_out_);
        free_gpu(d_attn_lse_); free_gpu(d_attn_di_);
        free_gpu(d_conv_f32_scratch_);
        free_gpu(d_lora_drop_); free_gpu(d_lora_mid_); free_gpu(d_lora_dmid_); free_gpu(d_x_rot_);
        free_gpu(d_valid_rows_); free_gpu(d_valid_labels_); free_gpu(d_valid_h_); free_gpu(d_valid_dh_);
        free_gpu(d_logits_tile_); free_gpu(d_lse_m_); free_gpu(d_lse_sum_);
        free_gpu(d_tgt_logit_); free_gpu(d_lse_final_); free_gpu(d_token_logp_); free_gpu(d_token_grad_scale_);

        buf_T_cap_ = ((T + 127) / 128) * 128;
        const size_t TH = static_cast<size_t>(buf_T_cap_) * H;

        d_token_ids_ = alloc_gpu<int32_t>(buf_T_cap_, "token_ids");
        d_doc_ids_ = alloc_gpu<int32_t>(buf_T_cap_, "doc_ids");
        d_branch_ids_ = alloc_gpu<int8_t>(buf_T_cap_, "branch_ids");
        d_hidden_ = alloc_gpu<__nv_bfloat16>(TH, "hidden");
        d_input_h_ = alloc_gpu<__nv_bfloat16>(TH, "input_h");
        d_final_h_ = alloc_gpu<__nv_bfloat16>(TH, "final_h");
        d_final_rstd_ = alloc_gpu<float>(buf_T_cap_, "final_rstd");
        d_grad_h_ = alloc_gpu<__nv_bfloat16>(TH, "grad_h");
        d_grad_input_h_ = alloc_gpu<__nv_bfloat16>(TH, "grad_input_h");
        d_grad_loop_in_ = alloc_gpu<__nv_bfloat16>(TH, "grad_loop_in");
        d_grad_state_ = alloc_gpu<__nv_bfloat16>(TH, "grad_state");
        d_grad_gate_lin_ = alloc_gpu<__nv_bfloat16>(TH, "grad_gate_lin");
        d_su_logits_ = alloc_gpu<__nv_bfloat16>(TH, "su_logits");

        d_layer_in_ckpts_.resize(total_exec_layers, nullptr);
        for (int i = 0; i < total_exec_layers; ++i) {
            d_layer_in_ckpts_[i] = alloc_gpu<__nv_bfloat16>(TH, "layer_in_ckpt");
        }
        d_loop_state_ckpts_.resize(max_loops, nullptr);
        d_loop_in_ckpts_.resize(max_loops, nullptr);
        d_loop_x_out_ckpts_.resize(max_loops, nullptr);
        d_seam_rstd_ckpts_.resize(max_loops, nullptr);
        d_su_alpha_ckpts_.resize(max_loops, nullptr);
        for (int k = 0; k < max_loops; ++k) {
            d_loop_state_ckpts_[k] = alloc_gpu<__nv_bfloat16>(TH, "loop_state_ckpt");
            d_loop_in_ckpts_[k]    = alloc_gpu<__nv_bfloat16>(TH, "loop_in_ckpt");
            d_loop_x_out_ckpts_[k] = alloc_gpu<__nv_bfloat16>(TH, "loop_x_out_ckpt");
            d_seam_rstd_ckpts_[k]  = alloc_gpu<float>(buf_T_cap_, "seam_rstd_ckpt");
            d_su_alpha_ckpts_[k]   = alloc_gpu<float>(TH, "su_alpha_ckpt");
        }

        d_normed_ = alloc_gpu<__nv_bfloat16>(TH, "normed");
        d_layer_rstd_ = alloc_gpu<float>(buf_T_cap_, "layer_rstd");
        d_y_film_ = alloc_gpu<__nv_bfloat16>(TH, "y_film");
        d_cond_mid_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * R_cond, "cond_mid");
        d_y_in_ = alloc_gpu<__nv_bfloat16>(TH, "y_in");
        d_mixer_out_ = alloc_gpu<__nv_bfloat16>(TH, "mixer_out");
        d_d_mixer_out_ = alloc_gpu<__nv_bfloat16>(TH, "d_mixer_out");
        d_d_y_in_ = alloc_gpu<__nv_bfloat16>(TH, "d_y_in");
        d_d_y_film_ = alloc_gpu<__nv_bfloat16>(TH, "d_y_film");
        d_d_normed_ = alloc_gpu<__nv_bfloat16>(TH, "d_normed");

        d_proj_buf_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * max_proj, "proj_buf");
        d_d_proj_buf_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * max_proj, "d_proj_buf");
        d_conv_out_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * std::max(conv_dim, model_cfg_.intermediate_size), "conv_out");
        d_conv_pre_silu_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * conv_dim, "conv_pre_silu");
        d_d_conv_out_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * conv_dim, "d_conv_out");
        d_core_out_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * val_dim, "core_out");
        d_d_core_out_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * val_dim, "d_core_out");
        d_gdp_norm_out_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * val_dim, "gdp_norm_out");
        d_attn_lse_ = alloc_gpu<float>(static_cast<size_t>(buf_T_cap_) * HQ, "attn_lse");
        d_attn_di_ = alloc_gpu<float>(static_cast<size_t>(buf_T_cap_) * HQ, "attn_di");
        // Sized to hold BOTH conv_f32 [T, conv_dim] AND zero-atomic dkq_per_hv [T, M+1, HV, 64] BF16!
        const size_t scratch_floats = std::max(
            static_cast<size_t>(buf_T_cap_) * conv_dim,
            (static_cast<size_t>(buf_T_cap_) * (M_hh + 1) * HV * K_gdp + 1) / 2);
        d_conv_f32_scratch_ = alloc_gpu<float>(scratch_floats, "conv_f32_scratch");

        d_lora_drop_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * std::max(H, model_cfg_.intermediate_size), "lora_drop");
        d_lora_mid_  = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * std::max(1, train_cfg_.lora_rank), "lora_mid");
        d_lora_dmid_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * std::max(1, train_cfg_.lora_rank), "lora_dmid");
        d_x_rot_     = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * std::max(H, model_cfg_.intermediate_size), "x_rot");

        d_valid_rows_ = alloc_gpu<int32_t>(buf_T_cap_, "valid_rows");
        d_valid_labels_ = alloc_gpu<int32_t>(buf_T_cap_, "valid_labels");
        d_valid_h_ = alloc_gpu<__nv_bfloat16>(TH, "valid_h");
        d_valid_dh_ = alloc_gpu<__nv_bfloat16>(TH, "valid_dh");
        d_logits_tile_ = alloc_gpu<__nv_bfloat16>(static_cast<size_t>(buf_T_cap_) * kLmVocabChunk, "logits_tile");
        d_lse_m_ = alloc_gpu<float>(buf_T_cap_, "lse_m");
        d_lse_sum_ = alloc_gpu<float>(buf_T_cap_, "lse_sum");
        d_tgt_logit_ = alloc_gpu<float>(buf_T_cap_, "tgt_logit");
        d_lse_final_ = alloc_gpu<float>(buf_T_cap_, "lse_final");
        d_token_logp_ = alloc_gpu<float>(buf_T_cap_, "token_logp");
        d_token_grad_scale_ = alloc_gpu<float>(buf_T_cap_, "token_grad_scale");

        if (!d_chunk_hist_) {
            // 8 parallel segments x HV x 16 x 32 x 64 FP32 = 96 MiB (100% L2-resident on Blackwell!)
            d_chunk_hist_ = alloc_gpu<float>(static_cast<size_t>(8) * HV * kGdpCkptStride * K_gdp * V_gdp, "chunk_hist");
        }
    }

    if (total_ckpts > buf_ckpt_cap_) {
        free_gpu(d_ssm_ckpts_);
        buf_ckpt_cap_ = std::max(total_ckpts, 64);
        d_ssm_ckpts_ = alloc_gpu<float>(static_cast<size_t>(buf_ckpt_cap_) * HV * K_gdp * V_gdp, "ssm_ckpts");
    }

    int need_br = std::max(num_branch_slots, 1);
    if (need_br > buf_branch_cap_) {
        free_gpu(d_branch_states_);
        free_gpu(d_branch_d_states_);
        buf_branch_cap_ = need_br;
        d_branch_states_   = alloc_gpu<float>(static_cast<size_t>(buf_branch_cap_) * HV * K_gdp * V_gdp, "branch_states");
        d_branch_d_states_ = alloc_gpu<float>(static_cast<size_t>(buf_branch_cap_) * HV * K_gdp * V_gdp, "branch_d_states");
    }
}

void CudaTrainer::gemm_bf16_raw(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K, float alpha, float beta,
    bool trans_a, bool trans_b, int lda, int ldb, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    if (!use_fp16_gemm_) {
        check_cublas(cublasGemmEx(
            cublas_, op_b, op_a,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, ldb,
            A, CUDA_R_16BF, lda,
            &beta,
            C, CUDA_R_16BF, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_bf16");
        return;
    }

    // SM75 FP16 Tensor Core fallback (supports arbitrary lda/ldb/ldc & beta!)
    const int a_rows = trans_a ? K : M;
    const int b_rows = trans_b ? N : K;
    const size_t a_need = static_cast<size_t>(a_rows) * lda;
    const size_t b_need = static_cast<size_t>(b_rows) * ldb;
    const size_t c_need = static_cast<size_t>(M) * N;
    if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
    if (b_need > fp16_b_cap_) { free_gpu(d_fp16_b_); d_fp16_b_ = alloc_gpu<uint16_t>(b_need, "fp16_b"); fp16_b_cap_ = b_need; }
    if (c_need > fp16_c_cap_) { free_gpu(d_fp16_c_); d_fp16_c_ = alloc_gpu<uint16_t>(c_need, "fp16_c"); fp16_c_cap_ = c_need; }

    d2c::cuda::launch_bf16_to_fp16(A, d_fp16_a_, static_cast<int>(a_need), stream_);
    d2c::cuda::launch_bf16_to_fp16(B, d_fp16_b_, static_cast<int>(b_need), stream_);
    if (beta != 0.0f) {
        if (ldc != N) {
            throw std::runtime_error("gemm_bf16_raw SM75: non-zero beta with strided ldc not supported");
        }
        d2c::cuda::launch_bf16_to_fp16(C, d_fp16_c_, static_cast<int>(c_need), stream_);
    }
    check_cublas(cublasGemmEx(
        cublas_, op_b, op_a,
        N, M, K,
        &alpha,
        d_fp16_b_, CUDA_R_16F, ldb,
        d_fp16_a_, CUDA_R_16F, lda,
        &beta,
        d_fp16_c_, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_fp16_sm75");
    d2c::cuda::launch_fp16_to_bf16_strided(d_fp16_c_, C, M, N, ldc, stream_);
}

void CudaTrainer::gemm_f32_accum(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C_f32,
    int M, int N, int K, float alpha, float beta,
    bool trans_a, bool trans_b) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int lda = trans_a ? M : K;
    const int ldb = trans_b ? K : N;
    const int ldc = N;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    if (!use_fp16_gemm_) {
        check_cublas(cublasGemmEx(
            cublas_, op_b, op_a,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, ldb,
            A, CUDA_R_16BF, lda,
            &beta,
            C_f32, CUDA_R_32F, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_f32_bf16");
        return;
    }

    const size_t a_need = static_cast<size_t>(M) * K;
    const size_t b_need = static_cast<size_t>(K) * N;
    if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
    if (b_need > fp16_b_cap_) { free_gpu(d_fp16_b_); d_fp16_b_ = alloc_gpu<uint16_t>(b_need, "fp16_b"); fp16_b_cap_ = b_need; }
    d2c::cuda::launch_bf16_to_fp16(A, d_fp16_a_, static_cast<int>(a_need), stream_);
    d2c::cuda::launch_bf16_to_fp16(B, d_fp16_b_, static_cast<int>(b_need), stream_);
    check_cublas(cublasGemmEx(
        cublas_, op_b, op_a,
        N, M, K,
        &alpha,
        d_fp16_b_, CUDA_R_16F, ldb,
        d_fp16_a_, CUDA_R_16F, lda,
        &beta,
        C_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_f32_fp16");
}

void CudaTrainer::linear_fwd(
    const __nv_bfloat16* X, const d2c::cuda::Bf16LinearWeight& W,
    __nv_bfloat16* Y, int T, float beta,
    const GpuLoraSlot* lora, bool lora_enabled, uint64_t drop_seed) {
    auto ensure_dequant = [&](size_t elems) -> void* {
        if (elems > dequant_w_cap_) {
            free_gpu(d_dequant_w_);
            d_dequant_w_ = alloc_gpu<uint16_t>(elems, "dequant_w");
            dequant_w_cap_ = elems;
        }
        return d_dequant_w_;
    };

    auto run_sub = [&](const d2c::cuda::Bf16LinearWeight& sub, int col_off, int ldc, float cur_beta) {
        const size_t w_elems = static_cast<size_t>(sub.N) * sub.K;
        __nv_bfloat16* Y_dst = Y + col_off;

        if (sub.quant == d2c::cuda::LinearQuantKind::BF16) {
            if (sub.is_col_major) {
                gemm_bf16_raw(X, sub.d_weight, Y_dst, T, sub.N, sub.K, 1.0f, cur_beta, false, false, sub.K, sub.N, ldc);
            } else {
                gemm_bf16_raw(X, sub.d_weight, Y_dst, T, sub.N, sub.K, 1.0f, cur_beta, false, true, sub.K, sub.K, ldc);
            }
            return;
        }

        void* w_dq = ensure_dequant(w_elems);
        const bool out_fp16 = use_fp16_gemm_;
        const __nv_bfloat16* X_in = X;
        bool w_trans = !sub.is_col_major;
        int ldb = sub.is_col_major ? sub.N : sub.K;

        if (sub.quant == d2c::cuda::LinearQuantKind::FP8_ROW) {
            if (sub.is_col_major) {
                d2c::cuda::launch_dequant_fp8_rowwise(sub.d_weight_fp8, sub.d_row_scales, w_dq, sub.K, sub.N, out_fp16, stream_);
            } else {
                d2c::cuda::launch_dequant_fp8_rowwise(sub.d_weight_fp8, sub.d_row_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
            }
        } else if (sub.quant == d2c::cuda::LinearQuantKind::MXFP8) {
            d2c::cuda::launch_dequant_mxfp8(sub.d_weight_fp8, sub.d_block_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
        } else if (sub.quant == d2c::cuda::LinearQuantKind::NVFP4) {
            d2c::cuda::launch_dequant_nvfp4(sub.d_weight_fp8, sub.d_block_scales, sub.d_row_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
        } else if (sub.quant == d2c::cuda::LinearQuantKind::Q5_0_COL) {
            d2c::cuda::launch_dequant_q5_col(sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales, w_dq, sub.K, sub.N, out_fp16, stream_);
        } else if (sub.quant == d2c::cuda::LinearQuantKind::Q5H) {
            d2c::cuda::launch_hadamard_rotate_128_bf16(X, d_x_rot_, T, sub.K, stream_);
            X_in = d_x_rot_;
            d2c::cuda::launch_dequant_q5h(sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
        }

        if (!out_fp16) {
            gemm_bf16_raw(X_in, reinterpret_cast<const __nv_bfloat16*>(w_dq), Y_dst,
                          T, sub.N, sub.K, 1.0f, cur_beta, false, w_trans, sub.K, ldb, ldc);
        } else {
            const size_t a_need = static_cast<size_t>(T) * sub.K;
            const size_t c_need = static_cast<size_t>(T) * sub.N;
            if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
            if (c_need > fp16_c_cap_) { free_gpu(d_fp16_c_); d_fp16_c_ = alloc_gpu<uint16_t>(c_need, "fp16_c"); fp16_c_cap_ = c_need; }
            d2c::cuda::launch_bf16_to_fp16(X_in, d_fp16_a_, static_cast<int>(a_need), stream_);
            if (cur_beta != 0.0f) {
                d2c::cuda::launch_bf16_to_fp16(Y_dst, d_fp16_c_, static_cast<int>(c_need), stream_);
            }
            const float one = 1.0f;
            check_cublas(cublasGemmEx(
                cublas_, w_trans ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                sub.N, T, sub.K,
                &one,
                w_dq, CUDA_R_16F, ldb,
                d_fp16_a_, CUDA_R_16F, sub.K,
                &cur_beta,
                d_fp16_c_, CUDA_R_16F, sub.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "linear_fwd_dq_fp16");
            d2c::cuda::launch_fp16_to_bf16_strided(d_fp16_c_, Y_dst, T, sub.N, ldc, stream_);
        }
    };

    if (!W.sub_weights.empty()) {
        for (const auto& sw : W.sub_weights) {
            run_sub(sw, sw.col_offset, W.N, beta);
        }
    } else {
        run_sub(W, 0, W.N, beta);
    }

    // LoRA delta: Y += scale * (drop(X) @ A^T) @ B^T
    if (lora && lora_enabled && lora->r > 0) {
        const __nv_bfloat16* X_lora = X;
        if (train_cfg_.lora_dropout > 0.0f) {
            cuda::launch_lora_dropout_bf16(X, d_lora_drop_, T * W.K, train_cfg_.lora_dropout, drop_seed, stream_);
            X_lora = d_lora_drop_;
        }
        const __nv_bfloat16* dA = d_lora_bf16_ + lora->a_offset;
        const __nv_bfloat16* dB = d_lora_bf16_ + lora->b_offset;
        gemm_bf16_raw(X_lora, dA, d_lora_mid_, T, lora->r, W.K, 1.0f, 0.0f, false, true, W.K, W.K, lora->r);
        gemm_bf16_raw(d_lora_mid_, dB, Y, T, W.N, lora->r, train_cfg_.lora_scaling(), 1.0f, false, true, lora->r, lora->r, W.N);
    }
}

void CudaTrainer::linear_bwd(
    const __nv_bfloat16* dY, const __nv_bfloat16* X,
    const d2c::cuda::Bf16LinearWeight& W,
    __nv_bfloat16* dX, int T, float dx_beta,
    const GpuLoraSlot* lora, uint64_t drop_seed) {
    auto ensure_dequant = [&](size_t elems) -> void* {
        if (elems > dequant_w_cap_) {
            free_gpu(d_dequant_w_);
            d_dequant_w_ = alloc_gpu<uint16_t>(elems, "dequant_w");
            dequant_w_cap_ = elems;
        }
        return d_dequant_w_;
    };

    // 1. Frozen base dX = dY @ W  (handles BF16, FP8_ROW, MXFP8, NVFP4, Q5H/Q4H, Q5_0_COL, sub_weights)
    auto run_sub_bwd = [&](const d2c::cuda::Bf16LinearWeight& sub, int col_off, int dy_stride, float cur_beta) {
        const size_t w_elems = static_cast<size_t>(sub.N) * sub.K;
        const __nv_bfloat16* dY_src = dY + col_off;

        if (sub.quant == d2c::cuda::LinearQuantKind::BF16) {
            bool w_trans = sub.is_col_major;
            int ldb = sub.is_col_major ? sub.N : sub.K;
            if (!use_fp16_gemm_) {
                gemm_bf16_raw(dY_src, sub.d_weight, dX, T, sub.K, sub.N, 1.0f, cur_beta, false, w_trans, dy_stride, ldb, sub.K);
            } else {
                const size_t a_need = static_cast<size_t>(T) * dy_stride;
                const size_t b_need = w_elems;
                const size_t c_need = static_cast<size_t>(T) * sub.K;
                if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
                if (b_need > fp16_b_cap_) { free_gpu(d_fp16_b_); d_fp16_b_ = alloc_gpu<uint16_t>(b_need, "fp16_b"); fp16_b_cap_ = b_need; }
                if (c_need > fp16_c_cap_) { free_gpu(d_fp16_c_); d_fp16_c_ = alloc_gpu<uint16_t>(c_need, "fp16_c"); fp16_c_cap_ = c_need; }
                d2c::cuda::launch_bf16_to_fp16(dY, d_fp16_a_, static_cast<int>(a_need), stream_);
                d2c::cuda::launch_bf16_to_fp16(sub.d_weight, d_fp16_b_, static_cast<int>(b_need), stream_);
                if (cur_beta != 0.0f) d2c::cuda::launch_bf16_to_fp16(dX, d_fp16_c_, static_cast<int>(c_need), stream_);
                const float one = 1.0f;
                check_cublas(cublasGemmEx(
                    cublas_, w_trans ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                    sub.K, T, sub.N, &one,
                    d_fp16_b_, CUDA_R_16F, ldb,
                    d_fp16_a_ + col_off, CUDA_R_16F, dy_stride,
                    &cur_beta, d_fp16_c_, CUDA_R_16F, sub.K,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "bwd_bf16_sm75");
                d2c::cuda::launch_fp16_to_bf16(d_fp16_c_, dX, static_cast<int>(c_need), stream_);
            }
            return;
        }

        void* w_dq = ensure_dequant(w_elems);
        const bool out_fp16 = use_fp16_gemm_;
        const bool is_q5h = (sub.quant == d2c::cuda::LinearQuantKind::Q5H);
        const bool w_trans = sub.is_col_major;
        const int ldb = sub.is_col_major ? sub.N : sub.K;

        if (sub.quant == d2c::cuda::LinearQuantKind::FP8_ROW) {
            if (sub.is_col_major) {
                d2c::cuda::launch_dequant_fp8_rowwise(sub.d_weight_fp8, sub.d_row_scales, w_dq, sub.K, sub.N, out_fp16, stream_);
            } else {
                d2c::cuda::launch_dequant_fp8_rowwise(sub.d_weight_fp8, sub.d_row_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
            }
        } else if (sub.quant == d2c::cuda::LinearQuantKind::MXFP8) {
            d2c::cuda::launch_dequant_mxfp8(sub.d_weight_fp8, sub.d_block_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
        } else if (sub.quant == d2c::cuda::LinearQuantKind::NVFP4) {
            d2c::cuda::launch_dequant_nvfp4(sub.d_weight_fp8, sub.d_block_scales, sub.d_row_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
        } else if (sub.quant == d2c::cuda::LinearQuantKind::Q5_0_COL) {
            d2c::cuda::launch_dequant_q5_col(sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales, w_dq, sub.K, sub.N, out_fp16, stream_);
        } else if (is_q5h) {
            d2c::cuda::launch_dequant_q5h(sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales, w_dq, sub.N, sub.K, out_fp16, stream_);
        }

        __nv_bfloat16* gemm_out = is_q5h ? d_x_rot_ : dX;
        float gemm_beta = is_q5h ? 0.0f : cur_beta;

        if (!out_fp16) {
            gemm_bf16_raw(dY_src, reinterpret_cast<const __nv_bfloat16*>(w_dq), gemm_out,
                          T, sub.K, sub.N, 1.0f, gemm_beta, false, w_trans, dy_stride, ldb, sub.K);
        } else {
            const size_t a_need = static_cast<size_t>(T) * dy_stride;
            const size_t c_need = static_cast<size_t>(T) * sub.K;
            if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
            if (c_need > fp16_c_cap_) { free_gpu(d_fp16_c_); d_fp16_c_ = alloc_gpu<uint16_t>(c_need, "fp16_c"); fp16_c_cap_ = c_need; }
            d2c::cuda::launch_bf16_to_fp16(dY, d_fp16_a_, static_cast<int>(a_need), stream_);
            if (gemm_beta != 0.0f) d2c::cuda::launch_bf16_to_fp16(gemm_out, d_fp16_c_, static_cast<int>(c_need), stream_);
            const float one = 1.0f;
            check_cublas(cublasGemmEx(
                cublas_, w_trans ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                sub.K, T, sub.N, &one,
                w_dq, CUDA_R_16F, ldb,
                d_fp16_a_ + col_off, CUDA_R_16F, dy_stride,
                &gemm_beta, d_fp16_c_, CUDA_R_16F, sub.K,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "bwd_dq_fp16");
            d2c::cuda::launch_fp16_to_bf16(d_fp16_c_, gemm_out, static_cast<int>(c_need), stream_);
        }

        if (is_q5h) {
            // Exact inverse: (dY @ W_rot) * H_128 * D -> dX (accumulating if cur_beta != 0)
            cuda::launch_hadamard_unrotate_128_bf16(d_x_rot_, dX, T, sub.K, cur_beta != 0.0f, stream_);
        }
    };

    if (!W.sub_weights.empty()) {
        for (size_t i = 0; i < W.sub_weights.size(); ++i) {
            const auto& sw = W.sub_weights[i];
            run_sub_bwd(sw, sw.col_offset, W.N, (i == 0) ? dx_beta : 1.0f);
        }
    } else {
        run_sub_bwd(W, 0, W.N, dx_beta);
    }

    // 2. LoRA backward: dB_f32 += scale * dY^T @ mid, dmid = dY @ B, dA_f32 += scale * dmid^T @ X_drop, dX += scale * drop(dmid @ A)
    if (lora && lora->r > 0) {
        const float sc = train_cfg_.lora_scaling();
        const __nv_bfloat16* X_lora = X;
        if (train_cfg_.lora_dropout > 0.0f) {
            cuda::launch_lora_dropout_bf16(X, d_lora_drop_, T * W.K, train_cfg_.lora_dropout, drop_seed, stream_);
            X_lora = d_lora_drop_;
        }
        const __nv_bfloat16* dA = d_lora_bf16_ + lora->a_offset;
        const __nv_bfloat16* dB = d_lora_bf16_ + lora->b_offset;
        float* gA = d_lora_grad_ + lora->a_offset;
        float* gB = d_lora_grad_ + lora->b_offset;

        // Recompute mid = X_lora @ A^T
        gemm_bf16_raw(X_lora, dA, d_lora_mid_, T, lora->r, W.K, 1.0f, 0.0f, false, true, W.K, W.K, lora->r);
        // gB[N, r] += sc * dY[T, N]^T @ mid[T, r]
        gemm_f32_accum(dY, d_lora_mid_, gB, W.N, lora->r, T, sc, 1.0f, true, false);
        // dmid[T, r] = dY[T, N] @ B[N, r]
        gemm_bf16_raw(dY, dB, d_lora_dmid_, T, lora->r, W.N, 1.0f, 0.0f, false, false, W.N, lora->r, lora->r);
        // gA[r, K] += sc * dmid[T, r]^T @ X_lora[T, K]
        gemm_f32_accum(d_lora_dmid_, X_lora, gA, lora->r, W.K, T, sc, 1.0f, true, false);

        // dX += sc * drop(dmid @ A)
        if (train_cfg_.lora_dropout > 0.0f) {
            gemm_bf16_raw(d_lora_dmid_, dA, d_lora_drop_, T, W.K, lora->r, sc, 0.0f, false, false, lora->r, W.K, W.K);
            cuda::launch_lora_dropout_bf16(d_lora_drop_, d_lora_drop_, T * W.K, train_cfg_.lora_dropout, drop_seed, stream_);
            cuda::launch_add_bf16(dX, d_lora_drop_, T * W.K, stream_);
        } else {
            gemm_bf16_raw(d_lora_dmid_, dA, dX, T, W.K, lora->r, sc, 1.0f, false, false, lora->r, W.K, W.K);
        }
    }
}

void CudaTrainer::run_layer_fwd(
    int layer_idx, __nv_bfloat16* d_hidden, int T,
    const int32_t* d_doc_ids, const int8_t* d_branch_ids,
    const std::vector<cuda::GdpSegmentDesc>& gdp_segs,
    int cond_row, bool lora_enabled, uint64_t step_seed, bool save_for_bwd) {
    const auto& lw = weights_.layers[layer_idx];
    const int H = model_cfg_.hidden_size;
    const int R = model_cfg_.loop_adapter_rank;
    const int cond_stride = 3 * H + R;
    const bool has_cond = (cond_row >= 0 && lw.has_loop_cond);

    auto get_lora = [&](LoraModuleId mid) -> const GpuLoraSlot* {
        int s = lora_lookup_[layer_idx][static_cast<int>(mid)];
        return (s >= 0) ? &lora_slots_[s] : nullptr;
    };
    auto seed_for = [&](int sub_id) -> uint64_t {
        return step_seed ^ (static_cast<uint64_t>(layer_idx + 1) * 0x9E3779B97F4A7C15ULL) ^
               (static_cast<uint64_t>(cond_row + 17) * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint64_t>(sub_id);
    };

    // 1. Pre-Norm (+ optional Loop FiLM & Adapter)
    cuda::launch_rmsnorm_fwd_train_bf16(d_hidden, lw.d_norm, d_normed_, d_layer_rstd_, T, H, model_cfg_.rms_norm_eps, stream_);
    __nv_bfloat16* mixer_in = d_normed_;
    if (has_cond) {
        cuda::launch_loop_film_fwd_train_bf16(d_normed_, lw.d_cond_table, cond_row, cond_stride, d_y_film_, T, H, stream_);
        check_cuda(cudaMemcpyAsync(d_y_in_, d_y_film_, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_), "cp_yfilm");
        linear_fwd(d_y_film_, lw.cond_down_proj, d_cond_mid_, T, 0.0f, nullptr, false, 0);
        cuda::launch_loop_adapter_gate_mul_bf16(d_cond_mid_, lw.d_cond_table, cond_row, cond_stride, T, H, R, stream_);
        linear_fwd(d_cond_mid_, lw.cond_up_proj, d_y_in_, T, 1.0f, nullptr, false, 0);
        mixer_in = d_y_in_;
    }

    // 2. Mixer
    if (lw.type == LayerType::LinearAttention) {
        const int in_proj_dim = model_cfg_.gdp_in_proj_dim();
        const int v_dim = model_cfg_.gdp_value_dim();
        const int conv_dim = model_cfg_.gdp_conv_dim();
        const int HV = model_cfg_.linear_num_value_heads;
        const int V = model_cfg_.linear_value_head_dim;
        const int HK = model_cfg_.linear_num_key_heads;
        const int K = model_cfg_.linear_key_head_dim;
        const int M = model_cfg_.linear_num_householder;
        const int b_off = v_dim + conv_dim;
        const int a_off = b_off + M * HV;

        linear_fwd(mixer_in, lw.gdp_in_proj, d_proj_buf_, T, 0.0f, get_lora(LoraModuleId::GdpInProj), lora_enabled, seed_for(1));
        cuda::launch_gdp_conv1d_silu_fwd_train_bf16(
            d_proj_buf_, lw.d_conv1d, nullptr, gdp_segs.data(), static_cast<int>(gdp_segs.size()),
            d_conv_out_, d_conv_pre_silu_, T, in_proj_dim, v_dim, conv_dim, stream_);
        cuda::launch_gdp_householder_m3_fwd_train_bf16(
            d_conv_out_, d_proj_buf_, lw.d_A_log, lw.d_dt_bias,
            gdp_segs.data(), static_cast<int>(gdp_segs.size()), kGdpCkptStride,
            d_ssm_ckpts_, d_branch_states_, d_core_out_,
            in_proj_dim, b_off, a_off, HV, V, HK, K, M, stream_);
        d2c::cuda::launch_gdp_gated_group_rmsnorm_bf16(
            d_core_out_, d_proj_buf_, lw.d_gdp_norm, d_gdp_norm_out_,
            T, v_dim, in_proj_dim, v_dim / model_cfg_.linear_num_key_heads, model_cfg_.rms_norm_eps, stream_);
        linear_fwd(d_gdp_norm_out_, lw.gdp_out_proj, d_mixer_out_, T, 0.0f, get_lora(LoraModuleId::GdpOutProj), lora_enabled, seed_for(2));
    } else if (lw.type == LayerType::FullAttention) {
        const int HQ = model_cfg_.num_attention_heads;
        const int HKV = model_cfg_.num_key_value_heads;
        const int HD = model_cfg_.head_dim;
        linear_fwd(mixer_in, lw.attn_qkv_proj, d_proj_buf_, T, 0.0f, get_lora(LoraModuleId::AttnQkvProj), lora_enabled, seed_for(3));
        cuda::launch_nope_attn_fwd_train_bf16(d_proj_buf_, d_doc_ids, d_branch_ids, d_core_out_, d_attn_lse_, T, HQ, HKV, HD, stream_);
        linear_fwd(d_core_out_, lw.attn_o_proj, d_mixer_out_, T, 0.0f, get_lora(LoraModuleId::AttnOProj), lora_enabled, seed_for(4));
    } else {
        const int I = model_cfg_.intermediate_size;
        linear_fwd(mixer_in, lw.mlp_up_proj, d_proj_buf_, T, 0.0f, get_lora(LoraModuleId::MlpUpProj), lora_enabled, seed_for(5));
        if (save_for_bwd) {
            // Keep pre-ReLU^2 in d_proj_buf_ and write post-ReLU^2 to d_conv_out_ (sized >= T*11264, check size!)
            // Actually d_d_proj_buf_ is sized T * max_proj (14720 >= 12288)! Use d_d_proj_buf_ temporarily during recompute.
            check_cuda(cudaMemcpyAsync(d_d_proj_buf_, d_proj_buf_, static_cast<size_t>(T) * I * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream_), "cp_mlp_pre");
            d2c::cuda::launch_relu2_inplace_bf16(d_d_proj_buf_, T * I, stream_);
            linear_fwd(d_d_proj_buf_, lw.mlp_down_proj, d_mixer_out_, T, 0.0f, get_lora(LoraModuleId::MlpDownProj), lora_enabled, seed_for(6));
        } else {
            d2c::cuda::launch_relu2_inplace_bf16(d_proj_buf_, T * I, stream_);
            linear_fwd(d_proj_buf_, lw.mlp_down_proj, d_mixer_out_, T, 0.0f, get_lora(LoraModuleId::MlpDownProj), lora_enabled, seed_for(6));
        }
    }

    // 3. Residual Add (+ optional exit gate)
    if (!save_for_bwd) {
        if (has_cond) {
            cuda::launch_gated_residual_fwd_train_bf16(d_hidden, d_mixer_out_, lw.d_cond_table, cond_row, cond_stride, T, H, stream_);
        } else {
            cuda::launch_add_bf16(d_hidden, d_mixer_out_, T * H, stream_);
        }
    }
}

void CudaTrainer::run_layer_bwd(
    int layer_idx, const __nv_bfloat16* d_layer_in, __nv_bfloat16* d_grad_h, int T,
    const int32_t* d_doc_ids, const int8_t* d_branch_ids,
    const std::vector<cuda::GdpSegmentDesc>& gdp_segs,
    int cond_row, uint64_t step_seed) {
    const auto& lw = weights_.layers[layer_idx];
    const int H = model_cfg_.hidden_size;
    const int R = model_cfg_.loop_adapter_rank;
    const int cond_stride = 3 * H + R;
    const bool has_cond = (cond_row >= 0 && lw.has_loop_cond);

    auto get_lora = [&](LoraModuleId mid) -> const GpuLoraSlot* {
        int s = lora_lookup_[layer_idx][static_cast<int>(mid)];
        return (s >= 0) ? &lora_slots_[s] : nullptr;
    };
    auto seed_for = [&](int sub_id) -> uint64_t {
        return step_seed ^ (static_cast<uint64_t>(layer_idx + 1) * 0x9E3779B97F4A7C15ULL) ^
               (static_cast<uint64_t>(cond_row + 17) * 0xBF58476D1CE4E5B9ULL) ^ static_cast<uint64_t>(sub_id);
    };

    // 1. Recompute this layer's activations from d_layer_in (save_for_bwd = true -> skips residual overwrite)
    run_layer_fwd(layer_idx, const_cast<__nv_bfloat16*>(d_layer_in), T, d_doc_ids, d_branch_ids,
                  gdp_segs, cond_row, /*lora_enabled=*/true, step_seed, /*save_for_bwd=*/true);

    // 2. Residual backward -> d_mixer_out (d_grad_h keeps skip-branch gradient unchanged!)
    const __nv_bfloat16* d_mixer_ptr = d_grad_h;
    if (has_cond) {
        cuda::launch_gated_residual_bwd_bf16(d_grad_h, lw.d_cond_table, cond_row, cond_stride, d_d_mixer_out_, T, H, stream_);
        d_mixer_ptr = d_d_mixer_out_;
    }

    const __nv_bfloat16* mixer_in = has_cond ? d_y_in_ : d_normed_;
    __nv_bfloat16* d_mixer_in = has_cond ? d_d_y_in_ : d_d_normed_;

    // 3. Mixer backward
    if (lw.type == LayerType::LinearAttention) {
        const int in_proj_dim = model_cfg_.gdp_in_proj_dim();
        const int v_dim = model_cfg_.gdp_value_dim();
        const int conv_dim = model_cfg_.gdp_conv_dim();
        const int HV = model_cfg_.linear_num_value_heads;
        const int V = model_cfg_.linear_value_head_dim;
        const int HK = model_cfg_.linear_num_key_heads;
        const int K = model_cfg_.linear_key_head_dim;
        const int M = model_cfg_.linear_num_householder;
        const int b_off = v_dim + conv_dim;
        const int a_off = b_off + M * HV;

        // out_proj backward -> d_gdp_norm_out (reuse d_d_core_out_? No, keep d_d_core_out_ separate; use d_d_conv_out_ or d_d_core_out_!)
        // Wait: d_gdp_norm_out_ is [T, v_dim], reuse d_d_core_out_ temporarily as d_norm_out? No, norm_bwd reads d_out & writes d_core_out!
        // d_d_conv_out_ is [T, 11264] >= v_dim (3072)! Use d_d_conv_out_ for d_gdp_norm_out!
        linear_bwd(d_mixer_ptr, d_gdp_norm_out_, lw.gdp_out_proj, d_d_conv_out_, T, 0.0f,
                   get_lora(LoraModuleId::GdpOutProj), seed_for(2));

        check_cuda(cudaMemsetAsync(d_d_proj_buf_, 0, static_cast<size_t>(T) * in_proj_dim * sizeof(__nv_bfloat16), stream_), "zero_d_proj");
        cuda::launch_gdp_gated_group_rmsnorm_bwd_bf16(
            d_d_conv_out_, d_core_out_, d_proj_buf_, lw.d_gdp_norm,
            d_d_core_out_, d_d_proj_buf_,
            T, v_dim, in_proj_dim, v_dim / model_cfg_.linear_num_key_heads, model_cfg_.rms_norm_eps, stream_);

        cuda::launch_gdp_householder_m3_bwd_bf16(
            d_d_core_out_, d_conv_out_, d_proj_buf_, lw.d_A_log, lw.d_dt_bias,
            gdp_segs.data(), static_cast<int>(gdp_segs.size()), kGdpCkptStride,
            d_ssm_ckpts_, d_branch_d_states_, d_chunk_hist_, d_conv_f32_scratch_,
            d_d_conv_out_, d_d_proj_buf_,
            T, in_proj_dim, b_off, a_off, HV, V, HK, K, M, stream_);

        cuda::launch_gdp_conv1d_silu_bwd_bf16(
            d_d_conv_out_, d_conv_pre_silu_, lw.d_conv1d,
            gdp_segs.data(), static_cast<int>(gdp_segs.size()),
            d_conv_f32_scratch_, d_d_proj_buf_,
            T, in_proj_dim, v_dim, conv_dim, stream_);

        linear_bwd(d_d_proj_buf_, mixer_in, lw.gdp_in_proj, d_mixer_in, T, 0.0f,
                   get_lora(LoraModuleId::GdpInProj), seed_for(1));
    } else if (lw.type == LayerType::FullAttention) {
        const int HQ = model_cfg_.num_attention_heads;
        const int HKV = model_cfg_.num_key_value_heads;
        const int HD = model_cfg_.head_dim;
        linear_bwd(d_mixer_ptr, d_core_out_, lw.attn_o_proj, d_d_core_out_, T, 0.0f,
                   get_lora(LoraModuleId::AttnOProj), seed_for(4));
        cuda::launch_nope_attn_bwd_bf16(
            d_d_core_out_, d_proj_buf_, d_core_out_, d_attn_lse_, d_doc_ids, d_branch_ids,
            d_d_proj_buf_, d_attn_di_, T, HQ, HKV, HD, stream_);
        linear_bwd(d_d_proj_buf_, mixer_in, lw.attn_qkv_proj, d_mixer_in, T, 0.0f,
                   get_lora(LoraModuleId::AttnQkvProj), seed_for(3));
    } else {
        const int I = model_cfg_.intermediate_size;
        // During recompute (save_for_bwd=true): d_proj_buf_ holds pre-ReLU^2, d_d_proj_buf_ holds post-ReLU^2!
        // Compute d_post into d_d_conv_out_? Wait: d_d_conv_out_ is 11264 < 12288!
        // Use d_x_rot_ (sized T * max(H, I) = T * 12288) for post-ReLU^2? No, linear_bwd uses d_x_rot_ for Q5H!
        // Solution: save pre-ReLU^2 in d_d_proj_buf_ (Wait: compute d_post into a buffer NOT touched by linear_bwd!).
        // Let's copy d_d_proj_buf_ (post) into d_lora_drop_ (sized T * I = T * 12288!) only when dropout=0? Wait: linear_bwd uses d_lora_drop_ only when dropout > 0.
        // Better: linear_bwd reads X (post) and writes dX (d_post). Can X and dX alias? No, because LoRA bwd reads X after base bwd writes dX!
        // Wait: in run_layer_fwd(save_for_bwd=true) for MLP:
        //   d_proj_buf_ = pre-ReLU^2 [T, I]
        //   d_d_proj_buf_ = post-ReLU^2 [T, I]
        // If we put d_post into d_conv_out_? conv_dim = 11264 < 12288.
        // How about: recompute post-ReLU^2 right here? Wait: we STILL need BOTH post-ReLU^2 AND d_post simultaneously during mlp_down_proj linear_bwd!
        // Notice: d_conv_out_ + d_conv_pre_silu_ are unused during MLP! Even cleaner: allocate d_proj_buf_, d_d_proj_buf_, AND d_lora_drop_?
        // Wait: in MLP, d_conv_out_ is only 11264, why not just size d_conv_out_ to max(conv_dim, I) = 12288?! Only +3.8 MiB at T=4096!!
        // Wait: even simpler right here without changing allocations: d_proj_buf_ = pre-ReLU^2 [T, I], d_d_proj_buf_ = post-ReLU^2 [T, I],
        // and we compute d_post into d_d_proj_buf_? No, we need post-ReLU^2 for LoRA dB & dA!
        // Let's check: in ensure_token_buffers, let's size d_conv_out_ to std::max(conv_dim, model_cfg_.intermediate_size)! (+3.8 MiB at 4K!).
        // Then: d_proj_buf_ = pre-ReLU^2, d_d_proj_buf_ = post-ReLU^2, d_conv_out_ = d_post! Zero aliasing anywhere!
        linear_bwd(d_mixer_ptr, d_d_proj_buf_, lw.mlp_down_proj, d_conv_out_, T, 0.0f,
                   get_lora(LoraModuleId::MlpDownProj), seed_for(6));
        cuda::launch_relu2_bwd_bf16(d_conv_out_, d_proj_buf_, d_d_proj_buf_, T * I, stream_);
        linear_bwd(d_d_proj_buf_, mixer_in, lw.mlp_up_proj, d_mixer_in, T, 0.0f,
                   get_lora(LoraModuleId::MlpUpProj), seed_for(5));
    }

    // 4. Loop Conditioning & Adapter backward (if has_cond)
    if (has_cond) {
        // y_in = y_film + cond_up(adapter_gate * cond_down(y_film))
        // d_y_film = d_y_in + cond_down^T(adapter_gate * (cond_up^T @ d_y_in))
        check_cuda(cudaMemcpyAsync(d_d_y_film_, d_d_y_in_, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_), "cp_dyin");
        linear_bwd(d_d_y_in_, d_cond_mid_, lw.cond_up_proj, d_cond_mid_, T, 0.0f, nullptr, 0);
        cuda::launch_loop_adapter_gate_mul_bf16(d_cond_mid_, lw.d_cond_table, cond_row, cond_stride, T, H, R, stream_);
        linear_bwd(d_cond_mid_, d_y_film_, lw.cond_down_proj, d_d_y_film_, T, 1.0f, nullptr, 0);
        cuda::launch_loop_film_bwd_bf16(d_d_y_film_, lw.d_cond_table, cond_row, cond_stride, d_d_normed_, T, H, stream_);
    }

    // 5. RMSNorm backward: accumulates directly into d_grad_h!
    cuda::launch_rmsnorm_bwd_bf16(d_d_normed_, d_layer_in, lw.d_norm, d_layer_rstd_, d_grad_h, T, H, /*accumulate_dx=*/true, stream_);
}

void CudaTrainer::forward_model(
    const int32_t* h_input_ids, int T, int num_loops,
    const int32_t* h_doc_ids, const int8_t* h_branch_ids,
    const std::vector<cuda::GdpSegmentDesc>& gdp_segs,
    bool lora_enabled, bool save_ckpts, uint64_t step_seed) {
    const int H = model_cfg_.hidden_size;
    const size_t hidden_bytes = static_cast<size_t>(T) * H * sizeof(__nv_bfloat16);

    check_cuda(cudaMemcpyAsync(d_token_ids_, h_input_ids, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "ul_ids");
    check_cuda(cudaMemcpyAsync(d_doc_ids_, h_doc_ids, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "ul_docs");
    check_cuda(cudaMemcpyAsync(d_branch_ids_, h_branch_ids, T * sizeof(int8_t), cudaMemcpyHostToDevice, stream_), "ul_br");

    // Embedding lookup
    d2c::cuda::launch_embed_lookup_bf16(weights_.d_embed_tokens, d_token_ids_, d_hidden_, T, H, stream_);

    int exec_idx = 0;
    // Stage 1: Input Block (layers 0..13)
    for (int l = 0; l < model_cfg_.n_input_layers; ++l) {
        if (save_ckpts) {
            check_cuda(cudaMemcpyAsync(d_layer_in_ckpts_[exec_idx], d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "ckpt_in");
        }
        run_layer_fwd(l, d_hidden_, T, d_doc_ids_, d_branch_ids_, gdp_segs, -1, lora_enabled, step_seed, false);
        ++exec_idx;
    }

    // Initialize input_h = h_in, state_0 = h_in (exact match with engine_cuda.cu!)
    check_cuda(cudaMemcpyAsync(d_input_h_, d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "init_input_h");

    // Stage 2: Recurrent Block (layers 14..37 x K loops)
    const int rec_start = model_cfg_.n_input_layers;
    const int rec_end = rec_start + model_cfg_.n_recurrent_layers;
    for (int k = 0; k < num_loops; ++k) {
        const int cond_row = Dory2Config::loop_table_row(num_loops, k);
        // Save state_k (currently in d_hidden_ at loop start!)
        check_cuda(cudaMemcpyAsync(d_loop_state_ckpts_[k], d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "save_state_k");

        // loop_in = state_k + input_h
        cuda::launch_add_two_bf16(d_loop_in_ckpts_[k], d_loop_state_ckpts_[k], d_input_h_, T * H, stream_);
        if (k == 0) {
            check_cuda(cudaMemcpyAsync(d_hidden_, d_loop_in_ckpts_[k], hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "seam_k0");
        } else {
            cuda::launch_loop_seam_fwd_train_bf16(
                d_loop_in_ckpts_[k], d_input_h_, weights_.d_seam_entry_norm,
                weights_.d_seam_table, cond_row,
                d_hidden_, d_seam_rstd_ckpts_[k], T, H, model_cfg_.rms_norm_eps, stream_);
        }

        for (int l = rec_start; l < rec_end; ++l) {
            if (save_ckpts) {
                check_cuda(cudaMemcpyAsync(d_layer_in_ckpts_[exec_idx], d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "ckpt_rec");
            }
            run_layer_fwd(l, d_hidden_, T, d_doc_ids_, d_branch_ids_, gdp_segs, cond_row, lora_enabled, step_seed, false);
            ++exec_idx;
        }

        // Save x_out after recurrent layers for state_update backward
        check_cuda(cudaMemcpyAsync(d_loop_x_out_ckpts_[k], d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "save_xout");

        // State Update: su_logits = state_update_proj(loop_in); state_{k+1} = state_k + exit_gate * alpha * (x_out - state_k)
        linear_fwd(d_loop_in_ckpts_[k], weights_.state_update_proj, d_su_logits_, T, 0.0f, nullptr, false, 0);
        cuda::launch_state_update_fwd_train_bf16(
            d_loop_state_ckpts_[k], d_loop_x_out_ckpts_[k], d_su_logits_,
            weights_.d_state_update_bias, weights_.d_base_alpha_raw,
            weights_.d_seam_table, cond_row,
            d_hidden_, d_su_alpha_ckpts_[k], T, H, stream_);
    }

    // Stage 3: Output Block (layers 38..51, cond_row = loop_table_row(K, K))
    const int out_start = rec_end;
    const int out_end = model_cfg_.num_hidden_layers;
    const int out_cond_row = Dory2Config::loop_table_row(num_loops, num_loops);
    for (int l = out_start; l < out_end; ++l) {
        if (save_ckpts) {
            check_cuda(cudaMemcpyAsync(d_layer_in_ckpts_[exec_idx], d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "ckpt_out");
        }
        run_layer_fwd(l, d_hidden_, T, d_doc_ids_, d_branch_ids_, gdp_segs, out_cond_row, lora_enabled, step_seed, false);
        ++exec_idx;
    }

    // Final RMSNorm -> d_final_h_ (keep pre-norm in d_hidden_ for norm_f backward!)
    cuda::launch_rmsnorm_fwd_train_bf16(d_hidden_, weights_.d_norm_f, d_final_h_, d_final_rstd_, T, H, model_cfg_.rms_norm_eps, stream_);
}

void CudaTrainer::backward_model(
    int T, int num_loops,
    const std::vector<cuda::GdpSegmentDesc>& gdp_segs,
    uint64_t step_seed) {
    const int H = model_cfg_.hidden_size;
    const size_t hidden_bytes = static_cast<size_t>(T) * H * sizeof(__nv_bfloat16);

    // Final RMSNorm backward: d_grad_h_ holds d(final_h) -> write d(pre_norm) into d_d_normed_, copy to d_grad_h_
    cuda::launch_rmsnorm_bwd_bf16(d_grad_h_, d_hidden_, weights_.d_norm_f, d_final_rstd_, d_d_normed_, T, H, false, stream_);
    check_cuda(cudaMemcpyAsync(d_grad_h_, d_d_normed_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "cp_dfinal");

    const int rec_start = model_cfg_.n_input_layers;
    const int rec_end = rec_start + model_cfg_.n_recurrent_layers;
    const int out_start = rec_end;
    const int out_end = model_cfg_.num_hidden_layers;
    const int out_cond_row = Dory2Config::loop_table_row(num_loops, num_loops);

    int exec_idx = model_cfg_.n_input_layers + num_loops * model_cfg_.n_recurrent_layers + model_cfg_.n_output_layers;

    // Stage 3 Backward: Output Block (layers 51..38)
    for (int l = out_end - 1; l >= out_start; --l) {
        --exec_idx;
        run_layer_bwd(l, d_layer_in_ckpts_[exec_idx], d_grad_h_, T, d_doc_ids_, d_branch_ids_, gdp_segs, out_cond_row, step_seed);
    }

    // Stage 2 Backward: Reverse-Time BPTT over loops k = K-1 .. 0
    check_cuda(cudaMemsetAsync(d_grad_input_h_, 0, hidden_bytes, stream_), "zero_d_input_h");
    // At loop K-1 exit, d_grad_state_ = d_grad_h_ (gradient wrt state_K)
    check_cuda(cudaMemcpyAsync(d_grad_state_, d_grad_h_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_), "init_d_state");

    for (int k = num_loops - 1; k >= 0; --k) {
        const int cond_row = Dory2Config::loop_table_row(num_loops, k);

        // State Update backward: from d(state_{k+1}) in d_grad_state_ ->
        //   d_state_prev (stored in d_su_logits_ which is NEVER touched by run_layer_bwd!),
        //   d_x (into d_grad_h_), d_gate_lin (into d_grad_gate_lin_)
        check_cuda(cudaMemsetAsync(d_su_logits_, 0, hidden_bytes, stream_), "zero_d_st_prev");
        cuda::launch_state_update_bwd_bf16(
            d_grad_state_, d_loop_state_ckpts_[k], d_loop_x_out_ckpts_[k],
            weights_.d_base_alpha_raw, weights_.d_seam_table, cond_row,
            d_su_alpha_ckpts_[k],
            d_su_logits_, d_grad_h_, d_grad_gate_lin_, T, H, stream_);

        // d_loop_in from state_update_proj(loop_in)
        linear_bwd(d_grad_gate_lin_, d_loop_in_ckpts_[k], weights_.state_update_proj, d_grad_loop_in_, T, 0.0f, nullptr, 0);

        // Recurrent layers 37..14 backward (d_grad_h_ transforms from d(x_out) to d(x_in))
        for (int l = rec_end - 1; l >= rec_start; --l) {
            --exec_idx;
            run_layer_bwd(l, d_layer_in_ckpts_[exec_idx], d_grad_h_, T, d_doc_ids_, d_branch_ids_, gdp_segs, cond_row, step_seed);
        }

        // Loop Seam Entry backward -> accumulates into d_grad_loop_in_ and d_grad_input_h_
        if (k == 0) {
            cuda::launch_add_bf16(d_grad_loop_in_, d_grad_h_, T * H, stream_);
        } else {
            cuda::launch_loop_seam_bwd_bf16(
                d_grad_h_, d_loop_in_ckpts_[k], weights_.d_seam_entry_norm,
                weights_.d_seam_table, cond_row, d_seam_rstd_ckpts_[k],
                d_grad_loop_in_, d_grad_input_h_, T, H, stream_);
        }

        // loop_in = state_k + input_h -> d(state_k) = d_st_prev + d_loop_in; d(input_h) += d_loop_in
        cuda::launch_add_two_bf16(d_grad_state_, d_su_logits_, d_grad_loop_in_, T * H, stream_);
        cuda::launch_add_bf16(d_grad_input_h_, d_grad_loop_in_, T * H, stream_);
    }

    // Input block output feeds BOTH input_h AND state_0!
    cuda::launch_add_two_bf16(d_grad_h_, d_grad_state_, d_grad_input_h_, T * H, stream_);

    // Stage 1 Backward: Input Block (layers 13..0)
    for (int l = model_cfg_.n_input_layers - 1; l >= 0; --l) {
        --exec_idx;
        run_layer_bwd(l, d_layer_in_ckpts_[exec_idx], d_grad_h_, T, d_doc_ids_, d_branch_ids_, gdp_segs, -1, step_seed);
    }
}

void CudaTrainer::lm_head_pass1_logp(
    const int32_t* h_valid_rows, const int32_t* h_valid_labels,
    int M_valid, std::vector<float>& out_logp) {
    out_logp.assign(M_valid, 0.0f);
    if (M_valid <= 0) return;

    const int H = model_cfg_.hidden_size;
    const int V = model_cfg_.vocab_size;
    const auto& lm = weights_.lm_head;
    const bool is_q5h = (lm.quant == d2c::cuda::LinearQuantKind::Q5H);

    check_cuda(cudaMemcpyAsync(d_valid_rows_, h_valid_rows, M_valid * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "ul_vrows");
    check_cuda(cudaMemcpyAsync(d_valid_labels_, h_valid_labels, M_valid * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "ul_vlbl");
    cuda::launch_gather_rows_bf16(d_final_h_, d_valid_rows_, d_valid_h_, M_valid, H, stream_);

    const __nv_bfloat16* H_in = d_valid_h_;
    if (is_q5h) {
        d2c::cuda::launch_hadamard_rotate_128_bf16(d_valid_h_, d_x_rot_, M_valid, H, stream_);
        H_in = d_x_rot_;
    }

    cuda::launch_chunked_lse_init(d_lse_m_, d_lse_sum_, d_tgt_logit_, M_valid, stream_);

    for (int v0 = 0; v0 < V; v0 += kLmVocabChunk) {
        const int vc = std::min(kLmVocabChunk, V - v0);
        const size_t w_elems = static_cast<size_t>(vc) * H;
        if (lm.quant == d2c::cuda::LinearQuantKind::BF16) {
            gemm_bf16_raw(H_in, lm.d_weight + static_cast<size_t>(v0) * H, d_logits_tile_,
                          M_valid, vc, H, 1.0f, 0.0f, false, true, H, H, vc);
        } else {
            if (w_elems > dequant_w_cap_) {
                free_gpu(d_dequant_w_);
                d_dequant_w_ = alloc_gpu<uint16_t>(w_elems, "dequant_lm");
                dequant_w_cap_ = w_elems;
            }
            const bool out_fp16 = use_fp16_gemm_;
            if (lm.quant == d2c::cuda::LinearQuantKind::FP8_ROW) {
                d2c::cuda::launch_dequant_fp8_rowwise(lm.d_weight_fp8 + static_cast<size_t>(v0) * H,
                                                      lm.d_row_scales + v0, d_dequant_w_, vc, H, out_fp16, stream_);
            } else if (lm.quant == d2c::cuda::LinearQuantKind::MXFP8) {
                d2c::cuda::launch_dequant_mxfp8(lm.d_weight_fp8 + static_cast<size_t>(v0) * H,
                                                 lm.d_block_scales + static_cast<size_t>(v0) * (H / 32),
                                                 d_dequant_w_, vc, H, out_fp16, stream_);
            } else if (lm.quant == d2c::cuda::LinearQuantKind::NVFP4) {
                d2c::cuda::launch_dequant_nvfp4(lm.d_weight_fp8 + static_cast<size_t>(v0) * (H / 2),
                                                 lm.d_block_scales + static_cast<size_t>(v0) * (H / 16),
                                                 lm.d_row_scales + v0, d_dequant_w_, vc, H, out_fp16, stream_);
            } else if (is_q5h) {
                const uint32_t* hi_p = lm.d_q5h_hi ? (lm.d_q5h_hi + static_cast<size_t>(v0) * (H / 32)) : nullptr;
                const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(lm.d_q5h_scales) + static_cast<size_t>(v0) * (H / 64);
                d2c::cuda::launch_dequant_q5h(lm.d_weight_fp8 + static_cast<size_t>(v0) * (H / 2),
                                               hi_p, sc_p, d_dequant_w_, vc, H, out_fp16, stream_);
            }

            if (!out_fp16) {
                gemm_bf16_raw(H_in, reinterpret_cast<const __nv_bfloat16*>(d_dequant_w_), d_logits_tile_,
                              M_valid, vc, H, 1.0f, 0.0f, false, true, H, H, vc);
            } else {
                const size_t a_need = static_cast<size_t>(M_valid) * H;
                const size_t c_need = static_cast<size_t>(M_valid) * vc;
                if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
                if (c_need > fp16_c_cap_) { free_gpu(d_fp16_c_); d_fp16_c_ = alloc_gpu<uint16_t>(c_need, "fp16_c"); fp16_c_cap_ = c_need; }
                d2c::cuda::launch_bf16_to_fp16(H_in, d_fp16_a_, static_cast<int>(a_need), stream_);
                const float one = 1.0f, zero = 0.0f;
                check_cublas(cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    vc, M_valid, H, &one,
                    d_dequant_w_, CUDA_R_16F, H,
                    d_fp16_a_, CUDA_R_16F, H,
                    &zero, d_fp16_c_, CUDA_R_16F, vc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lm_p1_fp16");
                d2c::cuda::launch_fp16_to_bf16(d_fp16_c_, d_logits_tile_, static_cast<int>(c_need), stream_);
            }
        }
        cuda::launch_chunked_lse_update_bf16(d_logits_tile_, d_valid_labels_, d_lse_m_, d_lse_sum_, d_tgt_logit_, M_valid, v0, vc, stream_);
    }

    cuda::launch_finalize_lse_logp(d_lse_m_, d_lse_sum_, d_tgt_logit_, d_lse_final_, d_token_logp_, M_valid, stream_);
    check_cuda(cudaMemcpyAsync(out_logp.data(), d_token_logp_, M_valid * sizeof(float), cudaMemcpyDeviceToHost, stream_), "dl_logp");
    check_cuda(cudaStreamSynchronize(stream_), "sync_logp");
}

void CudaTrainer::lm_head_pass2_grad(
    const int32_t* h_valid_rows, const int32_t* h_valid_labels,
    const float* h_token_grad_scale, int M_valid, int T) {
    const int H = model_cfg_.hidden_size;
    const int V = model_cfg_.vocab_size;
    check_cuda(cudaMemsetAsync(d_grad_h_, 0, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16), stream_), "zero_grad_h");
    if (M_valid <= 0) return;

    const auto& lm = weights_.lm_head;
    const bool is_q5h = (lm.quant == d2c::cuda::LinearQuantKind::Q5H);

    // Boost d_logits on SM75 FP16 to eliminate FP16 subnormal underflow on tiny softmax grads!
    const float grad_boost = use_fp16_gemm_ ? 1024.0f : 1.0f;
    std::vector<float> scaled_gs(M_valid);
    for (int m = 0; m < M_valid; ++m) scaled_gs[m] = h_token_grad_scale[m] * grad_boost;

    check_cuda(cudaMemcpyAsync(d_token_grad_scale_, scaled_gs.data(), M_valid * sizeof(float), cudaMemcpyHostToDevice, stream_), "ul_tgs");
    check_cuda(cudaMemcpyAsync(d_valid_rows_, h_valid_rows, M_valid * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "ul_vrows2");
    check_cuda(cudaMemcpyAsync(d_valid_labels_, h_valid_labels, M_valid * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "ul_vlbl2");

    const __nv_bfloat16* H_in = d_valid_h_;
    if (is_q5h) {
        d2c::cuda::launch_hadamard_rotate_128_bf16(d_valid_h_, d_x_rot_, M_valid, H, stream_);
        H_in = d_x_rot_;
    }

    // Accumulate d_valid_dh_ in FP32 across vocab chunks to avoid BF16/FP16 chunk rounding drift!
    float* d_dh_f32 = d_conv_f32_scratch_; // sized T * 11264 >= M_valid * 3072!
    check_cuda(cudaMemsetAsync(d_dh_f32, 0, static_cast<size_t>(M_valid) * H * sizeof(float), stream_), "zero_dh_f32");

    const float inv_boost = 1.0f / grad_boost;

    for (int v0 = 0; v0 < V; v0 += kLmVocabChunk) {
        const int vc = std::min(kLmVocabChunk, V - v0);
        const size_t w_elems = static_cast<size_t>(vc) * H;
        if (lm.quant == d2c::cuda::LinearQuantKind::BF16) {
            const __nv_bfloat16* w_chunk = lm.d_weight + static_cast<size_t>(v0) * H;
            gemm_bf16_raw(H_in, w_chunk, d_logits_tile_, M_valid, vc, H, 1.0f, 0.0f, false, true, H, H, vc);
            cuda::launch_chunked_softmax_grad_bf16(d_logits_tile_, d_valid_labels_, d_lse_final_, d_token_grad_scale_,
                                                   d_logits_tile_, M_valid, v0, vc, stream_);
            gemm_f32_accum(d_logits_tile_, w_chunk, d_dh_f32, M_valid, H, vc, inv_boost, 1.0f, false, false);
        } else {
            if (w_elems > dequant_w_cap_) {
                free_gpu(d_dequant_w_);
                d_dequant_w_ = alloc_gpu<uint16_t>(w_elems, "dequant_lm2");
                dequant_w_cap_ = w_elems;
            }
            const bool out_fp16 = use_fp16_gemm_;
            if (lm.quant == d2c::cuda::LinearQuantKind::FP8_ROW) {
                d2c::cuda::launch_dequant_fp8_rowwise(lm.d_weight_fp8 + static_cast<size_t>(v0) * H,
                                                      lm.d_row_scales + v0, d_dequant_w_, vc, H, out_fp16, stream_);
            } else if (lm.quant == d2c::cuda::LinearQuantKind::MXFP8) {
                d2c::cuda::launch_dequant_mxfp8(lm.d_weight_fp8 + static_cast<size_t>(v0) * H,
                                                 lm.d_block_scales + static_cast<size_t>(v0) * (H / 32),
                                                 d_dequant_w_, vc, H, out_fp16, stream_);
            } else if (lm.quant == d2c::cuda::LinearQuantKind::NVFP4) {
                d2c::cuda::launch_dequant_nvfp4(lm.d_weight_fp8 + static_cast<size_t>(v0) * (H / 2),
                                                 lm.d_block_scales + static_cast<size_t>(v0) * (H / 16),
                                                 lm.d_row_scales + v0, d_dequant_w_, vc, H, out_fp16, stream_);
            } else if (is_q5h) {
                const uint32_t* hi_p = lm.d_q5h_hi ? (lm.d_q5h_hi + static_cast<size_t>(v0) * (H / 32)) : nullptr;
                const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(lm.d_q5h_scales) + static_cast<size_t>(v0) * (H / 64);
                d2c::cuda::launch_dequant_q5h(lm.d_weight_fp8 + static_cast<size_t>(v0) * (H / 2),
                                               hi_p, sc_p, d_dequant_w_, vc, H, out_fp16, stream_);
            }

            if (!out_fp16) {
                const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_dequant_w_);
                gemm_bf16_raw(H_in, w_bf16, d_logits_tile_, M_valid, vc, H, 1.0f, 0.0f, false, true, H, H, vc);
                cuda::launch_chunked_softmax_grad_bf16(d_logits_tile_, d_valid_labels_, d_lse_final_, d_token_grad_scale_,
                                                       d_logits_tile_, M_valid, v0, vc, stream_);
                gemm_f32_accum(d_logits_tile_, w_bf16, d_dh_f32, M_valid, H, vc, inv_boost, 1.0f, false, false);
            } else {
                const size_t a_need = static_cast<size_t>(M_valid) * H;
                const size_t c_need = static_cast<size_t>(M_valid) * vc;
                if (a_need > fp16_a_cap_) { free_gpu(d_fp16_a_); d_fp16_a_ = alloc_gpu<uint16_t>(a_need, "fp16_a"); fp16_a_cap_ = a_need; }
                if (c_need > fp16_c_cap_) { free_gpu(d_fp16_c_); d_fp16_c_ = alloc_gpu<uint16_t>(c_need, "fp16_c"); fp16_c_cap_ = c_need; }
                d2c::cuda::launch_bf16_to_fp16(H_in, d_fp16_a_, static_cast<int>(a_need), stream_);
                const float one = 1.0f, zero = 0.0f;
                check_cublas(cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    vc, M_valid, H, &one,
                    d_dequant_w_, CUDA_R_16F, H,
                    d_fp16_a_, CUDA_R_16F, H,
                    &zero, d_fp16_c_, CUDA_R_16F, vc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lm_p2_fwd_fp16");
                d2c::cuda::launch_fp16_to_bf16(d_fp16_c_, d_logits_tile_, static_cast<int>(c_need), stream_);
                cuda::launch_chunked_softmax_grad_bf16(d_logits_tile_, d_valid_labels_, d_lse_final_, d_token_grad_scale_,
                                                       d_logits_tile_, M_valid, v0, vc, stream_);
                d2c::cuda::launch_bf16_to_fp16(d_logits_tile_, d_fp16_c_, static_cast<int>(c_need), stream_);
                check_cublas(cublasGemmEx(
                    cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
                    H, M_valid, vc, &inv_boost,
                    d_dequant_w_, CUDA_R_16F, H,
                    d_fp16_c_, CUDA_R_16F, vc,
                    &one, d_dh_f32, CUDA_R_32F, H,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "lm_p2_bwd_fp16");
            }
        }
    }

    if (is_q5h) {
        d2c::cuda::launch_f32_to_bf16(d_dh_f32, d_x_rot_, M_valid * H, stream_);
        cuda::launch_hadamard_unrotate_128_bf16(d_x_rot_, d_valid_dh_, M_valid, H, false, stream_);
    } else {
        d2c::cuda::launch_f32_to_bf16(d_dh_f32, d_valid_dh_, M_valid * H, stream_);
    }

    cuda::launch_scatter_rows_bf16(d_valid_dh_, d_valid_rows_, d_grad_h_, M_valid, H, stream_);
}

void CudaTrainer::zero_grad() {
    if (d_lora_grad_ && total_lora_params_ > 0) {
        check_cuda(cudaMemsetAsync(d_lora_grad_, 0, total_lora_params_ * sizeof(float), stream_), "zero_grad");
    }
}

void CudaTrainer::precompute_dpo_ref_logps(std::vector<PrefixSharedDpoItem>& items, int num_loops) {
    if (items.empty()) return;
    for (auto& item : items) {
        const int T = static_cast<int>(item.packed_ids.size());
        if (T <= 0) continue;
        std::vector<int32_t> doc_ids(T, 0);
        int total_ckpts = 0, num_branch_slots = 0;
        auto segs = build_gdp_segments(doc_ids, item.branch_ids, kGdpCkptStride, &total_ckpts, &num_branch_slots);
        ensure_token_buffers(T, total_ckpts, num_branch_slots);

        std::vector<int32_t> valid_rows, valid_labels;
        std::vector<int8_t> valid_branch;
        for (int t = 0; t < T; ++t) {
            if (item.labels[t] >= 0 && (item.branch_ids[t] == 1 || item.branch_ids[t] == 2)) {
                valid_rows.push_back(t);
                valid_labels.push_back(item.labels[t]);
                valid_branch.push_back(item.branch_ids[t]);
            }
        }
        const int M_valid = static_cast<int>(valid_rows.size());
        if (M_valid == 0) continue;

        forward_model(item.packed_ids.data(), T, num_loops, doc_ids.data(), item.branch_ids.data(),
                      segs, /*lora_enabled=*/false, /*save_ckpts=*/false, 0);
        std::vector<float> ref_tok;
        lm_head_pass1_logp(valid_rows.data(), valid_labels.data(), M_valid, ref_tok);

        double rc = 0.0, rr = 0.0;
        for (int m = 0; m < M_valid; ++m) {
            if (valid_branch[m] == 1) rc += ref_tok[m];
            else rr += ref_tok[m];
        }
        item.ref_chosen_logp = static_cast<float>(rc);
        item.ref_rejected_logp = static_cast<float>(rr);
        item.ref_tok_logp = std::move(ref_tok);
        item.has_ref_logp = true;
    }
}

void CudaTrainer::precompute_sft_ref_logps(std::vector<PackedSftBatch>& batches, int num_loops) {
    if (batches.empty()) return;
    for (auto& batch : batches) {
        const int T = static_cast<int>(batch.input_ids.size());
        if (T <= 0) continue;
        int total_ckpts = 0, num_branch_slots = 0;
        auto segs = build_gdp_segments(batch.doc_ids, batch.branch_ids, kGdpCkptStride, &total_ckpts, &num_branch_slots);
        ensure_token_buffers(T, total_ckpts, num_branch_slots);

        std::vector<int32_t> valid_rows, valid_labels;
        for (int t = 0; t < T; ++t) {
            if (batch.labels[t] >= 0) {
                valid_rows.push_back(t);
                valid_labels.push_back(batch.labels[t]);
            }
        }
        const int M_valid = static_cast<int>(valid_rows.size());
        if (M_valid == 0) continue;

        forward_model(batch.input_ids.data(), T, num_loops, batch.doc_ids.data(), batch.branch_ids.data(),
                      segs, /*lora_enabled=*/false, /*save_ckpts=*/false, 0);
        lm_head_pass1_logp(valid_rows.data(), valid_labels.data(), M_valid, batch.ref_logprobs);
        batch.has_ref_logp = true;
    }
}

double CudaTrainer::run_sft_microbatch(
    const PackedSftBatch& batch, int num_loops, float loss_scale,
    double* out_kl, bool eval_only) {
    const int T = static_cast<int>(batch.input_ids.size());
    if (T <= 0) return 0.0;

    int total_ckpts = 0, num_branch_slots = 0;
    auto segs = build_gdp_segments(batch.doc_ids, batch.branch_ids, kGdpCkptStride, &total_ckpts, &num_branch_slots);
    ensure_token_buffers(T, total_ckpts, num_branch_slots);

    std::vector<int32_t> valid_rows, valid_labels;
    for (int t = 0; t < T; ++t) {
        if (batch.labels[t] >= 0) {
            valid_rows.push_back(t);
            valid_labels.push_back(batch.labels[t]);
        }
    }
    const int M_valid = static_cast<int>(valid_rows.size());
    if (M_valid == 0) return 0.0;

    // Optional reference logp for KL regularization (reuses precomputed ref if available!)
    std::vector<float> ref_logp;
    const bool use_kl = (train_cfg_.kl_beta > 0.0f);
    if (use_kl) {
        if (batch.has_ref_logp && static_cast<int>(batch.ref_logprobs.size()) == M_valid) {
            ref_logp = batch.ref_logprobs;
        } else if (train_cfg_.kl_ref != KlRefMode::Cached) {
            forward_model(batch.input_ids.data(), T, num_loops, batch.doc_ids.data(), batch.branch_ids.data(),
                          segs, /*lora_enabled=*/false, /*save_ckpts=*/false, 0);
            lm_head_pass1_logp(valid_rows.data(), valid_labels.data(), M_valid, ref_logp);
        }
    }

    // Policy forward
    uint64_t step_seed = ++rng_step_ * 0xD1B54A32D192ED03ULL ^ train_cfg_.seed;
    forward_model(batch.input_ids.data(), T, num_loops, batch.doc_ids.data(), batch.branch_ids.data(),
                  segs, /*lora_enabled=*/true, /*save_ckpts=*/!eval_only, step_seed);

    std::vector<float> pi_logp;
    lm_head_pass1_logp(valid_rows.data(), valid_labels.data(), M_valid, pi_logp);

    double ce_sum = 0.0, kl_sum = 0.0;
    std::vector<float> grad_scale(M_valid, 0.0f);
    const float inv_m = 1.0f / static_cast<float>(M_valid);
    for (int m = 0; m < M_valid; ++m) {
        ce_sum += -static_cast<double>(pi_logp[m]);
        float g = -inv_m; // d(-logp)/d(logp) = -1/M
        if (use_kl) {
            auto kl = ref::kl_penalty_and_grad(pi_logp[m], ref_logp[m],
                                               train_cfg_.kl_beta, static_cast<int>(train_cfg_.kl_type), train_cfg_.kl_clip);
            kl_sum += kl.loss;
            g += static_cast<float>(kl.grad_pi) * inv_m;
        }
        grad_scale[m] = g * loss_scale;
    }

    double loss = ce_sum / M_valid;
    double kl_avg = use_kl ? (kl_sum / M_valid) : 0.0;
    if (out_kl) *out_kl = kl_avg;

    if (!eval_only) {
        lm_head_pass2_grad(valid_rows.data(), valid_labels.data(), grad_scale.data(), M_valid, T);
        backward_model(T, num_loops, segs, step_seed);
    }
    return loss + kl_avg;
}

double CudaTrainer::run_dpo_microbatch(
    const PrefixSharedDpoItem& item, int num_loops, float loss_scale,
    double* out_margin, double* out_acc, double* out_kl) {
    const int T = static_cast<int>(item.packed_ids.size());
    if (T <= 0) return 0.0;

    std::vector<int32_t> doc_ids(T, 0);
    int total_ckpts = 0, num_branch_slots = 0;
    auto segs = build_gdp_segments(doc_ids, item.branch_ids, kGdpCkptStride, &total_ckpts, &num_branch_slots);
    ensure_token_buffers(T, total_ckpts, num_branch_slots);

    std::vector<int32_t> valid_rows, valid_labels;
    std::vector<int8_t> valid_branch; // 1 = chosen, 2 = rejected
    for (int t = 0; t < T; ++t) {
        if (item.labels[t] >= 0 && (item.branch_ids[t] == 1 || item.branch_ids[t] == 2)) {
            valid_rows.push_back(t);
            valid_labels.push_back(item.labels[t]);
            valid_branch.push_back(item.branch_ids[t]);
        }
    }
    const int M_valid = static_cast<int>(valid_rows.size());
    int n_chosen = 0, n_rejected = 0;
    for (int8_t b : valid_branch) {
        if (b == 1) ++n_chosen;
        else if (b == 2) ++n_rejected;
    }
    if (n_chosen == 0 || n_rejected == 0) return 0.0;

    // 1. Reference logps (reuse precomputed ref_logp if present, else online LoRA-OFF pass!)
    const bool needs_ref = (train_cfg_.objective != TrainObjective::SimPO) || (train_cfg_.kl_beta > 0.0f);
    double ref_chosen_sum = item.ref_chosen_logp;
    double ref_rejected_sum = item.ref_rejected_logp;
    std::vector<float> ref_tok_logp;
    const bool have_cached_tok = (item.has_ref_logp && static_cast<int>(item.ref_tok_logp.size()) == M_valid);
    if (have_cached_tok) {
        ref_tok_logp = item.ref_tok_logp;
    }
    if (needs_ref && (!item.has_ref_logp || (train_cfg_.kl_beta > 0.0f && !have_cached_tok))) {
        forward_model(item.packed_ids.data(), T, num_loops, doc_ids.data(), item.branch_ids.data(),
                      segs, /*lora_enabled=*/false, /*save_ckpts=*/false, 0);
        lm_head_pass1_logp(valid_rows.data(), valid_labels.data(), M_valid, ref_tok_logp);
        ref_chosen_sum = 0.0;
        ref_rejected_sum = 0.0;
        for (int m = 0; m < M_valid; ++m) {
            if (valid_branch[m] == 1) ref_chosen_sum += ref_tok_logp[m];
            else ref_rejected_sum += ref_tok_logp[m];
        }
    }

    // 2. Policy forward (saves checkpoints for BPTT!)
    uint64_t step_seed = ++rng_step_ * 0xD1B54A32D192ED03ULL ^ train_cfg_.seed;
    forward_model(item.packed_ids.data(), T, num_loops, doc_ids.data(), item.branch_ids.data(),
                  segs, /*lora_enabled=*/true, /*save_ckpts=*/true, step_seed);

    std::vector<float> pi_tok_logp;
    lm_head_pass1_logp(valid_rows.data(), valid_labels.data(), M_valid, pi_tok_logp);

    double pi_chosen_sum = 0.0, pi_rejected_sum = 0.0;
    for (int m = 0; m < M_valid; ++m) {
        if (valid_branch[m] == 1) pi_chosen_sum += pi_tok_logp[m];
        else pi_rejected_sum += pi_tok_logp[m];
    }

    // 3. Preference objective (DPO / SimPO / APO-Zero / APO-Down + RPO SFT term)
    ref::DpoLossResult pref;
    if (train_cfg_.objective == TrainObjective::SimPO) {
        pref = ref::simpo_loss_and_grads(pi_chosen_sum, n_chosen, pi_rejected_sum, n_rejected,
                                         train_cfg_.dpo_beta, train_cfg_.simpo_gamma, train_cfg_.dpo_label_smoothing);
    } else if (train_cfg_.objective == TrainObjective::ApoZero) {
        pref = ref::apo_zero_loss_and_grads(pi_chosen_sum, pi_rejected_sum, ref_chosen_sum, ref_rejected_sum,
                                            train_cfg_.dpo_beta);
    } else if (train_cfg_.objective == TrainObjective::ApoDown) {
        pref = ref::apo_down_loss_and_grads(pi_chosen_sum, pi_rejected_sum, ref_chosen_sum, ref_rejected_sum,
                                            train_cfg_.dpo_beta);
    } else {
        pref = ref::dpo_loss_and_grads(pi_chosen_sum, pi_rejected_sum, ref_chosen_sum, ref_rejected_sum,
                                       train_cfg_.dpo_beta, train_cfg_.dpo_label_smoothing);
    }
    if (train_cfg_.dpo_sft_weight > 0.0f) {
        ref::apply_rpo_sft_regularizer(pref, pi_chosen_sum, n_chosen, train_cfg_.dpo_sft_weight);
    }

    std::vector<float> grad_scale(M_valid, 0.0f);
    double kl_sum = 0.0;
    const bool use_kl = (train_cfg_.kl_beta > 0.0f && !ref_tok_logp.empty());
    const float inv_m = 1.0f / static_cast<float>(M_valid);

    for (int m = 0; m < M_valid; ++m) {
        float g = static_cast<float>((valid_branch[m] == 1) ? pref.grad_pi_chosen : pref.grad_pi_rejected);
        if (use_kl) {
            auto kl = ref::kl_penalty_and_grad(pi_tok_logp[m], ref_tok_logp[m],
                                               train_cfg_.kl_beta, static_cast<int>(train_cfg_.kl_type), train_cfg_.kl_clip);
            kl_sum += kl.loss;
            g += static_cast<float>(kl.grad_pi) * inv_m;
        }
        grad_scale[m] = g * loss_scale;
    }

    double kl_avg = use_kl ? (kl_sum / M_valid) : 0.0;
    if (out_margin) *out_margin = pref.margin;
    if (out_acc) *out_acc = (pref.margin > 0.0) ? 1.0 : 0.0;
    if (out_kl) *out_kl = kl_avg;

    lm_head_pass2_grad(valid_rows.data(), valid_labels.data(), grad_scale.data(), M_valid, T);
    backward_model(T, num_loops, segs, step_seed);

    return pref.loss + kl_avg;
}

double CudaTrainer::optimizer_step(float lr) {
    ++opt_step_;
    check_cuda(cudaMemsetAsync(d_grad_norm_sq_, 0, sizeof(float), stream_), "zero_gnorm");
    cuda::launch_grad_norm_sq_f32(d_lora_grad_, d_grad_norm_sq_, total_lora_params_, stream_);

    float h_norm_sq = 0.0f;
    check_cuda(cudaMemcpyAsync(&h_norm_sq, d_grad_norm_sq_, sizeof(float), cudaMemcpyDeviceToHost, stream_), "dl_gnorm");
    check_cuda(cudaStreamSynchronize(stream_), "sync_gnorm");

    double grad_norm = std::sqrt(static_cast<double>(h_norm_sq));
    float grad_scale = 1.0f;
    if (train_cfg_.max_grad_norm > 0.0f && grad_norm > static_cast<double>(train_cfg_.max_grad_norm)) {
        grad_scale = static_cast<float>(static_cast<double>(train_cfg_.max_grad_norm) / (grad_norm + 1e-12));
    }

    cuda::launch_adamw_fp32_to_bf16_step(
        d_lora_master_, d_lora_bf16_, d_lora_grad_, d_lora_m_, d_lora_v_,
        total_lora_params_, lr,
        train_cfg_.adam_beta1, train_cfg_.adam_beta2, train_cfg_.adam_eps,
        train_cfg_.weight_decay, grad_scale, opt_step_, stream_);
    check_cuda(cudaStreamSynchronize(stream_), "sync_opt_step");
    return grad_norm;
}

bool CudaTrainer::save_checkpoint(
    const std::string& d2ca_path, uint64_t step,
    const std::string& peft_dir, std::string* err) {
    std::vector<float> h_master(total_lora_params_), h_m(total_lora_params_), h_v(total_lora_params_);
    check_cuda(cudaMemcpyAsync(h_master.data(), d_lora_master_, total_lora_params_ * sizeof(float), cudaMemcpyDeviceToHost, stream_), "dl_m");
    check_cuda(cudaMemcpyAsync(h_m.data(), d_lora_m_, total_lora_params_ * sizeof(float), cudaMemcpyDeviceToHost, stream_), "dl_opt_m");
    check_cuda(cudaMemcpyAsync(h_v.data(), d_lora_v_, total_lora_params_ * sizeof(float), cudaMemcpyDeviceToHost, stream_), "dl_opt_v");
    check_cuda(cudaStreamSynchronize(stream_), "sync_save");

    LoraAdapter adapter;
    adapter.header.n_layers = static_cast<uint32_t>(model_cfg_.num_hidden_layers);
    adapter.header.d_model = static_cast<uint32_t>(model_cfg_.hidden_size);
    adapter.header.lora_rank = static_cast<uint32_t>(train_cfg_.lora_rank);
    adapter.header.lora_alpha = train_cfg_.lora_alpha;
    adapter.header.lora_scaling = train_cfg_.lora_scaling();
    adapter.header.target_mask = train_cfg_.lora_targets;
    adapter.header.step = step;

    for (const auto& s : lora_slots_) {
        LoraTensorData tA, tB;
        tA.meta.layer_idx = static_cast<uint16_t>(s.layer_idx);
        tA.meta.module_id = static_cast<uint16_t>(s.mod_id);
        tA.meta.is_b = 0;
        tA.meta.rows = static_cast<uint32_t>(s.r);
        tA.meta.cols = static_cast<uint32_t>(s.K);
        tA.bf16_data.resize(static_cast<size_t>(s.r) * s.K);
        for (size_t i = 0; i < tA.bf16_data.size(); ++i) {
            tA.bf16_data[i] = fp32_to_bf16_rne(h_master[s.a_offset + i]);
        }

        tB.meta.layer_idx = static_cast<uint16_t>(s.layer_idx);
        tB.meta.module_id = static_cast<uint16_t>(s.mod_id);
        tB.meta.is_b = 1;
        tB.meta.rows = static_cast<uint32_t>(s.N);
        tB.meta.cols = static_cast<uint32_t>(s.r);
        tB.bf16_data.resize(static_cast<size_t>(s.N) * s.r);
        for (size_t i = 0; i < tB.bf16_data.size(); ++i) {
            tB.bf16_data[i] = fp32_to_bf16_rne(h_master[s.b_offset + i]);
        }
        adapter.tensors.push_back(std::move(tA));
        adapter.tensors.push_back(std::move(tB));
    }
    adapter.header.num_tensors = static_cast<uint32_t>(adapter.tensors.size());

    if (!d2ca_path.empty()) {
        if (!adapter.save(d2ca_path, err)) return false;
        LoraOptimizerState opt;
        opt.step = step;
        opt.master_fp32 = std::move(h_master);
        opt.m_fp32 = std::move(h_m);
        opt.v_fp32 = std::move(h_v);
        if (!opt.save(d2ca_path + ".d2co", err)) return false;
    }

    if (!peft_dir.empty()) {
        if (!adapter.save_peft_dir(peft_dir, train_cfg_.model_dir, err)) return false;
    }
    return true;
}

bool CudaTrainer::load_checkpoint(const std::string& d2ca_path, uint64_t* out_step, std::string* err) {
    LoraAdapter adapter;
    if (!LoraAdapter::load(d2ca_path, adapter, err)) return false;
    if (adapter.tensors.size() != lora_slots_.size() * 2) {
        if (err) *err = "Adapter tensor count mismatch";
        return false;
    }
    std::vector<float> h_master(total_lora_params_, 0.0f);
    for (size_t i = 0; i < lora_slots_.size(); ++i) {
        const auto& s = lora_slots_[i];
        const auto& tA = adapter.tensors[2 * i];
        const auto& tB = adapter.tensors[2 * i + 1];
        if (tA.meta.layer_idx != s.layer_idx || tA.meta.module_id != static_cast<uint16_t>(s.mod_id) ||
            tA.bf16_data.size() != static_cast<size_t>(s.r) * s.K ||
            tB.bf16_data.size() != static_cast<size_t>(s.N) * s.r) {
            if (err) *err = "Adapter slot geometry mismatch at index " + std::to_string(i);
            return false;
        }
        for (size_t j = 0; j < tA.bf16_data.size(); ++j) h_master[s.a_offset + j] = bf16_to_fp32(tA.bf16_data[j]);
        for (size_t j = 0; j < tB.bf16_data.size(); ++j) h_master[s.b_offset + j] = bf16_to_fp32(tB.bf16_data[j]);
    }

    LoraOptimizerState opt;
    std::string opt_err;
    if (LoraOptimizerState::load(d2ca_path + ".d2co", opt, &opt_err) &&
        opt.master_fp32.size() == total_lora_params_ &&
        opt.m_fp32.size() == total_lora_params_ &&
        opt.v_fp32.size() == total_lora_params_) {
        opt_step_ = static_cast<int>(opt.step);
        if (out_step) *out_step = opt.step;
        h_master = std::move(opt.master_fp32);
        check_cuda(cudaMemcpyAsync(d_lora_m_, opt.m_fp32.data(), total_lora_params_ * sizeof(float), cudaMemcpyHostToDevice, stream_), "ul_opt_m");
        check_cuda(cudaMemcpyAsync(d_lora_v_, opt.v_fp32.data(), total_lora_params_ * sizeof(float), cudaMemcpyHostToDevice, stream_), "ul_opt_v");
    } else if (out_step) {
        *out_step = adapter.header.step;
        opt_step_ = static_cast<int>(adapter.header.step);
    }

    check_cuda(cudaMemcpyAsync(d_lora_master_, h_master.data(), total_lora_params_ * sizeof(float), cudaMemcpyHostToDevice, stream_), "ul_res_m");
    d2c::cuda::launch_f32_to_bf16(d_lora_master_, d_lora_bf16_, static_cast<int>(total_lora_params_), stream_);
    check_cuda(cudaStreamSynchronize(stream_), "sync_load_ckpt");
    return true;
}

// ============================================================================
// Built-in GPU CUDA Backward Kernel Parity Self-Test (vs CPU math_ref!)
// ============================================================================
int CudaTrainer::run_cuda_grad_parity_selftest() {
    if (!stream_) check_cuda(cudaStreamCreate(&stream_), "selftest_stream");

    int passed = 0, failed = 0;
    std::mt19937 rng(2026);
    auto rand_vec = [&](size_t n, float scale = 0.5f) {
        std::normal_distribution<float> d(0.0f, scale);
        std::vector<float> v(n);
        for (float& x : v) x = bf16_to_fp32(fp32_to_bf16_rne(d(rng)));
        return v;
    };
    auto check_cos = [&](const char* name, const std::vector<float>& gpu, const std::vector<float>& cpu,
                         double min_cos = 0.998, double max_abs_lim = 0.05) {
        double dot = 0, na = 0, nb = 0, ma = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            dot += static_cast<double>(gpu[i]) * cpu[i];
            na += static_cast<double>(gpu[i]) * gpu[i];
            nb += static_cast<double>(cpu[i]) * cpu[i];
            ma = std::max(ma, std::abs(static_cast<double>(gpu[i]) - cpu[i]));
        }
        double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : (ma < 1e-6 ? 1.0 : 0.0);
        bool ok = std::isfinite(cos) && cos >= min_cos && ma <= max_abs_lim;
        std::printf("  [%s] %-36s cos=%.6f  max_abs=%.6f\n", ok ? "PASS" : "FAIL", name, cos, ma);
        if (ok) ++passed; else ++failed;
    };

    std::cout << "\n=== d2c-train CUDA Backward Kernel Parity Self-Test (GPU vs CPU math_ref) ===\n";

    // 1. RMSNorm fwd + bwd
    {
        int T = 8, H = 256;
        auto x = rand_vec(T * H), w = rand_vec(H, 1.0f), dy = rand_vec(T * H);
        std::vector<float> y_cpu(T * H), rstd_cpu(T), dx_cpu(T * H, 0.0f);
        ref::rmsnorm_fwd(x.data(), w.data(), y_cpu.data(), rstd_cpu.data(), T, H, 1e-5f);
        ref::rmsnorm_bwd(dy.data(), x.data(), w.data(), rstd_cpu.data(), dx_cpu.data(), nullptr, T, H);

        auto* dx = alloc_gpu<__nv_bfloat16>(T * H, "st_x");
        auto* dw = alloc_gpu<__nv_bfloat16>(H, "st_w");
        auto* dy_d = alloc_gpu<__nv_bfloat16>(T * H, "st_dy");
        auto* y_d = alloc_gpu<__nv_bfloat16>(T * H, "st_y");
        auto* rstd_d = alloc_gpu<float>(T, "st_rstd");
        auto* dx_d = alloc_gpu<__nv_bfloat16>(T * H, "st_dx");
        upload_bf16_vec(dx, x, stream_); upload_bf16_vec(dw, w, stream_); upload_bf16_vec(dy_d, dy, stream_);
        cuda::launch_rmsnorm_fwd_train_bf16(dx, dw, y_d, rstd_d, T, H, 1e-5f, stream_);
        cuda::launch_rmsnorm_bwd_bf16(dy_d, dx, dw, rstd_d, dx_d, T, H, false, stream_);
        check_cos("rmsnorm_fwd", download_bf16_vec(y_d, T * H, stream_), y_cpu);
        check_cos("rmsnorm_bwd", download_bf16_vec(dx_d, T * H, stream_), dx_cpu);
        free_gpu(dx); free_gpu(dw); free_gpu(dy_d); free_gpu(y_d); free_gpu(rstd_d); free_gpu(dx_d);
    }

    // 2. ReLU^2 bwd
    {
        int n = 2048;
        auto x = rand_vec(n), dy = rand_vec(n);
        std::vector<float> dx_cpu(n);
        ref::relu2_bwd(dy.data(), x.data(), dx_cpu.data(), n);
        auto* x_d = alloc_gpu<__nv_bfloat16>(n, "st_x");
        auto* dy_d = alloc_gpu<__nv_bfloat16>(n, "st_dy");
        auto* dx_d = alloc_gpu<__nv_bfloat16>(n, "st_dx");
        upload_bf16_vec(x_d, x, stream_); upload_bf16_vec(dy_d, dy, stream_);
        cuda::launch_relu2_bwd_bf16(dy_d, x_d, dx_d, n, stream_);
        check_cos("relu2_bwd", download_bf16_vec(dx_d, n, stream_), dx_cpu);
        free_gpu(x_d); free_gpu(dy_d); free_gpu(dx_d);
    }

    // 3. Hadamard-128 rotate + unrotate exact identity (Q5H backward!)
    {
        int M = 16, K = 512;
        auto x = rand_vec(M * K);
        auto* x_d = alloc_gpu<__nv_bfloat16>(M * K, "st_x");
        auto* r_d = alloc_gpu<__nv_bfloat16>(M * K, "st_r");
        auto* u_d = alloc_gpu<__nv_bfloat16>(M * K, "st_u");
        upload_bf16_vec(x_d, x, stream_);
        d2c::cuda::launch_hadamard_rotate_128_bf16(x_d, r_d, M, K, stream_);
        cuda::launch_hadamard_unrotate_128_bf16(r_d, u_d, M, K, false, stream_);
        check_cos("hadamard_128_rotate_unrotate_id", download_bf16_vec(u_d, M * K, stream_), x, 0.9995, 0.03);
        free_gpu(x_d); free_gpu(r_d); free_gpu(u_d);
    }

    // 4. Loop Seam (with entry_norm_w) & State Update fwd + bwd
    {
        int T = 8, H = 256;
        auto li = rand_vec(T * H), ih = rand_vec(T * H), enw = rand_vec(H, 1.0f);
        auto seam_tbl = rand_vec(4 * H, 0.6f), dxo = rand_vec(T * H);
        std::vector<float> es_eff(H);
        for (int i = 0; i < H; ++i) es_eff[i] = seam_tbl[i] * enw[i];
        std::vector<float> xo_cpu(T * H), rstd_cpu(T), dli_cpu(T * H, 0.0f), dih_cpu(T * H, 0.0f);
        ref::loop_seam_fwd(li.data(), ih.data(), es_eff.data(), seam_tbl.data() + H, seam_tbl.data() + 3 * H,
                           xo_cpu.data(), rstd_cpu.data(), T, H, 1e-5f);
        ref::loop_seam_bwd(dxo.data(), li.data(), es_eff.data(), seam_tbl.data() + 3 * H, rstd_cpu.data(),
                           dli_cpu.data(), dih_cpu.data(), T, H);

        auto* li_d = alloc_gpu<__nv_bfloat16>(T * H, "st_li");
        auto* ih_d = alloc_gpu<__nv_bfloat16>(T * H, "st_ih");
        auto* enw_d = alloc_gpu<__nv_bfloat16>(H, "st_enw");
        auto* st_d = alloc_gpu<__nv_bfloat16>(4 * H, "st_tbl");
        auto* xo_d = alloc_gpu<__nv_bfloat16>(T * H, "st_xo");
        auto* rs_d = alloc_gpu<float>(T, "st_rs");
        auto* dxo_d = alloc_gpu<__nv_bfloat16>(T * H, "st_dxo");
        auto* dli_d = alloc_gpu<__nv_bfloat16>(T * H, "st_dli");
        auto* dih_d = alloc_gpu<__nv_bfloat16>(T * H, "st_dih");
        upload_bf16_vec(li_d, li, stream_); upload_bf16_vec(ih_d, ih, stream_);
        upload_bf16_vec(enw_d, enw, stream_); upload_bf16_vec(st_d, seam_tbl, stream_);
        upload_bf16_vec(dxo_d, dxo, stream_);
        check_cuda(cudaMemsetAsync(dli_d, 0, T * H * 2, stream_), "z");
        check_cuda(cudaMemsetAsync(dih_d, 0, T * H * 2, stream_), "z");
        cuda::launch_loop_seam_fwd_train_bf16(li_d, ih_d, enw_d, st_d, 0, xo_d, rs_d, T, H, 1e-5f, stream_);
        cuda::launch_loop_seam_bwd_bf16(dxo_d, li_d, enw_d, st_d, 0, rs_d, dli_d, dih_d, T, H, stream_);
        check_cos("loop_seam_fwd", download_bf16_vec(xo_d, T * H, stream_), xo_cpu);
        check_cos("loop_seam_bwd_d_loop_in", download_bf16_vec(dli_d, T * H, stream_), dli_cpu);
        check_cos("loop_seam_bwd_d_input_h", download_bf16_vec(dih_d, T * H, stream_), dih_cpu);
        free_gpu(li_d); free_gpu(ih_d); free_gpu(enw_d); free_gpu(st_d);
        free_gpu(xo_d); free_gpu(rs_d); free_gpu(dxo_d); free_gpu(dli_d); free_gpu(dih_d);
    }

    // 5. State Update fwd + bwd (using identity W_su = I so gate_lin == loop_input!)
    {
        int T = 8, H = 64;
        auto st = rand_vec(T * H), x = rand_vec(T * H), gl = rand_vec(T * H), bsu = rand_vec(H, 0.2f);
        auto bar = rand_vec(H, 0.5f), seam_tbl = rand_vec(4 * H, 0.6f), dns = rand_vec(T * H);
        std::vector<float> w_eye(H * H, 0.0f);
        for (int i = 0; i < H; ++i) w_eye[i * H + i] = 1.0f;
        std::vector<float> ns_cpu(T * H), a_cpu(T * H), dst_cpu(T * H, 0.0f), dx_cpu(T * H, 0.0f), dgl_cpu(T * H, 0.0f);
        ref::state_update_fwd(st.data(), x.data(), gl.data(), w_eye.data(), bsu.data(), bar.data(), seam_tbl.data() + 2 * H,
                              ns_cpu.data(), a_cpu.data(), T, H);
        ref::state_update_bwd(dns.data(), st.data(), x.data(), w_eye.data(), bar.data(), seam_tbl.data() + 2 * H, a_cpu.data(),
                              dst_cpu.data(), dx_cpu.data(), dgl_cpu.data(), T, H);

        auto* st_d = alloc_gpu<__nv_bfloat16>(T * H, "st");
        auto* x_d = alloc_gpu<__nv_bfloat16>(T * H, "x");
        auto* gl_d = alloc_gpu<__nv_bfloat16>(T * H, "gl");
        auto* bsu_d = alloc_gpu<__nv_bfloat16>(H, "bsu");
        auto* bar_d = alloc_gpu<float>(H, "bar");
        auto* tbl_d = alloc_gpu<__nv_bfloat16>(4 * H, "tbl");
        auto* ns_d = alloc_gpu<__nv_bfloat16>(T * H, "ns");
        auto* a_d = alloc_gpu<float>(T * H, "a");
        auto* dns_d = alloc_gpu<__nv_bfloat16>(T * H, "dns");
        auto* dst_d = alloc_gpu<__nv_bfloat16>(T * H, "dst");
        auto* dx_d = alloc_gpu<__nv_bfloat16>(T * H, "dx");
        auto* dgl_d = alloc_gpu<__nv_bfloat16>(T * H, "dgl");
        upload_bf16_vec(st_d, st, stream_); upload_bf16_vec(x_d, x, stream_);
        upload_bf16_vec(gl_d, gl, stream_); upload_bf16_vec(bsu_d, bsu, stream_);
        check_cuda(cudaMemcpyAsync(bar_d, bar.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream_), "ul_bar");
        upload_bf16_vec(tbl_d, seam_tbl, stream_); upload_bf16_vec(dns_d, dns, stream_);
        check_cuda(cudaMemsetAsync(dst_d, 0, T * H * 2, stream_), "z");
        cuda::launch_state_update_fwd_train_bf16(st_d, x_d, gl_d, bsu_d, bar_d, tbl_d, 0, ns_d, a_d, T, H, stream_);
        cuda::launch_state_update_bwd_bf16(dns_d, st_d, x_d, bar_d, tbl_d, 0, a_d, dst_d, dx_d, dgl_d, T, H, stream_);
        check_cos("state_update_fwd", download_bf16_vec(ns_d, T * H, stream_), ns_cpu);
        check_cos("state_update_bwd_d_state", download_bf16_vec(dst_d, T * H, stream_), dst_cpu);
        check_cos("state_update_bwd_d_x", download_bf16_vec(dx_d, T * H, stream_), dx_cpu);
        check_cos("state_update_bwd_d_gate_lin", download_bf16_vec(dgl_d, T * H, stream_), dgl_cpu);
        free_gpu(st_d); free_gpu(x_d); free_gpu(gl_d); free_gpu(bsu_d); free_gpu(bar_d); free_gpu(tbl_d);
        free_gpu(ns_d); free_gpu(a_d); free_gpu(dns_d); free_gpu(dst_d); free_gpu(dx_d); free_gpu(dgl_d);
    }

    // 6. NoPE Tree-Causal Attention fwd + bwd (HD=128, Prefix-Sharing DPO mask!)
    {
        int T = 12, HQ = 6, HKV = 2, HD = 128;
        int qkv_dim = HQ * HD + 2 * HKV * HD;
        std::vector<int32_t> doc_ids(T, 0);
        std::vector<int8_t> br_ids = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};
        auto qkv = rand_vec(T * qkv_dim, 0.3f), dO = rand_vec(T * HQ * HD, 0.3f);
        std::vector<float> Q_cpu(T * HQ * HD), K_cpu(T * HKV * HD), V_cpu(T * HKV * HD);
        for (int t = 0; t < T; ++t) {
            std::copy(qkv.begin() + t * qkv_dim, qkv.begin() + t * qkv_dim + HQ * HD, Q_cpu.begin() + t * HQ * HD);
            std::copy(qkv.begin() + t * qkv_dim + HQ * HD, qkv.begin() + t * qkv_dim + HQ * HD + HKV * HD, K_cpu.begin() + t * HKV * HD);
            std::copy(qkv.begin() + t * qkv_dim + HQ * HD + HKV * HD, qkv.begin() + (t + 1) * qkv_dim, V_cpu.begin() + t * HKV * HD);
        }
        std::vector<float> O_cpu(T * HQ * HD), lse_cpu(T * HQ), dQ_cpu(T * HQ * HD, 0.0f), dK_cpu(T * HKV * HD, 0.0f), dV_cpu(T * HKV * HD, 0.0f);
        ref::nope_attn_fwd(Q_cpu.data(), K_cpu.data(), V_cpu.data(), doc_ids.data(), br_ids.data(), O_cpu.data(), lse_cpu.data(), T, HQ, HKV, HD);
        ref::nope_attn_bwd(dO.data(), Q_cpu.data(), K_cpu.data(), V_cpu.data(), O_cpu.data(), lse_cpu.data(),
                           doc_ids.data(), br_ids.data(), dQ_cpu.data(), dK_cpu.data(), dV_cpu.data(), T, HQ, HKV, HD);
        std::vector<float> dqkv_cpu(T * qkv_dim, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::copy(dQ_cpu.begin() + t * HQ * HD, dQ_cpu.begin() + (t + 1) * HQ * HD, dqkv_cpu.begin() + t * qkv_dim);
            std::copy(dK_cpu.begin() + t * HKV * HD, dK_cpu.begin() + (t + 1) * HKV * HD, dqkv_cpu.begin() + t * qkv_dim + HQ * HD);
            std::copy(dV_cpu.begin() + t * HKV * HD, dV_cpu.begin() + (t + 1) * HKV * HD, dqkv_cpu.begin() + t * qkv_dim + HQ * HD + HKV * HD);
        }

        auto* qkv_d = alloc_gpu<__nv_bfloat16>(T * qkv_dim, "qkv");
        auto* dO_d = alloc_gpu<__nv_bfloat16>(T * HQ * HD, "dO");
        auto* O_d = alloc_gpu<__nv_bfloat16>(T * HQ * HD, "O");
        auto* dqkv_d = alloc_gpu<__nv_bfloat16>(T * qkv_dim, "dqkv");
        auto* lse_d = alloc_gpu<float>(T * HQ, "lse");
        auto* di_d = alloc_gpu<float>(T * HQ, "di");
        auto* doc_d = alloc_gpu<int32_t>(T, "doc");
        auto* br_d = alloc_gpu<int8_t>(T, "br");
        upload_bf16_vec(qkv_d, qkv, stream_); upload_bf16_vec(dO_d, dO, stream_);
        check_cuda(cudaMemcpyAsync(doc_d, doc_ids.data(), T * 4, cudaMemcpyHostToDevice, stream_), "d");
        check_cuda(cudaMemcpyAsync(br_d, br_ids.data(), T, cudaMemcpyHostToDevice, stream_), "b");
        cuda::launch_nope_attn_fwd_train_bf16(qkv_d, doc_d, br_d, O_d, lse_d, T, HQ, HKV, HD, stream_);
        cuda::launch_nope_attn_bwd_bf16(dO_d, qkv_d, O_d, lse_d, doc_d, br_d, dqkv_d, di_d, T, HQ, HKV, HD, stream_);
        check_cos("nope_attn_tree_fwd", download_bf16_vec(O_d, T * HQ * HD, stream_), O_cpu);
        check_cos("nope_attn_tree_bwd_dqkv", download_bf16_vec(dqkv_d, T * qkv_dim, stream_), dqkv_cpu);
        free_gpu(qkv_d); free_gpu(dO_d); free_gpu(O_d); free_gpu(dqkv_d);
        free_gpu(lse_d); free_gpu(di_d); free_gpu(doc_d); free_gpu(br_d);
    }

    // 7. GDP Conv1d+SiLU + Householder m=3 (with Prefix-Sharing DPO branching!) + Gated Group RMSNorm bwd
    {
        int T = 10, HV = 24, HK = 2, K = 64, V = 32, M = 3;
        int v_dim = HV * V; // 768 -> group_size = v_dim / HK = 384 (exact Dory 2.0 G=384 & 12:1 ratio!)
        int group_sz = v_dim / HK;
        int conv_dim = M * HV * V + M * HK * K + HK * K;
        int b_off = v_dim + conv_dim;
        int a_off = b_off + M * HV;
        int stride = a_off + HV;
        std::vector<int32_t> doc_ids(T, 0);
        std::vector<int8_t> br_ids = {0, 0, 0, 0, 1, 1, 1, 2, 2, 2};
        int tot_ckpts = 0, n_br = 0;
        auto segs = build_gdp_segments(doc_ids, br_ids, 4, &tot_ckpts, &n_br);

        auto in_proj = rand_vec(T * stride, 0.25f);
        auto conv_w = rand_vec(conv_dim * 4, 0.3f);
        auto A_log = rand_vec(HV, 0.3f);
        auto dt_bias = rand_vec(HV, 0.2f);
        auto norm_w = rand_vec(v_dim, 1.0f);
        auto d_out = rand_vec(T * v_dim, 0.3f);

        // CPU Reference (prefix -> chosen & prefix -> rejected)
        // Compute exact conv + householder + gated norm on CPU for prefix+chosen (len 7) and prefix+rejected (len 7), then merge!
        auto run_cpu_chain = [&](const std::vector<int>& idxs) {
            int L = static_cast<int>(idxs.size());
            std::vector<float> ip(L * stride), co(L * conv_dim), cps(L * conv_dim), core(L * v_dim), norm_o(L * v_dim);
            std::vector<float> dout_s(L * v_dim);
            for (int i = 0; i < L; ++i) {
                std::copy(in_proj.begin() + idxs[i] * stride, in_proj.begin() + (idxs[i] + 1) * stride, ip.begin() + i * stride);
                std::copy(d_out.begin() + idxs[i] * v_dim, d_out.begin() + (idxs[i] + 1) * v_dim, dout_s.begin() + i * v_dim);
            }
            // Extract conv input [L, conv_dim]
            std::vector<float> ci(L * conv_dim), z(L * v_dim), b_in(L * M * HV), a_in(L * HV);
            for (int i = 0; i < L; ++i) {
                std::copy(ip.begin() + i * stride, ip.begin() + i * stride + v_dim, z.begin() + i * v_dim);
                std::copy(ip.begin() + i * stride + v_dim, ip.begin() + i * stride + v_dim + conv_dim, ci.begin() + i * conv_dim);
                std::copy(ip.begin() + i * stride + b_off, ip.begin() + i * stride + a_off, b_in.begin() + i * M * HV);
                std::copy(ip.begin() + i * stride + a_off, ip.begin() + (i + 1) * stride, a_in.begin() + i * HV);
            }
            ref::gdp_conv1d_silu_fwd(ci.data(), conv_w.data(), nullptr, co.data(), cps.data(), L, conv_dim);
            std::vector<float> init_s(HV * K * V, 0.0f), fin_s(HV * K * V, 0.0f);
            ref::gdp_householder_m3_fwd(co.data(), b_in.data(), a_in.data(), A_log.data(), dt_bias.data(),
                                        init_s.data(), core.data(), fin_s.data(), L, HV, V, HK, K, M);
            ref::gdp_gated_group_rmsnorm_fwd(core.data(), z.data(), norm_w.data(), norm_o.data(), L, v_dim, group_sz, 1e-5f);

            std::vector<float> dcore(L * v_dim, 0.0f), dz(L * v_dim, 0.0f);
            ref::gdp_gated_group_rmsnorm_bwd(dout_s.data(), core.data(), z.data(), norm_w.data(),
                                             dcore.data(), dz.data(), L, v_dim, group_sz, 1e-5f);
            std::vector<float> dco(L * conv_dim, 0.0f), db(L * M * HV, 0.0f), da(L * HV, 0.0f), d_init(HV * K * V, 0.0f);
            ref::gdp_householder_m3_bwd(dcore.data(), nullptr, co.data(), b_in.data(), a_in.data(), A_log.data(), dt_bias.data(),
                                        init_s.data(), dco.data(), db.data(), da.data(), d_init.data(), L, HV, V, HK, K, M);
            std::vector<float> dci(L * conv_dim, 0.0f);
            ref::gdp_conv1d_silu_bwd(dco.data(), cps.data(), conv_w.data(), dci.data(), L, conv_dim);

            std::vector<float> dip(L * stride, 0.0f);
            for (int i = 0; i < L; ++i) {
                std::copy(dz.begin() + i * v_dim, dz.begin() + (i + 1) * v_dim, dip.begin() + i * stride);
                std::copy(dci.begin() + i * conv_dim, dci.begin() + (i + 1) * conv_dim, dip.begin() + i * stride + v_dim);
                std::copy(db.begin() + i * M * HV, db.begin() + (i + 1) * M * HV, dip.begin() + i * stride + b_off);
                std::copy(da.begin() + i * HV, da.begin() + (i + 1) * HV, dip.begin() + i * stride + a_off);
            }
            return std::make_pair(norm_o, dip);
        };

        // Zero d_out on prefix in chain 2 so prefix loss is counted once (prefix gets d_out once + gradients from both branches!)
        auto d_out_orig = d_out;
        auto [no1, dip1] = run_cpu_chain({0, 1, 2, 3, 4, 5, 6});
        for (int i = 0; i < 4 * v_dim; ++i) d_out[i] = 0.0f;
        auto [no2, dip2] = run_cpu_chain({0, 1, 2, 3, 7, 8, 9});
        d_out = d_out_orig;

        std::vector<float> norm_cpu(T * v_dim, 0.0f), dip_cpu(T * stride, 0.0f);
        for (int i = 0; i < 7; ++i) {
            std::copy(no1.begin() + i * v_dim, no1.begin() + (i + 1) * v_dim, norm_cpu.begin() + i * v_dim);
            std::copy(dip1.begin() + i * stride, dip1.begin() + (i + 1) * stride, dip_cpu.begin() + i * stride);
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < stride; ++j) dip_cpu[i * stride + j] += dip2[i * stride + j];
        }
        for (int i = 4; i < 7; ++i) {
            int dst = 7 + (i - 4);
            std::copy(no2.begin() + i * v_dim, no2.begin() + (i + 1) * v_dim, norm_cpu.begin() + dst * v_dim);
            std::copy(dip2.begin() + i * stride, dip2.begin() + (i + 1) * stride, dip_cpu.begin() + dst * stride);
        }

        // Run GPU full GDP Prefix-Sharing forward + backward
        auto* ip_d = alloc_gpu<__nv_bfloat16>(T * stride, "ip");
        auto* dip_d = alloc_gpu<__nv_bfloat16>(T * stride, "dip");
        auto* cw_d = alloc_gpu<__nv_bfloat16>(conv_dim * 4, "cw");
        auto* co_d = alloc_gpu<__nv_bfloat16>(T * conv_dim, "co");
        auto* cps_d = alloc_gpu<__nv_bfloat16>(T * conv_dim, "cps");
        auto* dco_d = alloc_gpu<__nv_bfloat16>(T * conv_dim, "dco");
        auto* core_d = alloc_gpu<__nv_bfloat16>(T * v_dim, "core");
        auto* dcore_d = alloc_gpu<__nv_bfloat16>(T * v_dim, "dcore");
        auto* nw_d = alloc_gpu<__nv_bfloat16>(v_dim, "nw");
        auto* no_d = alloc_gpu<__nv_bfloat16>(T * v_dim, "no");
        auto* dout_d = alloc_gpu<__nv_bfloat16>(T * v_dim, "dout");
        auto* alog_d = alloc_gpu<float>(HV, "alog");
        auto* dtb_d = alloc_gpu<float>(HV, "dtb");
        auto* ck_d = alloc_gpu<float>(tot_ckpts * HV * K * V, "ck");
        auto* bs_d = alloc_gpu<float>(std::max(1, n_br) * HV * K * V, "bs");
        auto* bds_d = alloc_gpu<float>(std::max(1, n_br) * HV * K * V, "bds");
        auto* hist_d = alloc_gpu<float>(8 * HV * 4 * K * V, "hist");
        auto* cf32_d = alloc_gpu<float>(std::max(static_cast<size_t>(T) * conv_dim,
                                                 (static_cast<size_t>(T) * (M + 1) * HV * K + 1) / 2), "cf32");

        // weights_cuda.cu stores d_conv1d transposed as [4, conv_dim] for coalesced loads!
        std::vector<float> conv_w_t(4 * conv_dim);
        for (int c = 0; c < conv_dim; ++c)
            for (int j = 0; j < 4; ++j)
                conv_w_t[j * conv_dim + c] = conv_w[c * 4 + j];
        upload_bf16_vec(ip_d, in_proj, stream_); upload_bf16_vec(cw_d, conv_w_t, stream_);
        upload_bf16_vec(nw_d, norm_w, stream_); upload_bf16_vec(dout_d, d_out, stream_);
        check_cuda(cudaMemcpyAsync(alog_d, A_log.data(), HV * 4, cudaMemcpyHostToDevice, stream_), "a");
        check_cuda(cudaMemcpyAsync(dtb_d, dt_bias.data(), HV * 4, cudaMemcpyHostToDevice, stream_), "d");
        check_cuda(cudaMemsetAsync(dip_d, 0, T * stride * 2, stream_), "z");

        cuda::launch_gdp_conv1d_silu_fwd_train_bf16(ip_d, cw_d, nullptr, segs.data(), static_cast<int>(segs.size()),
                                                    co_d, cps_d, T, stride, v_dim, conv_dim, stream_);
        cuda::launch_gdp_householder_m3_fwd_train_bf16(co_d, ip_d, alog_d, dtb_d, segs.data(), static_cast<int>(segs.size()),
                                                       4, ck_d, bs_d, core_d, stride, b_off, a_off, HV, V, HK, K, M, stream_);
        d2c::cuda::launch_gdp_gated_group_rmsnorm_bf16(core_d, ip_d, nw_d, no_d, T, v_dim, stride, group_sz, 1e-5f, stream_);

        cuda::launch_gdp_gated_group_rmsnorm_bwd_bf16(dout_d, core_d, ip_d, nw_d, dcore_d, dip_d, T, v_dim, stride, group_sz, 1e-5f, stream_);
        cuda::launch_gdp_householder_m3_bwd_bf16(dcore_d, co_d, ip_d, alog_d, dtb_d, segs.data(), static_cast<int>(segs.size()),
                                                 4, ck_d, bds_d, hist_d, cf32_d, dco_d, dip_d, T, stride, b_off, a_off, HV, V, HK, K, M, stream_);
        cuda::launch_gdp_conv1d_silu_bwd_bf16(dco_d, cps_d, cw_d, segs.data(), static_cast<int>(segs.size()),
                                              cf32_d, dip_d, T, stride, v_dim, conv_dim, stream_);

        check_cos("gdp_m3_prefix_tree_fwd", download_bf16_vec(no_d, T * v_dim, stream_), norm_cpu, 0.995, 0.08);
        check_cos("gdp_m3_prefix_tree_bwd_full", download_bf16_vec(dip_d, T * stride, stream_), dip_cpu, 0.995, 0.08);

        free_gpu(ip_d); free_gpu(dip_d); free_gpu(cw_d); free_gpu(co_d); free_gpu(cps_d); free_gpu(dco_d);
        free_gpu(core_d); free_gpu(dcore_d); free_gpu(nw_d); free_gpu(no_d); free_gpu(dout_d);
        free_gpu(alog_d); free_gpu(dtb_d); free_gpu(ck_d); free_gpu(bs_d); free_gpu(bds_d); free_gpu(hist_d); free_gpu(cf32_d);
    }

    // 8. Chunked Vocab LSE & Softmax Grad
    {
        int M = 6, V = 1024, chunk = 256;
        auto logits = rand_vec(M * V, 1.0f);
        std::vector<int32_t> labels = {3, 300, 511, 777, 1023, 0};
        std::vector<float> gscale(M, -1.0f / M);
        std::vector<float> logp_cpu(M), dlogits_cpu(M * V);
        for (int m = 0; m < M; ++m) {
            float mx = -1e30f;
            for (int v = 0; v < V; ++v) mx = std::max(mx, logits[m * V + v]);
            float s = 0.0f;
            for (int v = 0; v < V; ++v) s += std::exp(logits[m * V + v] - mx);
            float lse = mx + std::log(s);
            logp_cpu[m] = logits[m * V + labels[m]] - lse;
            for (int v = 0; v < V; ++v) {
                float p = std::exp(logits[m * V + v] - lse);
                dlogits_cpu[m * V + v] = gscale[m] * ((v == labels[m] ? 1.0f : 0.0f) - p);
            }
        }

        auto* lbl_d = alloc_gpu<int32_t>(M, "lbl");
        auto* lm_d = alloc_gpu<float>(M, "lm");
        auto* ls_d = alloc_gpu<float>(M, "ls");
        auto* tl_d = alloc_gpu<float>(M, "tl");
        auto* lse_d = alloc_gpu<float>(M, "lse");
        auto* lp_d = alloc_gpu<float>(M, "lp");
        auto* gs_d = alloc_gpu<float>(M, "gs");
        auto* tile_d = alloc_gpu<__nv_bfloat16>(M * chunk, "tile");
        check_cuda(cudaMemcpyAsync(lbl_d, labels.data(), M * 4, cudaMemcpyHostToDevice, stream_), "ul");
        check_cuda(cudaMemcpyAsync(gs_d, gscale.data(), M * 4, cudaMemcpyHostToDevice, stream_), "ul");
        cuda::launch_chunked_lse_init(lm_d, ls_d, tl_d, M, stream_);
        for (int v0 = 0; v0 < V; v0 += chunk) {
            std::vector<float> sub(M * chunk);
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < chunk; ++c) sub[m * chunk + c] = logits[m * V + v0 + c];
            upload_bf16_vec(tile_d, sub, stream_);
            cuda::launch_chunked_lse_update_bf16(tile_d, lbl_d, lm_d, ls_d, tl_d, M, v0, chunk, stream_);
        }
        cuda::launch_finalize_lse_logp(lm_d, ls_d, tl_d, lse_d, lp_d, M, stream_);
        std::vector<float> lp_gpu(M);
        check_cuda(cudaMemcpyAsync(lp_gpu.data(), lp_d, M * 4, cudaMemcpyDeviceToHost, stream_), "dl");
        check_cuda(cudaStreamSynchronize(stream_), "sy");
        check_cos("chunked_ce_logp", lp_gpu, logp_cpu, 0.9999, 0.01);

        std::vector<float> dlog_gpu(M * V);
        for (int v0 = 0; v0 < V; v0 += chunk) {
            std::vector<float> sub(M * chunk);
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < chunk; ++c) sub[m * chunk + c] = logits[m * V + v0 + c];
            upload_bf16_vec(tile_d, sub, stream_);
            cuda::launch_chunked_softmax_grad_bf16(tile_d, lbl_d, lse_d, gs_d, tile_d, M, v0, chunk, stream_);
            auto dl = download_bf16_vec(tile_d, M * chunk, stream_);
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < chunk; ++c) dlog_gpu[m * V + v0 + c] = dl[m * chunk + c];
        }
        check_cos("chunked_softmax_grad", dlog_gpu, dlogits_cpu, 0.999, 0.01);
        free_gpu(lbl_d); free_gpu(lm_d); free_gpu(ls_d); free_gpu(tl_d);
        free_gpu(lse_d); free_gpu(lp_d); free_gpu(gs_d); free_gpu(tile_d);
    }

    std::cout << "=== CUDA Self-Test Summary: " << passed << " passed, " << failed << " failed ===\n";
    return failed;
}

int CudaTrainer::run_full_model_grad_check(int num_loops) {
    std::cout << "\n=== d2c-train Full 52-Layer Block-Isolated Gradient Descent Verification (K=" << num_loops
              << ", precision=" << weight_precision_name(train_cfg_.base_precision) << ") ===\n";

    float saved_drop = train_cfg_.lora_dropout;
    train_cfg_.lora_dropout = 0.0f;

    // 16-token 2-doc packed SFT batch & 14-token Prefix-Sharing DPO item
    PackedSftBatch sft;
    sft.input_ids = {1, 100, 200, 300, 400, 500, 600, 700, 1, 150, 250, 350, 450, 550, 650, 750};
    sft.labels    = {-100, -100, 300, 400, 500, 600, 700, -100, -100, -100, 350, 450, 550, 650, 750, -100};
    sft.doc_ids   = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    sft.branch_ids.assign(16, 0);
    sft.total_tokens = 16;
    sft.effective_tokens = 16;

    PrefixSharedDpoItem dpo;
    dpo.packed_ids = {1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 610, 710, 810, 910};
    dpo.labels     = {-100, -100, -100, -100, -100, -100, 700, 800, 900, -100, 710, 810, 910, -100};
    dpo.branch_ids = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};
    dpo.prefix_len = 6;
    dpo.chosen_len = 4;
    dpo.rejected_len = 4;
    dpo.has_ref_logp = false;

    std::mt19937 rng(777);
    std::vector<float> init_theta(total_lora_params_, 0.0f);
    for (const auto& s : lora_slots_) {
        float bound = std::sqrt(1.0f / static_cast<float>(s.K));
        std::uniform_real_distribution<float> ud(-bound, bound);
        for (size_t i = 0; i < static_cast<size_t>(s.r) * s.K; ++i) {
            init_theta[s.a_offset + i] = bf16_to_fp32(fp32_to_bf16_rne(ud(rng)));
        }
    }

    auto reset_weights = [&]() {
        check_cuda(cudaMemcpyAsync(d_lora_master_, init_theta.data(), total_lora_params_ * sizeof(float), cudaMemcpyHostToDevice, stream_), "rst_m");
        d2c::cuda::launch_f32_to_bf16(d_lora_master_, d_lora_bf16_, static_cast<int>(total_lora_params_), stream_);
        check_cuda(cudaMemsetAsync(d_lora_m_, 0, total_lora_params_ * sizeof(float), stream_), "rst_am");
        check_cuda(cudaMemsetAsync(d_lora_v_, 0, total_lora_params_ * sizeof(float), stream_), "rst_av");
        opt_step_ = 0;
        check_cuda(cudaStreamSynchronize(stream_), "sy_rst");
    };

    auto mask_grads_to_layers = [&](int l_lo, int l_hi) {
        std::vector<float> g(total_lora_params_);
        check_cuda(cudaMemcpyAsync(g.data(), d_lora_grad_, total_lora_params_ * sizeof(float), cudaMemcpyDeviceToHost, stream_), "dl_mg");
        check_cuda(cudaStreamSynchronize(stream_), "sy_mg");
        for (const auto& s : lora_slots_) {
            if (s.layer_idx < l_lo || s.layer_idx > l_hi) {
                size_t len = static_cast<size_t>(s.r) * s.K + static_cast<size_t>(s.N) * s.r;
                std::fill(g.begin() + s.a_offset, g.begin() + s.a_offset + len, 0.0f);
            }
        }
        check_cuda(cudaMemcpyAsync(d_lora_grad_, g.data(), total_lora_params_ * sizeof(float), cudaMemcpyHostToDevice, stream_), "ul_mg");
    };

    int passed = 0, failed = 0;
    auto test_block_sft = [&](const char* label, int l_lo, int l_hi, float lr) {
        reset_weights();
        double l0 = 0.0, l_last = 0.0;
        for (int st = 0; st < 5; ++st) {
            zero_grad();
            double l = run_sft_microbatch(sft, num_loops, 1.0f, nullptr, false);
            if (st == 0) l0 = l;
            mask_grads_to_layers(l_lo, l_hi);
            optimizer_step(lr);
        }
        l_last = run_sft_microbatch(sft, num_loops, 1.0f, nullptr, true);
        bool ok = std::isfinite(l_last) && l_last < l0 - 0.5;
        std::printf("  [%s] %-34s loss: %.4f -> %.4f (delta=%+.4f)\n",
                    ok ? "PASS" : "FAIL", label, l0, l_last, l_last - l0);
        if (ok) ++passed; else ++failed;
    };

    test_block_sft("SFT Output Block ONLY (L38..51)",    38, 51, 1e-3f);
    test_block_sft("SFT Recurrent Block ONLY (L14..37)", 14, 37, 1e-3f);
    test_block_sft("SFT Input Block ONLY (L0..13)",       0, 13, 1e-3f);
    test_block_sft("SFT Full 52-Layer BPTT (L0..51)",     0, 51, 5e-4f);

    // Prefix-Sharing Tree DPO 5-step convergence (online LoRA-OFF ref!)
    {
        TrainObjective saved_obj = train_cfg_.objective;
        train_cfg_.objective = TrainObjective::DPO;
        reset_weights();
        double l0 = 0.0, l_last = 0.0, m0 = 0.0, m_last = 0.0;
        for (int st = 0; st < 5; ++st) {
            zero_grad();
            double margin = 0.0, acc = 0.0;
            double l = run_dpo_microbatch(dpo, num_loops, 1.0f, &margin, &acc);
            if (st == 0) { l0 = l; m0 = margin; }
            l_last = l; m_last = margin;
            optimizer_step(5e-4f);
        }
        bool ok = std::isfinite(l_last) && l_last < l0 - 0.1 && m_last > m0 + 0.5;
        std::printf("  [%s] %-34s loss: %.4f -> %.4f, margin: %+.3f -> %+.3f\n",
                    ok ? "PASS" : "FAIL", "Prefix-Sharing DPO (L0..51)", l0, l_last, m0, m_last);
        if (ok) ++passed; else ++failed;
        train_cfg_.objective = saved_obj;
    }

    train_cfg_.lora_dropout = saved_drop;
    std::cout << "=== Full-Model Grad Check Summary (K=" << num_loops << "): " << passed << " passed, " << failed << " failed ===\n";
    return failed;
}

} // namespace d2c::train

#endif // D2C_USE_CUDA

#if D2C_USE_CUDA

#include "d2c/engine_cuda.cuh"
#include "d2c/cuda_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>

namespace d2c::cuda {

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS error (") + what + "): code " + std::to_string(static_cast<int>(st)));
    }
}

template <typename T>
T* alloc_gpu_buf(size_t count, const char* name) {
    T* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, count * sizeof(T)), name);
    return ptr;
}

template <typename T>
void free_gpu_buf(T*& ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

} // namespace

CudaInferenceEngine::~CudaInferenceEngine() {
    free_all();
}

void CudaInferenceEngine::free_graphs() {
    for (auto& [k, exec] : decode_graphs_) {
        if (exec) cudaGraphExecDestroy(exec);
    }
    decode_graphs_.clear();
}

void CudaInferenceEngine::free_loop_draft_bufs() {
    for (auto* p : d_draft_bak_conv_) if (p) cudaFree(p);
    for (auto* p : d_draft_bak_ssm_) if (p) cudaFree(p);
    for (auto* p : d_verify_snap_conv_) if (p) cudaFree(p);
    for (auto* p : d_verify_snap_ssm_) if (p) cudaFree(p);
    d_draft_bak_conv_.clear();
    d_draft_bak_ssm_.clear();
    d_verify_snap_conv_.clear();
    d_verify_snap_ssm_.clear();
    k1_gdp_cache_slots_.clear();
    max_spec_tokens_ = 0;
    max_spec_batch_ = 1;
    total_snap_slots_ = 0;
    active_snap_stride_ = 0;
    for (int i = 0; i < kCopyPtrSlots; ++i) {
        free_gpu_buf(d_copy_ptrs_[i]);
        if (h_copy_ptrs_pinned_[i]) { cudaFreeHost(h_copy_ptrs_pinned_[i]); h_copy_ptrs_pinned_[i] = nullptr; }
    }
}

void CudaInferenceEngine::free_paged_aux_bufs() {
    for (auto* p : d_gdp_ckpt_conv_) if (p) cudaFree(p);
    for (auto* p : d_gdp_ckpt_ssm_) if (p) cudaFree(p);
    for (auto* p : d_gdp_ckpt_ssm_scale_) if (p) cudaFree(p);
    for (auto* p : h_swap_k_) if (p) cudaFreeHost(p);
    for (auto* p : h_swap_v_) if (p) cudaFreeHost(p);
    for (auto* p : h_swap_k_fp8_) if (p) cudaFreeHost(p);
    for (auto* p : h_swap_v_fp8_) if (p) cudaFreeHost(p);
    for (auto* p : h_swap_k_sc_) if (p) cudaFreeHost(p);
    for (auto* p : h_swap_v_sc_) if (p) cudaFreeHost(p);
    d_gdp_ckpt_conv_.clear();
    d_gdp_ckpt_ssm_.clear();
    d_gdp_ckpt_ssm_scale_.clear();
    h_swap_k_.clear();
    h_swap_v_.clear();
    h_swap_k_fp8_.clear();
    h_swap_v_fp8_.clear();
    h_swap_k_sc_.clear();
    h_swap_v_sc_.clear();
    num_gdp_checkpoints_ = 0;
    num_host_swap_blocks_ = 0;
}

void CudaInferenceEngine::free_caches() {
    free_graphs();
    free_loop_draft_bufs();
    free_paged_aux_bufs();
    free_gpu_buf(d_block_tables_);
    max_blocks_per_seq_ = 0;
    num_kv_blocks_ = 0;
    for (auto* p : d_k_caches_) if (p) cudaFree(p);
    for (auto* p : d_v_caches_) if (p) cudaFree(p);
    for (auto* p : d_k_caches_fp8_) if (p) cudaFree(p);
    for (auto* p : d_v_caches_fp8_) if (p) cudaFree(p);
    for (auto* p : d_k_scales_) if (p) cudaFree(p);
    for (auto* p : d_v_scales_) if (p) cudaFree(p);
    for (auto* p : d_gdp_conv_) if (p) cudaFree(p);
    for (auto* p : d_gdp_ssm_)  if (p) cudaFree(p);
    for (auto* p : d_gdp_ssm_fp16_)  if (p) cudaFree(p);
    for (auto* p : d_gdp_ssm_scale_) if (p) cudaFree(p);
    for (auto* p : d_k_bbox_)        if (p) cudaFree(p);
    for (auto& [k, p] : d_last_loop_stash_) if (p) cudaFree(p);
    d_k_caches_.clear();
    d_v_caches_.clear();
    d_k_caches_fp8_.clear();
    d_v_caches_fp8_.clear();
    d_k_scales_.clear();
    d_v_scales_.clear();
    d_gdp_conv_.clear();
    d_gdp_ssm_.clear();
    d_gdp_ssm_fp16_.clear();
    d_gdp_ssm_scale_.clear();
    d_k_bbox_.clear();
    d_last_loop_stash_.clear();
    h_block_tables_.clear();
    swapped_gdp_states_.clear();
}

void CudaInferenceEngine::free_lora_gpu_bufs() {
    for (auto& [id, ad] : lora_adapters_) {
        for (auto& l : ad.layers) {
            for (int p = 0; p < kLoraProjTypes; ++p) {
                if (l.d_A[p]) { cudaFree(l.d_A[p]); l.d_A[p] = nullptr; }
                if (l.d_B[p]) { cudaFree(l.d_B[p]); l.d_B[p] = nullptr; }
            }
        }
    }
    lora_adapters_.clear();
    for (auto* tbl : d_lora_A_tbl_) if (tbl) cudaFree(tbl);
    for (auto* tbl : d_lora_B_tbl_) if (tbl) cudaFree(tbl);
    d_lora_A_tbl_.clear();
    d_lora_B_tbl_.clear();
    free_gpu_buf(d_lora_ranks_);
    free_gpu_buf(d_lora_scales_);
    lora_max_rank_ = 0;
    lora_num_slots_ = 0;
}

void CudaInferenceEngine::free_all() {
    free_caches();
    free_lora_gpu_bufs();
    free_gpu_buf(d_token_adapter_ids_);
    free_gpu_buf(d_lora_mid_);
    free_gpu_buf(d_hidden_);
    free_gpu_buf(d_input_h_);
    free_gpu_buf(d_state_);
    free_gpu_buf(d_loop_in_);
    free_gpu_buf(d_normed_);
    free_gpu_buf(d_mixer_out_);
    free_gpu_buf(d_adapter_);
    free_gpu_buf(d_su_logits_);
    free_gpu_buf(d_layer_arena_a_);
    free_gpu_buf(d_layer_arena_b_);
    d_mlp_mid_ = d_gdp_proj_ = d_qkv_ = nullptr;
    d_gdp_core_ = d_attn_out_ = nullptr;
    free_gpu_buf(d_gdp_conv_out_);
    free_gpu_buf(d_gdp_normed_);
    free_gpu_buf(d_attn_split_out_);
    free_gpu_buf(d_attn_split_lse_);
    free_gpu_buf(d_last_hidden_);
    free_gpu_buf(d_logits_bf16_);
    free_gpu_buf(d_logits_f32_);
    free_gpu_buf(d_argmax_ids_);
    free_gpu_buf(d_step_meta_);
    d_token_ids_ = d_token_seq_idx_ = d_token_pos_ = d_token_loops_ = nullptr;
    d_cond_rows_ = d_seq_starts_ = d_seq_slots_ = nullptr;
    step_meta_ints_ = 0;
    for (int i = 0; i < kStepMetaSlots; ++i) {
        if (step_meta_ev_[i]) { cudaEventDestroy(step_meta_ev_[i]); step_meta_ev_[i] = nullptr; }
        step_meta_in_flight_[i] = false;
        if (h_step_meta_pinned_[i]) { cudaFreeHost(h_step_meta_pinned_[i]); h_step_meta_pinned_[i] = nullptr; }
    }
    if (h_argmax_pinned_) { cudaFreeHost(h_argmax_pinned_); h_argmax_pinned_ = nullptr; }
    if (h_embed_stage_pinned_) { cudaFreeHost(h_embed_stage_pinned_); h_embed_stage_pinned_ = nullptr; }
    embed_stage_cap_ = 0;
    free_gpu_buf(d_chunk_tok0_);
    free_gpu_buf(d_chunk_len_);
    free_gpu_buf(d_seq_chunk_starts_);
    free_gpu_buf(d_gdp_wy_W_);
    free_gpu_buf(d_gdp_wy_U_);
    free_gpu_buf(d_gdp_wy_K_norm_);
    free_gpu_buf(d_gdp_wy_Q_norm_);
    free_gpu_buf(d_gdp_wy_A_raw_);
    free_gpu_buf(d_gdp_wy_M_raw_);
    free_gpu_buf(d_gdp_wy_G_);
    free_gpu_buf(d_gdp_wy_H_);
    max_chunks_ = 0;
    free_gpu_buf(d_gemm_a_f32_);
    free_gpu_buf(d_gemm_b_f32_);
    free_gpu_buf(d_gemm_c_f32_);
    free_gpu_buf(d_gemm_a_f16_);
    free_gpu_buf(d_gemm_b_dequant_);
    free_gpu_buf(d_gemm_c_f16_);
    free_gpu_buf(d_gemm_a_fp8_);
    free_gpu_buf(d_gemm_a_scale_);
    free_gpu_buf(d_one_f32_);
    free_gpu_buf(d_x_rot_);
    free_gpu_buf(d_i8_a_);
    free_gpu_buf(d_i8_a_scales_);
    free_gpu_buf(d_i8_b_);
    free_gpu_buf(d_i8_b_scales_);
    free_gpu_buf(d_i32_c_);
    free_gpu_buf(d_gdp_packed_kq_);
    free_gpu_buf(d_marlin_split_k_);
    free_gpu_buf(d_sparse_active_k_);
    free_gpu_buf(d_sparse_active_v_);
    free_gpu_buf(d_sparse_nnz_);
    free_gpu_buf(d_samp_temps_);
    free_gpu_buf(d_samp_top_ps_);
    free_gpu_buf(d_samp_top_ks_);
    free_gpu_buf(d_samp_seeds_);
    for (int i = 0; i < 2; ++i) {
        free_gpu_buf(d_swap_stage_[i]);
        if (h_swap_stage_pinned_[i]) { cudaFreeHost(h_swap_stage_pinned_[i]); h_swap_stage_pinned_[i] = nullptr; }
        free_gpu_buf(d_swap_blk_ids_[i]);
        if (swap_chunk_ev_[i]) { cudaEventDestroy(swap_chunk_ev_[i]); swap_chunk_ev_[i] = nullptr; }
    }
    swap_stage_bytes_ = 0;
    swap_blk_ids_cap_ = 0;
    free_gpu_buf(d_sparse_blk_scores_);
    free_gpu_buf(d_sparse_blk_indices_);
    free_gpu_buf(d_touched_blks_);
    free_gpu_buf(d_touched_lens_);
    sparse_blk_scores_cap_ = sparse_blk_indices_cap_ = 0;
    touched_cap_ = num_touched_blks_ = 0;
    if (swap_ev_) { cudaEventDestroy(swap_ev_); swap_ev_ = nullptr; }
    if (swap_stream_) { cudaStreamDestroy(swap_stream_); swap_stream_ = nullptr; }
    for (auto& [k, p] : fp8_lt_plans_) {
        if (p.lc) cublasLtMatrixLayoutDestroy(p.lc);
        if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
        if (p.la) cublasLtMatrixLayoutDestroy(p.la);
        if (p.desc) cublasLtMatmulDescDestroy(p.desc);
    }
    fp8_lt_plans_.clear();
    for (auto& [k, p] : sm120_lt_plans_) {
        if (p.lc) cublasLtMatrixLayoutDestroy(p.lc);
        if (p.lb) cublasLtMatrixLayoutDestroy(p.lb);
        if (p.la) cublasLtMatrixLayoutDestroy(p.la);
        if (p.desc) cublasLtMatmulDescDestroy(p.desc);
    }
    sm120_lt_plans_.clear();
    for (auto& [src_p, swiz_p] : sm120_swiz_scales_) {
        if (swiz_p) cudaFree(swiz_p);
    }
    sm120_swiz_scales_.clear();
    for (auto& [src_p, cw] : sm120_adapter_mxfp8_) {
        if (cw.d_q) cudaFree(cw.d_q);
        if (cw.d_sc) cudaFree(cw.d_sc);
    }
    sm120_adapter_mxfp8_.clear();
    for (auto& [src_p, t_p] : fp8_col_t_cache_) {
        if (t_p) cudaFree(t_p);
    }
    fp8_col_t_cache_.clear();
    free_gpu_buf(d_sm120_x_q_);
    free_gpu_buf(d_sm120_x_sc_);
    free_gpu_buf(d_sm120_w_sc_);
    free_gpu_buf(d_sm120_y_pad_);
    sm120_x_q_cap_ = sm120_x_sc_cap_ = sm120_w_sc_cap_ = sm120_y_pad_cap_ = 0;
    gemm_a_f32_cap_ = gemm_b_f32_cap_ = gemm_c_f32_cap_ = 0;
    gemm_a_f16_cap_ = gemm_b_dequant_cap_ = gemm_c_f16_cap_ = gemm_a_fp8_cap_ = x_rot_cap_ = 0;
    i8_a_cap_ = i8_a_scales_cap_ = i8_b_cap_ = i8_b_scales_cap_ = i32_c_cap_ = gdp_packed_kq_cap_ = marlin_split_k_cap_ = 0;
    weights_.free_gpu();
    if (d_cublas_ws_) { cudaFree(d_cublas_ws_); d_cublas_ws_ = nullptr; }
    if (cublas_lt_) { cublasLtDestroy(cublas_lt_); cublas_lt_ = nullptr; }
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
}

void CudaInferenceEngine::alloc_caches() {
    free_caches();
    attn_cache_map_.assign(cfg_.num_hidden_layers, std::vector<int>(max_loops_, -1));
    gdp_cache_map_.assign(cfg_.num_hidden_layers, std::vector<int>(max_loops_, -1));

    num_attn_cache_layers_ = 0;
    num_gdp_state_layers_ = 0;
    const int kv_size = cfg_.num_key_value_heads * cfg_.head_dim;

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
        if (cfg_.layer_types[i] == LayerType::FullAttention) {
            if (is_rec && kv_mode_ == RecurrentKvCacheMode::PerLoop) {
                for (int l = 0; l < max_loops_; ++l) {
                    attn_cache_map_[i][l] = num_attn_cache_layers_++;
                }
            } else {
                int idx = num_attn_cache_layers_++;
                for (int l = 0; l < max_loops_; ++l) attn_cache_map_[i][l] = idx;
                if (is_rec && kv_mode_ == RecurrentKvCacheMode::LastLoop) {
                    // Active Row Compaction eliminates last_loop_stash for forward_batch/decode_greedy;
                    // keep only a tiny 32-token fallback buffer for mixed-K batched verify.
                    d_last_loop_stash_[i] = alloc_gpu_buf<__nv_bfloat16>(
                        static_cast<size_t>(std::min(max_tokens_, 32)) * 2 * kv_size, "last_loop_stash");
                }
            }
        } else if (cfg_.layer_types[i] == LayerType::LinearAttention) {
            if (is_rec) {
                for (int l = 0; l < max_loops_; ++l) {
                    gdp_cache_map_[i][l] = num_gdp_state_layers_++;
                }
            } else {
                int idx = num_gdp_state_layers_++;
                for (int l = 0; l < max_loops_; ++l) gdp_cache_map_[i][l] = idx;
            }
        }
    }

    max_blocks_per_seq_ = (max_ctx_ + kKvBlockSize - 1) / kKvBlockSize;
    num_kv_blocks_ = (kv_blocks_override_ > 0) ? kv_blocks_override_ : (max_batch_ * max_blocks_per_seq_);
    const size_t kv_elems = static_cast<size_t>(num_kv_blocks_) * kKvBlockSize * kv_size;
    if (kv_prec_ != KvPrecision::BF16) {
        const size_t k_bytes = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H)
                                   ? kv_elems : (kv_elems / 2);
        const size_t v_bytes = (kv_prec_ == KvPrecision::FP8_E4M3) ? kv_elems : (kv_elems / 2);
        const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
        const size_t sc_elems = static_cast<size_t>(num_kv_blocks_) * kKvBlockSize * cfg_.num_key_value_heads * sc_mult;
        d_k_caches_fp8_.resize(num_attn_cache_layers_, nullptr);
        d_v_caches_fp8_.resize(num_attn_cache_layers_, nullptr);
        d_k_scales_.resize(num_attn_cache_layers_, nullptr);
        d_v_scales_.resize(num_attn_cache_layers_, nullptr);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            d_k_caches_fp8_[i] = alloc_gpu_buf<uint8_t>(k_bytes, "k_cache_quant");
            d_v_caches_fp8_[i] = alloc_gpu_buf<uint8_t>(v_bytes, "v_cache_quant");
            d_k_scales_[i] = alloc_gpu_buf<float>(sc_elems, "k_scales");
            d_v_scales_[i] = alloc_gpu_buf<float>(sc_elems, "v_scales");
        }
    } else {
        d_k_caches_.resize(num_attn_cache_layers_, nullptr);
        d_v_caches_.resize(num_attn_cache_layers_, nullptr);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            d_k_caches_[i] = alloc_gpu_buf<__nv_bfloat16>(kv_elems, "k_cache");
            d_v_caches_[i] = alloc_gpu_buf<__nv_bfloat16>(kv_elems, "v_cache");
        }
    }

    // Initialize default identity block table so contiguous-slot callers work seamlessly
    d_block_tables_ = alloc_gpu_buf<int32_t>(static_cast<size_t>(max_batch_) * max_blocks_per_seq_, "block_tables");
    h_block_tables_.assign(static_cast<size_t>(max_batch_) * max_blocks_per_seq_, 0);
    for (int s = 0; s < max_batch_; ++s) {
        for (int b = 0; b < max_blocks_per_seq_; ++b) {
            int blk = s * max_blocks_per_seq_ + b;
            h_block_tables_[static_cast<size_t>(s) * max_blocks_per_seq_ + b] = (blk < num_kv_blocks_) ? blk : 0;
        }
    }
    cudaMemcpyAsync(d_block_tables_, h_block_tables_.data(), h_block_tables_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3) {
        const size_t bbox_elems = static_cast<size_t>(num_kv_blocks_) * cfg_.num_key_value_heads * 2ULL * cfg_.head_dim;
        d_k_bbox_.resize(num_attn_cache_layers_, nullptr);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            d_k_bbox_[i] = alloc_gpu_buf<uint16_t>(bbox_elems, "k_bbox_half");
        }
    }

    const size_t conv_elems = static_cast<size_t>(max_batch_) * cfg_.gdp_conv_dim() * (cfg_.linear_conv_kernel_dim - 1);
    const size_t ssm_elems = static_cast<size_t>(max_batch_) * cfg_.linear_num_value_heads *
                             cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t ssm_sc_elems = static_cast<size_t>(max_batch_) * cfg_.linear_num_value_heads;
    d_gdp_conv_.resize(num_gdp_state_layers_, nullptr);
    if (use_ssm_fp16_) {
        d_gdp_ssm_fp16_.resize(num_gdp_state_layers_, nullptr);
        d_gdp_ssm_scale_.resize(num_gdp_state_layers_, nullptr);
        for (int i = 0; i < num_gdp_state_layers_; ++i) {
            d_gdp_conv_[i] = alloc_gpu_buf<__nv_bfloat16>(conv_elems, "gdp_conv");
            d_gdp_ssm_fp16_[i] = alloc_gpu_buf<uint16_t>(ssm_elems, "gdp_ssm_fp16");
            d_gdp_ssm_scale_[i] = alloc_gpu_buf<float>(ssm_sc_elems, "gdp_ssm_scale");
        }
    } else {
        d_gdp_ssm_.resize(num_gdp_state_layers_, nullptr);
        for (int i = 0; i < num_gdp_state_layers_; ++i) {
            d_gdp_conv_[i] = alloc_gpu_buf<__nv_bfloat16>(conv_elems, "gdp_conv");
            d_gdp_ssm_[i] = alloc_gpu_buf<float>(ssm_elems, "gdp_ssm");
        }
    }
    // Pre-allocate Marlin v5 split-K & Q5H rotation scratch buffers upfront so CUDA Graph
    // capture never reallocates them mid-graph (prevents stale graph pointers).
    // Short prefill slices up to 32 tokens use all 32 Marlin rows even with a smaller max_batch.
    const size_t split_k_init = static_cast<size_t>(8) * 32 * 5120;
    if (split_k_init > marlin_split_k_cap_) {
        if (d_marlin_split_k_) cudaFree(d_marlin_split_k_);
        d_marlin_split_k_ = alloc_gpu_buf<float>(split_k_init, "marlin_split_k");
        marlin_split_k_cap_ = split_k_init;
    }
    const size_t x_rot_init = static_cast<size_t>(std::max(max_batch_, 32)) * std::max(cfg_.intermediate_size, 12288);
    if (x_rot_init > x_rot_cap_) {
        if (d_x_rot_) cudaFree(d_x_rot_);
        d_x_rot_ = alloc_gpu_buf<__nv_bfloat16>(x_rot_init, "x_rot");
        x_rot_cap_ = x_rot_init;
    }

    // Ada (SM89, 72 MiB L2) / Blackwell (SM120a, 96 MiB L2) cudaAccessPolicyWindow L2 Persistence!
    // Pins the hottest recurrent attention KV cache buffer in L2 (hitProp=Persisting, missProp=Streaming)
    // so K=4 last_loop re-reads stay L2-resident while bulk weights stream without thrashing L2.
    {
        int dev = 0, max_persist = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        if (max_persist > 0 && !d_k_caches_fp8_.empty()) {
            const size_t pin_bytes = std::min<size_t>(static_cast<size_t>(max_persist), 80ULL * 1024 * 1024);
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes) == cudaSuccess) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr = static_cast<void*>(d_k_caches_fp8_[0]);
                attr.accessPolicyWindow.num_bytes = std::min<size_t>(pin_bytes, 64ULL * 1024 * 1024);
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
        }
    }
    reset_states();
}

void CudaInferenceEngine::reset_states() {
    const int kv_size = cfg_.num_key_value_heads * cfg_.head_dim;
    if (kv_prec_ != KvPrecision::BF16) {
        const size_t full_bytes = static_cast<size_t>(num_kv_blocks_) * kKvBlockSize * kv_size * sizeof(uint8_t);
        const size_t k_bytes = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H)
                                   ? full_bytes : (full_bytes / 2);
        const size_t v_bytes = (kv_prec_ == KvPrecision::FP8_E4M3) ? full_bytes : (full_bytes / 2);
        const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
        const size_t sc_bytes = static_cast<size_t>(num_kv_blocks_) * kKvBlockSize * cfg_.num_key_value_heads * sc_mult * sizeof(float);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            cudaMemsetAsync(d_k_caches_fp8_[i], 0, k_bytes, stream_);
            cudaMemsetAsync(d_v_caches_fp8_[i], 0, v_bytes, stream_);
            cudaMemsetAsync(d_k_scales_[i], 0, sc_bytes, stream_);
            cudaMemsetAsync(d_v_scales_[i], 0, sc_bytes, stream_);
        }
    } else {
        const size_t kv_bytes = static_cast<size_t>(num_kv_blocks_) * kKvBlockSize * kv_size * sizeof(__nv_bfloat16);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            cudaMemsetAsync(d_k_caches_[i], 0, kv_bytes, stream_);
            cudaMemsetAsync(d_v_caches_[i], 0, kv_bytes, stream_);
        }
    }
    const size_t conv_bytes = static_cast<size_t>(max_batch_) * cfg_.gdp_conv_dim() *
                              (cfg_.linear_conv_kernel_dim - 1) * sizeof(__nv_bfloat16);
    const size_t ssm_elems = static_cast<size_t>(max_batch_) * cfg_.linear_num_value_heads *
                             cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t ssm_sc_bytes = static_cast<size_t>(max_batch_) * cfg_.linear_num_value_heads * sizeof(float);
    for (int i = 0; i < num_gdp_state_layers_; ++i) {
        cudaMemsetAsync(d_gdp_conv_[i], 0, conv_bytes, stream_);
        if (use_ssm_fp16_) {
            cudaMemsetAsync(d_gdp_ssm_fp16_[i], 0, ssm_elems * sizeof(uint16_t), stream_);
            cudaMemsetAsync(d_gdp_ssm_scale_[i], 0, ssm_sc_bytes, stream_);
        } else {
            cudaMemsetAsync(d_gdp_ssm_[i], 0, ssm_elems * sizeof(float), stream_);
        }
    }
    cudaStreamSynchronize(stream_);
}

void CudaInferenceEngine::offload_embed_to_cpu() {
    if (!weights_.d_embed_tokens) return;
    free_graphs();
    weights_.offload_embed_to_cpu(stream_);
    const size_t need = static_cast<size_t>(std::max(max_tokens_, max_batch_)) * cfg_.hidden_size;
    if (need > embed_stage_cap_) {
        if (h_embed_stage_pinned_) cudaFreeHost(h_embed_stage_pinned_);
        check_cuda(cudaMallocHost(&h_embed_stage_pinned_, need * sizeof(uint16_t)), "h_embed_stage_pinned");
        embed_stage_cap_ = need;
    }
}

int32_t* CudaInferenceEngine::acquire_step_meta_buf(int& out_slot) {
    out_slot = step_meta_ping_;
    step_meta_ping_ = (step_meta_ping_ + 1) % kStepMetaSlots;
    if (step_meta_in_flight_[out_slot]) {
        cudaEventSynchronize(step_meta_ev_[out_slot]);
        step_meta_in_flight_[out_slot] = false;
    }
    return h_step_meta_pinned_[out_slot];
}

void CudaInferenceEngine::upload_step_meta_buf(int slot_idx) {
    cudaMemcpyAsync(d_step_meta_, h_step_meta_pinned_[slot_idx],
                    step_meta_ints_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(step_meta_ev_[slot_idx], stream_);
    step_meta_in_flight_[slot_idx] = true;
}

void CudaInferenceEngine::stage_cpu_embeddings(const int32_t* h_tokens, int T) {
    if (weights_.d_embed_tokens != nullptr || weights_.h_embed_tokens_pinned == nullptr || T <= 0) return;
    const int H = cfg_.hidden_size;
    const int V = cfg_.vocab_size;
    const size_t need = static_cast<size_t>(T) * H;
    if (need > embed_stage_cap_) {
        if (h_embed_stage_pinned_) cudaFreeHost(h_embed_stage_pinned_);
        check_cuda(cudaMallocHost(&h_embed_stage_pinned_, need * sizeof(uint16_t)), "h_embed_stage_pinned");
        embed_stage_cap_ = need;
    }
    if (T > 32) {
        // Ensure any prior pipelined chunk's embed H2D DMA has finished before overwriting staging buffer
        cudaStreamSynchronize(stream_);
    }
    for (int t = 0; t < T; ++t) {
        int id = h_tokens[t];
        if (id < 0 || id >= V) id = 0;
        std::memcpy(h_embed_stage_pinned_ + static_cast<size_t>(t) * H,
                    weights_.h_embed_tokens_pinned + static_cast<size_t>(id) * H,
                    static_cast<size_t>(H) * sizeof(uint16_t));
    }
    cudaMemcpyAsync(d_hidden_, h_embed_stage_pinned_,
                    need * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
}

void CudaInferenceEngine::set_kv_mode(RecurrentKvCacheMode kv_mode) {
    if (kv_mode_ == kv_mode) {
        reset_states();
        return;
    }
    kv_mode_ = kv_mode;
    alloc_caches();
}

void CudaInferenceEngine::set_ssm_fp16(bool enabled) {
    if (use_ssm_fp16_ == enabled) {
        reset_states();
        return;
    }
    use_ssm_fp16_ = enabled;
    alloc_caches();
}

void CudaInferenceEngine::set_kv_top_blocks(int top_blocks) {
    top_blocks = std::max(0, top_blocks);
    if (kv_top_blocks_ == top_blocks) return;
    free_graphs();
    kv_top_blocks_ = top_blocks;
    if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3 && d_k_bbox_.empty() && num_kv_blocks_ > 0) {
        const size_t bbox_elems = static_cast<size_t>(num_kv_blocks_) * cfg_.num_key_value_heads * 2ULL * cfg_.head_dim;
        d_k_bbox_.resize(num_attn_cache_layers_, nullptr);
        for (int i = 0; i < num_attn_cache_layers_; ++i) {
            d_k_bbox_[i] = alloc_gpu_buf<uint16_t>(bbox_elems, "k_bbox_half");
            cudaMemsetAsync(d_k_bbox_[i], 0, bbox_elems * sizeof(uint16_t), stream_);
        }
        const int num_sel = 2 + kv_top_blocks_ + 16;
        const size_t need_sc = static_cast<size_t>(max_batch_) * cfg_.num_key_value_heads * max_blocks_per_seq_;
        const size_t need_idx = static_cast<size_t>(max_batch_) * cfg_.num_key_value_heads * std::max(num_sel, 256);
        if (need_sc > sparse_blk_scores_cap_) {
            free_gpu_buf(d_sparse_blk_scores_);
            d_sparse_blk_scores_ = alloc_gpu_buf<float>(need_sc, "sparse_blk_scores");
            sparse_blk_scores_cap_ = need_sc;
        }
        if (need_idx > sparse_blk_indices_cap_) {
            free_gpu_buf(d_sparse_blk_indices_);
            d_sparse_blk_indices_ = alloc_gpu_buf<int32_t>(need_idx, "sparse_blk_indices");
            sparse_blk_indices_cap_ = need_idx;
        }
    } else if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3) {
        const int num_sel = 2 + kv_top_blocks_ + 16;
        const size_t need_idx = static_cast<size_t>(max_batch_) * cfg_.num_key_value_heads * num_sel;
        if (need_idx > sparse_blk_indices_cap_) {
            free_gpu_buf(d_sparse_blk_indices_);
            d_sparse_blk_indices_ = alloc_gpu_buf<int32_t>(need_idx, "sparse_blk_indices");
            sparse_blk_indices_cap_ = need_idx;
        }
    }
}

void CudaInferenceEngine::stage_touched_kv_blocks(
    const std::vector<int>& slots, const std::vector<int>& past_lens, const std::vector<int>& seq_lens) {
    num_touched_blks_ = 0;
    if (kv_top_blocks_ <= 0 || kv_prec_ != KvPrecision::FP8_E4M3 || d_k_bbox_.empty()) return;
    std::vector<int32_t> blks, lens;
    for (size_t i = 0; i < slots.size(); ++i) {
        const int slot = slots[i];
        const int p0 = past_lens[i];
        const int p1 = p0 + seq_lens[i];
        if (p1 <= p0) continue;
        const int b0 = p0 >> 5;
        const int b1 = (p1 - 1) >> 5;
        for (int b = b0; b <= b1; ++b) {
            if (b >= max_blocks_per_seq_) break;
            int32_t phys = h_block_tables_[static_cast<size_t>(slot) * max_blocks_per_seq_ + b];
            int32_t vlen = std::min(32, p1 - b * 32);
            blks.push_back(phys);
            lens.push_back(vlen);
        }
    }
    num_touched_blks_ = static_cast<int>(blks.size());
    if (num_touched_blks_ <= 0) return;
    if (num_touched_blks_ > touched_cap_) {
        free_gpu_buf(d_touched_blks_);
        free_gpu_buf(d_touched_lens_);
        touched_cap_ = std::max(num_touched_blks_, 256);
        d_touched_blks_ = alloc_gpu_buf<int32_t>(touched_cap_, "touched_blks");
        d_touched_lens_ = alloc_gpu_buf<int32_t>(touched_cap_, "touched_lens");
    }
    cudaMemcpyAsync(d_touched_blks_, blks.data(), num_touched_blks_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_touched_lens_, lens.data(), num_touched_blks_ * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
}

void CudaInferenceEngine::rebuild_all_kv_bboxes(int slot, int seq_len) {
    if (kv_prec_ != KvPrecision::FP8_E4M3 || d_k_bbox_.empty() || seq_len <= 0) return;
    stage_touched_kv_blocks({slot}, {0}, {seq_len});
    if (num_touched_blks_ <= 0) return;
    for (int l = 0; l < num_attn_cache_layers_; ++l) {
        launch_nope_update_kv_bbox_fp8(
            d_k_caches_fp8_[l], d_k_scales_[l], d_k_bbox_[l],
            d_touched_blks_, d_touched_lens_, num_touched_blks_,
            cfg_.num_key_value_heads, stream_);
    }
    cudaStreamSynchronize(stream_);
    num_touched_blks_ = 0;
}

void CudaInferenceEngine::init(
    const std::string& model_dir,
    RecurrentKvCacheMode kv_mode,
    int max_batch,
    int max_ctx,
    int max_tokens_per_step,
    int max_loops,
    bool sm75_fp16_gemm,
    WeightPrecision weight_prec,
    KvPrecision kv_prec,
    int kv_blocks_override) {
    free_all();

    cfg_ = Dory2Config::load_from_dir(model_dir);
    kv_mode_ = kv_mode;
    weight_prec_ = weight_prec;
    kv_prec_ = kv_prec;
    max_batch_ = max_batch;
    max_ctx_ = max_ctx;
    // Round scratch activation rows up to multiple of 128 so SM120a direct_c & TMA alignment
    // work for EVERY prompt length (not just M % 128 == 0!), eliminating 10 ms post-GEMM copy kernels!
    max_tokens_ = ((std::max(max_tokens_per_step, 1) + 127) / 128) * 128;
    max_loops_ = std::min(max_loops, cfg_.n_recurrent_loops);
    kv_blocks_override_ = kv_blocks_override;
    last_stateful_layer_ = -1;
    for (int i = cfg_.num_hidden_layers - 1; i >= 0; --i) {
        if (cfg_.layer_types[i] == LayerType::LinearAttention ||
            cfg_.layer_types[i] == LayerType::FullAttention) {
            last_stateful_layer_ = i;
            break;
        }
    }

    check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
    check_cuda(cudaStreamCreateWithFlags(&swap_stream_, cudaStreamNonBlocking), "swap_stream");
    check_cuda(cudaEventCreateWithFlags(&swap_ev_, cudaEventDisableTiming), "swap_ev");
    for (int i = 0; i < 2; ++i) {
        check_cuda(cudaEventCreateWithFlags(&swap_chunk_ev_[i], cudaEventDisableTiming), "swap_chunk_ev");
    }
    int dev = 0, cc_major = 8, cc_minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    use_fp16_gemm_fallback_ = (cc_major < 8) && sm75_fp16_gemm;
    use_fp32_gemm_fallback_ = (cc_major < 8) && !sm75_fp16_gemm;
    use_fp8_tc_gemm_ = (cc_major > 8) || (cc_major == 8 && cc_minor >= 9);
    use_sm120_fp4_tc_ = (cc_major >= 12);

    check_cublas(cublasCreate(&cublas_), "cublasCreate");
    check_cublas(cublasLtCreate(&cublas_lt_), "cublasLtCreate");
    check_cublas(cublasSetStream(cublas_, stream_), "cublasSetStream");
    // 32 MiB cuBLAS/cuBLASLt workspace on Ada/Hopper/Blackwell unlocks fastest persistent TC kernels!
    cublas_ws_bytes_ = use_fp8_tc_gemm_ ? (32ULL * 1024 * 1024) : (8ULL * 1024 * 1024);
    check_cuda(cudaMalloc(&d_cublas_ws_, cublas_ws_bytes_), "cublas_ws");
    check_cublas(cublasSetWorkspace(cublas_, d_cublas_ws_, cublas_ws_bytes_), "cublasSetWorkspace");
    {
        const char* ev = std::getenv("D2C_SM120_FP4_TC");
        if (ev && ev[0] == '0') use_sm120_fp4_tc_ = false;
    }
    // Auto-enable L2-Resident Sub-Waved 4-Stage Parallel WY Tensor-Core GDP Prefill on SM80+ >=20 GiB GPUs!
    // Beats sequential GDP on both BF16 (207 ms vs 215 ms) and Q5H (162 ms vs 173 ms) with only 41 MiB workspace!
    {
        cudaDeviceProp prop{};
        size_t tot_vram = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.totalGlobalMem : 0;
        use_wy_gdp_ = (cc_major >= 8 && tot_vram >= (20ULL << 30));
        const char* ev = std::getenv("D2C_WY_GDP");
        if (ev) use_wy_gdp_ = (ev[0] != '0');
    }
    // On high-SM GPUs (>= 80 SMs: Ada/Blackwell), enable Pre-Packed K,Q + Zero-Barrier 1-Warp V-Split
    // GDP Prefill (768 warps across 188 SMs vs 96 blocks -> eliminates 2,048 barriers/chunk & 41.6% GPU bottleneck!).
    {
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        use_gdp_prepack_ = (sm_count >= 80);
        const char* ev = std::getenv("D2C_GDP_PREPACK");
        if (ev) use_gdp_prepack_ = (ev[0] != '0');
    }

    SafetensorsStore store;
    store.open(model_dir);
    weights_.load_bf16_from_safetensors(store, cfg_, stream_);

    if (weight_prec_ == WeightPrecision::FP8 && !weights_.has_quantized_weights) {
        weights_.quantize_linear_weights_fp8(stream_);
    } else if ((weight_prec_ == WeightPrecision::Q5H ||
                weight_prec_ == WeightPrecision::Q5H_HQ ||
                weight_prec_ == WeightPrecision::Q4H) &&
               !weights_.has_quantized_weights) {
        weights_.quantize_linear_weights_q5h(
            weight_prec_ == WeightPrecision::Q5H_HQ, stream_,
            weight_prec_ == WeightPrecision::Q4H);
    } else if (weight_prec_ == WeightPrecision::BF16 && !weights_.has_quantized_weights) {
        // Column-major [K, N] BF16 mlp_down_proj (0 extra VRAM, 100% bit-exact lossless sparse AXPY!)
        weights_.prepare_sparse_mlp_down_bf16(stream_);
    }
    // Tiny (3.0 MiB) GPU-side sparse index compaction buffers up to B=32 (100% CUDA Graph safe)
    d_sparse_active_k_ = alloc_gpu_buf<int32_t>(32ULL * cfg_.intermediate_size, "sparse_active_k");
    d_sparse_active_v_ = alloc_gpu_buf<float>(32ULL * cfg_.intermediate_size, "sparse_active_v");
    d_sparse_nnz_      = alloc_gpu_buf<int32_t>(32, "sparse_nnz");
    if (weights_.has_quantized_weights) {
        // Pre-allocate scratch for M>=5 quantized GEMM (zero cudaMalloc during CUDA Graph capture!)
        if (use_fp8_tc_gemm_) {
            gemm_a_fp8_cap_ = static_cast<size_t>(std::max(max_tokens_, std::max(max_batch_, 8))) *
                              std::max(cfg_.intermediate_size, cfg_.gdp_in_proj_dim());
            d_gemm_a_fp8_ = alloc_gpu_buf<uint8_t>(gemm_a_fp8_cap_, "gemm_a_fp8");
            // 2 floats: [0] = final FP8 tensor scale, [1] = u32 atomicMax scratch for 256-block reduction
            d_gemm_a_scale_ = alloc_gpu_buf<float>(2, "gemm_a_scale");
            d_one_f32_ = alloc_gpu_buf<float>(1, "one_f32");
            float one = 1.0f;
            cudaMemcpyAsync(d_one_f32_, &one, sizeof(float), cudaMemcpyHostToDevice, stream_);
        }
        gemm_b_dequant_cap_ = static_cast<size_t>(16384) * cfg_.hidden_size;
        d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(gemm_b_dequant_cap_, "gemm_b_dequant");
        if (weight_prec_ == WeightPrecision::Q5H ||
            weight_prec_ == WeightPrecision::Q5H_HQ ||
            weight_prec_ == WeightPrecision::Q4H) {
            x_rot_cap_ = static_cast<size_t>(std::max(max_tokens_, std::max(max_batch_, 8))) *
                         static_cast<size_t>(cfg_.intermediate_size);
            d_x_rot_ = alloc_gpu_buf<__nv_bfloat16>(x_rot_cap_, "x_rot");
        }
        if (use_sm120_fp4_tc_) {
            // Pre-allocate SM120a block-scaled TC scratch for CUDA Graph capture (M=3..64, zero cudaMalloc in capture!)
            const size_t max_m_dec = static_cast<size_t>((std::max(max_batch_, 64) + 63) & ~63);
            const size_t max_k = static_cast<size_t>(std::max(cfg_.intermediate_size, cfg_.gdp_in_proj_dim()));
            const size_t max_n = static_cast<size_t>(std::max(cfg_.intermediate_size, cfg_.gdp_in_proj_dim()));
            sm120_x_q_cap_ = max_m_dec * max_k;
            d_sm120_x_q_ = alloc_gpu_buf<uint8_t>(sm120_x_q_cap_, "sm120_x_q");
            sm120_x_sc_cap_ = ((max_m_dec + 127) / 128) * (((max_k / 16) + 3) / 4) * 512ULL;
            d_sm120_x_sc_ = alloc_gpu_buf<uint8_t>(sm120_x_sc_cap_, "sm120_x_sc");
            sm120_y_pad_cap_ = max_m_dec * max_n;
            d_sm120_y_pad_ = alloc_gpu_buf<__nv_bfloat16>(sm120_y_pad_cap_, "sm120_y_pad");
            // Pre-swizzle all NVFP4 / MXFP8 weight block scales once at init() -> 100% CUDA Graph capture safe!
            auto preswiz_w = [&](auto& self, const Bf16LinearWeight& w) -> void {
                for (const auto& sw : w.sub_weights) self(self, sw);
                if (!w.d_block_scales || w.N <= 0 || w.K <= 0) return;
                if (w.quant != LinearQuantKind::NVFP4 && w.quant != LinearQuantKind::MXFP8) return;
                if (sm120_swiz_scales_.count(w.d_block_scales)) return;
                const int blk_k = (w.quant == LinearQuantKind::NVFP4) ? 16 : 32;
                const int k_sc = w.K / blk_k;
                const size_t swiz_bytes = static_cast<size_t>((w.N + 127) / 128) *
                                          static_cast<size_t>((k_sc + 3) / 4) * 512ULL;
                uint8_t* swiz = alloc_gpu_buf<uint8_t>(swiz_bytes, "sm120_w_sc_swiz");
                launch_swizzle_blk128x4_scales(w.d_block_scales, swiz, w.N, k_sc, stream_);
                sm120_swiz_scales_[w.d_block_scales] = swiz;
            };
            preswiz_w(preswiz_w, weights_.lm_head);
            preswiz_w(preswiz_w, weights_.state_update_proj);
            for (const auto& lw : weights_.layers) {
                preswiz_w(preswiz_w, lw.gdp_in_proj);
                preswiz_w(preswiz_w, lw.gdp_out_proj);
                preswiz_w(preswiz_w, lw.attn_qkv_proj);
                preswiz_w(preswiz_w, lw.attn_o_proj);
                preswiz_w(preswiz_w, lw.mlp_up_proj);
                preswiz_w(preswiz_w, lw.mlp_down_proj);
                preswiz_w(preswiz_w, lw.cond_down_proj);
                preswiz_w(preswiz_w, lw.cond_up_proj);
            }
        }
    }

    if (use_fp16_gemm_fallback_) {
        // Convert remaining BF16 linear weights (including BF16 sub_weights!) in-place -> FP16 for SM75 TC GEMM
        auto cvt_w = [&](auto& self, Bf16LinearWeight& w) -> void {
            for (auto& sw : w.sub_weights) self(self, sw);
            if (!w.d_weight || w.quant != LinearQuantKind::BF16 || w.N <= 0 || w.K <= 0) return;
            launch_bf16_to_fp16(w.d_weight, w.d_weight, w.N * w.K, stream_);
        };
        cvt_w(cvt_w, weights_.lm_head);
        cvt_w(cvt_w, weights_.state_update_proj);
        for (auto& lw : weights_.layers) {
            cvt_w(cvt_w, lw.gdp_in_proj);
            cvt_w(cvt_w, lw.gdp_out_proj);
            cvt_w(cvt_w, lw.attn_qkv_proj);
            cvt_w(cvt_w, lw.attn_o_proj);
            cvt_w(cvt_w, lw.mlp_up_proj);
            cvt_w(cvt_w, lw.mlp_down_proj);
            cvt_w(cvt_w, lw.cond_down_proj);
            cvt_w(cvt_w, lw.cond_up_proj);
        }
        cudaStreamSynchronize(stream_);
        // Pre-allocate FP16 GEMM scratch buffers & warm up cuBLAS once so CUDA Graph capture never calls cudaMalloc!
        const int cap_toks = std::max(max_batch_, 8);
        gemm_a_f16_cap_ = static_cast<size_t>(std::max(max_tokens_, cap_toks)) * std::max(cfg_.intermediate_size, cfg_.gdp_in_proj_dim());
        gemm_c_f16_cap_ = std::max(
            static_cast<size_t>(std::max(max_tokens_, cap_toks)) * std::max(cfg_.intermediate_size, cfg_.gdp_in_proj_dim()),
            static_cast<size_t>(cap_toks) * cfg_.vocab_size);
        d_gemm_a_f16_ = alloc_gpu_buf<uint16_t>(gemm_a_f16_cap_, "gemm_a_f16");
        d_gemm_c_f16_ = alloc_gpu_buf<uint16_t>(gemm_c_f16_cap_, "gemm_c_f16");
    }

    // Auto-enable W8A8 INT8 Tensor Core Prefill on SM75 (130 TOPS vs 65 TFLOPS FP16!)
    use_int8_prefill_ = (use_fp16_gemm_fallback_ && !use_fp8_tc_gemm_);
    // Lazily allocate d_gdp_packed_kq_ only when use_gdp_prepack_ is enabled (saves 16-64 MiB VRAM!).
    gdp_packed_kq_cap_ = 0;
    d_gdp_packed_kq_ = nullptr;

    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int q_size = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_size = cfg_.num_key_value_heads * cfg_.head_dim;
    const int spec_cap = std::max(max_batch_, (max_batch_ >= 2) ? 16 : 8);

    // Alias mutually exclusive per-layer scratch buffers onto 2 shared VRAM arenas!
    const size_t arena_a_cols = static_cast<size_t>(
        std::max({cfg_.intermediate_size, cfg_.gdp_in_proj_dim(), q_size + 2 * kv_size}));
    const size_t arena_b_cols = static_cast<size_t>(std::max(cfg_.gdp_value_dim(), q_size));
    d_layer_arena_a_ = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * arena_a_cols, "layer_arena_a");
    d_layer_arena_b_ = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * arena_b_cols, "layer_arena_b");

    d_hidden_       = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "hidden");
    d_input_h_      = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "input_h");
    d_state_        = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "state");
    d_loop_in_      = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "loop_in");
    d_normed_       = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "normed");
    cudaMemset(d_normed_, 0, static_cast<size_t>(max_tokens_) * H * sizeof(__nv_bfloat16));
    d_mixer_out_    = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "mixer_out");
    d_adapter_      = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * R, "adapter");
    d_su_logits_    = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * H, "su_logits");
    d_mlp_mid_      = d_layer_arena_a_;
    d_gdp_proj_     = d_layer_arena_a_;
    d_qkv_          = d_layer_arena_a_;
    d_gdp_conv_out_ = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * cfg_.gdp_conv_dim(), "gdp_conv_out");
    d_gdp_core_     = d_layer_arena_b_;
    d_attn_out_     = d_layer_arena_b_;
    d_gdp_normed_   = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_tokens_) * cfg_.gdp_value_dim(), "gdp_normed");
    // Bounded total split slots supporting up to 256 Decode splits AND up to 5 Prefill Split-KV
    // splits at max_tokens=512 (2560 slots = 30 MiB VRAM -> 0 SM tail waves on T4/4090/5090!).
    const size_t prefill_split_slots = static_cast<size_t>(std::min(max_tokens_, 512)) * 5ULL;
    const size_t total_split_slots = std::max<size_t>(
        std::max<size_t>(static_cast<size_t>(spec_cap) * 32ULL, static_cast<size_t>(kMaxAttnSplits) * 4ULL),
        prefill_split_slots);
    d_attn_split_out_ = alloc_gpu_buf<float>(total_split_slots * cfg_.num_attention_heads * cfg_.head_dim, "attn_split_out");
    d_attn_split_lse_ = alloc_gpu_buf<float>(total_split_slots * cfg_.num_attention_heads, "attn_split_lse");
    d_last_hidden_    = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(spec_cap) * H, "last_hidden");
    d_logits_bf16_  = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(spec_cap) * cfg_.vocab_size, "logits_bf16");
    d_logits_f32_   = alloc_gpu_buf<float>(static_cast<size_t>(spec_cap) * cfg_.vocab_size, "logits_f32");
    d_argmax_ids_   = alloc_gpu_buf<int32_t>(spec_cap, "argmax_ids");
    d_samp_temps_   = alloc_gpu_buf<float>(spec_cap, "samp_temps");
    d_samp_top_ps_  = alloc_gpu_buf<float>(spec_cap, "samp_top_ps");
    d_samp_top_ks_  = alloc_gpu_buf<int32_t>(spec_cap, "samp_top_ks");
    d_samp_seeds_   = alloc_gpu_buf<uint64_t>(spec_cap, "samp_seeds");

    // Single contiguous StepMeta device slab + double-buffered Pinned Host slab (1-copy H2D DMA!)
    meta_off_seq_    = static_cast<size_t>(max_tokens_);
    meta_off_pos_    = 2 * static_cast<size_t>(max_tokens_);
    meta_off_loops_  = 3 * static_cast<size_t>(max_tokens_);
    meta_off_starts_ = 4 * static_cast<size_t>(max_tokens_);
    meta_off_slots_  = meta_off_starts_ + static_cast<size_t>(max_batch_) + 1;
    meta_off_cond_   = meta_off_slots_ + static_cast<size_t>(max_batch_);
    step_meta_ints_  = meta_off_cond_ + static_cast<size_t>(max_loops_ + 1) * static_cast<size_t>(max_tokens_);
    d_step_meta_     = alloc_gpu_buf<int32_t>(step_meta_ints_, "step_meta");
    d_token_ids_     = d_step_meta_;
    d_token_seq_idx_ = d_step_meta_ + meta_off_seq_;
    d_token_pos_     = d_step_meta_ + meta_off_pos_;
    d_token_loops_   = d_step_meta_ + meta_off_loops_;
    d_seq_starts_    = d_step_meta_ + meta_off_starts_;
    d_seq_slots_     = d_step_meta_ + meta_off_slots_;
    d_cond_rows_     = d_step_meta_ + meta_off_cond_;
    for (int i = 0; i < kStepMetaSlots; ++i) {
        check_cuda(cudaMallocHost(&h_step_meta_pinned_[i], step_meta_ints_ * sizeof(int32_t)), "step_meta_pinned");
        std::memset(h_step_meta_pinned_[i], 0, step_meta_ints_ * sizeof(int32_t));
        check_cuda(cudaEventCreateWithFlags(&step_meta_ev_[i], cudaEventDisableTiming), "step_meta_ev");
        step_meta_in_flight_[i] = false;
    }
    check_cuda(cudaMallocHost(&h_argmax_pinned_, static_cast<size_t>(spec_cap) * sizeof(int32_t)), "argmax_pinned");
    step_meta_ping_ = 0;
    d_token_adapter_ids_ = alloc_gpu_buf<uint32_t>(max_tokens_, "token_adapter_ids");
    d_lora_mid_      = alloc_gpu_buf<float>(static_cast<size_t>(max_tokens_) * 128, "lora_mid");
    lora_reg_.init(cfg_, 2ULL * 1024 * 1024 * 1024);

    alloc_caches();
}

void CudaInferenceEngine::gemm_bf16(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    float beta,
    int ldc,
    bool b_col_major) {
    if (ldc <= 0) ldc = N;
    const bool contiguous_c = (ldc == N || M == 1);
    // Stage B3-ext: Small-batch (M = 1..4) high-bandwidth Warp-GEMV (contiguous C, row-major B only).
    if (!b_col_major && contiguous_c && M >= 1 && M <= 4 && (K & 7) == 0) {
        launch_gemv_bf16(A, B, C, M, N, K, beta, use_fp16_gemm_fallback_, stream_);
        return;
    }

    // Row-major: C[M, ldc] = A[M, K] @ B^T (b_col_major=false) or A[M, K] @ B (b_col_major=true)
    const cublasOperation_t op_b = b_col_major ? CUBLAS_OP_N : CUBLAS_OP_T;
    const int ldb = b_col_major ? N : K;
    const float alpha = 1.0f;
    if (use_fp16_gemm_fallback_) {
        auto ensure_f16 = [](uint16_t*& ptr, size_t& cap, size_t need, const char* name) {
            if (need > cap) {
                if (ptr) cudaFree(ptr);
                ptr = alloc_gpu_buf<uint16_t>(need, name);
                cap = need;
            }
        };
        const size_t a_elems = static_cast<size_t>(M) * K;
        const size_t c_elems = static_cast<size_t>(M) * N;
        ensure_f16(d_gemm_a_f16_, gemm_a_f16_cap_, a_elems, "gemm_a_f16");
        ensure_f16(d_gemm_c_f16_, gemm_c_f16_cap_, c_elems, "gemm_c_f16");
        launch_bf16_to_fp16(A, d_gemm_a_f16_, static_cast<int>(a_elems), stream_);
        if (beta != 0.0f && contiguous_c) {
            launch_bf16_to_fp16(C, d_gemm_c_f16_, static_cast<int>(c_elems), stream_);
        }
        check_cublas(
            cublasGemmEx(
                cublas_,
                op_b,
                CUBLAS_OP_N,
                N, M, K,
                &alpha,
                B, CUDA_R_16F, ldb,
                d_gemm_a_f16_, CUDA_R_16F, K,
                &beta,
                d_gemm_c_f16_, CUDA_R_16F, N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "cublasGemmEx FP16-SM75");
        launch_fp16_to_bf16_strided(d_gemm_c_f16_, C, M, N, ldc, stream_);
        return;
    }
    if (!use_fp32_gemm_fallback_) {
        int M_gemm = M;
        if (M >= 64 && (M & 7) != 0 && beta == 0.0f &&
            A != d_last_hidden_ && C != d_last_hidden_ && C != d_logits_bf16_) {
            const int m8 = (M + 7) & ~7;
            if (m8 <= max_tokens_) M_gemm = m8;
        }
        check_cublas(
            cublasGemmEx(
                cublas_,
                op_b,
                CUBLAS_OP_N,
                N, M_gemm, K,
                &alpha,
                B, CUDA_R_16BF, ldb,
                A, CUDA_R_16BF, K,
                &beta,
                C, CUDA_R_16BF, ldc,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "cublasGemmEx BF16");
        return;
    }

    // SM<80 fallback (e.g. Colab T4 SM75): exact FP32 SGEMM with BF16 I/O, tiled along N to cap scratch VRAM.
    auto ensure_buf = [](float*& ptr, size_t& cap, size_t need, const char* name) {
        if (need > cap) {
            if (ptr) cudaFree(ptr);
            ptr = alloc_gpu_buf<float>(need, name);
            cap = need;
        }
    };
    const size_t a_elems = static_cast<size_t>(M) * K;
    ensure_buf(d_gemm_a_f32_, gemm_a_f32_cap_, a_elems, "gemm_a_f32");
    launch_bf16_to_f32(A, d_gemm_a_f32_, static_cast<int>(a_elems), stream_);

    if (b_col_major) {
        const size_t b_elems = static_cast<size_t>(K) * N;
        const size_t c_elems = static_cast<size_t>(M) * N;
        ensure_buf(d_gemm_b_f32_, gemm_b_f32_cap_, b_elems, "gemm_b_f32");
        ensure_buf(d_gemm_c_f32_, gemm_c_f32_cap_, c_elems, "gemm_c_f32");
        launch_bf16_to_f32(B, d_gemm_b_f32_, static_cast<int>(b_elems), stream_);
        if (beta != 0.0f) {
            launch_bf16_to_f32(C, d_gemm_c_f32_, static_cast<int>(c_elems), stream_);
        }
        check_cublas(
            cublasSgemm(
                cublas_,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                N, M, K,
                &alpha,
                d_gemm_b_f32_, N,
                d_gemm_a_f32_, K,
                &beta,
                d_gemm_c_f32_, N),
            "cublasSgemm BF16-col-fallback");
        launch_f32_to_bf16(d_gemm_c_f32_, C, static_cast<int>(c_elems), stream_);
        return;
    }

    const int kChunkN = 16384;
    for (int n0 = 0; n0 < N; n0 += kChunkN) {
        const int cn = std::min(kChunkN, N - n0);
        const size_t b_elems = static_cast<size_t>(cn) * K;
        const size_t c_elems = static_cast<size_t>(M) * cn;
        ensure_buf(d_gemm_b_f32_, gemm_b_f32_cap_, b_elems, "gemm_b_f32");
        ensure_buf(d_gemm_c_f32_, gemm_c_f32_cap_, c_elems, "gemm_c_f32");

        launch_bf16_to_f32(B + static_cast<size_t>(n0) * K, d_gemm_b_f32_, static_cast<int>(b_elems), stream_);
        if (beta != 0.0f) {
            // Only needed when N <= kChunkN (adapter up_proj has N=3072), so C is contiguous!
            if (n0 == 0 && cn == N) {
                launch_bf16_to_f32(C, d_gemm_c_f32_, static_cast<int>(c_elems), stream_);
            } else {
                throw std::runtime_error("SM<80 tiled GEMM fallback does not support beta!=0 with N>16384");
            }
        }
        check_cublas(
            cublasSgemm(
                cublas_,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                cn, M, K,
                &alpha,
                d_gemm_b_f32_, K,
                d_gemm_a_f32_, K,
                &beta,
                d_gemm_c_f32_, cn),
            "cublasSgemm BF16-fallback");

        if (n0 == 0 && cn == N) {
            launch_f32_to_bf16(d_gemm_c_f32_, C, static_cast<int>(c_elems), stream_);
        } else {
            // Copy each row slice [m, n0..n0+cn) into C[m, N]
            for (int m = 0; m < M; ++m) {
                launch_f32_to_bf16(
                    d_gemm_c_f32_ + static_cast<size_t>(m) * cn,
                    C + static_cast<size_t>(m) * N + n0,
                    cn,
                    stream_);
            }
        }
    }
}

bool CudaInferenceEngine::run_sm120_mxfp8_direct(
    const uint8_t* w_q,
    const uint8_t* w_sc_swiz,
    const uint8_t* x_q,
    const uint8_t* x_sc_swiz,
    __nv_bfloat16* C,
    int M_pad, int N, int K, int ldc, float beta) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (!use_sm120_fp4_tc_ || !cublas_lt_ || (N & 15) != 0 || (K & 63) != 0 || (ldc & 7) != 0) return false;
    const uint64_t pkey = (static_cast<uint64_t>(M_pad >> 6) << 48)
                        | (static_cast<uint64_t>(ldc) << 30)
                        | (static_cast<uint64_t>(N) << 12)
                        | (static_cast<uint64_t>(K >> 6) << 2);
    auto pit = sm120_lt_plans_.find(pkey);
    if (pit == sm120_lt_plans_.end()) {
        Sm120LtPlan p;
        cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swiz, sizeof(w_sc_swiz));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swiz, sizeof(x_sc_swiz));
        cublasLtMatrixLayoutCreate(&p.la, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_8F_E4M3, K, M_pad, K);
        cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, N, M_pad, ldc);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_bytes = cublas_ws_bytes_;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(cublas_lt_, p.desc, p.la, p.lb, p.lc, p.lc, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = heur.algo;
            p.valid = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        pit = sm120_lt_plans_.emplace(pkey, p).first;
    }
    if (!pit->second.valid) return false;
    cublasLtMatmulDescSetAttribute(pit->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swiz, sizeof(w_sc_swiz));
    cublasLtMatmulDescSetAttribute(pit->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swiz, sizeof(x_sc_swiz));
    float alpha = 1.0f;
    float beta_c = beta;
    return cublasLtMatmul(cublas_lt_, pit->second.desc, &alpha,
                          w_q, pit->second.la, x_q, pit->second.lb, &beta_c,
                          C, pit->second.lc, C, pit->second.lc,
                          &pit->second.algo, d_cublas_ws_, cublas_ws_bytes_, stream_) == CUBLAS_STATUS_SUCCESS;
#else
    (void)w_q; (void)w_sc_swiz; (void)x_q; (void)x_sc_swiz;
    (void)C; (void)M_pad; (void)N; (void)K; (void)ldc; (void)beta;
    return false;
#endif
}

void CudaInferenceEngine::gemm_linear(
    const __nv_bfloat16* A,
    const Bf16LinearWeight& W,
    __nv_bfloat16* C,
    int M,
    float beta,
    bool input_pre_rotated_f16,
    bool fused_input_relu2,
    bool allow_w4a4) {
    // Helper that executes one contiguous (possibly sliced) matrix into C[0..M, col_offset..col_offset+sub.N) with stride ldc
    auto run_one = [&](const Bf16LinearWeight& sub, int col_offset, int ldc) {
        const bool is_sliced = (col_offset != 0 || ldc != sub.N);
        if (sub.quant == LinearQuantKind::BF16) {
            gemm_bf16(A, sub.d_weight, C + col_offset, M, sub.N, sub.K, beta, ldc, sub.is_col_major);
            return;
        }

        // Helper for W8A8 INT8 Tensor Core Prefill (130 TOPS on SM75 T4!)
        //   kind: 0 = FP8 row-major, 1 = Q5H row-major, 2 = Q5_0_COL [K,N], 3 = FP8_COL [K,N]
        auto run_int8_tc_prefill = [&](int kind) {
            const int M_pad = (M + 3) & ~3;
            const size_t a_need = static_cast<size_t>(M_pad) * sub.K;
            if (a_need > i8_a_cap_) {
                if (d_i8_a_) cudaFree(d_i8_a_);
                d_i8_a_ = alloc_gpu_buf<int8_t>(a_need, "i8_a");
                i8_a_cap_ = a_need;
            }
            if (static_cast<size_t>(M_pad) > i8_a_scales_cap_) {
                if (d_i8_a_scales_) cudaFree(d_i8_a_scales_);
                d_i8_a_scales_ = alloc_gpu_buf<float>(M_pad, "i8_a_scales");
                i8_a_scales_cap_ = M_pad;
            }
            constexpr int kMaxChunkN = 16384;
            const int max_cn = std::min(sub.N, kMaxChunkN);
            const size_t b_need = static_cast<size_t>(max_cn) * sub.K;
            if (b_need > i8_b_cap_) {
                if (d_i8_b_) cudaFree(d_i8_b_);
                d_i8_b_ = alloc_gpu_buf<int8_t>(b_need, "i8_b");
                i8_b_cap_ = b_need;
            }
            if (static_cast<size_t>(max_cn) > i8_b_scales_cap_) {
                if (d_i8_b_scales_) cudaFree(d_i8_b_scales_);
                d_i8_b_scales_ = alloc_gpu_buf<float>(max_cn, "i8_b_scales");
                i8_b_scales_cap_ = max_cn;
            }
            const bool run_w4 = allow_w4a4 && use_w4a4_mlp_prefill_ && !use_sm120_fp4_tc_
                             && (kind == 1) && (sub.K % 256 == 0) && (sub.N <= kMaxChunkN);
            if (run_w4) {
                // G=256 Group-Scaled Hadamard W4A4 (fixes per-row cos=0.61 -> 256K NIAH PASS!)
                const size_t num_g = static_cast<size_t>(sub.K >> 8);
                const size_t s4_a_bytes = ((static_cast<size_t>(M) * (sub.K >> 1) + 255) & ~size_t(255));
                const size_t s4_b_bytes = ((static_cast<size_t>(sub.N) * (sub.K >> 1) + 255) & ~size_t(255));
                const size_t sc_a_need = num_g * static_cast<size_t>(M);
                const size_t sc_b_need = num_g * static_cast<size_t>(sub.N);
                if (sc_a_need > i8_a_scales_cap_) {
                    if (d_i8_a_scales_) cudaFree(d_i8_a_scales_);
                    d_i8_a_scales_ = alloc_gpu_buf<float>(sc_a_need, "w4_a_gscales");
                    i8_a_scales_cap_ = sc_a_need;
                }
                if (sc_b_need > i8_b_scales_cap_) {
                    if (d_i8_b_scales_) cudaFree(d_i8_b_scales_);
                    d_i8_b_scales_ = alloc_gpu_buf<float>(sc_b_need, "w4_b_gscales");
                    i8_b_scales_cap_ = sc_b_need;
                }
                const size_t c_need_w4 = (s4_a_bytes + s4_b_bytes + 3) / 4;
                if (c_need_w4 > i32_c_cap_) {
                    if (d_i32_c_) cudaFree(d_i32_c_);
                    d_i32_c_ = alloc_gpu_buf<int32_t>(c_need_w4, "w4_s4_arena");
                    i32_c_cap_ = c_need_w4;
                }
                uint8_t* s4_a = reinterpret_cast<uint8_t*>(d_i32_c_);
                uint8_t* s4_b = s4_a + s4_a_bytes;
                constexpr float kClipRms = 2.8f; // optimal RMS clip for G=256 Hadamard s4
                launch_w4a4_quant_bf16_to_s4_g256(
                    A, s4_a, d_i8_a_scales_, M, sub.K, /*do_hadamard_128=*/true, fused_input_relu2, kClipRms, stream_);
                launch_w4a4_dequant_q5h_to_s4_g256(
                    sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales, s4_b, d_i8_b_scales_, sub.N, sub.K, kClipRms, stream_);
                launch_w4a4_s4_gemm_g256_bf16(
                    s4_a, s4_b, d_i8_a_scales_, d_i8_b_scales_,
                    C, M, sub.N, sub.K, col_offset, ldc, beta, stream_);
                return;
            }
            const size_t c_need = static_cast<size_t>(M_pad) * max_cn;
            if (c_need > i32_c_cap_) {
                if (d_i32_c_) cudaFree(d_i32_c_);
                d_i32_c_ = alloc_gpu_buf<int32_t>(c_need, "i32_c");
                i32_c_cap_ = c_need;
            }
            const bool do_hadamard = (kind == 1);
            launch_quantize_bf16_to_i8_rowwise(A, d_i8_a_, d_i8_a_scales_, M, M_pad, sub.K, do_hadamard, stream_, fused_input_relu2);

            const int32_t alpha_i = 1;
            const int32_t beta_i = 0;
            for (int n0 = 0; n0 < sub.N; n0 += kMaxChunkN) {
                const int cn = std::min(kMaxChunkN, sub.N - n0);
                if (kind == 1) {
                    const uint32_t* hi_ptr = (sub.d_q5h_hi != nullptr)
                                                 ? (sub.d_q5h_hi + static_cast<size_t>(n0) * (sub.K / 32))
                                                 : nullptr;
                    launch_dequant_q5h_to_i8_rowwise(
                        sub.d_weight_fp8 + static_cast<size_t>(n0) * (sub.K / 2),
                        hi_ptr,
                        reinterpret_cast<const uint16_t*>(sub.d_q5h_scales) + static_cast<size_t>(n0) * (sub.K / 64),
                        d_i8_b_, d_i8_b_scales_, cn, sub.K, stream_);
                } else if (kind == 2) {
                    launch_dequant_q5_col_to_i8_nk(
                        sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales,
                        d_i8_b_, d_i8_b_scales_, sub.K, cn, stream_);
                } else if (kind == 3) {
                    launch_dequant_fp8_col_to_i8_nk(
                        sub.d_weight_fp8, d_i8_b_, d_i8_b_scales_, sub.K, cn, stream_);
                } else {
                    launch_dequant_fp8_to_i8_rowwise(
                        sub.d_weight_fp8 + static_cast<size_t>(n0) * sub.K,
                        sub.d_row_scales + n0,
                        d_i8_b_, d_i8_b_scales_, cn, sub.K, stream_);
                }
                check_cublas(cublasGemmEx(
                    cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
                    cn, M_pad, sub.K,
                    &alpha_i,
                    d_i8_b_, CUDA_R_8I, sub.K,
                    d_i8_a_, CUDA_R_8I, sub.K,
                    &beta_i,
                    d_i32_c_, CUDA_R_32I, cn,
                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx INT8 TC");
                launch_i32_to_bf16_dual_scale(
                    d_i32_c_, d_i8_a_scales_, d_i8_b_scales_, C, M, cn, col_offset + n0, ldc, beta, stream_);
            }
        };

        // + #11 + #17: Dense Prefill for unrotated column-major Q5_0_COL [K, N]
        //   - SM89+/SM120a: On-the-fly SMEM-transposed Q5_0_COL -> FP8 [N, K] + 2x FP8 Tensor Cores (0 extra resident VRAM!)
        //   - SM75 T4:      130 TOPS INT8 Tensor Cores!
        if (sub.quant == LinearQuantKind::Q5_0_COL) {
            // live Blackwell A/B: Plain FP8 TC beats MXFP8 TC by 6.0 ms @ 4K; keep opt-in via env.
            static const bool s_q5h_mxfp8 = []() {
                const char* ev = std::getenv("D2C_Q5H_MXFP8");
                return (ev != nullptr) ? (std::atoi(ev) != 0) : false;
            }();
            if (use_sm120_fp4_tc_ && s_q5h_mxfp8 && M >= 128 && beta == 0.0f && !is_sliced &&
                (sub.K & 63) == 0 && (sub.N & 63) == 0 && sub.N <= 16384 &&
                C != d_last_hidden_ && C != d_logits_bf16_) {
                const int M_pad = ((M + 127) / 128) * 128;
                if (M_pad <= max_tokens_) {
                    const int kb_pad = (((sub.K >> 5) + 3) / 4) * 4;
                    const int r_pad = M_pad;
                    const int n_pad = ((sub.N + 127) / 128) * 128;
                    const size_t x_q_b = static_cast<size_t>(M_pad) * sub.K;
                    const size_t x_sc_b = static_cast<size_t>(r_pad) * kb_pad;
                    const size_t w_q_b = static_cast<size_t>(sub.N) * sub.K;
                    const size_t w_sc_b = static_cast<size_t>(n_pad) * kb_pad;
                    if (x_q_b > sm120_x_q_cap_) {
                        if (d_sm120_x_q_) cudaFree(d_sm120_x_q_);
                        d_sm120_x_q_ = alloc_gpu_buf<uint8_t>(x_q_b, "sm120_x_q");
                        sm120_x_q_cap_ = x_q_b;
                    }
                    if (x_sc_b > sm120_x_sc_cap_) {
                        if (d_sm120_x_sc_) cudaFree(d_sm120_x_sc_);
                        d_sm120_x_sc_ = alloc_gpu_buf<uint8_t>(x_sc_b, "sm120_x_sc");
                        sm120_x_sc_cap_ = x_sc_b;
                    }
                    if (w_q_b > gemm_b_dequant_cap_ * 2ULL) {
                        if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                        d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>((w_q_b + 1) / 2, "gemm_b_dequant");
                        gemm_b_dequant_cap_ = (w_q_b + 1) / 2;
                    }
                    if (w_sc_b > sm120_w_sc_cap_) {
                        if (d_sm120_w_sc_) cudaFree(d_sm120_w_sc_);
                        d_sm120_w_sc_ = alloc_gpu_buf<uint8_t>(w_sc_b, "sm120_w_sc");
                        sm120_w_sc_cap_ = w_sc_b;
                    }
                    // 1-Pass ReLU^2 -> MXFP8 activation (eliminates k_absmax 100 MiB DRAM read!)
                    launch_quantize_bf16_to_mxfp8_swizzled(
                        A, d_sm120_x_q_, d_sm120_x_sc_, M, M_pad, sub.K, stream_, fused_input_relu2);
                    launch_dequant_q5_col_to_mxfp8_nk(
                        sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales,
                        reinterpret_cast<uint8_t*>(d_gemm_b_dequant_), d_sm120_w_sc_, sub.K, sub.N, stream_);
                    if (run_sm120_mxfp8_direct(
                            reinterpret_cast<const uint8_t*>(d_gemm_b_dequant_), d_sm120_w_sc_,
                            d_sm120_x_q_, d_sm120_x_sc_, C, M_pad, sub.N, sub.K, sub.N, 0.0f)) {
                        return;
                    }
                }
            }
            if (use_fp8_tc_gemm_ && M >= 128 && beta == 0.0f && !is_sliced &&
                (sub.K & 31) == 0 && (sub.N & 63) == 0 && sub.N <= 16384) {
                const size_t a_e = static_cast<size_t>(M) * sub.K;
                if (a_e > gemm_a_fp8_cap_) {
                    if (d_gemm_a_fp8_) cudaFree(d_gemm_a_fp8_);
                    d_gemm_a_fp8_ = alloc_gpu_buf<uint8_t>(a_e, "gemm_a_fp8");
                    gemm_a_fp8_cap_ = a_e;
                }
                const size_t w_e = static_cast<size_t>(sub.N) * sub.K;
                if (w_e > gemm_b_dequant_cap_ * 2ULL) {
                    if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                    d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>((w_e + 1) / 2, "gemm_b_dequant");
                    gemm_b_dequant_cap_ = (w_e + 1) / 2;
                }
                launch_quantize_bf16_to_fp8_tensor(
                    A, d_gemm_a_fp8_, d_gemm_a_scale_, static_cast<int>(a_e), stream_, fused_input_relu2);
                constexpr float kQ5hFp8Mul = 32.0f;
                launch_dequant_q5_col_to_fp8_nk(
                    sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales,
                    reinterpret_cast<uint8_t*>(d_gemm_b_dequant_), sub.K, sub.N, kQ5hFp8Mul, stream_);
                const uint64_t pkey = (static_cast<uint64_t>(M) << 36)
                                    | (static_cast<uint64_t>(sub.N) << 18)
                                    | static_cast<uint64_t>(sub.K);
                auto pit = fp8_lt_plans_.find(pkey);
                if (pit == fp8_lt_plans_.end()) {
                    Fp8LtPlan pl;
                    cublasOperation_t trans_t = CUBLAS_OP_T, trans_n = CUBLAS_OP_N;
                    int8_t fast_accum = 1;
                    check_cublas(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "LtDescCreate");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)), "LtTransA");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)), "LtTransB");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)), "LtFastAcc");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32_, sizeof(d_one_f32_)), "LtScaleA");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_gemm_a_scale_, sizeof(d_gemm_a_scale_)), "LtScaleB");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, sub.K, sub.N, sub.K), "LtLayA");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, sub.K, M, sub.K), "LtLayB");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, sub.N, M, sub.N), "LtLayC");
                    cublasLtMatmulPreference_t pref = nullptr;
                    size_t ws_bytes = cublas_ws_bytes_;
                    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "LtPref");
                    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)), "LtPrefWs");
                    cublasLtMatmulHeuristicResult_t heur{};
                    int returned = 0;
                    check_cublas(cublasLtMatmulAlgoGetHeuristic(
                        cublas_lt_, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &returned), "LtHeur");
                    cublasLtMatmulPreferenceDestroy(pref);
                    if (returned > 0) { pl.algo = heur.algo; pl.has_algo = true; }
                    pit = fp8_lt_plans_.emplace(pkey, pl).first;
                }
                const Fp8LtPlan& pl = pit->second;
                const float alpha = 1.0f / kQ5hFp8Mul, zero = 0.0f;
                const auto status = cublasLtMatmul(
                    cublas_lt_, pl.desc, &alpha,
                    reinterpret_cast<const uint8_t*>(d_gemm_b_dequant_), pl.la,
                    d_gemm_a_fp8_, pl.lb,
                    &zero, C, pl.lc, C, pl.lc,
                    pl.has_algo ? &pl.algo : nullptr,
                    d_cublas_ws_, cublas_ws_bytes_, stream_);
                if (status == CUBLAS_STATUS_SUCCESS) return;
                // Some FP8 plans fail for irregular prefill lengths. Only retry a
                // full overwrite (beta == 0) after ruling out asynchronous errors.
                if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_INTERNAL_ERROR)
                    check_cublas(status, "cublasLtMatmul Q5_0_COL-FP8");
                check_cuda(cudaStreamSynchronize(stream_), "FP8 prefill before BF16 retry");
                std::fprintf(stderr, "Q5_0_COL-FP8 status=%d M=%d N=%d K=%d, retrying in BF16\n",
                             static_cast<int>(status), M, sub.N, sub.K);
            }
            if (M >= 128 && use_int8_prefill_ && !use_fp8_tc_gemm_ && (sub.K & 31) == 0 && (sub.N & 63) == 0 && sub.N <= 16384) {
                run_int8_tc_prefill(2);
                return;
            }
            const size_t need_elems = static_cast<size_t>(sub.K) * sub.N;
            if (need_elems > gemm_b_dequant_cap_) {
                if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(need_elems, "gemm_b_dequant");
                gemm_b_dequant_cap_ = need_elems;
            }
            launch_dequant_q5_col(sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales,
                                  d_gemm_b_dequant_, sub.K, sub.N, use_fp16_gemm_fallback_, stream_);
            gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_),
                      C + col_offset, M, sub.N, sub.K, beta, ldc, /*b_col_major=*/true);
            return;
        }

        // Dense Prefill for column-major FP8_ROW [K, N] -> SM89 FP8 TC or SM75 130 TOPS INT8 TC!
        if (sub.quant == LinearQuantKind::FP8_ROW && sub.is_col_major) {
            if (M >= 128 && use_int8_prefill_ && !use_fp8_tc_gemm_ && (sub.K & 31) == 0 && (sub.N & 31) == 0 && sub.N <= 16384) {
                run_int8_tc_prefill(3);
                return;
            }
            const size_t need_elems = static_cast<size_t>(sub.K) * sub.N;
            if (need_elems > gemm_b_dequant_cap_) {
                if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(need_elems, "gemm_b_dequant");
                gemm_b_dequant_cap_ = need_elems;
            }
            if (use_fp8_tc_gemm_ && beta == 0.0f && !is_sliced && (sub.K & 15) == 0 && (sub.N & 15) == 0) {
                uint8_t* w_nk = nullptr;
                auto tit = fp8_col_t_cache_.find(sub.d_weight_fp8);
                if (tit != fp8_col_t_cache_.end()) {
                    w_nk = tit->second;
                } else {
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    cudaStreamIsCapturing(stream_, &cap_st);
                    size_t free_b = 0, total_b = 0;
                    if (cap_st == cudaStreamCaptureStatusNone &&
                        cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                        free_b > (8ULL << 30)) {
                        uint8_t* cached = alloc_gpu_buf<uint8_t>(need_elems, "fp8_col_t_cache");
                        launch_transpose_u8_kn_to_nk(sub.d_weight_fp8, cached, sub.K, sub.N, stream_);
                        fp8_col_t_cache_[sub.d_weight_fp8] = cached;
                        w_nk = cached;
                    } else {
                        w_nk = reinterpret_cast<uint8_t*>(d_gemm_b_dequant_);
                        launch_transpose_u8_kn_to_nk(sub.d_weight_fp8, w_nk, sub.K, sub.N, stream_);
                    }
                }
                const size_t a_elems = static_cast<size_t>(M) * sub.K;
                if (a_elems > gemm_a_fp8_cap_) {
                    if (d_gemm_a_fp8_) cudaFree(d_gemm_a_fp8_);
                    d_gemm_a_fp8_ = alloc_gpu_buf<uint8_t>(a_elems, "gemm_a_fp8");
                    gemm_a_fp8_cap_ = a_elems;
                }
                launch_quantize_bf16_to_fp8_tensor(A, d_gemm_a_fp8_, d_gemm_a_scale_, static_cast<int>(a_elems), stream_);
                const uint64_t pkey = (static_cast<uint64_t>(M) << 36)
                                    | (static_cast<uint64_t>(sub.N) << 18)
                                    | static_cast<uint64_t>(sub.K);
                auto pit = fp8_lt_plans_.find(pkey);
                if (pit == fp8_lt_plans_.end()) {
                    Fp8LtPlan pl;
                    cublasOperation_t trans_t = CUBLAS_OP_T, trans_n = CUBLAS_OP_N;
                    int8_t fast_accum = 1;
                    check_cublas(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "LtDescCreate");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)), "LtTransA");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)), "LtTransB");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)), "LtFastAcc");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32_, sizeof(d_one_f32_)), "LtScaleA");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_gemm_a_scale_, sizeof(d_gemm_a_scale_)), "LtScaleB");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, sub.K, sub.N, sub.K), "LtLayA");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, sub.K, M, sub.K), "LtLayB");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, sub.N, M, sub.N), "LtLayC");
                    cublasLtMatmulPreference_t pref = nullptr;
                    size_t ws_bytes = cublas_ws_bytes_;
                    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "LtPref");
                    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)), "LtPrefWs");
                    cublasLtMatmulHeuristicResult_t heur{};
                    int returned = 0;
                    check_cublas(cublasLtMatmulAlgoGetHeuristic(
                        cublas_lt_, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &returned), "LtHeur");
                    cublasLtMatmulPreferenceDestroy(pref);
                    if (returned > 0) { pl.algo = heur.algo; pl.has_algo = true; }
                    pit = fp8_lt_plans_.emplace(pkey, pl).first;
                }
                const Fp8LtPlan& pl = pit->second;
                const float alpha = 1.0f, zero = 0.0f;
                check_cublas(cublasLtMatmul(
                    cublas_lt_, pl.desc, &alpha, w_nk, pl.la, d_gemm_a_fp8_, pl.lb,
                    &zero, C, pl.lc, C, pl.lc, pl.has_algo ? &pl.algo : nullptr,
                    d_cublas_ws_, cublas_ws_bytes_, stream_), "cublasLtMatmul FP8-col");
                return;
            }
            launch_dequant_fp8_col_unit(sub.d_weight_fp8, d_gemm_b_dequant_,
                                        sub.K, sub.N, use_fp16_gemm_fallback_, stream_);
            gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_),
                      C + col_offset, M, sub.N, sub.K, beta, ldc, /*b_col_major=*/true);
            return;
        }

        auto ensure_marlin_split_k = [&](int M_cur, int N_cur, int K_cur) -> float* {
            if (N_cur > 5120 || K_cur < 3072) return nullptr;
            const size_t need = static_cast<size_t>(8) * M_cur * N_cur;
            if (need > marlin_split_k_cap_) {
                const size_t alloc_sz = std::max(need, static_cast<size_t>(8) * 32 * 5120);
                if (d_marlin_split_k_) cudaFree(d_marlin_split_k_);
                d_marlin_split_k_ = alloc_gpu_buf<float>(alloc_sz, "marlin_split_k");
                marlin_split_k_cap_ = alloc_sz;
            }
            return d_marlin_split_k_;
        };

        // Hadamard-128 rotated Q5H (5.25 bpp) / Matryoshka 4-bit Draft / Q4H (4.25 bpp)
        if (sub.quant == LinearQuantKind::Q5H) {
            const bool use_q4m = (sub.d_q5h_hi == nullptr) || active_draft_matryoshka_;
            if (M >= 128 && use_int8_prefill_ && (sub.K & 127) == 0 && (sub.N & 3) == 0) {
                run_int8_tc_prefill(1);
                return;
            }
            const size_t a_elems = static_cast<size_t>(M) * sub.K;
            if (a_elems > x_rot_cap_) {
                if (d_x_rot_) cudaFree(d_x_rot_);
                d_x_rot_ = alloc_gpu_buf<__nv_bfloat16>(a_elems, "x_rot");
                x_rot_cap_ = a_elems;
            }
            if (use_marlin_wmma_ && M >= 2 && M <= 32 && (sub.K & 127) == 0) {
                if (!input_pre_rotated_f16) {
                    launch_hadamard_rotate_128_f16(A, reinterpret_cast<uint16_t*>(d_x_rot_), M, sub.K, stream_);
                }
                if (use_q4m) {
                    launch_marlin_wmma_q4m(reinterpret_cast<const uint16_t*>(d_x_rot_),
                                           sub.d_weight_fp8, sub.d_q5h_scales,
                                           C, M, sub.N, sub.K, col_offset, ldc, beta, stream_,
                                           ensure_marlin_split_k(M, sub.N, sub.K));
                } else {
                    launch_marlin_wmma_q5h(reinterpret_cast<const uint16_t*>(d_x_rot_),
                                           sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales,
                                           C, M, sub.N, sub.K, col_offset, ldc, beta, stream_,
                                           ensure_marlin_split_k(M, sub.N, sub.K));
                }
                return;
            }
            if (M >= 1 && M <= 8 && !is_sliced) {
                if (!input_pre_rotated_f16) {
                    launch_hadamard_rotate_128_f16(A, reinterpret_cast<uint16_t*>(d_x_rot_), M, sub.K, stream_);
                }
                if (use_q4m) {
                    launch_gemv_q4m(reinterpret_cast<const uint16_t*>(d_x_rot_),
                                    sub.d_weight_fp8, sub.d_q5h_scales,
                                    C, M, sub.N, sub.K, beta, stream_);
                } else {
                    launch_gemv_q5h(reinterpret_cast<const uint16_t*>(d_x_rot_),
                                    sub.d_weight_fp8, sub.d_q5h_hi, sub.d_q5h_scales,
                                    C, M, sub.N, sub.K, beta, stream_);
                }
                return;
            }
            constexpr int kMaxChunkN = 16384;
            static const bool s_q5h_mxfp8 = []() {
                const char* ev = std::getenv("D2C_Q5H_MXFP8");
                return (ev != nullptr) ? (std::atoi(ev) != 0) : false;
            }();
            if (use_sm120_fp4_tc_ && s_q5h_mxfp8 && M >= 128 && beta == 0.0f && !is_sliced &&
                sub.N <= kMaxChunkN && (sub.K & 127) == 0 && (sub.N & 15) == 0 &&
                C != d_last_hidden_ && C != d_logits_bf16_) {
                const int M_pad = ((M + 127) / 128) * 128;
                if (M_pad <= max_tokens_) {
                    const int kb_pad = (((sub.K >> 5) + 3) / 4) * 4;
                    const int r_pad = M_pad;
                    const int n_pad = ((sub.N + 127) / 128) * 128;
                    const size_t x_q_b = static_cast<size_t>(M_pad) * sub.K;
                    const size_t x_sc_b = static_cast<size_t>(r_pad) * kb_pad;
                    const size_t w_q_b = static_cast<size_t>(sub.N) * sub.K;
                    const size_t w_sc_b = static_cast<size_t>(n_pad) * kb_pad;
                    if (x_q_b > sm120_x_q_cap_) {
                        if (d_sm120_x_q_) cudaFree(d_sm120_x_q_);
                        d_sm120_x_q_ = alloc_gpu_buf<uint8_t>(x_q_b, "sm120_x_q");
                        sm120_x_q_cap_ = x_q_b;
                    }
                    if (x_sc_b > sm120_x_sc_cap_) {
                        if (d_sm120_x_sc_) cudaFree(d_sm120_x_sc_);
                        d_sm120_x_sc_ = alloc_gpu_buf<uint8_t>(x_sc_b, "sm120_x_sc");
                        sm120_x_sc_cap_ = x_sc_b;
                    }
                    if (w_q_b > gemm_b_dequant_cap_ * 2ULL) {
                        if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                        d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>((w_q_b + 1) / 2, "gemm_b_dequant");
                        gemm_b_dequant_cap_ = (w_q_b + 1) / 2;
                    }
                    if (w_sc_b > sm120_w_sc_cap_) {
                        if (d_sm120_w_sc_) cudaFree(d_sm120_w_sc_);
                        d_sm120_w_sc_ = alloc_gpu_buf<uint8_t>(w_sc_b, "sm120_w_sc");
                        sm120_w_sc_cap_ = w_sc_b;
                    }
                    // 1-Pass Hadamard-128 -> MXFP8 (eliminates d_x_rot BF16 write, quant2 & atomicMax!)
                    launch_hadamard_rotate_128_to_mxfp8_swizzled(
                        A, d_sm120_x_q_, d_sm120_x_sc_, M, M_pad, sub.K, stream_);
                    const uint32_t* hi_ptr = (!use_q4m && sub.d_q5h_hi != nullptr) ? sub.d_q5h_hi : nullptr;
                    launch_dequant_q5h_to_mxfp8(
                        sub.d_weight_fp8, hi_ptr, sub.d_q5h_scales,
                        reinterpret_cast<uint8_t*>(d_gemm_b_dequant_), d_sm120_w_sc_, sub.N, sub.K, stream_);
                    if (run_sm120_mxfp8_direct(
                            reinterpret_cast<const uint8_t*>(d_gemm_b_dequant_), d_sm120_w_sc_,
                            d_sm120_x_q_, d_sm120_x_sc_, C, M_pad, sub.N, sub.K, sub.N, 0.0f)) {
                        return;
                    }
                }
            }
            if (use_fp8_tc_gemm_ && M >= 128 && beta == 0.0f && !is_sliced &&
                sub.N <= kMaxChunkN && (sub.K & 15) == 0 && (sub.N & 15) == 0) {
                const size_t a_e = static_cast<size_t>(M) * sub.K;
                if (a_e > gemm_a_fp8_cap_) {
                    if (d_gemm_a_fp8_) cudaFree(d_gemm_a_fp8_);
                    d_gemm_a_fp8_ = alloc_gpu_buf<uint8_t>(a_e, "gemm_a_fp8");
                    gemm_a_fp8_cap_ = a_e;
                }
                const size_t w_e = static_cast<size_t>(sub.N) * sub.K;
                if (w_e > gemm_b_dequant_cap_ * 2ULL) {
                    if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                    d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>((w_e + 1) / 2, "gemm_b_dequant");
                    gemm_b_dequant_cap_ = (w_e + 1) / 2;
                }
                // Skip rotation if producer already fused norm+Hadamard+absmax into d_x_rot_!
                if (!input_pre_rotated_f16) {
                    launch_hadamard_rotate_128_bf16_with_absmax(
                        A, d_x_rot_, reinterpret_cast<uint32_t*>(d_gemm_a_scale_ + 1), M, sub.K, stream_);
                }
                launch_quantize_bf16_to_fp8_tensor_preabsmax(
                    d_x_rot_, d_gemm_a_fp8_, d_gemm_a_scale_, static_cast<int>(a_e), stream_);
                constexpr float kQ5hFp8Mul = 32.0f;
                const uint32_t* hi_ptr = (!use_q4m && sub.d_q5h_hi != nullptr) ? sub.d_q5h_hi : nullptr;
                launch_dequant_q5h_to_fp8(
                    sub.d_weight_fp8, hi_ptr, sub.d_q5h_scales,
                    reinterpret_cast<uint8_t*>(d_gemm_b_dequant_), sub.N, sub.K, kQ5hFp8Mul, stream_);
                const uint64_t pkey = (static_cast<uint64_t>(M) << 36)
                                    | (static_cast<uint64_t>(sub.N) << 18)
                                    | static_cast<uint64_t>(sub.K);
                auto pit = fp8_lt_plans_.find(pkey);
                if (pit == fp8_lt_plans_.end()) {
                    Fp8LtPlan pl;
                    cublasOperation_t trans_t = CUBLAS_OP_T, trans_n = CUBLAS_OP_N;
                    int8_t fast_accum = 1;
                    check_cublas(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "LtDescCreate");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)), "LtTransA");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)), "LtTransB");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)), "LtFastAcc");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32_, sizeof(d_one_f32_)), "LtScaleA");
                    check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_gemm_a_scale_, sizeof(d_gemm_a_scale_)), "LtScaleB");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, sub.K, sub.N, sub.K), "LtLayA");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, sub.K, M, sub.K), "LtLayB");
                    check_cublas(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, sub.N, M, sub.N), "LtLayC");
                    cublasLtMatmulPreference_t pref = nullptr;
                    size_t ws_bytes = cublas_ws_bytes_;
                    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "LtPref");
                    check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)), "LtPrefWs");
                    cublasLtMatmulHeuristicResult_t heur{};
                    int returned = 0;
                    check_cublas(cublasLtMatmulAlgoGetHeuristic(
                        cublas_lt_, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &returned), "LtHeur");
                    cublasLtMatmulPreferenceDestroy(pref);
                    if (returned > 0) { pl.algo = heur.algo; pl.has_algo = true; }
                    pit = fp8_lt_plans_.emplace(pkey, pl).first;
                }
                const Fp8LtPlan& pl = pit->second;
                const float alpha = 1.0f / kQ5hFp8Mul, zero = 0.0f;
                const auto status = cublasLtMatmul(
                    cublas_lt_, pl.desc, &alpha,
                    reinterpret_cast<const uint8_t*>(d_gemm_b_dequant_), pl.la,
                    d_gemm_a_fp8_, pl.lb,
                    &zero, C, pl.lc, C, pl.lc,
                    pl.has_algo ? &pl.algo : nullptr,
                    d_cublas_ws_, cublas_ws_bytes_, stream_);
                if (status == CUBLAS_STATUS_SUCCESS) return;
                // Some FP8 plans fail for irregular prefill lengths. Only retry a
                // full overwrite (beta == 0) after ruling out asynchronous errors.
                if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_INTERNAL_ERROR)
                    check_cublas(status, "cublasLtMatmul Q5H-FP8");
                check_cuda(cudaStreamSynchronize(stream_), "FP8 prefill before BF16 retry");
                std::fprintf(stderr, "Q5H-FP8 status=%d M=%d N=%d K=%d, retrying in BF16\n",
                             static_cast<int>(status), M, sub.N, sub.K);
            }
            launch_hadamard_rotate_128_bf16(A, d_x_rot_, M, sub.K, stream_);
            const size_t need_elems = static_cast<size_t>(std::min(sub.N, kMaxChunkN)) * sub.K;
            if (need_elems > gemm_b_dequant_cap_) {
                if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(need_elems, "gemm_b_dequant");
                gemm_b_dequant_cap_ = need_elems;
            }
            for (int n0 = 0; n0 < sub.N; n0 += kMaxChunkN) {
                int cn = std::min(kMaxChunkN, sub.N - n0);
                const uint32_t* hi_ptr = (!use_q4m && sub.d_q5h_hi != nullptr)
                                             ? (sub.d_q5h_hi + static_cast<size_t>(n0) * (sub.K / 32))
                                             : nullptr;
                launch_dequant_q5h(
                    sub.d_weight_fp8 + static_cast<size_t>(n0) * (sub.K / 2),
                    hi_ptr,
                    reinterpret_cast<const uint16_t*>(sub.d_q5h_scales) + static_cast<size_t>(n0) * (sub.K / 64),
                    d_gemm_b_dequant_, cn, sub.K, use_fp16_gemm_fallback_, stream_);
                gemm_bf16(d_x_rot_, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_),
                          C + col_offset + n0, M, cn, sub.K, beta, ldc);
            }
            return;
        }

        // Blackwell SM120a Native Block-Scaled FP4 (VEC16_UE4M3) & MXFP8 (VEC32_UE8M0) TC
        //   - M>=3 enabled with M_pad=64
        //   - M-Ext (R=2..4) residual activation quantization packed into free M_pad=64 rows for M=3..16 (cos>=0.9999!)
        //   - cuBLASLt 12.8 Stream-K bug guard (forbid SPLITK!=1 for M_pad>=128)
        //   - Cold-HBM heuristic autotune across up to 32 candidates (D2C_LT_AUTOTUNE)
        //   - Fused ReLU^2 activation quantization on mlp_down_proj (eliminates [M, 12288] BF16 roundtrip)
        constexpr int kSm120BlockScaledMinM = 24;
        auto run_sm120_block_scaled_tc = [&](bool is_nvfp4) -> bool {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
            // live PRO 6000 Blackwell A/B:
            //   - M < 24: Marlin WMMA / GEMV beats M_pad=64 cublasLt by 1.6-1.8x (B=4/8 & loop_draft!)
            //     AND keeps exact BF16 activations for M=17 golden prompt!
            //   - M = 24..32: M_pad=64 gives FREE R=2 M-Ext residual rows (cos >= 0.99996!)
            //   - M >= 64 & M == M_pad & uniform row_scale2 & !is_sliced: direct-to-C alpha epilogue (0 copy!)
            if (!use_sm120_fp4_tc_ || !cublas_lt_ || M < kSm120BlockScaledMinM || (sub.N & 15) != 0 || (sub.K & 63) != 0) {
                return false;
            }
            const int mext_r = (is_nvfp4 && M >= kSm120BlockScaledMinM && M <= 64) ? 2 : 1;
            const int M_eff = M * mext_r;
            const int M_pad = (M_eff <= 64) ? 64
                            : (M_eff <= 256) ? (((M_eff + 63) / 64) * 64)
                            : (((M_eff + 127) / 128) * 128);
            const int blk_sz = is_nvfp4 ? 16 : 32;
            const int n_blks = sub.K / blk_sz;
            const int kb_pad = ((n_blks + 3) / 4) * 4;
            const int n_pad = ((sub.N + 127) / 128) * 128;
            const int r_pad = ((M_pad + 127) / 128) * 128;

            // 1. Lazily pre-swizzle weight block scales once per weight tensor (128x4 layout)
            auto sc_it = sm120_swiz_scales_.find(sub.d_block_scales);
            uint8_t* w_sc_swiz = nullptr;
            if (sc_it == sm120_swiz_scales_.end()) {
                const size_t swiz_bytes = static_cast<size_t>(n_pad) * kb_pad;
                w_sc_swiz = alloc_gpu_buf<uint8_t>(swiz_bytes, "sm120_w_sc_swiz");
                launch_swizzle_blk128x4_scales(sub.d_block_scales, w_sc_swiz, sub.N, n_blks, stream_);
                sm120_swiz_scales_[sub.d_block_scales] = w_sc_swiz;
            } else {
                w_sc_swiz = sc_it->second;
            }

            // 2. Dynamically quantize BF16 activation A[M, K] -> padded FP4/MXFP8 + 128x4 swizzled scales
            const size_t x_q_bytes = static_cast<size_t>(M_pad) * (is_nvfp4 ? (sub.K / 2) : sub.K);
            const size_t x_sc_bytes = static_cast<size_t>(r_pad) * kb_pad;
            const size_t y_pad_elems = static_cast<size_t>(M_pad) * sub.N;
            if (x_q_bytes > sm120_x_q_cap_) {
                if (d_sm120_x_q_) cudaFree(d_sm120_x_q_);
                d_sm120_x_q_ = alloc_gpu_buf<uint8_t>(x_q_bytes, "sm120_x_q");
                sm120_x_q_cap_ = x_q_bytes;
            }
            if (x_sc_bytes > sm120_x_sc_cap_) {
                if (d_sm120_x_sc_) cudaFree(d_sm120_x_sc_);
                d_sm120_x_sc_ = alloc_gpu_buf<uint8_t>(x_sc_bytes, "sm120_x_sc");
                sm120_x_sc_cap_ = x_sc_bytes;
            }
            if (y_pad_elems > sm120_y_pad_cap_) {
                if (d_sm120_y_pad_) cudaFree(d_sm120_y_pad_);
                d_sm120_y_pad_ = alloc_gpu_buf<__nv_bfloat16>(y_pad_elems, "sm120_y_pad");
                sm120_y_pad_cap_ = y_pad_elems;
            }

            if (is_nvfp4) {
                if (mext_r > 1) {
                    launch_quantize_bf16_to_nvfp4_mext_swizzled(
                        A, d_sm120_x_q_, d_sm120_x_sc_, M, M_pad, sub.K, mext_r, stream_, fused_input_relu2);
                } else {
                    launch_quantize_bf16_to_nvfp4_swizzled(
                        A, d_sm120_x_q_, d_sm120_x_sc_, M, M_pad, sub.K, stream_, fused_input_relu2);
                }
            } else {
                launch_quantize_bf16_to_mxfp8_swizzled(
                    A, d_sm120_x_q_, d_sm120_x_sc_, M, M_pad, sub.K, stream_, fused_input_relu2);
            }

            // 3. Cached cublasLtMatmul plan with Stream-K bug guard (#717) & Cold-HBM Autotune
            static const bool s_no_sk_all = []() {
                const char* ev = std::getenv("D2C_NVFP4_NO_STREAMK");
                return (ev && std::atoi(ev) != 0);
            }();
            // Note (live RTX PRO 6000 Blackwell CUDA 13.5 A/B):
            //   cuBLASLt 13.5 heuristic #0 is deterministic and matches cold-autotuned 8K/16K throughput
            //   within 0.1% while avoiding 78 ms cold-start stall AND avoiding non-deterministic/inaccurate
            //   secondary heuristics (heurs[ci>0] caused K=2 cos to fluctuate 0.965..0.991). Keep opt-in!
            static const bool s_autotune = []() {
                const char* ev = std::getenv("D2C_LT_AUTOTUNE");
                return (ev && ev[0] == '1');
            }();
            const bool forbid_streamk = is_nvfp4;
            const bool can_pad_c = (M == M_pad) ||
                                   (M_pad <= max_tokens_ && C != d_last_hidden_ && C != d_logits_bf16_ &&
                                    (beta == 0.0f || C == d_normed_));
            const bool direct_c = can_pad_c && (mext_r == 1) && sub.has_uniform_row_scale &&
                                  ((col_offset & 7) == 0) && ((ldc & 7) == 0);
            const int lc_ld = direct_c ? ldc : sub.N;
            // Collision-free 60-bit plan key: (M_pad/64:12 | lc_ld:18 | N:18 | K/64:10 | is_nvfp4:1 | forbid_sk:1)
            const uint64_t pkey = (static_cast<uint64_t>(M_pad >> 6) << 48)
                                | (static_cast<uint64_t>(lc_ld) << 30)
                                | (static_cast<uint64_t>(sub.N) << 12)
                                | (static_cast<uint64_t>(sub.K >> 6) << 2)
                                | (static_cast<uint64_t>(is_nvfp4 ? 1 : 0) << 1)
                                | static_cast<uint64_t>(forbid_streamk ? 1 : 0);
            auto pit = sm120_lt_plans_.find(pkey);
            if (pit == sm120_lt_plans_.end()) {
                Sm120LtPlan p;
                cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
                cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                cublasLtMatmulMatrixScale_t smode = is_nvfp4
                    ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                    : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swiz, sizeof(w_sc_swiz));
                cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sm120_x_sc_, sizeof(d_sm120_x_sc_));
                cudaDataType_t ab_type = is_nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
                cublasLtMatrixLayoutCreate(&p.la, ab_type, sub.K, sub.N, sub.K);
                cublasLtMatrixLayoutCreate(&p.lb, ab_type, sub.K, M_pad, sub.K);
                cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_16BF, sub.N, M_pad, lc_ld);
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                size_t ws_bytes = cublas_ws_bytes_;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                constexpr int kMaxHeurs = 32;
                cublasLtMatmulHeuristicResult_t heurs[kMaxHeurs]{};
                int ret = 0;
                if (cublasLtMatmulAlgoGetHeuristic(cublas_lt_, p.desc, p.la, p.lb, p.lc, p.lc, pref, kMaxHeurs, heurs, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
                    if (forbid_streamk) {
                        int w = 0;
                        for (int ci = 0; ci < ret; ++ci) {
                            int sk = 1; size_t sz = 0;
                            cublasLtMatmulAlgoConfigGetAttribute(&heurs[ci].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
                            if (sk == 1) heurs[w++] = heurs[ci];
                        }
                        if (w > 0) ret = w;
                    }
                    p.algo = heurs[0].algo;
                    p.valid = true;
                    // Cold-HBM candidate autotune when not inside CUDA Graph capture
                    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                    cudaStreamIsCapturing(stream_, &cap_st);
                    if (s_autotune && ret > 1 && lc_ld == sub.N && cap_st == cudaStreamCaptureStatusNone) {
                        float alpha_t = 1.0f, zero_t = 0.0f;
                        cudaEvent_t ev0, ev1;
                        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
                        float best_ms = 1e30f;
                        int best_i = 0;
                        const int n_iters = (M_pad <= 64) ? 6 : 3;
                        for (int ci = 0; ci < ret; ++ci) {
                            if (cublasLtMatmul(cublas_lt_, p.desc, &alpha_t,
                                               sub.d_weight_fp8, p.la, d_sm120_x_q_, p.lb, &zero_t,
                                               d_sm120_y_pad_, p.lc, d_sm120_y_pad_, p.lc,
                                               &heurs[ci].algo, d_cublas_ws_, ws_bytes, stream_) != CUBLAS_STATUS_SUCCESS) {
                                continue;
                            }
                            cudaEventRecord(ev0, stream_);
                            for (int r = 0; r < n_iters; ++r) {
                                cublasLtMatmul(cublas_lt_, p.desc, &alpha_t,
                                               sub.d_weight_fp8, p.la, d_sm120_x_q_, p.lb, &zero_t,
                                               d_sm120_y_pad_, p.lc, d_sm120_y_pad_, p.lc,
                                               &heurs[ci].algo, d_cublas_ws_, ws_bytes, stream_);
                            }
                            cudaEventRecord(ev1, stream_);
                            cudaEventSynchronize(ev1);
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ev0, ev1);
                            if (ms < best_ms) { best_ms = ms; best_i = ci; }
                        }
                        p.algo = heurs[best_i].algo;
                        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
                    }
                }
                cublasLtMatmulPreferenceDestroy(pref);
                pit = sm120_lt_plans_.emplace(pkey, p).first;
            }
            if (!pit->second.valid) return false;

            cublasLtMatmulDescSetAttribute(pit->second.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swiz, sizeof(w_sc_swiz));
            cublasLtMatmulDescSetAttribute(pit->second.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sm120_x_sc_, sizeof(d_sm120_x_sc_));
            if (direct_c) {
                float alpha = is_nvfp4 ? sub.uniform_row_scale : 1.0f;
                float beta_c = beta;
                __nv_bfloat16* c_dst = C + col_offset;
                if (cublasLtMatmul(cublas_lt_, pit->second.desc, &alpha,
                                   sub.d_weight_fp8, pit->second.la,
                                   d_sm120_x_q_, pit->second.lb, &beta_c,
                                   c_dst, pit->second.lc, c_dst, pit->second.lc,
                                   &pit->second.algo, d_cublas_ws_, cublas_ws_bytes_, stream_) != CUBLAS_STATUS_SUCCESS) {
                    return false;
                }
                return true;
            }
            float alpha = 1.0f, zero_b = 0.0f;
            if (cublasLtMatmul(cublas_lt_, pit->second.desc, &alpha,
                               sub.d_weight_fp8, pit->second.la,
                               d_sm120_x_q_, pit->second.lb, &zero_b,
                               d_sm120_y_pad_, pit->second.lc, d_sm120_y_pad_, pit->second.lc,
                               &pit->second.algo, d_cublas_ws_, cublas_ws_bytes_, stream_) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            if (mext_r > 1) {
                launch_apply_row_scales_mext_strided_bf16(
                    d_sm120_y_pad_, is_nvfp4 ? sub.d_row_scales : nullptr,
                    C, M, sub.N, mext_r, col_offset, ldc, beta, stream_);
            } else {
                launch_apply_row_scales_strided_bf16(
                    d_sm120_y_pad_, is_nvfp4 ? sub.d_row_scales : nullptr,
                    C, M, sub.N, col_offset, ldc, beta, stream_);
            }
            return true;
#else
            (void)is_nvfp4;
            return false;
#endif
        };

        // Official NVFP4 (block-16)
        if (sub.quant == LinearQuantKind::NVFP4) {
            if (run_sm120_block_scaled_tc(/*is_nvfp4=*/true)) {
                return;
            }
            if (use_marlin_wmma_ && M >= 2 && M <= 32 && (sub.K & 255) == 0) {
                launch_marlin_wmma_nvfp4(A,
                                         sub.d_weight_fp8, sub.d_block_scales, sub.d_row_scales,
                                         C, M, sub.N, sub.K, col_offset, ldc, beta, stream_,
                                         ensure_marlin_split_k(M, sub.N, sub.K));
                return;
            }
            if (M >= 1 && M <= 8 && (sub.K & 31) == 0) {
                launch_gemv_nvfp4(A, sub.d_weight_fp8, sub.d_block_scales, sub.d_row_scales,
                                  C, M, sub.N, sub.K, col_offset, ldc, beta, stream_);
                return;
            }
            constexpr int kMaxChunkN = 16384;
            const size_t need_elems = static_cast<size_t>(std::min(sub.N, kMaxChunkN)) * sub.K;
            if (need_elems > gemm_b_dequant_cap_) {
                if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(need_elems, "gemm_b_dequant");
                gemm_b_dequant_cap_ = need_elems;
            }
            for (int n0 = 0; n0 < sub.N; n0 += kMaxChunkN) {
                int cn = std::min(kMaxChunkN, sub.N - n0);
                launch_dequant_nvfp4(sub.d_weight_fp8 + static_cast<size_t>(n0) * (sub.K / 2),
                                     sub.d_block_scales + static_cast<size_t>(n0) * (sub.K / 16),
                                     sub.d_row_scales + n0,
                                     d_gemm_b_dequant_, cn, sub.K, use_fp16_gemm_fallback_, stream_);
                gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_),
                          C + col_offset + n0, M, cn, sub.K, beta, ldc);
            }
            return;
        }

        // Official MXFP8 (block-32 UE8M0)
        if (sub.quant == LinearQuantKind::MXFP8) {
            if (run_sm120_block_scaled_tc(/*is_nvfp4=*/false)) {
                return;
            }
            if (use_marlin_wmma_ && M >= 2 && M <= 32 && (sub.K & 127) == 0) {
                launch_marlin_wmma_mxfp8(A,
                                         sub.d_weight_fp8, sub.d_block_scales,
                                         C, M, sub.N, sub.K, col_offset, ldc, beta, stream_,
                                         ensure_marlin_split_k(M, sub.N, sub.K));
                return;
            }
            if (M >= 1 && M <= 8 && (sub.K & 31) == 0) {
                launch_gemv_mxfp8(A, sub.d_weight_fp8, sub.d_block_scales,
                                  C, M, sub.N, sub.K, col_offset, ldc, beta, stream_);
                return;
            }
            constexpr int kMaxChunkN = 16384;
            const size_t need_elems = static_cast<size_t>(std::min(sub.N, kMaxChunkN)) * sub.K;
            if (need_elems > gemm_b_dequant_cap_) {
                if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
                d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(need_elems, "gemm_b_dequant");
                gemm_b_dequant_cap_ = need_elems;
            }
            for (int n0 = 0; n0 < sub.N; n0 += kMaxChunkN) {
                int cn = std::min(kMaxChunkN, sub.N - n0);
                launch_dequant_mxfp8(sub.d_weight_fp8 + static_cast<size_t>(n0) * sub.K,
                                     sub.d_block_scales + static_cast<size_t>(n0) * (sub.K / 32),
                                     d_gemm_b_dequant_, cn, sub.K, use_fp16_gemm_fallback_, stream_);
                gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_),
                          C + col_offset + n0, M, cn, sub.K, beta, ldc);
            }
            return;
        }

        // Per-row FP8 E4M3FN
        if (use_marlin_wmma_ && !use_fp8_tc_gemm_ && M >= 3 && M <= 32 && (sub.K & 127) == 0) {
            launch_marlin_wmma_fp8(A,
                                   sub.d_weight_fp8, sub.d_row_scales,
                                   C, M, sub.N, sub.K, col_offset, ldc, beta, stream_,
                                   ensure_marlin_split_k(M, sub.N, sub.K));
            return;
        }
        const int gemv_max_m = use_fp8_tc_gemm_ ? 4 : 8;
        if (M >= 1 && M <= gemv_max_m && (sub.K & 15) == 0 && !is_sliced) {
            launch_gemv_fp8(A, sub.d_weight_fp8, sub.d_row_scales, C, M, sub.N, sub.K, beta, stream_);
            return;
        }
        if (M >= 128 && use_int8_prefill_ && !use_fp8_tc_gemm_ && (sub.K & 15) == 0 && (sub.N & 3) == 0) {
            run_int8_tc_prefill(0);
            return;
        }
        if (use_fp8_tc_gemm_ && beta == 0.0f && !is_sliced && (sub.K & 15) == 0 && (sub.N & 15) == 0) {
            const size_t a_elems = static_cast<size_t>(M) * sub.K;
            if (a_elems > gemm_a_fp8_cap_) {
                if (d_gemm_a_fp8_) cudaFree(d_gemm_a_fp8_);
                d_gemm_a_fp8_ = alloc_gpu_buf<uint8_t>(a_elems, "gemm_a_fp8");
                gemm_a_fp8_cap_ = a_elems;
            }
            launch_quantize_bf16_to_fp8_tensor(A, d_gemm_a_fp8_, d_gemm_a_scale_, static_cast<int>(a_elems), stream_);

            // Persistent cached cublasLtMatmul plan keyed by (M, N, K) —
            // eliminates per-GEMM Create/Destroy/Heuristic host churn & unlocks CUDA Graph capture for B>=5 FP8!
            const uint64_t pkey = (static_cast<uint64_t>(M) << 36)
                                | (static_cast<uint64_t>(sub.N) << 18)
                                | static_cast<uint64_t>(sub.K);
            auto pit = fp8_lt_plans_.find(pkey);
            if (pit == fp8_lt_plans_.end()) {
                Fp8LtPlan pl;
                cublasOperation_t trans_t = CUBLAS_OP_T;
                cublasOperation_t trans_n = CUBLAS_OP_N;
                int8_t fast_accum = 1;
                check_cublas(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "LtDescCreate");
                check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t)), "LtTransA");
                check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n)), "LtTransB");
                check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)), "LtFastAcc");
                check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one_f32_, sizeof(d_one_f32_)), "LtScaleA");
                check_cublas(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_gemm_a_scale_, sizeof(d_gemm_a_scale_)), "LtScaleB");

                check_cublas(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, sub.K, sub.N, sub.K), "LtLayA");
                check_cublas(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, sub.K, M, sub.K), "LtLayB");
                check_cublas(cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, sub.N, M, sub.N), "LtLayC");

                cublasLtMatmulPreference_t pref = nullptr;
                size_t ws_bytes = cublas_ws_bytes_;
                check_cublas(cublasLtMatmulPreferenceCreate(&pref), "LtPref");
                check_cublas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)), "LtPrefWs");

                cublasLtMatmulHeuristicResult_t heur{};
                int returned = 0;
                check_cublas(cublasLtMatmulAlgoGetHeuristic(
                    cublas_lt_, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &returned), "LtHeur");
                cublasLtMatmulPreferenceDestroy(pref);
                if (returned > 0) {
                    pl.algo = heur.algo;
                    pl.has_algo = true;
                }
                pit = fp8_lt_plans_.emplace(pkey, pl).first;
            }
            const Fp8LtPlan& pl = pit->second;
            const float alpha = 1.0f;
            const float zero = 0.0f;
            check_cublas(cublasLtMatmul(
                cublas_lt_, pl.desc, &alpha,
                sub.d_weight_fp8, pl.la,
                d_gemm_a_fp8_, pl.lb,
                &zero,
                C, pl.lc,
                C, pl.lc,
                pl.has_algo ? &pl.algo : nullptr,
                d_cublas_ws_, cublas_ws_bytes_, stream_), "cublasLtMatmul FP8");

            launch_apply_row_scales_bf16(C, sub.d_row_scales, M, sub.N, stream_);
            return;
        }

        constexpr int kMaxChunkN = 16384;
        const size_t need_elems = static_cast<size_t>(std::min(sub.N, kMaxChunkN)) * sub.K;
        if (need_elems > gemm_b_dequant_cap_) {
            if (d_gemm_b_dequant_) cudaFree(d_gemm_b_dequant_);
            d_gemm_b_dequant_ = alloc_gpu_buf<uint16_t>(need_elems, "gemm_b_dequant");
            gemm_b_dequant_cap_ = need_elems;
        }
        if (sub.N <= kMaxChunkN) {
            launch_dequant_fp8_rowwise(sub.d_weight_fp8, sub.d_row_scales, d_gemm_b_dequant_,
                                       sub.N, sub.K, use_fp16_gemm_fallback_, stream_);
            gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_), C, M, sub.N, sub.K, beta);
        } else {
            for (int n0 = 0; n0 < sub.N; n0 += kMaxChunkN) {
                int cn = std::min(kMaxChunkN, sub.N - n0);
                launch_dequant_fp8_rowwise(sub.d_weight_fp8 + static_cast<size_t>(n0) * sub.K,
                                           sub.d_row_scales + n0, d_gemm_b_dequant_,
                                           cn, sub.K, use_fp16_gemm_fallback_, stream_);
                if (M == 1) {
                    gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_), C + n0, 1, cn, sub.K, beta);
                } else {
                    __nv_bfloat16* tmp_c = reinterpret_cast<__nv_bfloat16*>(d_logits_f32_);
                    gemm_bf16(A, reinterpret_cast<const __nv_bfloat16*>(d_gemm_b_dequant_), tmp_c, M, cn, sub.K, 0.0f);
                    check_cuda(cudaMemcpy2DAsync(
                        C + n0, static_cast<size_t>(sub.N) * sizeof(__nv_bfloat16),
                        tmp_c, static_cast<size_t>(cn) * sizeof(__nv_bfloat16),
                        static_cast<size_t>(cn) * sizeof(__nv_bfloat16), static_cast<size_t>(M),
                        cudaMemcpyDeviceToDevice, stream_), "slice_copy_fp8_lmhead");
                }
            }
        }
    };

    if (W.sub_weights.empty()) {
        run_one(W, 0, W.N);
    } else {
        for (const auto& sw : W.sub_weights) {
            run_one(sw, sw.col_offset, W.N);
        }
    }
}

std::vector<float> CudaInferenceEngine::download_bf16_as_f32(const __nv_bfloat16* d_ptr, size_t numel) const {
    std::vector<uint16_t> host_bf16(numel);
    cudaMemcpy(host_bf16.data(), d_ptr, numel * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    std::vector<float> out(numel);
    for (size_t i = 0; i < numel; ++i) {
        uint32_t u = static_cast<uint32_t>(host_bf16[i]) << 16;
        std::memcpy(&out[i], &u, sizeof(float));
    }
    return out;
}

std::vector<float> CudaInferenceEngine::download_f32(const float* d_ptr, size_t numel) const {
    std::vector<float> out(numel);
    cudaMemcpy(out.data(), d_ptr, numel * sizeof(float), cudaMemcpyDeviceToHost);
    return out;
}

void CudaInferenceEngine::run_layer(
    int layer_idx,
    __nv_bfloat16* d_hidden,
    int copy_idx,
    int num_tokens,
    int num_seqs,
    int max_seq_tokens,
    int max_kv_len,
    int total_chunks,
    const int32_t* d_cond_rows,
    int loop_idx,
    bool skip_pre_norm,
    const __nv_bfloat16* next_norm_w,
    const __nv_bfloat16* next_cond_table,
    bool verify_snap,
    bool has_lora,
    DebugCapture* dbg,
    bool state_update_only,
    bool use_last_loop_stash) {
    const auto& lw = weights_.layers[layer_idx];
    const int H = cfg_.hidden_size;
    const int R = cfg_.loop_adapter_rank;
    const int cond_stride = 3 * H + R;

    auto apply_lora = [&](int proj, const __nv_bfloat16* X, __nv_bfloat16* Y, int N, int K) {
        if (!has_lora || lora_max_rank_ <= 0 || lora_num_slots_ <= 1) return;
        const int idx = layer_idx * kLoraProjTypes + proj;
        if (idx >= static_cast<int>(d_lora_A_tbl_.size())) return;
        launch_lora_sgmv_bf16(
            X, Y,
            const_cast<const __nv_bfloat16* const*>(d_lora_A_tbl_[idx]),
            const_cast<const __nv_bfloat16* const*>(d_lora_B_tbl_[idx]),
            d_lora_ranks_, d_lora_scales_, d_token_adapter_ids_, d_lora_mid_,
            num_tokens, N, K, 0, N, lora_max_rank_, lora_num_slots_, stream_);
    };

    // 1. Pre-norm (+ optional FiLM + rank-256 loop adapter)
    if (d_cond_rows != nullptr && lw.has_loop_cond) {
        if (!skip_pre_norm) {
            launch_rmsnorm_film_bf16(
                d_hidden, lw.d_norm, lw.d_cond_table, d_cond_rows,
                d_normed_, num_tokens, H, cond_stride, cfg_.rms_norm_eps, stream_);
        }
        // y = y + up_proj(adapter_gate * down_proj(y))
        if (lw.cond_down_proj.quant == LinearQuantKind::BF16 && num_tokens >= 1 && num_tokens <= 4 && (H & 7) == 0) {
            // Fused Split-K down_proj + adapter_gate multiply!
            launch_gemv_bf16(
                d_normed_, lw.cond_down_proj.d_weight, d_adapter_,
                num_tokens, R, H, 0.0f, use_fp16_gemm_fallback_, stream_,
                lw.d_cond_table, d_cond_rows, 3 * H, cond_stride);
            gemm_linear(d_adapter_, lw.cond_up_proj, d_normed_, num_tokens, 1.0f);
        } else if (lw.cond_up_proj.quant == LinearQuantKind::Q5H && lw.cond_up_proj.sub_weights.empty() &&
                   num_tokens >= 1 && num_tokens <= 32 && (R & 255) == 0 &&
                   static_cast<size_t>(num_tokens) * R <= x_rot_cap_) {
            // Fused adapter_gate * down_proj -> Hadamard-128 FP16 directly into cond_up_proj (saves 110 launches/step!)
            gemm_linear(d_normed_, lw.cond_down_proj, d_adapter_, num_tokens, 0.0f);
            launch_mul_adapter_gate_hadamard_128_f16(
                d_adapter_, lw.d_cond_table, d_cond_rows, reinterpret_cast<uint16_t*>(d_x_rot_),
                num_tokens, H, R, cond_stride, stream_);
            gemm_linear(d_adapter_, lw.cond_up_proj, d_normed_, num_tokens, 1.0f, /*input_pre_rotated_f16=*/true);
        } else {
            static const int s_adapter_mxfp8 = []() {
                const char* ev = std::getenv("D2C_ADAPTER_MXFP8");
                return (ev != nullptr) ? (std::atoi(ev) != 0 ? 1 : 0) : -1;
            }();
            const bool want_adapter_mxfp8 = (s_adapter_mxfp8 >= 0)
                                          ? (s_adapter_mxfp8 != 0)
                                          : (weight_prec_ == WeightPrecision::Q5H ||
                                             weight_prec_ == WeightPrecision::Q5H_HQ ||
                                             weight_prec_ == WeightPrecision::Q4H ||
                                             weight_prec_ == WeightPrecision::FP8);
            bool ran_mxfp8_adapter = false;
            if (use_sm120_fp4_tc_ && want_adapter_mxfp8 &&
                num_tokens >= 128 && (R & 63) == 0 && (H & 63) == 0 &&
                lw.cond_down_proj.quant == LinearQuantKind::BF16 && lw.cond_down_proj.sub_weights.empty() &&
                lw.cond_up_proj.quant == LinearQuantKind::BF16 && lw.cond_up_proj.sub_weights.empty()) {
                const int M_pad = ((num_tokens + 127) / 128) * 128;
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                cudaStreamIsCapturing(stream_, &cap_st);
                auto get_or_cache_mxfp8 = [&](const Bf16LinearWeight& w) -> Sm120Mxfp8CachedWeight {
                    auto it = sm120_adapter_mxfp8_.find(w.d_weight);
                    if (it != sm120_adapter_mxfp8_.end()) return it->second;
                    if (cap_st != cudaStreamCaptureStatusNone) return {};
                    size_t free_b = 0, total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (4ULL << 30)) return {};
                    const int n_pad = ((w.N + 127) / 128) * 128;
                    const int kb_pad = (((w.K >> 5) + 3) / 4) * 4;
                    Sm120Mxfp8CachedWeight cw;
                    cw.d_q = alloc_gpu_buf<uint8_t>(static_cast<size_t>(n_pad) * w.K, "adapter_mxfp8_q");
                    cw.d_sc = alloc_gpu_buf<uint8_t>(static_cast<size_t>(n_pad) * kb_pad, "adapter_mxfp8_sc");
                    launch_quantize_bf16_to_mxfp8_swizzled(w.d_weight, cw.d_q, cw.d_sc, w.N, n_pad, w.K, stream_, false);
                    sm120_adapter_mxfp8_[w.d_weight] = cw;
                    return cw;
                };
                if (M_pad <= max_tokens_) {
                    auto down_w = get_or_cache_mxfp8(lw.cond_down_proj);
                    auto up_w = get_or_cache_mxfp8(lw.cond_up_proj);
                    if (down_w.d_q && up_w.d_q) {
                        const int kb_h = (((H >> 5) + 3) / 4) * 4;
                        const size_t x_q_b = static_cast<size_t>(M_pad) * H;
                        const size_t x_sc_b = static_cast<size_t>(M_pad) * kb_h;
                        if (x_q_b > sm120_x_q_cap_) {
                            if (d_sm120_x_q_) cudaFree(d_sm120_x_q_);
                            d_sm120_x_q_ = alloc_gpu_buf<uint8_t>(x_q_b, "sm120_x_q");
                            sm120_x_q_cap_ = x_q_b;
                        }
                        if (x_sc_b > sm120_x_sc_cap_) {
                            if (d_sm120_x_sc_) cudaFree(d_sm120_x_sc_);
                            d_sm120_x_sc_ = alloc_gpu_buf<uint8_t>(x_sc_b, "sm120_x_sc");
                            sm120_x_sc_cap_ = x_sc_b;
                        }
                        launch_quantize_bf16_to_mxfp8_swizzled(d_normed_, d_sm120_x_q_, d_sm120_x_sc_, num_tokens, M_pad, H, stream_, false);
                        if (run_sm120_mxfp8_direct(down_w.d_q, down_w.d_sc, d_sm120_x_q_, d_sm120_x_sc_,
                                                   d_adapter_, M_pad, R, H, R, 0.0f)) {
                            launch_mul_adapter_gate_to_mxfp8_swizzled(
                                d_adapter_, lw.d_cond_table, d_cond_rows, d_sm120_x_q_, d_sm120_x_sc_,
                                num_tokens, M_pad, H, R, cond_stride, stream_);
                            ran_mxfp8_adapter = run_sm120_mxfp8_direct(
                                up_w.d_q, up_w.d_sc, d_sm120_x_q_, d_sm120_x_sc_,
                                d_normed_, M_pad, H, R, H, 1.0f);
                        }
                    }
                }
            }
            if (!ran_mxfp8_adapter) {
                gemm_linear(d_normed_, lw.cond_down_proj, d_adapter_, num_tokens, 0.0f);
                launch_mul_adapter_gate_bf16(d_adapter_, lw.d_cond_table, d_cond_rows, num_tokens, H, R, cond_stride, stream_);
                gemm_linear(d_adapter_, lw.cond_up_proj, d_normed_, num_tokens, 1.0f);
            }
        }
    } else if (!skip_pre_norm) {
        launch_rmsnorm_bf16(d_hidden, lw.d_norm, d_normed_, num_tokens, H, cfg_.rms_norm_eps, stream_);
    }

    if (dbg && dbg->enabled && layer_idx == 0) {
        cudaStreamSynchronize(stream_);
        dbg->tensors["layer0_norm_out"] = download_bf16_as_f32(d_normed_, static_cast<size_t>(num_tokens) * H);
    }

    // 2. Mixer
    if (lw.type == LayerType::LinearAttention) {
        const int in_proj_dim = cfg_.gdp_in_proj_dim();
        const int v_dim = cfg_.gdp_value_dim();
        const int conv_dim = cfg_.gdp_conv_dim();
        const int m = cfg_.linear_num_householder;
        const int b_off = v_dim + conv_dim;
        const int a_off = b_off + m * cfg_.linear_num_value_heads;
        const int cslot = gdp_cache_map_[layer_idx][copy_idx];

        gemm_linear(d_normed_, lw.gdp_in_proj, d_gdp_proj_, num_tokens, 0.0f,
                    /*input_pre_rotated_f16=*/false, /*fused_input_relu2=*/false, /*allow_w4a4=*/true);
        apply_lora(0, d_normed_, d_gdp_proj_, in_proj_dim, H);
        __nv_bfloat16* conv_snap = (verify_snap && cslot < static_cast<int>(d_verify_snap_conv_.size()))
                                       ? d_verify_snap_conv_[cslot] : nullptr;
        float* ssm_snap = (verify_snap && cslot < static_cast<int>(d_verify_snap_ssm_.size()))
                              ? d_verify_snap_ssm_[cslot] : nullptr;
        const int snap_stride = (active_snap_stride_ > 0) ? active_snap_stride_ : max_spec_tokens_;
        launch_gdp_causal_conv1d_silu_bf16(
            d_gdp_proj_, lw.d_conv1d, d_gdp_conv_[cslot], d_gdp_conv_out_,
            d_seq_starts_, d_seq_slots_, num_seqs, conv_dim, in_proj_dim, v_dim, stream_,
            conv_snap, snap_stride, max_seq_tokens);
        // 2-Phase Fused Register-H Chunked WY Tensor-Core GDP Prefill vs 4-Warp Sequential GDP!
        void* ssm_ptr = use_ssm_fp16_ ? static_cast<void*>(d_gdp_ssm_fp16_[cslot])
                                      : static_cast<void*>(d_gdp_ssm_[cslot]);
        float* ssm_sc_ptr = use_ssm_fp16_ ? d_gdp_ssm_scale_[cslot] : nullptr;
        if (total_chunks > 0 && ssm_snap == nullptr && m == 3) {
            launch_gdp_fused_wy_prefill_bf16(
                d_gdp_conv_out_, d_gdp_proj_, lw.d_A_log, lw.d_dt_bias,
                ssm_ptr, ssm_sc_ptr, use_ssm_fp16_, d_gdp_core_,
                d_chunk_tok0_, d_chunk_len_, d_seq_chunk_starts_, d_seq_slots_,
                d_gdp_wy_K_norm_, d_gdp_wy_Q_norm_, d_gdp_wy_A_raw_, d_gdp_wy_M_raw_,
                num_seqs, total_chunks, in_proj_dim, b_off, a_off,
                cfg_.linear_num_value_heads, cfg_.linear_num_key_heads, stream_,
                d_gdp_wy_W_, reinterpret_cast<uint16_t*>(d_gdp_wy_U_), d_gdp_wy_G_, d_gdp_wy_H_);
        } else {
            const float* packed_kq_ptr = nullptr;
            if (!use_ssm_fp16_ && use_gdp_prepack_ && ssm_snap == nullptr && max_seq_tokens > 1 && m == 3) {
                const size_t need_kq = static_cast<size_t>(num_tokens) * cfg_.linear_num_key_heads * 4 * cfg_.linear_key_head_dim;
                if (need_kq > gdp_packed_kq_cap_) {
                    free_gpu_buf(d_gdp_packed_kq_);
                    d_gdp_packed_kq_ = alloc_gpu_buf<float>(need_kq, "gdp_packed_kq");
                    gdp_packed_kq_cap_ = need_kq;
                }
                launch_gdp_prepack_kq_f32(
                    d_gdp_conv_out_, d_gdp_packed_kq_, num_tokens,
                    cfg_.linear_num_value_heads, cfg_.linear_num_key_heads, stream_);
                packed_kq_ptr = d_gdp_packed_kq_;
            }
            launch_gdp_householder_m3_bf16(
                d_gdp_conv_out_, d_gdp_proj_, lw.d_A_log, lw.d_dt_bias,
                ssm_ptr, d_gdp_core_,
                d_seq_starts_, d_seq_slots_, num_seqs, max_seq_tokens,
                in_proj_dim, b_off, a_off,
                cfg_.linear_num_value_heads, cfg_.linear_value_head_dim,
                cfg_.linear_num_key_heads, cfg_.linear_key_head_dim,
                m, stream_, ssm_snap, snap_stride, packed_kq_ptr, ssm_sc_ptr, use_ssm_fp16_);
        }
        if (state_update_only) return;
        const bool can_fuse_gdp_norm_rot =
            !has_lora && !(dbg && dbg->enabled) &&
            lw.gdp_out_proj.quant == LinearQuantKind::Q5H && lw.gdp_out_proj.sub_weights.empty() &&
            num_tokens >= 1 && num_tokens <= 32 &&
            (v_dim / cfg_.linear_num_key_heads) == 384 && (v_dim % 384) == 0 && (v_dim & 255) == 0 &&
            static_cast<size_t>(num_tokens) * v_dim <= x_rot_cap_;
        const bool can_fuse_gdp_norm_rot_prefill =
            !has_lora && !(dbg && dbg->enabled) && use_fp8_tc_gemm_ &&
            lw.gdp_out_proj.quant == LinearQuantKind::Q5H && lw.gdp_out_proj.sub_weights.empty() &&
            num_tokens >= 128 &&
            (v_dim / cfg_.linear_num_key_heads) == 384 && (v_dim % 384) == 0 && (v_dim & 255) == 0 &&
            static_cast<size_t>(num_tokens) * v_dim <= x_rot_cap_;
        if (can_fuse_gdp_norm_rot) {
            // Fused GDP Gated Group RMSNorm + Hadamard-128 FP16 directly into gdp_out_proj (saves 56 launches/step!)
            launch_gdp_gated_group_rmsnorm_hadamard_128_f16(
                d_gdp_core_, d_gdp_proj_, lw.d_gdp_norm, reinterpret_cast<uint16_t*>(d_x_rot_),
                num_tokens, v_dim, in_proj_dim, cfg_.rms_norm_eps, stream_);
            gemm_linear(d_gdp_normed_, lw.gdp_out_proj, d_mixer_out_, num_tokens, 0.0f, /*input_pre_rotated_f16=*/true);
        } else if (can_fuse_gdp_norm_rot_prefill) {
            // Prefill Fused GDP Gated Group RMSNorm + Hadamard-128 BF16 + Absmax (0 d_gdp_normed DRAM roundtrip!)
            launch_gdp_gated_group_rmsnorm_hadamard_128_bf16_with_absmax(
                d_gdp_core_, d_gdp_proj_, lw.d_gdp_norm, d_x_rot_,
                reinterpret_cast<uint32_t*>(d_gemm_a_scale_ + 1),
                num_tokens, v_dim, in_proj_dim, cfg_.rms_norm_eps, stream_);
            gemm_linear(d_gdp_normed_, lw.gdp_out_proj, d_mixer_out_, num_tokens, 0.0f, /*input_pre_rotated_f16=*/true);
        } else {
            launch_gdp_gated_group_rmsnorm_bf16(
                d_gdp_core_, d_gdp_proj_, lw.d_gdp_norm, d_gdp_normed_,
                num_tokens, v_dim, in_proj_dim, v_dim / cfg_.linear_num_key_heads, cfg_.rms_norm_eps, stream_);
            gemm_linear(d_gdp_normed_, lw.gdp_out_proj, d_mixer_out_, num_tokens, 0.0f,
                        /*input_pre_rotated_f16=*/false, /*fused_input_relu2=*/false, /*allow_w4a4=*/true);
            apply_lora(1, d_gdp_normed_, d_mixer_out_, H, v_dim);
        }

        if (dbg && dbg->enabled && layer_idx == 0) {
            cudaStreamSynchronize(stream_);
            // Extract z from strided d_gdp_proj_
            auto full_proj = download_bf16_as_f32(d_gdp_proj_, static_cast<size_t>(num_tokens) * in_proj_dim);
            std::vector<float> z_only(static_cast<size_t>(num_tokens) * v_dim);
            for (int t = 0; t < num_tokens; ++t) {
                std::memcpy(z_only.data() + static_cast<size_t>(t) * v_dim,
                            full_proj.data() + static_cast<size_t>(t) * in_proj_dim,
                            static_cast<size_t>(v_dim) * sizeof(float));
            }
            dbg->tensors["layer0_gdp_z"] = std::move(z_only);
            dbg->tensors["layer0_gdp_conv_out"] = download_bf16_as_f32(d_gdp_conv_out_, static_cast<size_t>(num_tokens) * conv_dim);
            dbg->tensors["layer0_gdp_core_out"] = download_bf16_as_f32(d_gdp_core_, static_cast<size_t>(num_tokens) * v_dim);
            dbg->tensors["layer0_gdp_norm_out"] = download_bf16_as_f32(d_gdp_normed_, static_cast<size_t>(num_tokens) * v_dim);
            dbg->tensors["layer0_gdp_out"] = download_bf16_as_f32(d_mixer_out_, static_cast<size_t>(num_tokens) * H);
            // Transpose internal coalesced SoA conv_state [3, C] -> HF [C, 3] for golden parity check
            {
                const int cw = cfg_.linear_conv_kernel_dim - 1;
                auto raw_conv = download_bf16_as_f32(d_gdp_conv_[cslot], static_cast<size_t>(cw) * conv_dim);
                std::vector<float> hf_conv(raw_conv.size());
                for (int w = 0; w < cw; ++w) {
                    for (int c = 0; c < conv_dim; ++c) {
                        hf_conv[static_cast<size_t>(c) * cw + w] = raw_conv[static_cast<size_t>(w) * conv_dim + c];
                    }
                }
                dbg->tensors["layer0_gdp_conv_state"] = std::move(hf_conv);
            }
            // Transpose internal coalesced ssm_state [HV, K=64, V=32] -> HF [HV, V=32, K=64] for golden parity check
            if (!use_ssm_fp16_) {
                const int HV = cfg_.linear_num_value_heads;
                const int V = cfg_.linear_value_head_dim;
                const int K = cfg_.linear_key_head_dim;
                auto raw_ssm = download_f32(d_gdp_ssm_[cslot], static_cast<size_t>(HV) * V * K);
                std::vector<float> hf_ssm(raw_ssm.size());
                for (int hv = 0; hv < HV; ++hv) {
                    for (int k = 0; k < K; ++k) {
                        for (int v = 0; v < V; ++v) {
                            hf_ssm[(static_cast<size_t>(hv) * V + v) * K + k] =
                                raw_ssm[(static_cast<size_t>(hv) * K + k) * V + v];
                        }
                    }
                }
                dbg->tensors["layer0_gdp_ssm_state"] = std::move(hf_ssm);
            }
        }
    } else if (lw.type == LayerType::FullAttention) {
        const int q_size = cfg_.num_attention_heads * cfg_.head_dim;
        const int kv_size = cfg_.num_key_value_heads * cfg_.head_dim;
        const int qkv_dim = q_size + 2 * kv_size;
        const int cslot = attn_cache_map_[layer_idx][copy_idx];

        gemm_linear(d_normed_, lw.attn_qkv_proj, d_qkv_, num_tokens, 0.0f);
        apply_lora(2, d_normed_, d_qkv_, qkv_dim, H);

        if (use_last_loop_stash && loop_idx >= 0) {
            auto stash_it = d_last_loop_stash_.find(layer_idx);
            if (stash_it != d_last_loop_stash_.end()) {
                launch_last_loop_kv_stash_bf16(
                    d_qkv_, stash_it->second, d_token_loops_,
                    num_tokens, qkv_dim, q_size, kv_size, loop_idx, stream_);
            }
        }

        if (kv_prec_ == KvPrecision::FP8_E4M3) {
            launch_nope_kv_write_fp8(
                d_qkv_, d_k_caches_fp8_[cslot], d_v_caches_fp8_[cslot],
                d_k_scales_[cslot], d_v_scales_[cslot],
                d_token_seq_idx_, d_token_pos_, d_seq_slots_,
                d_block_tables_, max_blocks_per_seq_,
                num_tokens, qkv_dim, q_size, kv_size,
                cfg_.num_key_value_heads, cfg_.head_dim, stream_);
            if (kv_top_blocks_ > 0 && !d_k_bbox_.empty() && num_touched_blks_ > 0) {
                launch_nope_update_kv_bbox_fp8(
                    d_k_caches_fp8_[cslot], d_k_scales_[cslot], d_k_bbox_[cslot],
                    d_touched_blks_, d_touched_lens_, num_touched_blks_,
                    cfg_.num_key_value_heads, stream_);
            }
            if (state_update_only) return;

            const int32_t* sp_idx = nullptr;
            int sp_cnt = 0;
            if (kv_top_blocks_ > 0 && !d_k_bbox_.empty() && max_seq_tokens == 1 && active_draft_kv_window_ == 0) {
                const int num_sel = 2 + kv_top_blocks_ + 16;
                if (max_kv_len > num_sel * 32) {
                    launch_nope_select_top_blocks_fp8(
                        d_qkv_, d_k_bbox_[cslot],
                        d_token_seq_idx_, d_token_pos_, d_seq_slots_,
                        d_block_tables_, max_blocks_per_seq_,
                        d_sparse_blk_scores_, d_sparse_blk_indices_,
                        num_tokens, qkv_dim, cfg_.num_attention_heads, cfg_.num_key_value_heads,
                        kv_top_blocks_, num_sel, stream_);
                    sp_idx = d_sparse_blk_indices_;
                    sp_cnt = num_sel;
                }
            }

            launch_nope_attention_fp8(
                d_qkv_, d_k_caches_fp8_[cslot], d_v_caches_fp8_[cslot],
                d_k_scales_[cslot], d_v_scales_[cslot], d_attn_out_,
                d_attn_split_out_, d_attn_split_lse_,
                d_token_seq_idx_, d_token_pos_, d_seq_starts_, d_seq_slots_,
                d_block_tables_, max_blocks_per_seq_,
                num_tokens, num_seqs, max_seq_tokens, max_kv_len,
                qkv_dim,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, stream_,
                active_draft_kv_window_, sp_idx, sp_cnt);
        } else if (kv_prec_ == KvPrecision::Q4H || kv_prec_ == KvPrecision::NVFP4 || kv_prec_ == KvPrecision::K8_V4H) {
            const int q4_mode = (kv_prec_ == KvPrecision::NVFP4) ? 1 : ((kv_prec_ == KvPrecision::K8_V4H) ? 2 : 0);
            launch_nope_kv_write_q4(
                d_qkv_, d_k_caches_fp8_[cslot], d_v_caches_fp8_[cslot],
                d_k_scales_[cslot], d_v_scales_[cslot],
                d_token_seq_idx_, d_token_pos_, d_seq_slots_,
                d_block_tables_, max_blocks_per_seq_,
                num_tokens, qkv_dim, q_size, kv_size,
                cfg_.num_key_value_heads, cfg_.head_dim, q4_mode, stream_);
            if (state_update_only) return;

            launch_nope_attention_q4(
                d_qkv_, d_k_caches_fp8_[cslot], d_v_caches_fp8_[cslot],
                d_k_scales_[cslot], d_v_scales_[cslot], d_attn_out_,
                d_attn_split_out_, d_attn_split_lse_,
                d_token_seq_idx_, d_token_pos_, d_seq_starts_, d_seq_slots_,
                d_block_tables_, max_blocks_per_seq_,
                num_tokens, num_seqs, max_seq_tokens, max_kv_len,
                qkv_dim,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, q4_mode, stream_,
                active_draft_kv_window_);
        } else {
            launch_nope_kv_write_bf16(
                d_qkv_, d_k_caches_[cslot], d_v_caches_[cslot],
                d_token_seq_idx_, d_token_pos_, d_seq_slots_,
                d_block_tables_, max_blocks_per_seq_,
                num_tokens, qkv_dim, q_size, kv_size,
                cfg_.num_key_value_heads, cfg_.head_dim, stream_);
            if (state_update_only) return;

            launch_nope_attention_bf16(
                d_qkv_, d_k_caches_[cslot], d_v_caches_[cslot], d_attn_out_,
                d_attn_split_out_, d_attn_split_lse_,
                d_token_seq_idx_, d_token_pos_, d_seq_starts_, d_seq_slots_,
                d_block_tables_, max_blocks_per_seq_,
                num_tokens, num_seqs, max_seq_tokens, max_kv_len,
                qkv_dim,
                cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, stream_,
                active_draft_kv_window_);
        }

        gemm_linear(d_attn_out_, lw.attn_o_proj, d_mixer_out_, num_tokens, 0.0f);
        apply_lora(3, d_attn_out_, d_mixer_out_, H, q_size);
    } else {
        const int I = cfg_.intermediate_size;
        gemm_linear(d_normed_, lw.mlp_up_proj, d_mlp_mid_, num_tokens, 0.0f,
                    /*input_pre_rotated_f16=*/false, /*fused_input_relu2=*/false, /*allow_w4a4=*/true);
        apply_lora(4, d_normed_, d_mlp_mid_, I, H);
        if (dbg && dbg->capture_relu2_sparsity && num_tokens == 1) {
            cudaStreamSynchronize(stream_);
            auto pre = download_bf16_as_f32(d_mlp_mid_, static_cast<size_t>(I));
            auto& st = dbg->relu2_stats[layer_idx];
            st[0] += static_cast<uint64_t>(I);
            for (float v : pre) {
                if (v <= 0.0f) {
                    st[1] += 1;
                    st[2] += 1;
                    st[3] += 1;
                } else {
                    float y = v * v;
                    if (y < 0.01f) st[2] += 1;
                    if (y < 0.05f) st[3] += 1;
                }
            }
        }
        const bool can_use_sparse_down =
            use_sparse_mlp_ && lw.mlp_down_proj.is_col_major && lw.mlp_down_proj.sub_weights.empty() &&
            num_tokens >= 1 && num_tokens <= sparse_mlp_max_m_ && (H % 64) == 0;
        const bool can_fuse_relu2_rot =
            !can_use_sparse_down && !has_lora &&
            lw.mlp_down_proj.quant == LinearQuantKind::Q5H && lw.mlp_down_proj.sub_weights.empty() &&
            num_tokens >= 1 && num_tokens <= 32 && (I & 255) == 0 &&
            static_cast<size_t>(num_tokens) * I <= x_rot_cap_;
        if (can_use_sparse_down) {
            // 100% lossless ReLU^2 sparse column-major AXPY (~86-91% exact zeros -> 7-11x less DRAM!)
            const float* k_sc = (lw.mlp_down_proj.quant == LinearQuantKind::FP8_ROW)
                                    ? lw.mlp_down_proj.d_row_scales : nullptr;
            launch_relu2_compact_bf16(d_mlp_mid_, k_sc, d_sparse_active_k_, d_sparse_active_v_,
                                      d_sparse_nnz_, num_tokens, I, stream_);
            if (lw.mlp_down_proj.quant == LinearQuantKind::Q5_0_COL) {
                launch_gemv_mlp_down_sparse_q5_col(
                    d_sparse_active_k_, d_sparse_active_v_, d_sparse_nnz_,
                    lw.mlp_down_proj.d_weight_fp8, lw.mlp_down_proj.d_q5h_hi, lw.mlp_down_proj.d_q5h_scales,
                    d_mixer_out_, num_tokens, H, I, stream_);
            } else if (lw.mlp_down_proj.quant == LinearQuantKind::FP8_ROW) {
                launch_gemv_mlp_down_sparse_fp8_col(
                    d_sparse_active_k_, d_sparse_active_v_, d_sparse_nnz_,
                    lw.mlp_down_proj.d_weight_fp8,
                    d_mixer_out_, num_tokens, H, I, stream_);
            } else {
                launch_gemv_mlp_down_sparse_bf16_col(
                    d_sparse_active_k_, d_sparse_active_v_, d_sparse_nnz_,
                    lw.mlp_down_proj.d_weight,
                    d_mixer_out_, num_tokens, H, I, use_fp16_gemm_fallback_, stream_);
            }
            if (has_lora) {
                launch_relu2_inplace_bf16(d_mlp_mid_, num_tokens * I, stream_);
                apply_lora(5, d_mlp_mid_, d_mixer_out_, H, I);
            }
        } else if (can_fuse_relu2_rot) {
            // Fused ReLU^2 + Hadamard-128 FP16 directly into mlp_down_proj (saves 53 launches & [M,12288] roundtrip!)
            launch_relu2_hadamard_rotate_128_f16(
                d_mlp_mid_, reinterpret_cast<uint16_t*>(d_x_rot_), num_tokens, I, stream_);
            gemm_linear(d_mlp_mid_, lw.mlp_down_proj, d_mixer_out_, num_tokens, 0.0f, /*input_pre_rotated_f16=*/true);
        } else if (lw.mlp_down_proj.is_col_major && lw.mlp_down_proj.quant == LinearQuantKind::FP8_ROW) {
            if (has_lora) {
                // Keep d_mlp_mid_ unscaled for LoRA, write LoRA delta first, then beta=1 dense GEMM
                launch_relu2_inplace_bf16(d_mlp_mid_, num_tokens * I, stream_);
                cudaMemsetAsync(d_mixer_out_, 0, static_cast<size_t>(num_tokens) * H * sizeof(__nv_bfloat16), stream_);
                apply_lora(5, d_mlp_mid_, d_mixer_out_, H, I);
                launch_relu2_scale_bf16(d_mlp_mid_, lw.mlp_down_proj.d_row_scales, num_tokens, I, stream_, /*apply_relu2=*/false);
                gemm_linear(d_mlp_mid_, lw.mlp_down_proj, d_mixer_out_, num_tokens, 1.0f);
            } else {
                launch_relu2_scale_bf16(d_mlp_mid_, lw.mlp_down_proj.d_row_scales, num_tokens, I, stream_);
                gemm_linear(d_mlp_mid_, lw.mlp_down_proj, d_mixer_out_, num_tokens, 0.0f);
            }
        } else if (!has_lora && use_sm120_fp4_tc_ && num_tokens >= 24 &&
                   (lw.mlp_down_proj.quant == LinearQuantKind::NVFP4 ||
                    lw.mlp_down_proj.quant == LinearQuantKind::MXFP8) &&
                   lw.mlp_down_proj.sub_weights.empty()) {
            // Fuse ReLU^2 directly into Blackwell SM120a NVFP4 & MXFP8 swizzled activation quantizers!
            gemm_linear(d_mlp_mid_, lw.mlp_down_proj, d_mixer_out_, num_tokens, 0.0f,
                        /*input_pre_rotated_f16=*/false, /*fused_input_relu2=*/true);
        } else if (!has_lora && num_tokens >= 128 && (use_fp8_tc_gemm_ || use_int8_prefill_) &&
                   lw.mlp_down_proj.quant == LinearQuantKind::Q5_0_COL && lw.mlp_down_proj.sub_weights.empty()) {
            // + #17: Fuse ReLU^2 directly into Q5_0_COL FP8/INT8 TC Prefill input quantizer (0 DRAM roundtrip!)
            gemm_linear(d_mlp_mid_, lw.mlp_down_proj, d_mixer_out_, num_tokens, 0.0f,
                        /*input_pre_rotated_f16=*/false, /*fused_input_relu2=*/true, /*allow_w4a4=*/true);
        } else {
            launch_relu2_inplace_bf16(d_mlp_mid_, num_tokens * I, stream_);
            gemm_linear(d_mlp_mid_, lw.mlp_down_proj, d_mixer_out_, num_tokens, 0.0f,
                        /*input_pre_rotated_f16=*/false, /*fused_input_relu2=*/false, /*allow_w4a4=*/true);
            apply_lora(5, d_mlp_mid_, d_mixer_out_, H, I);
        }
    }

    // 3. Residual (+ optional branch gate + optional fused next-layer RMSNorm / FiLM)
    if (d_cond_rows != nullptr && lw.has_loop_cond) {
        if (next_norm_w != nullptr && next_cond_table != nullptr) {
            launch_add_gated_residual_rmsnorm_film_bf16(
                d_hidden, d_mixer_out_, lw.d_cond_table, next_norm_w, next_cond_table,
                d_cond_rows, d_normed_, num_tokens, H, cond_stride, cfg_.rms_norm_eps, stream_);
        } else if (next_norm_w != nullptr) {
            launch_add_gated_residual_rmsnorm_bf16(
                d_hidden, d_mixer_out_, lw.d_cond_table, next_norm_w,
                d_cond_rows, d_normed_, num_tokens, H, cond_stride, cfg_.rms_norm_eps, stream_);
        } else {
            launch_add_gated_residual_bf16(
                d_hidden, d_mixer_out_, lw.d_cond_table, d_cond_rows,
                num_tokens, H, cond_stride, stream_);
        }
    } else {
        if (next_norm_w != nullptr) {
            launch_add_residual_rmsnorm_bf16(
                d_hidden, d_mixer_out_, next_norm_w, d_normed_,
                num_tokens, H, cfg_.rms_norm_eps, stream_);
        } else {
            launch_add_residual_bf16(d_hidden, d_mixer_out_, num_tokens * H, stream_);
        }
    }
}

void CudaInferenceEngine::run_decode_or_prefill_graph_body(
    int B, int T, int max_k, int max_seq_tokens, int max_kv_len, int total_chunks,
    bool greedy_argmax, bool verify_snap, bool has_lora, DebugCapture* dbg,
    LogitsMode logits_mode, const int32_t* h_seq_starts, bool* out_tail_compacted,
    const int* loop_active_B, const int* loop_active_T, const int* loop_active_max_seq) {
    const int H = cfg_.hidden_size;

    // ---- Stage 1: Input Block (embed + layers 0..13) ----
    if (weights_.d_embed_tokens != nullptr) {
        launch_embed_lookup_bf16(weights_.d_embed_tokens, d_token_ids_, d_hidden_, T, H, stream_);
    }
    if (dbg && dbg->enabled) {
        cudaStreamSynchronize(stream_);
        dbg->tensors["embed_out"] = download_bf16_as_f32(d_hidden_, static_cast<size_t>(T) * H);
    }

    for (int i = 0; i < cfg_.n_input_layers; ++i) {
        const __nv_bfloat16* next_nw = (i + 1 < cfg_.n_input_layers) ? weights_.layers[i + 1].d_norm : nullptr;
        run_layer(i, d_hidden_, 0, T, B, max_seq_tokens, max_kv_len, total_chunks, nullptr, -1,
                  /*skip_pre_norm=*/(i > 0), next_nw, nullptr, verify_snap, has_lora, dbg);
        if (dbg && dbg->enabled && (i == 0 || i == 1 || i == 5)) {
            cudaStreamSynchronize(stream_);
            if (i == 0) dbg->tensors["layer0_out"] = download_bf16_as_f32(d_hidden_, static_cast<size_t>(T) * H);
            if (i == 1) dbg->tensors["layer1_mlp_out"] = download_bf16_as_f32(d_hidden_, static_cast<size_t>(T) * H);
            if (i == 5) dbg->tensors["layer5_attn_out"] = download_bf16_as_f32(d_hidden_, static_cast<size_t>(T) * H);
        }
    }

    if (dbg && dbg->enabled) {
        cudaStreamSynchronize(stream_);
        dbg->tensors["input_block_out"] = download_bf16_as_f32(d_hidden_, static_cast<size_t>(T) * H);
    }

    // Initialize input_h and latent state
    const size_t hidden_bytes = static_cast<size_t>(T) * H * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(d_input_h_, d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(d_state_, d_hidden_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_);

    // ---- Stage 2: Recurrent Block (layers 14..37 x max_k loops) ----
    // Active Row Compaction — sequences are sorted descending by K, so loop l runs ONLY
    // the contiguous active prefix [0..cur_T-1] (0 wasted GEMM/Attention/GDP & 0 last_loop_stash!).
    const int rec_start = cfg_.n_input_layers;
    const int rec_end = cfg_.n_input_layers + cfg_.n_recurrent_layers;
    const bool need_fallback_stash = (loop_active_T == nullptr) && (kv_mode_ == RecurrentKvCacheMode::LastLoop) && (B > 1);
    for (int loop = 0; loop < max_k; ++loop) {
        const int cur_B = (loop_active_B != nullptr) ? loop_active_B[loop] : B;
        const int cur_T = (loop_active_T != nullptr) ? loop_active_T[loop] : T;
        const int cur_ms = (loop_active_max_seq != nullptr) ? loop_active_max_seq[loop] : max_seq_tokens;
        if (cur_T <= 0 || cur_B <= 0) break;

        const int32_t* d_rows_loop = d_cond_rows_ + static_cast<size_t>(loop) * max_tokens_;

        launch_loop_seam_entry_bf16(
            d_state_, d_input_h_, weights_.d_seam_entry_norm, weights_.d_seam_table, d_rows_loop,
            d_loop_in_, d_hidden_, cur_T, H, loop, cfg_.rms_norm_eps, stream_);

        for (int i = rec_start; i < rec_end; ++i) {
            int copy_idx = (cfg_.layer_types[i] == LayerType::FullAttention && kv_mode_ == RecurrentKvCacheMode::LastLoop)
                               ? 0
                               : loop;
            const __nv_bfloat16* next_nw = (i + 1 < rec_end) ? weights_.layers[i + 1].d_norm : nullptr;
            const __nv_bfloat16* next_ct = (i + 1 < rec_end) ? weights_.layers[i + 1].d_cond_table : nullptr;
            run_layer(i, d_hidden_, copy_idx, cur_T, cur_B, cur_ms, max_kv_len, total_chunks, d_rows_loop, loop,
                      /*skip_pre_norm=*/(i > rec_start), next_nw, next_ct, verify_snap, has_lora,
                      (dbg && dbg->capture_relu2_sparsity) ? dbg : nullptr,
                      /*state_update_only=*/false, /*use_last_loop_stash=*/need_fallback_stash);
        }

        gemm_linear(d_loop_in_, weights_.state_update_proj, d_su_logits_, cur_T, 0.0f);
        launch_state_update_and_seam_exit_bf16(
            d_state_, d_hidden_, d_su_logits_, weights_.d_state_update_bias,
            weights_.d_base_alpha_raw, weights_.d_seam_table, d_rows_loop, d_token_loops_,
            cur_T, H, loop, stream_);

        if (dbg && dbg->enabled) {
            cudaStreamSynchronize(stream_);
            dbg->tensors["loop" + std::to_string(loop) + "_state"] =
                download_bf16_as_f32(d_state_, static_cast<size_t>(T) * H);
        }
    }

    // ---- Stage 3: Output Block (layers 38..51 + fused norm_f) ----
    // Layer 50 is the last stateful layer; Layer 51 is a completely stateless MLP (75.5M params).
    //   - LogitsMode::None (intermediate prefill chunk): stop immediately after Layer 50 state update!
    //   - LogitsMode::Last (final prefill chunk, T > B): compact to B final tokens before Layer 51 (100% bit-exact!).
    const int32_t* d_rows_out = d_cond_rows_ + static_cast<size_t>(max_loops_) * max_tokens_;
    cudaMemcpyAsync(d_hidden_, d_state_, hidden_bytes, cudaMemcpyDeviceToDevice, stream_);

    const int out_start = rec_end;
    const int out_end = cfg_.num_hidden_layers;
    const bool debug_on = (dbg != nullptr && dbg->enabled);
    const bool skip_tail_all = (logits_mode == LogitsMode::None) && !debug_on &&
                               (last_stateful_layer_ >= out_start);
    const bool compact_stateless_tail = (logits_mode == LogitsMode::Last) && !debug_on &&
                                        !(max_seq_tokens == 1 && T == B) && !verify_snap &&
                                        (B < T) && (h_seq_starts != nullptr) &&
                                        (last_stateful_layer_ >= out_start) &&
                                        (last_stateful_layer_ + 1 < out_end);
    int cur_T = T;
    int cur_max_seq_tokens = max_seq_tokens;
    bool compacted = false;

    for (int i = out_start; i < out_end; ++i) {
        const bool is_early_stop = skip_tail_all && (i == last_stateful_layer_);
        const __nv_bfloat16* next_nw = is_early_stop ? nullptr
                                     : ((i + 1 < out_end) ? weights_.layers[i + 1].d_norm : weights_.d_norm_f);
        const __nv_bfloat16* next_ct = is_early_stop ? nullptr
                                     : ((i + 1 < out_end) ? weights_.layers[i + 1].d_cond_table : nullptr);
        run_layer(i, d_hidden_, 0, cur_T, B, cur_max_seq_tokens, max_kv_len, total_chunks, d_rows_out, -1,
                  /*skip_pre_norm=*/(i > out_start), next_nw, next_ct, verify_snap, has_lora,
                  (dbg && dbg->capture_relu2_sparsity) ? dbg : nullptr,
                  /*state_update_only=*/is_early_stop);
        if (is_early_stop) break;

        if (compact_stateless_tail && i == last_stateful_layer_) {
            // Compact the final token row of each sequence to indices [0..B-1] for stateless tail MLP layers!
            // Since h_seq_starts[b+1]-1 >= b, ascending b copy with (last_tok != b) is strictly non-overlapping.
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
            int32_t* d_rows_out_mut = d_cond_rows_ + static_cast<size_t>(max_loops_) * max_tokens_;
            for (int b = 0; b < B; ++b) {
                int last_tok = h_seq_starts[b + 1] - 1;
                if (last_tok != b) {
                    cudaMemcpyAsync(d_hidden_ + static_cast<size_t>(b) * H,
                                    d_hidden_ + static_cast<size_t>(last_tok) * H,
                                    row_bytes, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_normed_ + static_cast<size_t>(b) * H,
                                    d_normed_ + static_cast<size_t>(last_tok) * H,
                                    row_bytes, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_rows_out_mut + b, d_rows_out_mut + last_tok,
                                    sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_);
                    if (has_lora) {
                        cudaMemcpyAsync(d_token_adapter_ids_ + b, d_token_adapter_ids_ + last_tok,
                                        sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream_);
                    }
                }
            }
            cur_T = B;
            cur_max_seq_tokens = 1;
            compacted = true;
        }
    }
    if (out_tail_compacted != nullptr) *out_tail_compacted = compacted;

    if (dbg && dbg->enabled) {
        cudaStreamSynchronize(stream_);
        dbg->tensors["output_block_out"] = download_bf16_as_f32(d_normed_, static_cast<size_t>(T) * H);
    }

    if (logits_mode == LogitsMode::None) return;

    if ((max_seq_tokens == 1 && T == B) || verify_snap) {
        // Pure Decode or Speculative Verify fast path: all T rows -> lm_head -> argmax / f32 logits!
        // Optional Top-N Draft lm_head Shortlist (100% lossless in loop_draft; Verify uses full 131K!)
        const int eff_vocab = (active_draft_lm_vocab_ > 0 && active_draft_lm_vocab_ < cfg_.vocab_size &&
                               greedy_argmax && !verify_snap &&
                               weights_.lm_head.sub_weights.empty() &&
                               (active_draft_lm_vocab_ % 16) == 0)
                                  ? active_draft_lm_vocab_
                                  : cfg_.vocab_size;
        if (eff_vocab < cfg_.vocab_size) {
            Bf16LinearWeight lm_slice = weights_.lm_head;
            lm_slice.N = eff_vocab;
            gemm_linear(d_normed_, lm_slice, d_logits_bf16_, T, 0.0f);
        } else {
            gemm_linear(d_normed_, weights_.lm_head, d_logits_bf16_, T, 0.0f);
        }
        if (greedy_argmax) {
            launch_argmax_bf16(d_logits_bf16_, d_argmax_ids_, T, eff_vocab, stream_);
        } else {
            launch_bf16_to_f32(d_logits_bf16_, d_logits_f32_, T * cfg_.vocab_size, stream_);
        }
    }
}

std::vector<std::vector<float>> CudaInferenceEngine::forward_batch(
    const std::vector<std::vector<int32_t>>& seq_tokens,
    const std::vector<int>& seq_loop_counts,
    const std::vector<int>& seq_past_lens,
    const std::vector<int>& seq_slots,
    DebugCapture* dbg,
    const std::vector<uint32_t>& seq_adapter_ids,
    LogitsMode logits_mode) {
    const int B = static_cast<int>(seq_tokens.size());
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("forward_batch: invalid batch size");
    }

    // Sort sequences descending by K so every loop l processes ONLY the active prefix [0..active_B[l]-1]!
    std::vector<int> perm(B);
    for (int b = 0; b < B; ++b) perm[b] = b;
    if (use_active_k_compaction_ && B > 1 && !(dbg != nullptr && dbg->enabled)) {
        std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) {
            return std::clamp(seq_loop_counts[a], 1, max_loops_) >
                   std::clamp(seq_loop_counts[b], 1, max_loops_);
        });
    }

    std::vector<int32_t> h_token_ids;
    std::vector<int32_t> h_token_seq_idx;
    std::vector<int32_t> h_token_pos;
    std::vector<int32_t> h_token_loops;
    std::vector<uint32_t> h_token_adapters;
    std::vector<int32_t> h_seq_starts(B + 1, 0);
    std::vector<int32_t> h_seq_slots(B, 0);

    bool has_lora = false;
    int max_k = 1;
    int max_seq_tokens = 0;
    int max_kv_len = 0;
    int loop_active_B[4] = {0, 0, 0, 0};
    int loop_active_T[4] = {0, 0, 0, 0};
    int loop_active_ms[4] = {0, 0, 0, 0};
    for (int sb = 0; sb < B; ++sb) {
        const int ob = perm[sb];
        int k = std::clamp(seq_loop_counts[ob], 1, max_loops_);
        uint32_t aid = (ob < static_cast<int>(seq_adapter_ids.size())) ? seq_adapter_ids[ob] : 0u;
        if (aid != 0) has_lora = true;
        max_k = std::max(max_k, k);
        h_seq_starts[sb] = static_cast<int32_t>(h_token_ids.size());
        h_seq_slots[sb] = seq_slots[ob];
        int past = seq_past_lens[ob];
        int n_tok = static_cast<int>(seq_tokens[ob].size());
        max_seq_tokens = std::max(max_seq_tokens, n_tok);
        max_kv_len = std::max(max_kv_len, past + n_tok);
        for (int l = 0; l < k; ++l) {
            loop_active_B[l] += 1;
            loop_active_T[l] += n_tok;
            loop_active_ms[l] = std::max(loop_active_ms[l], n_tok);
        }
        for (size_t t = 0; t < seq_tokens[ob].size(); ++t) {
            h_token_ids.push_back(seq_tokens[ob][t]);
            h_token_seq_idx.push_back(sb);
            h_token_pos.push_back(past + static_cast<int32_t>(t));
            h_token_loops.push_back(k);
            h_token_adapters.push_back(aid);
        }
    }
    const int T = static_cast<int>(h_token_ids.size());
    h_seq_starts[B] = T;
    if (T <= 0 || T > max_tokens_) {
        throw std::runtime_error("forward_batch: invalid total token count " + std::to_string(T));
    }

    // Precompute all loop & output conditioning row indices once on host (zero H2D inside graph!)
    std::vector<int32_t> h_all_rows(static_cast<size_t>(max_loops_ + 1) * max_tokens_, 0);
    for (int loop = 0; loop < max_k; ++loop) {
        int32_t* dst = h_all_rows.data() + static_cast<size_t>(loop) * max_tokens_;
        for (int t = 0; t < T; ++t) {
            int k = h_token_loops[t];
            int step = std::min(k, loop + 1) - 1;
            dst[t] = Dory2Config::loop_table_row(k, step);
        }
    }
    {
        int32_t* dst = h_all_rows.data() + static_cast<size_t>(max_loops_) * max_tokens_;
        for (int t = 0; t < T; ++t) {
            int k = h_token_loops[t];
            dst[t] = Dory2Config::loop_table_row(k, k);
        }
    }

    // + #18: Event-fenced 8-slot Pinned StepMeta H2D DMA (100% race-free across multi-chunk prefill!)
    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    std::memcpy(hm, h_token_ids.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_seq_, h_token_seq_idx.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_pos_, h_token_pos.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_loops_, h_token_loops.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_starts_, h_seq_starts.data(), (B + 1) * sizeof(int32_t));
    std::memcpy(hm + meta_off_slots_, h_seq_slots.data(), B * sizeof(int32_t));
    for (int loop = 0; loop < max_k; ++loop) {
        std::memcpy(hm + meta_off_cond_ + static_cast<size_t>(loop) * max_tokens_,
                    h_all_rows.data() + static_cast<size_t>(loop) * max_tokens_,
                    T * sizeof(int32_t));
    }
    std::memcpy(hm + meta_off_cond_ + static_cast<size_t>(max_loops_) * max_tokens_,
                h_all_rows.data() + static_cast<size_t>(max_loops_) * max_tokens_,
                T * sizeof(int32_t));
    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, T);
    if (has_lora) {
        cudaMemcpyAsync(d_token_adapter_ids_, h_token_adapters.data(),
                        T * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_);
    }
    if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3) {
        std::vector<int> sl_v(B), pl_v(B), ln_v(B);
        for (int sb = 0; sb < B; ++sb) {
            int ob = perm[sb];
            sl_v[sb] = seq_slots[ob];
            pl_v[sb] = seq_past_lens[ob];
            ln_v[sb] = static_cast<int>(seq_tokens[ob].size());
        }
        stage_touched_kv_blocks(sl_v, pl_v, ln_v);
    } else {
        num_touched_blks_ = 0;
    }

    int total_chunks = 0;
    if (use_wy_gdp_ && max_seq_tokens >= 64 && !(dbg && dbg->enabled)) {
        constexpr int kWyChunk = 16;
        std::vector<int32_t> h_chunk_tok0;
        std::vector<int32_t> h_chunk_len;
        std::vector<int32_t> h_seq_chunk_starts(B + 1, 0);
        for (int b = 0; b < B; ++b) {
            int bos = h_seq_starts[b];
            int eos = h_seq_starts[b + 1];
            for (int t = bos; t < eos; t += kWyChunk) {
                h_chunk_tok0.push_back(t);
                h_chunk_len.push_back(std::min(kWyChunk, eos - t));
            }
            h_seq_chunk_starts[b + 1] = static_cast<int32_t>(h_chunk_tok0.size());
        }
        total_chunks = static_cast<int>(h_chunk_tok0.size());
        if (total_chunks > max_chunks_) {
            free_gpu_buf(d_chunk_tok0_);
            free_gpu_buf(d_chunk_len_);
            free_gpu_buf(d_seq_chunk_starts_);
            free_gpu_buf(d_gdp_wy_K_norm_);
            free_gpu_buf(d_gdp_wy_Q_norm_);
            free_gpu_buf(d_gdp_wy_A_raw_);
            free_gpu_buf(d_gdp_wy_M_raw_);
            free_gpu_buf(d_gdp_wy_W_);
            free_gpu_buf(d_gdp_wy_U_);
            free_gpu_buf(d_gdp_wy_G_);
            free_gpu_buf(d_gdp_wy_H_);
            max_chunks_ = std::max(total_chunks, (max_tokens_ + kWyChunk - 1) / kWyChunk + max_batch_);
            const size_t hk_c = static_cast<size_t>(max_chunks_) * cfg_.linear_num_key_heads;
            const size_t hv_c = static_cast<size_t>(32) * cfg_.linear_num_value_heads;
            d_chunk_tok0_ = alloc_gpu_buf<int32_t>(max_chunks_, "chunk_tok0");
            d_chunk_len_ = alloc_gpu_buf<int32_t>(max_chunks_, "chunk_len");
            d_seq_chunk_starts_ = alloc_gpu_buf<int32_t>(max_batch_ + 1, "seq_chunk_starts");
            d_gdp_wy_K_norm_ = alloc_gpu_buf<uint16_t>(hk_c * 48 * 64, "gdp_wy_K_norm");
            d_gdp_wy_Q_norm_ = alloc_gpu_buf<uint16_t>(hk_c * 16 * 64, "gdp_wy_Q_norm");
            d_gdp_wy_A_raw_ = alloc_gpu_buf<float>(hk_c * 48 * 48, "gdp_wy_A_raw");
            d_gdp_wy_M_raw_ = alloc_gpu_buf<float>(hk_c * 16 * 48, "gdp_wy_M_raw");
            // L2-hot WY workspace (32-chunk subwave: 41 MiB leaves L2 headroom for conv_out)
            size_t free_b = 0, total_b = 0;
            const size_t par_bytes = hv_c * (48ULL * 64 * 2 + 48ULL * 32 * 2 + 16ULL * 4 + 32ULL * 64 * 2);
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > par_bytes + (512ULL << 20)) {
                d_gdp_wy_W_ = alloc_gpu_buf<uint16_t>(hv_c * 48 * 64, "gdp_wy_W");
                d_gdp_wy_U_ = reinterpret_cast<float*>(alloc_gpu_buf<uint16_t>(hv_c * 48 * 32, "gdp_wy_U"));
                d_gdp_wy_G_ = alloc_gpu_buf<float>(hv_c * 16, "gdp_wy_G");
                d_gdp_wy_H_ = alloc_gpu_buf<uint16_t>(hv_c * 32 * 64, "gdp_wy_H");
            }
        }
        cudaMemcpyAsync(d_chunk_tok0_, h_chunk_tok0.data(), total_chunks * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_chunk_len_, h_chunk_len.data(), total_chunks * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_seq_chunk_starts_, h_seq_chunk_starts.data(), (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    const int H = cfg_.hidden_size;
    const bool can_graph = use_cuda_graphs_ && !has_lora && (dbg == nullptr || !dbg->enabled) &&
                           (kv_top_blocks_ == 0) &&
                           (logits_mode == LogitsMode::Last) && (max_seq_tokens == 1 && T == B);

    if (can_graph) {
        // Bucketize kv_len for Split-K selection (store small bucket_id in low 16 bits so it never collides with max_k << 16!)
        int bucket_id = (max_kv_len <= 256) ? 0 :
                        (max_kv_len <= 4096) ? 1 :
                        (max_kv_len <= 16384) ? 2 :
                        (max_kv_len <= 65536) ? 3 : 4;
        static constexpr int kBucketKv[5] = {128, 4096, 16384, 65536, 262144};
        int bucket_kv = kBucketKv[bucket_id];
        const bool use_comp = use_active_k_compaction_ && (B > 1);
        uint64_t act_bits = use_comp
                          ? ((static_cast<uint64_t>(loop_active_B[1] & 63) << 43)
                           | (static_cast<uint64_t>(loop_active_B[2] & 63) << 49)
                           | (static_cast<uint64_t>(loop_active_B[3] & 63) << 55))
                          : 0ULL;
        uint64_t cpu_emb_bit = (weights_.d_embed_tokens == nullptr) ? (1ULL << 63) : 0ULL;
        uint64_t gkey = cpu_emb_bit
                      | act_bits
                      | (0ULL << 41) // greedy_argmax = false
                      | (static_cast<uint64_t>(kv_mode_ == RecurrentKvCacheMode::LastLoop ? 1 : 0) << 40)
                      | (static_cast<uint64_t>(B) << 24)
                      | (static_cast<uint64_t>(max_k) << 16)
                      | static_cast<uint64_t>(bucket_id);
        auto it = decode_graphs_.find(gkey);
        if (it == decode_graphs_.end()) {
            // Capture graph for (kv_mode, B, max_k, active_B[1..3], bucket_kv)
            cudaGraph_t graph = nullptr;
            check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCapture");
            run_decode_or_prefill_graph_body(B, T, max_k, 1, bucket_kv, 0,
                                             /*greedy_argmax=*/false, /*verify_snap=*/false, /*has_lora=*/false, nullptr,
                                             LogitsMode::Last, nullptr, nullptr,
                                             use_comp ? loop_active_B : nullptr,
                                             use_comp ? loop_active_T : nullptr,
                                             use_comp ? loop_active_ms : nullptr);
            check_cuda(cudaStreamEndCapture(stream_, &graph), "EndCapture");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiate");
            cudaGraphDestroy(graph);
            decode_graphs_[gkey] = exec;
            it = decode_graphs_.find(gkey);
        }
        check_cuda(cudaGraphLaunch(it->second, stream_), "GraphLaunch");
    } else {
        bool tail_compacted = false;
        const bool use_comp = use_active_k_compaction_ && !(dbg && dbg->enabled) && (B > 1);
        run_decode_or_prefill_graph_body(B, T, max_k, max_seq_tokens, max_kv_len, total_chunks,
                                         /*greedy_argmax=*/false, /*verify_snap=*/false, has_lora, dbg,
                                         logits_mode, h_seq_starts.data(), &tail_compacted,
                                         use_comp ? loop_active_B : nullptr,
                                         use_comp ? loop_active_T : nullptr,
                                         use_comp ? loop_active_ms : nullptr);
        if (logits_mode == LogitsMode::None) {
            // Intermediate prefill chunk: zero lm_head, zero D2H logits, keep GPU pipelined!
            return {};
        }
        if (!(max_seq_tokens == 1 && T == B)) {
            const __nv_bfloat16* lm_in = d_last_hidden_;
            if (tail_compacted) {
                lm_in = d_normed_;
            } else {
                for (int b = 0; b < B; ++b) {
                    int last_tok = h_seq_starts[b + 1] - 1;
                    cudaMemcpyAsync(
                        d_last_hidden_ + static_cast<size_t>(b) * H,
                        d_normed_ + static_cast<size_t>(last_tok) * H,
                        static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice,
                        stream_);
                }
            }
            gemm_linear(lm_in, weights_.lm_head, d_logits_bf16_, B, 0.0f);
            launch_bf16_to_f32(d_logits_bf16_, d_logits_f32_, B * cfg_.vocab_size, stream_);
        }
    }

    cudaStreamSynchronize(stream_);

    std::vector<std::vector<float>> result(B);
    for (int sb = 0; sb < B; ++sb) {
        result[perm[sb]] = download_f32(d_logits_f32_ + static_cast<size_t>(sb) * cfg_.vocab_size, cfg_.vocab_size);
    }
    return result;
}

std::vector<int32_t> CudaInferenceEngine::forward_batch_sample(
    const std::vector<std::vector<int32_t>>& seq_tokens,
    const std::vector<int>& seq_loop_counts,
    const std::vector<int>& seq_past_lens,
    const std::vector<int>& seq_slots,
    const std::vector<float>& temps,
    const std::vector<float>& top_ps,
    const std::vector<int32_t>& top_ks,
    const std::vector<uint64_t>& seeds,
    const std::vector<uint32_t>& seq_adapter_ids) {
    const int B = static_cast<int>(seq_tokens.size());
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("forward_batch_sample: invalid batch size");
    }

    std::vector<int> perm(B);
    for (int b = 0; b < B; ++b) perm[b] = b;
    if (use_active_k_compaction_ && B > 1) {
        std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) {
            return std::clamp(seq_loop_counts[a], 1, max_loops_) >
                   std::clamp(seq_loop_counts[b], 1, max_loops_);
        });
    }

    std::vector<int32_t> h_token_ids;
    std::vector<int32_t> h_token_seq_idx;
    std::vector<int32_t> h_token_pos;
    std::vector<int32_t> h_token_loops;
    std::vector<uint32_t> h_token_adapters;
    std::vector<int32_t> h_seq_starts(B + 1, 0);
    std::vector<int32_t> h_seq_slots(B, 0);
    std::vector<float> h_temps(B), h_top_ps(B);
    std::vector<int32_t> h_top_ks(B);
    std::vector<uint64_t> h_seeds(B);

    bool has_lora = false;
    bool all_greedy = true;
    int max_k = 1;
    int max_seq_tokens = 0;
    int max_kv_len = 0;
    int loop_active_B[4] = {0, 0, 0, 0};
    int loop_active_T[4] = {0, 0, 0, 0};
    int loop_active_ms[4] = {0, 0, 0, 0};
    for (int sb = 0; sb < B; ++sb) {
        const int ob = perm[sb];
        int k = std::clamp(seq_loop_counts[ob], 1, max_loops_);
        uint32_t aid = (ob < static_cast<int>(seq_adapter_ids.size())) ? seq_adapter_ids[ob] : 0u;
        if (aid != 0) has_lora = true;
        max_k = std::max(max_k, k);
        h_seq_starts[sb] = static_cast<int32_t>(h_token_ids.size());
        h_seq_slots[sb] = seq_slots[ob];
        int past = seq_past_lens[ob];
        int n_tok = static_cast<int>(seq_tokens[ob].size());
        max_seq_tokens = std::max(max_seq_tokens, n_tok);
        max_kv_len = std::max(max_kv_len, past + n_tok);
        for (int l = 0; l < k; ++l) {
            loop_active_B[l] += 1;
            loop_active_T[l] += n_tok;
            loop_active_ms[l] = std::max(loop_active_ms[l], n_tok);
        }
        for (size_t t = 0; t < seq_tokens[ob].size(); ++t) {
            h_token_ids.push_back(seq_tokens[ob][t]);
            h_token_seq_idx.push_back(sb);
            h_token_pos.push_back(past + static_cast<int32_t>(t));
            h_token_loops.push_back(k);
            h_token_adapters.push_back(aid);
        }
        h_temps[sb] = (ob < static_cast<int>(temps.size())) ? temps[ob] : 0.0f;
        h_top_ps[sb] = (ob < static_cast<int>(top_ps.size())) ? top_ps[ob] : 1.0f;
        h_top_ks[sb] = (ob < static_cast<int>(top_ks.size())) ? top_ks[ob] : 0;
        h_seeds[sb] = (ob < static_cast<int>(seeds.size())) ? seeds[ob] : (42ULL + static_cast<uint64_t>(ob));
        if (h_temps[sb] > 0.0f) all_greedy = false;
    }
    const int T = static_cast<int>(h_token_ids.size());
    h_seq_starts[B] = T;
    if (T <= 0 || T > max_tokens_) {
        throw std::runtime_error("forward_batch_sample: invalid total token count " + std::to_string(T));
    }

    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    std::memcpy(hm, h_token_ids.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_seq_, h_token_seq_idx.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_pos_, h_token_pos.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_loops_, h_token_loops.data(), T * sizeof(int32_t));
    std::memcpy(hm + meta_off_starts_, h_seq_starts.data(), (B + 1) * sizeof(int32_t));
    std::memcpy(hm + meta_off_slots_, h_seq_slots.data(), B * sizeof(int32_t));
    for (int loop = 0; loop < max_k; ++loop) {
        int32_t* dst = hm + meta_off_cond_ + static_cast<size_t>(loop) * max_tokens_;
        for (int t = 0; t < T; ++t) {
            int k = h_token_loops[t];
            dst[t] = Dory2Config::loop_table_row(k, std::min(k, loop + 1) - 1);
        }
    }
    {
        int32_t* dst = hm + meta_off_cond_ + static_cast<size_t>(max_loops_) * max_tokens_;
        for (int t = 0; t < T; ++t) {
            int k = h_token_loops[t];
            dst[t] = Dory2Config::loop_table_row(k, k);
        }
    }
    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, T);
    if (has_lora) {
        cudaMemcpyAsync(d_token_adapter_ids_, h_token_adapters.data(),
                        T * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_);
    }
    if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3) {
        std::vector<int> sl_v(B), pl_v(B), ln_v(B);
        for (int sb = 0; sb < B; ++sb) {
            int ob = perm[sb];
            sl_v[sb] = seq_slots[ob];
            pl_v[sb] = seq_past_lens[ob];
            ln_v[sb] = static_cast<int>(seq_tokens[ob].size());
        }
        stage_touched_kv_blocks(sl_v, pl_v, ln_v);
    } else {
        num_touched_blks_ = 0;
    }

    int total_chunks = 0;
    if (use_wy_gdp_ && max_seq_tokens >= 64) {
        constexpr int kWyChunk = 16;
        std::vector<int32_t> h_chunk_tok0;
        std::vector<int32_t> h_chunk_len;
        std::vector<int32_t> h_seq_chunk_starts(B + 1, 0);
        for (int b = 0; b < B; ++b) {
            int bos = h_seq_starts[b];
            int eos = h_seq_starts[b + 1];
            for (int t = bos; t < eos; t += kWyChunk) {
                h_chunk_tok0.push_back(t);
                h_chunk_len.push_back(std::min(kWyChunk, eos - t));
            }
            h_seq_chunk_starts[b + 1] = static_cast<int32_t>(h_chunk_tok0.size());
        }
        total_chunks = static_cast<int>(h_chunk_tok0.size());
        if (total_chunks > max_chunks_) {
            free_gpu_buf(d_chunk_tok0_);
            free_gpu_buf(d_chunk_len_);
            free_gpu_buf(d_seq_chunk_starts_);
            free_gpu_buf(d_gdp_wy_K_norm_);
            free_gpu_buf(d_gdp_wy_Q_norm_);
            free_gpu_buf(d_gdp_wy_A_raw_);
            free_gpu_buf(d_gdp_wy_M_raw_);
            free_gpu_buf(d_gdp_wy_W_);
            free_gpu_buf(d_gdp_wy_U_);
            free_gpu_buf(d_gdp_wy_G_);
            free_gpu_buf(d_gdp_wy_H_);
            max_chunks_ = std::max(total_chunks, (max_tokens_ + kWyChunk - 1) / kWyChunk + max_batch_);
            const size_t hk_c = static_cast<size_t>(max_chunks_) * cfg_.linear_num_key_heads;
            const size_t hv_c = static_cast<size_t>(32) * cfg_.linear_num_value_heads;
            d_chunk_tok0_ = alloc_gpu_buf<int32_t>(max_chunks_, "chunk_tok0");
            d_chunk_len_ = alloc_gpu_buf<int32_t>(max_chunks_, "chunk_len");
            d_seq_chunk_starts_ = alloc_gpu_buf<int32_t>(max_batch_ + 1, "seq_chunk_starts");
            d_gdp_wy_K_norm_ = alloc_gpu_buf<uint16_t>(hk_c * 48 * 64, "gdp_wy_K_norm");
            d_gdp_wy_Q_norm_ = alloc_gpu_buf<uint16_t>(hk_c * 16 * 64, "gdp_wy_Q_norm");
            d_gdp_wy_A_raw_ = alloc_gpu_buf<float>(hk_c * 48 * 48, "gdp_wy_A_raw");
            d_gdp_wy_M_raw_ = alloc_gpu_buf<float>(hk_c * 16 * 48, "gdp_wy_M_raw");
            size_t free_b = 0, total_b = 0;
            const size_t par_bytes = hv_c * (48ULL * 64 * 2 + 48ULL * 32 * 2 + 16ULL * 4 + 32ULL * 64 * 2);
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > par_bytes + (512ULL << 20)) {
                d_gdp_wy_W_ = alloc_gpu_buf<uint16_t>(hv_c * 48 * 64, "gdp_wy_W");
                d_gdp_wy_U_ = reinterpret_cast<float*>(alloc_gpu_buf<uint16_t>(hv_c * 48 * 32, "gdp_wy_U"));
                d_gdp_wy_G_ = alloc_gpu_buf<float>(hv_c * 16, "gdp_wy_G");
                d_gdp_wy_H_ = alloc_gpu_buf<uint16_t>(hv_c * 32 * 64, "gdp_wy_H");
            }
        }
        cudaMemcpyAsync(d_chunk_tok0_, h_chunk_tok0.data(), total_chunks * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_chunk_len_, h_chunk_len.data(), total_chunks * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_seq_chunk_starts_, h_seq_chunk_starts.data(), (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }

    const int H = cfg_.hidden_size;
    bool tail_compacted = false;
    const bool use_comp = use_active_k_compaction_ && (B > 1);
    run_decode_or_prefill_graph_body(B, T, max_k, max_seq_tokens, max_kv_len, total_chunks,
                                     /*greedy_argmax=*/true, /*verify_snap=*/false, has_lora, nullptr,
                                     LogitsMode::Last, h_seq_starts.data(), &tail_compacted,
                                     use_comp ? loop_active_B : nullptr,
                                     use_comp ? loop_active_T : nullptr,
                                     use_comp ? loop_active_ms : nullptr);
    if (!(max_seq_tokens == 1 && T == B)) {
        const __nv_bfloat16* lm_in = d_last_hidden_;
        if (tail_compacted) {
            lm_in = d_normed_;
        } else {
            for (int b = 0; b < B; ++b) {
                int last_tok = h_seq_starts[b + 1] - 1;
                cudaMemcpyAsync(
                    d_last_hidden_ + static_cast<size_t>(b) * H,
                    d_normed_ + static_cast<size_t>(last_tok) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice,
                    stream_);
            }
        }
        gemm_linear(lm_in, weights_.lm_head, d_logits_bf16_, B, 0.0f);
        if (all_greedy) {
            launch_argmax_bf16(d_logits_bf16_, d_argmax_ids_, B, cfg_.vocab_size, stream_);
        }
    }
    if (!all_greedy) {
        cudaMemcpyAsync(d_samp_temps_, h_temps.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_samp_top_ps_, h_top_ps.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_samp_top_ks_, h_top_ks.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_samp_seeds_, h_seeds.data(), B * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_);
        launch_sample_top_k_top_p_bf16(
            d_logits_bf16_, d_samp_temps_, d_samp_top_ps_, d_samp_top_ks_, d_samp_seeds_,
            d_argmax_ids_, B, cfg_.vocab_size, stream_);
    }

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    std::vector<int32_t> out(B);
    for (int sb = 0; sb < B; ++sb) out[perm[sb]] = h_argmax_pinned_[sb];
    return out;
}

std::vector<int32_t> CudaInferenceEngine::forward_decode_greedy(
    const std::vector<int32_t>& token_ids,
    const std::vector<int>& seq_loop_counts,
    const std::vector<int>& seq_past_lens,
    const std::vector<int>& seq_slots) {
    const int B = static_cast<int>(token_ids.size());
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("forward_decode_greedy: invalid batch size");
    }

    // Sort sequences descending by K so every loop processes ONLY active prefix [0..loop_active_B[l]-1]!
    // Keep the common small-batch path allocation-free.
    int local_perm[64];
    std::vector<int> large_perm(B > 64 ? B : 0);
    int* perm = B > 64 ? large_perm.data() : local_perm;
    for (int b = 0; b < B; ++b) perm[b] = b;
    if (use_active_k_compaction_ && B > 1) {
        std::stable_sort(perm, perm + B, [&](int a, int b) {
            return std::clamp(seq_loop_counts[a], 1, max_loops_) >
                   std::clamp(seq_loop_counts[b], 1, max_loops_);
        });
    }

    // + #18: Fill event-fenced Pinned StepMeta ring directly and issue ONE pinned H2D DMA!
    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    int32_t* p_tok    = hm;
    int32_t* p_seq    = hm + meta_off_seq_;
    int32_t* p_pos    = hm + meta_off_pos_;
    int32_t* p_loops  = hm + meta_off_loops_;
    int32_t* p_starts = hm + meta_off_starts_;
    int32_t* p_slots  = hm + meta_off_slots_;
    int32_t* p_cond   = hm + meta_off_cond_;

    int max_k = 1;
    int max_kv_len = 0;
    int loop_active_B[4] = {0, 0, 0, 0};
    int loop_active_ms[4] = {1, 1, 1, 1};
    for (int sb = 0; sb < B; ++sb) {
        const int ob = perm[sb];
        int k = std::clamp(seq_loop_counts[ob], 1, max_loops_);
        max_k = std::max(max_k, k);
        for (int l = 0; l < k; ++l) loop_active_B[l] += 1;
        p_tok[sb] = token_ids[ob];
        p_seq[sb] = sb;
        p_pos[sb] = seq_past_lens[ob];
        p_loops[sb] = k;
        p_starts[sb] = sb;
        p_slots[sb] = seq_slots[ob];
        max_kv_len = std::max(max_kv_len, seq_past_lens[ob] + 1);
    }
    p_starts[B] = B;

    for (int loop = 0; loop < max_k; ++loop) {
        int32_t* dst_row = p_cond + static_cast<size_t>(loop) * max_tokens_;
        for (int sb = 0; sb < B; ++sb) {
            int k = p_loops[sb];
            dst_row[sb] = Dory2Config::loop_table_row(k, std::min(k, loop + 1) - 1);
        }
    }
    {
        int32_t* dst_row = p_cond + static_cast<size_t>(max_loops_) * max_tokens_;
        for (int sb = 0; sb < B; ++sb) {
            int k = p_loops[sb];
            dst_row[sb] = Dory2Config::loop_table_row(k, k);
        }
    }

    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, B);
    if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3) {
        std::vector<int> sl_v(B), pl_v(B), ln_v(B, 1);
        for (int sb = 0; sb < B; ++sb) {
            int ob = perm[sb];
            sl_v[sb] = seq_slots[ob];
            pl_v[sb] = seq_past_lens[ob];
        }
        stage_touched_kv_blocks(sl_v, pl_v, ln_v);
    } else {
        num_touched_blks_ = 0;
    }

    const bool use_comp = use_active_k_compaction_ && (B > 1);
    if (use_cuda_graphs_ && kv_top_blocks_ == 0) {
        const int eff_kv = (active_draft_kv_window_ > 0 && max_kv_len > active_draft_kv_window_ + 128)
                               ? (active_draft_kv_window_ + 128) : max_kv_len;
        int bucket_id = (eff_kv <= 256) ? 0 :
                        (eff_kv <= 4096) ? 1 :
                        (eff_kv <= 16384) ? 2 :
                        (eff_kv <= 65536) ? 3 : 4;
        static constexpr int kBucketKv[5] = {128, 4096, 16384, 65536, 262144};
        int bucket_kv = kBucketKv[bucket_id];
        uint64_t act_bits = use_comp
                          ? ((static_cast<uint64_t>(loop_active_B[1] & 63) << 43)
                           | (static_cast<uint64_t>(loop_active_B[2] & 63) << 49)
                           | (static_cast<uint64_t>(loop_active_B[3] & 63) << 55))
                          : 0ULL;
        uint64_t win_bit = (active_draft_kv_window_ > 0) ? (1ULL << 61) : 0ULL;
        uint64_t q4m_bit = active_draft_matryoshka_ ? (1ULL << 62) : 0ULL;
        uint64_t cpu_emb_bit = (weights_.d_embed_tokens == nullptr) ? (1ULL << 63) : 0ULL;
        uint64_t lmv_bits = (static_cast<uint64_t>((active_draft_lm_vocab_ >> 10) & 0xFF) << 32);
        uint64_t gkey = cpu_emb_bit
                      | q4m_bit
                      | win_bit
                      | act_bits
                      | (1ULL << 41) // greedy_argmax = true
                      | (static_cast<uint64_t>(kv_mode_ == RecurrentKvCacheMode::LastLoop ? 1 : 0) << 40)
                      | lmv_bits
                      | (static_cast<uint64_t>(B) << 24)
                      | (static_cast<uint64_t>(max_k) << 16)
                      | static_cast<uint64_t>(bucket_id);
        auto it = decode_graphs_.find(gkey);
        if (it == decode_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCaptureGreedy");
            run_decode_or_prefill_graph_body(B, B, max_k, 1, bucket_kv, 0,
                                             /*greedy_argmax=*/true, /*verify_snap=*/false, /*has_lora=*/false, nullptr,
                                             LogitsMode::Last, nullptr, nullptr,
                                             use_comp ? loop_active_B : nullptr,
                                             use_comp ? loop_active_B : nullptr,
                                             use_comp ? loop_active_ms : nullptr);
            check_cuda(cudaStreamEndCapture(stream_, &graph), "EndCaptureGreedy");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiateGreedy");
            cudaGraphDestroy(graph);
            decode_graphs_[gkey] = exec;
            it = decode_graphs_.find(gkey);
        }
        check_cuda(cudaGraphLaunch(it->second, stream_), "GraphLaunchGreedy");
    } else {
        run_decode_or_prefill_graph_body(B, B, max_k, 1, max_kv_len, 0,
                                         /*greedy_argmax=*/true, /*verify_snap=*/false, /*has_lora=*/false, nullptr,
                                         LogitsMode::Last, nullptr, nullptr,
                                         use_comp ? loop_active_B : nullptr,
                                         use_comp ? loop_active_B : nullptr,
                                         use_comp ? loop_active_ms : nullptr);
    }

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    std::vector<int32_t> out(B);
    for (int sb = 0; sb < B; ++sb) out[perm[sb]] = h_argmax_pinned_[sb];
    return out;
}

std::vector<int32_t> CudaInferenceEngine::forward_decode_sample(
    const std::vector<int32_t>& token_ids,
    const std::vector<int>& seq_loop_counts,
    const std::vector<int>& seq_past_lens,
    const std::vector<int>& seq_slots,
    const std::vector<float>& temps,
    const std::vector<float>& top_ps,
    const std::vector<int32_t>& top_ks,
    const std::vector<uint64_t>& seeds,
    const std::vector<uint32_t>& seq_adapter_ids) {
    const int B = static_cast<int>(token_ids.size());
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("forward_decode_sample: invalid batch size");
    }

    // Keep the common small-batch path allocation-free.
    int local_perm[64];
    std::vector<int> large_perm(B > 64 ? B : 0);
    int* perm = B > 64 ? large_perm.data() : local_perm;
    for (int b = 0; b < B; ++b) perm[b] = b;
    if (use_active_k_compaction_ && B > 1) {
        std::stable_sort(perm, perm + B, [&](int a, int b) {
            return std::clamp(seq_loop_counts[a], 1, max_loops_) >
                   std::clamp(seq_loop_counts[b], 1, max_loops_);
        });
    }

    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    int32_t* p_tok    = hm;
    int32_t* p_seq    = hm + meta_off_seq_;
    int32_t* p_pos    = hm + meta_off_pos_;
    int32_t* p_loops  = hm + meta_off_loops_;
    int32_t* p_starts = hm + meta_off_starts_;
    int32_t* p_slots  = hm + meta_off_slots_;
    int32_t* p_cond   = hm + meta_off_cond_;

    std::vector<uint32_t> h_aids(B, 0u);
    std::vector<float> h_temps(B), h_top_ps(B);
    std::vector<int32_t> h_top_ks(B);
    std::vector<uint64_t> h_seeds(B);
    bool has_lora = false;
    int max_k = 1;
    int max_kv_len = 0;
    int loop_active_B[4] = {0, 0, 0, 0};
    int loop_active_ms[4] = {1, 1, 1, 1};
    for (int sb = 0; sb < B; ++sb) {
        const int ob = perm[sb];
        int k = std::clamp(seq_loop_counts[ob], 1, max_loops_);
        max_k = std::max(max_k, k);
        for (int l = 0; l < k; ++l) loop_active_B[l] += 1;
        p_tok[sb] = token_ids[ob];
        p_seq[sb] = sb;
        p_pos[sb] = seq_past_lens[ob];
        p_loops[sb] = k;
        p_starts[sb] = sb;
        p_slots[sb] = seq_slots[ob];
        max_kv_len = std::max(max_kv_len, seq_past_lens[ob] + 1);
        uint32_t aid = (ob < static_cast<int>(seq_adapter_ids.size())) ? seq_adapter_ids[ob] : 0u;
        h_aids[sb] = aid;
        if (aid != 0u) has_lora = true;
        h_temps[sb] = (ob < static_cast<int>(temps.size())) ? temps[ob] : 0.0f;
        h_top_ps[sb] = (ob < static_cast<int>(top_ps.size())) ? top_ps[ob] : 1.0f;
        h_top_ks[sb] = (ob < static_cast<int>(top_ks.size())) ? top_ks[ob] : 0;
        h_seeds[sb] = (ob < static_cast<int>(seeds.size())) ? seeds[ob] : (42ULL + static_cast<uint64_t>(ob));
    }
    p_starts[B] = B;
    for (int loop = 0; loop < max_k; ++loop) {
        int32_t* dst_row = p_cond + static_cast<size_t>(loop) * max_tokens_;
        for (int sb = 0; sb < B; ++sb) {
            int k = p_loops[sb];
            dst_row[sb] = Dory2Config::loop_table_row(k, std::min(k, loop + 1) - 1);
        }
    }
    {
        int32_t* dst_row = p_cond + static_cast<size_t>(max_loops_) * max_tokens_;
        for (int sb = 0; sb < B; ++sb) {
            int k = p_loops[sb];
            dst_row[sb] = Dory2Config::loop_table_row(k, k);
        }
    }

    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, B);
    if (has_lora) {
        cudaMemcpyAsync(d_token_adapter_ids_, h_aids.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_);
    }
    if (kv_top_blocks_ > 0 && kv_prec_ == KvPrecision::FP8_E4M3) {
        std::vector<int> sl_v(B), pl_v(B), ln_v(B, 1);
        for (int sb = 0; sb < B; ++sb) {
            int ob = perm[sb];
            sl_v[sb] = seq_slots[ob];
            pl_v[sb] = seq_past_lens[ob];
        }
        stage_touched_kv_blocks(sl_v, pl_v, ln_v);
    } else {
        num_touched_blks_ = 0;
    }

    const bool use_comp = use_active_k_compaction_ && (B > 1);
    // Run model body with greedy_argmax=true to skip bf16->f32 conversion, then run GPU 64-bin sampler on d_logits_bf16_!
    // (d_logits_bf16_ is populated right before launch_argmax_bf16; GPU sampler overwrites d_argmax_ids_ cleanly!)
    run_decode_or_prefill_graph_body(B, B, max_k, 1, max_kv_len, 0,
                                     /*greedy_argmax=*/true, /*verify_snap=*/false, has_lora, nullptr,
                                     LogitsMode::Last, nullptr, nullptr,
                                     use_comp ? loop_active_B : nullptr,
                                     use_comp ? loop_active_B : nullptr,
                                     use_comp ? loop_active_ms : nullptr);

    cudaMemcpyAsync(d_samp_temps_, h_temps.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_samp_top_ps_, h_top_ps.data(), B * sizeof(float), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_samp_top_ks_, h_top_ks.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_samp_seeds_, h_seeds.data(), B * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_);
    launch_sample_top_k_top_p_bf16(
        d_logits_bf16_, d_samp_temps_, d_samp_top_ps_, d_samp_top_ks_, d_samp_seeds_,
        d_argmax_ids_, B, cfg_.vocab_size, stream_);

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    std::vector<int32_t> out(B);
    for (int sb = 0; sb < B; ++sb) out[perm[sb]] = h_argmax_pinned_[sb];
    return out;
}

void CudaInferenceEngine::enable_loop_draft(int max_spec_tokens, int max_spec_batch) {
    max_spec_tokens = std::clamp(max_spec_tokens, 1, 7);
    max_spec_batch = std::clamp(max_spec_batch, 1, std::max(1, std::min(max_batch_, 4)));
    const int need_snap_slots = std::max(max_spec_tokens, max_spec_batch * std::min(max_spec_tokens, 3));
    if (max_spec_tokens_ >= max_spec_tokens &&
        max_spec_batch_ >= max_spec_batch &&
        total_snap_slots_ >= need_snap_slots &&
        !d_verify_snap_ssm_.empty()) {
        return;
    }
    free_graphs();
    free_loop_draft_bufs();
    max_spec_tokens_ = max_spec_tokens;
    max_spec_batch_ = max_spec_batch;
    total_snap_slots_ = need_snap_slots;
    active_snap_stride_ = max_spec_tokens_;

    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;

    d_draft_bak_conv_.resize(num_gdp_state_layers_, nullptr);
    d_draft_bak_ssm_.resize(num_gdp_state_layers_, nullptr);
    d_verify_snap_conv_.resize(num_gdp_state_layers_, nullptr);
    d_verify_snap_ssm_.resize(num_gdp_state_layers_, nullptr);

    for (int i = 0; i < num_gdp_state_layers_; ++i) {
        d_draft_bak_conv_[i] = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(max_spec_batch_) * conv_slot_elems, "draft_bak_conv");
        d_draft_bak_ssm_[i] = alloc_gpu_buf<float>(static_cast<size_t>(max_spec_batch_) * ssm_slot_elems, "draft_bak_ssm");
        d_verify_snap_conv_[i] = alloc_gpu_buf<__nv_bfloat16>(static_cast<size_t>(total_snap_slots_) * conv_slot_elems, "verify_snap_conv");
        d_verify_snap_ssm_[i] = alloc_gpu_buf<float>(static_cast<size_t>(total_snap_slots_) * ssm_slot_elems, "verify_snap_ssm");
    }

    k1_gdp_cache_slots_.clear();
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.layer_types[i] == LayerType::LinearAttention) {
            k1_gdp_cache_slots_.push_back(gdp_cache_map_[i][0]);
        }
    }
    // Allocate 8-slot ring pointer tables for single-launch batched D2D copy (zero async H2D race!)
    for (int i = 0; i < kCopyPtrSlots; ++i) {
        d_copy_ptrs_[i] = alloc_gpu_buf<void*>(1024, "copy_ptrs");
        check_cuda(cudaMallocHost(&h_copy_ptrs_pinned_[i], 1024 * sizeof(void*)), "h_copy_ptrs");
    }
}

CudaInferenceEngine::LoopDraftStepResult CudaInferenceEngine::forward_loop_draft_greedy(
    int32_t last_token,
    int pos,
    int slot,
    int target_loops,
    int draft_loops,
    int num_spec_tokens) {
    target_loops = std::clamp(target_loops, 1, max_loops_);
    draft_loops = std::clamp(draft_loops, 1, max_loops_);
    if (use_ssm_fp16_ || target_loops <= draft_loops || num_spec_tokens <= 0) {
        auto out = forward_decode_greedy({last_token}, {target_loops}, {pos}, {slot});
        return {{out[0]}, 0, 0};
    }

    if (num_spec_tokens > 7) num_spec_tokens = 7;
    if (pos + num_spec_tokens >= max_ctx_) {
        num_spec_tokens = std::max(0, max_ctx_ - pos - 1);
        if (num_spec_tokens == 0) {
            auto out = forward_decode_greedy({last_token}, {target_loops}, {pos}, {slot});
            return {{out[0]}, 0, 0};
        }
    }
    enable_loop_draft(num_spec_tokens);

    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t conv_bytes = conv_slot_elems * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = ssm_slot_elems * sizeof(float);

    auto batched_copy = [&](const std::vector<void*>& dsts, const std::vector<void*>& srcs, size_t nbytes) {
        const int n = static_cast<int>(dsts.size());
        if (n <= 0) return;
        if ((nbytes & 15) == 0 && n <= 512) {
            int p = copy_ptrs_ping_;
            copy_ptrs_ping_ = (copy_ptrs_ping_ + 1) % kCopyPtrSlots;
            std::memcpy(h_copy_ptrs_pinned_[p], dsts.data(), static_cast<size_t>(n) * sizeof(void*));
            std::memcpy(h_copy_ptrs_pinned_[p] + n, srcs.data(), static_cast<size_t>(n) * sizeof(void*));
            cudaMemcpyAsync(d_copy_ptrs_[p], h_copy_ptrs_pinned_[p],
                            static_cast<size_t>(2 * n) * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            launch_memcpy_batch_u4(d_copy_ptrs_[p], d_copy_ptrs_[p] + n, nbytes >> 4, n, stream_);
        } else {
            for (int i = 0; i < n; ++i) {
                cudaMemcpyAsync(dsts[i], srcs[i], nbytes, cudaMemcpyDeviceToDevice, stream_);
            }
        }
    };

    std::vector<int> draft_cslots;
    if (draft_loops == 1) {
        draft_cslots = k1_gdp_cache_slots_;
    } else {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
            bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
            int nc = is_rec ? draft_loops : 1;
            for (int l = 0; l < nc; ++l) draft_cslots.push_back(gdp_cache_map_[i][l]);
        }
    }

    // 1. Single-launch batched backup of GDP + Conv1d state (2 launches instead of 46-184 cudaMemcpyAsync!)
    std::vector<void*> conv_dsts, conv_srcs, ssm_dsts, ssm_srcs;
    conv_dsts.reserve(draft_cslots.size()); conv_srcs.reserve(draft_cslots.size());
    ssm_dsts.reserve(draft_cslots.size());  ssm_srcs.reserve(draft_cslots.size());
    for (int cslot : draft_cslots) {
        conv_dsts.push_back(d_draft_bak_conv_[cslot]);
        conv_srcs.push_back(d_gdp_conv_[cslot] + static_cast<size_t>(slot) * conv_slot_elems);
        ssm_dsts.push_back(d_draft_bak_ssm_[cslot]);
        ssm_srcs.push_back(d_gdp_ssm_[cslot] + static_cast<size_t>(slot) * ssm_slot_elems);
    }
    batched_copy(conv_dsts, conv_srcs, conv_bytes);
    batched_copy(ssm_dsts, ssm_srcs, ssm_bytes);

    // 2. Run S speculative draft steps at K = draft_loops (Sink(64)+Recent Window; Matryoshka 4-bit + Draft Shortlist!)
    active_draft_kv_window_ = (draft_kv_window_ > 0 && pos > draft_kv_window_ + 128) ? draft_kv_window_ : 0;
    active_draft_matryoshka_ = draft_matryoshka_4bit_;
    active_draft_lm_vocab_ = draft_lm_head_vocab_;
    std::vector<int32_t> draft_ids;
    draft_ids.reserve(num_spec_tokens);
    int32_t cur_tok = last_token;
    for (int s = 0; s < num_spec_tokens; ++s) {
        auto out = forward_decode_greedy({cur_tok}, {draft_loops}, {pos + s}, {slot});
        cur_tok = out[0];
        draft_ids.push_back(cur_tok);
    }
    active_draft_kv_window_ = 0; // Target Verify ALWAYS attends to the FULL KV cache & full 5-bit weights & full 131K vocab (100% lossless!)
    active_draft_matryoshka_ = false;
    active_draft_lm_vocab_ = 0;

    // 3. Single-launch batched restore of GDP + Conv1d state back to exact pre-draft state
    batched_copy(conv_srcs, conv_dsts, conv_bytes);
    batched_copy(ssm_srcs, ssm_dsts, ssm_bytes);

    // 4. Parallel Multi-Query Verify pass of T = (S + 1) tokens at K = target_loops (event-fenced pinned StepMeta + CUDA Graph!)
    const int T = num_spec_tokens + 1;
    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    int32_t* p_tok    = hm;
    int32_t* p_seq    = hm + meta_off_seq_;
    int32_t* p_pos    = hm + meta_off_pos_;
    int32_t* p_loops  = hm + meta_off_loops_;
    int32_t* p_starts = hm + meta_off_starts_;
    int32_t* p_slots  = hm + meta_off_slots_;
    int32_t* p_cond   = hm + meta_off_cond_;

    p_tok[0] = last_token;
    for (int s = 0; s < num_spec_tokens; ++s) p_tok[s + 1] = draft_ids[s];
    for (int t = 0; t < T; ++t) {
        p_seq[t] = 0;
        p_pos[t] = pos + t;
        p_loops[t] = target_loops;
    }
    p_starts[0] = 0;
    p_starts[1] = T;
    p_slots[0] = slot;
    for (int loop = 0; loop < target_loops; ++loop) {
        int32_t r = Dory2Config::loop_table_row(target_loops, std::min(target_loops, loop + 1) - 1);
        int32_t* dst_row = p_cond + static_cast<size_t>(loop) * max_tokens_;
        for (int t = 0; t < T; ++t) dst_row[t] = r;
    }
    {
        int32_t r = Dory2Config::loop_table_row(target_loops, target_loops);
        int32_t* dst_row = p_cond + static_cast<size_t>(max_loops_) * max_tokens_;
        for (int t = 0; t < T; ++t) dst_row[t] = r;
    }
    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, T);

    const int max_kv_len = pos + T;
    active_snap_stride_ = max_spec_tokens_;
    if (use_cuda_graphs_) {
        int bucket_id = (max_kv_len <= 256) ? 0 :
                        (max_kv_len <= 4096) ? 1 :
                        (max_kv_len <= 16384) ? 2 :
                        (max_kv_len <= 65536) ? 3 : 4;
        static constexpr int kBucketKv[5] = {128, 4096, 16384, 65536, 262144};
        int bucket_kv = kBucketKv[bucket_id];
        uint64_t cpu_emb_bit = (weights_.d_embed_tokens == nullptr) ? (1ULL << 63) : 0ULL;
        uint64_t gkey = cpu_emb_bit
                      | (1ULL << 42) // verify_snap = true
                      | (1ULL << 41) // greedy_argmax = true
                      | (static_cast<uint64_t>(kv_mode_ == RecurrentKvCacheMode::LastLoop ? 1 : 0) << 40)
                      | (static_cast<uint64_t>(1) << 32) // B = 1
                      | (static_cast<uint64_t>(T) << 24)
                      | (static_cast<uint64_t>(target_loops) << 16)
                      | static_cast<uint64_t>(bucket_id);
        auto it = decode_graphs_.find(gkey);
        if (it == decode_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCaptureVerify");
            run_decode_or_prefill_graph_body(1, T, target_loops, T, bucket_kv, 0,
                                             /*greedy_argmax=*/true, /*verify_snap=*/true, /*has_lora=*/false, nullptr);
            check_cuda(cudaStreamEndCapture(stream_, &graph), "EndCaptureVerify");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiateVerify");
            cudaGraphDestroy(graph);
            decode_graphs_[gkey] = exec;
            it = decode_graphs_.find(gkey);
        }
        check_cuda(cudaGraphLaunch(it->second, stream_), "GraphLaunchVerify");
    } else {
        run_decode_or_prefill_graph_body(1, T, target_loops, T, max_kv_len, 0,
                                         /*greedy_argmax=*/true, /*verify_snap=*/true, /*has_lora=*/false, nullptr);
    }

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    // 5. Exact greedy acceptance & single-launch batched FP32 GDP + Conv1d rollback on rejection
    int accepted = 0;
    while (accepted < num_spec_tokens && h_argmax_pinned_[accepted] == draft_ids[accepted]) {
        ++accepted;
    }

    LoopDraftStepResult res;
    res.num_drafted = num_spec_tokens;
    res.num_accepted = accepted;
    res.emitted_tokens.reserve(static_cast<size_t>(accepted + 1));
    for (int i = 0; i < accepted; ++i) res.emitted_tokens.push_back(draft_ids[i]);
    res.emitted_tokens.push_back(h_argmax_pinned_[accepted]);

    if (accepted < num_spec_tokens) {
        std::vector<void*> rb_cd, rb_cs, rb_sd, rb_ss;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
            bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
            int nc = is_rec ? target_loops : 1;
            for (int l = 0; l < nc; ++l) {
                int cslot = gdp_cache_map_[i][l];
                rb_cd.push_back(d_gdp_conv_[cslot] + static_cast<size_t>(slot) * conv_slot_elems);
                rb_cs.push_back(d_verify_snap_conv_[cslot] + static_cast<size_t>(accepted) * conv_slot_elems);
                rb_sd.push_back(d_gdp_ssm_[cslot] + static_cast<size_t>(slot) * ssm_slot_elems);
                rb_ss.push_back(d_verify_snap_ssm_[cslot] + static_cast<size_t>(accepted) * ssm_slot_elems);
            }
        }
        batched_copy(rb_cd, rb_cs, conv_bytes);
        batched_copy(rb_sd, rb_ss, ssm_bytes);
    }

    return res;
}

CudaInferenceEngine::LoopDraftStepResult CudaInferenceEngine::forward_verify_draft_greedy(
    int32_t last_token,
    int pos,
    int slot,
    int target_loops,
    const std::vector<int32_t>& draft_tokens) {
    target_loops = std::clamp(target_loops, 1, max_loops_);
    int num_spec_tokens = std::min<int>(static_cast<int>(draft_tokens.size()), 7);
    if (pos + num_spec_tokens >= max_ctx_) {
        num_spec_tokens = std::max(0, max_ctx_ - pos - 1);
    }
    if (use_ssm_fp16_ || num_spec_tokens <= 0) {
        auto out = forward_decode_greedy({last_token}, {target_loops}, {pos}, {slot});
        return {{out[0]}, 0, 0};
    }
    enable_loop_draft(num_spec_tokens);

    const int T = num_spec_tokens + 1;
    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    int32_t* p_tok    = hm;
    int32_t* p_seq    = hm + meta_off_seq_;
    int32_t* p_pos    = hm + meta_off_pos_;
    int32_t* p_loops  = hm + meta_off_loops_;
    int32_t* p_starts = hm + meta_off_starts_;
    int32_t* p_slots  = hm + meta_off_slots_;
    int32_t* p_cond   = hm + meta_off_cond_;

    p_tok[0] = last_token;
    for (int s = 0; s < num_spec_tokens; ++s) p_tok[s + 1] = draft_tokens[s];
    for (int t = 0; t < T; ++t) {
        p_seq[t] = 0;
        p_pos[t] = pos + t;
        p_loops[t] = target_loops;
    }
    p_starts[0] = 0;
    p_starts[1] = T;
    p_slots[0] = slot;
    for (int loop = 0; loop < target_loops; ++loop) {
        int32_t r = Dory2Config::loop_table_row(target_loops, std::min(target_loops, loop + 1) - 1);
        int32_t* dst_row = p_cond + static_cast<size_t>(loop) * max_tokens_;
        for (int t = 0; t < T; ++t) dst_row[t] = r;
    }
    {
        int32_t r = Dory2Config::loop_table_row(target_loops, target_loops);
        int32_t* dst_row = p_cond + static_cast<size_t>(max_loops_) * max_tokens_;
        for (int t = 0; t < T; ++t) dst_row[t] = r;
    }
    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, T);

    const int max_kv_len = pos + T;
    active_snap_stride_ = max_spec_tokens_;
    if (use_cuda_graphs_ && kv_top_blocks_ == 0) {
        int bucket_id = (max_kv_len <= 256) ? 0 :
                        (max_kv_len <= 4096) ? 1 :
                        (max_kv_len <= 16384) ? 2 :
                        (max_kv_len <= 65536) ? 3 : 4;
        static constexpr int kBucketKv[5] = {128, 4096, 16384, 65536, 262144};
        int bucket_kv = kBucketKv[bucket_id];
        uint64_t cpu_emb_bit = (weights_.d_embed_tokens == nullptr) ? (1ULL << 63) : 0ULL;
        uint64_t gkey = cpu_emb_bit
                      | (1ULL << 42)
                      | (1ULL << 41)
                      | (static_cast<uint64_t>(kv_mode_ == RecurrentKvCacheMode::LastLoop ? 1 : 0) << 40)
                      | (static_cast<uint64_t>(1) << 32)
                      | (static_cast<uint64_t>(T) << 24)
                      | (static_cast<uint64_t>(target_loops) << 16)
                      | static_cast<uint64_t>(bucket_id);
        auto it = decode_graphs_.find(gkey);
        if (it == decode_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCaptureVerifyPL");
            run_decode_or_prefill_graph_body(1, T, target_loops, T, bucket_kv, 0,
                                             /*greedy_argmax=*/true, /*verify_snap=*/true, /*has_lora=*/false, nullptr);
            check_cuda(cudaStreamEndCapture(stream_, &graph), "EndCaptureVerifyPL");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiateVerifyPL");
            cudaGraphDestroy(graph);
            decode_graphs_[gkey] = exec;
            it = decode_graphs_.find(gkey);
        }
        check_cuda(cudaGraphLaunch(it->second, stream_), "GraphLaunchVerifyPL");
    } else {
        run_decode_or_prefill_graph_body(1, T, target_loops, T, max_kv_len, 0,
                                         /*greedy_argmax=*/true, /*verify_snap=*/true, /*has_lora=*/false, nullptr);
    }

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    int accepted = 0;
    while (accepted < num_spec_tokens && h_argmax_pinned_[accepted] == draft_tokens[accepted]) {
        ++accepted;
    }

    LoopDraftStepResult res;
    res.num_drafted = num_spec_tokens;
    res.num_accepted = accepted;
    res.emitted_tokens.reserve(static_cast<size_t>(accepted + 1));
    for (int i = 0; i < accepted; ++i) res.emitted_tokens.push_back(draft_tokens[i]);
    res.emitted_tokens.push_back(h_argmax_pinned_[accepted]);

    if (accepted < num_spec_tokens) {
        const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
        const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                      cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
        const size_t conv_bytes = conv_slot_elems * sizeof(__nv_bfloat16);
        const size_t ssm_bytes = ssm_slot_elems * sizeof(float);
        std::vector<void*> rb_cd, rb_cs, rb_sd, rb_ss;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
            bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
            int nc = is_rec ? target_loops : 1;
            for (int l = 0; l < nc; ++l) {
                int cslot = gdp_cache_map_[i][l];
                rb_cd.push_back(d_gdp_conv_[cslot] + static_cast<size_t>(slot) * conv_slot_elems);
                rb_cs.push_back(d_verify_snap_conv_[cslot] + static_cast<size_t>(accepted) * conv_slot_elems);
                rb_sd.push_back(d_gdp_ssm_[cslot] + static_cast<size_t>(slot) * ssm_slot_elems);
                rb_ss.push_back(d_verify_snap_ssm_[cslot] + static_cast<size_t>(accepted) * ssm_slot_elems);
            }
        }
        auto batched_copy = [&](const std::vector<void*>& dsts, const std::vector<void*>& srcs, size_t nbytes) {
            const int n = static_cast<int>(dsts.size());
            if (n <= 0) return;
            if ((nbytes & 15) == 0 && n <= 512) {
                int p = copy_ptrs_ping_;
                copy_ptrs_ping_ = (copy_ptrs_ping_ + 1) % kCopyPtrSlots;
                std::memcpy(h_copy_ptrs_pinned_[p], dsts.data(), static_cast<size_t>(n) * sizeof(void*));
                std::memcpy(h_copy_ptrs_pinned_[p] + n, srcs.data(), static_cast<size_t>(n) * sizeof(void*));
                cudaMemcpyAsync(d_copy_ptrs_[p], h_copy_ptrs_pinned_[p],
                                static_cast<size_t>(2 * n) * sizeof(void*), cudaMemcpyHostToDevice, stream_);
                launch_memcpy_batch_u4(d_copy_ptrs_[p], d_copy_ptrs_[p] + n, nbytes >> 4, n, stream_);
            } else {
                for (int i = 0; i < n; ++i) cudaMemcpyAsync(dsts[i], srcs[i], nbytes, cudaMemcpyDeviceToDevice, stream_);
            }
        };
        batched_copy(rb_cd, rb_cs, conv_bytes);
        batched_copy(rb_sd, rb_ss, ssm_bytes);
    }

    return res;
}

std::vector<CudaInferenceEngine::LoopDraftStepResult> CudaInferenceEngine::forward_loop_draft_batch_greedy(
    const std::vector<int32_t>& last_tokens,
    const std::vector<int>& positions,
    const std::vector<int>& slots,
    const std::vector<int>& target_loops,
    int draft_loops,
    int num_spec_tokens) {
    const int B = static_cast<int>(last_tokens.size());
    if (B == 0) return {};
    if (use_ssm_fp16_) {
        auto out = forward_decode_greedy(last_tokens, target_loops, positions, slots);
        std::vector<LoopDraftStepResult> r(B);
        for (int b = 0; b < B; ++b) r[b].emitted_tokens = {out[b]};
        return r;
    }
    if (B == 1) {
        return {forward_loop_draft_greedy(last_tokens[0], positions[0], slots[0], target_loops[0], draft_loops, num_spec_tokens)};
    }

    draft_loops = std::clamp(draft_loops, 1, max_loops_);
    const int spec_cap = std::max(max_batch_, (max_batch_ >= 2) ? 16 : 8);
    int max_s = std::min({num_spec_tokens, 3, std::max(0, (spec_cap / B) - 1)});
    int max_k = 1;
    bool all_eligible = (B <= 4 && max_s >= 1);
    int min_pos = positions[0];
    for (int b = 0; b < B; ++b) {
        int tk = std::clamp(target_loops[b], 1, max_loops_);
        max_k = std::max(max_k, tk);
        min_pos = std::min(min_pos, positions[b]);
        if (tk <= draft_loops || positions[b] + max_s >= max_ctx_) all_eligible = false;
    }
    if (!all_eligible) {
        auto out = forward_decode_greedy(last_tokens, target_loops, positions, slots);
        std::vector<LoopDraftStepResult> res(B);
        for (int b = 0; b < B; ++b) res[b] = {{out[b]}, 0, 0};
        return res;
    }

    enable_loop_draft(std::max(max_spec_tokens_, max_s), std::max(max_spec_batch_, B));

    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t conv_bytes = conv_slot_elems * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = ssm_slot_elems * sizeof(float);

    auto batched_copy = [&](const std::vector<void*>& dsts, const std::vector<void*>& srcs, size_t nbytes) {
        const int n = static_cast<int>(dsts.size());
        if (n <= 0) return;
        if ((nbytes & 15) == 0 && n <= 512) {
            int p = copy_ptrs_ping_;
            copy_ptrs_ping_ = (copy_ptrs_ping_ + 1) % kCopyPtrSlots;
            std::memcpy(h_copy_ptrs_pinned_[p], dsts.data(), static_cast<size_t>(n) * sizeof(void*));
            std::memcpy(h_copy_ptrs_pinned_[p] + n, srcs.data(), static_cast<size_t>(n) * sizeof(void*));
            cudaMemcpyAsync(d_copy_ptrs_[p], h_copy_ptrs_pinned_[p],
                            static_cast<size_t>(2 * n) * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            launch_memcpy_batch_u4(d_copy_ptrs_[p], d_copy_ptrs_[p] + n, nbytes >> 4, n, stream_);
        } else {
            for (int i = 0; i < n; ++i) {
                cudaMemcpyAsync(dsts[i], srcs[i], nbytes, cudaMemcpyDeviceToDevice, stream_);
            }
        }
    };

    std::vector<int> draft_cslots;
    if (draft_loops == 1) {
        draft_cslots = k1_gdp_cache_slots_;
    } else {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
            bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
            int nc = is_rec ? draft_loops : 1;
            for (int l = 0; l < nc; ++l) draft_cslots.push_back(gdp_cache_map_[i][l]);
        }
    }

    // 1. Single-launch batched backup for all B slots (2 launches instead of 184-368 cudaMemcpyAsync!)
    std::vector<void*> conv_dsts, conv_srcs, ssm_dsts, ssm_srcs;
    conv_dsts.reserve(draft_cslots.size() * B); conv_srcs.reserve(draft_cslots.size() * B);
    ssm_dsts.reserve(draft_cslots.size() * B);  ssm_srcs.reserve(draft_cslots.size() * B);
    for (int cslot : draft_cslots) {
        for (int b = 0; b < B; ++b) {
            conv_dsts.push_back(d_draft_bak_conv_[cslot] + static_cast<size_t>(b) * conv_slot_elems);
            conv_srcs.push_back(d_gdp_conv_[cslot] + static_cast<size_t>(slots[b]) * conv_slot_elems);
            ssm_dsts.push_back(d_draft_bak_ssm_[cslot] + static_cast<size_t>(b) * ssm_slot_elems);
            ssm_srcs.push_back(d_gdp_ssm_[cslot] + static_cast<size_t>(slots[b]) * ssm_slot_elems);
        }
    }
    batched_copy(conv_dsts, conv_srcs, conv_bytes);
    batched_copy(ssm_dsts, ssm_srcs, ssm_bytes);

    // 2. Run max_s batched draft steps at K = draft_loops (with optional Sink(64)+Window, Matryoshka 4-bit & Shortlist!)
    active_draft_kv_window_ = (draft_kv_window_ > 0 && min_pos > draft_kv_window_ + 128) ? draft_kv_window_ : 0;
    active_draft_matryoshka_ = draft_matryoshka_4bit_;
    active_draft_lm_vocab_ = draft_lm_head_vocab_;
    std::vector<std::vector<int32_t>> draft_ids(B, std::vector<int32_t>(max_s));
    std::vector<int32_t> cur_toks = last_tokens;
    std::vector<int> cur_pos = positions;
    std::vector<int> draft_ks(B, draft_loops);
    for (int s = 0; s < max_s; ++s) {
        cur_toks = forward_decode_greedy(cur_toks, draft_ks, cur_pos, slots);
        for (int b = 0; b < B; ++b) {
            draft_ids[b][s] = cur_toks[b];
            cur_pos[b] += 1;
        }
    }
    active_draft_kv_window_ = 0;
    active_draft_matryoshka_ = false;
    active_draft_lm_vocab_ = 0;

    // 3. Single-launch batched restore for all B slots
    batched_copy(conv_srcs, conv_dsts, conv_bytes);
    batched_copy(ssm_srcs, ssm_dsts, ssm_bytes);

    // 4. Batched Multi-Query Parallel Verify pass with 1-copy pinned StepMeta + CUDA Graph capture!
    const int T_per_seq = max_s + 1;
    const int total_T = B * T_per_seq;
    int meta_slot = 0;
    int32_t* hm = acquire_step_meta_buf(meta_slot);
    int32_t* p_tok    = hm;
    int32_t* p_seq    = hm + meta_off_seq_;
    int32_t* p_pos    = hm + meta_off_pos_;
    int32_t* p_loops  = hm + meta_off_loops_;
    int32_t* p_starts = hm + meta_off_starts_;
    int32_t* p_slots  = hm + meta_off_slots_;
    int32_t* p_cond   = hm + meta_off_cond_;

    int max_kv_len = 0;
    for (int b = 0; b < B; ++b) {
        p_starts[b] = b * T_per_seq;
        p_slots[b] = slots[b];
        int tk = std::clamp(target_loops[b], 1, max_loops_);
        max_kv_len = std::max(max_kv_len, positions[b] + T_per_seq);
        for (int t = 0; t < T_per_seq; ++t) {
            int idx = b * T_per_seq + t;
            p_tok[idx] = (t == 0) ? last_tokens[b] : draft_ids[b][t - 1];
            p_seq[idx] = b;
            p_pos[idx] = positions[b] + t;
            p_loops[idx] = tk;
            for (int loop = 0; loop < max_k; ++loop) {
                p_cond[static_cast<size_t>(loop) * max_tokens_ + idx] =
                    Dory2Config::loop_table_row(tk, std::min(tk, loop + 1) - 1);
            }
            p_cond[static_cast<size_t>(max_loops_) * max_tokens_ + idx] =
                Dory2Config::loop_table_row(tk, tk);
        }
    }
    p_starts[B] = total_T;
    upload_step_meta_buf(meta_slot);
    stage_cpu_embeddings(hm, total_T);

    active_snap_stride_ = max_s;
    if (use_cuda_graphs_) {
        int bucket_id = (max_kv_len <= 256) ? 0 :
                        (max_kv_len <= 4096) ? 1 :
                        (max_kv_len <= 16384) ? 2 :
                        (max_kv_len <= 65536) ? 3 : 4;
        static constexpr int kBucketKv[5] = {128, 4096, 16384, 65536, 262144};
        int bucket_kv = kBucketKv[bucket_id];
        uint64_t cpu_emb_bit = (weights_.d_embed_tokens == nullptr) ? (1ULL << 63) : 0ULL;
        uint64_t gkey = cpu_emb_bit
                      | (1ULL << 42) // verify_snap = true
                      | (1ULL << 41) // greedy_argmax = true
                      | (static_cast<uint64_t>(kv_mode_ == RecurrentKvCacheMode::LastLoop ? 1 : 0) << 40)
                      | (static_cast<uint64_t>(B) << 32)
                      | (static_cast<uint64_t>(T_per_seq) << 24)
                      | (static_cast<uint64_t>(max_k) << 16)
                      | static_cast<uint64_t>(bucket_id);
        auto it = decode_graphs_.find(gkey);
        if (it == decode_graphs_.end()) {
            cudaGraph_t graph = nullptr;
            check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed), "BeginCaptureBatchVerify");
            run_decode_or_prefill_graph_body(B, total_T, max_k, T_per_seq, bucket_kv, 0,
                                             /*greedy_argmax=*/true, /*verify_snap=*/true, /*has_lora=*/false, nullptr);
            check_cuda(cudaStreamEndCapture(stream_, &graph), "EndCaptureBatchVerify");
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiateBatchVerify");
            cudaGraphDestroy(graph);
            decode_graphs_[gkey] = exec;
            it = decode_graphs_.find(gkey);
        }
        check_cuda(cudaGraphLaunch(it->second, stream_), "GraphLaunchBatchVerify");
    } else {
        run_decode_or_prefill_graph_body(B, total_T, max_k, T_per_seq, max_kv_len, 0,
                                         /*greedy_argmax=*/true, /*verify_snap=*/true, /*has_lora=*/false, nullptr);
    }
    active_snap_stride_ = max_spec_tokens_;

    cudaMemcpyAsync(h_argmax_pinned_, d_argmax_ids_, total_T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);

    // 5. Per-sequence greedy acceptance & single-launch batched FP32 GDP + Conv1d rollback!
    std::vector<LoopDraftStepResult> results(B);
    std::vector<void*> rb_cd, rb_cs, rb_sd, rb_ss;
    for (int b = 0; b < B; ++b) {
        int accepted = 0;
        while (accepted < max_s && h_argmax_pinned_[b * T_per_seq + accepted] == draft_ids[b][accepted]) {
            ++accepted;
        }
        results[b].num_drafted = max_s;
        results[b].num_accepted = accepted;
        results[b].emitted_tokens.reserve(static_cast<size_t>(accepted + 1));
        for (int i = 0; i < accepted; ++i) results[b].emitted_tokens.push_back(draft_ids[b][i]);
        results[b].emitted_tokens.push_back(h_argmax_pinned_[b * T_per_seq + accepted]);

        if (accepted < max_s) {
            const size_t snap_idx = static_cast<size_t>(b) * max_s + accepted;
            int tk = std::clamp(target_loops[b], 1, max_loops_);
            for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
                if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
                bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
                int nc = is_rec ? tk : 1;
                for (int l = 0; l < nc; ++l) {
                    int cslot = gdp_cache_map_[i][l];
                    rb_cd.push_back(d_gdp_conv_[cslot] + static_cast<size_t>(slots[b]) * conv_slot_elems);
                    rb_cs.push_back(d_verify_snap_conv_[cslot] + snap_idx * conv_slot_elems);
                    rb_sd.push_back(d_gdp_ssm_[cslot] + static_cast<size_t>(slots[b]) * ssm_slot_elems);
                    rb_ss.push_back(d_verify_snap_ssm_[cslot] + snap_idx * ssm_slot_elems);
                }
            }
        }
    }
    if (!rb_cd.empty()) {
        batched_copy(rb_cd, rb_cs, conv_bytes);
        batched_copy(rb_sd, rb_ss, ssm_bytes);
    }
    return results;
}

void CudaInferenceEngine::enable_paged_prefix_and_swap(int num_gdp_checkpoints, int num_host_swap_blocks) {
    free_paged_aux_bufs();
    num_gdp_checkpoints_ = std::max(0, num_gdp_checkpoints);
    num_host_swap_blocks_ = std::max(0, num_host_swap_blocks);

    cache_mgr_.init(cfg_, kv_prec_, kv_mode_, max_loops_,
                    num_kv_blocks_, max_batch_, num_gdp_checkpoints_, num_host_swap_blocks_);

    if (num_gdp_checkpoints_ > 0) {
        const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
        const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                      cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
        d_gdp_ckpt_conv_.resize(num_gdp_state_layers_, nullptr);
        d_gdp_ckpt_ssm_.resize(num_gdp_state_layers_, nullptr);
        if (use_ssm_fp16_) d_gdp_ckpt_ssm_scale_.resize(num_gdp_state_layers_, nullptr);
        for (int i = 0; i < num_gdp_state_layers_; ++i) {
            d_gdp_ckpt_conv_[i] = alloc_gpu_buf<__nv_bfloat16>(
                static_cast<size_t>(num_gdp_checkpoints_) * conv_slot_elems, "gdp_ckpt_conv");
            const size_t ssm_f32_cnt = use_ssm_fp16_
                ? (static_cast<size_t>(num_gdp_checkpoints_) * ssm_slot_elems + 1) / 2
                : static_cast<size_t>(num_gdp_checkpoints_) * ssm_slot_elems;
            d_gdp_ckpt_ssm_[i] = alloc_gpu_buf<float>(ssm_f32_cnt, "gdp_ckpt_ssm");
            if (use_ssm_fp16_) {
                d_gdp_ckpt_ssm_scale_[i] = alloc_gpu_buf<float>(
                    static_cast<size_t>(num_gdp_checkpoints_) * cfg_.linear_num_value_heads, "gdp_ckpt_ssm_scale");
            }
        }
    }

    if (num_host_swap_blocks_ > 0) {
        const int kv_size = cfg_.num_key_value_heads * cfg_.head_dim;
        if (kv_prec_ != KvPrecision::BF16) {
            const size_t full_bytes = static_cast<size_t>(num_host_swap_blocks_) * kKvBlockSize * kv_size * sizeof(uint8_t);
            const size_t k_swap = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H)
                                      ? full_bytes : (full_bytes / 2);
            const size_t v_swap = (kv_prec_ == KvPrecision::FP8_E4M3) ? full_bytes : (full_bytes / 2);
            const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
            const size_t sc_bytes = static_cast<size_t>(num_host_swap_blocks_) * kKvBlockSize * cfg_.num_key_value_heads * sc_mult * sizeof(float);
            h_swap_k_fp8_.resize(num_attn_cache_layers_, nullptr);
            h_swap_v_fp8_.resize(num_attn_cache_layers_, nullptr);
            h_swap_k_sc_.resize(num_attn_cache_layers_, nullptr);
            h_swap_v_sc_.resize(num_attn_cache_layers_, nullptr);
            for (int i = 0; i < num_attn_cache_layers_; ++i) {
                check_cuda(cudaHostAlloc(&h_swap_k_fp8_[i], k_swap, cudaHostAllocDefault), "cudaHostAlloc swap_k_quant");
                check_cuda(cudaHostAlloc(&h_swap_v_fp8_[i], v_swap, cudaHostAllocDefault), "cudaHostAlloc swap_v_quant");
                check_cuda(cudaHostAlloc(&h_swap_k_sc_[i], sc_bytes, cudaHostAllocDefault), "cudaHostAlloc swap_k_sc");
                check_cuda(cudaHostAlloc(&h_swap_v_sc_[i], sc_bytes, cudaHostAllocDefault), "cudaHostAlloc swap_v_sc");
            }
        } else {
            const size_t swap_bytes = static_cast<size_t>(num_host_swap_blocks_) * kKvBlockSize * kv_size * sizeof(__nv_bfloat16);
            h_swap_k_.resize(num_attn_cache_layers_, nullptr);
            h_swap_v_.resize(num_attn_cache_layers_, nullptr);
            for (int i = 0; i < num_attn_cache_layers_; ++i) {
                check_cuda(cudaHostAlloc(&h_swap_k_[i], swap_bytes, cudaHostAllocDefault), "cudaHostAlloc swap_k");
                check_cuda(cudaHostAlloc(&h_swap_v_[i], swap_bytes, cudaHostAllocDefault), "cudaHostAlloc swap_v");
            }
        }
    }
}

void CudaInferenceEngine::set_seq_block_table(int slot, const std::vector<int32_t>& block_ids) {
    if (slot < 0 || slot >= max_batch_) throw std::runtime_error("set_seq_block_table: invalid slot");
    if (static_cast<int>(block_ids.size()) > max_blocks_per_seq_) {
        throw std::runtime_error("set_seq_block_table: too many blocks");
    }
    if (!block_ids.empty()) {
        std::memcpy(h_block_tables_.data() + static_cast<size_t>(slot) * max_blocks_per_seq_,
                    block_ids.data(), block_ids.size() * sizeof(int32_t));
        cudaMemcpyAsync(d_block_tables_ + static_cast<size_t>(slot) * max_blocks_per_seq_,
                        block_ids.data(), block_ids.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
    }
}

void CudaInferenceEngine::reset_slot_gdp_state(int slot) {
    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t HV = static_cast<size_t>(cfg_.linear_num_value_heads);
    for (int i = 0; i < num_gdp_state_layers_; ++i) {
        cudaMemsetAsync(d_gdp_conv_[i] + static_cast<size_t>(slot) * conv_slot_elems,
                        0, conv_slot_elems * sizeof(__nv_bfloat16), stream_);
        if (use_ssm_fp16_) {
            cudaMemsetAsync(d_gdp_ssm_fp16_[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                            0, ssm_slot_elems * sizeof(uint16_t), stream_);
            cudaMemsetAsync(d_gdp_ssm_scale_[i] + static_cast<size_t>(slot) * HV,
                            0, HV * sizeof(float), stream_);
        } else {
            cudaMemsetAsync(d_gdp_ssm_[i] + static_cast<size_t>(slot) * ssm_slot_elems,
                            0, ssm_slot_elems * sizeof(float), stream_);
        }
    }
}

void CudaInferenceEngine::save_gdp_checkpoint(int src_slot, int ckpt_slot, int num_loops) {
    if (ckpt_slot < 0 || ckpt_slot >= num_gdp_checkpoints_) return;
    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t HV = static_cast<size_t>(cfg_.linear_num_value_heads);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
        bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
        int nc = is_rec ? std::min(num_loops, max_loops_) : 1;
        for (int l = 0; l < nc; ++l) {
            int cslot = gdp_cache_map_[i][l];
            cudaMemcpyAsync(d_gdp_ckpt_conv_[cslot] + static_cast<size_t>(ckpt_slot) * conv_slot_elems,
                            d_gdp_conv_[cslot] + static_cast<size_t>(src_slot) * conv_slot_elems,
                            conv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            if (use_ssm_fp16_) {
                uint16_t* ckpt_fp16 = reinterpret_cast<uint16_t*>(d_gdp_ckpt_ssm_[cslot]);
                cudaMemcpyAsync(ckpt_fp16 + static_cast<size_t>(ckpt_slot) * ssm_slot_elems,
                                d_gdp_ssm_fp16_[cslot] + static_cast<size_t>(src_slot) * ssm_slot_elems,
                                ssm_slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_gdp_ckpt_ssm_scale_[cslot] + static_cast<size_t>(ckpt_slot) * HV,
                                d_gdp_ssm_scale_[cslot] + static_cast<size_t>(src_slot) * HV,
                                HV * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            } else {
                cudaMemcpyAsync(d_gdp_ckpt_ssm_[cslot] + static_cast<size_t>(ckpt_slot) * ssm_slot_elems,
                                d_gdp_ssm_[cslot] + static_cast<size_t>(src_slot) * ssm_slot_elems,
                                ssm_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            }
        }
    }
}

void CudaInferenceEngine::load_gdp_checkpoint(int ckpt_slot, int dst_slot, int num_loops) {
    if (ckpt_slot < 0 || ckpt_slot >= num_gdp_checkpoints_) return;
    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t HV = static_cast<size_t>(cfg_.linear_num_value_heads);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
        bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
        int nc = is_rec ? std::min(num_loops, max_loops_) : 1;
        for (int l = 0; l < nc; ++l) {
            int cslot = gdp_cache_map_[i][l];
            cudaMemcpyAsync(d_gdp_conv_[cslot] + static_cast<size_t>(dst_slot) * conv_slot_elems,
                            d_gdp_ckpt_conv_[cslot] + static_cast<size_t>(ckpt_slot) * conv_slot_elems,
                            conv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            if (use_ssm_fp16_) {
                const uint16_t* ckpt_fp16 = reinterpret_cast<const uint16_t*>(d_gdp_ckpt_ssm_[cslot]);
                cudaMemcpyAsync(d_gdp_ssm_fp16_[cslot] + static_cast<size_t>(dst_slot) * ssm_slot_elems,
                                ckpt_fp16 + static_cast<size_t>(ckpt_slot) * ssm_slot_elems,
                                ssm_slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_gdp_ssm_scale_[cslot] + static_cast<size_t>(dst_slot) * HV,
                                d_gdp_ckpt_ssm_scale_[cslot] + static_cast<size_t>(ckpt_slot) * HV,
                                HV * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            } else {
                cudaMemcpyAsync(d_gdp_ssm_[cslot] + static_cast<size_t>(dst_slot) * ssm_slot_elems,
                                d_gdp_ckpt_ssm_[cslot] + static_cast<size_t>(ckpt_slot) * ssm_slot_elems,
                                ssm_slot_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            }
        }
    }
}

void CudaInferenceEngine::copy_kv_blocks_gpu_to_host_dma(
    const std::vector<int32_t>& gpu_block_ids,
    const std::vector<int32_t>& host_block_ids,
    bool use_coalesced) {
    if (gpu_block_ids.size() != host_block_ids.size() || gpu_block_ids.empty()) return;
    const size_t n = gpu_block_ids.size();
    const size_t blk_elems = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * cfg_.head_dim;

    if (use_coalesced && n >= 4) {
        // Double-Buffered Coalesced GPU Pack + Dedicated Copy Stream (0 mid-loop GPU stalls!)
        const size_t max_blk_bytes = (kv_prec_ == KvPrecision::BF16) ? (blk_elems * 2ULL) : blk_elems;
        constexpr size_t kChunkBlks = 256;
        const size_t need_stage = std::min(n, kChunkBlks) * max_blk_bytes;
        if (need_stage > swap_stage_bytes_) {
            for (int b = 0; b < 2; ++b) {
                free_gpu_buf(d_swap_stage_[b]);
                if (h_swap_stage_pinned_[b]) { cudaFreeHost(h_swap_stage_pinned_[b]); h_swap_stage_pinned_[b] = nullptr; }
            }
            swap_stage_bytes_ = std::max<size_t>(need_stage, 16ULL * 1024 * 1024);
            for (int b = 0; b < 2; ++b) {
                d_swap_stage_[b] = alloc_gpu_buf<uint8_t>(swap_stage_bytes_, "swap_stage_gpu");
                check_cuda(cudaHostAlloc(&h_swap_stage_pinned_[b], swap_stage_bytes_, cudaHostAllocDefault), "swap_stage_host");
            }
        }
        if (static_cast<int>(kChunkBlks) > swap_blk_ids_cap_) {
            for (int b = 0; b < 2; ++b) free_gpu_buf(d_swap_blk_ids_[b]);
            swap_blk_ids_cap_ = static_cast<int>(kChunkBlks);
            for (int b = 0; b < 2; ++b) d_swap_blk_ids_[b] = alloc_gpu_buf<int32_t>(swap_blk_ids_cap_, "swap_blk_ids");
        }
        cudaEventRecord(swap_ev_, stream_);
        cudaStreamWaitEvent(swap_stream_, swap_ev_, 0);

        auto is_contiguous = [&](size_t off, int cn) -> bool {
            int32_t b0 = host_block_ids[off];
            for (int i = 1; i < cn; ++i) {
                if (host_block_ids[off + i] != b0 + i) return false;
            }
            return true;
        };

        // Pipeline across ALL chunks & pools using 2 ping-pong staging slabs so GPU pack+D2H overlaps CPU scatter!
        struct PendingScatter {
            bool active = false;
            uint8_t* h_pool = nullptr;
            size_t off = 0;
            int cn = 0;
            size_t blk_bytes = 0;
        };
        PendingScatter pending[2];
        int ping = 0;

        auto flush_slot = [&](int slot_idx) {
            if (!pending[slot_idx].active) return;
            cudaEventSynchronize(swap_chunk_ev_[slot_idx]);
            auto& p = pending[slot_idx];
            for (int i = 0; i < p.cn; ++i) {
                std::memcpy(p.h_pool + static_cast<size_t>(host_block_ids[p.off + i]) * p.blk_bytes,
                            h_swap_stage_pinned_[slot_idx] + static_cast<size_t>(i) * p.blk_bytes, p.blk_bytes);
            }
            p.active = false;
        };

        auto transfer_pool = [&](const void* d_pool, void* h_pool, size_t blk_bytes) {
            auto* hp = static_cast<uint8_t*>(h_pool);
            for (size_t off = 0; off < n; off += kChunkBlks) {
                const int cn = static_cast<int>(std::min(kChunkBlks, n - off));
                flush_slot(ping);
                cudaMemcpyAsync(d_swap_blk_ids_[ping], gpu_block_ids.data() + off,
                                cn * sizeof(int32_t), cudaMemcpyHostToDevice, swap_stream_);
                launch_pack_blocks_u4(reinterpret_cast<uint4*>(d_swap_stage_[ping]),
                                      reinterpret_cast<const uint4*>(d_pool),
                                      d_swap_blk_ids_[ping], cn, blk_bytes >> 4, swap_stream_);
                if (is_contiguous(off, cn)) {
                    // Zero-CPU-copy direct coalesced DMA straight into contiguous pinned host slab!
                    cudaMemcpyAsync(hp + static_cast<size_t>(host_block_ids[off]) * blk_bytes,
                                    d_swap_stage_[ping],
                                    static_cast<size_t>(cn) * blk_bytes, cudaMemcpyDeviceToHost, swap_stream_);
                } else {
                    cudaMemcpyAsync(h_swap_stage_pinned_[ping], d_swap_stage_[ping],
                                    static_cast<size_t>(cn) * blk_bytes, cudaMemcpyDeviceToHost, swap_stream_);
                    cudaEventRecord(swap_chunk_ev_[ping], swap_stream_);
                    pending[ping] = {true, hp, off, cn, blk_bytes};
                }
                ping ^= 1;
            }
        };

        if (kv_prec_ != KvPrecision::BF16) {
            const size_t k_blk = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H) ? blk_elems : (blk_elems / 2);
            const size_t v_blk = (kv_prec_ == KvPrecision::FP8_E4M3) ? blk_elems : (blk_elems / 2);
            const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
            const size_t sc_bytes = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * sc_mult * sizeof(float);
            for (int l = 0; l < num_attn_cache_layers_; ++l) {
                transfer_pool(d_k_caches_fp8_[l], h_swap_k_fp8_[l], k_blk);
                transfer_pool(d_v_caches_fp8_[l], h_swap_v_fp8_[l], v_blk);
                transfer_pool(d_k_scales_[l], h_swap_k_sc_[l], sc_bytes);
                transfer_pool(d_v_scales_[l], h_swap_v_sc_[l], sc_bytes);
            }
        } else {
            const size_t blk_bytes = blk_elems * sizeof(__nv_bfloat16);
            for (int l = 0; l < num_attn_cache_layers_; ++l) {
                transfer_pool(d_k_caches_[l], h_swap_k_[l], blk_bytes);
                transfer_pool(d_v_caches_[l], h_swap_v_[l], blk_bytes);
            }
        }
        flush_slot(0);
        flush_slot(1);
        cudaStreamSynchronize(swap_stream_);
        return;
    }

    if (kv_prec_ != KvPrecision::BF16) {
        const size_t k_blk = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H) ? blk_elems : (blk_elems / 2);
        const size_t v_blk = (kv_prec_ == KvPrecision::FP8_E4M3) ? blk_elems : (blk_elems / 2);
        const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
        const size_t sc_elems = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * sc_mult;
        const size_t sc_bytes = sc_elems * sizeof(float);
        for (int l = 0; l < num_attn_cache_layers_; ++l) {
            for (size_t i = 0; i < n; ++i) {
                cudaMemcpyAsync(h_swap_k_fp8_[l] + static_cast<size_t>(host_block_ids[i]) * k_blk,
                                d_k_caches_fp8_[l] + static_cast<size_t>(gpu_block_ids[i]) * k_blk,
                                k_blk, cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_swap_v_fp8_[l] + static_cast<size_t>(host_block_ids[i]) * v_blk,
                                d_v_caches_fp8_[l] + static_cast<size_t>(gpu_block_ids[i]) * v_blk,
                                v_blk, cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_swap_k_sc_[l] + static_cast<size_t>(host_block_ids[i]) * sc_elems,
                                d_k_scales_[l] + static_cast<size_t>(gpu_block_ids[i]) * sc_elems,
                                sc_bytes, cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_swap_v_sc_[l] + static_cast<size_t>(host_block_ids[i]) * sc_elems,
                                d_v_scales_[l] + static_cast<size_t>(gpu_block_ids[i]) * sc_elems,
                                sc_bytes, cudaMemcpyDeviceToHost, stream_);
            }
        }
    } else {
        const size_t blk_bytes = blk_elems * sizeof(__nv_bfloat16);
        for (int l = 0; l < num_attn_cache_layers_; ++l) {
            for (size_t i = 0; i < n; ++i) {
                cudaMemcpyAsync(h_swap_k_[l] + static_cast<size_t>(host_block_ids[i]) * blk_elems,
                                d_k_caches_[l] + static_cast<size_t>(gpu_block_ids[i]) * blk_elems,
                                blk_bytes, cudaMemcpyDeviceToHost, stream_);
                cudaMemcpyAsync(h_swap_v_[l] + static_cast<size_t>(host_block_ids[i]) * blk_elems,
                                d_v_caches_[l] + static_cast<size_t>(gpu_block_ids[i]) * blk_elems,
                                blk_bytes, cudaMemcpyDeviceToHost, stream_);
            }
        }
    }
    cudaStreamSynchronize(stream_);
}

void CudaInferenceEngine::copy_kv_blocks_host_to_gpu_dma(
    const std::vector<int32_t>& host_block_ids,
    const std::vector<int32_t>& gpu_block_ids,
    bool use_coalesced) {
    if (host_block_ids.size() != gpu_block_ids.size() || host_block_ids.empty()) return;
    const size_t n = host_block_ids.size();
    const size_t blk_elems = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * cfg_.head_dim;

    if (use_coalesced && n >= 4) {
        const size_t max_blk_bytes = (kv_prec_ == KvPrecision::BF16) ? (blk_elems * 2ULL) : blk_elems;
        constexpr size_t kChunkBlks = 256;
        const size_t need_stage = std::min(n, kChunkBlks) * max_blk_bytes;
        if (need_stage > swap_stage_bytes_) {
            for (int b = 0; b < 2; ++b) {
                free_gpu_buf(d_swap_stage_[b]);
                if (h_swap_stage_pinned_[b]) { cudaFreeHost(h_swap_stage_pinned_[b]); h_swap_stage_pinned_[b] = nullptr; }
            }
            swap_stage_bytes_ = std::max<size_t>(need_stage, 16ULL * 1024 * 1024);
            for (int b = 0; b < 2; ++b) {
                d_swap_stage_[b] = alloc_gpu_buf<uint8_t>(swap_stage_bytes_, "swap_stage_gpu");
                check_cuda(cudaHostAlloc(&h_swap_stage_pinned_[b], swap_stage_bytes_, cudaHostAllocDefault), "swap_stage_host");
            }
        }
        if (static_cast<int>(kChunkBlks) > swap_blk_ids_cap_) {
            for (int b = 0; b < 2; ++b) free_gpu_buf(d_swap_blk_ids_[b]);
            swap_blk_ids_cap_ = static_cast<int>(kChunkBlks);
            for (int b = 0; b < 2; ++b) d_swap_blk_ids_[b] = alloc_gpu_buf<int32_t>(swap_blk_ids_cap_, "swap_blk_ids");
        }

        auto is_contiguous = [&](size_t off, int cn) -> bool {
            int32_t b0 = host_block_ids[off];
            for (int i = 1; i < cn; ++i) {
                if (host_block_ids[off + i] != b0 + i) return false;
            }
            return true;
        };

        bool in_flight[2] = {false, false};
        int ping = 0;
        auto transfer_pool = [&](void* d_pool, const void* h_pool, size_t blk_bytes) {
            const auto* hp = static_cast<const uint8_t*>(h_pool);
            for (size_t off = 0; off < n; off += kChunkBlks) {
                const int cn = static_cast<int>(std::min(kChunkBlks, n - off));
                if (in_flight[ping]) {
                    cudaEventSynchronize(swap_chunk_ev_[ping]);
                    in_flight[ping] = false;
                }
                if (is_contiguous(off, cn)) {
                    cudaMemcpyAsync(d_swap_stage_[ping], hp + static_cast<size_t>(host_block_ids[off]) * blk_bytes,
                                    static_cast<size_t>(cn) * blk_bytes, cudaMemcpyHostToDevice, swap_stream_);
                } else {
                    for (int i = 0; i < cn; ++i) {
                        std::memcpy(h_swap_stage_pinned_[ping] + static_cast<size_t>(i) * blk_bytes,
                                    hp + static_cast<size_t>(host_block_ids[off + i]) * blk_bytes, blk_bytes);
                    }
                    cudaMemcpyAsync(d_swap_stage_[ping], h_swap_stage_pinned_[ping],
                                    static_cast<size_t>(cn) * blk_bytes, cudaMemcpyHostToDevice, swap_stream_);
                }
                cudaMemcpyAsync(d_swap_blk_ids_[ping], gpu_block_ids.data() + off,
                                cn * sizeof(int32_t), cudaMemcpyHostToDevice, swap_stream_);
                launch_unpack_blocks_u4(reinterpret_cast<uint4*>(d_pool),
                                        reinterpret_cast<const uint4*>(d_swap_stage_[ping]),
                                        d_swap_blk_ids_[ping], cn, blk_bytes >> 4, swap_stream_);
                cudaEventRecord(swap_chunk_ev_[ping], swap_stream_);
                in_flight[ping] = true;
                ping ^= 1;
            }
        };

        if (kv_prec_ != KvPrecision::BF16) {
            const size_t k_blk = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H) ? blk_elems : (blk_elems / 2);
            const size_t v_blk = (kv_prec_ == KvPrecision::FP8_E4M3) ? blk_elems : (blk_elems / 2);
            const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
            const size_t sc_bytes = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * sc_mult * sizeof(float);
            for (int l = 0; l < num_attn_cache_layers_; ++l) {
                transfer_pool(d_k_caches_fp8_[l], h_swap_k_fp8_[l], k_blk);
                transfer_pool(d_v_caches_fp8_[l], h_swap_v_fp8_[l], v_blk);
                transfer_pool(d_k_scales_[l], h_swap_k_sc_[l], sc_bytes);
                transfer_pool(d_v_scales_[l], h_swap_v_sc_[l], sc_bytes);
            }
        } else {
            const size_t blk_bytes = blk_elems * sizeof(__nv_bfloat16);
            for (int l = 0; l < num_attn_cache_layers_; ++l) {
                transfer_pool(d_k_caches_[l], h_swap_k_[l], blk_bytes);
                transfer_pool(d_v_caches_[l], h_swap_v_[l], blk_bytes);
            }
        }
        cudaEventRecord(swap_ev_, swap_stream_);
        cudaStreamWaitEvent(stream_, swap_ev_, 0);
        cudaStreamSynchronize(swap_stream_);
        return;
    }

    if (kv_prec_ != KvPrecision::BF16) {
        const size_t k_blk = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H) ? blk_elems : (blk_elems / 2);
        const size_t v_blk = (kv_prec_ == KvPrecision::FP8_E4M3) ? blk_elems : (blk_elems / 2);
        const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
        const size_t sc_elems = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * sc_mult;
        const size_t sc_bytes = sc_elems * sizeof(float);
        for (int l = 0; l < num_attn_cache_layers_; ++l) {
            for (size_t i = 0; i < n; ++i) {
                cudaMemcpyAsync(d_k_caches_fp8_[l] + static_cast<size_t>(gpu_block_ids[i]) * k_blk,
                                h_swap_k_fp8_[l] + static_cast<size_t>(host_block_ids[i]) * k_blk,
                                k_blk, cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_v_caches_fp8_[l] + static_cast<size_t>(gpu_block_ids[i]) * v_blk,
                                h_swap_v_fp8_[l] + static_cast<size_t>(host_block_ids[i]) * v_blk,
                                v_blk, cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_k_scales_[l] + static_cast<size_t>(gpu_block_ids[i]) * sc_elems,
                                h_swap_k_sc_[l] + static_cast<size_t>(host_block_ids[i]) * sc_elems,
                                sc_bytes, cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_v_scales_[l] + static_cast<size_t>(gpu_block_ids[i]) * sc_elems,
                                h_swap_v_sc_[l] + static_cast<size_t>(host_block_ids[i]) * sc_elems,
                                sc_bytes, cudaMemcpyHostToDevice, stream_);
            }
        }
    } else {
        const size_t blk_bytes = blk_elems * sizeof(__nv_bfloat16);
        for (int l = 0; l < num_attn_cache_layers_; ++l) {
            for (size_t i = 0; i < n; ++i) {
                cudaMemcpyAsync(d_k_caches_[l] + static_cast<size_t>(gpu_block_ids[i]) * blk_elems,
                                h_swap_k_[l] + static_cast<size_t>(host_block_ids[i]) * blk_elems,
                                blk_bytes, cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(d_v_caches_[l] + static_cast<size_t>(gpu_block_ids[i]) * blk_elems,
                                h_swap_v_[l] + static_cast<size_t>(host_block_ids[i]) * blk_elems,
                                blk_bytes, cudaMemcpyHostToDevice, stream_);
            }
        }
    }
    cudaStreamSynchronize(stream_);
}

void CudaInferenceEngine::swap_out_gdp_state_to_host(uint64_t seq_id, int32_t src_slot, int num_loops) {
    if (src_slot < 0 || src_slot >= max_batch_) return;
    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t HV = static_cast<size_t>(cfg_.linear_num_value_heads);
    SwappedGdpState st;
    st.num_loops = std::clamp(num_loops, 1, max_loops_);
    st.ssm_fp16 = use_ssm_fp16_;
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.layer_types[i] != LayerType::LinearAttention) continue;
        bool is_rec = (i >= cfg_.n_input_layers && i < cfg_.n_input_layers + cfg_.n_recurrent_layers);
        int nc = is_rec ? st.num_loops : 1;
        for (int l = 0; l < nc; ++l) st.cslots.push_back(gdp_cache_map_[i][l]);
    }
    st.conv_data.resize(st.cslots.size());
    if (st.ssm_fp16) {
        st.ssm_data_fp16.resize(st.cslots.size());
        st.ssm_scale_data.resize(st.cslots.size());
    } else {
        st.ssm_data.resize(st.cslots.size());
    }
    for (size_t idx = 0; idx < st.cslots.size(); ++idx) {
        int cslot = st.cslots[idx];
        st.conv_data[idx].resize(conv_slot_elems);
        cudaMemcpyAsync(st.conv_data[idx].data(),
                        d_gdp_conv_[cslot] + static_cast<size_t>(src_slot) * conv_slot_elems,
                        conv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream_);
        if (st.ssm_fp16) {
            st.ssm_data_fp16[idx].resize(ssm_slot_elems);
            st.ssm_scale_data[idx].resize(HV);
            cudaMemcpyAsync(st.ssm_data_fp16[idx].data(),
                            d_gdp_ssm_fp16_[cslot] + static_cast<size_t>(src_slot) * ssm_slot_elems,
                            ssm_slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(st.ssm_scale_data[idx].data(),
                            d_gdp_ssm_scale_[cslot] + static_cast<size_t>(src_slot) * HV,
                            HV * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        } else {
            st.ssm_data[idx].resize(ssm_slot_elems);
            cudaMemcpyAsync(st.ssm_data[idx].data(),
                            d_gdp_ssm_[cslot] + static_cast<size_t>(src_slot) * ssm_slot_elems,
                            ssm_slot_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        }
    }
    cudaStreamSynchronize(stream_);
    swapped_gdp_states_[seq_id] = std::move(st);
}

void CudaInferenceEngine::swap_in_gdp_state_from_host(uint64_t seq_id, int32_t dst_slot, int num_loops) {
    (void)num_loops;
    auto it = swapped_gdp_states_.find(seq_id);
    if (it == swapped_gdp_states_.end() || dst_slot < 0 || dst_slot >= max_batch_) return;
    const size_t conv_slot_elems = static_cast<size_t>(cfg_.linear_conv_kernel_dim - 1) * cfg_.gdp_conv_dim();
    const size_t ssm_slot_elems = static_cast<size_t>(cfg_.linear_num_value_heads) *
                                  cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
    const size_t HV = static_cast<size_t>(cfg_.linear_num_value_heads);
    const auto& st = it->second;
    for (size_t idx = 0; idx < st.cslots.size(); ++idx) {
        int cslot = st.cslots[idx];
        cudaMemcpyAsync(d_gdp_conv_[cslot] + static_cast<size_t>(dst_slot) * conv_slot_elems,
                        st.conv_data[idx].data(),
                        conv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_);
        if (use_ssm_fp16_ && st.ssm_fp16) {
            cudaMemcpyAsync(d_gdp_ssm_fp16_[cslot] + static_cast<size_t>(dst_slot) * ssm_slot_elems,
                            st.ssm_data_fp16[idx].data(),
                            ssm_slot_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_gdp_ssm_scale_[cslot] + static_cast<size_t>(dst_slot) * HV,
                            st.ssm_scale_data[idx].data(),
                            HV * sizeof(float), cudaMemcpyHostToDevice, stream_);
        } else if (!use_ssm_fp16_ && !st.ssm_fp16) {
            cudaMemcpyAsync(d_gdp_ssm_[cslot] + static_cast<size_t>(dst_slot) * ssm_slot_elems,
                            st.ssm_data[idx].data(),
                            ssm_slot_elems * sizeof(float), cudaMemcpyHostToDevice, stream_);
        }
    }
    cudaStreamSynchronize(stream_);
    swapped_gdp_states_.erase(it);
}

void CudaInferenceEngine::discard_swapped_gdp_state(uint64_t seq_id) {
    swapped_gdp_states_.erase(seq_id);
}

std::vector<int32_t> CudaInferenceEngine::swap_out_kv_blocks_dma(const std::vector<int32_t>& gpu_block_ids) {
    auto host_ids = cache_mgr_.swap_out_blocks(gpu_block_ids);
    if (host_ids.size() != gpu_block_ids.size()) return {};
    copy_kv_blocks_gpu_to_host_dma(gpu_block_ids, host_ids);
    return host_ids;
}

std::vector<int32_t> CudaInferenceEngine::swap_in_kv_blocks_dma(const std::vector<int32_t>& host_block_ids) {
    auto gpu_ids = cache_mgr_.swap_in_blocks(host_block_ids);
    if (gpu_ids.size() != host_block_ids.size()) return {};
    copy_kv_blocks_host_to_gpu_dma(host_block_ids, gpu_ids);
    return gpu_ids;
}

CudaInferenceEngine::PrefixPrefillResult CudaInferenceEngine::prefill_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids,
    int slot,
    int num_loops,
    uint64_t adapter_ns,
    int prefill_chunk,
    uint32_t adapter_id) {
    auto t0 = std::chrono::steady_clock::now();
    PrefixPrefillResult res;
    const int plen = static_cast<int>(prompt_ids.size());
    if (plen <= 0) return res;

    // 1. Match longest 64-tok-aligned (KV + GDP) prefix strictly namespaced by (num_loops, adapter_ns)
    auto match = cache_mgr_.match_prefix(prompt_ids, num_loops, adapter_ns, /*min_tail_tokens=*/1);
    res.matched_tokens = match.matched_tokens;
    res.computed_tokens = plen - match.matched_tokens;
    res.kv_block_ids = match.kv_block_ids;

    if (match.matched_tokens > 0 && match.gdp_checkpoint_slot >= 0) {
        load_gdp_checkpoint(match.gdp_checkpoint_slot, slot, num_loops);
    } else {
        reset_slot_gdp_state(slot);
    }

    // 2. Allocate physical KV blocks for uncached suffix
    const int need_blocks = (plen + kKvBlockSize - 1) / kKvBlockSize;
    while (static_cast<int>(res.kv_block_ids.size()) < need_blocks) {
        int32_t bid = cache_mgr_.alloc_kv_block();
        if (bid < 0) throw std::runtime_error("prefill_with_prefix_cache: out of Paged KV blocks");
        res.kv_block_ids.push_back(bid);
    }
    set_seq_block_table(slot, res.kv_block_ids);

    // 3. Multi-Level 256K GDP Checkpoints (8K/16K/32K/64K/128K/192K + final aligned boundary)
    //    with strict Publish-After-Save ordering (zero race while GPU D2D copy is in flight!)
    auto ckpt_positions = Dory2HybridCacheManager::multi_level_checkpoint_positions(plen);
    // For short prompts (<8K), also save 512-tok aligned checkpoints so sub-8K shared prefixes hit too!
    if (plen <= 8192) {
        const int final_ckpt_pos = ((plen - 1) / kGdpCheckpointAlign) * kGdpCheckpointAlign;
        ckpt_positions.clear();
        for (int p = 512; p < final_ckpt_pos; p += 512) ckpt_positions.push_back(p);
        if (final_ckpt_pos >= kGdpCheckpointAlign) ckpt_positions.push_back(final_ckpt_pos);
    }
    size_t ck_idx = 0;
    while (ck_idx < ckpt_positions.size() && ckpt_positions[ck_idx] <= match.matched_tokens) ++ck_idx;

    int off = match.matched_tokens;
    std::vector<std::vector<float>> logits;
    while (off < plen) {
        int next_end = std::min(plen, off + prefill_chunk);
        if (ck_idx < ckpt_positions.size() && ckpt_positions[ck_idx] > off && ckpt_positions[ck_idx] < next_end) {
            next_end = ckpt_positions[ck_idx];
        }

        std::vector<int32_t> slice(prompt_ids.begin() + off, prompt_ids.begin() + next_end);
        std::vector<uint32_t> aids;
        if (adapter_id != 0) aids.push_back(adapter_id);
        LogitsMode lm = (next_end == plen) ? LogitsMode::Last : LogitsMode::None;
        logits = forward_batch({slice}, {num_loops}, {off}, {slot}, nullptr, aids, lm);
        off = next_end;

        if (ck_idx < ckpt_positions.size() && off == ckpt_positions[ck_idx]) {
            int32_t cid = cache_mgr_.reserve_gdp_checkpoint_slot();
            if (cid >= 0) {
                save_gdp_checkpoint(slot, cid, num_loops);
                cudaStreamSynchronize(stream_); // Publish ONLY AFTER GPU D2D save has completed!
                std::vector<int32_t> prefix_toks(prompt_ids.begin(), prompt_ids.begin() + off);
                cache_mgr_.publish_gdp_checkpoint(cid, prefix_toks, res.kv_block_ids, off, num_loops, adapter_ns);
            }
            ++ck_idx;
        }
    }
    cudaStreamSynchronize(stream_);
    res.last_logits = std::move(logits[0]);
    res.ttft_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
    return res;
}

void CudaInferenceEngine::rebuild_lora_ptr_tables() {
    for (auto* tbl : d_lora_A_tbl_) if (tbl) cudaFree(tbl);
    for (auto* tbl : d_lora_B_tbl_) if (tbl) cudaFree(tbl);
    d_lora_A_tbl_.clear();
    d_lora_B_tbl_.clear();
    free_gpu_buf(d_lora_ranks_);
    free_gpu_buf(d_lora_scales_);
    lora_max_rank_ = 0;
    lora_num_slots_ = 0;

    if (lora_adapters_.empty()) return;

    uint32_t max_id = 0;
    for (const auto& [id, ad] : lora_adapters_) {
        if (id > max_id) max_id = id;
        if (ad.rank > lora_max_rank_) lora_max_rank_ = ad.rank;
    }
    lora_num_slots_ = static_cast<int>(max_id) + 1;

    std::vector<int32_t> h_ranks(lora_num_slots_, 0);
    std::vector<float> h_scales(lora_num_slots_, 0.0f);
    for (const auto& [id, ad] : lora_adapters_) {
        h_ranks[id] = ad.rank;
        h_scales[id] = ad.scale;
    }
    d_lora_ranks_ = alloc_gpu_buf<int32_t>(lora_num_slots_, "lora_ranks");
    d_lora_scales_ = alloc_gpu_buf<float>(lora_num_slots_, "lora_scales");
    cudaMemcpyAsync(d_lora_ranks_, h_ranks.data(), h_ranks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_lora_scales_, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream_);

    const int total_slots = cfg_.num_hidden_layers * kLoraProjTypes;
    d_lora_A_tbl_.resize(total_slots, nullptr);
    d_lora_B_tbl_.resize(total_slots, nullptr);

    std::vector<__nv_bfloat16*> h_A(lora_num_slots_, nullptr);
    std::vector<__nv_bfloat16*> h_B(lora_num_slots_, nullptr);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        for (int p = 0; p < kLoraProjTypes; ++p) {
            std::fill(h_A.begin(), h_A.end(), nullptr);
            std::fill(h_B.begin(), h_B.end(), nullptr);
            for (const auto& [id, ad] : lora_adapters_) {
                if (l < static_cast<int>(ad.layers.size())) {
                    h_A[id] = ad.layers[l].d_A[p];
                    h_B[id] = ad.layers[l].d_B[p];
                }
            }
            int idx = l * kLoraProjTypes + p;
            d_lora_A_tbl_[idx] = alloc_gpu_buf<__nv_bfloat16*>(lora_num_slots_, "lora_A_tbl");
            d_lora_B_tbl_[idx] = alloc_gpu_buf<__nv_bfloat16*>(lora_num_slots_, "lora_B_tbl");
            cudaMemcpyAsync(d_lora_A_tbl_[idx], h_A.data(), h_A.size() * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(d_lora_B_tbl_[idx], h_B.data(), h_B.size() * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream_);
        }
    }
    cudaStreamSynchronize(stream_);
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

uint32_t CudaInferenceEngine::register_synthetic_lora_for_test(
    const std::string& name, int rank, float alpha, uint64_t seed) {
    if (rank <= 0 || rank > 128) throw std::runtime_error("LoRA rank must be in 1..128");
    unload_lora_adapter(name);

    std::string err;
    if (!lora_reg_.load_adapter(name, "synthetic", rank, alpha,
                                static_cast<uint32_t>(LoraTargetRole::AllLinear), &err)) {
        throw std::runtime_error("register_synthetic_lora_for_test: " + err);
    }
    uint32_t id = lora_reg_.adapter_id(name);
    LoraAdapterGpu ad;
    ad.id = id;
    ad.rank = rank;
    ad.scale = alpha / static_cast<float>(rank);
    ad.layers.resize(cfg_.num_hidden_layers);

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist_a(0.0f, 0.015f);
    std::normal_distribution<float> dist_b(0.0f, 0.008f);

    const int H = cfg_.hidden_size;
    const int in_proj_dim = cfg_.gdp_in_proj_dim();
    const int v_dim = cfg_.gdp_value_dim();
    const int q_size = cfg_.num_attention_heads * cfg_.head_dim;
    const int qkv_dim = q_size + 2 * cfg_.num_key_value_heads * cfg_.head_dim;
    const int I = cfg_.intermediate_size;

    auto make_pair = [&](int l, int proj, int N, int K) {
        std::vector<uint16_t> hA(static_cast<size_t>(rank) * K);
        std::vector<uint16_t> hB(static_cast<size_t>(rank) * N); // Transposed [R, N]
        for (auto& x : hA) x = f32_to_bf16_bits(dist_a(rng));
        for (auto& x : hB) x = f32_to_bf16_bits(dist_b(rng));
        ad.layers[l].d_A[proj] = alloc_gpu_buf<__nv_bfloat16>(hA.size(), "lora_A");
        ad.layers[l].d_B[proj] = alloc_gpu_buf<__nv_bfloat16>(hB.size(), "lora_B");
        cudaMemcpyAsync(ad.layers[l].d_A[proj], hA.data(), hA.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(ad.layers[l].d_B[proj], hB.data(), hB.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
    };

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (cfg_.layer_types[l] == LayerType::LinearAttention) {
            make_pair(l, 0, in_proj_dim, H);
            make_pair(l, 1, H, v_dim);
        } else if (cfg_.layer_types[l] == LayerType::FullAttention) {
            make_pair(l, 2, qkv_dim, H);
            make_pair(l, 3, H, q_size);
        } else {
            make_pair(l, 4, I, H);
            make_pair(l, 5, H, I);
        }
    }
    cudaStreamSynchronize(stream_);
    lora_adapters_[id] = std::move(ad);
    rebuild_lora_ptr_tables();
    return id;
}

uint32_t CudaInferenceEngine::load_lora_adapter_safetensors(
    const std::string& name, const std::string& dir_or_file, int rank, float alpha) {
    unload_lora_adapter(name);

    SafetensorsStore st;
    st.open(dir_or_file);

    const char* proj_names[kLoraProjTypes] = {
        "in_proj", "out_proj", "qkv_proj", "o_proj", "up_proj", "down_proj"
    };
    const char* prefixes[] = {
        "base_model.model.model.layers.",
        "model.layers.",
        "layers."
    };

    auto find_tensor = [&](int l, const char* pname, const char* ab) -> const TensorView* {
        for (const char* pfx : prefixes) {
            std::string key = std::string(pfx) + std::to_string(l) + ".mixer." + pname + "." + ab + ".weight";
            if (st.has(key)) return &st.get(key);
            std::string key2 = std::string(pfx) + std::to_string(l) + ".mixer." + pname + "." + ab + ".default.weight";
            if (st.has(key2)) return &st.get(key2);
        }
        return nullptr;
    };

    auto read_as_bf16 = [](const TensorView& tv) -> std::vector<uint16_t> {
        size_t n = tv.numel();
        std::vector<uint16_t> out(n);
        if (tv.dtype == TensorDType::BF16) {
            std::memcpy(out.data(), tv.data, n * sizeof(uint16_t));
        } else if (tv.dtype == TensorDType::F32) {
            const float* src = reinterpret_cast<const float*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_bits(src[i]);
        } else if (tv.dtype == TensorDType::F16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = src[i];
                uint32_t sign = (h & 0x8000u) << 16;
                uint32_t exp = (h >> 10) & 0x1Fu;
                uint32_t mant = h & 0x3FFu;
                float f = 0.0f;
                if (exp == 0) {
                    f = std::ldexp(static_cast<float>(mant), -24) * (sign ? -1.0f : 1.0f);
                } else if (exp == 31) {
                    uint32_t bits = sign | 0x7F800000u | (mant << 13);
                    std::memcpy(&f, &bits, 4);
                } else {
                    uint32_t bits = sign | ((exp + 112) << 23) | (mant << 13);
                    std::memcpy(&f, &bits, 4);
                }
                out[i] = f32_to_bf16_bits(f);
            }
        } else {
            throw std::runtime_error("Unsupported LoRA tensor dtype");
        }
        return out;
    };

    int detected_rank = rank;
    if (detected_rank <= 0) {
        for (int l = 0; l < cfg_.num_hidden_layers && detected_rank <= 0; ++l) {
            for (int p = 0; p < kLoraProjTypes; ++p) {
                if (const auto* tv = find_tensor(l, proj_names[p], "lora_A")) {
                    if (tv->shape.size() == 2) { detected_rank = static_cast<int>(tv->shape[0]); break; }
                }
            }
        }
    }
    if (detected_rank <= 0 || detected_rank > 128) {
        throw std::runtime_error("load_lora_adapter_safetensors: could not detect valid rank in 1..128");
    }

    std::string err;
    if (!lora_reg_.load_adapter(name, dir_or_file, detected_rank, alpha,
                                static_cast<uint32_t>(LoraTargetRole::AllLinear), &err)) {
        throw std::runtime_error("load_lora_adapter_safetensors: " + err);
    }
    uint32_t id = lora_reg_.adapter_id(name);
    LoraAdapterGpu ad;
    ad.id = id;
    ad.rank = detected_rank;
    ad.scale = alpha / static_cast<float>(detected_rank);
    ad.layers.resize(cfg_.num_hidden_layers);

    int loaded_pairs = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        for (int p = 0; p < kLoraProjTypes; ++p) {
            const auto* tvA = find_tensor(l, proj_names[p], "lora_A");
            const auto* tvB = find_tensor(l, proj_names[p], "lora_B");
            if (!tvA || !tvB || tvA->shape.size() != 2 || tvB->shape.size() != 2) continue;
            auto hA = read_as_bf16(*tvA); // [R, K]
            auto rawB = read_as_bf16(*tvB); // [N, R] in PEFT -> transpose to [R, N]
            const size_t N = static_cast<size_t>(tvB->shape[0]);
            const size_t R = static_cast<size_t>(tvB->shape[1]);
            std::vector<uint16_t> hB(R * N);
            for (size_t n = 0; n < N; ++n) {
                for (size_t r = 0; r < R; ++r) {
                    hB[r * N + n] = rawB[n * R + r];
                }
            }
            ad.layers[l].d_A[p] = alloc_gpu_buf<__nv_bfloat16>(hA.size(), "lora_A");
            ad.layers[l].d_B[p] = alloc_gpu_buf<__nv_bfloat16>(hB.size(), "lora_B");
            cudaMemcpyAsync(ad.layers[l].d_A[p], hA.data(), hA.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(ad.layers[l].d_B[p], hB.data(), hB.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
            ++loaded_pairs;
        }
    }
    if (loaded_pairs == 0) {
        lora_reg_.unload_adapter(name);
        throw std::runtime_error("load_lora_adapter_safetensors: no matching Dory2 LoRA tensors found in " + dir_or_file);
    }
    cudaStreamSynchronize(stream_);
    lora_adapters_[id] = std::move(ad);
    rebuild_lora_ptr_tables();
    return id;
}

bool CudaInferenceEngine::unload_lora_adapter(const std::string& name) {
    uint32_t id = lora_reg_.adapter_id(name);
    if (id == 0) return false;
    lora_reg_.unload_adapter(name);
    auto it = lora_adapters_.find(id);
    if (it != lora_adapters_.end()) {
        for (auto& l : it->second.layers) {
            for (int p = 0; p < kLoraProjTypes; ++p) {
                if (l.d_A[p]) { cudaFree(l.d_A[p]); l.d_A[p] = nullptr; }
                if (l.d_B[p]) { cudaFree(l.d_B[p]); l.d_B[p] = nullptr; }
            }
        }
        lora_adapters_.erase(it);
    }
    rebuild_lora_ptr_tables();
    return true;
}

void CudaInferenceEngine::copy_kv_blocks_gpu_d2d(
    const std::vector<int32_t>& src_blocks,
    const std::vector<int32_t>& dst_blocks,
    int num_loops) {
    const size_t n = std::min(src_blocks.size(), dst_blocks.size());
    if (n == 0) return;
    const int lim_k = std::clamp(num_loops, 1, max_loops_);
    const size_t kv_size = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = cfg_.n_input_layers + cfg_.n_recurrent_layers;

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (cfg_.layer_types[l] != LayerType::FullAttention) continue;
        const bool is_rec = (l >= rec_begin && l < rec_end);
        const int nc = (is_rec && kv_mode_ == RecurrentKvCacheMode::PerLoop) ? lim_k : 1;
        for (int c = 0; c < nc; ++c) {
            const int ci = attn_cache_map_[l][c];
            for (size_t i = 0; i < n; ++i) {
                const size_t sb = static_cast<size_t>(src_blocks[i]);
                const size_t db = static_cast<size_t>(dst_blocks[i]);
                if (sb == db) continue;
                if (kv_prec_ != KvPrecision::BF16) {
                    const size_t full_kv = static_cast<size_t>(kKvBlockSize) * kv_size;
                    const size_t k_blk = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H) ? full_kv : (full_kv / 2);
                    const size_t v_blk = (kv_prec_ == KvPrecision::FP8_E4M3) ? full_kv : (full_kv / 2);
                    const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
                    const size_t blk_sc = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * sc_mult;
                    cudaMemcpyAsync(d_k_caches_fp8_[ci] + db * k_blk, d_k_caches_fp8_[ci] + sb * k_blk,
                                    k_blk, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_v_caches_fp8_[ci] + db * v_blk, d_v_caches_fp8_[ci] + sb * v_blk,
                                    v_blk, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_k_scales_[ci] + db * blk_sc, d_k_scales_[ci] + sb * blk_sc,
                                    blk_sc * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_v_scales_[ci] + db * blk_sc, d_v_scales_[ci] + sb * blk_sc,
                                    blk_sc * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                } else {
                    const size_t blk_kv = static_cast<size_t>(kKvBlockSize) * kv_size;
                    cudaMemcpyAsync(d_k_caches_[ci] + db * blk_kv, d_k_caches_[ci] + sb * blk_kv,
                                    blk_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_v_caches_[ci] + db * blk_kv, d_v_caches_[ci] + sb * blk_kv,
                                    blk_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                }
            }
        }
    }
}

void CudaInferenceEngine::clone_split_k_states(int slot, int pre_k, int tgt_k, int prefix_len) {
    pre_k = std::clamp(pre_k, 1, max_loops_);
    tgt_k = std::clamp(tgt_k, 1, max_loops_);
    if (pre_k >= tgt_k) return;

    const size_t conv_bytes = static_cast<size_t>(cfg_.gdp_conv_dim()) *
                              (cfg_.linear_conv_kernel_dim - 1) * sizeof(__nv_bfloat16);
    const size_t ssm_bytes = static_cast<size_t>(cfg_.linear_num_value_heads) *
                             cfg_.linear_value_head_dim * cfg_.linear_key_head_dim * sizeof(float);
    const int rec_begin = cfg_.n_input_layers;
    const int rec_end = cfg_.n_input_layers + cfg_.n_recurrent_layers;
    for (int l = rec_begin; l < rec_end; ++l) {
        if (cfg_.layer_types[l] == LayerType::LinearAttention) {
            const int src_c = gdp_cache_map_[l][pre_k - 1];
            const size_t conv_off = static_cast<size_t>(slot) * cfg_.gdp_conv_dim() * (cfg_.linear_conv_kernel_dim - 1);
            const size_t ssm_off = static_cast<size_t>(slot) * cfg_.linear_num_value_heads *
                                   cfg_.linear_value_head_dim * cfg_.linear_key_head_dim;
            const size_t HV = static_cast<size_t>(cfg_.linear_num_value_heads);
            for (int c = pre_k; c < tgt_k; ++c) {
                const int dst_c = gdp_cache_map_[l][c];
                if (dst_c == src_c) continue;
                cudaMemcpyAsync(d_gdp_conv_[dst_c] + conv_off, d_gdp_conv_[src_c] + conv_off,
                                conv_bytes, cudaMemcpyDeviceToDevice, stream_);
                if (use_ssm_fp16_) {
                    cudaMemcpyAsync(d_gdp_ssm_fp16_[dst_c] + ssm_off, d_gdp_ssm_fp16_[src_c] + ssm_off,
                                    ssm_bytes / 2, cudaMemcpyDeviceToDevice, stream_);
                    cudaMemcpyAsync(d_gdp_ssm_scale_[dst_c] + static_cast<size_t>(slot) * HV,
                                    d_gdp_ssm_scale_[src_c] + static_cast<size_t>(slot) * HV,
                                    HV * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                } else {
                    cudaMemcpyAsync(d_gdp_ssm_[dst_c] + ssm_off, d_gdp_ssm_[src_c] + ssm_off,
                                    ssm_bytes, cudaMemcpyDeviceToDevice, stream_);
                }
            }
        }
    }
    if (kv_mode_ == RecurrentKvCacheMode::PerLoop && prefix_len > 0) {
        const int used_blks = (prefix_len + kKvBlockSize - 1) / kKvBlockSize;
        std::vector<int32_t> h_bt(used_blks);
        cudaMemcpyAsync(h_bt.data(),
                        d_block_tables_ + static_cast<size_t>(slot) * max_blocks_per_seq_,
                        static_cast<size_t>(used_blks) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        const size_t kv_size = static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim;
        for (int l = rec_begin; l < rec_end; ++l) {
            if (cfg_.layer_types[l] != LayerType::FullAttention) continue;
            const int src_c = attn_cache_map_[l][pre_k - 1];
            for (int c = pre_k; c < tgt_k; ++c) {
                const int dst_c = attn_cache_map_[l][c];
                if (dst_c == src_c) continue;
                for (int b = 0; b < used_blks; ++b) {
                    const size_t blk = static_cast<size_t>(h_bt[b]);
                    if (kv_prec_ != KvPrecision::BF16) {
                        const size_t full_kv = static_cast<size_t>(kKvBlockSize) * kv_size;
                        const size_t k_blk = (kv_prec_ == KvPrecision::FP8_E4M3 || kv_prec_ == KvPrecision::K8_V4H) ? full_kv : (full_kv / 2);
                        const size_t v_blk = (kv_prec_ == KvPrecision::FP8_E4M3) ? full_kv : (full_kv / 2);
                        const size_t sc_mult = (kv_prec_ == KvPrecision::NVFP4) ? 2ULL : 1ULL;
                        const size_t blk_sc = static_cast<size_t>(kKvBlockSize) * cfg_.num_key_value_heads * sc_mult;
                        cudaMemcpyAsync(d_k_caches_fp8_[dst_c] + blk * k_blk, d_k_caches_fp8_[src_c] + blk * k_blk,
                                        k_blk, cudaMemcpyDeviceToDevice, stream_);
                        cudaMemcpyAsync(d_v_caches_fp8_[dst_c] + blk * v_blk, d_v_caches_fp8_[src_c] + blk * v_blk,
                                        v_blk, cudaMemcpyDeviceToDevice, stream_);
                        cudaMemcpyAsync(d_k_scales_[dst_c] + blk * blk_sc, d_k_scales_[src_c] + blk * blk_sc,
                                        blk_sc * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                        cudaMemcpyAsync(d_v_scales_[dst_c] + blk * blk_sc, d_v_scales_[src_c] + blk * blk_sc,
                                        blk_sc * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
                    } else {
                        const size_t blk_kv = static_cast<size_t>(kKvBlockSize) * kv_size;
                        cudaMemcpyAsync(d_k_caches_[dst_c] + blk * blk_kv, d_k_caches_[src_c] + blk * blk_kv,
                                        blk_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                        cudaMemcpyAsync(d_v_caches_[dst_c] + blk * blk_kv, d_v_caches_[src_c] + blk * blk_kv,
                                        blk_kv * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
                    }
                }
            }
        }
    }
}

CudaInferenceEngine::SplitKPrefillResult CudaInferenceEngine::prefill_split_k(
    const std::vector<int32_t>& prompt_ids,
    int slot,
    int target_loops,
    int prefill_loops,
    int tail_tokens,
    int prefill_chunk,
    uint32_t adapter_id) {
    SplitKPrefillResult res;
    if (prompt_ids.empty()) return res;
    const int tgt_k = std::clamp(target_loops, 1, max_loops_);
    const int pre_k = (prefill_loops <= 0) ? tgt_k : std::clamp(prefill_loops, 1, tgt_k);
    const int N_tok = static_cast<int>(prompt_ids.size());
    const int chunk = std::clamp(prefill_chunk, 1, max_tokens_);
    const std::vector<uint32_t> ad_vec = (adapter_id > 0) ? std::vector<uint32_t>{adapter_id} : std::vector<uint32_t>{};

    reset_slot_gdp_state(slot);

    auto t0 = std::chrono::steady_clock::now();
    auto run_range = [&](int begin_pos, int end_pos, int loops, bool want_final_logits) -> std::vector<float> {
        std::vector<float> last;
        int next_log = (end_pos - begin_pos >= 32768) ? (begin_pos + 16384) : (end_pos + 1);
        for (int pos = begin_pos; pos < end_pos; pos += chunk) {
            int len = std::min(chunk, end_pos - pos);
            bool is_final = want_final_logits && (pos + len >= end_pos);
            std::vector<int32_t> slice(prompt_ids.begin() + pos, prompt_ids.begin() + pos + len);
            auto out = forward_batch({slice}, {loops}, {pos}, {slot}, nullptr, ad_vec,
                                     is_final ? LogitsMode::Last : LogitsMode::None);
            if (is_final && !out.empty()) last = std::move(out[0]);
            if (pos + len >= next_log && pos + len < end_pos) {
                cudaStreamSynchronize(stream_);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "    [prefill K=%d] %d/%d (%.0f%%) elapsed=%.1fs\n",
                             loops, pos + len, N_tok, 100.0 * (pos + len) / N_tok, el);
                std::fflush(stderr);
                next_log += 16384;
            }
        }
        return last;
    };

    if (pre_k >= tgt_k) {
        res.prefix_tokens = N_tok;
        res.tail_tokens = 0;
        res.last_logits = run_range(0, N_tok, tgt_k, /*want_final_logits=*/true);
    } else {
        const int tail = std::clamp(tail_tokens, 0, std::max(0, N_tok - 1));
        const int prefix_len = N_tok - tail;
        res.prefix_tokens = prefix_len;
        res.tail_tokens = tail;

        res.last_logits = run_range(0, prefix_len, pre_k, /*want_final_logits=*/(tail == 0));
        clone_split_k_states(slot, pre_k, tgt_k, prefix_len);
        if (tail > 0) {
            res.last_logits = run_range(prefix_len, N_tok, tgt_k, /*want_final_logits=*/true);
        }
    }
    cudaStreamSynchronize(stream_);
    res.ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

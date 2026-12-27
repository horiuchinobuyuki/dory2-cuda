#pragma once

#if D2C_USE_CUDA

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "d2c/config.hpp"
#include "d2c/kv_cache.hpp"
#include "d2c/lora.hpp"
#include "d2c/safetensors.hpp"
#include "d2c/weights_cuda.cuh"

namespace d2c::cuda {

struct DebugCapture {
    bool enabled = false;
    bool capture_relu2_sparsity = false; // per-layer [total, exact==0, x^2<0.01, x^2<0.05]
    std::unordered_map<std::string, std::vector<float>> tensors;
    std::unordered_map<int, std::array<uint64_t, 4>> relu2_stats;
};

// Pure C++20/CUDA BF16 inference engine for NVIDIA-Nemotron-Labs-Dory2.0-4B.
// Supports dynamic K=1..4 (solo and mixed batches) and both per_loop and last_loop KV modes.
class CudaInferenceEngine {
public:
    CudaInferenceEngine() = default;
    ~CudaInferenceEngine();

    CudaInferenceEngine(const CudaInferenceEngine&) = delete;
    CudaInferenceEngine& operator=(const CudaInferenceEngine&) = delete;

    void init(const std::string& model_dir,
              RecurrentKvCacheMode kv_mode,
              int max_batch = 8,
              int max_ctx = 4096,
              int max_tokens_per_step = 4096,
              int max_loops = 4,
              bool sm75_fp16_gemm = false,
              WeightPrecision weight_prec = WeightPrecision::BF16,
              KvPrecision kv_prec = KvPrecision::BF16,
              int kv_blocks_override = 0);

    // Reset all Attention KV caches and GDP recurrent/conv1d states to zero
    void reset_states();

    // Enable/disable CUDA Graph capture for pure decode steps (max_seq_tokens == 1)
    void set_cuda_graphs(bool enabled) { use_cuda_graphs_ = enabled; }
    bool cuda_graphs_enabled() const { return use_cuda_graphs_; }

    // Enable/disable W8A8 INT8 Tensor Core Prefill (130 TOPS on SM75 T4)
    void set_int8_prefill(bool enabled) { use_int8_prefill_ = enabled; }
    bool int8_prefill_enabled() const { return use_int8_prefill_; }

    // Experimental opt-in Selective W4A4 INT4 TC MLP Prefill (--w4a4-prefill mlp)
    void set_w4a4_mlp_prefill(bool enabled) { use_w4a4_mlp_prefill_ = enabled; }
    bool w4a4_mlp_prefill_enabled() const { return use_w4a4_mlp_prefill_; }

    // Enable/disable Marlin on-the-fly dequant WMMA (M=4..32) for A/B benchmarking
    void set_marlin_wmma(bool enabled) { use_marlin_wmma_ = enabled; free_graphs(); }
    bool marlin_wmma_enabled() const { return use_marlin_wmma_; }

    // Enable/disable pre-packed K,Q L2-norm GDP Prefill for A/B benchmarking
    void set_gdp_prepack(bool enabled) { use_gdp_prepack_ = enabled; }
    bool gdp_prepack_enabled() const { return use_gdp_prepack_; }

    // Enable/disable 2-Phase Fused Register-H Chunked WY Tensor-Core GDP Prefill & --ssm-fp16
    void set_use_wy_gdp(bool enabled) { use_wy_gdp_ = enabled; }
    bool use_wy_gdp() const { return use_wy_gdp_; }
    void set_ssm_fp16(bool enabled);
    bool ssm_fp16() const { return use_ssm_fp16_; }

    // Opt-In NoPE Exact-Bound (k_min, k_max) Block-Sparse Attention (FP8-KV, 0 = dense default)
    void set_kv_top_blocks(int top_blocks);
    int kv_top_blocks() const { return kv_top_blocks_; }
    void rebuild_all_kv_bboxes(int slot, int seq_len);

    // Enable/disable Mixed-K descending active-row compaction for A/B benchmarking
    void set_active_k_compaction(bool enabled) { use_active_k_compaction_ = enabled; free_graphs(); }
    bool active_k_compaction_enabled() const { return use_active_k_compaction_; }

    // Enable/disable 100% lossless ReLU^2 sparse column-major mlp_down_proj for A/B benchmarking
    void set_sparse_mlp(bool enabled) { use_sparse_mlp_ = enabled; free_graphs(); }
    bool sparse_mlp_enabled() const { return use_sparse_mlp_; }
    void set_sparse_mlp_max_m(int max_m) { sparse_mlp_max_m_ = std::max(0, std::min(max_m, 32)); free_graphs(); }

    // Sink(64) + Recent Window KV for ultra-fast lossless 256K K=1 draft (0 = full KV; Verify is ALWAYS full KV!)
    void set_draft_kv_window(int window_tokens) { draft_kv_window_ = std::max(0, window_tokens); free_graphs(); }
    int draft_kv_window() const { return draft_kv_window_; }

    // Zero-VRAM Matryoshka 4-bit Draft & Top-N Draft lm_head Shortlist (100% lossless via full 5-bit/131K Verify!)
    void set_draft_matryoshka_4bit(bool enabled) { draft_matryoshka_4bit_ = enabled; free_graphs(); }
    bool draft_matryoshka_4bit() const { return draft_matryoshka_4bit_; }
    void set_draft_lm_head_vocab(int vocab_n) { draft_lm_head_vocab_ = std::max(0, vocab_n); free_graphs(); }
    int draft_lm_head_vocab() const { return draft_lm_head_vocab_; }

    // Offload 768 MiB embed_tokens to pinned host RAM (+65K FP8 KV slots, <0.01ms decode latency!)
    void offload_embed_to_cpu();

    // Reconfigure kv_mode without reloading weights from disk!
    void set_kv_mode(RecurrentKvCacheMode kv_mode);

    // Logits & stateless tail-layer control for chunked prefill
    enum class LogitsMode {
        Last = 0, // Compute logits for last token of each sequence (compact stateless tail layers to B rows)
        None = 1, // Intermediate prefill chunk: skip stateless tail layers (L50 out_proj, L51 MLP), lm_head & D2H sync!
    };

    // Execute one forward step over a batch of sequences (each seq has its own token slice, loop_count, past_len, slot).
    // Optional seq_adapter_ids: per-sequence LoRA adapter ID (0 = base model). Empty = zero LoRA overhead!
    std::vector<std::vector<float>> forward_batch(
        const std::vector<std::vector<int32_t>>& seq_tokens,
        const std::vector<int>& seq_loop_counts,
        const std::vector<int>& seq_past_lens,
        const std::vector<int>& seq_slots,
        DebugCapture* dbg = nullptr,
        const std::vector<uint32_t>& seq_adapter_ids = {},
        LogitsMode logits_mode = LogitsMode::Last);

    // Prefill / Mixed-Batch forward with direct GPU-side argmax or Top-K/Top-P sampling
    // (eliminates 512 KiB/seq BF16->FP32 conversion + PCIe D2H + 131K CPU scan from TTFT!).
    std::vector<int32_t> forward_batch_sample(
        const std::vector<std::vector<int32_t>>& seq_tokens,
        const std::vector<int>& seq_loop_counts,
        const std::vector<int>& seq_past_lens,
        const std::vector<int>& seq_slots,
        const std::vector<float>& temps,
        const std::vector<float>& top_ps,
        const std::vector<int32_t>& top_ks,
        const std::vector<uint64_t>& seeds,
        const std::vector<uint32_t>& seq_adapter_ids = {});

    // Stage B6 Multi-LoRA GPU Adapter Pool (supports mixed-LoRA batches with zero cross-request contamination!)
    uint32_t register_synthetic_lora_for_test(const std::string& name, int rank, float alpha, uint64_t seed);
    uint32_t load_lora_adapter_safetensors(const std::string& name, const std::string& dir_or_file, int rank, float alpha);
    bool unload_lora_adapter(const std::string& name);
    MultiLoraRegistry& lora_registry() { return lora_reg_; }

    // Pure-decode fast path (1 token per seq): runs CUDA Graph including GPU-side BF16 argmax
    // and copies only 4*B bytes D2H (eliminates 512KB*B logits conversion + PCIe D2H!).
    std::vector<int32_t> forward_decode_greedy(
        const std::vector<int32_t>& token_ids,
        const std::vector<int>& seq_loop_counts,
        const std::vector<int>& seq_past_lens,
        const std::vector<int>& seq_slots);

    // GPU 64-Bin Histogram + Top-K / Top-P Decode Sampler (Zero 512KB*B PCIe logits D2H!)
    std::vector<int32_t> forward_decode_sample(
        const std::vector<int32_t>& token_ids,
        const std::vector<int>& seq_loop_counts,
        const std::vector<int>& seq_past_lens,
        const std::vector<int>& seq_slots,
        const std::vector<float>& temps,
        const std::vector<float>& top_ps,
        const std::vector<int32_t>& top_ks,
        const std::vector<uint64_t>& seeds,
        const std::vector<uint32_t>& seq_adapter_ids = {});

    // Self-Speculative Decoding (loop_draft):
    //   Runs S draft steps at draft_loops (default K=1) + 1 parallel verify pass of (S+1) tokens at target_loops,
    //   with bit-exact FP32 GDP + Conv1d snapshot rollback so greedy output is 100% identical to target_loops!
    struct LoopDraftStepResult {
        std::vector<int32_t> emitted_tokens; // 1 .. (num_spec + 1) verified tokens (all match target_loops!)
        int num_drafted = 0;
        int num_accepted = 0;                // 0 .. num_spec
    };

    void enable_loop_draft(int max_spec_tokens = 4, int max_spec_batch = 1);

    LoopDraftStepResult forward_loop_draft_greedy(
        int32_t last_token,
        int pos,
        int slot,
        int target_loops,
        int draft_loops = 1,
        int num_spec_tokens = 3);

    // Zero-draft-cost speculative verification of externally proposed draft tokens (e.g. Prompt-Lookup 3-gram).
    // Works for ALL target_loops = 1..4 (including K=1!) with 100% bit-exact lossless greedy parity & O(1) GDP rollback!
    LoopDraftStepResult forward_verify_draft_greedy(
        int32_t last_token,
        int pos,
        int slot,
        int target_loops,
        const std::vector<int32_t>& draft_tokens);

    // Batched Self-Speculative Decoding (B = 1..4 sequences sharing draft_loops & num_spec_tokens)
    std::vector<LoopDraftStepResult> forward_loop_draft_batch_greedy(
        const std::vector<int32_t>& last_tokens,
        const std::vector<int>& positions,
        const std::vector<int>& slots,
        const std::vector<int>& target_loops,
        int draft_loops = 1,
        int num_spec_tokens = 3);

    // Paged Hybrid KV Cache + 64-tok GDP Checkpoints + Radix Prefix Cache + L2 Pinned Host Swap
    struct PrefixPrefillResult {
        std::vector<float> last_logits;
        int matched_tokens = 0;
        int computed_tokens = 0;
        double ttft_ms = 0.0;
        std::vector<int32_t> kv_block_ids;
    };

    void enable_paged_prefix_and_swap(int num_gdp_checkpoints = 16, int num_host_swap_blocks = 512);
    void set_seq_block_table(int slot, const std::vector<int32_t>& block_ids);
    void save_gdp_checkpoint(int src_slot, int ckpt_slot, int num_loops);
    void load_gdp_checkpoint(int ckpt_slot, int dst_slot, int num_loops);
    void reset_slot_gdp_state(int slot);

    // L2 Pinned Host-RAM DMA Swap for preempted KV blocks (returns host block IDs / new GPU block IDs)
    std::vector<int32_t> swap_out_kv_blocks_dma(const std::vector<int32_t>& gpu_block_ids);
    std::vector<int32_t> swap_in_kv_blocks_dma(const std::vector<int32_t>& host_block_ids);

    // Coalesced GPU<->Host DMA copies (dedicated copy stream + pack) + Host GDP/Conv1d swap
    void copy_kv_blocks_gpu_to_host_dma(const std::vector<int32_t>& gpu_block_ids,
                                        const std::vector<int32_t>& host_block_ids,
                                        bool use_coalesced = true);
    void copy_kv_blocks_host_to_gpu_dma(const std::vector<int32_t>& host_block_ids,
                                        const std::vector<int32_t>& gpu_block_ids,
                                        bool use_coalesced = true);
    void swap_out_gdp_state_to_host(uint64_t seq_id, int32_t src_slot, int num_loops);
    void swap_in_gdp_state_from_host(uint64_t seq_id, int32_t dst_slot, int num_loops);
    void discard_swapped_gdp_state(uint64_t seq_id);

    // Full Radix Prefix Cache-aware chunked prefill for one sequence:
    // Matches longest 64-tok-aligned (KV + GDP) prefix for (num_loops, adapter_ns), skips recomputation,
    // saves new 64-tok-aligned GDP checkpoint, and registers prefix blocks into Dory2HybridCacheManager!
    PrefixPrefillResult prefill_with_prefix_cache(
        const std::vector<int32_t>& prompt_ids,
        int slot,
        int num_loops,
        uint64_t adapter_ns,
        int prefill_chunk = 512,
        uint32_t adapter_id = 0);

    // Asymmetric Prefill/Decode K & Split-K Prefill (--prefill-loops, --prefill-tail-tokens)
    // Runs prompt[0 .. N - tail - 1] at prefill_loops (K=1 or K=2), clones recurrent states to loops
    // [prefill_loops .. target_loops - 1], and runs prompt[N - tail .. N - 1] at full target_loops!
    struct SplitKPrefillResult {
        std::vector<float> last_logits;
        int prefix_tokens = 0;
        int tail_tokens = 0;
        double ttft_ms = 0.0;
    };

    // Clone recurrent GDP (and PerLoop KV) states from loop (pre_k - 1) -> [pre_k .. tgt_k - 1]
    // so multi-slice HTTP chunked prefill supports Split-K cleanly across arbitrarily long prompts.
    void clone_split_k_states(int slot, int pre_k, int tgt_k, int prefix_len);

    // Device-to-device KV block copy for Copy-On-Write safety when Split-K mutates PerLoop prefix blocks.
    void copy_kv_blocks_gpu_d2d(const std::vector<int32_t>& src_blocks,
                                const std::vector<int32_t>& dst_blocks,
                                int num_loops);

    SplitKPrefillResult prefill_split_k(
        const std::vector<int32_t>& prompt_ids,
        int slot,
        int target_loops,
        int prefill_loops,
        int tail_tokens = 256,
        int prefill_chunk = 512,
        uint32_t adapter_id = 0);

    Dory2HybridCacheManager& cache_manager() { return cache_mgr_; }

    // Accessors for parity verification
    const Dory2Config& config() const { return cfg_; }
    const ModelWeightsGpu& weights() const { return weights_; }
    std::vector<float> download_bf16_as_f32(const __nv_bfloat16* d_ptr, size_t numel) const;
    std::vector<float> download_f32(const float* d_ptr, size_t numel) const;

    void free_all();

private:
    void gemm_bf16(const __nv_bfloat16* A,   // [M, K] row-major
                   const __nv_bfloat16* B,   // [N, K] row-major (or [K, N] when b_col_major=true)
                   __nv_bfloat16* C,         // [M, ldc] row-major
                   int M, int N, int K,
                   float beta = 0.0f,
                   int ldc = 0,
                   bool b_col_major = false);

    void gemm_linear(const __nv_bfloat16* A,
                     const Bf16LinearWeight& W,
                     __nv_bfloat16* C,
                     int M,
                     float beta = 0.0f,
                     bool input_pre_rotated_f16 = false,
                     bool fused_input_relu2 = false,
                     bool allow_w4a4 = false);

    // Shared Blackwell SM120a MXFP8 (VEC32_UE8M0) direct-to-C cublasLtMatmul helper
    bool run_sm120_mxfp8_direct(
        const uint8_t* w_q,
        const uint8_t* w_sc_swiz,
        const uint8_t* x_q,
        const uint8_t* x_sc_swiz,
        __nv_bfloat16* C,
        int M_pad, int N, int K, int ldc, float beta);

    void stage_cpu_embeddings(const int32_t* h_tokens, int T);

    void alloc_caches();
    void free_caches();
    void free_graphs();
    void run_decode_or_prefill_graph_body(
        int B, int T, int max_k, int max_seq_tokens, int max_kv_len, int total_chunks,
        bool greedy_argmax, bool verify_snap, bool has_lora, DebugCapture* dbg,
        LogitsMode logits_mode = LogitsMode::Last,
        const int32_t* h_seq_starts = nullptr,
        bool* out_tail_compacted = nullptr,
        const int* loop_active_B = nullptr,
        const int* loop_active_T = nullptr,
        const int* loop_active_max_seq = nullptr);
    void run_layer(int layer_idx,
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
                   bool state_update_only = false,
                   bool use_last_loop_stash = false);
    void free_loop_draft_bufs();
    void free_paged_aux_bufs();
    void free_lora_gpu_bufs();
    void rebuild_lora_ptr_tables();

    Dory2Config cfg_;
    RecurrentKvCacheMode kv_mode_ = RecurrentKvCacheMode::PerLoop;
    WeightPrecision weight_prec_ = WeightPrecision::BF16;
    KvPrecision kv_prec_ = KvPrecision::BF16;
    int max_batch_ = 0;
    int max_ctx_ = 0;
    int max_tokens_ = 0;
    int max_loops_ = 4;
    int last_stateful_layer_ = -1;

    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t cublas_lt_ = nullptr;
    void* d_cublas_ws_ = nullptr;
    size_t cublas_ws_bytes_ = 8ULL * 1024 * 1024;
    bool use_fp32_gemm_fallback_ = false; // True only on pre-Ampere GPUs (e.g. Colab T4 SM75)
    bool use_fp16_gemm_fallback_ = false; // Optional SM75 Tensor Core FP16 GEMM (FP32 accum)
    bool use_fp8_tc_gemm_ = false;        // True on Ada SM89 / Hopper SM90 / Blackwell SM120a
    float* d_gemm_a_f32_ = nullptr;
    float* d_gemm_b_f32_ = nullptr;
    float* d_gemm_c_f32_ = nullptr;
    size_t gemm_a_f32_cap_ = 0;
    size_t gemm_b_f32_cap_ = 0;
    size_t gemm_c_f32_cap_ = 0;
    uint16_t* d_gemm_a_f16_ = nullptr;
    uint16_t* d_gemm_b_dequant_ = nullptr; // Pre-allocated [14720 * 3072] for SM75/SM80 FP8 M>=5 dequant
    uint16_t* d_gemm_c_f16_ = nullptr;
    size_t gemm_a_f16_cap_ = 0;
    size_t gemm_b_dequant_cap_ = 0;
    size_t gemm_c_f16_cap_ = 0;
    uint8_t* d_gemm_a_fp8_ = nullptr;
    size_t gemm_a_fp8_cap_ = 0;
    float* d_gemm_a_scale_ = nullptr;
    float* d_one_f32_ = nullptr;
    __nv_bfloat16* d_x_rot_ = nullptr; // Hadamard-128 rotated activation scratch [max_tokens_, intermediate_size]
    size_t x_rot_cap_ = 0;

    // W8A8 INT8 & Opt-in W4A4 Prefill scratch buffers
    bool use_int8_prefill_ = false;
    bool use_w4a4_mlp_prefill_ = false;
    bool use_marlin_wmma_ = true;
    bool use_gdp_prepack_ = false;
    bool use_active_k_compaction_ = true; // Default false on SM75 (8-tok SMEM prefetch beats extra DRAM pass); toggleable via set_gdp_prepack()
    // 100% lossless ReLU^2 sparse column-major mlp_down_proj (86-91% exact zeros!)
    bool use_sparse_mlp_ = true;
    int sparse_mlp_max_m_ = 32;
    // Matryoshka 4-bit Draft, Top-N Draft lm_head Shortlist, and CPU embed_tokens offload
    bool draft_matryoshka_4bit_ = false;
    bool active_draft_matryoshka_ = false;
    int draft_lm_head_vocab_ = 0;
    int active_draft_lm_vocab_ = 0;
    uint16_t* h_embed_stage_pinned_ = nullptr;
    size_t embed_stage_cap_ = 0;
    int32_t* d_sparse_active_k_ = nullptr; // [32, intermediate_size]
    float* d_sparse_active_v_ = nullptr;   // [32, intermediate_size]
    int32_t* d_sparse_nnz_ = nullptr;      // [32]
    int8_t* d_i8_a_ = nullptr;
    float* d_i8_a_scales_ = nullptr;
    int8_t* d_i8_b_ = nullptr;
    float* d_i8_b_scales_ = nullptr;
    int32_t* d_i32_c_ = nullptr;
    size_t i8_a_cap_ = 0;
    size_t i8_a_scales_cap_ = 0;
    size_t i8_b_cap_ = 0;
    size_t i8_b_scales_cap_ = 0;
    size_t i32_c_cap_ = 0;
    float* d_gdp_packed_kq_ = nullptr;
    size_t gdp_packed_kq_cap_ = 0;
    float* d_marlin_split_k_ = nullptr;
    size_t marlin_split_k_cap_ = 0;

    // Cached Ada/Hopper/Blackwell (SM89+) FP8 cublasLtMatmul plans (zero Create/Destroy/Heuristic per GEMM!)
    struct Fp8LtPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t la = nullptr;
        cublasLtMatrixLayout_t lb = nullptr;
        cublasLtMatrixLayout_t lc = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool has_algo = false;
    };
    std::unordered_map<uint64_t, Fp8LtPlan> fp8_lt_plans_;
    // .5: Cached row-major [N, K] transpose of column-major FP8 mlp_down_proj on >=24 GiB GPUs
    // (eliminates 5.6% k_transpose_2d<uint8_t> overhead during SM89/SM120a FP8 TC Prefill!)
    std::unordered_map<const uint8_t*, uint8_t*> fp8_col_t_cache_;

    // Blackwell SM120a Native Block-Scaled FP4 (VEC16_UE4M3) & MXFP8 (VEC32_UE8M0) cublasLtMatmul Prefill
    bool use_sm120_fp4_tc_ = false;
    struct Sm120LtPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t la = nullptr;
        cublasLtMatrixLayout_t lb = nullptr;
        cublasLtMatrixLayout_t lc = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    std::unordered_map<uint64_t, Sm120LtPlan> sm120_lt_plans_;
    std::unordered_map<const uint8_t*, uint8_t*> sm120_swiz_scales_;
    struct Sm120Mxfp8CachedWeight {
        uint8_t* d_q = nullptr;
        uint8_t* d_sc = nullptr;
    };
    std::unordered_map<const __nv_bfloat16*, Sm120Mxfp8CachedWeight> sm120_adapter_mxfp8_;
    uint8_t* d_sm120_x_q_ = nullptr;
    size_t sm120_x_q_cap_ = 0;
    uint8_t* d_sm120_x_sc_ = nullptr;
    size_t sm120_x_sc_cap_ = 0;
    uint8_t* d_sm120_w_sc_ = nullptr;
    size_t sm120_w_sc_cap_ = 0;
    __nv_bfloat16* d_sm120_y_pad_ = nullptr;
    size_t sm120_y_pad_cap_ = 0;

    ModelWeightsGpu weights_;

    // Map (layer_idx, copy_idx) -> dense cache slot index
    int num_attn_cache_layers_ = 0;
    int num_gdp_state_layers_ = 0;
    std::vector<std::vector<int>> attn_cache_map_; // [52][max_loops]
    std::vector<std::vector<int>> gdp_cache_map_;  // [52][max_loops]

    // Per-layer Paged Attention KV caches:
    //   BF16 mode: d_k_caches_ / d_v_caches_ [num_kv_blocks_, num_kv_heads=8, 32, head_dim=128] BF16 (Head-First!)
    //   FP8 mode:  d_k_caches_fp8_ / d_v_caches_fp8_ [num_kv_blocks_, num_kv_heads=8, 32, head_dim=128] uint8_t
    //              + d_k_scales_ / d_v_scales_ [num_kv_blocks_, num_kv_heads=8, 32] FP32 (contiguous 128B/head-block!)
    int max_blocks_per_seq_ = 0;
    int num_kv_blocks_ = 0;
    int kv_blocks_override_ = 0;
    std::vector<__nv_bfloat16*> d_k_caches_;
    std::vector<__nv_bfloat16*> d_v_caches_;
    std::vector<uint8_t*> d_k_caches_fp8_;
    std::vector<uint8_t*> d_v_caches_fp8_;
    std::vector<float*> d_k_scales_;
    std::vector<float*> d_v_scales_;
    int32_t* d_block_tables_ = nullptr; // [max_batch_, max_blocks_per_seq_]

    // Radix Prefix Cache + GPU GDP Checkpoint Pool + L2 Pinned Host Swap Pool
    Dory2HybridCacheManager cache_mgr_;
    int num_gdp_checkpoints_ = 0;
    int num_host_swap_blocks_ = 0;
    std::vector<__nv_bfloat16*> d_gdp_ckpt_conv_; // [num_gdp_state_layers][num_gdp_checkpoints, 3, conv_dim]
    std::vector<float*> d_gdp_ckpt_ssm_;          // [num_gdp_state_layers][num_gdp_checkpoints, HV, 64, 32] (or FP16 packed when use_ssm_fp16_)
    std::vector<float*> d_gdp_ckpt_ssm_scale_;    // [num_gdp_state_layers][num_gdp_checkpoints, HV] (when use_ssm_fp16_)
    std::vector<__nv_bfloat16*> h_swap_k_;        // [num_attn_cache_layers][num_host_swap_blocks, 32, kv_size] pinned
    std::vector<__nv_bfloat16*> h_swap_v_;        // [num_attn_cache_layers][num_host_swap_blocks, 32, kv_size] pinned
    std::vector<uint8_t*> h_swap_k_fp8_;
    std::vector<uint8_t*> h_swap_v_fp8_;
    std::vector<float*> h_swap_k_sc_;
    std::vector<float*> h_swap_v_sc_;

    // Multi-LoRA GPU Weights & SGMV Pointer Tables
    static constexpr int kLoraProjTypes = 6; // 0:gdp_in, 1:gdp_out, 2:attn_qkv, 3:attn_o, 4:mlp_up, 5:mlp_down
    struct LoraLayerGpu {
        __nv_bfloat16* d_A[kLoraProjTypes] = {}; // [R, K] BF16
        __nv_bfloat16* d_B[kLoraProjTypes] = {}; // [R, N] BF16 (transposed for coalesced expand)
    };
    struct LoraAdapterGpu {
        uint32_t id = 0;
        int rank = 0;
        float scale = 0.0f;
        std::vector<LoraLayerGpu> layers; // [52]
    };
    MultiLoraRegistry lora_reg_;
    std::unordered_map<uint32_t, LoraAdapterGpu> lora_adapters_;
    int lora_max_rank_ = 0;
    int lora_num_slots_ = 0; // max adapter_id + 1
    int32_t* d_lora_ranks_ = nullptr;
    float* d_lora_scales_ = nullptr;
    uint32_t* d_token_adapter_ids_ = nullptr; // [max_tokens_]
    float* d_lora_mid_ = nullptr;             // [max_tokens_ * 128]
    // Per-(layer, proj) device pointer tables: d_lora_A_tbl_[layer * 6 + proj][lora_num_slots_]
    std::vector<__nv_bfloat16**> d_lora_A_tbl_;
    std::vector<__nv_bfloat16**> d_lora_B_tbl_;

    // Per-layer GDP states:
    //   conv: [max_batch, conv_dim, 3] BF16
    //   ssm:  [max_batch, HV, K=64, V=32] FP32 (or FP16 + per-head FP32 scale when use_ssm_fp16_=true)
    bool use_ssm_fp16_ = false;
    bool use_wy_gdp_ = false;
    std::vector<__nv_bfloat16*> d_gdp_conv_;
    std::vector<float*> d_gdp_ssm_;
    std::vector<uint16_t*> d_gdp_ssm_fp16_;
    std::vector<float*> d_gdp_ssm_scale_;

    // Recurrent Attention last_loop stash buffers: one per recurrent attention layer [max_tokens, 2*kv_size]
    std::unordered_map<int, __nv_bfloat16*> d_last_loop_stash_;

    // Activation scratch buffers (mutually exclusive layer scratch aliased onto 2 shared VRAM arenas!)
    __nv_bfloat16* d_layer_arena_a_ = nullptr; // Shared by d_mlp_mid_ / d_gdp_proj_ / d_qkv_
    __nv_bfloat16* d_layer_arena_b_ = nullptr; // Shared by d_gdp_core_ / d_attn_out_
    __nv_bfloat16* d_hidden_ = nullptr;     // [max_tokens, H]
    __nv_bfloat16* d_input_h_ = nullptr;    // [max_tokens, H]
    __nv_bfloat16* d_state_ = nullptr;      // [max_tokens, H]
    __nv_bfloat16* d_loop_in_ = nullptr;    // [max_tokens, H]
    __nv_bfloat16* d_normed_ = nullptr;     // [max_tokens, H]
    __nv_bfloat16* d_mixer_out_ = nullptr;  // [max_tokens, H]
    __nv_bfloat16* d_adapter_ = nullptr;    // [max_tokens, R]
    __nv_bfloat16* d_su_logits_ = nullptr;  // [max_tokens, H]
    __nv_bfloat16* d_mlp_mid_ = nullptr;    // alias -> d_layer_arena_a_
    __nv_bfloat16* d_gdp_proj_ = nullptr;   // alias -> d_layer_arena_a_
    __nv_bfloat16* d_gdp_conv_out_ = nullptr; // [max_tokens, 11264]
    __nv_bfloat16* d_gdp_core_ = nullptr;   // alias -> d_layer_arena_b_
    __nv_bfloat16* d_gdp_normed_ = nullptr; // [max_tokens, 3072]
    __nv_bfloat16* d_qkv_ = nullptr;        // alias -> d_layer_arena_a_
    __nv_bfloat16* d_attn_out_ = nullptr;   // alias -> d_layer_arena_b_
    float* d_attn_split_out_ = nullptr;     // [max_batch, num_q_heads, kMaxAttnSplits, head_dim]
    float* d_attn_split_lse_ = nullptr;     // [max_batch, num_q_heads, kMaxAttnSplits]
    __nv_bfloat16* d_last_hidden_ = nullptr; // [max_batch, H]
    __nv_bfloat16* d_logits_bf16_ = nullptr; // [max_batch, vocab_size]
    float* d_logits_f32_ = nullptr;          // [max_batch, vocab_size]
    int32_t* d_argmax_ids_ = nullptr;        // [max_batch]

    // + #18: Contiguous device StepMeta slab + 8-slot event-fenced Pinned Host ring (100% race-free for 256K multi-chunk!)
    static constexpr int kStepMetaSlots = 8;
    int32_t* d_step_meta_ = nullptr;
    size_t step_meta_ints_ = 0;
    size_t meta_off_seq_ = 0;
    size_t meta_off_pos_ = 0;
    size_t meta_off_loops_ = 0;
    size_t meta_off_starts_ = 0;
    size_t meta_off_slots_ = 0;
    size_t meta_off_cond_ = 0;
    int32_t* h_step_meta_pinned_[kStepMetaSlots] = {};
    cudaEvent_t step_meta_ev_[kStepMetaSlots] = {};
    bool step_meta_in_flight_[kStepMetaSlots] = {};
    int step_meta_ping_ = 0;
    int32_t* acquire_step_meta_buf(int& out_slot);
    void upload_step_meta_buf(int slot_idx);
    int32_t* h_argmax_pinned_ = nullptr;
    int32_t* d_token_ids_ = nullptr;        // alias -> d_step_meta_ + 0
    int32_t* d_token_seq_idx_ = nullptr;    // alias -> d_step_meta_ + meta_off_seq_
    int32_t* d_token_pos_ = nullptr;        // alias -> d_step_meta_ + meta_off_pos_
    int32_t* d_token_loops_ = nullptr;      // alias -> d_step_meta_ + meta_off_loops_
    int32_t* d_cond_rows_ = nullptr;        // alias -> d_step_meta_ + meta_off_cond_
    int32_t* d_seq_starts_ = nullptr;       // alias -> d_step_meta_ + meta_off_starts_
    int32_t* d_seq_slots_ = nullptr;        // alias -> d_step_meta_ + meta_off_slots_

    // Fused Register-H Chunked WY GDP Prefill workspace (HK=8 compact!)
    int max_chunks_ = 0;
    int32_t* d_chunk_tok0_ = nullptr;
    int32_t* d_chunk_len_ = nullptr;
    int32_t* d_seq_chunk_starts_ = nullptr;
    uint16_t* d_gdp_wy_W_ = nullptr;
    float* d_gdp_wy_U_ = nullptr;
    uint16_t* d_gdp_wy_K_norm_ = nullptr;
    uint16_t* d_gdp_wy_Q_norm_ = nullptr;
    float* d_gdp_wy_A_raw_ = nullptr;
    float* d_gdp_wy_M_raw_ = nullptr;
    float* d_gdp_wy_G_ = nullptr;
    uint16_t* d_gdp_wy_H_ = nullptr;

    // Decode CUDA Graph cache keyed by (verify_snap, greedy, kv_mode, B/T, max_k, split_bucket)
    bool use_cuda_graphs_ = true;
    std::unordered_map<uint64_t, cudaGraphExec_t> decode_graphs_;

    // loop_draft (single + batched) snapshot buffers (lazily allocated via enable_loop_draft)
    int max_spec_tokens_ = 0;
    int max_spec_batch_ = 1;
    int total_snap_slots_ = 0;
    int active_snap_stride_ = 0;
    std::vector<int> k1_gdp_cache_slots_;              // 23 GDP cache slots touched by K=1 draft
    std::vector<__nv_bfloat16*> d_draft_bak_conv_;     // [num_gdp_state_layers][max_spec_batch * 3 * conv_dim]
    std::vector<float*> d_draft_bak_ssm_;              // [num_gdp_state_layers][max_spec_batch * HV * 64 * 32]
    std::vector<__nv_bfloat16*> d_verify_snap_conv_;   // [num_gdp_state_layers][total_snap_slots * 3 * conv_dim]
    std::vector<float*> d_verify_snap_ssm_;            // [num_gdp_state_layers][total_snap_slots * HV * 64 * 32]
    // Single-launch batched D2D copy pointer tables (8-slot ring -> zero async H2D race!) + 256K draft window
    int draft_kv_window_ = 4096;                       // 0 = disabled; active only during loop_draft draft steps when pos > window+128
    int active_draft_kv_window_ = 0;                   // Transient per-call window passed to launch_nope_attention_*
    static constexpr int kCopyPtrSlots = 8;
    void** d_copy_ptrs_[kCopyPtrSlots] = {};           // Each holds [512 dsts, 512 srcs]
    void** h_copy_ptrs_pinned_[kCopyPtrSlots] = {};
    int copy_ptrs_ping_ = 0;

    // Host-swapped GDP/Conv1d states keyed by seq_id (0 GPU VRAM while preempted!)
    struct SwappedGdpState {
        int num_loops = 0;
        bool ssm_fp16 = false;
        std::vector<int> cslots;
        std::vector<std::vector<uint16_t>> conv_data;
        std::vector<std::vector<float>> ssm_data;
        std::vector<std::vector<uint16_t>> ssm_data_fp16;
        std::vector<std::vector<float>> ssm_scale_data;
    };
    std::unordered_map<uint64_t, SwappedGdpState> swapped_gdp_states_;

    // GPU Sampler device param buffers (4*B bytes D2H, zero logits PCIe traffic!)
    float* d_samp_temps_ = nullptr;
    float* d_samp_top_ps_ = nullptr;
    int32_t* d_samp_top_ks_ = nullptr;
    uint64_t* d_samp_seeds_ = nullptr;

    // Dedicated Swap Copy Stream + Event + Double-Buffered Coalesced Staging Slab
    cudaStream_t swap_stream_ = nullptr;
    cudaEvent_t swap_ev_ = nullptr;
    cudaEvent_t swap_chunk_ev_[2] = {nullptr, nullptr};
    uint8_t* d_swap_stage_[2] = {nullptr, nullptr};
    uint8_t* h_swap_stage_pinned_[2] = {nullptr, nullptr};
    size_t swap_stage_bytes_ = 0;
    int32_t* d_swap_blk_ids_[2] = {nullptr, nullptr};
    int swap_blk_ids_cap_ = 0;

    // Opt-In NoPE Exact-Bound (k_min, k_max) Block-Sparse Attention (FP8-KV)
    int kv_top_blocks_ = 0;
    std::vector<uint16_t*> d_k_bbox_; // [num_attn_cache_layers][num_kv_blocks, num_kv_heads, 2, 128] FP16
    float* d_sparse_blk_scores_ = nullptr;
    size_t sparse_blk_scores_cap_ = 0;
    int32_t* d_sparse_blk_indices_ = nullptr;
    size_t sparse_blk_indices_cap_ = 0;
    int32_t* d_touched_blks_ = nullptr;
    int32_t* d_touched_lens_ = nullptr;
    int touched_cap_ = 0;
    int num_touched_blks_ = 0;
    std::vector<int32_t> h_block_tables_; // Mirror of d_block_tables_ for O(1) touched-block lookup
    void stage_touched_kv_blocks(const std::vector<int>& slots, const std::vector<int>& past_lens,
                                 const std::vector<int>& seq_lens);
};

} // namespace d2c::cuda

#endif // D2C_USE_CUDA

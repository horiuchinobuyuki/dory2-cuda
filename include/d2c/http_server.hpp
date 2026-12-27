#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "d2c/config.hpp"
#include "d2c/kv_cache.hpp"
#include "d2c/lora.hpp"
#include "d2c/prompt_lookup.hpp"
#include "d2c/scheduler.hpp"
#include "d2c/tokenizer.hpp"

#if D2C_USE_CUDA
#include "d2c/engine_cuda.cuh"
#endif

namespace d2c {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_dir;
    std::string model_id = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16";
    std::unordered_map<std::string, std::string> adapters;
    bool mock_mode = false;
    RecurrentKvCacheMode kv_mode = RecurrentKvCacheMode::LastLoop;
    WeightPrecision weight_prec = WeightPrecision::Q5H;
    KvPrecision kv_prec = KvPrecision::FP8_E4M3;
    int max_batch = 8;
    int max_ctx = 16384;
    int max_loops = 4;
    bool sm75_fp16 = true;
    bool default_loop_draft = false;
    bool adaptive_draft = false; // dynamic D in [2..7]
    int default_spec_tokens = 3;
    int prefill_loops = 0;       // 0 = match decode K; 1..4 = Asymmetric / Split-K Prefill
    int prefill_tail_tokens = 0; // Tail tokens evaluated at full decode K (e.g. 256)
    int prefill_chunk = 0;       // 0 = auto (4096 on SM80+ >=20GiB, 2048 on T4); >0 = explicit max_step_tokens
    bool enable_prefix_cache = true;          // Radix Prefix Cache (--no-prefix-cache disables)
    bool enable_cross_k_prefix_cache = false; // Opt-in (--cross-k-prefix-cache): approximate cross-K reuse in LastLoop mode
    bool enable_host_swap = true; // Goal 3: L2 Pinned Host Swap on preemption
    int host_swap_blocks = 256;
    int kv_blocks_override = 0;   // 0 = auto (max_batch * blocks_per_seq); >0 for tight KV budget tests
    bool offload_embed = false;   // offload 768 MiB BF16 embed_tokens to CPU pinned RAM
    bool draft_matryoshka = false; // 4-bit Matryoshka draft in loop_draft (100% lossless!)
    int draft_lm_vocab = 0;       // Top-N Draft lm_head shortlist (0 = full 131K, e.g. 16384/32768)
    bool ssm_fp16 = false;        // FP16 + per-head FP32 scale ssm_state (halves SSM DRAM/VRAM!)
    bool use_wy_gdp = false;      // 2-Phase Fused Register-H Chunked WY TC GDP Prefill
    int kv_top_blocks = 0;        // Opt-In NoPE Exact-Bound Block-Sparse Attention (0 = dense default)
    bool enable_prompt_lookup = false; // Zero-GPU-cost O(1) 3-gram Prompt-Lookup speculative decode (K=1..4 lossless!)
};

// Pure C++20 POSIX HTTP/1.1 + SSE server with True Continuous Batching (Dory2Scheduler + worker thread),
// supporting mixed K=1..4, mixed Multi-LoRA, Radix Prefix Cache, Split-K Prefill, and Adaptive loop_draft.
class HttpServer {
public:
    explicit HttpServer(ServerConfig cfg);
    ~HttpServer();

    void init();
    // Blocking accept loop (returns 0 on SIGINT/SIGTERM or stop()).
    int run();
    void stop();

    // Direct programmatic submission helper (useful for in-process C++ E2E tests!)
    bool register_mock_adapter(const std::string& name, int rank) {
        return cfg_.mock_mode && mock_lora_reg_.load_adapter(name, "mock", rank, 2.f * rank,
            static_cast<uint32_t>(LoraTargetRole::AllLinear), nullptr);
    }
    std::string generate(const std::string& prompt, int loops, int tokens);
    int bound_port() const { return bound_port_.load(); }
    uint64_t max_batch_observed() const { return max_batch_observed_.load(); }
    uint64_t continuous_batch_steps() const { return cb_steps_total_.load(); }
    uint64_t swap_out_blocks_total() const { return swap_out_blocks_total_.load(); }
    uint64_t swap_in_blocks_total() const { return swap_in_blocks_total_.load(); }
    uint64_t preemptions_total() const { return preemptions_total_.load(); }
    uint64_t batched_spec_steps_total() const { return batched_spec_steps_total_.load(); }
    uint64_t mixed_pf_dec_steps_total() const { return mixed_pf_dec_steps_total_.load(); }
    uint64_t gpu_sampled_tokens_total() const { return gpu_sampled_tokens_total_.load(); }

    // Helper exposed for unit tests: split `<think>...</think>` into (reasoning, content)
    static void split_thinking_output(const std::string& raw,
                                      std::string& reasoning_out,
                                      std::string& content_out,
                                      bool started_in_think = false);

private:
    struct HttpRequest {
        std::string method;
        std::string path;
        std::string query;
        std::vector<std::pair<std::string, std::string>> headers;
        std::string body;

        std::string header(const std::string& lower_name) const;
    };

    struct ActiveHttpRequest {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int32_t> pending_tokens;
        bool finished = false;
        bool cancelled = false;
        std::string finish_reason = "length";
        int matched_tokens = 0;
        double ttft_ms = 0.0;
        bool first_tok_recorded = false;
        int spec_drafted = 0;
        int spec_accepted = 0;
        std::chrono::steady_clock::time_point submit_time;
        std::mt19937_64 rng{42};
        AdaptiveDraftController draft_ctrl{4, 2, 7, 0.30};
        PromptLookupIndex lookup_index;
        bool lookup_ready = false;
        // Mock-mode scripted token stream (exercises true multi-request batching on CPU!)
        std::vector<int32_t> mock_script;
        size_t mock_pos = 0;
    };

    void engine_worker_loop();
    void handle_client(int client_fd);
    bool read_http_request(int fd, HttpRequest& req);
    void send_json(int fd, int status, const std::string& status_text, const std::string& json_body);
    void send_text(int fd, int status, const std::string& status_text, const std::string& content_type, const std::string& body);
    void send_sse_headers(int fd);
    bool send_sse_event(int fd, const std::string& data_payload);
    bool send_all(int fd, const char* data, size_t len);

    void handle_health_live(int fd);
    void handle_health_ready(int fd);
    void handle_metrics(int fd);
    void handle_models(int fd);
    void handle_inference(int fd, const HttpRequest& req, bool is_chat, std::string* output = nullptr);

    ServerConfig cfg_;
    Dory2Config model_cfg_;
    Tokenizer tok_;
    Dory2HybridCacheManager mock_cache_mgr_; // Used only in --mock mode
    MultiLoraRegistry mock_lora_reg_;        // Used only in --mock mode
    Dory2Scheduler scheduler_;
#if D2C_USE_CUDA
    cuda::CudaInferenceEngine engine_;
#endif

    int listen_fd_ = -1;
    std::atomic<int> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> draining_{false};
    std::atomic<bool> worker_running_{false};
    std::thread worker_thread_;
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;
    std::unordered_map<uint64_t, std::shared_ptr<ActiveHttpRequest>> active_reqs_;
    std::mutex infer_mu_; // Held per scheduler step

    std::atomic<uint64_t> req_total_{0};
    std::atomic<uint64_t> gen_tokens_total_{0};
    std::atomic<uint64_t> prefix_hits_total_{0};
    std::atomic<uint64_t> active_batch_size_{0};
    std::atomic<uint64_t> max_batch_observed_{0};
    std::atomic<uint64_t> cb_steps_total_{0};
    std::atomic<uint64_t> swap_out_blocks_total_{0};
    std::atomic<uint64_t> swap_in_blocks_total_{0};
    std::atomic<uint64_t> preemptions_total_{0};
    std::atomic<uint64_t> batched_spec_steps_total_{0};
    std::atomic<uint64_t> mixed_pf_dec_steps_total_{0};
    std::atomic<uint64_t> gpu_sampled_tokens_total_{0};
    std::atomic<uint64_t> prompt_lookup_drafted_total_{0};
    std::atomic<uint64_t> prompt_lookup_accepted_total_{0};
};

} // namespace d2c

#include "d2c/http_server.hpp"
#include "d2c/json.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

namespace d2c {

namespace {

std::atomic<HttpServer*> g_active_server{nullptr};

void handle_signal(int) {
    if (auto* srv = g_active_server.load()) {
        srv->stop();
    }
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

int64_t unix_now_sec() {
    return static_cast<int64_t>(std::time(nullptr));
}

#if D2C_USE_CUDA
int32_t sample_logits_f32(const std::vector<float>& logits, float temperature, float top_p, std::mt19937_64& rng) {
    if (logits.empty()) return 0;
    if (temperature <= 0.0f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    const size_t V = logits.size();
    float max_l = *std::max_element(logits.begin(), logits.end());
    const size_t kTopCand = std::min<size_t>(512, V);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + kTopCand, idx.end(),
                     [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(kTopCand);
    std::sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    std::vector<float> probs(kTopCand);
    double sum = 0.0;
    const float inv_t = 1.0f / temperature;
    for (size_t i = 0; i < kTopCand; ++i) {
        float p = std::exp((logits[idx[i]] - max_l) * inv_t);
        probs[i] = p;
        sum += p;
    }
    double cum = 0.0;
    size_t keep = kTopCand;
    for (size_t i = 0; i < kTopCand; ++i) {
        probs[i] = static_cast<float>(probs[i] / sum);
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    double r = std::uniform_real_distribution<double>(0.0, cum)(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[keep - 1];
}
#endif

void atomic_update_max(std::atomic<uint64_t>& target, uint64_t val) {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

} // namespace

std::string HttpServer::HttpRequest::header(const std::string& lower_name) const {
    for (const auto& [k, v] : headers) {
        if (k == lower_name) return v;
    }
    return "";
}

void HttpServer::split_thinking_output(const std::string& raw,
                                       std::string& reasoning_out,
                                       std::string& content_out,
                                       bool started_in_think) {
    reasoning_out.clear();
    content_out.clear();
    const std::string open_tag = "<think>";
    const std::string close_tag = "</think>";
    size_t close_pos = raw.find(close_tag);
    if (close_pos != std::string::npos) {
        size_t start = 0;
        size_t open_pos = raw.find(open_tag);
        if (open_pos != std::string::npos && open_pos < close_pos) {
            start = open_pos + open_tag.size();
        }
        reasoning_out = raw.substr(start, close_pos - start);
        size_t after = close_pos + close_tag.size();
        while (after < raw.size() && (raw[after] == '\n' || raw[after] == '\r')) ++after;
        content_out = raw.substr(after);
    } else {
        size_t open_pos = raw.find(open_tag);
        if (open_pos == 0) {
            reasoning_out = raw.substr(open_tag.size());
        } else if (started_in_think) {
            reasoning_out = raw;
        } else {
            content_out = raw;
        }
    }
}

HttpServer::HttpServer(ServerConfig cfg) : cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::init() {
    if (cfg_.host != "127.0.0.1") throw std::runtime_error("Local use only: host must be 127.0.0.1");
    int step_tokens = std::min(cfg_.max_ctx, 2048);
    int interactive_chunk = 512;
#if D2C_USE_CUDA
    if (!cfg_.mock_mode) {
        int dev = 0, cc_major = 7;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            if (cc_major >= 8 && prop.totalGlobalMem >= (20ULL << 30)) {
                // Optimal prefill chunk size on Ampere/Ada/Hopper/Blackwell >=20 GiB GPUs.
                // Live RTX PRO 6000 Blackwell A/B confirmed 4096 beats 2048 across BF16, Q5H, and NVFP4!
                step_tokens = std::min(cfg_.max_ctx, 4096);
                interactive_chunk = 1024;
            }
        }
    }
#endif
    if (cfg_.prefill_chunk > 0) {
        step_tokens = std::clamp(cfg_.prefill_chunk, 128, std::max(128, cfg_.max_ctx));
        interactive_chunk = std::min(interactive_chunk, step_tokens);
    }

    SchedulerConfig scfg;
    scfg.max_active_seqs = std::max(1, cfg_.max_batch);
    scfg.max_step_tokens = step_tokens;
    scfg.interactive_prefill_chunk = interactive_chunk;
    scfg.max_ctx = cfg_.max_ctx;
    scfg.max_loops = cfg_.max_loops;
    scfg.enable_prefix_cache = cfg_.enable_prefix_cache;
    scfg.enable_cross_k_prefix_cache = cfg_.enable_cross_k_prefix_cache;
    scfg.enable_host_swap = cfg_.enable_host_swap;
    scfg.enable_loop_draft = cfg_.default_loop_draft || cfg_.adaptive_draft;
    scfg.loop_draft_loops = 1;
    scfg.num_speculative_tokens = std::clamp(cfg_.default_spec_tokens, 1, 7);

    if (cfg_.mock_mode) {
        model_cfg_ = Dory2Config::official_4b_default();
        tok_.load_mock_byte_tokenizer();
        mock_lora_reg_.init(model_cfg_, 2ULL * 1024 * 1024 * 1024);
        int blocks = (cfg_.kv_blocks_override > 0)
                         ? cfg_.kv_blocks_override
                         : std::max(64, cfg_.max_batch * ((cfg_.max_ctx + kKvBlockSize - 1) / kKvBlockSize));
        mock_cache_mgr_.init(model_cfg_, cfg_.kv_prec, cfg_.kv_mode, cfg_.max_loops, blocks, cfg_.max_batch,
                             16, std::max(16, cfg_.host_swap_blocks));
        scheduler_.init(scfg, &mock_cache_mgr_, &mock_lora_reg_);
        if (cfg_.model_id.empty()) cfg_.model_id = "dory2-4b-mock";
        std::fprintf(stderr, "[d2c-server] Initialized in CPU --mock Continuous Batching mode (max_batch=%d kv_blocks=%d host_swap=%d model_id=%s)\n",
                     cfg_.max_batch, blocks, cfg_.enable_host_swap ? 1 : 0, cfg_.model_id.c_str());
    } else {
#if D2C_USE_CUDA
        if (cfg_.model_dir.empty()) {
            throw std::runtime_error("HttpServer::init: --model <model_dir> is required unless --mock is set");
        }
        tok_.load_hf_json(cfg_.model_dir + "/tokenizer.json");
        engine_.init(cfg_.model_dir, cfg_.kv_mode, cfg_.max_batch, cfg_.max_ctx,
                     /*max_tokens_per_step=*/step_tokens, cfg_.max_loops, cfg_.sm75_fp16,
                     cfg_.weight_prec, cfg_.kv_prec, cfg_.kv_blocks_override);
        engine_.enable_paged_prefix_and_swap(/*num_gdp_checkpoints=*/16, /*num_host_swap_blocks=*/std::max(16, cfg_.host_swap_blocks));
        if (cfg_.offload_embed) {
            engine_.offload_embed_to_cpu();
        }
        if (cfg_.draft_matryoshka) {
            engine_.set_draft_matryoshka_4bit(true);
        }
        if (cfg_.draft_lm_vocab > 0) {
            engine_.set_draft_lm_head_vocab(cfg_.draft_lm_vocab);
        }
        if (cfg_.ssm_fp16) {
            engine_.set_ssm_fp16(true);
        }
        if (cfg_.use_wy_gdp) {
            engine_.set_use_wy_gdp(true);
        }
        if (cfg_.kv_top_blocks > 0) {
            engine_.set_kv_top_blocks(cfg_.kv_top_blocks);
        }
        if (cfg_.default_loop_draft || cfg_.adaptive_draft || cfg_.enable_prompt_lookup) {
            engine_.enable_loop_draft(std::max(cfg_.default_spec_tokens, 7), std::min(cfg_.max_batch, 4));
        }
        for (const auto& [name, path] : cfg_.adapters) {
            std::ifstream file(path + "/adapter_config.json");
            if (!file) throw std::runtime_error("Cannot open adapter_config.json for " + name);
            std::ostringstream buffer;
            buffer << file.rdbuf();
            const auto meta = JsonParser::parse(buffer.str());
            const auto rank = meta.at("r").as_int(0);
            const float alpha = static_cast<float>(meta.at("lora_alpha").as_double(0));
            if (meta.at("peft_type").as_string() != "LORA" || rank < 1 || rank > 128 ||
                !std::isfinite(alpha) || alpha <= 0 || meta.at("use_rslora").as_bool(false))
                throw std::runtime_error("Expected standard LoRA with rank 1..128 and positive alpha");
            engine_.load_lora_adapter_safetensors(name, path + "/adapter_model.safetensors",
                                                   static_cast<int>(rank), alpha);
        }
        model_cfg_ = engine_.config();
        scheduler_.init(scfg, &engine_.cache_manager(), &engine_.lora_registry());
        std::fprintf(stderr,
                     "[d2c-server] Initialized CUDA Continuous Batching engine (precision=%s kv_prec=%s kv_mode=%s max_batch=%d max_ctx=%d max_step_tokens=%d max_loops=%d prefix_cache=%d sm75_fp16=%d loop_draft=%d adaptive=%d)\n",
                     weight_precision_name(cfg_.weight_prec), kv_precision_name(cfg_.kv_prec),
                     kv_mode_name(cfg_.kv_mode), cfg_.max_batch, cfg_.max_ctx, step_tokens, cfg_.max_loops,
                     cfg_.enable_prefix_cache ? 1 : 0, cfg_.sm75_fp16 ? 1 : 0,
                     cfg_.default_loop_draft ? 1 : 0, cfg_.adaptive_draft ? 1 : 0);
#else
        throw std::runtime_error("CUDA build required for non-mock serve mode (pass --mock for CPU server)");
#endif
    }

    worker_running_.store(true);
    worker_thread_ = std::thread(&HttpServer::engine_worker_loop, this);
}

void HttpServer::stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (worker_running_.exchange(false)) {
        {
            std::lock_guard<std::mutex> lk(worker_mu_);
            for (auto& [id, ar] : active_reqs_) {
                std::lock_guard<std::mutex> rlk(ar->mu);
                ar->finished = true;
                ar->finish_reason = "cancelled";
                ar->cv.notify_all();
            }
        }
        worker_cv_.notify_all();
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
    }
}

void HttpServer::engine_worker_loop() {
    std::vector<int> eos_ids = model_cfg_.eos_token_ids;
    if (tok_.im_end_id() >= 0 &&
        std::find(eos_ids.begin(), eos_ids.end(), tok_.im_end_id()) == eos_ids.end()) {
        eos_ids.push_back(tok_.im_end_id());
    }
    if (tok_.eos_id() >= 0 &&
        std::find(eos_ids.begin(), eos_ids.end(), tok_.eos_id()) == eos_ids.end()) {
        eos_ids.push_back(tok_.eos_id());
    }

    auto find_active = [&](uint64_t seq_id) -> std::shared_ptr<ActiveHttpRequest> {
        std::lock_guard<std::mutex> lk(worker_mu_);
        auto it = active_reqs_.find(seq_id);
        return (it != active_reqs_.end()) ? it->second : nullptr;
    };

    while (worker_running_.load()) {
        {
            std::unique_lock<std::mutex> lk(worker_mu_);
            worker_cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return !worker_running_.load() || scheduler_.has_pending_work();
            });
        }
        if (!worker_running_.load()) break;
        if (!scheduler_.has_pending_work()) continue;

        std::lock_guard<std::mutex> eng_lk(infer_mu_);
        StepPlan plan = scheduler_.schedule_next_step();

        // Execute ALL L2 Pinned Host Swap DMA ops (swap-outs FIRST before newly admitted seqs reuse slots/blocks!)
        if (!plan.swap_ops.empty()) {
            for (const auto& op : plan.swap_ops) {
                if (op.is_swap_in) continue;
                swap_out_blocks_total_.fetch_add(op.gpu_blocks.size(), std::memory_order_relaxed);
                preemptions_total_.fetch_add(1, std::memory_order_relaxed);
#if D2C_USE_CUDA
                if (!cfg_.mock_mode) {
                    engine_.copy_kv_blocks_gpu_to_host_dma(op.gpu_blocks, op.host_blocks);
                    engine_.swap_out_gdp_state_to_host(op.seq_id, op.gdp_slot, op.num_loops);
                }
#endif
            }
            for (const auto& op : plan.swap_ops) {
                if (!op.is_swap_in) continue;
                swap_in_blocks_total_.fetch_add(op.gpu_blocks.size(), std::memory_order_relaxed);
#if D2C_USE_CUDA
                if (!cfg_.mock_mode) {
                    engine_.copy_kv_blocks_host_to_gpu_dma(op.host_blocks, op.gpu_blocks);
                    engine_.swap_in_gdp_state_from_host(op.seq_id, op.gdp_slot, op.num_loops);
                }
#endif
            }
        }

        if (plan.slices.empty()) continue;

        const uint64_t batch_sz = static_cast<uint64_t>(plan.slices.size());
        active_batch_size_.store(batch_sz, std::memory_order_relaxed);
        atomic_update_max(max_batch_observed_, batch_sz);
        cb_steps_total_.fetch_add(1, std::memory_order_relaxed);

        if (cfg_.mock_mode) {
            // Brief deterministic yield in mock mode so concurrent HTTP clients coalesce into the same StepPlan!
            if (batch_sz == 1) {
                std::this_thread::sleep_for(std::chrono::microseconds(250));
            }
            std::vector<int32_t> sampled;
            for (const auto& sl : plan.slices) {
                auto ar = find_active(sl.seq->id);
                if (!sl.needs_logits) continue;
                int32_t tok_out = tok_.eos_id() >= 0 ? tok_.eos_id() : 2;
                if (ar) {
                    if (!ar->first_tok_recorded) {
                        ar->ttft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ar->submit_time).count();
                        ar->first_tok_recorded = true;
                        ar->matched_tokens = sl.seq->cached_prefix_tokens;
                    }
                    if (ar->mock_pos < ar->mock_script.size()) {
                        tok_out = ar->mock_script[ar->mock_pos++];
                    }
                }
                sampled.push_back(tok_out);
            }
            scheduler_.on_step_complete(plan, sampled, eos_ids);
            continue;
        }

#if D2C_USE_CUDA
        std::vector<ScheduledTokenSlice> decode_slices;
        std::vector<ScheduledTokenSlice> prefill_slices;
        for (const auto& sl : plan.slices) {
            if (sl.is_decode) decode_slices.push_back(sl);
            else prefill_slices.push_back(sl);
        }

        // ---- True Single-Forward Mixed Prefill + Decode (shares all linear GEMMs in 1 forward!) ----
        bool ran_mixed_pf_dec = false;
        if (!decode_slices.empty() && !prefill_slices.empty()) {
            bool can_merge = true;
            for (const auto& sl : decode_slices) {
                if (sl.use_loop_draft) { can_merge = false; break; }
            }
            for (const auto& sl : prefill_slices) {
                auto seq = sl.seq;
                const bool use_split_k = (seq->prefill_loops > 0 && seq->prefill_loops < sl.num_loops);
                const int slice_end = sl.start_pos + sl.num_tokens;
                const bool crosses_ckpt = (seq->next_ckpt_idx < seq->pending_ckpt_positions.size() &&
                                           sl.start_pos < seq->pending_ckpt_positions[seq->next_ckpt_idx] &&
                                           slice_end >= seq->pending_ckpt_positions[seq->next_ckpt_idx]);
                if (use_split_k || crosses_ckpt) { can_merge = false; break; }
            }
            if (can_merge) {
                const size_t n_dec = decode_slices.size();
                const size_t n_pre = prefill_slices.size();
                const size_t B = n_dec + n_pre;
                std::vector<std::vector<int32_t>> tok_vecs(B);
                std::vector<int> ks(B), past(B), slots(B);
                std::vector<uint32_t> adapter_ids(B);
                std::vector<float> temps_v(B), top_ps_v(B);
                std::vector<int32_t> top_ks_v(B);
                std::vector<uint64_t> seeds_v(B);
                bool any_lora = false;

                for (size_t i = 0; i < n_dec; ++i) {
                    const auto& sl = decode_slices[i];
                    engine_.set_seq_block_table(sl.seq->gdp_slot, sl.seq->kv_blocks);
                    int32_t last_tok = sl.seq->output_tokens.empty()
                                           ? sl.seq->prompt_tokens.back()
                                           : sl.seq->output_tokens.back();
                    tok_vecs[i] = {last_tok};
                    ks[i] = sl.num_loops;
                    past[i] = sl.start_pos;
                    slots[i] = sl.seq->gdp_slot;
                    adapter_ids[i] = sl.adapter_id;
                    if (sl.adapter_id != 0) any_lora = true;
                    auto ar = find_active(sl.seq->id);
                    temps_v[i] = sl.seq->sampling.temperature;
                    top_ps_v[i] = sl.seq->sampling.top_p;
                    top_ks_v[i] = sl.seq->sampling.top_k;
                    seeds_v[i] = ar ? ar->rng() : (42ULL + i);
                }
                for (size_t j = 0; j < n_pre; ++j) {
                    const auto& sl = prefill_slices[j];
                    auto seq = sl.seq;
                    auto ar = find_active(seq->id);
                    if (sl.start_pos == seq->cached_prefix_tokens) {
                        if (ar) ar->matched_tokens = seq->cached_prefix_tokens;
                        prefix_hits_total_ += static_cast<uint64_t>(seq->cached_prefix_tokens);
                        if (seq->matched_gdp_checkpoint >= 0) {
                            const int load_k = (seq->matched_prefix_loops > 0) ? seq->matched_prefix_loops : sl.num_loops;
                            engine_.load_gdp_checkpoint(seq->matched_gdp_checkpoint, seq->gdp_slot, load_k);
                            if (seq->cross_k_matched && sl.num_loops > load_k) {
                                engine_.clone_split_k_states(seq->gdp_slot, load_k, sl.num_loops, seq->cached_prefix_tokens);
                            }
                        } else {
                            engine_.reset_slot_gdp_state(seq->gdp_slot);
                        }
                    }
                    engine_.set_seq_block_table(seq->gdp_slot, seq->kv_blocks);
                    const int slice_end = sl.start_pos + sl.num_tokens;
                    tok_vecs[n_dec + j].assign(seq->prompt_tokens.begin() + sl.start_pos,
                                               seq->prompt_tokens.begin() + slice_end);
                    ks[n_dec + j] = sl.num_loops;
                    past[n_dec + j] = sl.start_pos;
                    slots[n_dec + j] = seq->gdp_slot;
                    adapter_ids[n_dec + j] = sl.adapter_id;
                    if (sl.adapter_id != 0) any_lora = true;
                    temps_v[n_dec + j] = seq->sampling.temperature;
                    top_ps_v[n_dec + j] = seq->sampling.top_p;
                    top_ks_v[n_dec + j] = seq->sampling.top_k;
                    seeds_v[n_dec + j] = ar ? ar->rng() : (42ULL + n_dec + j);
                }

                // Direct GPU-side sampling (zero 512 KiB*B logits D2H!)
                auto gpu_toks = engine_.forward_batch_sample(
                    tok_vecs, ks, past, slots, temps_v, top_ps_v, top_ks_v, seeds_v,
                    any_lora ? adapter_ids : std::vector<uint32_t>{});
                mixed_pf_dec_steps_total_.fetch_add(1, std::memory_order_relaxed);
                gpu_sampled_tokens_total_.fetch_add(B, std::memory_order_relaxed);

                std::vector<int32_t> sampled_all;
                StepPlan merged_plan;
                for (size_t i = 0; i < n_dec; ++i) {
                    const auto& sl = decode_slices[i];
                    sampled_all.push_back(gpu_toks[i]);
                    merged_plan.slices.push_back(sl);
                }
                for (size_t j = 0; j < n_pre; ++j) {
                    const auto& sl = prefill_slices[j];
                    if (sl.needs_logits) {
                        auto ar = find_active(sl.seq->id);
                        sampled_all.push_back(gpu_toks[n_dec + j]);
                        if (ar && !ar->first_tok_recorded) {
                            ar->ttft_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - ar->submit_time).count();
                            ar->first_tok_recorded = true;
                        }
                    }
                    merged_plan.slices.push_back(sl);
                }
                scheduler_.on_step_complete(merged_plan, sampled_all, eos_ids);
                ran_mixed_pf_dec = true;
            }
        }

        // ---- 1. True Continuous Batching Decode Pass (mixed K=1..4 + mixed Multi-LoRA!) ----
        if (!ran_mixed_pf_dec && !decode_slices.empty()) {
            // Single-sequence Zero-Draft-Cost Prompt-Lookup (K=1..4) -> Adaptive/Fixed loop_draft hybrid!
            bool ran_spec = false;
            if (decode_slices.size() == 1 &&
                decode_slices[0].seq->sampling.temperature <= 0.0f &&
                decode_slices[0].adapter_id == 0 &&
                (cfg_.enable_prompt_lookup || decode_slices[0].use_loop_draft)) {
                const auto& sl = decode_slices[0];
                auto ar = find_active(sl.seq->id);
                int rem = sl.seq->sampling.max_tokens - static_cast<int>(sl.seq->output_tokens.size());
                int32_t last_tok = sl.seq->output_tokens.empty()
                                       ? sl.seq->prompt_tokens.back()
                                       : sl.seq->output_tokens.back();

                // 1a. Try O(1) 3-gram Prompt-Lookup FIRST (zero GPU draft cost, works for K=1..4 lossless!)
                std::vector<int32_t> pl_drafts;
                if (cfg_.enable_prompt_lookup && ar && rem > 1) {
                    if (!ar->lookup_ready) {
                        ar->lookup_index.init(sl.seq->prompt_tokens);
                        for (int32_t ot : sl.seq->output_tokens) ar->lookup_index.push(ot);
                        ar->lookup_ready = true;
                    }
                    int max_pl = std::min({7, rem - 1, std::max(0, cfg_.max_ctx - sl.start_pos - 1)});
                    if (max_pl > 0) pl_drafts = ar->lookup_index.propose(max_pl);
                }

                if (!pl_drafts.empty() &&
                    scheduler_.ensure_seq_kv_capacity(sl.seq, sl.start_pos + static_cast<int>(pl_drafts.size()) + 1)) {
                    engine_.set_seq_block_table(sl.seq->gdp_slot, sl.seq->kv_blocks);
                    auto sr = engine_.forward_verify_draft_greedy(
                        last_tok, sl.start_pos, sl.seq->gdp_slot, sl.num_loops, pl_drafts);
                    prompt_lookup_drafted_total_.fetch_add(sr.num_drafted, std::memory_order_relaxed);
                    prompt_lookup_accepted_total_.fetch_add(sr.num_accepted, std::memory_order_relaxed);
                    if (ar) {
                        ar->spec_drafted += sr.num_drafted;
                        ar->spec_accepted += sr.num_accepted;
                        for (int32_t et : sr.emitted_tokens) ar->lookup_index.push(et);
                    }
                    scheduler_.on_spec_decode_complete(sl.seq, sr.emitted_tokens, eos_ids);
                    ran_spec = true;
                } else if (sl.use_loop_draft) {
                    int desired_d = (ar && sl.seq->sampling.adaptive_draft)
                                        ? ar->draft_ctrl.current_d()
                                        : sl.num_spec_tokens;
                    int spec_d = std::min(desired_d, std::max(0, rem - 1));
                    if (spec_d > 0 && sl.start_pos + spec_d + 1 < cfg_.max_ctx &&
                        scheduler_.ensure_seq_kv_capacity(sl.seq, sl.start_pos + spec_d + 1)) {
                        engine_.set_seq_block_table(sl.seq->gdp_slot, sl.seq->kv_blocks);
                        auto sr = engine_.forward_loop_draft_greedy(
                            last_tok, sl.start_pos, sl.seq->gdp_slot, sl.num_loops, sl.draft_loops, spec_d);
                        if (ar) {
                            ar->spec_drafted += sr.num_drafted;
                            ar->spec_accepted += sr.num_accepted;
                            if (ar->lookup_ready) {
                                for (int32_t et : sr.emitted_tokens) ar->lookup_index.push(et);
                            }
                            if (sl.seq->sampling.adaptive_draft) {
                                ar->draft_ctrl.update(sr.num_accepted, sr.num_drafted);
                            }
                        }
                        scheduler_.on_spec_decode_complete(sl.seq, sr.emitted_tokens, eos_ids);
                        ran_spec = true;
                    }
                }
            } else if (decode_slices.size() >= 2 && decode_slices.size() <= 4) {
                // Batched Self-Speculative loop_draft when 2..4 greedy base requests want loop_draft!
                bool all_batch_spec = true;
                int common_draft_k = decode_slices[0].draft_loops;
                int min_spec_d = 3;
                for (const auto& sl : decode_slices) {
                    int rem = sl.seq->sampling.max_tokens - static_cast<int>(sl.seq->output_tokens.size());
                    if (!sl.use_loop_draft || sl.seq->sampling.temperature > 0.0f ||
                        sl.adapter_id != 0 || sl.num_loops <= sl.draft_loops ||
                        sl.draft_loops != common_draft_k || rem < 2) {
                        all_batch_spec = false;
                        break;
                    }
                    auto ar = find_active(sl.seq->id);
                    int want_d = (ar && sl.seq->sampling.adaptive_draft)
                                     ? std::min(ar->draft_ctrl.current_d(), 3)
                                     : std::min(sl.num_spec_tokens, 3);
                    min_spec_d = std::min(min_spec_d, std::min(want_d, rem - 1));
                }
                if (all_batch_spec && min_spec_d >= 1) {
                    bool kv_ok = true;
                    for (const auto& sl : decode_slices) {
                        if (sl.start_pos + min_spec_d + 1 >= cfg_.max_ctx ||
                            !scheduler_.ensure_seq_kv_capacity(sl.seq, sl.start_pos + min_spec_d + 1)) {
                            kv_ok = false;
                            break;
                        }
                    }
                    if (kv_ok) {
                        const size_t B = decode_slices.size();
                        std::vector<int32_t> last_toks(B);
                        std::vector<int> pos_v(B), slot_v(B), k_v(B);
                        for (size_t i = 0; i < B; ++i) {
                            const auto& sl = decode_slices[i];
                            engine_.set_seq_block_table(sl.seq->gdp_slot, sl.seq->kv_blocks);
                            last_toks[i] = sl.seq->output_tokens.empty()
                                               ? sl.seq->prompt_tokens.back()
                                               : sl.seq->output_tokens.back();
                            pos_v[i] = sl.start_pos;
                            slot_v[i] = sl.seq->gdp_slot;
                            k_v[i] = sl.num_loops;
                        }
                        auto srs = engine_.forward_loop_draft_batch_greedy(
                            last_toks, pos_v, slot_v, k_v, common_draft_k, min_spec_d);
                        batched_spec_steps_total_.fetch_add(1, std::memory_order_relaxed);
                        for (size_t i = 0; i < B; ++i) {
                            const auto& sl = decode_slices[i];
                            auto ar = find_active(sl.seq->id);
                            if (ar) {
                                ar->spec_drafted += srs[i].num_drafted;
                                ar->spec_accepted += srs[i].num_accepted;
                                if (sl.seq->sampling.adaptive_draft) {
                                    ar->draft_ctrl.update(srs[i].num_accepted, srs[i].num_drafted);
                                }
                            }
                            scheduler_.on_spec_decode_complete(sl.seq, srs[i].emitted_tokens, eos_ids);
                        }
                        ran_spec = true;
                    }
                }
            }

            if (!ran_spec) {
                const size_t B = decode_slices.size();
                std::vector<int32_t> tok_ids(B);
                std::vector<std::vector<int32_t>> tok_vecs(B);
                std::vector<int> ks(B);
                std::vector<int> past(B);
                std::vector<int> slots(B);
                std::vector<uint32_t> adapter_ids(B);
                bool all_greedy_base = true;

                for (size_t i = 0; i < B; ++i) {
                    const auto& sl = decode_slices[i];
                    engine_.set_seq_block_table(sl.seq->gdp_slot, sl.seq->kv_blocks);
                    int32_t last_tok = sl.seq->output_tokens.empty()
                                           ? sl.seq->prompt_tokens.back()
                                           : sl.seq->output_tokens.back();
                    tok_ids[i] = last_tok;
                    tok_vecs[i] = {last_tok};
                    ks[i] = sl.num_loops;
                    past[i] = sl.start_pos;
                    slots[i] = sl.seq->gdp_slot;
                    adapter_ids[i] = sl.adapter_id;
                    if (sl.adapter_id != 0 || sl.seq->sampling.temperature > 0.0f) {
                        all_greedy_base = false;
                    }
                }

                std::vector<int32_t> sampled(B);
                if (all_greedy_base) {
                    sampled = engine_.forward_decode_greedy(tok_ids, ks, past, slots);
                } else {
                    // GPU 64-Bin Histogram + Top-K/Top-P Sampler (Zero 512KB*B PCIe logits D2H!)
                    std::vector<float> temps_v(B), top_ps_v(B);
                    std::vector<int32_t> top_ks_v(B);
                    std::vector<uint64_t> seeds_v(B);
                    for (size_t i = 0; i < B; ++i) {
                        const auto& s = decode_slices[i].seq->sampling;
                        temps_v[i] = s.temperature;
                        top_ps_v[i] = s.top_p;
                        top_ks_v[i] = s.top_k;
                        auto ar = find_active(decode_slices[i].seq->id);
                        seeds_v[i] = ar ? ar->rng() : static_cast<uint64_t>(42 + i);
                    }
                    sampled = engine_.forward_decode_sample(
                        tok_ids, ks, past, slots, temps_v, top_ps_v, top_ks_v, seeds_v, adapter_ids);
                    gpu_sampled_tokens_total_.fetch_add(B, std::memory_order_relaxed);
                }

                for (size_t i = 0; i < B; ++i) {
                    auto ar = find_active(decode_slices[i].seq->id);
                    if (ar && ar->lookup_ready) ar->lookup_index.push(sampled[i]);
                }
                StepPlan decode_plan;
                decode_plan.slices = std::move(decode_slices);
                scheduler_.on_step_complete(decode_plan, sampled, eos_ids);
            }
        }

        // ---- 2. Chunked Prefill Pass (Multi-Level 256K GDP Checkpoints + Split-K Prefix Cache + GPU Sampler!) ----
        if (!ran_mixed_pf_dec && !prefill_slices.empty()) {
            std::vector<int32_t> sampled_pre;
            for (const auto& sl : prefill_slices) {
                auto seq = sl.seq;
                auto ar = find_active(seq->id);
                const int prompt_len = static_cast<int>(seq->prompt_tokens.size());

                if (sl.start_pos == seq->cached_prefix_tokens) {
                    if (ar) ar->matched_tokens = seq->cached_prefix_tokens;
                    prefix_hits_total_ += static_cast<uint64_t>(seq->cached_prefix_tokens);
                    if (seq->matched_gdp_checkpoint >= 0) {
                        const int load_k = (seq->matched_prefix_loops > 0) ? seq->matched_prefix_loops : sl.num_loops;
                        engine_.load_gdp_checkpoint(seq->matched_gdp_checkpoint, seq->gdp_slot, load_k);
                        if (seq->cross_k_matched && sl.num_loops > load_k) {
                            engine_.clone_split_k_states(seq->gdp_slot, load_k, sl.num_loops, seq->cached_prefix_tokens);
                        }
                    } else {
                        engine_.reset_slot_gdp_state(seq->gdp_slot);
                    }
                }
                engine_.set_seq_block_table(seq->gdp_slot, seq->kv_blocks);

                const std::vector<uint32_t> ad_vec =
                    (sl.adapter_id > 0) ? std::vector<uint32_t>{sl.adapter_id} : std::vector<uint32_t>{};

                const int slice_end = sl.start_pos + sl.num_tokens;
                const bool use_split_k = (seq->prefill_loops > 0 && seq->prefill_loops < sl.num_loops);
                using LM = d2c::cuda::CudaInferenceEngine::LogitsMode;

                // Direct GPU-side sampling for final prefill token (zero 512 KiB logits D2H!)
                auto run_final_sample = [&](int seg_start, int seg_end, int k_loops) -> int32_t {
                    std::vector<int32_t> chunk(seq->prompt_tokens.begin() + seg_start,
                                               seq->prompt_tokens.begin() + seg_end);
                    uint64_t s_seed = ar ? ar->rng() : 42ULL;
                    auto out = engine_.forward_batch_sample(
                        {chunk}, {k_loops}, {seg_start}, {seq->gdp_slot},
                        {seq->sampling.temperature}, {seq->sampling.top_p}, {seq->sampling.top_k}, {s_seed},
                        ad_vec);
                    gpu_sampled_tokens_total_.fetch_add(1, std::memory_order_relaxed);
                    return out[0];
                };

                // PerLoop Copy-On-Write before clone_split_k_states so shared/cached pre_k KV blocks
                // are NEVER mutated in-place! (Zero-op in default LastLoop mode!)
                auto cow_shared_prefix_blocks_if_per_loop = [&](int prefix_len, int pre_k) {
                    if (cfg_.kv_mode != RecurrentKvCacheMode::PerLoop || prefix_len <= 0) return;
                    const int used_blks = std::min(static_cast<int>(seq->kv_blocks.size()),
                                                   (prefix_len + kKvBlockSize - 1) / kKvBlockSize);
                    std::vector<int32_t> old_blks, new_blks;
                    std::vector<int> blk_indices;
                    auto& cm = engine_.cache_manager();
                    for (int b = 0; b < used_blks; ++b) {
                        int32_t bid = seq->kv_blocks[b];
                        if (cm.is_block_shared_or_cached(bid)) {
                            int32_t nbid = cm.alloc_kv_block();
                            if (nbid >= 0) {
                                old_blks.push_back(bid);
                                new_blks.push_back(nbid);
                                blk_indices.push_back(b);
                            }
                        }
                    }
                    if (!old_blks.empty()) {
                        engine_.copy_kv_blocks_gpu_d2d(old_blks, new_blks, pre_k);
                        for (size_t i = 0; i < blk_indices.size(); ++i) {
                            seq->kv_blocks[blk_indices[i]] = new_blks[i];
                        }
                        cm.release_kv_blocks(old_blks);
                        engine_.set_seq_block_table(seq->gdp_slot, seq->kv_blocks);
                    }
                };

                int32_t tok0 = 0;
                bool has_tok0 = false;

                if (use_split_k) {
                    // + #18: Multi-slice Split-K Prefill WITH Radix Prefix Cache in pre_k namespace!
                    const int tail = std::clamp(seq->prefill_tail_tokens, 0, std::max(0, prompt_len - 1));
                    const int tail_start = prompt_len - tail;
                    const int pre_k = std::clamp(seq->prefill_loops, 1, cfg_.max_loops);
                    const int tgt_k = sl.num_loops;

                    // Phase A: Prefix segment [sl.start_pos .. min(slice_end, tail_start)) at pre_k,
                    // publishing any 64-tok-aligned checkpoints <= tail_start into pure (pre_k, adapter_ns)!
                    const int pre_end = std::min(slice_end, tail_start);
                    int cur = sl.start_pos;
                    while (cur < pre_end) {
                        int next_stop = pre_end;
                        bool hit_ckpt = false;
                        if (seq->next_ckpt_idx < seq->pending_ckpt_positions.size()) {
                            int cp = seq->pending_ckpt_positions[seq->next_ckpt_idx];
                            if (cp > cur && cp <= pre_end) {
                                next_stop = cp;
                                hit_ckpt = true;
                            }
                        }
                        const bool is_final_here = sl.needs_logits && (tail == 0) && (next_stop == slice_end);
                        if (is_final_here) {
                            tok0 = run_final_sample(cur, next_stop, pre_k);
                            has_tok0 = true;
                        } else {
                            std::vector<int32_t> seg(seq->prompt_tokens.begin() + cur,
                                                     seq->prompt_tokens.begin() + next_stop);
                            (void)engine_.forward_batch({seg}, {pre_k}, {cur}, {seq->gdp_slot},
                                                        nullptr, ad_vec, LM::None);
                        }
                        if (hit_ckpt) {
                            int32_t cid = engine_.cache_manager().reserve_gdp_checkpoint_slot();
                            if (cid >= 0) {
                                engine_.save_gdp_checkpoint(seq->gdp_slot, cid, pre_k);
                                cudaDeviceSynchronize();
                                engine_.cache_manager().publish_gdp_checkpoint(
                                    cid, seq->prompt_tokens, seq->kv_blocks, next_stop, pre_k, seq->adapter_ns);
                            }
                            ++seq->next_ckpt_idx;
                            if (seq->next_ckpt_idx >= seq->pending_ckpt_positions.size()) {
                                seq->prefill_ckpt_saved = true;
                            }
                        }
                        cur = next_stop;
                    }

                    // Phase B: State transition pre_k -> tgt_k at tail_start (with PerLoop COW isolation!)
                    if (slice_end >= tail_start && !seq->split_k_cloned) {
                        cow_shared_prefix_blocks_if_per_loop(tail_start, pre_k);
                        engine_.clone_split_k_states(seq->gdp_slot, pre_k, tgt_k, tail_start);
                        seq->split_k_cloned = true;
                        seq->prefill_ckpt_saved = true; // Never register post-transition tail into pre_k/tgt_k!
                    }

                    // Phase C: Tail segment [max(sl.start_pos, tail_start) .. slice_end) at full tgt_k!
                    if (slice_end > tail_start) {
                        const int tail_begin = std::max(sl.start_pos, tail_start);
                        if (sl.needs_logits) {
                            tok0 = run_final_sample(tail_begin, slice_end, tgt_k);
                            has_tok0 = true;
                        } else {
                            std::vector<int32_t> seg(seq->prompt_tokens.begin() + tail_begin,
                                                     seq->prompt_tokens.begin() + slice_end);
                            (void)engine_.forward_batch({seg}, {tgt_k}, {tail_begin}, {seq->gdp_slot},
                                                        nullptr, ad_vec, LM::None);
                        }
                    }
                } else {
                    // Standard Full-K Prefill with Multi-Level 256K GDP Checkpoints + Publish-After-Save!
                    int cur = sl.start_pos;
                    while (cur < slice_end) {
                        int next_stop = slice_end;
                        bool hit_ckpt = false;
                        if (seq->next_ckpt_idx < seq->pending_ckpt_positions.size()) {
                            int cp = seq->pending_ckpt_positions[seq->next_ckpt_idx];
                            if (cp > cur && cp <= slice_end) {
                                next_stop = cp;
                                hit_ckpt = true;
                            }
                        }
                        const bool is_final_here = sl.needs_logits && (next_stop == slice_end);
                        if (is_final_here) {
                            tok0 = run_final_sample(cur, next_stop, sl.num_loops);
                            has_tok0 = true;
                        } else {
                            std::vector<int32_t> seg(seq->prompt_tokens.begin() + cur,
                                                     seq->prompt_tokens.begin() + next_stop);
                            (void)engine_.forward_batch({seg}, {sl.num_loops}, {cur}, {seq->gdp_slot},
                                                        nullptr, ad_vec, LM::None);
                        }
                        if (hit_ckpt) {
                            int32_t cid = engine_.cache_manager().reserve_gdp_checkpoint_slot();
                            if (cid >= 0) {
                                engine_.save_gdp_checkpoint(seq->gdp_slot, cid, sl.num_loops);
                                cudaDeviceSynchronize();
                                engine_.cache_manager().publish_gdp_checkpoint(
                                    cid, seq->prompt_tokens, seq->kv_blocks, next_stop, sl.num_loops, seq->adapter_ns);
                            }
                            ++seq->next_ckpt_idx;
                            if (seq->next_ckpt_idx >= seq->pending_ckpt_positions.size()) {
                                seq->prefill_ckpt_saved = true;
                            }
                        }
                        cur = next_stop;
                    }
                }

                if (sl.needs_logits && has_tok0) {
                    if (ar && !ar->first_tok_recorded) {
                        ar->ttft_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ar->submit_time).count();
                        ar->first_tok_recorded = true;
                    }
                    sampled_pre.push_back(tok0);
                }
            }
            StepPlan pre_plan;
            pre_plan.slices = std::move(prefill_slices);
            scheduler_.on_step_complete(pre_plan, sampled_pre, eos_ids);
        }
#endif
    }
    active_batch_size_.store(0, std::memory_order_relaxed);
}

int HttpServer::run() {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        throw std::runtime_error("socket() failed: " + std::string(std::strerror(errno)));
    }
    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("Invalid bind host: " + cfg_.host);
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        int e = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port) + ": " + std::strerror(e));
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        bound_port_.store(ntohs(addr.sin_port));
    }
    if (::listen(listen_fd_, 64) < 0) {
        int e = errno;
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed: " + std::string(std::strerror(e)));
    }

    running_.store(true);
    g_active_server.store(this);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    std::fprintf(stderr, "[d2c-server] Listening on http://%s:%d (mode=%s, continuous_batching=ON)\n",
                 cfg_.host.c_str(), bound_port_.load(), cfg_.mock_mode ? "mock" : "cuda");
    std::fflush(stderr);

    while (running_.load()) {
        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (cfd < 0) {
            if (errno == EINTR && running_.load()) continue;
            break;
        }
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        std::thread([this, cfd]() {
            this->handle_client(cfd);
            ::close(cfd);
        }).detach();
    }

    g_active_server.store(nullptr);
    return 0;
}

bool HttpServer::send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

void HttpServer::send_text(int fd, int status, const std::string& status_text,
                           const std::string& content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    send_all(fd, resp.data(), resp.size());
}

void HttpServer::send_json(int fd, int status, const std::string& status_text, const std::string& json_body) {
    if (fd < 0) throw std::runtime_error(json_body);
    send_text(fd, status, status_text, "application/json", json_body);
}

void HttpServer::send_sse_headers(int fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n\r\n";
    send_all(fd, hdr.data(), hdr.size());
}

bool HttpServer::send_sse_event(int fd, const std::string& data_payload) {
    std::string msg = "data: " + data_payload + "\n\n";
    return send_all(fd, msg.data(), msg.size());
}

bool HttpServer::read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
        if (buf.size() > 64 * 1024 && header_end == std::string::npos) return false;
    }

    std::string hdr_block = buf.substr(0, header_end);
    std::string body_part = buf.substr(header_end + 4);

    std::istringstream iss(hdr_block);
    std::string req_line;
    if (!std::getline(iss, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    {
        std::istringstream rl(req_line);
        std::string target, version;
        if (!(rl >> req.method >> target >> version)) return false;
        size_t qpos = target.find('?');
        if (qpos != std::string::npos) {
            req.path = target.substr(0, qpos);
            req.query = target.substr(qpos + 1);
        } else {
            req.path = target;
        }
    }

    size_t content_length = 0;
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = to_lower(line.substr(0, colon));
        std::string v = line.substr(colon + 1);
        size_t first = v.find_first_not_of(" \t");
        if (first != std::string::npos) v = v.substr(first);
        else v.clear();
        if (k == "content-length") {
            try { content_length = std::stoull(v); } catch (...) { return false; }
        }
        req.headers.emplace_back(std::move(k), std::move(v));
    }

    constexpr size_t kMaxBody = 32 * 1024 * 1024;
    if (content_length > kMaxBody) return false;

    req.body = std::move(body_part);
    while (req.body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }
    return true;
}

void HttpServer::handle_client(int client_fd) {
    HttpRequest req;
    if (!read_http_request(client_fd, req)) return;
    for (const auto& header : req.headers) {
        if (header.first == "origin") {
            send_json(client_fd, 403, "Forbidden", R"({"error":{"message":"Browser origins are disabled"}})");
            return;
        }
    }

    try {
        if (req.method == "GET" && (req.path == "/health/live" || req.path == "/health")) {
            handle_health_live(client_fd);
        } else if (req.method == "GET" && req.path == "/health/ready") {
            handle_health_ready(client_fd);
        } else if (req.method == "GET" && req.path == "/metrics") {
            handle_metrics(client_fd);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            handle_models(client_fd);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            handle_inference(client_fd, req, /*is_chat=*/true);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            handle_inference(client_fd, req, /*is_chat=*/false);
        } else {
            JsonValue err;
            err["error"]["message"] = "Not Found: " + req.method + " " + req.path;
            err["error"]["type"] = "invalid_request_error";
            send_json(client_fd, 404, "Not Found", err.dump());
        }
    } catch (const std::exception& e) {
        JsonValue err;
        err["error"]["message"] = e.what();
        err["error"]["type"] = "server_error";
        send_json(client_fd, 500, "Internal Server Error", err.dump());
    }
}

void HttpServer::handle_health_live(int fd) {
    JsonValue j;
    j["status"] = "ok";
    send_json(fd, 200, "OK", j.dump());
}

void HttpServer::handle_health_ready(int fd) {
    bool dr = draining_.load();
    JsonValue j;
    j["status"] = dr ? "draining" : "ready";
    j["draining"] = dr;
    j["mode"] = cfg_.mock_mode ? "mock" : "cuda";
    j["model"] = cfg_.model_id;
    j["precision"] = weight_precision_name(cfg_.weight_prec);
    j["kv_precision"] = kv_precision_name(cfg_.kv_prec);
    j["kv_mode"] = kv_mode_name(cfg_.kv_mode);
    j["continuous_batching"] = true;
    j["max_batch"] = cfg_.max_batch;
    j["adaptive_draft"] = cfg_.adaptive_draft;
    send_json(fd, dr ? 503 : 200, dr ? "Service Unavailable" : "OK", j.dump());
}

void HttpServer::handle_metrics(int fd) {
    size_t n_adapters = 0;
    if (cfg_.mock_mode) {
        n_adapters = mock_lora_reg_.list().size();
    } else {
#if D2C_USE_CUDA
        n_adapters = engine_.lora_registry().list().size();
#endif
    }
    auto st = scheduler_.stats();
    std::ostringstream oss;
    oss << "# HELP d2c_requests_total Total inference requests handled\n"
        << "# TYPE d2c_requests_total counter\n"
        << "d2c_requests_total " << req_total_.load() << "\n"
        << "# HELP d2c_tokens_generated_total Total generated tokens\n"
        << "# TYPE d2c_tokens_generated_total counter\n"
        << "d2c_tokens_generated_total " << gen_tokens_total_.load() << "\n"
        << "# HELP d2c_prefix_cache_hits_total Total prefix cache token hits\n"
        << "# TYPE d2c_prefix_cache_hits_total counter\n"
        << "d2c_prefix_cache_hits_total " << prefix_hits_total_.load() << "\n"
        << "# HELP d2c_active_batch_size Current active Continuous Batching step size\n"
        << "# TYPE d2c_active_batch_size gauge\n"
        << "d2c_active_batch_size " << active_batch_size_.load() << "\n"
        << "# HELP d2c_max_batch_observed Maximum simultaneous Continuous Batching step size observed\n"
        << "# TYPE d2c_max_batch_observed gauge\n"
        << "d2c_max_batch_observed " << max_batch_observed_.load() << "\n"
        << "# HELP d2c_continuous_batch_steps_total Total Continuous Batching scheduler steps\n"
        << "# TYPE d2c_continuous_batch_steps_total counter\n"
        << "d2c_continuous_batch_steps_total " << cb_steps_total_.load() << "\n"
        << "# HELP d2c_swap_out_blocks_total Total KV blocks swapped out GPU->Host (L2 swap)\n"
        << "# TYPE d2c_swap_out_blocks_total counter\n"
        << "d2c_swap_out_blocks_total " << swap_out_blocks_total_.load() << "\n"
        << "# HELP d2c_swap_in_blocks_total Total KV blocks swapped in Host->GPU (L2 swap)\n"
        << "# TYPE d2c_swap_in_blocks_total counter\n"
        << "d2c_swap_in_blocks_total " << swap_in_blocks_total_.load() << "\n"
        << "# HELP d2c_preemptions_total Total priority preemptions executed\n"
        << "# TYPE d2c_preemptions_total counter\n"
        << "d2c_preemptions_total " << preemptions_total_.load() << "\n"
        << "# HELP d2c_batched_spec_steps_total Total batched loop_draft steps executed\n"
        << "# TYPE d2c_batched_spec_steps_total counter\n"
        << "d2c_batched_spec_steps_total " << batched_spec_steps_total_.load() << "\n"
        << "# HELP d2c_mixed_prefill_decode_steps_total Total single-forward mixed Prefill+Decode steps\n"
        << "# TYPE d2c_mixed_prefill_decode_steps_total counter\n"
        << "d2c_mixed_prefill_decode_steps_total " << mixed_pf_dec_steps_total_.load() << "\n"
        << "# HELP d2c_gpu_sampled_tokens_total Total tokens sampled on-GPU via 64-bin histogram sampler\n"
        << "# TYPE d2c_gpu_sampled_tokens_total counter\n"
        << "d2c_gpu_sampled_tokens_total " << gpu_sampled_tokens_total_.load() << "\n"
        << "# HELP d2c_prompt_lookup_drafted_total Total tokens drafted via O(1) 3-gram Prompt-Lookup\n"
        << "# TYPE d2c_prompt_lookup_drafted_total counter\n"
        << "d2c_prompt_lookup_drafted_total " << prompt_lookup_drafted_total_.load() << "\n"
        << "# HELP d2c_prompt_lookup_accepted_total Total Prompt-Lookup draft tokens accepted losslessly\n"
        << "# TYPE d2c_prompt_lookup_accepted_total counter\n"
        << "d2c_prompt_lookup_accepted_total " << prompt_lookup_accepted_total_.load() << "\n"
        << "# HELP d2c_scheduler_running Currently running sequences\n"
        << "# TYPE d2c_scheduler_running gauge\n"
        << "d2c_scheduler_running " << st.running << "\n"
        << "# HELP d2c_adapters_loaded Currently loaded Multi-LoRA adapters\n"
        << "# TYPE d2c_adapters_loaded gauge\n"
        << "d2c_adapters_loaded " << n_adapters << "\n"
        << "# HELP d2c_draining Server draining status\n"
        << "# TYPE d2c_draining gauge\n"
        << "d2c_draining " << (draining_.load() ? 1 : 0) << "\n";
    send_text(fd, 200, "OK", "text/plain; version=0.0.4", oss.str());
}

void HttpServer::handle_models(int fd) {
    JsonValue item;
    item["id"] = cfg_.model_id;
    item["object"] = "model";
    item["created"] = unix_now_sec();
    item["owned_by"] = "nvidia-dory2";
    JsonValue data(JsonValue::Array{item});
    JsonValue root;
    root["object"] = "list";
    root["data"] = data;
    send_json(fd, 200, "OK", root.dump());
}

void HttpServer::handle_inference(int fd, const HttpRequest& req, bool is_chat, std::string* output) {
    if (draining_.load()) {
        JsonValue err;
        err["error"]["message"] = "Server is draining";
        err["error"]["type"] = "server_error";
        send_json(fd, 503, "Service Unavailable", err.dump());
        return;
    }

    JsonValue body;
    try {
        body = JsonParser::parse(req.body);
    } catch (const std::exception& e) {
        JsonValue err;
        err["error"]["message"] = std::string("Invalid JSON: ") + e.what();
        err["error"]["type"] = "invalid_request_error";
        send_json(fd, 400, "Bad Request", err.dump());
        return;
    }

    int num_loops = static_cast<int>(body.at("num_loops").as_int(2));
    if (std::string hdr_k = req.header("x-d2-loops"); !hdr_k.empty()) {
        try { num_loops = std::stoi(hdr_k); } catch (...) {}
    }
    num_loops = std::clamp(num_loops, 1, cfg_.max_loops);

    std::string adapter_name = body.at("lora_adapter").as_string();
    if (adapter_name.empty()) adapter_name = req.header("x-d2-adapter");

    bool enable_thinking = body.contains("enable_thinking") ? body.at("enable_thinking").as_bool(false) : false;
    bool stream = body.at("stream").as_bool(false);
    int max_tokens = static_cast<int>(body.at("max_tokens").as_int(256));
    max_tokens = std::clamp(max_tokens, 1, std::max(32768, cfg_.max_ctx));
    float temperature = static_cast<float>(body.at("temperature").as_double(0.0));
    float top_p = static_cast<float>(body.at("top_p").as_double(0.95));
    int top_k = static_cast<int>(body.at("top_k").as_int(0));
    uint64_t seed = static_cast<uint64_t>(body.at("seed").as_int(42));
    bool ignore_eos = body.at("ignore_eos").as_bool(false);
    int req_prefill_loops = body.contains("prefill_loops")
                                ? static_cast<int>(body.at("prefill_loops").as_int(cfg_.prefill_loops))
                                : cfg_.prefill_loops;
    int req_prefill_tail = body.contains("prefill_tail_tokens")
                               ? static_cast<int>(body.at("prefill_tail_tokens").as_int(cfg_.prefill_tail_tokens))
                               : cfg_.prefill_tail_tokens;
    req_prefill_loops = (req_prefill_loops <= 0) ? 0 : std::clamp(req_prefill_loops, 1, cfg_.max_loops);
    req_prefill_tail = std::max(0, req_prefill_tail);
    int draft_loops = static_cast<int>(body.at("speculative_draft_loops").as_int(
        (cfg_.default_loop_draft || cfg_.adaptive_draft) ? 1 : 0));
    bool adaptive_draft = body.contains("adaptive_draft") ? body.at("adaptive_draft").as_bool(cfg_.adaptive_draft)
                                                          : cfg_.adaptive_draft;

    std::string prompt_text;
    if (is_chat) {
        if (!body.at("messages").is_array() || body.at("messages").as_array().empty()) {
            JsonValue err;
            err["error"]["message"] = "messages must be a non-empty array";
            send_json(fd, 400, "Bad Request", err.dump());
            return;
        }
        std::vector<ChatMessage> msgs;
        for (const auto& m : body.at("messages").as_array()) {
            ChatMessage cm;
            cm.role = m.at("role").as_string();
            cm.content = m.at("content").as_string();
            if (m.contains("reasoning_content")) cm.reasoning_content = m.at("reasoning_content").as_string();
            msgs.push_back(std::move(cm));
        }
        ChatTemplateOptions opts;
        opts.add_generation_prompt = true;
        opts.enable_thinking = enable_thinking;
        prompt_text = Tokenizer::apply_chat_template(msgs, opts);
    } else {
        prompt_text = body.at("prompt").as_string();
    }

    // Validate adapter name up front (without blocking GPU execution!)
    if (!adapter_name.empty()) {
        uint32_t check_id = 0;
        if (cfg_.mock_mode) {
            check_id = mock_lora_reg_.adapter_id(adapter_name);
        } else {
#if D2C_USE_CUDA
            check_id = engine_.lora_registry().adapter_id(adapter_name);
#endif
        }
        if (check_id == 0) {
            JsonValue err;
            err["error"]["message"] = "Unknown lora_adapter: " + adapter_name;
            err["error"]["type"] = "invalid_request_error";
            send_json(fd, 400, "Bad Request", err.dump());
            return;
        }
    }

    std::vector<int32_t> prompt_ids = tok_.encode(prompt_text, /*add_bos=*/false);
    int prompt_tokens = static_cast<int>(prompt_ids.size());
    if (!cfg_.mock_mode && (prompt_tokens <= 0 || prompt_tokens >= cfg_.max_ctx)) {
        JsonValue err;
        err["error"]["message"] = "Prompt length " + std::to_string(prompt_tokens) +
                                  " out of range [1, " + std::to_string(cfg_.max_ctx - 1) + "]";
        send_json(fd, 400, "Bad Request", err.dump());
        return;
    }

    uint64_t req_id_num = ++req_total_;
    std::string req_id = req.header("x-request-id");
    if (req_id.empty()) req_id = "d2c-" + std::to_string(req_id_num);
    int64_t created = unix_now_sec();
    auto t_start = std::chrono::steady_clock::now();

    // Build SequenceRequest & per-request streaming channel for True Continuous Batching!
    auto seq = std::make_shared<SequenceRequest>();
    seq->tier = parse_tier(req.header("x-d2-tier"));
    seq->adapter_name = adapter_name;
    seq->prompt_tokens = std::move(prompt_ids);
    seq->sampling.temperature = temperature;
    seq->sampling.top_p = top_p;
    seq->sampling.top_k = top_k;
    seq->sampling.max_tokens = max_tokens;
    seq->sampling.enable_thinking = enable_thinking;
    seq->sampling.ignore_eos = ignore_eos;
    seq->sampling.seed = seed;
    seq->sampling.has_seed = true;
    seq->sampling.num_loops = num_loops;
    seq->sampling.speculative_draft_loops = draft_loops;
    seq->sampling.adaptive_draft = adaptive_draft;
    // A prompt contained entirely in the tail runs at the requested decode depth.
    seq->prefill_loops = req_prefill_tail >= prompt_tokens ? 0 : req_prefill_loops;
    seq->prefill_tail_tokens = req_prefill_tail;

    auto ar = std::make_shared<ActiveHttpRequest>();
    ar->submit_time = t_start;
    ar->rng.seed(seed);
    ar->draft_ctrl.reset(std::clamp(cfg_.default_spec_tokens, 2, 7));

    if (cfg_.mock_mode) {
        std::string mock_reply;
        if (is_chat && enable_thinking) {
            mock_reply = "Analyzing request with K=" + std::to_string(num_loops) +
                         (adapter_name.empty() ? "" : (" adapter=" + adapter_name)) +
                         ".</think>\nこんにちは！Dory2 mock response (K=" + std::to_string(num_loops) +
                         (adapter_name.empty() ? "" : (", adapter=" + adapter_name)) + ").";
        } else {
            mock_reply = "こんにちは！Dory2 mock response (K=" + std::to_string(num_loops) +
                         (adapter_name.empty() ? "" : (", adapter=" + adapter_name)) + ").";
        }
        ar->mock_script = tok_.encode(mock_reply, false);
        if (tok_.eos_id() >= 0) ar->mock_script.push_back(tok_.eos_id());
    }

    seq->on_token = [ar, this](int32_t token_id, bool finished, const std::string& reason) {
        {
            std::lock_guard<std::mutex> rlk(ar->mu);
            ar->pending_tokens.push_back(token_id);
            if (finished) {
                ar->finished = true;
                ar->finish_reason = reason;
            }
        }
        gen_tokens_total_.fetch_add(1, std::memory_order_relaxed);
        ar->cv.notify_one();
    };

    uint64_t seq_id = 0;
    {
        std::lock_guard<std::mutex> wlk(worker_mu_);
        // Split-K matches & publishes checkpoints <= tail_start directly in pure (pre_k, adapter_ns),
        // keeping target_k namespace 100% unpolluted while sharing prefix cache across K=1..4!
        seq_id = scheduler_.submit(seq);
        active_reqs_[seq_id] = ar;
    }
    worker_cv_.notify_one();

    // Stream or collect generated tokens from our per-request channel without holding infer_mu_!
    std::vector<int32_t> out_ids;
    std::string finish_reason = "length";
    bool client_alive = true;

    bool in_think = is_chat && enable_thinking;
    std::string utf8_pending;
    std::string tag_buf;

    auto send_delta_chunk = [&](const std::string& text, bool is_reasoning) {
        if (text.empty() || !client_alive) return;
        JsonValue chunk;
        chunk["id"] = req_id;
        chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
        chunk["created"] = created;
        chunk["model"] = cfg_.model_id;
        JsonValue ch;
        ch["index"] = 0;
        if (is_chat) {
            if (is_reasoning) ch["delta"]["reasoning_content"] = text;
            else ch["delta"]["content"] = text;
        } else {
            ch["text"] = text;
        }
        ch["finish_reason"] = nullptr;
        chunk["choices"] = JsonValue::Array{ch};
        if (!send_sse_event(fd, chunk.dump())) client_alive = false;
    };

    auto emit_sse_token = [&](int32_t tid) {
        if (!stream || !client_alive) return;
        if (tid == tok_.think_end_id()) { in_think = false; return; }
        if (tid == tok_.think_start_id()) { in_think = true; return; }
        if (tok_.is_special_token(tid)) return;
        utf8_pending += tok_.decode_token(tid, false);
        std::string ready = Tokenizer::consume_utf8_stream(utf8_pending, false);
        if (ready.empty()) return;
        if (cfg_.mock_mode && is_chat && in_think) {
            tag_buf += ready;
            size_t cpos = tag_buf.find("</think>");
            if (cpos != std::string::npos) {
                send_delta_chunk(tag_buf.substr(0, cpos), true);
                std::string after = tag_buf.substr(cpos + 8);
                in_think = false;
                tag_buf.clear();
                send_delta_chunk(after, false);
            } else if (tag_buf.size() > 8) {
                size_t n_emit = tag_buf.size() - 8;
                send_delta_chunk(tag_buf.substr(0, n_emit), true);
                tag_buf.erase(0, n_emit);
            }
        } else {
            send_delta_chunk(ready, in_think);
        }
    };

    if (stream) send_sse_headers(fd);

    while (true) {
        std::vector<int32_t> batch;
        bool done = false;
        {
            std::unique_lock<std::mutex> rlk(ar->mu);
            ar->cv.wait(rlk, [&]() { return !ar->pending_tokens.empty() || ar->finished; });
            while (!ar->pending_tokens.empty()) {
                batch.push_back(ar->pending_tokens.front());
                ar->pending_tokens.pop_front();
            }
            done = ar->finished;
            if (done) finish_reason = ar->finish_reason;
        }

        for (int32_t tid : batch) {
            if (!ignore_eos && tok_.is_stop_token(tid)) {
                finish_reason = "stop";
                continue;
            }
            out_ids.push_back(tid);
            emit_sse_token(tid);
        }

        if (!client_alive) {
            scheduler_.cancel(seq_id);
            break;
        }
        if (done) break;
    }

    int matched_tokens = ar->matched_tokens;
    double ttft_ms = ar->ttft_ms;
    int spec_drafted = ar->spec_drafted;
    int spec_accepted = ar->spec_accepted;

    {
        std::lock_guard<std::mutex> wlk(worker_mu_);
        active_reqs_.erase(seq_id);
    }

    auto append_token_ids = [&](JsonValue& result) {
        if (!body.at("return_token_ids").as_bool(false)) return;
        JsonValue::Array ids;
        ids.reserve(out_ids.size());
        for (int32_t id : out_ids) ids.emplace_back(id);
        result["token_ids"] = std::move(ids);
    };
    if (stream) {
        if (client_alive) {
            std::string tail = Tokenizer::consume_utf8_stream(utf8_pending, true);
            if (!tag_buf.empty()) tail = tag_buf + tail;
            send_delta_chunk(tail, in_think);

            JsonValue fin;
            fin["id"] = req_id;
            fin["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
            fin["created"] = created;
            fin["model"] = cfg_.model_id;
            JsonValue ch;
            ch["index"] = 0;
            if (is_chat) ch["delta"] = JsonValue(JsonValue::Object{});
            else ch["text"] = "";
            ch["finish_reason"] = finish_reason;
            append_token_ids(ch);
            fin["choices"] = JsonValue::Array{ch};
            if (body.at("stream_options").at("include_usage").as_bool(false)) {
                fin["usage"]["prompt_tokens"] = prompt_tokens;
                fin["usage"]["completion_tokens"] = static_cast<int>(out_ids.size());
                fin["usage"]["total_tokens"] = prompt_tokens + static_cast<int>(out_ids.size());
                fin["usage"]["prompt_tokens_details"]["cached_tokens"] = matched_tokens;
            }
            send_sse_event(fd, fin.dump());
            send_sse_event(fd, "[DONE]");
        }
        return;
    }

    // Non-streaming JSON response
    double total_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() * 1000.0;
    double decode_ms = std::max(0.01, total_ms - ttft_ms);
    double decode_tps = (out_ids.size() > 1) ? ((out_ids.size() - 1) * 1000.0 / decode_ms) : 0.0;

    std::string raw_text = Tokenizer::sanitize_utf8(tok_.decode(out_ids, /*skip_special_tokens=*/false));
    auto strip_tok = [&](const std::string& t) {
        size_t p = raw_text.find(t);
        if (p != std::string::npos) raw_text.erase(p);
    };
    strip_tok("<|im_end|>");
    strip_tok("</s>");

    JsonValue resp;
    resp["id"] = req_id;
    resp["object"] = is_chat ? "chat.completion" : "text_completion";
    resp["created"] = created;
    resp["model"] = cfg_.model_id;

    JsonValue choice;
    choice["index"] = 0;
    choice["finish_reason"] = finish_reason;
    if (is_chat) {
        std::string reasoning, content;
        if (enable_thinking) {
            split_thinking_output(raw_text, reasoning, content, /*started_in_think=*/true);
        } else {
            content = raw_text;
        }
        choice["message"]["role"] = "assistant";
        choice["message"]["content"] = content;
        if (!reasoning.empty()) {
            choice["message"]["reasoning_content"] = reasoning;
        }
    } else {
        choice["text"] = raw_text;
    }
    append_token_ids(choice);
    resp["choices"] = JsonValue::Array{choice};
    resp["usage"]["prompt_tokens"] = prompt_tokens;
    resp["usage"]["completion_tokens"] = static_cast<int>(out_ids.size());
    resp["usage"]["total_tokens"] = prompt_tokens + static_cast<int>(out_ids.size());
    resp["usage"]["prompt_tokens_details"]["cached_tokens"] = matched_tokens;
    resp["dory2_stats"]["num_loops"] = num_loops;
    resp["dory2_stats"]["kv_mode"] = kv_mode_name(cfg_.kv_mode);
    resp["dory2_stats"]["lora_adapter"] = adapter_name;
    resp["dory2_stats"]["prefix_matched_tokens"] = matched_tokens;
    resp["dory2_stats"]["ttft_ms"] = ttft_ms;
    resp["dory2_stats"]["decode_tps"] = decode_tps;
    resp["dory2_stats"]["spec_drafted"] = spec_drafted;
    resp["dory2_stats"]["spec_accepted"] = spec_accepted;
    resp["dory2_stats"]["continuous_batching"] = true;

    if (output) { *output = resp.dump(); return; }
    send_json(fd, 200, "OK", resp.dump());
}

} // namespace d2c

std::string d2c::HttpServer::generate(const std::string& prompt, int loops, int tokens) {
    JsonValue body, message;
    message["role"] = "user";
    message["content"] = prompt;
    body["messages"] = JsonValue::Array{message};
    body["num_loops"] = loops;
    body["max_tokens"] = tokens;
    HttpRequest req;
    req.body = body.dump();
    std::string output;
    handle_inference(-1, req, true, &output);
    auto result = JsonParser::parse(output);
    return result.at("choices").as_array().at(0).at("message").at("content").as_string();
}

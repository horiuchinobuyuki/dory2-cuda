#include "d2c/config.hpp"
#include "d2c/fp8_utils.cuh"
#include "d2c/http_server.hpp"
#include "d2c/engine.hpp"
#include "d2c/json.hpp"
#include "d2c/kv_cache.hpp"
#include "d2c/lora.hpp"
#include "d2c/safetensors.hpp"
#include "d2c/scheduler.hpp"
#include "d2c/tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
        return 1; \
    } \
} while (0)

static int test_config_and_loop_math() {
    auto cfg = d2c::Dory2Config::official_4b_default();
    CHECK(cfg.num_hidden_layers == 52);
    CHECK(cfg.count_layers(d2c::LayerType::LinearAttention, 0, 52) == 23);
    CHECK(cfg.count_layers(d2c::LayerType::FullAttention, 0, 52) == 6);
    CHECK(cfg.count_layers(d2c::LayerType::MLP, 0, 52) == 23);
    CHECK(cfg.gdp_value_dim() == 3072);
    CHECK(cfg.gdp_key_dim() == 512);
    CHECK(cfg.gdp_conv_dim() == 11264);
    CHECK(cfg.gdp_in_proj_dim() == 14720);

    CHECK(cfg.effective_layer_passes(1) == 52);
    CHECK(cfg.effective_layer_passes(2) == 76);
    CHECK(cfg.effective_layer_passes(3) == 100);
    CHECK(cfg.effective_layer_passes(4) == 124);

    // per_loop vs last_loop attention KV layer count
    CHECK(cfg.total_attention_cache_layers(4, d2c::RecurrentKvCacheMode::PerLoop) == 15);
    CHECK(cfg.total_attention_cache_layers(4, d2c::RecurrentKvCacheMode::LastLoop) == 6);
    CHECK(cfg.total_gdp_state_layers(1) == 23);
    CHECK(cfg.total_gdp_state_layers(4) == 56);

    // loop_table_row bijection for K=1..4 (total 2+3+4+5 = 14 rows)
    CHECK(d2c::Dory2Config::total_loop_table_rows(4) == 14);
    int expected = 0;
    for (int k = 1; k <= 4; ++k) {
        for (int t = 0; t <= k; ++t) {
            CHECK(d2c::Dory2Config::loop_table_row(k, t) == expected++);
        }
    }

    // Verify capacity planner on Ada 24GB (RTX 4090) & Blackwell 32GB (RTX 5090)
    d2c::CapacityPlanRequest req4090;
    req4090.vram_gb = 24.0;
    req4090.bandwidth_gbs = 1008.0;
    req4090.weight_precision = d2c::WeightPrecision::BF16;
    req4090.kv_precision = d2c::KvPrecision::FP8_E4M3;
    req4090.kv_mode = d2c::RecurrentKvCacheMode::LastLoop;
    req4090.ctx_len = 16384;
    req4090.loops = 2;
    auto plan4090 = d2c::estimate_capacity(cfg, req4090);
    CHECK(plan4090.max_concurrent_seqs >= 20);
    CHECK(plan4090.est_b1_decode_tps > 50.0);

    // Sinusoidal embedding & state update sanity
    auto emb = d2c::compute_sinusoidal_embedding(0.5f, 256);
    CHECK(emb.size() == 256);
    CHECK(std::fabs(emb[0] - std::cos(50.0f)) < 1e-4f);

    auto upd = d2c::apply_state_update_ref({1.0f}, {3.0f}, {0.0f}, {0.0f}, {1.0f});
    // beta = sigmoid(0) * softplus(0) = 0.5 * ln(2), exit_gate=1 -> 1 + 0.5*ln(2)*(3-1) = 1 + ln(2)
    CHECK(std::fabs(upd[0] - (1.0f + std::log(2.0f))) < 1e-5f);
    return 0;
}

static int test_hybrid_cache_and_namespace_isolation() {
    auto cfg = d2c::Dory2Config::official_4b_default();
    d2c::Dory2HybridCacheManager cm;
    cm.init(cfg, d2c::KvPrecision::FP8_E4M3, d2c::RecurrentKvCacheMode::LastLoop, 4, 256, 8, 16, 128);

    std::vector<int32_t> prompt(140);
    for (int i = 0; i < 140; ++i) prompt[i] = 10 + i;

    std::vector<int32_t> blks;
    for (int i = 0; i < 5; ++i) blks.push_back(cm.alloc_kv_block());
    // Register prefix for K=2, base adapter (ns=0), checkpoint at 128 tokens (64-tok aligned)
    cm.register_prefix(prompt, blks, 128, /*num_loops=*/2, /*adapter_ns=*/0);
    cm.release_kv_blocks(blks);

    // Same (K=2, ns=0) hits 128 tokens + valid GDP checkpoint
    auto m1 = cm.match_prefix(prompt, 2, 0, 1, true);
    CHECK(m1.matched_tokens == 128);
    CHECK(m1.kv_block_ids.size() == 4);
    CHECK(m1.gdp_checkpoint_slot >= 0);
    cm.release_kv_blocks(m1.kv_block_ids);

    // Different loop count (K=4, ns=0) MUST NOT hit!
    auto m2 = cm.match_prefix(prompt, 4, 0, 1, true);
    CHECK(m2.matched_tokens == 0);
    CHECK(m2.gdp_checkpoint_slot == -1);

    // Different LoRA namespace (K=2, ns=12345) MUST NOT hit!
    auto m3 = cm.match_prefix(prompt, 2, 12345ULL, 1, true);
    CHECK(m3.matched_tokens == 0);
    CHECK(m3.gdp_checkpoint_slot == -1);
    return 0;
}

static int test_multi_lora_and_mixed_k_scheduler() {
    auto cfg = d2c::Dory2Config::official_4b_default();
    d2c::EngineConfig ecfg;
    ecfg.max_active_seqs = 8;
    ecfg.max_loops = 4;
    ecfg.enable_loop_draft = true;
    ecfg.loop_draft_tokens = 3;

    d2c::MockInferenceEngine eng;
    eng.init(ecfg, cfg);

    std::string err;
    CHECK(eng.lora().load_adapter("rp-ja", "/tmp/rp-ja.safetensors", 16, 32.0f,
                                  static_cast<uint32_t>(d2c::LoraTargetRole::AllLinear), &err));
    CHECK(eng.lora().load_adapter("code-r32", "/tmp/code.safetensors", 32, 64.0f,
                                  static_cast<uint32_t>(d2c::LoraTargetRole::AllLinear), &err));
    CHECK(eng.lora().list().size() == 2);

    // Submit 3 concurrent requests with different K (1, 2, 4) and different LoRAs (base, rp-ja, code-r32)
    auto r1 = std::make_shared<d2c::SequenceRequest>();
    r1->prompt_tokens = std::vector<int32_t>(128, 42);
    r1->sampling.num_loops = 1;
    r1->sampling.max_tokens = 4;

    auto r2 = std::make_shared<d2c::SequenceRequest>();
    r2->prompt_tokens = std::vector<int32_t>(128, 43);
    r2->adapter_name = "rp-ja";
    r2->sampling.num_loops = 2;
    r2->sampling.max_tokens = 4;

    auto r3 = std::make_shared<d2c::SequenceRequest>();
    r3->prompt_tokens = std::vector<int32_t>(128, 44);
    r3->adapter_name = "code-r32";
    r3->sampling.num_loops = 4;
    r3->sampling.max_tokens = 4;

    eng.scheduler().submit(r1);
    eng.scheduler().submit(r2);
    eng.scheduler().submit(r3);

    int steps = 0;
    bool saw_mixed_lora = false;
    bool saw_loop_draft = false;
    while (eng.scheduler().has_pending_work() && steps < 20) {
        auto plan = eng.scheduler().schedule_next_step();
        CHECK(!plan.slices.empty());
        if (steps == 0) {
            CHECK(plan.batch_max_loops == 4);
            CHECK(plan.lora_plan.has_any_lora);
            CHECK(plan.lora_plan.groups.size() == 2);
            saw_mixed_lora = true;
        }
        if (plan.has_loop_draft_candidates) saw_loop_draft = true;
        auto sampled = eng.execute_step(plan);
        eng.scheduler().on_step_complete(plan, sampled, cfg.eos_token_ids);
        ++steps;
    }
    CHECK(saw_mixed_lora);
    CHECK(saw_loop_draft);
    CHECK(r1->output_tokens.size() == 4);
    CHECK(r2->output_tokens.size() == 4);
    CHECK(r3->output_tokens.size() == 4);
    return 0;
}

static int test_safetensors_roundtrip() {
    namespace fs = std::filesystem;
    fs::path tmp = fs::temp_directory_path() / "d2c_test_tensor.safetensors";
    std::string header = R"({"test.w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
    uint64_t hlen = header.size();
    float vals[4] = {1.0f, 2.5f, -3.0f, 4.25f};
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
        ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
    }
    d2c::SafetensorsStore st;
    st.open(tmp.string());
    CHECK(st.num_tensors() == 1);
    CHECK(st.has("test.w"));
    const auto& tv = st.get("test.w");
    CHECK(tv.numel() == 4);
    CHECK(tv.nbytes == 16);
    float out[4] = {};
    std::memcpy(out, tv.data, 16);
    CHECK(out[1] == 2.5f && out[2] == -3.0f);
    CHECK(d2c::SafetensorsStore::compute_dir_fingerprint(tmp.string()) != 0ULL);
    st.close();
    fs::remove(tmp);
    return 0;
}

static int test_tokenizer_and_chat_template() {
    namespace fs = std::filesystem;

    // 1. Mock tokenizer + UTF-8 streaming sanity (always runs without external files)
    {
        d2c::Tokenizer mock_tok;
        mock_tok.load_mock_byte_tokenizer();
        std::string s = "<|im_start|>user\n日本語🚀<|im_end|>\n";
        auto ids = mock_tok.encode(s, false);
        CHECK(!ids.empty());
        CHECK(ids.front() == mock_tok.im_start_id());
        CHECK(mock_tok.decode(ids, false) == s);
        CHECK(mock_tok.decode(ids, true) == "user\n日本語🚀\n");

        // Multi-byte UTF-8 stream buffering (split a 4-byte emoji across chunks)
        std::string pending;
        std::string emoji = "🚀"; // F0 9F 9A 80
        pending.push_back(emoji[0]);
        pending.push_back(emoji[1]);
        CHECK(d2c::Tokenizer::consume_utf8_stream(pending, false).empty());
        pending.push_back(emoji[2]);
        pending.push_back(emoji[3]);
        CHECK(d2c::Tokenizer::consume_utf8_stream(pending, false) == emoji);
        CHECK(pending.empty());
    }

    // 2. Load official HF tokenizer_golden.json fixture (always present in repo)
    fs::path golden_path = fs::path("tests/fixtures/golden/tokenizer_golden.json");
    if (!fs::exists(golden_path)) {
        golden_path = fs::path("../tests/fixtures/golden/tokenizer_golden.json");
    }
    CHECK(fs::exists(golden_path));
    std::ifstream gfs(golden_path);
    std::ostringstream gss;
    gss << gfs.rdbuf();
    d2c::JsonValue gj = d2c::JsonParser::parse(gss.str());

    // Verify all 8 chat_template.jinja cases 100% character-for-character
    auto find_chat_golden = [&](const std::string& name) -> const d2c::JsonValue& {
        for (const auto& tc : gj.at("chat_template_tests").as_array()) {
            if (tc.at("name").as_string() == name) return tc;
        }
        throw std::runtime_error("Missing chat golden: " + name);
    };

    struct ChatTestSpec {
        std::string name;
        std::vector<d2c::ChatMessage> msgs;
        d2c::ChatTemplateOptions opts;
    };

    d2c::ChatTool weather_tool;
    weather_tool.name = "get_weather";
    weather_tool.description = "Get the current weather for a city.";
    weather_tool.parameters.push_back({"city", "string", "City name", "", {}});
    weather_tool.parameters.push_back({"unit", "string", "", R"(["celsius", "fahrenheit"])", {}});
    weather_tool.required_json = R"(["city"])";

    std::vector<ChatTestSpec> chat_specs;
    {
        ChatTestSpec s;
        s.name = "simple_think_on";
        s.msgs = {{"user", "What is 2 + 2?", "", {}}};
        s.opts.enable_thinking = true;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "simple_think_off";
        s.msgs = {{"user", "What is 2 + 2?", "", {}}};
        s.opts.enable_thinking = false;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "system_and_medium_effort";
        s.msgs = {{"system", "You are Dory, a concise assistant.", "", {}},
                  {"user", "Explain RMSNorm.", "", {}}};
        s.opts.enable_thinking = true;
        s.opts.medium_effort = true;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "multiturn_truncate_history_true";
        s.msgs = {{"user", "First question", "", {}},
                  {"assistant", "<think>\nsecret thought\n</think>First answer", "", {}},
                  {"user", "Second question", "", {}}};
        s.opts.enable_thinking = true;
        s.opts.truncate_history_thinking = true;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "multiturn_truncate_history_false";
        s.msgs = {{"user", "First question", "", {}},
                  {"assistant", "<think>\nsecret thought\n</think>First answer", "", {}},
                  {"user", "Second question", "", {}}};
        s.opts.enable_thinking = false;
        s.opts.truncate_history_thinking = false;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "multiturn_reasoning_content";
        s.msgs = {{"user", "Compute 3*7", "", {}},
                  {"assistant", "21", "3 times 7 is 21.", {}},
                  {"user", "Now add 1", "", {}}};
        s.opts.enable_thinking = true;
        s.opts.truncate_history_thinking = false;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "assistant_without_think_tags";
        s.msgs = {{"user", "Hi", "", {}},
                  {"assistant", "Hello there!", "", {}},
                  {"user", "Bye", "", {}}};
        s.opts.enable_thinking = false;
        chat_specs.push_back(std::move(s));
    }
    {
        ChatTestSpec s;
        s.name = "tools_and_tool_call_and_response";
        d2c::ChatToolCall call;
        call.name = "get_weather";
        call.arguments = {{"city", "Tokyo"}, {"unit", "celsius"}};
        s.msgs = {{"system", "Use tools when needed.", "", {}},
                  {"user", "Weather in Tokyo?", "", {}},
                  {"assistant", "<think>\nNeed weather\n</think>", "", {call}},
                  {"tool", R"({"temp": 18})", "", {}}};
        s.opts.tools = {weather_tool};
        s.opts.enable_thinking = true;
        chat_specs.push_back(std::move(s));
    }

    for (const auto& sp : chat_specs) {
        const auto& gold = find_chat_golden(sp.name);
        std::string got = d2c::Tokenizer::apply_chat_template(sp.msgs, sp.opts);
        const std::string& exp = gold.at("rendered").as_string();
        if (got != exp) {
            std::cerr << "Chat template mismatch on " << sp.name << "\n"
                      << "--- GOT ---\n" << got << "\n--- EXP ---\n" << exp << "\n";
            return 1;
        }
    }

    // 3. If official tokenizer.json is available locally (env D2C_TOKENIZER_JSON),
    // verify 100% EXACT BPE token ID & decode parity on ALL 18 encode tests + 8 chat template tests!
    std::string tok_path;
    if (const char* env_p = std::getenv("D2C_TOKENIZER_JSON"); env_p && env_p[0] != '\0') {
        tok_path = env_p;
    }
    if (!tok_path.empty() && fs::exists(tok_path)) {
        d2c::Tokenizer tok;
        tok.load_hf_json(tok_path);
        CHECK(tok.vocab_size() == 131072);

        int encode_passed = 0;
        for (const auto& tc : gj.at("encode_tests").as_array()) {
            const std::string& text = tc.at("text").as_string();
            auto got = tok.encode(text, false);
            const auto& exp_arr = tc.at("ids_no_special").as_array();
            bool match = (got.size() == exp_arr.size());
            if (match) {
                for (size_t i = 0; i < got.size(); ++i) {
                    if (got[i] != static_cast<int32_t>(exp_arr[i].as_int())) {
                        match = false;
                        break;
                    }
                }
            }
            if (!match) {
                std::cerr << "BPE encode mismatch for text: [" << text << "]\n  got (" << got.size() << "):";
                for (auto id : got) std::cerr << " " << id;
                std::cerr << "\n  exp (" << exp_arr.size() << "):";
                for (const auto& v : exp_arr) std::cerr << " " << v.as_int();
                std::cerr << "\n";
                return 1;
            }
            std::string dec = tok.decode(got, false);
            if (dec != tc.at("decoded").as_string()) {
                std::cerr << "BPE decode mismatch for text: [" << text << "]\n";
                return 1;
            }
            std::string dec_skip = tok.decode(got, true);
            if (dec_skip != tc.at("decoded_skip_special").as_string()) {
                std::cerr << "BPE decode(skip_special) mismatch for text: [" << text << "]\n";
                return 1;
            }
            ++encode_passed;
        }

        int chat_bpe_passed = 0;
        for (const auto& tc : gj.at("chat_template_tests").as_array()) {
            auto got = tok.encode(tc.at("rendered").as_string(), false);
            const auto& exp_arr = tc.at("token_ids").as_array();
            CHECK(got.size() == exp_arr.size());
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(got[i] == static_cast<int32_t>(exp_arr[i].as_int()));
            }
            ++chat_bpe_passed;
        }
        std::printf("  [tokenizer] Official Dory2 BPE 100%% EXACT MATCH (%d encode + %d chat cases)\n",
                    encode_passed, chat_bpe_passed);
    }
    return 0;
}

int test_fp8_e4m3_and_http_helpers() {
    // 1. Exhaustive round-trip check across all 254 finite IEEE FP8 E4M3FN encodings
    for (int b = 0; b < 256; ++b) {
        if ((b & 0x7F) == 0x7F) {
            CHECK(std::isnan(d2c::fp8_e4m3_to_f32_host(static_cast<uint8_t>(b))));
            continue;
        }
        float v = d2c::fp8_e4m3_to_f32_host(static_cast<uint8_t>(b));
        CHECK(std::isfinite(v));
        uint8_t rt = d2c::f32_to_fp8_e4m3_host(v);
        if (b == 0x80) {
            CHECK(rt == 0x80 || rt == 0x00);
        } else {
            CHECK(rt == static_cast<uint8_t>(b));
        }
    }
    CHECK(std::fabs(d2c::fp8_e4m3_to_f32_host(0x38) - 1.0f) < 1e-7f);
    CHECK(std::fabs(d2c::fp8_e4m3_to_f32_host(0x7E) - 448.0f) < 1e-5f);
    CHECK(std::fabs(d2c::fp8_e4m3_to_f32_host(0xFE) + 448.0f) < 1e-5f);
    CHECK(std::fabs(d2c::fp8_e4m3_to_f32_host(0x01) - (1.0f / 512.0f)) < 1e-7f);
    CHECK(d2c::f32_to_fp8_e4m3_host(1000.0f) == 0x7E);
    CHECK(d2c::f32_to_fp8_e4m3_host(-1000.0f) == 0xFE);

    // 1b. Exhaustive 16-value IEEE FP4 E2M1 + UE8M0 checks (Stage Q2)
    const float exp_e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    for (int i = 0; i < 16; ++i) {
        CHECK(std::fabs(d2c::fp4_e2m1_to_f32_host(static_cast<uint8_t>(i)) - exp_e2m1[i]) < 1e-7f);
    }
    CHECK(std::fabs(d2c::ue8m0_to_f32_host(127) - 1.0f) < 1e-7f);
    CHECK(std::fabs(d2c::ue8m0_to_f32_host(128) - 2.0f) < 1e-7f);
    CHECK(std::fabs(d2c::ue8m0_to_f32_host(114) - std::ldexp(1.0f, -13)) < 1e-9f);
    CHECK(std::isnan(d2c::ue8m0_to_f32_host(255)));

    // 2. HttpServer::split_thinking_output checks
    std::string r, c;
    d2c::HttpServer::split_thinking_output("step 1</think>\nFinal answer", r, c, true);
    CHECK(r == "step 1" && c == "Final answer");
    d2c::HttpServer::split_thinking_output("truncated thought...", r, c, true);
    CHECK(r == "truncated thought..." && c.empty());
    d2c::HttpServer::split_thinking_output("plain answer", r, c, false);
    CHECK(r.empty() && c == "plain answer");
    return 0;
}

static std::string http_post_localhost(int port, const std::string& path, const std::string& body) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return "";
    }
    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\nConnection: close\r\n\r\n" << body;
    std::string req_s = req.str();
    ::send(fd, req_s.data(), req_s.size(), 0);
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    size_t pos = resp.find("\r\n\r\n");
    return (pos != std::string::npos) ? resp.substr(pos + 4) : resp;
}

int test_adaptive_draft_and_continuous_batching() {
    // 1. AdaptiveDraftController (D in [2..7])
    d2c::AdaptiveDraftController adc(4, 2, 7, 0.30);
    CHECK(adc.current_d() == 4);
    for (int i = 0; i < 6; ++i) adc.update(adc.current_d(), adc.current_d());
    CHECK(adc.current_d() == 7);
    adc.update(7, 7);
    CHECK(adc.current_d() == 7);
    for (int i = 0; i < 10; ++i) adc.update(0, adc.current_d());
    CHECK(adc.current_d() == 2);
    adc.update(0, 2);
    CHECK(adc.current_d() == 2);

    // 2. True Continuous Batching HttpServer (--mock mode): 4 concurrent mixed-K & mixed-LoRA HTTP requests!
    d2c::ServerConfig scfg;
    CHECK(scfg.weight_prec == d2c::WeightPrecision::Q5H);
    CHECK(scfg.kv_prec == d2c::KvPrecision::FP8_E4M3);
    scfg.host = "0.0.0.0";
    bool blocked = false;
    try { d2c::HttpServer(scfg).init(); } catch (const std::runtime_error&) { blocked = true; }
    CHECK(blocked);
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.mock_mode = true;
    scfg.max_batch = 8;
    scfg.max_ctx = 1024;
    scfg.adaptive_draft = true;

    d2c::HttpServer srv(scfg);
    srv.init();
    CHECK(srv.register_mock_adapter("loraA", 16));
    CHECK(srv.register_mock_adapter("loraB", 32));
    std::thread srv_th([&]() { srv.run(); });
    for (int i = 0; i < 100 && srv.bound_port() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    int port = srv.bound_port();
    CHECK(port > 0);

    auto denied = http_post_localhost(port, "/admin/v1/adapters", "{}");
    CHECK(denied.find("Not Found") != std::string::npos);

    struct ReqSpec { int k; std::string adapter; std::string expect_substr; };
    std::vector<ReqSpec> specs = {
        {1, "",      "K=1)."},
        {2, "loraA", "K=2, adapter=loraA)"},
        {4, "loraB", "K=4, adapter=loraB)"},
        {3, "",      "K=3)."},
    };
    std::vector<std::string> resps(specs.size());
    std::vector<std::thread> clients;
    for (size_t i = 0; i < specs.size(); ++i) {
        clients.emplace_back([&, i]() {
            std::ostringstream b;
            b << R"({"messages":[{"role":"user","content":"Hello "}],"num_loops":)" << specs[i].k
              << R"(,"enable_thinking":false,"max_tokens":128)";
            if (!specs[i].adapter.empty()) b << R"(,"lora_adapter":")" << specs[i].adapter << R"(")";
            b << "}";
            resps[i] = http_post_localhost(port, "/v1/chat/completions", b.str());
        });
    }
    for (auto& t : clients) t.join();

    uint64_t max_b = srv.max_batch_observed();
    srv.stop();
    if (srv_th.joinable()) srv_th.join();

    for (size_t i = 0; i < specs.size(); ++i) {
        auto j = d2c::JsonParser::parse(resps[i]);
        std::string content = j.at("choices").as_array()[0].at("message").at("content").as_string();
        int got_k = static_cast<int>(j.at("dory2_stats").at("num_loops").as_int(-1));
        CHECK(got_k == specs[i].k);
        CHECK(content.find(specs[i].expect_substr) != std::string::npos);
        CHECK(j.at("dory2_stats").at("continuous_batching").as_bool(false) == true);
    }
    CHECK(max_b >= 2);
    std::printf("  [continuous_batching] 4 concurrent mixed-K/LoRA HTTP requests PASS (max_batch_observed=%llu)\n",
                static_cast<unsigned long long>(max_b));
    return 0;
}

int test_http_l2_host_swap_preemption() {
    d2c::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.mock_mode = true;
    scfg.max_batch = 1; // Force preemption when InteractiveHigh arrives while Batch is running!
    scfg.max_ctx = 512;
    scfg.max_loops = 4;
    scfg.enable_host_swap = true;
    scfg.host_swap_blocks = 32;
    scfg.kv_blocks_override = 16;

    d2c::HttpServer srv(scfg);
    srv.init();
    std::thread srv_th([&]() { srv.run(); });

    int port = 0;
    for (int i = 0; i < 200 && port == 0; ++i) {
        port = srv.bound_port();
        if (port == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(port > 0);

    auto http_post_with_tier = [&](const std::string& path, const std::string& body, const std::string& tier) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return std::string();
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(fd);
            return std::string();
        }
        std::ostringstream req;
        req << "POST " << path << " HTTP/1.1\r\n"
            << "Host: 127.0.0.1\r\n"
            << "Content-Type: application/json\r\n"
            << "X-D2-Tier: " << tier << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        std::string r = req.str();
        ::send(fd, r.data(), r.size(), 0);
        std::string resp;
        char buf[4096];
        for (;;) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        size_t pos = resp.find("\r\n\r\n");
        return (pos == std::string::npos) ? resp : resp.substr(pos + 4);
    };

    std::string resp_batch, resp_high;
    std::thread t_batch([&]() {
        resp_batch = http_post_with_tier(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"Low priority batch job"}],"num_loops":2,"enable_thinking":false,"max_tokens":128})",
            "batch");
    });
    // Let Batch request admit and execute several decode steps before InteractiveHigh preempts it!
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    std::thread t_high([&]() {
        resp_high = http_post_with_tier(
            "/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"Urgent interactive high"}],"num_loops":1,"enable_thinking":false,"max_tokens":128})",
            "interactive-high");
    });
    t_batch.join();
    t_high.join();

    uint64_t pre = srv.preemptions_total();
    uint64_t so = srv.swap_out_blocks_total();
    uint64_t si = srv.swap_in_blocks_total();
    srv.stop();
    if (srv_th.joinable()) srv_th.join();

    auto jb = d2c::JsonParser::parse(resp_batch);
    auto jh = d2c::JsonParser::parse(resp_high);
    CHECK(jb.at("choices").as_array()[0].at("message").at("content").as_string().find("K=2") != std::string::npos);
    CHECK(jh.at("choices").as_array()[0].at("message").at("content").as_string().find("K=1") != std::string::npos);
    CHECK(pre >= 1);
    CHECK(so >= 1);
    CHECK(si == so);
    std::printf("  [l2_host_swap_http] preemption->swap_out->resume->swap_in PASS (preemptions=%llu, swap_out=%llu, swap_in=%llu)\n",
                static_cast<unsigned long long>(pre),
                static_cast<unsigned long long>(so),
                static_cast<unsigned long long>(si));
    return 0;
}

static int test_256k_paged_kv_and_radix_prefix() {
    d2c::Dory2Config cfg;
    CHECK(cfg.max_position_embeddings == 262144);
    const int kCtx = 262144;
    const int kBlocks = kCtx / d2c::kKvBlockSize; // 8192 blocks
    CHECK(kBlocks == 8192);

    d2c::Dory2HybridCacheManager cm;
    cm.init(cfg, d2c::KvPrecision::FP8_E4M3, d2c::RecurrentKvCacheMode::LastLoop,
            /*max_loops=*/4, /*num_kv_blocks=*/kBlocks + 16,
            /*num_gdp_slots=*/2, /*num_gdp_checkpoints=*/4, /*num_host_swap_blocks=*/0);

    // 1. Allocate 8,192 KV blocks (full 256K context) and register as Radix Prefix + GDP checkpoint
    std::vector<int32_t> blocks;
    blocks.reserve(kBlocks);
    for (int i = 0; i < kBlocks; ++i) {
        int32_t b = cm.alloc_kv_block();
        CHECK(b >= 0);
        blocks.push_back(b);
    }
    std::vector<int32_t> prompt_256k(kCtx);
    for (int i = 0; i < kCtx; ++i) {
        prompt_256k[i] = 100 + (i % 997);
    }
    const int kCkptToks = kCtx - d2c::kGdpCheckpointAlign; // 262,080 tokens (64-tok aligned, leaves 64-tok tail)
    int32_t ckpt = cm.register_prefix(prompt_256k, blocks, kCkptToks, /*num_loops=*/2, /*adapter_ns=*/0);
    CHECK(ckpt >= 0);

    // 2. Prefix match full 256K sequence (same K=2) -> matches 262,080 tokens & GDP checkpoint!
    auto hit = cm.match_prefix(prompt_256k, /*num_loops=*/2, /*adapter_ns=*/0);
    CHECK(hit.matched_tokens == kCkptToks);
    CHECK(static_cast<int>(hit.kv_block_ids.size()) == kCkptToks / d2c::kKvBlockSize);
    CHECK(hit.gdp_checkpoint_slot == ckpt);
    cm.release_kv_blocks(hit.kv_block_ids);

    // 3. Different K=4 must NOT hit K=2 256K prefix (namespace isolation at 256K!)
    auto miss = cm.match_prefix(prompt_256k, /*num_loops=*/4, /*adapter_ns=*/0);
    CHECK(miss.matched_tokens == 0);
    cm.release_kv_blocks(blocks);

    // 4. Scheduler admission + completion boundary at max_ctx = 262,144
    d2c::MultiLoraRegistry lora;
    lora.init(cfg, 64ULL * 1024 * 1024);
    d2c::Dory2Scheduler sched;
    d2c::SchedulerConfig scfg;
    scfg.max_active_seqs = 2;
    scfg.max_step_tokens = 2048;
    scfg.interactive_prefill_chunk = 2048;
    scfg.max_ctx = kCtx;
    scfg.max_loops = 4;
    sched.init(scfg, &cm, &lora);

    auto req = std::make_shared<d2c::SequenceRequest>();
    req->prompt_tokens.assign(prompt_256k.begin(), prompt_256k.begin() + (kCtx - 1)); // 262,143 prompt tokens
    req->sampling.num_loops = 2;
    req->sampling.max_tokens = 8;
    sched.submit(req);

    // First scheduled step should reuse cached prefix up to (kCtx - 32) and compute only the tail!
    auto plan = sched.schedule_next_step();
    CHECK(plan.slices.size() == 1);
    CHECK(req->cached_prefix_tokens >= kCtx - 64);
    CHECK(plan.slices[0].start_pos + plan.slices[0].num_tokens == kCtx - 1);
    CHECK(plan.slices[0].needs_logits);
    sched.on_step_complete(plan, {42}, {2});
    // After 1 generated token, total = 262,144 == max_ctx -> sequence finishes cleanly with "length"!
    CHECK(req->state == d2c::SeqState::Finished);
    CHECK(req->finish_reason == "length");
    CHECK(req->output_tokens.size() == 1);
    std::printf("  [256k_paged_kv_radix] 262,144-tok (8,192 blocks) prefix hit + K-isolation + boundary PASS\n");
    return 0;
}

int test_multilevel_prefix_and_namespace() {
    // 1. Multi-level 256K checkpoint positions (8K, 16K, 32K, 64K, 128K, 192K + final aligned)
    auto lv = d2c::Dory2HybridCacheManager::multi_level_checkpoint_positions(262144);
    CHECK(lv.size() == 7);
    CHECK(lv[0] == 8192 && lv[1] == 16384 && lv[2] == 32768 && lv[3] == 65536 &&
          lv[4] == 131072 && lv[5] == 196608 && lv[6] == 262080);

    // 2. Split-K namespace separation
    uint64_t ns_full = d2c::Dory2HybridCacheManager::split_k_namespace(0, 0, 4);
    uint64_t ns_sk1  = d2c::Dory2HybridCacheManager::split_k_namespace(0, 1, 4);
    uint64_t ns_sk2  = d2c::Dory2HybridCacheManager::split_k_namespace(0, 2, 4);
    CHECK(ns_full == 0);
    CHECK(ns_sk1 != ns_full && ns_sk2 != ns_full && ns_sk1 != ns_sk2);

    // 3. Publish-after-save 2-phase GDP checkpoint: reserved slot MUST NOT be visible until published!
    auto cfg = d2c::Dory2Config::official_4b_default();
    d2c::Dory2HybridCacheManager cm;
    cm.init(cfg, d2c::KvPrecision::FP8_E4M3, d2c::RecurrentKvCacheMode::LastLoop, 4, 64, 2, 4, 8);
    std::vector<int32_t> toks(256);
    for (int i = 0; i < 256; ++i) toks[i] = 1000 + i;
    std::vector<int32_t> blks;
    for (int b = 0; b < 8; ++b) blks.push_back(cm.alloc_kv_block());

    int32_t cid = cm.reserve_gdp_checkpoint_slot();
    CHECK(cid >= 0);
    auto m_before = cm.match_prefix(toks, 4, ns_full, 1, false);
    CHECK(m_before.matched_tokens == 0); // Not yet published!

    cm.publish_gdp_checkpoint(cid, toks, blks, 192, 4, ns_full);
    auto m_after = cm.match_prefix(toks, 4, ns_full, 1, false);
    CHECK(m_after.matched_tokens == 192);
    CHECK(m_after.gdp_checkpoint_slot == cid);
    cm.release_kv_blocks(m_after.kv_block_ids);

    // Split-K namespace must NOT collide with full-K checkpoint!
    auto m_sk = cm.match_prefix(toks, 4, ns_sk1, 1, false);
    CHECK(m_sk.matched_tokens == 0);
    cm.release_kv_blocks(blks);

    std::printf("  [multilevel_prefix] 256K multi-level + publish-after-save + Split-K ns PASS\n");
    return 0;
}

int test_prompt_lookup_index() {
    d2c::PromptLookupIndex idx;
    std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
    idx.init(prompt);
    // Suffix is (10, 20, 30), matches earlier occurrence ending at index 2 -> proposes {40, 50, 60, 70}
    auto d = idx.propose(4);
    CHECK(d.size() == 4);
    CHECK(d[0] == 40 && d[1] == 50 && d[2] == 60 && d[3] == 70);
    // Pushing 40 advances suffix to (20, 30, 40) -> proposes {50, 60, 70, 80}
    idx.push(40);
    auto d2 = idx.propose(4);
    CHECK(d2.size() == 4);
    CHECK(d2[0] == 50 && d2[1] == 60 && d2[2] == 70 && d2[3] == 80);
    // Non-matching suffix returns empty
    idx.push(999);
    CHECK(idx.propose(4).empty());
    std::printf("  [prompt_lookup_index] O(1) 3-gram exact lookup + push + miss PASS\n");
    return 0;
}

int test_issue17_18_split_k_prefix_and_adaptive_chunk() {
    auto cfg = d2c::Dory2Config::official_4b_default();
    d2c::Dory2HybridCacheManager cm;
    cm.init(cfg, d2c::KvPrecision::FP8_E4M3, d2c::RecurrentKvCacheMode::LastLoop,
            /*max_loops=*/4, /*num_kv_blocks=*/1024, /*num_gdp_slots=*/8, /*num_gdp_ckpts=*/16, /*host_swap=*/64);
    d2c::MultiLoraRegistry lora;
    lora.init(cfg, 64ULL * 1024 * 1024);

    // 1. Multi-level checkpoint capping for Split-K (4K & 16K)
    auto cp4k = d2c::Dory2HybridCacheManager::multi_level_checkpoint_positions_capped(4096, 3840);
    CHECK(cp4k.size() == 1 && cp4k[0] == 3840);
    auto cp16k = d2c::Dory2HybridCacheManager::multi_level_checkpoint_positions_capped(16384, 16128);
    CHECK(cp16k.size() == 2 && cp16k[0] == 8192 && cp16k[1] == 16128);

    // 2. Split-K Prefix Cache sharing across K=1->4, K=1->2, K=1 with ZERO K=4 pollution + Adaptive 4K chunking!
    d2c::Dory2Scheduler sched;
    d2c::SchedulerConfig scfg;
    scfg.max_active_seqs = 4;
    scfg.max_step_tokens = 4096;
    scfg.interactive_prefill_chunk = 512;
    scfg.max_ctx = 16384;
    scfg.max_loops = 4;
    scfg.enable_prefix_cache = true;
    scfg.enable_cross_k_prefix_cache = false;
    sched.init(scfg, &cm, &lora);

    std::vector<int32_t> p4k(4096);
    for (int i = 0; i < 4096; ++i) p4k[i] = 500 + (i % 10000);

    // Turn 1 (cold): Split-K 1->4, tail=256 (uncontested -> Issue #17 schedules all 4096 tokens in 1 step!)
    auto r1 = std::make_shared<d2c::SequenceRequest>();
    r1->prompt_tokens = p4k;
    r1->sampling.num_loops = 4;
    r1->sampling.max_tokens = 1;
    r1->prefill_loops = 1;
    r1->prefill_tail_tokens = 256;
    sched.submit(r1);
    auto pl1 = sched.schedule_next_step();
    CHECK(pl1.slices.size() == 1);
    CHECK(pl1.slices[0].num_tokens == 4096); // uncontested single-chunk 4K prefill!
    CHECK(r1->cached_prefix_tokens == 0);
    CHECK(r1->pending_ckpt_positions.size() == 1 && r1->pending_ckpt_positions[0] == 3840);
    sched.on_step_complete(pl1, {42}, {2});
    CHECK(r1->state == d2c::SeqState::Finished);

    // Turn 2 (warm): Split-K 1->4 hits 3840 cached tokens, computes ONLY 256 tail tokens!
    auto r2 = std::make_shared<d2c::SequenceRequest>();
    r2->prompt_tokens = p4k;
    r2->sampling.num_loops = 4;
    r2->sampling.max_tokens = 1;
    r2->prefill_loops = 1;
    r2->prefill_tail_tokens = 256;
    sched.submit(r2);
    auto pl2 = sched.schedule_next_step();
    CHECK(pl2.slices.size() == 1);
    CHECK(r2->cached_prefix_tokens == 3840);
    CHECK(r2->matched_prefix_loops == 1);
    CHECK(pl2.slices[0].start_pos == 3840 && pl2.slices[0].num_tokens == 256);
    CHECK(r2->prefill_ckpt_saved);
    sched.on_step_complete(pl2, {42}, {2});

    // Turn 3 (warm, different target K=2): Split-K 1->2 hits the EXACT same 3840 cached prefix!
    auto r3 = std::make_shared<d2c::SequenceRequest>();
    r3->prompt_tokens = p4k;
    r3->sampling.num_loops = 2;
    r3->sampling.max_tokens = 1;
    r3->prefill_loops = 1;
    r3->prefill_tail_tokens = 256;
    sched.submit(r3);
    auto pl3 = sched.schedule_next_step();
    CHECK(r3->cached_prefix_tokens == 3840);
    CHECK(pl3.slices[0].num_tokens == 256);
    sched.on_step_complete(pl3, {42}, {2});

    // Turn 4 (normal full-K=1): ALSO hits the exact same 3840 pure-K1 prefix!
    auto r4 = std::make_shared<d2c::SequenceRequest>();
    r4->prompt_tokens = p4k;
    r4->sampling.num_loops = 1;
    r4->sampling.max_tokens = 1;
    sched.submit(r4);
    auto pl4 = sched.schedule_next_step();
    CHECK(r4->cached_prefix_tokens == 3840);
    CHECK(r4->matched_prefix_loops == 1 && !r4->cross_k_matched);
    sched.on_step_complete(pl4, {42}, {2});

    // Turn 5 (normal full-K=4): MUST NOT hit K=1 cache (ZERO contamination of pure K=4!)
    auto r5 = std::make_shared<d2c::SequenceRequest>();
    r5->prompt_tokens = p4k;
    r5->sampling.num_loops = 4;
    r5->sampling.max_tokens = 4;
    sched.submit(r5);
    auto pl5 = sched.schedule_next_step();
    CHECK(r5->cached_prefix_tokens == 0);
    CHECK(pl5.slices[0].num_tokens == 4096);
    sched.on_step_complete(pl5, {42}, {2});
    CHECK(r5->state == d2c::SeqState::Running); // Now in Decode phase!

    // Turn 6 (contested step while r5 is decoding): interactive prefill throttles to 512 tokens to protect ITL!
    std::vector<int32_t> p4k_other(4096);
    for (int i = 0; i < 4096; ++i) p4k_other[i] = 9000 + i;
    auto r6 = std::make_shared<d2c::SequenceRequest>();
    r6->prompt_tokens = p4k_other;
    r6->sampling.num_loops = 2;
    r6->sampling.max_tokens = 1;
    sched.submit(r6);
    auto pl6 = sched.schedule_next_step();
    CHECK(pl6.slices.size() == 2);
    CHECK(pl6.slices[0].is_decode && pl6.slices[0].seq == r5);
    CHECK(!pl6.slices[1].is_decode && pl6.slices[1].seq == r6 && pl6.slices[1].num_tokens == 512);
    sched.cancel(r5->id);
    sched.cancel(r6->id);

    // 3. Turn 7: Multi-turn extension (4200 tokens) in Split-K 1->4 hits 3840 and schedules next ckpt at 3904 <= 3944!
    std::vector<int32_t> p4200 = p4k;
    for (int i = 0; i < 104; ++i) p4200.push_back(20000 + i);
    auto r7 = std::make_shared<d2c::SequenceRequest>();
    r7->prompt_tokens = p4200;
    r7->sampling.num_loops = 4;
    r7->sampling.max_tokens = 1;
    r7->prefill_loops = 1;
    r7->prefill_tail_tokens = 256;
    sched.submit(r7);
    auto pl7 = sched.schedule_next_step();
    CHECK(r7->cached_prefix_tokens == 3840);
    CHECK(r7->pending_ckpt_positions.size() == 1 && r7->pending_ckpt_positions[0] == 3904);
    sched.on_step_complete(pl7, {42}, {2});

    // 4. Opt-in Cross-K prefix reuse in LastLoop mode (without polluting target K namespace!)
    d2c::Dory2HybridCacheManager cm2;
    cm2.init(cfg, d2c::KvPrecision::FP8_E4M3, d2c::RecurrentKvCacheMode::LastLoop, 4, 256, 4, 8, 16);
    d2c::Dory2Scheduler sched2;
    scfg.enable_cross_k_prefix_cache = true;
    sched2.init(scfg, &cm2, &lora);
    std::vector<int32_t> p256(256);
    for (int i = 0; i < 256; ++i) p256[i] = 100 + i;
    auto c1 = std::make_shared<d2c::SequenceRequest>();
    c1->prompt_tokens = p256;
    c1->sampling.num_loops = 2;
    c1->sampling.max_tokens = 1;
    sched2.submit(c1);
    auto cp1 = sched2.schedule_next_step();
    sched2.on_step_complete(cp1, {42}, {2});

    auto c2 = std::make_shared<d2c::SequenceRequest>();
    c2->prompt_tokens = p256;
    c2->sampling.num_loops = 4;
    c2->sampling.max_tokens = 1;
    sched2.submit(c2);
    auto cp2 = sched2.schedule_next_step();
    CHECK(c2->cached_prefix_tokens == 192);
    CHECK(c2->matched_prefix_loops == 2 && c2->cross_k_matched);
    CHECK(c2->pending_ckpt_positions.empty());
    sched2.on_step_complete(cp2, {42}, {2});
    // Pure K=4 namespace must remain unpolluted!
    auto strict_k4 = cm2.match_prefix(p256, 4, 0, 1, false);
    CHECK(strict_k4.matched_tokens == 0);

    std::printf("  [issue17_18_split_k_adaptive] Split-K prefix cache + K-isolation + adaptive 4K chunk + opt-in cross-K PASS\n");
    return 0;
}

int main() {
    if (test_config_and_loop_math() != 0) return 1;
    if (test_hybrid_cache_and_namespace_isolation() != 0) return 1;
    if (test_multi_lora_and_mixed_k_scheduler() != 0) return 1;
    if (test_safetensors_roundtrip() != 0) return 1;
    if (test_tokenizer_and_chat_template() != 0) return 1;
    if (test_fp8_e4m3_and_http_helpers() != 0) return 1;
    if (test_adaptive_draft_and_continuous_batching() != 0) return 1;
    if (test_http_l2_host_swap_preemption() != 0) return 1;
    if (test_256k_paged_kv_and_radix_prefix() != 0) return 1;
    if (test_multilevel_prefix_and_namespace() != 0) return 1;
    if (test_prompt_lookup_index() != 0) return 1;
    if (test_issue17_18_split_k_prefix_and_adaptive_chunk() != 0) return 1;
    std::printf("d2c-tests: ALL 12 SUITES PASSED\n");
    return 0;
}

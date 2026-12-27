#include "d2c/http_server.hpp"
#include <iostream>
#include <stdexcept>

static void print_usage() {
    std::cout << "d2c-server generate DIR --prompt TEXT [--max-tokens 128] [--loops 2]\n"
              << "d2c-server serve (DIR | --mock) [--port 8080] [--lora NAME=PEFT_DIR]\n"
              << "  [--precision q5h|bf16|fp8|nvfp4|q5h_hq] [--kv-precision fp8|bf16|q4h]\n"
              << "  [--kv-mode last_loop|per_loop]\n"
              << "  [--ctx 16384] [--max-batch 8] [--max-loops 4]\n"
              << "  [--prefill-loops 0] [--prefill-tail-tokens 0]\n"
              << "  [--no-prefix-cache] [--prefill-chunk N] [--loop-draft] [--adaptive-draft] [--prompt-lookup]\n"
              << "Experimental. Local use only. Never expose this server to the internet.\n";
}

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        print_usage();
        return 0;
    }
    std::string cmd = argv[1];
    try {
        if (cmd == "serve" || cmd == "generate") {
            int tokens = 128, loops = 2;
            std::string prompt;
            d2c::ServerConfig scfg;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                auto next_val = [&](const char* flag) -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                    return argv[++i];
                };
                if (i == 2 && !a.starts_with("-")) scfg.model_dir = a;
                else if (cmd == "generate" && a == "--prompt") prompt = next_val("--prompt");
                else if (cmd == "generate" && a == "--loops") loops = std::stoi(next_val("--loops"));
                else if (cmd == "generate" && a == "--max-tokens") tokens = std::stoi(next_val("--max-tokens"));
                else if (a == "--no-prefix-cache") scfg.enable_prefix_cache = false;
                else if (a == "--prefill-chunk") scfg.prefill_chunk = std::stoi(next_val("--prefill-chunk"));
                else if (a == "--prompt-lookup") scfg.enable_prompt_lookup = true;
                else if (cmd == "serve" && a == "--lora") {
                    const auto value = next_val("--lora");
                    const auto eq = value.find('=');
                    if (eq == std::string::npos || !eq || eq + 1 == value.size() ||
                        !scfg.adapters.emplace(value.substr(0, eq), value.substr(eq + 1)).second)
                        throw std::runtime_error("Expected --lora NAME=PEFT_DIR with a unique name");
                }
                else if (a == "--model") scfg.model_dir = next_val("--model");
                else if (a == "--model-id") scfg.model_id = next_val("--model-id");
                else if (a == "--mock") scfg.mock_mode = true;
                else if (a == "--host") scfg.host = next_val("--host");
                else if (a == "--port") scfg.port = std::stoi(next_val("--port"));
                else if (a == "--precision") scfg.weight_prec = d2c::parse_weight_precision(next_val("--precision"));
                else if (a == "--kv-precision") scfg.kv_prec = d2c::parse_kv_precision(next_val("--kv-precision"));
                else if (a == "--kv-mode") scfg.kv_mode = d2c::parse_kv_mode(next_val("--kv-mode"));
                else if (a == "--ctx" || a == "--max-ctx") scfg.max_ctx = std::stoi(next_val("--max-ctx"));
                else if (a == "--max-seqs" || a == "--max-batch") scfg.max_batch = std::stoi(next_val("--max-batch"));
                else if (a == "--max-loops") scfg.max_loops = std::stoi(next_val("--max-loops"));
                else if (a == "--sm75-fp16") scfg.sm75_fp16 = true;
                else if (a == "--loop-draft") scfg.default_loop_draft = true;
                else if (a == "--adaptive-draft") scfg.adaptive_draft = true;
                else if (a == "--spec-tokens") scfg.default_spec_tokens = std::stoi(next_val("--spec-tokens"));
                else if (a == "--prefill-loops") scfg.prefill_loops = std::stoi(next_val("--prefill-loops"));
                else if (a == "--prefill-tail-tokens") scfg.prefill_tail_tokens = std::stoi(next_val("--prefill-tail-tokens"));
                else if (a == "--host-swap") scfg.enable_host_swap = true;
                else if (a == "--no-host-swap") scfg.enable_host_swap = false;
                else if (a == "--kv-blocks") scfg.kv_blocks_override = std::stoi(next_val("--kv-blocks"));
                else throw std::runtime_error("Unknown option: " + a);
            }
            if (scfg.mock_mode && !scfg.adapters.empty()) throw std::runtime_error("--lora requires a CUDA model");
            if (scfg.mock_mode != scfg.model_dir.empty()) throw std::runtime_error("Choose --model DIR or --mock");
            if (scfg.max_loops < 1 || scfg.max_loops > 4 || scfg.max_batch < 1 || scfg.max_ctx < 2 ||
                scfg.max_ctx > 262144 || scfg.port < 1 || scfg.port > 65535 || scfg.prefill_tail_tokens < 0 ||
                scfg.prefill_chunk < 0 || scfg.prefill_loops < 0 || scfg.prefill_loops > scfg.max_loops) throw std::runtime_error("Invalid server limits");
            if (cmd == "generate") {
                if (prompt.empty() || tokens < 1 || loops < 1 || loops > scfg.max_loops) throw std::runtime_error("Expected a prompt, positive token limit and valid loop count");
                scfg.max_batch = 1;
                d2c::HttpServer engine(scfg);
                engine.init();
                std::cout << engine.generate(prompt, loops, tokens) << "\n";
                return 0;
            }
            std::cerr << "Experimental, unauthenticated server. Never expose to the internet.\n";
            d2c::HttpServer srv(scfg);
            srv.init();
            return srv.run();
        }
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

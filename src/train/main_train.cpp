#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "d2c/config.hpp"
#include "d2c/tokenizer.hpp"
#include "d2c/train/adapter.hpp"
#include "d2c/train/dataset.hpp"
#include "d2c/train/train_config.hpp"
#include "d2c/train/trainer_cuda.hpp"

using namespace d2c;
using namespace d2c::train;

namespace {

void print_usage() {
    std::cout <<
R"(d2c-train — Pure C++20/CUDA QLoRA SFT & Prefix-Sharing DPO Trainer for Dory 2.0-4B

Usage:
  d2c-train [options]

Model & Data:
  --model-dir <path>              Model safetensors directory (BF16 or official NVFP4-3p5gb)
  --tokenizer-dir <path>          Tokenizer directory (defaults to --model-dir)
  --dataset <path>                Training JSONL file (SFT messages/prompt-completion or DPO pairs)
  --eval-dataset <path>           Optional validation JSONL file
  --output <path>                 Output adapter .d2ca path (default: output/dory2_lora.d2ca)
  --export-peft <dir>             Export HF PEFT / d2c-server compatible adapter_model.safetensors dir
  --resume-adapter <path>         Resume training from .d2ca (+ .d2co optimizer state)
  --metrics-jsonl <path>          Write per-step JSONL metrics

Objective & Quantization:
  --objective <sft|dpo|simpo|apo-zero|apo-down>  (default: sft)
  --precision <nvfp4|q5h|q5h_hq|q4h|fp8|bf16>    Frozen base precision (default: nvfp4)
  --loops <1..4>                  Fixed recurrent loops K (default: 1)
  --loops-range <min..max>        Elastic K training range (e.g. 1..4)
  --dpo-beta <float>              DPO/SimPO/APO beta (default: 0.1)
  --dpo-label-smoothing <float>   DPO/SimPO label smoothing (default: 0.0)
  --dpo-sft-weight <float>        RPO NLL weight on chosen response (default: 0.0)
  --simpo-gamma <float>           SimPO target margin gamma (default: 0.5)
  --kl-beta <float>               Unified KL penalty beta (default: 0.0)
  --kl-type <k3|k2|k1>            KL estimator (default: k3)
  --kl-clip <float>               KL log-ratio clamp (default: 4.0)
  --precompute-ref                Precompute frozen reference logps once before step 1 (faster DPO/KL!)
  --no-tree-pack                  Disable Auto Shared-Prefix Tree SFT packing

LoRA & Optimization:
  --lora-rank <int>               LoRA rank r (default: 16)
  --lora-alpha <float>            LoRA alpha (default: 32)
  --lora-dropout <float>          LoRA dropout (default: 0.0)
  --rslora                        Use rank-stabilized scaling alpha / sqrt(r)
  --target-modules <list>         all | attention | gdp | mlp | comma list
  --layers-to-transform <spec>    e.g. "all", "14-37", "0,5,14-37"
  --max-seq-len <int>             Max sequence length (default: 4096)
  --micro-batch-tokens <int>      Token budget per packed SFT micro-batch (default: 4096)
  --grad-accum <int>              Gradient accumulation micro-batches (default: 4)
  --max-steps <int>               Max optimizer steps (default: 200)
  --epochs <int>                  Max epochs if --max-steps=0 (default: 1)
  --lr <float>                    Peak learning rate (default: 2e-4)
  --min-lr-ratio <float>          Cosine min LR ratio (default: 0.1)
  --lr-scheduler <cosine|wsd>     LR scheduler (default: cosine)
  --warmup-steps <int>            Warmup steps (default: 10)
  --weight-decay <float>          AdamW weight decay (default: 0.01)
  --max-grad-norm <float>         Global gradient clip norm (default: 1.0)
  --enable-thinking               Enable <think> mode in chat template
  --train-all-turns               Train all assistant turns in multi-turn SFT
  --seed <int>                    RNG seed (default: 42)
  --save-every <int>              Save checkpoint every N steps (default: 100)
  --eval-every <int>              Run eval every N steps (default: 0)
  --log-every <int>               Log every N steps (default: 1)

Diagnostics:
  --vram-plan                     Print analytical VRAM plan and exit (works on CPU)
  --selftest                      Run CUDA backward kernel parity self-test vs CPU math_ref
)";
}

WeightPrecision parse_precision(const std::string& s) {
    if (s == "nvfp4" || s == "NVFP4") return WeightPrecision::OfficialMixedNvfp4;
    if (s == "q5h" || s == "Q5H") return WeightPrecision::Q5H;
    if (s == "q5h_hq" || s == "Q5H_HQ") return WeightPrecision::Q5H_HQ;
    if (s == "q4h" || s == "Q4H") return WeightPrecision::Q4H;
    if (s == "fp8" || s == "FP8") return WeightPrecision::FP8;
    if (s == "bf16" || s == "BF16") return WeightPrecision::BF16;
    throw std::runtime_error("Unknown --precision: " + s);
}

LrScheduler parse_sched(const std::string& s) {
    if (s == "cosine") return LrScheduler::Cosine;
    if (s == "wsd") return LrScheduler::Wsd;
    throw std::runtime_error("Unknown --lr-scheduler: " + s + " (expected cosine|wsd)");
}

void append_metrics_jsonl(const std::string& path, const StepMetrics& m) {
    if (path.empty()) return;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(path, std::ios::app);
    ofs << "{\"step\":" << m.step
        << ",\"num_loops\":" << m.num_loops
        << ",\"loss\":" << std::fixed << std::setprecision(6) << m.loss
        << ",\"kl_loss\":" << m.kl_loss
        << ",\"reward_margin\":" << m.reward_margin
        << ",\"reward_acc\":" << m.reward_acc
        << ",\"grad_norm\":" << m.grad_norm
        << ",\"lr\":" << std::scientific << m.lr << std::fixed
        << ",\"tokens\":" << m.tokens
        << ",\"effective_tokens\":" << m.effective_tokens
        << ",\"step_ms\":" << std::setprecision(2) << m.step_ms
        << ",\"tok_per_sec\":" << m.tok_per_sec
        << ",\"eff_tok_per_sec\":" << m.eff_tok_per_sec
        << ",\"vram_gib\":" << std::setprecision(3) << m.vram_gib << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        TrainConfig cfg;
        cfg.output_path = "output/dory2_lora.d2ca";
        bool vram_plan_only_unused = false;
        (void)vram_plan_only_unused;
        bool run_selftest = false;
        bool run_grad_check = false;
        bool auto_tree_pack = true;
        std::string target_mod_spec = "all";
        std::string layers_spec = "all";

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
                return argv[++i];
            };
            if (arg == "-h" || arg == "--help") { print_usage(); return 0; }
            else if (arg == "--model-dir") cfg.model_dir = next();
            else if (arg == "--tokenizer-dir") cfg.tokenizer_dir = next();
            else if (arg == "--dataset") cfg.dataset_path = next();
            else if (arg == "--eval-dataset") cfg.eval_dataset_path = next();
            else if (arg == "--output") cfg.output_path = next();
            else if (arg == "--export-peft") cfg.export_peft_dir = next();
            else if (arg == "--resume-adapter") cfg.resume_adapter = next();
            else if (arg == "--metrics-jsonl") cfg.metrics_jsonl_path = next();
            else if (arg == "--objective") cfg.objective = parse_train_objective(next());
            else if (arg == "--precision") cfg.base_precision = parse_precision(next());
            else if (arg == "--loops") { cfg.train_loops_min = cfg.train_loops_max = std::stoi(next()); }
            else if (arg == "--loops-range") {
                std::string s = next();
                auto pos = s.find("..");
                if (pos == std::string::npos) {
                    cfg.train_loops_min = cfg.train_loops_max = std::stoi(s);
                } else {
                    cfg.train_loops_min = std::stoi(s.substr(0, pos));
                    cfg.train_loops_max = std::stoi(s.substr(pos + 2));
                }
            }
            else if (arg == "--dpo-beta") cfg.dpo_beta = std::stof(next());
            else if (arg == "--dpo-label-smoothing") cfg.dpo_label_smoothing = std::stof(next());
            else if (arg == "--dpo-sft-weight") cfg.dpo_sft_weight = std::stof(next());
            else if (arg == "--simpo-gamma") cfg.simpo_gamma = std::stof(next());
            else if (arg == "--kl-beta") { cfg.kl_beta = std::stof(next()); cfg.kl_ref = KlRefMode::Online; }
            else if (arg == "--kl-type") cfg.kl_type = d2c::train::parse_kl_type(next());
            else if (arg == "--kl-clip") cfg.kl_clip = std::stof(next());
            else if (arg == "--precompute-ref") cfg.precompute_ref = true;
            else if (arg == "--no-tree-pack") auto_tree_pack = false;
            else if (arg == "--lora-rank") cfg.lora_rank = std::stoi(next());
            else if (arg == "--lora-alpha") cfg.lora_alpha = std::stof(next());
            else if (arg == "--lora-dropout") cfg.lora_dropout = std::stof(next());
            else if (arg == "--rslora") cfg.use_rslora = true;
            else if (arg == "--target-modules") target_mod_spec = next();
            else if (arg == "--layers-to-transform") layers_spec = next();
            else if (arg == "--max-seq-len") cfg.max_seq_len = std::stoi(next());
            else if (arg == "--micro-batch-tokens") cfg.micro_batch_tokens = std::stoi(next());
            else if (arg == "--grad-accum") cfg.grad_accum_steps = std::stoi(next());
            else if (arg == "--max-steps") { cfg.max_steps = std::stoi(next()); cfg.max_steps_explicit = true; }
            else if (arg == "--epochs") cfg.epochs = std::stoi(next());
            else if (arg == "--lr") cfg.learning_rate = std::stof(next());
            else if (arg == "--min-lr-ratio") cfg.min_lr_ratio = std::stof(next());
            else if (arg == "--lr-scheduler") cfg.lr_scheduler = parse_sched(next());
            else if (arg == "--warmup-steps") cfg.warmup_steps = std::stoi(next());
            else if (arg == "--weight-decay") cfg.weight_decay = std::stof(next());
            else if (arg == "--max-grad-norm") cfg.max_grad_norm = std::stof(next());
            else if (arg == "--enable-thinking") cfg.enable_thinking_template = true;
            else if (arg == "--train-all-turns") cfg.train_all_assistant_turns = true;
            else if (arg == "--seed") cfg.seed = static_cast<uint64_t>(std::stoull(next()));
            else if (arg == "--save-every") cfg.save_every = std::stoi(next());
            else if (arg == "--eval-every") cfg.eval_every = std::stoi(next());
            else if (arg == "--log-every") cfg.log_every = std::stoi(next());
            else if (arg == "--vram-plan") cfg.vram_plan_only = true;
            else if (arg == "--selftest") run_selftest = true;
            else if (arg == "--check-grad") run_grad_check = true;
            else throw std::runtime_error("Unknown option: " + arg);
        }

        Dory2Config mcfg = Dory2Config::official_4b_default();
        if (!cfg.model_dir.empty() && std::filesystem::exists(cfg.model_dir + "/config.json")) {
            mcfg = Dory2Config::load_from_dir(cfg.model_dir);
        }
        cfg.lora_targets = parse_lora_target_modules(target_mod_spec);
        cfg.layers_to_transform = parse_layers_spec(layers_spec, mcfg.num_hidden_layers);

        if (cfg.vram_plan_only) {
            auto plan = estimate_train_vram(mcfg, cfg);
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            std::cout << "=== d2c-train Analytical VRAM Plan ===\n"
                      << "  Base precision:   " << weight_precision_name(cfg.base_precision) << "\n"
                      << "  Objective:        " << train_objective_name(cfg.objective) << "\n"
                      << "  Loops K:          " << cfg.train_loops_min << ".." << cfg.train_loops_max << "\n"
                      << "  Micro-batch tok:  " << cfg.micro_batch_tokens << "\n"
                      << "  LoRA rank/alpha:  r=" << cfg.lora_rank << ", alpha=" << cfg.lora_alpha
                      << " (" << std::fixed << std::setprecision(2) << (plan.trainable_params / 1e6) << "M params)\n"
                      << "  Base weights:     " << (plan.base_weights_bytes / kGiB) << " GiB\n"
                      << "  LoRA+Opt (FP32):  " << ((plan.lora_weights_bytes + plan.lora_opt_grad_bytes) / kGiB) << " GiB\n"
                      << "  Layer ckpts:      " << (plan.act_ckpt_bytes / kGiB) << " GiB\n"
                      << "  Workspaces/CE:    " << (plan.scratch_bytes / kGiB) << " GiB\n"
                      << "  TOTAL ESTIMATED:  " << (plan.total_bytes / kGiB) << " GiB\n";
            return 0;
        }

#if !D2C_USE_CUDA
        (void)run_selftest;
        (void)auto_tree_pack;
        std::cerr << "[d2c-train] Built with D2C_CUDA=OFF. Only --vram-plan is available on CPU.\n";
        return 1;
#else
        if (run_selftest) {
            CudaTrainer trainer;
            return trainer.run_cuda_grad_parity_selftest() == 0 ? 0 : 1;
        }
        if (run_grad_check) {
            if (cfg.model_dir.empty()) throw std::runtime_error("--check-grad requires --model-dir");
            CudaTrainer trainer;
            trainer.init(mcfg, cfg);
            int fail = trainer.run_full_model_grad_check(cfg.train_loops_min);
            if (cfg.train_loops_max > cfg.train_loops_min) {
                fail += trainer.run_full_model_grad_check(cfg.train_loops_max);
            }
            return fail == 0 ? 0 : 1;
        }

        if (cfg.model_dir.empty() || cfg.dataset_path.empty()) {
            print_usage();
            return 1;
        }
        if (cfg.tokenizer_dir.empty()) cfg.tokenizer_dir = cfg.model_dir;

        // 1. Load pure C++20 BPE tokenizer
        Tokenizer tok;
        std::string tok_path = cfg.tokenizer_dir;
        if (std::filesystem::is_directory(tok_path)) {
            tok_path = (std::filesystem::path(tok_path) / "tokenizer.json").string();
        }
        tok.load_hf_json(tok_path);
        std::cout << "[d2c-train] Loaded tokenizer from " << tok_path
                  << " (vocab=" << tok.vocab_size() << ")\n";

        // 2. Load & pack dataset
        std::vector<PackedSftBatch> sft_batches, eval_sft_batches;
        std::vector<PrefixSharedDpoItem> dpo_items;

        if (cfg.objective == TrainObjective::SFT) {
            auto examples = load_sft_jsonl(cfg.dataset_path, tok, cfg.max_seq_len,
                                           cfg.train_all_assistant_turns, cfg.enable_thinking_template);
            sft_batches = pack_sft_samples(examples, cfg.micro_batch_tokens,
                                           auto_tree_pack ? cfg.max_prefix_branches : 1,
                                           cfg.min_shared_prefix);
            size_t raw_tok = 0, pack_tok = 0;
            for (const auto& ex : examples) raw_tok += ex.input_ids.size();
            for (const auto& b : sft_batches) pack_tok += b.input_ids.size();
            std::cout << "[d2c-train] SFT dataset: " << examples.size() << " examples -> "
                      << sft_batches.size() << " packed micro-batches"
                      << " (raw_tok=" << raw_tok << ", packed_tok=" << pack_tok
                      << ", savings=" << std::fixed << std::setprecision(1)
                      << (raw_tok > 0 ? 100.0 * (1.0 - double(pack_tok) / raw_tok) : 0.0) << "%)\n";
            if (!cfg.eval_dataset_path.empty()) {
                auto ev = load_sft_jsonl(cfg.eval_dataset_path, tok, cfg.max_seq_len,
                                         cfg.train_all_assistant_turns, cfg.enable_thinking_template);
                eval_sft_batches = pack_sft_samples(ev, cfg.micro_batch_tokens, 1, cfg.min_shared_prefix);
            }
        } else {
            auto pairs = load_dpo_jsonl(cfg.dataset_path, tok, cfg.max_seq_len, cfg.enable_thinking_template);
            size_t naive_tok = 0, shared_tok = 0;
            for (const auto& p : pairs) {
                auto item = build_prefix_shared_dpo(p, cfg.max_seq_len);
                naive_tok += static_cast<size_t>(2 * item.prefix_len + item.chosen_len + item.rejected_len);
                shared_tok += item.packed_ids.size();
                dpo_items.push_back(std::move(item));
            }
            std::cout << "[d2c-train] " << train_objective_name(cfg.objective) << " dataset: " << dpo_items.size()
                      << " preference pairs (Prefix-Sharing tokens=" << shared_tok
                      << " vs naive=" << naive_tok << ", savings="
                      << std::fixed << std::setprecision(1)
                      << (naive_tok > 0 ? 100.0 * (1.0 - double(shared_tok) / naive_tok) : 0.0) << "%)\n";
        }

        // 3. Initialize CUDA QLoRA trainer
        CudaTrainer trainer;
        trainer.init(mcfg, cfg);

        // Optional --precompute-ref: precompute frozen LoRA-OFF reference logps ONCE before step 1!
        if (cfg.precompute_ref) {
            if (cfg.train_loops_min != cfg.train_loops_max) {
                std::cerr << "[d2c-train] Note: --precompute-ref disabled under Elastic-K ("
                          << cfg.train_loops_min << ".." << cfg.train_loops_max << "); using online ref.\n";
            } else {
                auto tr0 = std::chrono::steady_clock::now();
                if (cfg.objective == TrainObjective::SFT && cfg.kl_beta > 0.0f) {
                    trainer.precompute_sft_ref_logps(sft_batches, cfg.train_loops_min);
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                    std::cout << "[d2c-train] Precomputed frozen reference logps for " << sft_batches.size()
                              << " SFT micro-batches in " << std::fixed << std::setprecision(0) << ms << " ms\n";
                } else if (cfg.objective != TrainObjective::SFT &&
                           (cfg.objective != TrainObjective::SimPO || cfg.kl_beta > 0.0f)) {
                    trainer.precompute_dpo_ref_logps(dpo_items, cfg.train_loops_min);
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                    std::cout << "[d2c-train] Precomputed frozen reference logps for " << dpo_items.size()
                              << " preference pairs in " << std::fixed << std::setprecision(0) << ms << " ms\n";
                }
            }
        }

        uint64_t start_step = 0;
        if (!cfg.resume_adapter.empty()) {
            std::string err;
            if (!trainer.load_checkpoint(cfg.resume_adapter, &start_step, &err)) {
                throw std::runtime_error("Resume failed: " + err);
            }
            std::cout << "[d2c-train] Resumed from " << cfg.resume_adapter << " at step " << start_step << "\n";
        }

        const size_t n_micro = (cfg.objective == TrainObjective::SFT) ? sft_batches.size() : dpo_items.size();
        if (n_micro == 0) throw std::runtime_error("Empty training dataset!");

        int total_steps = cfg.max_steps;
        if (!cfg.max_steps_explicit || total_steps <= 0) {
            total_steps = std::max(1, static_cast<int>((n_micro * cfg.epochs + cfg.grad_accum_steps - 1) / cfg.grad_accum_steps));
        }

        std::mt19937 rng(cfg.seed + 1337);
        std::vector<size_t> order(n_micro);
        for (size_t i = 0; i < n_micro; ++i) order[i] = i;
        size_t cursor = 0;

        auto next_micro_idx = [&]() -> size_t {
            if (cursor == 0 || cursor >= order.size()) {
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            return order[cursor++];
        };

        std::cout << "[d2c-train] Starting " << train_objective_name(cfg.objective) << " training for "
                  << total_steps << " steps (grad_accum=" << cfg.grad_accum_steps
                  << ", K=" << cfg.train_loops_min << ".." << cfg.train_loops_max
                  << ", lr=" << std::scientific << std::setprecision(2) << cfg.learning_rate
                  << std::defaultfloat << ")\n";

        const float loss_scale = 1.0f / static_cast<float>(cfg.grad_accum_steps);

        for (int step = static_cast<int>(start_step) + 1; step <= total_steps; ++step) {
            auto t0 = std::chrono::steady_clock::now();
            trainer.zero_grad();

            int num_loops = cfg.train_loops_min;
            if (cfg.train_loops_max > cfg.train_loops_min) {
                std::uniform_int_distribution<int> kd(cfg.train_loops_min, cfg.train_loops_max);
                num_loops = kd(rng);
            }

            double loss_acc = 0.0, kl_acc = 0.0, margin_acc = 0.0, acc_acc = 0.0;
            int step_tokens = 0, step_eff_tokens = 0;

            for (int ga = 0; ga < cfg.grad_accum_steps; ++ga) {
                size_t idx = next_micro_idx();
                double kl = 0.0;
                if (cfg.objective == TrainObjective::SFT) {
                    const auto& b = sft_batches[idx];
                    step_tokens += static_cast<int>(b.input_ids.size());
                    step_eff_tokens += b.effective_tokens;
                    loss_acc += trainer.run_sft_microbatch(b, num_loops, loss_scale, &kl, false);
                    kl_acc += kl;
                } else {
                    const auto& it = dpo_items[idx];
                    double margin = 0.0, acc = 0.0;
                    step_tokens += static_cast<int>(it.packed_ids.size());
                    step_eff_tokens += (2 * it.prefix_len + it.chosen_len + it.rejected_len);
                    loss_acc += trainer.run_dpo_microbatch(it, num_loops, loss_scale, &margin, &acc, &kl);
                    kl_acc += kl;
                    margin_acc += margin;
                    acc_acc += acc;
                }
            }

            float lr = compute_scheduled_lr(cfg, step, total_steps);
            double gnorm = trainer.optimizer_step(lr);

            auto t1 = std::chrono::steady_clock::now();
            double step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            StepMetrics m;
            m.step = step;
            m.num_loops = num_loops;
            m.loss = loss_acc / cfg.grad_accum_steps;
            m.kl_loss = kl_acc / cfg.grad_accum_steps;
            m.reward_margin = margin_acc / cfg.grad_accum_steps;
            m.reward_acc = acc_acc / cfg.grad_accum_steps;
            m.grad_norm = gnorm;
            m.lr = lr;
            m.tokens = step_tokens;
            m.effective_tokens = step_eff_tokens;
            m.step_ms = step_ms;
            m.tok_per_sec = step_tokens * 1000.0 / std::max(step_ms, 1e-3);
            m.eff_tok_per_sec = step_eff_tokens * 1000.0 / std::max(step_ms, 1e-3);
            m.vram_gib = trainer.allocated_vram_gib();

            append_metrics_jsonl(cfg.metrics_jsonl_path, m);

            if (cfg.log_every > 0 && (step % cfg.log_every == 0 || step == 1 || step == total_steps)) {
                if (cfg.objective == TrainObjective::SFT) {
                    std::printf("[step %4d/%d] K=%d loss=%.4f kl=%.4f gnorm=%.3f lr=%.2e tok/s=%.1f (eff=%.1f) %.0fms vram=%.2fGiB\n",
                                m.step, total_steps, m.num_loops, m.loss, m.kl_loss, m.grad_norm, m.lr,
                                m.tok_per_sec, m.eff_tok_per_sec, m.step_ms, m.vram_gib);
                } else {
                    std::printf("[step %4d/%d] K=%d loss=%.4f margin=%+.3f acc=%.0f%% kl=%.4f gnorm=%.3f lr=%.2e tok/s=%.1f (eff=%.1f) %.0fms vram=%.2fGiB\n",
                                m.step, total_steps, m.num_loops, m.loss, m.reward_margin, m.reward_acc * 100.0, m.kl_loss,
                                m.grad_norm, m.lr, m.tok_per_sec, m.eff_tok_per_sec, m.step_ms, m.vram_gib);
                }
                std::fflush(stdout);
            }

            if (cfg.eval_every > 0 && !eval_sft_batches.empty() && (step % cfg.eval_every == 0)) {
                double ev_loss = 0.0;
                for (const auto& eb : eval_sft_batches) {
                    ev_loss += trainer.run_sft_microbatch(eb, cfg.train_loops_min, 1.0f, nullptr, /*eval_only=*/true);
                }
                ev_loss /= eval_sft_batches.size();
                std::printf("  [eval step %d] val_loss=%.4f\n", step, ev_loss);
            }

            if (cfg.save_every > 0 && (step % cfg.save_every == 0) && step < total_steps) {
                std::string err;
                std::string ckpt_path = cfg.output_path + ".step" + std::to_string(step);
                if (!trainer.save_checkpoint(ckpt_path, step, "", &err)) {
                    std::cerr << "[d2c-train] Warning: save failed: " << err << "\n";
                }
            }
        }

        // Final save (.d2ca + .d2co + optional PEFT safetensors dir!)
        std::string err;
        if (!trainer.save_checkpoint(cfg.output_path, total_steps, cfg.export_peft_dir, &err)) {
            throw std::runtime_error("Final save failed: " + err);
        }
        std::cout << "[d2c-train] Saved checkpoint to " << cfg.output_path;
        if (!cfg.export_peft_dir.empty()) {
            std::cout << " and PEFT safetensors to " << cfg.export_peft_dir;
        }
        std::cout << "\n";
        return 0;
#endif
    } catch (const std::exception& e) {
        std::cerr << "[d2c-train] Fatal error: " << e.what() << "\n";
        return 1;
    }
}

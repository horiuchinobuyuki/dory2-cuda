#include "d2c/train/adapter.hpp"
#include "d2c/train/dataset.hpp"
#include "d2c/train/math_ref.hpp"
#include "d2c/train/train_config.hpp"
#include "d2c/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        std::printf("  [PASS] %s\n", name);
    } else {
        ++g_failures;
        std::printf("  [FAIL] %s %s\n", name, detail.c_str());
    }
}

std::vector<float> rand_vec(size_t n, uint64_t seed, float scale = 0.5f) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = d(rng);
    return v;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * a[i];
        bb += static_cast<double>(b[i]) * b[i];
    }
    if (aa == 0.0 && bb == 0.0) return 1.0;
    return ab / (std::sqrt(aa * bb) + 1e-12);
}

template <typename LossFn>
double check_fd(std::vector<float>& x, const std::vector<float>& grad, LossFn&& loss_fn, float eps = 3e-3f) {
    double max_rel = 0.0;
    std::vector<float> num_g(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        float orig = x[i];
        x[i] = orig + eps;
        double lp = loss_fn();
        x[i] = orig - eps;
        double lm = loss_fn();
        x[i] = orig;
        double num = (lp - lm) / (2.0 * eps);
        num_g[i] = static_cast<float>(num);
        double ana = static_cast<double>(grad[i]);
        double rel = std::fabs(num - ana) / std::max({1e-2, std::fabs(num), std::fabs(ana)});
        if (rel > max_rel) max_rel = rel;
    }
    double cos = cosine_sim(num_g, grad);
    if (cos < 0.9999) return 1.0;
    return max_rel;
}

void test_config_and_vram() {
    std::printf("\n[Suite 1] TrainConfig, LR Schedules & VRAM Estimator\n");
    auto mcfg = d2c::Dory2Config::official_4b_default();
    d2c::train::TrainConfig tcfg;
    tcfg.base_precision = d2c::WeightPrecision::OfficialMixedNvfp4;
    tcfg.lora_rank = 16;
    tcfg.lora_alpha = 32.0f;
    tcfg.micro_batch_tokens = 4096;
    std::string err;
    check(tcfg.validate(&err), "TrainConfig default valid", err);
    check(std::fabs(tcfg.lora_scaling() - 2.0f) < 1e-6f, "LoRA scaling alpha/r == 2.0");

    auto mask = d2c::train::parse_lora_target_modules("in_proj,out_proj,qkv_proj,o_proj,up_proj,down_proj");
    check(mask == d2c::train::kLoraAll, "parse_lora_target_modules all 6 projections");

    auto layers = d2c::train::parse_layers_spec("14-37,50", 52);
    check(layers.size() == 25 && layers.front() == 14 && layers.back() == 50, "parse_layers_spec");

    float lr0 = d2c::train::compute_scheduled_lr(tcfg, 0, 200);
    float lrw = d2c::train::compute_scheduled_lr(tcfg, 9, 200);
    float lre = d2c::train::compute_scheduled_lr(tcfg, 200, 200);
    check(lr0 < lrw && std::fabs(lrw - tcfg.learning_rate) < 1e-7f &&
          std::fabs(lre - tcfg.learning_rate * tcfg.min_lr_ratio) < 1e-7f, "Cosine LR warmup + decay");

    auto est = d2c::train::estimate_train_vram(mcfg, tcfg);
    double gib = est.total_bytes / (1024.0 * 1024.0 * 1024.0);
    check(est.trainable_params > 20000000 && gib < 12.0, "NVFP4 QLoRA 4K fits in T4 15 GiB VRAM",
          "params=" + std::to_string(est.trainable_params) + " gib=" + std::to_string(gib));
}

void test_adapter_and_peft_roundtrip() {
    std::printf("\n[Suite 2] .d2ca / .d2co & Direct PEFT Safetensors Export\n");
    auto mcfg = d2c::Dory2Config::official_4b_default();
    d2c::train::TrainConfig tcfg;
    tcfg.lora_rank = 8;
    tcfg.lora_alpha = 16.0f;
    tcfg.layers_to_transform = {0, 1, 5}; // 1 GDP + 1 MLP + 1 Attn = 6 pairs = 12 tensors!

    auto ad = d2c::train::LoraAdapter::initialize(mcfg, tcfg, 0x12345678ULL);
    check(ad.tensors.size() == 12, "3 layers (GDP+MLP+Attn) -> 12 LoRA tensors");

    bool b_all_zero = true;
    bool a_non_zero = false;
    for (const auto& t : ad.tensors) {
        if (t.meta.is_b) {
            for (uint16_t v : t.bf16_data) if (v != 0) b_all_zero = false;
        } else {
            for (uint16_t v : t.bf16_data) if (v != 0) a_non_zero = true;
        }
    }
    check(b_all_zero && a_non_zero, "Kaiming-A nonzero & B zero-initialized");

    auto tmp_dir = std::filesystem::temp_directory_path() / "d2c_train_test_ad";
    std::filesystem::create_directories(tmp_dir);
    std::string d2ca_path = (tmp_dir / "test.d2ca").string();
    std::string d2co_path = (tmp_dir / "test.d2co").string();
    std::string peft_dir = (tmp_dir / "peft_out").string();
    std::string err;

    check(ad.save(d2ca_path, &err), ".d2ca save", err);
    d2c::train::LoraAdapter ad2;
    check(d2c::train::LoraAdapter::load(d2ca_path, ad2, &err), ".d2ca load", err);
    check(ad2.tensors.size() == ad.tensors.size() &&
          ad2.tensors[0].bf16_data == ad.tensors[0].bf16_data, ".d2ca bit-exact roundtrip");

    d2c::train::LoraOptimizerState opt;
    opt.step = 42;
    opt.master_fp32 = {1.0f, -2.5f, 3.25f};
    opt.m_fp32 = {0.1f, 0.2f, 0.3f};
    opt.v_fp32 = {0.01f, 0.02f, 0.03f};
    check(opt.save(d2co_path, &err), ".d2co save", err);
    d2c::train::LoraOptimizerState opt2;
    check(d2c::train::LoraOptimizerState::load(d2co_path, opt2, &err) &&
          opt2.step == 42 && opt2.master_fp32 == opt.master_fp32, ".d2co roundtrip");

    check(ad.save_peft_dir(peft_dir, "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", &err), "PEFT safetensors export", err);
    d2c::SafetensorsStore st;
    st.open(peft_dir);
    check(st.has("base_model.model.model.layers.0.mixer.in_proj.lora_A.weight") &&
          st.has("base_model.model.model.layers.1.mixer.up_proj.lora_B.weight") &&
          st.has("base_model.model.model.layers.5.mixer.qkv_proj.lora_A.weight"),
          "PEFT safetensors keys match d2c-server::load_lora_adapter_safetensors()");
    std::filesystem::remove_all(tmp_dir);
}

void test_dataset_and_prefix_sharing() {
    std::printf("\n[Suite 3] SFT Prefix-Tree Packing & Prefix-Sharing DPO\n");
    d2c::train::DpoSample ds;
    ds.prompt_len = 8;
    ds.chosen_ids   = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12};
    ds.rejected_ids = {1, 2, 3, 4, 5, 6, 7, 8, 20, 21};
    auto item = d2c::train::build_prefix_shared_dpo(ds, 64);
    // prefix_len = 7 (0..6), chosen_len = 4 (7,10,11,12 -> 3 loss toks), rejected_len = 3 (7,20,21 -> 2 loss toks)
    check(item.prefix_len == 7 && item.chosen_len == 4 && item.rejected_len == 3, "DPO prefix split lengths");
    check(item.chosen_loss_tokens == 3 && item.rejected_loss_tokens == 2, "DPO loss token counts");
    check(item.can_attend(10, 3) && item.can_attend(10, 8) && !item.can_attend(12, 8), "DPO tree-causal attention mask");

    // SFT shared prefix tree packing
    std::vector<d2c::train::SftSample> sft;
    for (int b = 0; b < 3; ++b) {
        d2c::train::SftSample s;
        for (int i = 0; i < 16; ++i) { s.input_ids.push_back(100 + i); s.labels.push_back(-100); }
        for (int i = 0; i < 4; ++i) { s.input_ids.push_back(500 + b * 10 + i); s.labels.push_back(500 + b * 10 + i); s.loss_tokens++; }
        sft.push_back(s);
    }
    auto batches = d2c::train::pack_sft_samples(sft, 128, /*max_branches=*/4, /*min_shared=*/8);
    check(batches.size() == 1 && batches[0].effective_tokens == 60 && batches[0].total_tokens < 60,
          "SFT Auto Shared-Prefix Tree compresses shared prompt");
}

void test_dory2_backward_finite_diff() {
    std::printf("\n[Suite 4] Exact Finite-Difference Gradient Checks for ALL Dory 2.0 Ops\n");
    using namespace d2c::train::ref;

    // 1. RMSNorm
    {
        int T = 3, D = 8;
        auto x = rand_vec(T * D, 1), w = rand_vec(D, 2), dy = rand_vec(T * D, 3);
        std::vector<float> y(T * D), rstd(T), dx(T * D), dw(D, 0.0f);
        rmsnorm_fwd(x.data(), w.data(), y.data(), rstd.data(), T, D, 1e-5f);
        rmsnorm_bwd(dy.data(), x.data(), w.data(), rstd.data(), dx.data(), dw.data(), T, D);
        auto loss_fn = [&]() {
            rmsnorm_fwd(x.data(), w.data(), y.data(), rstd.data(), T, D, 1e-5f);
            double s = 0; for (size_t i = 0; i < y.size(); ++i) s += y[i] * dy[i]; return s;
        };
        double err_x = check_fd(x, dx, loss_fn);
        double err_w = check_fd(w, dw, loss_fn);
        check(err_x < 2e-3 && err_w < 2e-3, "RMSNorm bwd (dx, dw)", "err=" + std::to_string(std::max(err_x, err_w)));
    }

    // 2. ReLU^2
    {
        int N = 16;
        auto x = rand_vec(N, 4), dy = rand_vec(N, 5);
        for (float& v : x) if (std::fabs(v) < 0.05f) v = 0.2f; // stay off 0 kink
        std::vector<float> y(N), dx(N);
        relu2_bwd(dy.data(), x.data(), dx.data(), N);
        double err = check_fd(x, dx, [&]() {
            relu2_fwd(x.data(), y.data(), N);
            double s = 0; for (int i = 0; i < N; ++i) s += y[i] * dy[i]; return s;
        });
        check(err < 1e-3, "ReLU^2 bwd (dx)", "err=" + std::to_string(err));
    }

    // 3. LoRA Linear
    {
        int T = 3, K = 6, N = 5, r = 2;
        float sc = 2.0f;
        auto x = rand_vec(T * K, 6), A = rand_vec(r * K, 7), B = rand_vec(N * r, 8), dy = rand_vec(T * N, 9);
        std::vector<float> dx(T * K, 0.0f), dA(r * K, 0.0f), dB(N * r, 0.0f);
        lora_bwd(dy.data(), x.data(), A.data(), B.data(), dx.data(), dA.data(), dB.data(), T, K, N, r, sc);
        auto loss_fn = [&]() {
            std::vector<float> y(T * N, 0.0f);
            lora_fwd(x.data(), A.data(), B.data(), y.data(), T, K, N, r, sc);
            double s = 0; for (size_t i = 0; i < y.size(); ++i) s += y[i] * dy[i]; return s;
        };
        double e1 = check_fd(x, dx, loss_fn);
        double e2 = check_fd(A, dA, loss_fn);
        double e3 = check_fd(B, dB, loss_fn);
        check(e1 < 1e-3 && e2 < 1e-3 && e3 < 1e-3, "LoRA bwd (dx, dA, dB)");
    }

    // 4. Loop FiLM + Adapter
    {
        int T = 2, H = 6, R = 3;
        auto normed = rand_vec(T * H, 10), sc = rand_vec(H, 11), sh = rand_vec(H, 12);
        auto ag = rand_vec(R, 13), wd = rand_vec(R * H, 14), wu = rand_vec(H * R, 15), dy = rand_vec(T * H, 16);
        std::vector<float> dn(T * H), y(T * H);
        loop_film_adapter_bwd(dy.data(), sc.data(), ag.data(), wd.data(), wu.data(), dn.data(), T, H, R);
        double err = check_fd(normed, dn, [&]() {
            loop_film_adapter_fwd(normed.data(), sc.data(), sh.data(), ag.data(), wd.data(), wu.data(), y.data(), T, H, R);
            double s = 0; for (size_t i = 0; i < y.size(); ++i) s += y[i] * dy[i]; return s;
        });
        check(err < 1e-3, "Loop FiLM + Adapter bwd", "err=" + std::to_string(err));
    }

    // 5. Loop Seam
    {
        int T = 2, H = 8;
        auto li = rand_vec(T * H, 20), ih = rand_vec(T * H, 21);
        auto es = rand_vec(H, 22), esh = rand_vec(H, 23), im = rand_vec(H, 24), dx = rand_vec(T * H, 25);
        std::vector<float> xo(T * H), rstd(T), dli(T * H, 0.0f), dih(T * H, 0.0f);
        loop_seam_fwd(li.data(), ih.data(), es.data(), esh.data(), im.data(), xo.data(), rstd.data(), T, H, 1e-5f);
        loop_seam_bwd(dx.data(), li.data(), es.data(), im.data(), rstd.data(), dli.data(), dih.data(), T, H);
        auto loss_fn = [&]() {
            loop_seam_fwd(li.data(), ih.data(), es.data(), esh.data(), im.data(), xo.data(), rstd.data(), T, H, 1e-5f);
            double s = 0; for (size_t i = 0; i < xo.size(); ++i) s += xo[i] * dx[i]; return s;
        };
        double e1 = check_fd(li, dli, loss_fn);
        double e2 = check_fd(ih, dih, loss_fn);
        check(e1 < 2e-3 && e2 < 2e-3, "Loop Seam bwd (d_loop_input, d_input_h)");
    }

    // 6. Adaptive-Delta State Update
    {
        int T = 2, H = 6;
        auto st = rand_vec(T * H, 30), x = rand_vec(T * H, 31), li = rand_vec(T * H, 32);
        auto wsu = rand_vec(H * H, 33), bsu = rand_vec(H, 34), ba = rand_vec(H, 35), eg = rand_vec(H, 36);
        auto dns = rand_vec(T * H, 37);
        std::vector<float> ns(T * H), sa(T * H), dst(T * H, 0.0f), dx(T * H, 0.0f), dli(T * H, 0.0f);
        state_update_fwd(st.data(), x.data(), li.data(), wsu.data(), bsu.data(), ba.data(), eg.data(), ns.data(), sa.data(), T, H);
        state_update_bwd(dns.data(), st.data(), x.data(), wsu.data(), ba.data(), eg.data(), sa.data(), dst.data(), dx.data(), dli.data(), T, H);
        auto loss_fn = [&]() {
            state_update_fwd(st.data(), x.data(), li.data(), wsu.data(), bsu.data(), ba.data(), eg.data(), ns.data(), sa.data(), T, H);
            double s = 0; for (size_t i = 0; i < ns.size(); ++i) s += ns[i] * dns[i]; return s;
        };
        double e1 = check_fd(st, dst, loss_fn);
        double e2 = check_fd(x, dx, loss_fn);
        double e3 = check_fd(li, dli, loss_fn);
        check(e1 < 2e-3 && e2 < 2e-3 && e3 < 2e-3, "Adaptive-Delta State Update bwd",
              "e1=" + std::to_string(e1) + " e2=" + std::to_string(e2) + " e3=" + std::to_string(e3));
    }

    // 7A. GDP Causal Conv1d + SiLU
    {
        int T = 6, C = 8;
        auto x = rand_vec(T * C, 40), w = rand_vec(C * 4, 41), b = rand_vec(C, 42), dy = rand_vec(T * C, 43);
        std::vector<float> y(T * C), pre(T * C), dx(T * C);
        gdp_conv1d_silu_fwd(x.data(), w.data(), b.data(), y.data(), pre.data(), T, C);
        gdp_conv1d_silu_bwd(dy.data(), pre.data(), w.data(), dx.data(), T, C);
        double err = check_fd(x, dx, [&]() {
            gdp_conv1d_silu_fwd(x.data(), w.data(), b.data(), y.data(), pre.data(), T, C);
            double s = 0; for (size_t i = 0; i < y.size(); ++i) s += y[i] * dy[i]; return s;
        });
        check(err < 2e-3, "GDP Causal Conv1d + SiLU bwd", "err=" + std::to_string(err));
    }

    // 7B. GDP Householder m=3 Recurrence + L2-norm + State Branching!
    {
        int T = 5, HV = 4, V = 4, HK = 2, K = 4, M = 3;
        int conv_dim = M * HV * V + (M + 1) * HK * K;
        auto conv = rand_vec(T * conv_dim, 50, 0.8f);
        auto braw = rand_vec(T * M * HV, 51, 0.5f);
        auto araw = rand_vec(T * HV, 52, 0.5f);
        auto alog = rand_vec(HV, 53, 0.5f);
        auto dtb  = rand_vec(HV, 54, 0.5f);
        auto h0   = rand_vec(HV * K * V, 55, 0.3f);
        auto dco  = rand_vec(T * HV * V, 56, 0.5f);
        auto dhf  = rand_vec(HV * K * V, 57, 0.3f);

        std::vector<float> co(T * HV * V), hf(HV * K * V);
        std::vector<float> dconv(T * conv_dim), db(T * M * HV), da(T * HV), dh0(HV * K * V);
        gdp_householder_m3_bwd(dco.data(), dhf.data(), conv.data(), braw.data(), araw.data(),
                               alog.data(), dtb.data(), h0.data(),
                               dconv.data(), db.data(), da.data(), dh0.data(),
                               T, HV, V, HK, K, M);
        auto loss_fn = [&]() {
            gdp_householder_m3_fwd(conv.data(), braw.data(), araw.data(), alog.data(), dtb.data(),
                                   h0.data(), co.data(), hf.data(), T, HV, V, HK, K, M);
            double s = 0;
            for (size_t i = 0; i < co.size(); ++i) s += co[i] * dco[i];
            for (size_t i = 0; i < hf.size(); ++i) s += hf[i] * dhf[i];
            return s;
        };
        double e_conv = check_fd(conv, dconv, loss_fn, 3e-3f);
        double e_b    = check_fd(braw, db, loss_fn, 3e-3f);
        double e_a    = check_fd(araw, da, loss_fn, 3e-3f);
        double e_h0   = check_fd(h0, dh0, loss_fn, 3e-3f);
        check(e_conv < 2e-3 && e_b < 2e-3 && e_a < 2e-3 && e_h0 < 2e-3,
              "GDP Householder m=3 + L2-Norm bwd (d_conv, d_b, d_a, d_h0)",
              "ec=" + std::to_string(e_conv) + " eb=" + std::to_string(e_b) + " ea=" + std::to_string(e_a) + " eh=" + std::to_string(e_h0));

        // Prefix-Sharing DPO GDP State-Branching Equivalence:
        //   Shared prefix [0..2) -> branch chosen [2..4) + branch rejected [2..5)
        //   MUST match running full chosen + full rejected separately to 1e-6!
        int Lp = 2, Lc = 2, Lr = 3;
        auto p_conv = rand_vec(Lp * conv_dim, 150, 0.6f), p_b = rand_vec(Lp * M * HV, 151), p_a = rand_vec(Lp * HV, 152);
        auto c_conv = rand_vec(Lc * conv_dim, 153, 0.6f), c_b = rand_vec(Lc * M * HV, 154), c_a = rand_vec(Lc * HV, 155);
        auto r_conv = rand_vec(Lr * conv_dim, 156, 0.6f), r_b = rand_vec(Lr * M * HV, 157), r_a = rand_vec(Lr * HV, 158);
        auto dc_out = rand_vec(Lc * HV * V, 159), dr_out = rand_vec(Lr * HV * V, 160);

        // Tree forward + backward (shared prefix once!)
        std::vector<float> p_out(Lp * HV * V), h_mid(HV * K * V), c_out(Lc * HV * V), r_out(Lr * HV * V);
        gdp_householder_m3_fwd(p_conv.data(), p_b.data(), p_a.data(), alog.data(), dtb.data(), nullptr, p_out.data(), h_mid.data(), Lp, HV, V, HK, K, M);
        gdp_householder_m3_fwd(c_conv.data(), c_b.data(), c_a.data(), alog.data(), dtb.data(), h_mid.data(), c_out.data(), nullptr, Lc, HV, V, HK, K, M);
        gdp_householder_m3_fwd(r_conv.data(), r_b.data(), r_a.data(), alog.data(), dtb.data(), h_mid.data(), r_out.data(), nullptr, Lr, HV, V, HK, K, M);

        std::vector<float> dc_conv_t(Lc * conv_dim), dc_b_t(Lc * M * HV), dc_a_t(Lc * HV), dh_mid_c(HV * K * V);
        std::vector<float> dr_conv_t(Lr * conv_dim), dr_b_t(Lr * M * HV), dr_a_t(Lr * HV), dh_mid_r(HV * K * V);
        gdp_householder_m3_bwd(dc_out.data(), nullptr, c_conv.data(), c_b.data(), c_a.data(), alog.data(), dtb.data(), h_mid.data(),
                               dc_conv_t.data(), dc_b_t.data(), dc_a_t.data(), dh_mid_c.data(), Lc, HV, V, HK, K, M);
        gdp_householder_m3_bwd(dr_out.data(), nullptr, r_conv.data(), r_b.data(), r_a.data(), alog.data(), dtb.data(), h_mid.data(),
                               dr_conv_t.data(), dr_b_t.data(), dr_a_t.data(), dh_mid_r.data(), Lr, HV, V, HK, K, M);
        std::vector<float> dh_mid_sum(HV * K * V), dp_out_zero(Lp * HV * V, 0.0f);
        for (size_t i = 0; i < dh_mid_sum.size(); ++i) dh_mid_sum[i] = dh_mid_c[i] + dh_mid_r[i];
        std::vector<float> dp_conv_t(Lp * conv_dim), dp_b_t(Lp * M * HV), dp_a_t(Lp * HV);
        gdp_householder_m3_bwd(dp_out_zero.data(), dh_mid_sum.data(), p_conv.data(), p_b.data(), p_a.data(), alog.data(), dtb.data(), nullptr,
                               dp_conv_t.data(), dp_b_t.data(), dp_a_t.data(), nullptr, Lp, HV, V, HK, K, M);

        // Separate full chosen + full rejected backward
        auto cat = [](const std::vector<float>& a, const std::vector<float>& b) {
            std::vector<float> o = a; o.insert(o.end(), b.begin(), b.end()); return o;
        };
        auto fc_conv = cat(p_conv, c_conv), fc_b = cat(p_b, c_b), fc_a = cat(p_a, c_a), fc_do = cat(dp_out_zero, dc_out);
        auto fr_conv = cat(p_conv, r_conv), fr_b = cat(p_b, r_b), fr_a = cat(p_a, r_a), fr_do = cat(dp_out_zero, dr_out);
        std::vector<float> dfc_conv(fc_conv.size()), dfc_b(fc_b.size()), dfc_a(fc_a.size());
        std::vector<float> dfr_conv(fr_conv.size()), dfr_b(fr_b.size()), dfr_a(fr_a.size());
        gdp_householder_m3_bwd(fc_do.data(), nullptr, fc_conv.data(), fc_b.data(), fc_a.data(), alog.data(), dtb.data(), nullptr,
                               dfc_conv.data(), dfc_b.data(), dfc_a.data(), nullptr, Lp + Lc, HV, V, HK, K, M);
        gdp_householder_m3_bwd(fr_do.data(), nullptr, fr_conv.data(), fr_b.data(), fr_a.data(), alog.data(), dtb.data(), nullptr,
                               dfr_conv.data(), dfr_b.data(), dfr_a.data(), nullptr, Lp + Lr, HV, V, HK, K, M);
        std::vector<float> dp_conv_sep(Lp * conv_dim);
        for (size_t i = 0; i < dp_conv_sep.size(); ++i) dp_conv_sep[i] = dfc_conv[i] + dfr_conv[i];
        check(max_abs_diff(dp_conv_t, dp_conv_sep) < 1e-5,
              "GDP Prefix-Sharing DPO State-Branching == Separate Full (exact <1e-5)");
    }

    // 7C. GDP Gated Group RMSNorm (norm_before_gate=False, act=SiLU)
    {
        int T = 3, D = 12, G = 4;
        auto c = rand_vec(T * D, 60), z = rand_vec(T * D, 61), w = rand_vec(D, 62), dout = rand_vec(T * D, 63);
        std::vector<float> out(T * D), dc(T * D), dz(T * D);
        gdp_gated_group_rmsnorm_bwd(dout.data(), c.data(), z.data(), w.data(), dc.data(), dz.data(), T, D, G, 1e-5f);
        auto loss_fn = [&]() {
            gdp_gated_group_rmsnorm_fwd(c.data(), z.data(), w.data(), out.data(), T, D, G, 1e-5f);
            double s = 0; for (size_t i = 0; i < out.size(); ++i) s += out[i] * dout[i]; return s;
        };
        double e1 = check_fd(c, dc, loss_fn);
        double e2 = check_fd(z, dz, loss_fn);
        check(e1 < 2e-3 && e2 < 2e-3, "GDP Gated Group RMSNorm bwd (d_core, d_z)",
              "e1=" + std::to_string(e1) + " e2=" + std::to_string(e2));
    }

    // 8. NoPE GQA Tree Attention (Prefix-Sharing DPO topology!)
    {
        int T = 7, HQ = 6, HKV = 2, HD = 8;
        std::vector<int8_t> branches = {0, 0, 0, 1, 1, 2, 2};
        auto Q = rand_vec(T * HQ * HD, 70), K = rand_vec(T * HKV * HD, 71), V = rand_vec(T * HKV * HD, 72);
        auto dO = rand_vec(T * HQ * HD, 73);
        std::vector<float> O(T * HQ * HD), LSE(T * HQ), dQ(T * HQ * HD), dK(T * HKV * HD), dV(T * HKV * HD);
        nope_attn_fwd(Q.data(), K.data(), V.data(), nullptr, branches.data(), O.data(), LSE.data(), T, HQ, HKV, HD);
        nope_attn_bwd(dO.data(), Q.data(), K.data(), V.data(), O.data(), LSE.data(), nullptr, branches.data(),
                      dQ.data(), dK.data(), dV.data(), T, HQ, HKV, HD);
        auto loss_fn = [&]() {
            nope_attn_fwd(Q.data(), K.data(), V.data(), nullptr, branches.data(), O.data(), LSE.data(), T, HQ, HKV, HD);
            double s = 0; for (size_t i = 0; i < O.size(); ++i) s += O[i] * dO[i]; return s;
        };
        double e1 = check_fd(Q, dQ, loss_fn);
        double e2 = check_fd(K, dK, loss_fn);
        double e3 = check_fd(V, dV, loss_fn);
        check(e1 < 2e-3 && e2 < 2e-3 && e3 < 2e-3, "NoPE GQA Tree Attention bwd (dQ, dK, dV)",
              "e1=" + std::to_string(e1) + " e2=" + std::to_string(e2) + " e3=" + std::to_string(e3));
    }

    // 9. Chunked Cross-Entropy (chunk invariance + finite diff!)
    {
        int T = 4, D = 8, V = 37;
        auto H = rand_vec(T * D, 80), W = rand_vec(V * D, 81);
        std::vector<int32_t> labels = {-100, 5, 19, 36};
        std::vector<float> dH_c1(T * D), dH_c2(T * D);
        auto r1 = chunked_ce_fwd_bwd(H.data(), W.data(), labels.data(), dH_c1.data(), T, D, V, 37, 1.0f / 3.0f);
        auto r2 = chunked_ce_fwd_bwd(H.data(), W.data(), labels.data(), dH_c2.data(), T, D, V, 8,  1.0f / 3.0f);
        check(std::fabs(r1.mean_loss() - r2.mean_loss()) < 1e-6 && max_abs_diff(dH_c1, dH_c2) < 1e-6,
              "Chunked CE exact chunk-size invariance");
        double err = check_fd(H, dH_c2, [&]() {
            std::vector<float> tmp(T * D);
            return chunked_ce_fwd_bwd(H.data(), W.data(), labels.data(), tmp.data(), T, D, V, 8, 1.0f / 3.0f).mean_loss();
        });
        check(err < 1e-3, "Chunked CE bwd (dH) finite diff", "err=" + std::to_string(err));
    }

    // 10. DPO / SimPO / APO-Zero / APO-Down / RPO / KL (k3, k2, k1)
    {
        double eps = 1e-6;
        double pc = -12.3, pr = -15.7, rc = -13.1, rr = -14.8, beta = 0.15;
        auto dpo = dpo_loss_and_grads(pc, pr, rc, rr, beta, 0.05);
        double num_c = (dpo_loss_and_grads(pc + eps, pr, rc, rr, beta, 0.05).loss -
                        dpo_loss_and_grads(pc - eps, pr, rc, rr, beta, 0.05).loss) / (2 * eps);
        double num_r = (dpo_loss_and_grads(pc, pr + eps, rc, rr, beta, 0.05).loss -
                        dpo_loss_and_grads(pc, pr - eps, rc, rr, beta, 0.05).loss) / (2 * eps);
        check(std::fabs(num_c - dpo.grad_pi_chosen) < 1e-6 && std::fabs(num_r - dpo.grad_pi_rejected) < 1e-6,
              "DPO loss + label smoothing grads");

        auto sim = simpo_loss_and_grads(pc, 10, pr, 12, 2.0, 0.5, 0.0);
        double snc = (simpo_loss_and_grads(pc + eps, 10, pr, 12, 2.0, 0.5).loss -
                      simpo_loss_and_grads(pc - eps, 10, pr, 12, 2.0, 0.5).loss) / (2 * eps);
        check(std::fabs(snc - sim.grad_pi_chosen) < 1e-6, "SimPO loss grads");

        auto az = apo_zero_loss_and_grads(pc, pr, rc, rr, beta);
        double azc = (apo_zero_loss_and_grads(pc + eps, pr, rc, rr, beta).loss -
                      apo_zero_loss_and_grads(pc - eps, pr, rc, rr, beta).loss) / (2 * eps);
        check(std::fabs(azc - az.grad_pi_chosen) < 1e-6, "APO-Zero loss grads");

        auto ad = apo_down_loss_and_grads(pc, pr, rc, rr, beta);
        double adc = (apo_down_loss_and_grads(pc + eps, pr, rc, rr, beta).loss -
                      apo_down_loss_and_grads(pc - eps, pr, rc, rr, beta).loss) / (2 * eps);
        check(std::fabs(adc - ad.grad_pi_chosen) < 1e-6, "APO-Down loss grads");

        bool kl_ok = true;
        for (int kt = 0; kt < 3; ++kt) {
            auto k0 = kl_penalty_and_grad(-2.1, -2.5, 0.05, kt, 4.0);
            double kn = (kl_penalty_and_grad(-2.1 + eps, -2.5, 0.05, kt, 4.0).loss -
                         kl_penalty_and_grad(-2.1 - eps, -2.5, 0.05, kt, 4.0).loss) / (2 * eps);
            if (std::fabs(kn - k0.grad_pi) > 1e-6) kl_ok = false;
        }
        check(kl_ok, "Unified KL (k3, k2, k1) grads");
    }
}

} // namespace

int main() {
    std::printf("=== Dory 2.0 Training Engine (d2c-train) CPU Unit & Gradient Tests ===\n");
    test_config_and_vram();
    test_adapter_and_peft_roundtrip();
    test_dataset_and_prefix_sharing();
    test_dory2_backward_finite_diff();
    std::printf("\n=== Summary: %d failures ===\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}

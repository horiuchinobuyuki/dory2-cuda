#pragma once

#include <cstdint>
#include <vector>

namespace d2c::train::ref {

// Pure C++20 FP32/FP64 exact forward + backward reference implementations for ALL Dory 2.0 ops.
// Used for:
//   1. Finite-difference numerical gradient verification (d2c-train-tests on macOS/Linux CPU)
//   2. Bit-level parity oracle against CUDA training kernels on Colab / Blackwell GPUs

// 1. RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w
void rmsnorm_fwd(const float* x, const float* w, float* y, float* rstd, int T, int D, float eps);
void rmsnorm_bwd(const float* dy, const float* x, const float* w, const float* rstd,
                 float* dx, float* dw, int T, int D);

// 2. ReLU^2 MLP activation: y = max(0, x)^2
void relu2_fwd(const float* x, float* y, int N);
void relu2_bwd(const float* dy, const float* x, float* dx, int N);

// 3. LoRA Linear: y += scale * (x @ A^T) @ B^T  (x: [T, K], A: [r, K], B: [N, r], y: [T, N])
void lora_fwd(const float* x, const float* A, const float* B, float* y,
              int T, int K, int N, int r, float scale);
void lora_bwd(const float* dy, const float* x, const float* A, const float* B,
              float* dx, float* dA, float* dB,
              int T, int K, int N, int r, float scale);

// 4. Dory 2.0 Loop Conditioning FiLM + rank-256 adapter:
//    y_film = scale * normed + shift
//    y_out  = y_film + (adapter_gate * (y_film @ W_down^T)) @ W_up^T
//    Backward given dy_out -> d_normed (weights frozen in QLoRA)
void loop_film_adapter_fwd(
    const float* normed,       // [T, H]
    const float* scale,        // [H]
    const float* shift,        // [H]
    const float* adapter_gate, // [R]
    const float* w_down,       // [R, H]
    const float* w_up,         // [H, R]
    float* y_out,              // [T, H]
    int T, int H, int R);

void loop_film_adapter_bwd(
    const float* dy_out,       // [T, H]
    const float* scale,        // [H]
    const float* adapter_gate, // [R]
    const float* w_down,       // [R, H]
    const float* w_up,         // [H, R]
    float* d_normed,           // [T, H]
    int T, int H, int R);

// 5. Dory 2.0 Loop Seam (loop > 0):
//    x = entry_scale * RMSNorm(loop_input) + entry_shift + input_mix * input_h
void loop_seam_fwd(
    const float* loop_input,  // [T, H]
    const float* input_h,     // [T, H]
    const float* entry_scale, // [H]
    const float* entry_shift, // [H]
    const float* input_mix,   // [H]
    float* x_out,             // [T, H]
    float* rstd_out,          // [T]
    int T, int H, float eps);

void loop_seam_bwd(
    const float* dx_out,      // [T, H]
    const float* loop_input,  // [T, H]
    const float* entry_scale, // [H]
    const float* input_mix,   // [H]
    const float* rstd,        // [T]
    float* d_loop_input,      // [T, H] (accumulated +=)
    float* d_input_h,         // [T, H] (accumulated +=)
    int T, int H);

// 6. Dory 2.0 Adaptive-Delta State Update:
//    gate_lin = loop_input @ W_su^T + b_su   ([T, H])
//    alpha    = sigmoid(gate_lin) * softplus(base_alpha_raw)
//    out_s    = state + exit_gate * alpha * (x - state)
void state_update_fwd(
    const float* state,          // [T, H]
    const float* x,              // [T, H]
    const float* loop_input,     // [T, H]
    const float* w_su,           // [H, H]
    const float* b_su,           // [H]
    const float* base_alpha_raw, // [H]
    const float* exit_gate,      // [H]
    float* new_state,            // [T, H]
    float* saved_alpha,          // [T, H]
    int T, int H);

void state_update_bwd(
    const float* d_new_state,    // [T, H]
    const float* state,          // [T, H]
    const float* x,              // [T, H]
    const float* w_su,           // [H, H]
    const float* base_alpha_raw, // [H]
    const float* exit_gate,      // [H]
    const float* saved_alpha,    // [T, H]
    float* d_state,              // [T, H] (accumulated +=)
    float* d_x,                  // [T, H] (overwritten)
    float* d_loop_input,         // [T, H] (accumulated +=)
    int T, int H);

// 7. Dory 2.0 Gated DeltaProduct (GDP) exact Forward & Backward:
//    Step A: Causal Conv1d (kernel=4, SiLU) on x_conv [T, C]
//    Step B: L2-norm K[0..M-1] & Q (* 1/sqrt(K_dim)) + m=3 Householder recurrence
//    Step C: Gated Group RMSNorm (norm_before_gate=False, act=SiLU, group_size=G)
void gdp_conv1d_silu_fwd(
    const float* x_in,    // [T, C]
    const float* w_conv,  // [C, 4]
    const float* b_conv,  // [C] or nullptr
    float* y_out,         // [T, C]
    float* pre_silu,      // [T, C]
    int T, int C);

void gdp_conv1d_silu_bwd(
    const float* dy_out,   // [T, C]
    const float* pre_silu, // [T, C]
    const float* w_conv,   // [C, 4]
    float* dx_in,          // [T, C]
    int T, int C);

void gdp_householder_m3_fwd(
    const float* conv_out,    // [T, M*HV*V + (M+1)*HK*K]
    const float* b_raw,       // [T, M*HV]
    const float* a_raw,       // [T, HV]
    const float* A_log,       // [HV]
    const float* dt_bias,     // [HV]
    const float* init_state,  // [HV, K, V] or nullptr (zeros)
    float* core_out,          // [T, HV*V]
    float* final_state,       // [HV, K, V] or nullptr
    int T, int HV, int V, int HK, int K, int M);

void gdp_householder_m3_bwd(
    const float* d_core_out,    // [T, HV*V]
    const float* d_final_state, // [HV, K, V] or nullptr
    const float* conv_out,      // [T, M*HV*V + (M+1)*HK*K]
    const float* b_raw,         // [T, M*HV]
    const float* a_raw,         // [T, HV]
    const float* A_log,         // [HV]
    const float* dt_bias,       // [HV]
    const float* init_state,    // [HV, K, V] or nullptr
    float* d_conv_out,          // [T, M*HV*V + (M+1)*HK*K]
    float* d_b_raw,             // [T, M*HV]
    float* d_a_raw,             // [T, HV]
    float* d_init_state,        // [HV, K, V] or nullptr
    int T, int HV, int V, int HK, int K, int M);

void gdp_gated_group_rmsnorm_fwd(
    const float* core_out, // [T, D]
    const float* z,        // [T, D]
    const float* w,        // [D]
    float* out,            // [T, D]
    int T, int D, int G, float eps);

void gdp_gated_group_rmsnorm_bwd(
    const float* d_out,    // [T, D]
    const float* core_out, // [T, D]
    const float* z,        // [T, D]
    const float* w,        // [D]
    float* d_core_out,     // [T, D]
    float* d_z,            // [T, D]
    int T, int D, int G, float eps);

// 8. NoPE GQA Attention (causal + optional branch/doc tree mask) Forward & Backward
void nope_attn_fwd(
    const float* Q,        // [T, HQ * HD]
    const float* K,        // [T, HKV * HD]
    const float* V,        // [T, HKV * HD]
    const int32_t* doc_ids,// [T] or nullptr (single doc)
    const int8_t* branch_ids, // [T] or nullptr (plain causal)
    float* O,              // [T, HQ * HD]
    float* LSE,            // [T, HQ]
    int T, int HQ, int HKV, int HD);

void nope_attn_bwd(
    const float* dO,       // [T, HQ * HD]
    const float* Q,        // [T, HQ * HD]
    const float* K,        // [T, HKV * HD]
    const float* V,        // [T, HKV * HD]
    const float* O,        // [T, HQ * HD]
    const float* LSE,      // [T, HQ]
    const int32_t* doc_ids,
    const int8_t* branch_ids,
    float* dQ,             // [T, HQ * HD]
    float* dK,             // [T, HKV * HD]
    float* dV,             // [T, HKV * HD]
    int T, int HQ, int HKV, int HD);

// 9. Chunked Cross-Entropy (131K vocab, zero [T, V] materialization!)
struct CeLossResult {
    double total_nll = 0.0;
    int valid_tokens = 0;
    double mean_loss() const { return valid_tokens > 0 ? total_nll / valid_tokens : 0.0; }
};

CeLossResult chunked_ce_fwd_bwd(
    const float* H,        // [T, D]
    const float* W_lm,     // [V, D]
    const int32_t* labels, // [T], -100 = ignore
    float* dH,             // [T, D]
    int T, int D, int V,
    int vocab_chunk,
    float loss_scale);

// 10. Preference & KL Loss Formulas
struct DpoLossResult {
    double loss = 0.0;
    double reward_chosen = 0.0;
    double reward_rejected = 0.0;
    double margin = 0.0;
    double grad_pi_chosen = 0.0;
    double grad_pi_rejected = 0.0;
};

DpoLossResult dpo_loss_and_grads(
    double pi_chosen, double pi_rejected,
    double ref_chosen, double ref_rejected,
    double beta, double label_smoothing = 0.0);

DpoLossResult simpo_loss_and_grads(
    double pi_chosen, int chosen_tokens,
    double pi_rejected, int rejected_tokens,
    double beta, double gamma, double label_smoothing = 0.0);

DpoLossResult apo_zero_loss_and_grads(
    double pi_chosen, double pi_rejected,
    double ref_chosen, double ref_rejected,
    double beta);

DpoLossResult apo_down_loss_and_grads(
    double pi_chosen, double pi_rejected,
    double ref_chosen, double ref_rejected,
    double beta);

void apply_rpo_sft_regularizer(
    DpoLossResult& res,
    double pi_chosen, int chosen_tokens,
    double sft_weight);

struct KlPenaltyResult {
    double loss = 0.0;
    double grad_pi = 0.0;
};

KlPenaltyResult kl_penalty_and_grad(
    double pi_logp, double ref_logp,
    double kl_beta, int kl_type_id = 0, double kl_clip = 4.0);

} // namespace d2c::train::ref

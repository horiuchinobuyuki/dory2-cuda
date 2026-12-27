#include "d2c/train/math_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace d2c::train::ref {

namespace {

inline double sigmoid_d(double x) {
    if (x >= 0.0) {
        double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = std::exp(x);
    return e / (1.0 + e);
}

inline double log_sigmoid_d(double x) {
    if (x >= 0.0) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
}

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float silu_grad_f(float x) {
    float s = 1.0f / (1.0f + std::exp(-x));
    return s * (1.0f + x * (1.0f - s));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

} // namespace

// 1. RMSNorm
void rmsnorm_fwd(const float* x, const float* w, float* y, float* rstd, int T, int D, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * D;
        float* yt = y + static_cast<size_t>(t) * D;
        double ss = 0.0;
        for (int i = 0; i < D; ++i) ss += static_cast<double>(xt[i]) * xt[i];
        float r = static_cast<float>(1.0 / std::sqrt(ss / D + eps));
        if (rstd) rstd[t] = r;
        for (int i = 0; i < D; ++i) yt[i] = xt[i] * r * w[i];
    }
}

void rmsnorm_bwd(const float* dy, const float* x, const float* w, const float* rstd,
                 float* dx, float* dw, int T, int D) {
    for (int t = 0; t < T; ++t) {
        const float* dyt = dy + static_cast<size_t>(t) * D;
        const float* xt = x + static_cast<size_t>(t) * D;
        float* dxt = dx + static_cast<size_t>(t) * D;
        double r = rstd[t];
        double dot = 0.0;
        for (int i = 0; i < D; ++i) {
            double g = static_cast<double>(dyt[i]) * w[i];
            dot += g * xt[i];
            if (dw) dw[i] += static_cast<float>(static_cast<double>(dyt[i]) * xt[i] * r);
        }
        double c = dot * r * r / D;
        for (int i = 0; i < D; ++i) {
            double g = static_cast<double>(dyt[i]) * w[i];
            dxt[i] = static_cast<float>((g - xt[i] * c) * r);
        }
    }
}

// 2. ReLU^2
void relu2_fwd(const float* x, float* y, int N) {
    for (int i = 0; i < N; ++i) {
        float v = x[i] > 0.0f ? x[i] : 0.0f;
        y[i] = v * v;
    }
}

void relu2_bwd(const float* dy, const float* x, float* dx, int N) {
    for (int i = 0; i < N; ++i) {
        dx[i] = (x[i] > 0.0f) ? (dy[i] * 2.0f * x[i]) : 0.0f;
    }
}

// 3. LoRA Linear
void lora_fwd(const float* x, const float* A, const float* B, float* y,
              int T, int K, int N, int r, float scale) {
    std::vector<float> h(static_cast<size_t>(T) * r, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(x[t * K + k]) * A[j * K + k];
            h[t * r + j] = static_cast<float>(acc);
        }
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int j = 0; j < r; ++j) acc += static_cast<double>(h[t * r + j]) * B[n * r + j];
            y[t * N + n] += static_cast<float>(acc * scale);
        }
    }
}

void lora_bwd(const float* dy, const float* x, const float* A, const float* B,
              float* dx, float* dA, float* dB,
              int T, int K, int N, int r, float scale) {
    std::vector<float> h(static_cast<size_t>(T) * r, 0.0f);
    std::vector<float> dh(static_cast<size_t>(T) * r, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(x[t * K + k]) * A[j * K + k];
            h[t * r + j] = static_cast<float>(acc);
        }
        for (int j = 0; j < r; ++j) {
            double acc = 0.0;
            for (int n = 0; n < N; ++n) acc += static_cast<double>(dy[t * N + n]) * B[n * r + j];
            dh[t * r + j] = static_cast<float>(acc * scale);
        }
    }
    if (dB) {
        for (int n = 0; n < N; ++n) {
            for (int j = 0; j < r; ++j) {
                double acc = 0.0;
                for (int t = 0; t < T; ++t) acc += static_cast<double>(dy[t * N + n]) * h[t * r + j];
                dB[n * r + j] += static_cast<float>(acc * scale);
            }
        }
    }
    if (dA) {
        for (int j = 0; j < r; ++j) {
            for (int k = 0; k < K; ++k) {
                double acc = 0.0;
                for (int t = 0; t < T; ++t) acc += static_cast<double>(dh[t * r + j]) * x[t * K + k];
                dA[j * K + k] += static_cast<float>(acc);
            }
        }
    }
    if (dx) {
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                double acc = 0.0;
                for (int j = 0; j < r; ++j) acc += static_cast<double>(dh[t * r + j]) * A[j * K + k];
                dx[t * K + k] += static_cast<float>(acc);
            }
        }
    }
}

// 4. Loop FiLM + rank-256 adapter
void loop_film_adapter_fwd(
    const float* normed, const float* scale, const float* shift,
    const float* adapter_gate, const float* w_down, const float* w_up,
    float* y_out, int T, int H, int R) {
    std::vector<float> y_film(H);
    std::vector<float> mid(R);
    for (int t = 0; t < T; ++t) {
        const float* nt = normed + static_cast<size_t>(t) * H;
        float* yt = y_out + static_cast<size_t>(t) * H;
        for (int h = 0; h < H; ++h) y_film[h] = scale[h] * nt[h] + shift[h];
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int h = 0; h < H; ++h) acc += static_cast<double>(y_film[h]) * w_down[r * H + h];
            mid[r] = static_cast<float>(acc) * adapter_gate[r];
        }
        for (int h = 0; h < H; ++h) {
            double acc = y_film[h];
            for (int r = 0; r < R; ++r) acc += static_cast<double>(mid[r]) * w_up[h * R + r];
            yt[h] = static_cast<float>(acc);
        }
    }
}

void loop_film_adapter_bwd(
    const float* dy_out, const float* scale, const float* adapter_gate,
    const float* w_down, const float* w_up,
    float* d_normed, int T, int H, int R) {
    std::vector<float> d_mid(R);
    for (int t = 0; t < T; ++t) {
        const float* dyt = dy_out + static_cast<size_t>(t) * H;
        float* dnt = d_normed + static_cast<size_t>(t) * H;
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int h = 0; h < H; ++h) acc += static_cast<double>(dyt[h]) * w_up[h * R + r];
            d_mid[r] = static_cast<float>(acc) * adapter_gate[r];
        }
        for (int h = 0; h < H; ++h) {
            double dy_film = dyt[h];
            for (int r = 0; r < R; ++r) dy_film += static_cast<double>(d_mid[r]) * w_down[r * H + h];
            dnt[h] = static_cast<float>(dy_film * scale[h]);
        }
    }
}

// 5. Loop Seam
void loop_seam_fwd(
    const float* loop_input, const float* input_h,
    const float* entry_scale, const float* entry_shift, const float* input_mix,
    float* x_out, float* rstd_out, int T, int H, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* li = loop_input + static_cast<size_t>(t) * H;
        const float* ih = input_h + static_cast<size_t>(t) * H;
        float* xo = x_out + static_cast<size_t>(t) * H;
        double ss = 0.0;
        for (int h = 0; h < H; ++h) ss += static_cast<double>(li[h]) * li[h];
        float r = static_cast<float>(1.0 / std::sqrt(ss / H + eps));
        rstd_out[t] = r;
        for (int h = 0; h < H; ++h) {
            xo[h] = entry_scale[h] * (li[h] * r) + entry_shift[h] + input_mix[h] * ih[h];
        }
    }
}

void loop_seam_bwd(
    const float* dx_out, const float* loop_input,
    const float* entry_scale, const float* input_mix, const float* rstd,
    float* d_loop_input, float* d_input_h, int T, int H) {
    for (int t = 0; t < T; ++t) {
        const float* dx = dx_out + static_cast<size_t>(t) * H;
        const float* li = loop_input + static_cast<size_t>(t) * H;
        float* dli = d_loop_input + static_cast<size_t>(t) * H;
        float* dih = d_input_h + static_cast<size_t>(t) * H;
        double r = rstd[t];
        double dot = 0.0;
        for (int h = 0; h < H; ++h) {
            dot += static_cast<double>(dx[h]) * entry_scale[h] * li[h];
            dih[h] += static_cast<float>(static_cast<double>(dx[h]) * input_mix[h]);
        }
        double c = dot * r * r / H;
        for (int h = 0; h < H; ++h) {
            double g = static_cast<double>(dx[h]) * entry_scale[h];
            dli[h] += static_cast<float>((g - li[h] * c) * r);
        }
    }
}

// 6. Adaptive-Delta State Update
void state_update_fwd(
    const float* state, const float* x, const float* loop_input,
    const float* w_su, const float* b_su, const float* base_alpha_raw,
    const float* exit_gate, float* new_state, float* saved_alpha, int T, int H) {
    std::vector<float> base_sp(H);
    for (int h = 0; h < H; ++h) base_sp[h] = softplus_f(base_alpha_raw[h]);
    for (int t = 0; t < T; ++t) {
        const float* st = state + static_cast<size_t>(t) * H;
        const float* xt = x + static_cast<size_t>(t) * H;
        const float* li = loop_input + static_cast<size_t>(t) * H;
        float* ns = new_state + static_cast<size_t>(t) * H;
        float* sa = saved_alpha + static_cast<size_t>(t) * H;
        for (int h = 0; h < H; ++h) {
            double gl = b_su ? b_su[h] : 0.0;
            for (int k = 0; k < H; ++k) gl += static_cast<double>(li[k]) * w_su[h * H + k];
            float sig = sigmoid_f(static_cast<float>(gl));
            float a = sig * base_sp[h];
            sa[h] = a;
            float eff = exit_gate[h] * a;
            ns[h] = st[h] + eff * (xt[h] - st[h]);
        }
    }
}

void state_update_bwd(
    const float* d_new_state, const float* state, const float* x,
    const float* w_su, const float* base_alpha_raw, const float* exit_gate,
    const float* saved_alpha, float* d_state, float* d_x, float* d_loop_input, int T, int H) {
    std::vector<float> base_sp(H);
    for (int h = 0; h < H; ++h) base_sp[h] = softplus_f(base_alpha_raw[h]);
    std::vector<float> d_gl(H);
    for (int t = 0; t < T; ++t) {
        const float* dns = d_new_state + static_cast<size_t>(t) * H;
        const float* st = state + static_cast<size_t>(t) * H;
        const float* xt = x + static_cast<size_t>(t) * H;
        const float* sa = saved_alpha + static_cast<size_t>(t) * H;
        float* dst = d_state + static_cast<size_t>(t) * H;
        float* dxt = d_x + static_cast<size_t>(t) * H;
        float* dli = d_loop_input + static_cast<size_t>(t) * H;
        for (int h = 0; h < H; ++h) {
            float a = sa[h];
            float eff = exit_gate[h] * a;
            dxt[h] = dns[h] * eff;
            dst[h] += dns[h] * (1.0f - eff);
            float d_eff = dns[h] * (xt[h] - st[h]);
            float d_a = d_eff * exit_gate[h];
            float sig = (base_sp[h] > 1e-12f) ? (a / base_sp[h]) : 0.0f;
            d_gl[h] = d_a * base_sp[h] * sig * (1.0f - sig);
        }
        for (int k = 0; k < H; ++k) {
            double acc = 0.0;
            for (int h = 0; h < H; ++h) acc += static_cast<double>(d_gl[h]) * w_su[h * H + k];
            dli[k] += static_cast<float>(acc);
        }
    }
}

// 7A. GDP Causal Conv1d (kernel=4) + SiLU
void gdp_conv1d_silu_fwd(
    const float* x_in, const float* w_conv, const float* b_conv,
    float* y_out, float* pre_silu, int T, int C) {
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            double acc = b_conv ? b_conv[c] : 0.0;
            // Causal kernel k=0..3: tap j reads x[t - (3 - j)] * w[c, j]
            for (int j = 0; j < 4; ++j) {
                int src_t = t - (3 - j);
                if (src_t >= 0) {
                    acc += static_cast<double>(x_in[static_cast<size_t>(src_t) * C + c]) * w_conv[c * 4 + j];
                }
            }
            float p = static_cast<float>(acc);
            pre_silu[static_cast<size_t>(t) * C + c] = p;
            y_out[static_cast<size_t>(t) * C + c] = silu_f(p);
        }
    }
}

void gdp_conv1d_silu_bwd(
    const float* dy_out, const float* pre_silu, const float* w_conv,
    float* dx_in, int T, int C) {
    std::vector<float> d_pre(static_cast<size_t>(T) * C);
    for (size_t i = 0; i < d_pre.size(); ++i) {
        d_pre[i] = dy_out[i] * silu_grad_f(pre_silu[i]);
    }
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            double acc = 0.0;
            for (int j = 0; j < 4; ++j) {
                int dst_t = t + (3 - j);
                if (dst_t < T) {
                    acc += static_cast<double>(d_pre[static_cast<size_t>(dst_t) * C + c]) * w_conv[c * 4 + j];
                }
            }
            dx_in[static_cast<size_t>(t) * C + c] = static_cast<float>(acc);
        }
    }
}

// 7B. GDP Householder m=3 Recurrence + L2-norm exact Forward & Backward
void gdp_householder_m3_fwd(
    const float* conv_out, const float* b_raw, const float* a_raw,
    const float* A_log, const float* dt_bias, const float* init_state,
    float* core_out, float* final_state,
    int T, int HV, int V, int HK, int K, int M) {
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(K));
    const int ratio = HV / HK;

    std::vector<double> H(static_cast<size_t>(HV) * K * V, 0.0);
    if (init_state) {
        for (size_t i = 0; i < H.size(); ++i) H[i] = init_state[i];
    }

    std::vector<double> k_norm(K), q_norm(K), dot_v(V);
    for (int hv = 0; hv < HV; ++hv) {
        const int ih = hv / ratio;
        const double neg_A = -std::exp(static_cast<double>(A_log[hv]));
        const double dt_b = dt_bias[hv];
        double* H_h = H.data() + static_cast<size_t>(hv) * K * V;

        for (int t = 0; t < T; ++t) {
            const float* pc = conv_out + static_cast<size_t>(t) * conv_dim;
            const double a_v = a_raw[static_cast<size_t>(t) * HV + hv];
            const double dec = std::exp(neg_A * static_cast<double>(softplus_f(static_cast<float>(a_v + dt_b))));
            for (int i = 0; i < K * V; ++i) H_h[i] *= dec;

            for (int s = 0; s < M; ++s) {
                const float* pk = pc + M * VDIM + s * KDIM + ih * K;
                double nsq = 0.0;
                for (int ik = 0; ik < K; ++ik) nsq += static_cast<double>(pk[ik]) * pk[ik];
                double inv = 1.0 / std::sqrt(nsq + 1e-6);
                for (int ik = 0; ik < K; ++ik) k_norm[ik] = pk[ik] * inv;

                const float* pv = pc + s * VDIM + hv * V;
                const double beta = sigmoid_d(b_raw[static_cast<size_t>(t) * M * HV + s * HV + hv]);
                for (int iv = 0; iv < V; ++iv) {
                    double d = 0.0;
                    for (int ik = 0; ik < K; ++ik) d += H_h[ik * V + iv] * k_norm[ik];
                    double vd = (pv[iv] - d) * beta;
                    for (int ik = 0; ik < K; ++ik) H_h[ik * V + iv] += vd * k_norm[ik];
                }
            }

            const float* pq = pc + M * VDIM + M * KDIM + ih * K;
            double qnsq = 0.0;
            for (int ik = 0; ik < K; ++ik) qnsq += static_cast<double>(pq[ik]) * pq[ik];
            double qinv = q_scale / std::sqrt(qnsq + 1e-6);
            for (int ik = 0; ik < K; ++ik) q_norm[ik] = pq[ik] * qinv;

            float* po = core_out + static_cast<size_t>(t) * VDIM + hv * V;
            for (int iv = 0; iv < V; ++iv) {
                double o = 0.0;
                for (int ik = 0; ik < K; ++ik) o += H_h[ik * V + iv] * q_norm[ik];
                po[iv] = static_cast<float>(o);
            }
        }
    }
    if (final_state) {
        for (size_t i = 0; i < H.size(); ++i) final_state[i] = static_cast<float>(H[i]);
    }
}

void gdp_householder_m3_bwd(
    const float* d_core_out, const float* d_final_state,
    const float* conv_out, const float* b_raw, const float* a_raw,
    const float* A_log, const float* dt_bias, const float* init_state,
    float* d_conv_out, float* d_b_raw, float* d_a_raw, float* d_init_state,
    int T, int HV, int V, int HK, int K, int M) {
    const int VDIM = HV * V;
    const int KDIM = HK * K;
    const int conv_dim = M * VDIM + (M + 1) * KDIM;
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(K));
    const int ratio = HV / HK;

    std::memset(d_conv_out, 0, static_cast<size_t>(T) * conv_dim * sizeof(float));
    std::memset(d_b_raw, 0, static_cast<size_t>(T) * M * HV * sizeof(float));
    std::memset(d_a_raw, 0, static_cast<size_t>(T) * HV * sizeof(float));

    // Per-head forward replay storing H after decay and after each Householder step (exact for CPU oracle)
    std::vector<double> H_hist(static_cast<size_t>(T) * (M + 1) * K * V);
    std::vector<double> H_pre_dec(static_cast<size_t>(T) * K * V);
    std::vector<double> dH(static_cast<size_t>(K) * V);
    std::vector<double> kn(static_cast<size_t>(M) * K), qn(K);
    std::vector<double> k_inv(M), beta_v(M);

    for (int hv = 0; hv < HV; ++hv) {
        const int ih = hv / ratio;
        const double neg_A = -std::exp(static_cast<double>(A_log[hv]));
        const double dt_b = dt_bias[hv];

        std::vector<double> H_cur(static_cast<size_t>(K) * V, 0.0);
        if (init_state) {
            const float* src = init_state + static_cast<size_t>(hv) * K * V;
            for (int i = 0; i < K * V; ++i) H_cur[i] = src[i];
        }

        // Forward trajectory for head hv
        for (int t = 0; t < T; ++t) {
            std::memcpy(&H_pre_dec[static_cast<size_t>(t) * K * V], H_cur.data(), K * V * sizeof(double));
            const float* pc = conv_out + static_cast<size_t>(t) * conv_dim;
            const double a_v = a_raw[static_cast<size_t>(t) * HV + hv];
            const double dec = std::exp(neg_A * static_cast<double>(softplus_f(static_cast<float>(a_v + dt_b))));
            for (int i = 0; i < K * V; ++i) H_cur[i] *= dec;
            std::memcpy(&H_hist[(static_cast<size_t>(t) * (M + 1) + 0) * K * V], H_cur.data(), K * V * sizeof(double));

            for (int s = 0; s < M; ++s) {
                const float* pk = pc + M * VDIM + s * KDIM + ih * K;
                double nsq = 0.0;
                for (int ik = 0; ik < K; ++ik) nsq += static_cast<double>(pk[ik]) * pk[ik];
                double inv = 1.0 / std::sqrt(nsq + 1e-6);
                const float* pv = pc + s * VDIM + hv * V;
                const double beta = sigmoid_d(b_raw[static_cast<size_t>(t) * M * HV + s * HV + hv]);
                for (int iv = 0; iv < V; ++iv) {
                    double d = 0.0;
                    for (int ik = 0; ik < K; ++ik) d += H_cur[ik * V + iv] * (pk[ik] * inv);
                    double vd = (pv[iv] - d) * beta;
                    for (int ik = 0; ik < K; ++ik) H_cur[ik * V + iv] += vd * (pk[ik] * inv);
                }
                std::memcpy(&H_hist[(static_cast<size_t>(t) * (M + 1) + s + 1) * K * V], H_cur.data(), K * V * sizeof(double));
            }
        }

        // Reverse pass
        std::fill(dH.begin(), dH.end(), 0.0);
        if (d_final_state) {
            const float* src = d_final_state + static_cast<size_t>(hv) * K * V;
            for (int i = 0; i < K * V; ++i) dH[i] = src[i];
        }

        for (int t = T - 1; t >= 0; --t) {
            const float* pc = conv_out + static_cast<size_t>(t) * conv_dim;
            float* dpc = d_conv_out + static_cast<size_t>(t) * conv_dim;

            // 1. Output readout: o[iv] = sum_k H_end[k, iv] * qn[k]
            const float* pq = pc + M * VDIM + M * KDIM + ih * K;
            double qnsq = 0.0;
            for (int ik = 0; ik < K; ++ik) qnsq += static_cast<double>(pq[ik]) * pq[ik];
            double qinv = 1.0 / std::sqrt(qnsq + 1e-6);
            for (int ik = 0; ik < K; ++ik) qn[ik] = pq[ik] * qinv * q_scale;

            const double* H_end = &H_hist[(static_cast<size_t>(t) * (M + 1) + M) * K * V];
            const float* d_o = d_core_out + static_cast<size_t>(t) * VDIM + hv * V;
            std::vector<double> d_qn(K, 0.0);
            for (int ik = 0; ik < K; ++ik) {
                double dq = 0.0;
                for (int iv = 0; iv < V; ++iv) {
                    dq += H_end[ik * V + iv] * d_o[iv];
                    dH[ik * V + iv] += qn[ik] * d_o[iv];
                }
                d_qn[ik] = dq * q_scale;
            }
            // L2-norm backward for q: d_pq = inv * (d_qn_unscaled - q_unit * dot(d_qn_unscaled, q_unit))
            double q_dot = 0.0;
            for (int ik = 0; ik < K; ++ik) q_dot += d_qn[ik] * (pq[ik] * qinv);
            float* d_pq = dpc + M * VDIM + M * KDIM + ih * K;
            for (int ik = 0; ik < K; ++ik) {
                d_pq[ik] += static_cast<float>(qinv * (d_qn[ik] - (pq[ik] * qinv) * q_dot));
            }

            // 2. Reverse through Householder steps s = M-1 .. 0:
            //    H_after = H_prev + beta * (v - H_prev^T k) k^T
            for (int s = M - 1; s >= 0; --s) {
                const double* H_prev = &H_hist[(static_cast<size_t>(t) * (M + 1) + s) * K * V];
                const float* pk = pc + M * VDIM + s * KDIM + ih * K;
                double nsq = 0.0;
                for (int ik = 0; ik < K; ++ik) nsq += static_cast<double>(pk[ik]) * pk[ik];
                double inv = 1.0 / std::sqrt(nsq + 1e-6);
                std::vector<double> ku(K);
                for (int ik = 0; ik < K; ++ik) ku[ik] = pk[ik] * inv;

                const float* pv = pc + s * VDIM + hv * V;
                const double b_in = b_raw[static_cast<size_t>(t) * M * HV + s * HV + hv];
                const double beta = sigmoid_d(b_in);

                // Compute forward dot_v[iv] = sum_k H_prev[k,iv] * ku[k], and g_v[iv] = sum_k dH[k,iv] * ku[k]
                std::vector<double> diff_v(V), g_v(V);
                double d_beta = 0.0;
                float* d_pv = dpc + s * VDIM + hv * V;
                for (int iv = 0; iv < V; ++iv) {
                    double dv = 0.0, gv = 0.0;
                    for (int ik = 0; ik < K; ++ik) {
                        dv += H_prev[ik * V + iv] * ku[ik];
                        gv += dH[ik * V + iv] * ku[ik];
                    }
                    diff_v[iv] = pv[iv] - dv;
                    g_v[iv] = gv;
                    d_pv[iv] += static_cast<float>(beta * gv);
                    d_beta += diff_v[iv] * gv;
                }
                d_b_raw[static_cast<size_t>(t) * M * HV + s * HV + hv] =
                    static_cast<float>(d_beta * beta * (1.0 - beta));

                // d_ku[ik] = sum_iv (dH[ik, iv] * beta * diff_v[iv] - beta * g_v[iv] * H_prev[ik, iv])
                std::vector<double> d_ku(K, 0.0);
                for (int ik = 0; ik < K; ++ik) {
                    double acc = 0.0;
                    for (int iv = 0; iv < V; ++iv) {
                        acc += beta * (dH[ik * V + iv] * diff_v[iv] - g_v[iv] * H_prev[ik * V + iv]);
                    }
                    d_ku[ik] = acc;
                }
                // L2-norm backward for k_s
                double k_dot = 0.0;
                for (int ik = 0; ik < K; ++ik) k_dot += d_ku[ik] * ku[ik];
                float* d_pk = dpc + M * VDIM + s * KDIM + ih * K;
                for (int ik = 0; ik < K; ++ik) {
                    d_pk[ik] += static_cast<float>(inv * (d_ku[ik] - ku[ik] * k_dot));
                }

                // Update dH <- dH_prev = dH - beta * ku * g_v^T
                for (int ik = 0; ik < K; ++ik) {
                    for (int iv = 0; iv < V; ++iv) {
                        dH[ik * V + iv] -= beta * ku[ik] * g_v[iv];
                    }
                }
            }

            // 3. Reverse through decay: H_dec = dec * H_pre_dec
            const double* H_pre = &H_pre_dec[static_cast<size_t>(t) * K * V];
            const double a_v = a_raw[static_cast<size_t>(t) * HV + hv];
            const double a_plus = a_v + dt_b;
            const double sp = softplus_f(static_cast<float>(a_plus));
            const double dec = std::exp(neg_A * sp);
            double d_dec = 0.0;
            for (int i = 0; i < K * V; ++i) {
                d_dec += dH[i] * H_pre[i];
                dH[i] *= dec;
            }
            // d(dec)/d(a_v) = dec * neg_A * sigmoid(a_v + dt_b)
            d_a_raw[static_cast<size_t>(t) * HV + hv] =
                static_cast<float>(d_dec * dec * neg_A * sigmoid_d(a_plus));
        }

        if (d_init_state) {
            float* dst = d_init_state + static_cast<size_t>(hv) * K * V;
            for (int i = 0; i < K * V; ++i) dst[i] = static_cast<float>(dH[i]);
        }
    }
}

// 7C. Gated Group RMSNorm (norm_before_gate=False, act=SiLU):
//     y_i = core_i * silu(z_i), out_i = y_i * rstd_g * w_i
void gdp_gated_group_rmsnorm_fwd(
    const float* core_out, const float* z, const float* w,
    float* out, int T, int D, int G, float eps) {
    const int num_groups = D / G;
    for (int t = 0; t < T; ++t) {
        const float* ct = core_out + static_cast<size_t>(t) * D;
        const float* zt = z + static_cast<size_t>(t) * D;
        float* ot = out + static_cast<size_t>(t) * D;
        for (int g = 0; g < num_groups; ++g) {
            const int base = g * G;
            double ss = 0.0;
            std::vector<double> y(G);
            for (int i = 0; i < G; ++i) {
                y[i] = static_cast<double>(ct[base + i]) * silu_f(zt[base + i]);
                ss += y[i] * y[i];
            }
            double rstd = 1.0 / std::sqrt(ss / G + eps);
            for (int i = 0; i < G; ++i) {
                ot[base + i] = static_cast<float>(y[i] * rstd * w[base + i]);
            }
        }
    }
}

void gdp_gated_group_rmsnorm_bwd(
    const float* d_out, const float* core_out, const float* z, const float* w,
    float* d_core_out, float* d_z, int T, int D, int G, float eps) {
    const int num_groups = D / G;
    for (int t = 0; t < T; ++t) {
        const float* dot = d_out + static_cast<size_t>(t) * D;
        const float* ct = core_out + static_cast<size_t>(t) * D;
        const float* zt = z + static_cast<size_t>(t) * D;
        float* dct = d_core_out + static_cast<size_t>(t) * D;
        float* dzt = d_z + static_cast<size_t>(t) * D;
        for (int g = 0; g < num_groups; ++g) {
            const int base = g * G;
            double ss = 0.0;
            std::vector<double> y(G);
            for (int i = 0; i < G; ++i) {
                y[i] = static_cast<double>(ct[base + i]) * silu_f(zt[base + i]);
                ss += y[i] * y[i];
            }
            double rstd = 1.0 / std::sqrt(ss / G + eps);
            double dot_gy = 0.0;
            for (int i = 0; i < G; ++i) {
                dot_gy += static_cast<double>(dot[base + i]) * w[base + i] * y[i];
            }
            double coeff = dot_gy * rstd * rstd / G;
            for (int i = 0; i < G; ++i) {
                double dy = (static_cast<double>(dot[base + i]) * w[base + i] - y[i] * coeff) * rstd;
                float zv = zt[base + i];
                dct[base + i] = static_cast<float>(dy * silu_f(zv));
                dzt[base + i] = static_cast<float>(dy * ct[base + i] * silu_grad_f(zv));
            }
        }
    }
}

// 8. NoPE GQA Attention (causal + doc/branch tree mask)
namespace {
inline bool attn_can_attend(int q, int k, const int32_t* doc_ids, const int8_t* branch_ids) {
    if (k > q) return false;
    if (doc_ids && doc_ids[q] != doc_ids[k]) return false;
    if (branch_ids) {
        int8_t bq = branch_ids[q], bk = branch_ids[k];
        if (bk != 0 && bk != bq) return false;
    }
    return true;
}
} // namespace

void nope_attn_fwd(
    const float* Q, const float* K, const float* V,
    const int32_t* doc_ids, const int8_t* branch_ids,
    float* O, float* LSE, int T, int HQ, int HKV, int HD) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    const int gqa = HQ / HKV;
    std::vector<double> scores(T);
    for (int hq = 0; hq < HQ; ++hq) {
        const int hkv = hq / gqa;
        for (int q = 0; q < T; ++q) {
            const float* qp = Q + (static_cast<size_t>(q) * HQ + hq) * HD;
            double mx = -1e300;
            for (int k = 0; k <= q; ++k) {
                if (!attn_can_attend(q, k, doc_ids, branch_ids)) { scores[k] = -1e300; continue; }
                const float* kp = K + (static_cast<size_t>(k) * HKV + hkv) * HD;
                double s = 0.0;
                for (int d = 0; d < HD; ++d) s += static_cast<double>(qp[d]) * kp[d];
                s *= scale;
                scores[k] = s;
                if (s > mx) mx = s;
            }
            double sum_e = 0.0;
            for (int k = 0; k <= q; ++k) {
                if (!attn_can_attend(q, k, doc_ids, branch_ids)) continue;
                sum_e += std::exp(scores[k] - mx);
            }
            double lse = mx + std::log(sum_e);
            LSE[static_cast<size_t>(q) * HQ + hq] = static_cast<float>(lse);
            float* op = O + (static_cast<size_t>(q) * HQ + hq) * HD;
            std::vector<double> acc(HD, 0.0);
            for (int k = 0; k <= q; ++k) {
                if (!attn_can_attend(q, k, doc_ids, branch_ids)) continue;
                double p = std::exp(scores[k] - lse);
                const float* vp = V + (static_cast<size_t>(k) * HKV + hkv) * HD;
                for (int d = 0; d < HD; ++d) acc[d] += p * vp[d];
            }
            for (int d = 0; d < HD; ++d) op[d] = static_cast<float>(acc[d]);
        }
    }
}

void nope_attn_bwd(
    const float* dO, const float* Q, const float* K, const float* V,
    const float* O, const float* LSE,
    const int32_t* doc_ids, const int8_t* branch_ids,
    float* dQ, float* dK, float* dV, int T, int HQ, int HKV, int HD) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    const int gqa = HQ / HKV;
    std::memset(dQ, 0, static_cast<size_t>(T) * HQ * HD * sizeof(float));
    std::memset(dK, 0, static_cast<size_t>(T) * HKV * HD * sizeof(float));
    std::memset(dV, 0, static_cast<size_t>(T) * HKV * HD * sizeof(float));

    for (int hq = 0; hq < HQ; ++hq) {
        const int hkv = hq / gqa;
        for (int q = 0; q < T; ++q) {
            const float* qp = Q + (static_cast<size_t>(q) * HQ + hq) * HD;
            const float* op = O + (static_cast<size_t>(q) * HQ + hq) * HD;
            const float* dop = dO + (static_cast<size_t>(q) * HQ + hq) * HD;
            float* dqp = dQ + (static_cast<size_t>(q) * HQ + hq) * HD;
            const double lse = LSE[static_cast<size_t>(q) * HQ + hq];
            double Di = 0.0;
            for (int d = 0; d < HD; ++d) Di += static_cast<double>(dop[d]) * op[d];

            for (int k = 0; k <= q; ++k) {
                if (!attn_can_attend(q, k, doc_ids, branch_ids)) continue;
                const float* kp = K + (static_cast<size_t>(k) * HKV + hkv) * HD;
                const float* vp = V + (static_cast<size_t>(k) * HKV + hkv) * HD;
                float* dkp = dK + (static_cast<size_t>(k) * HKV + hkv) * HD;
                float* dvp = dV + (static_cast<size_t>(k) * HKV + hkv) * HD;

                double s = 0.0, dP = 0.0;
                for (int d = 0; d < HD; ++d) {
                    s += static_cast<double>(qp[d]) * kp[d];
                    dP += static_cast<double>(dop[d]) * vp[d];
                }
                double p = std::exp(s * scale - lse);
                double dS = p * (dP - Di) * scale;
                for (int d = 0; d < HD; ++d) {
                    dvp[d] += static_cast<float>(p * dop[d]);
                    dqp[d] += static_cast<float>(dS * kp[d]);
                    dkp[d] += static_cast<float>(dS * qp[d]);
                }
            }
        }
    }
}

// 9. Chunked Cross-Entropy (131K vocab, zero [T, V] allocation)
CeLossResult chunked_ce_fwd_bwd(
    const float* H, const float* W_lm, const int32_t* labels,
    float* dH, int T, int D, int V, int vocab_chunk, float loss_scale) {
    CeLossResult res;
    std::memset(dH, 0, static_cast<size_t>(T) * D * sizeof(float));
    std::vector<double> tile(vocab_chunk);

    for (int t = 0; t < T; ++t) {
        int32_t tgt = labels[t];
        if (tgt < 0 || tgt >= V) continue;
        res.valid_tokens++;
        const float* ht = H + static_cast<size_t>(t) * D;
        float* dht = dH + static_cast<size_t>(t) * D;

        // Pass 1: online LSE + target logit
        double m = -1e300;
        double sum_e = 0.0;
        double tgt_logit = 0.0;
        for (int v0 = 0; v0 < V; v0 += vocab_chunk) {
            int vc = std::min(vocab_chunk, V - v0);
            double local_m = -1e300;
            for (int j = 0; j < vc; ++j) {
                const float* wv = W_lm + static_cast<size_t>(v0 + j) * D;
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += static_cast<double>(ht[d]) * wv[d];
                tile[j] = s;
                if (s > local_m) local_m = s;
                if (v0 + j == tgt) tgt_logit = s;
            }
            double new_m = std::max(m, local_m);
            sum_e = sum_e * std::exp(m - new_m);
            for (int j = 0; j < vc; ++j) sum_e += std::exp(tile[j] - new_m);
            m = new_m;
        }
        double lse = m + std::log(sum_e);
        res.total_nll += (lse - tgt_logit);

        // Pass 2: dH[t] = loss_scale * sum_v (softmax_v - 1_{v==tgt}) * W_lm[v]
        std::vector<double> acc(D, 0.0);
        for (int v0 = 0; v0 < V; v0 += vocab_chunk) {
            int vc = std::min(vocab_chunk, V - v0);
            for (int j = 0; j < vc; ++j) {
                const float* wv = W_lm + static_cast<size_t>(v0 + j) * D;
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += static_cast<double>(ht[d]) * wv[d];
                double p = std::exp(s - lse);
                double dl = (p - ((v0 + j == tgt) ? 1.0 : 0.0)) * loss_scale;
                for (int d = 0; d < D; ++d) acc[d] += dl * wv[d];
            }
        }
        for (int d = 0; d < D; ++d) dht[d] = static_cast<float>(acc[d]);
    }
    return res;
}

// 10. Preference & KL Loss Formulas
DpoLossResult dpo_loss_and_grads(
    double pi_chosen, double pi_rejected,
    double ref_chosen, double ref_rejected,
    double beta, double label_smoothing) {
    DpoLossResult r;
    r.reward_chosen = beta * (pi_chosen - ref_chosen);
    r.reward_rejected = beta * (pi_rejected - ref_rejected);
    r.margin = r.reward_chosen - r.reward_rejected;
    double eps = std::clamp(label_smoothing, 0.0, 0.5);
    r.loss = -(1.0 - eps) * log_sigmoid_d(r.margin) - eps * log_sigmoid_d(-r.margin);
    // dL/d(margin) = -(1 - eps)*(1 - sig(m)) + eps*sig(m) = sig(m) - (1 - eps)
    double d_margin = sigmoid_d(r.margin) - (1.0 - eps);
    r.grad_pi_chosen = d_margin * beta;
    r.grad_pi_rejected = -d_margin * beta;
    return r;
}

DpoLossResult simpo_loss_and_grads(
    double pi_chosen, int chosen_tokens,
    double pi_rejected, int rejected_tokens,
    double beta, double gamma, double label_smoothing) {
    DpoLossResult r;
    double lc = std::max(1, chosen_tokens);
    double lr = std::max(1, rejected_tokens);
    r.reward_chosen = beta * (pi_chosen / lc);
    r.reward_rejected = beta * (pi_rejected / lr);
    r.margin = r.reward_chosen - r.reward_rejected - gamma;
    double eps = std::clamp(label_smoothing, 0.0, 0.5);
    r.loss = -(1.0 - eps) * log_sigmoid_d(r.margin) - eps * log_sigmoid_d(-r.margin);
    double d_margin = sigmoid_d(r.margin) - (1.0 - eps);
    r.grad_pi_chosen = d_margin * (beta / lc);
    r.grad_pi_rejected = -d_margin * (beta / lr);
    return r;
}

DpoLossResult apo_zero_loss_and_grads(
    double pi_chosen, double pi_rejected,
    double ref_chosen, double ref_rejected,
    double beta) {
    // APO-zero: L = 1 - sigmoid(r_c) + sigmoid(r_r)
    DpoLossResult r;
    r.reward_chosen = beta * (pi_chosen - ref_chosen);
    r.reward_rejected = beta * (pi_rejected - ref_rejected);
    r.margin = r.reward_chosen - r.reward_rejected;
    double sc = sigmoid_d(r.reward_chosen);
    double sr = sigmoid_d(r.reward_rejected);
    r.loss = (1.0 - sc) + sr;
    r.grad_pi_chosen = -sc * (1.0 - sc) * beta;
    r.grad_pi_rejected = sr * (1.0 - sr) * beta;
    return r;
}

DpoLossResult apo_down_loss_and_grads(
    double pi_chosen, double pi_rejected,
    double ref_chosen, double ref_rejected,
    double beta) {
    // APO-down: L = sigmoid(r_c) + (1 - sigmoid(r_c - r_r))
    DpoLossResult r;
    r.reward_chosen = beta * (pi_chosen - ref_chosen);
    r.reward_rejected = beta * (pi_rejected - ref_rejected);
    r.margin = r.reward_chosen - r.reward_rejected;
    double sc = sigmoid_d(r.reward_chosen);
    double sm = sigmoid_d(r.margin);
    r.loss = sc + (1.0 - sm);
    r.grad_pi_chosen = (sc * (1.0 - sc) - sm * (1.0 - sm)) * beta;
    r.grad_pi_rejected = (sm * (1.0 - sm)) * beta;
    return r;
}

void apply_rpo_sft_regularizer(
    DpoLossResult& res, double pi_chosen, int chosen_tokens, double sft_weight) {
    if (sft_weight <= 0.0 || chosen_tokens <= 0) return;
    double lc = static_cast<double>(chosen_tokens);
    res.loss += sft_weight * (-pi_chosen / lc);
    res.grad_pi_chosen += -sft_weight / lc;
}

KlPenaltyResult kl_penalty_and_grad(
    double pi_logp, double ref_logp, double kl_beta, int kl_type_id, double kl_clip) {
    KlPenaltyResult res;
    if (kl_beta <= 0.0) return res;
    double diff = pi_logp - ref_logp; // log(pi / ref)
    double clipped = std::clamp(diff, -kl_clip, kl_clip);
    bool in_range = (diff > -kl_clip && diff < kl_clip);
    if (kl_type_id == 0) {
        // Schulman k3: r - 1 - log(r) where r = ref / pi = exp(-clipped)
        double r = std::exp(-clipped);
        res.loss = kl_beta * (r - 1.0 + clipped);
        res.grad_pi = in_range ? (kl_beta * (1.0 - r)) : 0.0;
    } else if (kl_type_id == 1) {
        // k2: 0.5 * (log pi - log ref)^2
        res.loss = kl_beta * 0.5 * clipped * clipped;
        res.grad_pi = in_range ? (kl_beta * clipped) : 0.0;
    } else {
        // k1: log pi - log ref
        res.loss = kl_beta * clipped;
        res.grad_pi = in_range ? kl_beta : 0.0;
    }
    return res;
}

} // namespace d2c::train::ref

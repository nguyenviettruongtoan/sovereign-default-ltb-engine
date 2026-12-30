// sovereign_core.cpp — Native C++17 Kernel for Long-Term Sovereign Debt Default
//
// Models:
//   - Arellano (2008) short-term sovereign default (lambda = 1.0, psi = 0.0)
//   - Chatterjee & Eyigungor (2012) long-term bond maturity dilution (lambda < 1.0)
//   - Yue (2010) / Hatchondo-Martinez-Sapriza (2014) exact recovery haircut (psi >= 0)
//   - GDP-indexed coupon stabilization (eta >= 0)
//   - Countercyclical fiscal debt-brake ceiling D_bar(y)
//   - Extreme-Value Type I (Gumbel) taste shocks (Dvorkin et al. 2021) for
//     Lipschitz-continuous equilibrium fixed-point convergence
//
// Zero external dependencies; clean extern "C" ABI for ctypes portability across
// Windows (MSVC /O2), Linux (g++ -O3 -Wall -Wextra -Werror), and macOS (clang++).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(_WIN32)
#  if defined(SOVEREIGN_BUILD_DLL)
#    define SOV_API extern "C" __declspec(dllexport)
#  else
#    define SOV_API extern "C" __declspec(dllimport)
#  endif
#else
#  define SOV_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline double crra_utility(double c, double gamma) {
    if (std::fabs(gamma - 1.0) < 1e-12) {
        return std::log(c);
    }
    if (std::fabs(gamma - 2.0) < 1e-12) {
        return 1.0 - 1.0 / c;
    }
    if (std::fabs(gamma - 3.0) < 1e-12) {
        const double inv = 1.0 / c;
        return 0.5 * (1.0 - inv * inv);
    }
    if (std::fabs(gamma - 0.5) < 1e-12) {
        return 2.0 * (std::sqrt(c) - 1.0);
    }
    return (std::pow(c, 1.0 - gamma) - 1.0) / (1.0 - gamma);
}

inline double logsumexp_pair(double a, double b, double scale) {
    if (scale <= 1e-14) {
        return std::max(a, b);
    }
    const double m = std::max(a, b);
    const double diff_a = (a - m) / scale;
    const double diff_b = (b - m) / scale;
    return m + scale * std::log(std::exp(diff_a) + std::exp(diff_b));
}

inline double sigmoid_pair(double d_val, double r_val, double scale) {
    if (scale <= 1e-14) {
        return (d_val >= r_val) ? 1.0 : 0.0;
    }
    const double x = (d_val - r_val) / scale;
    if (x >= 50.0) return 1.0;
    if (x <= -50.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

// Fast deterministic SplitMix64 PRNG for thread-free Monte Carlo parity
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Map continuous debt value target_b into nearest grid index on sorted ascending b_grid (<= 0).
// Returns (low_idx, high_idx, w_high) for linear interpolation.
inline void interp_bracket(const double* grid, int n, double x, int& lo, int& hi, double& w_hi) {
    if (x <= grid[0]) {
        lo = 0; hi = 0; w_hi = 0.0; return;
    }
    if (x >= grid[n - 1]) {
        lo = n - 1; hi = n - 1; w_hi = 0.0; return;
    }
    int left = 0, right = n - 1;
    while (right - left > 1) {
        int mid = (left + right) >> 1;
        if (grid[mid] <= x) left = mid;
        else right = mid;
    }
    lo = left;
    hi = right;
    const double span = grid[hi] - grid[lo];
    w_hi = (span > 0.0) ? (x - grid[lo]) / span : 0.0;
}

inline int sample_discrete(const double* cdf_row, int n, double u) {
    // Linear/binary search on cumulative probabilities
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cdf_row[mid] < u) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

}  // namespace

// Check native library version / ABI handshake
SOV_API int32_t sovereign_core_version() {
    return 10001;
}

// Solve the sovereign default equilibrium using nested/joint damped iteration
// with Extreme-Value Type I taste shocks and exact 2D default recovery state.
//
// Inputs:
//   nb, ny          : grid sizes
//   b_grid[nb]      : ascending net foreign asset grid (b <= 0, b[nb-1] == 0)
//   y_grid[ny]      : ascending endowment grid (y > 0)
//   y_def[ny]       : endowment while in autarky/default
//   debt_mult[ny]   : GDP-indexation multiplier m(y; eta) on coupon/principal
//   d_cap[ny]       : maximum allowed debt stock (-b' <= d_cap[j]) under fiscal rule
//   trans[ny*ny]    : row-major Markov transition matrix P(y' | y)
//   q_init[nb*ny]   : optional initial bond price guess (or nullptr for risk-free init)
//   beta, gamma, r  : discount factor, CRRA risk aversion, risk-free rate
//   lambda_mat      : fraction of bond maturing per period in (0, 1]
//   coupon_z        : coupon rate on surviving fraction (1 - lambda_mat)
//   theta_reentry   : re-entry probability from default
//   recovery_psi    : fraction of defaulted debt retained on re-entry in [0, 1)
//   rho_b, rho_d    : Gumbel taste-shock scales for debt choice & default choice
//   c_min           : minimum feasible consumption threshold
//   damp_v, damp_q  : damping factors in (0, 1]
//   max_iter        : maximum outer equilibrium iterations
//   howard_steps    : inner policy-evaluation steps per Bellman update
//   tol_v, tol_q    : convergence tolerances
//
// Outputs (caller allocated, row-major [nb * ny] except policy_b_idx [nb * ny] and choice_probs [nb * ny * nb] optional):
//   out_V[nb*ny], out_VR[nb*ny], out_VD[nb*ny], out_q[nb*ny], out_qd[nb*ny],
//   out_dprob[nb*ny], out_qbar[nb*ny], out_pchoice[nb*ny*nb] (nullable),
//   out_metrics[4] = {iters_done, final_dv, final_dq, converged_flag}
SOV_API int32_t solve_sovereign_equilibrium(
    int32_t nb,
    int32_t ny,
    const double* b_grid,
    const double* y_grid,
    const double* y_def,
    const double* debt_mult,
    const double* d_cap,
    const double* trans,
    const double* q_init,
    double beta,
    double gamma,
    double r,
    double lambda_mat,
    double coupon_z,
    double theta_reentry,
    double recovery_psi,
    double rho_b,
    double rho_d,
    double c_min,
    double damp_v,
    double damp_q,
    int32_t max_iter,
    int32_t howard_steps,
    double tol_v,
    double tol_q,
    double* out_V,
    double* out_VR,
    double* out_VD,
    double* out_q,
    double* out_qd,
    double* out_dprob,
    double* out_qbar,
    double* out_pchoice,
    double* out_metrics
) {
    if (nb <= 1 || ny <= 0 || !b_grid || !y_grid || !y_def || !debt_mult || !d_cap || !trans) {
        return -1;
    }

    const int32_t n_states = nb * ny;
    const double inv_1pr = 1.0 / (1.0 + r);
    const double surv = 1.0 - lambda_mat;
    const double base_flow = lambda_mat + surv * coupon_z;
    const double q_rf_default = base_flow / (r + lambda_mat);

    // Precompute recovery interpolation mapping: psi * b[i]
    std::vector<int> rec_lo(nb), rec_hi(nb);
    std::vector<double> rec_whi(nb);
    for (int i = 0; i < nb; ++i) {
        interp_bracket(b_grid, nb, recovery_psi * b_grid[i], rec_lo[i], rec_hi[i], rec_whi[i]);
    }

    // Precompute default flow utilities u(y_def[j])
    std::vector<double> u_def(ny);
    for (int j = 0; j < ny; ++j) {
        const double c = std::max(y_def[j], c_min);
        u_def[j] = crra_utility(c, gamma);
    }

    // Precompute minimum feasible b' index per endowment state (fiscal rule cap)
    std::vector<int> min_bp_idx(ny, 0);
    for (int j = 0; j < ny; ++j) {
        const double b_floor = -d_cap[j];
        int k_min = 0;
        while (k_min < nb - 1 && b_grid[k_min] < b_floor - 1e-12) {
            ++k_min;
        }
        min_bp_idx[j] = k_min;
    }

    // Initialize arrays
    std::vector<double> V(n_states, 0.0);
    std::vector<double> VR(n_states, 0.0);
    std::vector<double> VD(n_states, 0.0);
    std::vector<double> q(n_states, q_rf_default);
    std::vector<double> qd(n_states, 0.0);
    std::vector<double> dprob(n_states, 0.0);
    std::vector<double> qbar(n_states, q_rf_default);

    if (q_init != nullptr) {
        for (int idx = 0; idx < n_states; ++idx) {
            q[idx] = std::max(0.0, q_init[idx]);
            qbar[idx] = q[idx];
        }
    }

    // Initialize value functions with autarky steady guess so magnitudes start reasonable
    for (int j = 0; j < ny; ++j) {
        const double v0 = u_def[j] / (1.0 - beta);
        for (int i = 0; i < nb; ++i) {
            V[i * ny + j] = v0;
            VR[i * ny + j] = v0;
            VD[i * ny + j] = v0;
        }
    }

    // Scratch buffers
    std::vector<double> EV(n_states, 0.0);
    std::vector<double> EVD(n_states, 0.0);
    std::vector<double> EV_rec(n_states, 0.0);
    std::vector<double> V_new(n_states, 0.0);
    std::vector<double> VR_new(n_states, 0.0);
    std::vector<double> VD_new(n_states, 0.0);
    std::vector<double> q_new(n_states, 0.0);
    std::vector<double> qd_new(n_states, 0.0);
    std::vector<double> qbar_new(n_states, 0.0);
    std::vector<double> dprob_new(n_states, 0.0);
    std::vector<double> W_row(nb, 0.0);
    std::vector<double> probs_row(nb, 0.0);
    std::vector<double> payoff_state(n_states, 0.0);
    std::vector<double> pchoice_all(static_cast<size_t>(nb) * ny * nb, 0.0);
    std::vector<double> u_plus_ent(n_states, 0.0);
    std::vector<double> d_ent_cache(n_states, 0.0);
    std::vector<double> q_col(nb, 0.0);
    std::vector<double> ev_col(nb, 0.0);

    const double neg_inf = -1e100;
    double final_dv = 1e100;
    double final_dq = 1e100;
    int32_t iter = 0;
    int32_t converged = 0;

    for (iter = 1; iter <= max_iter; ++iter) {
        // 1. Compute expected continuation values EV[k, j] = sum_jp P[j, jp] V[k, jp]
        for (int i = 0; i < nb; ++i) {
            const int base = i * ny;
            for (int j = 0; j < ny; ++j) {
                const double* prow = trans + j * ny;
                double s_v = 0.0;
                double s_vd = 0.0;
                for (int jp = 0; jp < ny; ++jp) {
                    const double p = prow[jp];
                    s_v += p * V[base + jp];
                    s_vd += p * VD[base + jp];
                }
                EV[base + j] = s_v;
                EVD[base + j] = s_vd;
            }
        }

        // Interpolate EV at recovery debt level psi * b[i]
        for (int i = 0; i < nb; ++i) {
            const int lo = rec_lo[i];
            const int hi = rec_hi[i];
            const double w = rec_whi[i];
            for (int j = 0; j < ny; ++j) {
                EV_rec[i * ny + j] = (1.0 - w) * EV[lo * ny + j] + w * EV[hi * ny + j];
            }
        }

        // 2. Bellman improvement over (i, j) + cache static Howard utility & entropy terms
        for (int j = 0; j < ny; ++j) {
            const double yj = y_grid[j];
            const double mj = debt_mult[j];
            const double uj_def = u_def[j];
            const int k_min = min_bp_idx[j];

            for (int k = 0; k < nb; ++k) {
                q_col[k] = q[k * ny + j];
                ev_col[k] = EV[k * ny + j];
            }

            for (int i = 0; i < nb; ++i) {
                const int idx = i * ny + j;
                const double bi = b_grid[i];
                const double cash_in = yj + mj * base_flow * bi;
                const double surv_b = surv * bi;

                // Evaluate all feasible b' choices (contiguous L1 cache access on q_col / ev_col)
                double w_max = neg_inf;
                int best_k = nb - 1;
                for (int k = k_min; k < nb; ++k) {
                    const double bp = b_grid[k];
                    const double c = cash_in + q_col[k] * (surv_b - bp);
                    if (c > c_min) {
                        const double val = crra_utility(c, gamma) + beta * ev_col[k];
                        W_row[k] = val;
                        if (val > w_max) {
                            w_max = val;
                            best_k = k;
                        }
                    } else {
                        W_row[k] = neg_inf;
                    }
                }

                double vr_val = 0.0;
                double u_ent_val = 0.0;
                double* prow_out = pchoice_all.data() + static_cast<size_t>(idx) * nb;
                for (int k = 0; k < nb; ++k) prow_out[k] = 0.0;

                if (w_max <= -1e90) {
                    const double ucmin = crra_utility(c_min, gamma);
                    vr_val = ucmin + beta * ev_col[nb - 1];
                    u_ent_val = ucmin;
                    prow_out[nb - 1] = 1.0;
                } else if (rho_b <= 1e-14) {
                    vr_val = w_max;
                    const double c_best = std::max(cash_in + q_col[best_k] * (surv_b - b_grid[best_k]), c_min);
                    u_ent_val = crra_utility(c_best, gamma);
                    prow_out[best_k] = 1.0;
                } else {
                    double sum_exp = 0.0;
                    for (int k = k_min; k < nb; ++k) {
                        if (W_row[k] > -1e90) {
                            const double z = (W_row[k] - w_max) / rho_b;
                            const double e = (z > -60.0) ? std::exp(z) : 0.0;
                            probs_row[k] = e;
                            sum_exp += e;
                        } else {
                            probs_row[k] = 0.0;
                        }
                    }
                    const double inv_sum = 1.0 / sum_exp;
                    const double log_sum = std::log(sum_exp);
                    double exp_u = 0.0;
                    double ent = 0.0;
                    for (int k = k_min; k < nb; ++k) {
                        const double pk = probs_row[k] * inv_sum;
                        prow_out[k] = pk;
                        if (pk > 1e-15) {
                            // Exact identity: W_row[k] - beta*ev_col[k] == u(c_k)
                            exp_u += pk * (W_row[k] - beta * ev_col[k]);
                            ent -= pk * ((W_row[k] - w_max) / rho_b - log_sum);
                        }
                    }
                    u_ent_val = exp_u + rho_b * ent;
                    vr_val = w_max + rho_b * log_sum;
                }

                const double vd_val = uj_def + beta * (theta_reentry * EV_rec[idx] + (1.0 - theta_reentry) * EVD[idx]);
                const double dp = sigmoid_pair(vd_val, vr_val, rho_d);
                const double v_val = logsumexp_pair(vr_val, vd_val, rho_d);

                double d_ent = 0.0;
                if (rho_d > 1e-14) {
                    if (dp > 1e-15) d_ent -= dp * std::log(dp);
                    if (1.0 - dp > 1e-15) d_ent -= (1.0 - dp) * std::log(1.0 - dp);
                }

                u_plus_ent[idx] = u_ent_val;
                d_ent_cache[idx] = rho_d * d_ent;
                VR_new[idx] = vr_val;
                VD_new[idx] = vd_val;
                dprob_new[idx] = dp;
                V_new[idx] = v_val;
            }
        }

        // 3. Fast Howard policy evaluation using precomputed flow utility + entropy
        // Avoids ALL repeated pow()/log() calls inside the inner loop (exact algebra!)
        if (howard_steps > 0) {
            for (int h = 0; h < howard_steps; ++h) {
                for (int i = 0; i < nb; ++i) {
                    const int base = i * ny;
                    for (int j = 0; j < ny; ++j) {
                        const double* prow = trans + j * ny;
                        double s_v = 0.0, s_vd = 0.0;
                        for (int jp = 0; jp < ny; ++jp) {
                            s_v += prow[jp] * V_new[base + jp];
                            s_vd += prow[jp] * VD_new[base + jp];
                        }
                        EV[base + j] = s_v;
                        EVD[base + j] = s_vd;
                    }
                }
                for (int i = 0; i < nb; ++i) {
                    const int lo = rec_lo[i], hi = rec_hi[i];
                    const double w = rec_whi[i];
                    for (int j = 0; j < ny; ++j) {
                        EV_rec[i * ny + j] = (1.0 - w) * EV[lo * ny + j] + w * EV[hi * ny + j];
                    }
                }
                for (int j = 0; j < ny; ++j) {
                    const double uj_def = u_def[j];
                    const int k_min = min_bp_idx[j];
                    for (int k = k_min; k < nb; ++k) {
                        ev_col[k] = EV[k * ny + j];
                    }
                    for (int i = 0; i < nb; ++i) {
                        const int idx = i * ny + j;
                        const double* prow_p = pchoice_all.data() + static_cast<size_t>(idx) * nb;
                        double cont_ev = 0.0;
                        for (int k = k_min; k < nb; ++k) {
                            const double pk = prow_p[k];
                            if (pk > 1e-15) {
                                cont_ev += pk * ev_col[k];
                            }
                        }
                        const double vr_ev = u_plus_ent[idx] + beta * cont_ev;
                        const double vd_ev = uj_def + beta * (theta_reentry * EV_rec[idx] + (1.0 - theta_reentry) * EVD[idx]);
                        const double dp = dprob_new[idx];
                        VR_new[idx] = vr_ev;
                        VD_new[idx] = vd_ev;
                        V_new[idx] = (1.0 - dp) * vr_ev + dp * vd_ev + d_ent_cache[idx];
                    }
                }
            }
        }

        // 4. Update equilibrium bond price schedule q(b', y) and defaulted claim value qd(b, y)
        for (int i = 0; i < nb; ++i) {
            for (int j = 0; j < ny; ++j) {
                const int idx = i * ny + j;
                const double* prow_p = pchoice_all.data() + static_cast<size_t>(idx) * nb;
                double qb = 0.0;
                for (int k = min_bp_idx[j]; k < nb; ++k) {
                    const double pk = prow_p[k];
                    if (pk > 0.0) {
                        qb += pk * q[k * ny + j];
                    }
                }
                qbar_new[idx] = qb;
                const double dp = dprob_new[idx];
                const double cont_repay = debt_mult[j] * base_flow + surv * qb;
                payoff_state[idx] = (1.0 - dp) * cont_repay + dp * qd[idx];
            }
        }

        // Expected bond price for new debt b' = b_grid[i]
        for (int i = 0; i < nb; ++i) {
            const int base = i * ny;
            for (int j = 0; j < ny; ++j) {
                const double* prow = trans + j * ny;
                double eq = 0.0;
                for (int jp = 0; jp < ny; ++jp) {
                    eq += prow[jp] * payoff_state[base + jp];
                }
                q_new[base + j] = inv_1pr * eq;
            }
        }

        // Defaulted bond recovery value qd(b, y)
        if (recovery_psi > 0.0) {
            for (int i = 0; i < nb; ++i) {
                const int lo = rec_lo[i], hi = rec_hi[i];
                const double w = rec_whi[i];
                for (int j = 0; j < ny; ++j) {
                    const double* prow = trans + j * ny;
                    double eqd = 0.0;
                    for (int jp = 0; jp < ny; ++jp) {
                        const double p_re = (1.0 - w) * payoff_state[lo * ny + jp] + w * payoff_state[hi * ny + jp];
                        eqd += prow[jp] * (theta_reentry * recovery_psi * p_re + (1.0 - theta_reentry) * qd[i * ny + jp]);
                    }
                    qd_new[i * ny + j] = inv_1pr * eqd;
                }
            }
        } else {
            std::fill(qd_new.begin(), qd_new.end(), 0.0);
        }

        // 5. Compute sup-norm residuals and apply damping
        double max_dv = 0.0;
        double max_dq = 0.0;
        for (int idx = 0; idx < n_states; ++idx) {
            max_dv = std::max(max_dv, std::fabs(V_new[idx] - V[idx]));
            max_dq = std::max(max_dq, std::fabs(q_new[idx] - q[idx]));
            max_dq = std::max(max_dq, std::fabs(qd_new[idx] - qd[idx]));

            V[idx] = (1.0 - damp_v) * V[idx] + damp_v * V_new[idx];
            VR[idx] = (1.0 - damp_v) * VR[idx] + damp_v * VR_new[idx];
            VD[idx] = (1.0 - damp_v) * VD[idx] + damp_v * VD_new[idx];
            dprob[idx] = (1.0 - damp_v) * dprob[idx] + damp_v * dprob_new[idx];
            q[idx] = (1.0 - damp_q) * q[idx] + damp_q * q_new[idx];
            qd[idx] = (1.0 - damp_q) * qd[idx] + damp_q * qd_new[idx];
            qbar[idx] = qbar_new[idx];
        }

        final_dv = max_dv;
        final_dq = max_dq;

        if (max_dv < tol_v && max_dq < tol_q && iter >= 2) {
            converged = 1;
            break;
        }
    }

    // Copy outputs
    std::copy(V.begin(), V.end(), out_V);
    std::copy(VR.begin(), VR.end(), out_VR);
    std::copy(VD.begin(), VD.end(), out_VD);
    std::copy(q.begin(), q.end(), out_q);
    std::copy(qd.begin(), qd.end(), out_qd);
    std::copy(dprob.begin(), dprob.end(), out_dprob);
    std::copy(qbar.begin(), qbar.end(), out_qbar);
    if (out_pchoice != nullptr) {
        std::copy(pchoice_all.begin(), pchoice_all.end(), out_pchoice);
    }
    if (out_metrics != nullptr) {
        out_metrics[0] = static_cast<double>(std::min(iter, max_iter));
        out_metrics[1] = final_dv;
        out_metrics[2] = final_dq;
        out_metrics[3] = static_cast<double>(converged);
    }
    return 0;
}

// Fast Monte Carlo sovereign panel simulator with exact equilibrium policies.
// Simulates n_paths independent economies for n_periods (after n_burnin discarded periods).
//
// Outputs per path (out_panel_stats[n_paths * 8]):
//   [0] default_rate_per_period (in good standing -> default events / total periods)
//   [1] default_rate_annualized (1 - (1 - def_prob_in_standing)^4)
//   [2] mean_debt_to_y (in good standing, (-b) / (4*y) annualized? -> quarterly (-b)/y!)
//   [3] mean_spread_ann_bp (annualized spread in bp, good standing)
//   [4] std_spread_ann_bp
//   [5] corr_tb_y (trade-balance-to-GDP vs log(y) correlation in good standing)
//   [6] corr_spread_y (annualized spread vs log(y) correlation in good standing)
//   [7] mean_welfare_c (mean realized consumption in all states)
// Also optionally outputs per-period fraction in default (col 8 if n_cols == 9) and realized_ce_utility.
SOV_API int32_t simulate_sovereign_panel(
    int32_t nb,
    int32_t ny,
    const double* b_grid,
    const double* y_grid,
    const double* y_def,
    const double* debt_mult,
    const double* trans,
    const double* q,
    const double* dprob,
    const double* pchoice,
    double r,
    double lambda_mat,
    double coupon_z,
    double theta_reentry,
    double recovery_psi,
    int32_t n_paths,
    int32_t n_burnin,
    int32_t n_periods,
    uint64_t seed,
    double* out_stats  // size n_paths * 10
) {
    if (nb <= 1 || ny <= 0 || n_paths <= 0 || n_periods <= 0) {
        return -1;
    }

    const double surv = 1.0 - lambda_mat;
    const double base_flow = lambda_mat + surv * coupon_z;
    const double rf_ann = std::pow(1.0 + r, 4.0) - 1.0;

    // Precompute transition CDFs
    std::vector<double> trans_cdf(ny * ny, 0.0);
    for (int j = 0; j < ny; ++j) {
        double acc = 0.0;
        for (int jp = 0; jp < ny; ++jp) {
            acc += trans[j * ny + jp];
            trans_cdf[j * ny + jp] = acc;
        }
        trans_cdf[j * ny + (ny - 1)] = 1.0;
    }

    // Precompute choice CDFs
    std::vector<double> pchoice_cdf(static_cast<size_t>(nb) * ny * nb, 0.0);
    for (int idx = 0; idx < nb * ny; ++idx) {
        const double* src = pchoice + static_cast<size_t>(idx) * nb;
        double* dst = pchoice_cdf.data() + static_cast<size_t>(idx) * nb;
        double acc = 0.0;
        for (int k = 0; k < nb; ++k) {
            acc += src[k];
            dst[k] = acc;
        }
        dst[nb - 1] = 1.0;
    }

    // Precompute annualized spread matrix (bp)
    std::vector<double> spread_bp(nb * ny, 0.0);
    for (int idx = 0; idx < nb * ny; ++idx) {
        const double qv = std::max(q[idx], 1e-8);
        const double ytm = (base_flow / qv) - lambda_mat;
        const double ytm_ann = std::pow(std::max(1.0 + ytm, 1e-6), 4.0) - 1.0;
        spread_bp[idx] = (ytm_ann - rf_ann) * 10000.0;
    }

    // Nearest index for re-entry debt psi * b[i]
    std::vector<int> rec_idx(nb, nb - 1);
    for (int i = 0; i < nb; ++i) {
        const double target = recovery_psi * b_grid[i];
        int best = 0;
        double best_d = std::fabs(b_grid[0] - target);
        for (int k = 1; k < nb; ++k) {
            const double d = std::fabs(b_grid[k] - target);
            if (d < best_d) { best_d = d; best = k; }
        }
        rec_idx[i] = best;
    }

    const int mid_y = ny / 2;

    for (int p = 0; p < n_paths; ++p) {
        SplitMix64 rng(seed + static_cast<uint64_t>(p) * 1000003ULL + 17ULL);
        int b_idx = nb - 1;  // start with zero debt
        int y_idx = mid_y;
        int in_default = 0;

        int64_t n_standing = 0;
        int64_t n_def_events = 0;
        int64_t n_def_periods = 0;
        double sum_d_y = 0.0;
        double sum_sp = 0.0, sum_sp2 = 0.0;
        double sum_tb = 0.0, sum_tb2 = 0.0;
        double sum_ly = 0.0, sum_ly2 = 0.0;
        double sum_tb_ly = 0.0, sum_sp_ly = 0.0;
        double sum_c = 0.0;
        double sum_c_std = 0.0, sum_c2 = 0.0;
        double sum_y_all = 0.0;
        double sum_def_loss = 0.0;

        const int total_t = n_burnin + n_periods;
        for (int t = 0; t < total_t; ++t) {
            const bool record = (t >= n_burnin);
            const int state_idx = b_idx * ny + y_idx;

            if (in_default == 0) {
                const double u_def = rng.next_uniform();
                if (u_def < dprob[state_idx]) {
                    // Sovereign defaults this period
                    in_default = 1;
                    if (record) {
                        ++n_def_events;
                        ++n_def_periods;
                        const double c_d = y_def[y_idx];
                        sum_c += c_d;
                        sum_c2 += c_d * c_d;
                        sum_y_all += y_grid[y_idx];
                        sum_def_loss += (y_grid[y_idx] - c_d);
                    }
                    // Remain excluded this period; draw next y
                    const double u_y = rng.next_uniform();
                    y_idx = sample_discrete(trans_cdf.data() + y_idx * ny, ny, u_y);
                    continue;
                } else {
                    // Repay and choose next b'
                    const double u_b = rng.next_uniform();
                    const int bp_idx = sample_discrete(
                        pchoice_cdf.data() + static_cast<size_t>(state_idx) * nb, nb, u_b);
                    const double bi = b_grid[b_idx];
                    const double bp = b_grid[bp_idx];
                    const double yj = y_grid[y_idx];
                    const double q_val = q[bp_idx * ny + y_idx];
                    const double issuance = surv * bi - bp;
                    const double debt_service = -debt_mult[y_idx] * base_flow * bi;
                    const double net_transfer = debt_service - q_val * issuance;  // trade balance TB = y - c
                    const double c_val = yj - net_transfer;

                    if (record) {
                        ++n_standing;
                        const double d_y = (-bi) / yj;
                        const double sp = spread_bp[bp_idx * ny + y_idx];
                        const double tb_y = net_transfer / yj;
                        const double ly = std::log(yj);
                        sum_d_y += d_y;
                        sum_sp += sp;
                        sum_sp2 += sp * sp;
                        sum_tb += tb_y;
                        sum_tb2 += tb_y * tb_y;
                        sum_ly += ly;
                        sum_ly2 += ly * ly;
                        sum_tb_ly += tb_y * ly;
                        sum_sp_ly += sp * ly;
                        sum_c += c_val;
                        sum_c2 += c_val * c_val;
                        sum_y_all += yj;
                    }
                    b_idx = bp_idx;
                    const double u_y = rng.next_uniform();
                    y_idx = sample_discrete(trans_cdf.data() + y_idx * ny, ny, u_y);
                }
            } else {
                // Currently in default
                if (record) {
                    ++n_def_periods;
                    const double c_d = y_def[y_idx];
                    sum_c += c_d;
                    sum_c2 += c_d * c_d;
                    sum_y_all += y_grid[y_idx];
                    sum_def_loss += (y_grid[y_idx] - c_d);
                }
                const double u_re = rng.next_uniform();
                if (u_re < theta_reentry) {
                    in_default = 0;
                    b_idx = rec_idx[b_idx];
                }
                const double u_y = rng.next_uniform();
                y_idx = sample_discrete(trans_cdf.data() + y_idx * ny, ny, u_y);
            }
        }

        double* out = out_stats + p * 10;
        const double inv_T = 1.0 / static_cast<double>(n_periods);
        const double def_prob_stand = (n_standing + n_def_events > 0)
            ? static_cast<double>(n_def_events) / static_cast<double>(n_standing + n_def_events)
            : 0.0;
        const double def_rate_ann = 1.0 - std::pow(1.0 - def_prob_stand, 4.0);
        const double frac_in_def = static_cast<double>(n_def_periods) * inv_T;

        double mean_dy = 0.0, mean_sp = 0.0, std_sp = 0.0, corr_tb = 0.0, corr_sp = 0.0;
        if (n_standing > 2) {
            const double inv_s = 1.0 / static_cast<double>(n_standing);
            mean_dy = sum_d_y * inv_s;
            mean_sp = sum_sp * inv_s;
            const double var_sp = std::max(0.0, sum_sp2 * inv_s - mean_sp * mean_sp);
            std_sp = std::sqrt(var_sp);

            const double mean_tb = sum_tb * inv_s;
            const double var_tb = std::max(0.0, sum_tb2 * inv_s - mean_tb * mean_tb);
            const double mean_ly = sum_ly * inv_s;
            const double var_ly = std::max(0.0, sum_ly2 * inv_s - mean_ly * mean_ly);

            if (var_tb > 1e-16 && var_ly > 1e-16) {
                corr_tb = (sum_tb_ly * inv_s - mean_tb * mean_ly) / std::sqrt(var_tb * var_ly);
            }
            if (var_sp > 1e-16 && var_ly > 1e-16) {
                corr_sp = (sum_sp_ly * inv_s - mean_sp * mean_ly) / std::sqrt(var_sp * var_ly);
            }
        }
        const double mean_c = sum_c * inv_T;
        sum_c_std = std::sqrt(std::max(0.0, sum_c2 * inv_T - mean_c * mean_c));

        out[0] = def_prob_stand;
        out[1] = def_rate_ann;
        out[2] = mean_dy;
        out[3] = mean_sp;
        out[4] = std_sp;
        out[5] = corr_tb;
        out[6] = corr_sp;
        out[7] = frac_in_def;
        out[8] = sum_c_std / std::max(mean_c, 1e-12);  // consumption volatility (CV)
        out[9] = sum_def_loss / std::max(sum_y_all, 1e-12);  // realized output loss share
    }
    return 0;
}

"""Experiment 3: 20-Seed SMM Structural Identification, Recovery & Collinearity Audit."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from sovereign_debt import SovereignParams
from sovereign_debt.smm import (
    SMM_MOMENT_NAMES,
    asymptotic_se_and_corr,
    build_optimal_weight,
    compute_moments_and_cov,
    estimate_smm,
)


REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    true_beta = 0.953
    true_d1 = 0.24558
    true_params = SovereignParams(
        nb=51, ny=9, b_min=-1.05, beta=true_beta, gamma=2.0, r=0.01,
        lambda_mat=0.05, coupon_z=0.03, theta_reentry=0.0385,
        loss_mode="quadratic", d0=-0.18819, d1=true_d1,
        rho_y=0.90, sigma_eps=0.025, rho_b=0.003, rho_d=0.003,
        howard_steps=10, max_iter=450, tol_v=1e-6, tol_q=5e-6,
    )
    # Reference population moments & covariance (large panel)
    pop_moments, pop_cov = compute_moments_and_cov(
        true_params, n_paths=300, n_burnin=200, n_periods=320, seed=9001
    )
    W = build_optimal_weight(pop_cov, reg_frac=1e-3)

    # Jacobian & asymptotic sandwich SE / parameter collinearity at truth
    asym = asymptotic_se_and_corr(
        theta_hat=np.array([true_beta, true_d1]),
        base_params=true_params,
        sample_cov=pop_cov,
        weight_matrix=W,
        n_obs_paths=80,
        param_names=("beta", "d1"),
        eps_rel=(0.002, 0.004),
        n_paths=150,
        n_burnin=160,
        n_periods=260,
        seed=505,
    )
    se_asym = asym["se"]

    # 20 independent Monte Carlo country-panel realizations + perturbed starting values
    rng = np.random.default_rng(2026)
    records = []
    n_obs = 80
    for s in range(20):
        obs_seed = 4000 + s * 37
        # Observed finite-sample target moments from true DGP
        obs_m, obs_cov = compute_moments_and_cov(
            true_params, n_paths=n_obs, n_burnin=180, n_periods=280, seed=obs_seed
        )
        W_s = build_optimal_weight(obs_cov, reg_frac=2e-3)
        b0 = float(np.clip(true_beta + rng.uniform(-0.022, 0.015), 0.915, 0.972))
        d0_init = float(np.clip(true_d1 + rng.uniform(-0.045, 0.045), 0.17, 0.31))
        init_th = np.array([b0, d0_init], dtype=np.float64)

        res = estimate_smm(
            target_moments=obs_m,
            weight_matrix=W_s,
            base_params=true_params,
            theta_init=init_th,
            param_names=("beta", "d1"),
            bounds=((0.89, 0.980), (0.14, 0.36)),
            n_paths=80,
            n_burnin=160,
            n_periods=240,
            seed=7000 + s * 13,  # distinct simulation noise seed (honest SMM!)
            maxiter=45,
        )
        th_hat = res["theta_hat"]
        # 95% asymptotic CI around estimate using sandwich SE
        beta_lo = float(th_hat[0] - 1.96 * se_asym[0])
        beta_hi = float(th_hat[0] + 1.96 * se_asym[0])
        d1_lo = float(th_hat[1] - 1.96 * se_asym[1])
        d1_hi = float(th_hat[1] + 1.96 * se_asym[1])
        records.append({
            "trial": s,
            "beta_init": b0,
            "d1_init": d0_init,
            "beta_hat": float(th_hat[0]),
            "d1_hat": float(th_hat[1]),
            "beta_err": float(th_hat[0] - true_beta),
            "d1_err": float(th_hat[1] - true_d1),
            "beta_covered": int(beta_lo <= true_beta <= beta_hi),
            "d1_covered": int(d1_lo <= true_d1 <= d1_hi),
            "loss": float(res["loss"]),
            "nfev": int(res["nfev"]),
            "success": int(res["success"]),
        })

    df = pd.DataFrame(records)
    df.to_csv(REPORTS_DIR / "smm_recovery_trials.csv", index=False)

    # Objective-surface heatmap over (beta, d1) to expose exact identification ridge!
    beta_grid = np.linspace(0.925, 0.972, 11)
    d1_grid = np.linspace(0.195, 0.295, 11)
    from sovereign_debt.smm import smm_objective
    surf = np.zeros((len(beta_grid), len(d1_grid)), dtype=np.float64)
    for ib, bv in enumerate(beta_grid):
        for id1, dv in enumerate(d1_grid):
            lv, _ = smm_objective(
                np.array([bv, dv]), true_params, pop_moments, W,
                n_paths=60, n_burnin=120, n_periods=200, seed=1234,
            )
            surf[ib, id1] = np.log10(max(lv, 1e-6))

    summary = {
        "true_beta": true_beta,
        "true_d1": true_d1,
        "moment_names": SMM_MOMENT_NAMES,
        "pop_moments": pop_moments.tolist(),
        "asym_se_beta": float(se_asym[0]),
        "asym_se_d1": float(se_asym[1]),
        "param_corr_beta_d1": float(asym["corr"][0, 1]),
        "jacobian_cond": float(asym["cond_bread"][0]),
        "beta_mean_hat": float(df["beta_hat"].mean()),
        "beta_bias": float(df["beta_err"].mean()),
        "beta_rmse": float(np.sqrt(np.mean(df["beta_err"] ** 2))),
        "beta_cov95_pct": float(df["beta_covered"].mean() * 100.0),
        "d1_mean_hat": float(df["d1_hat"].mean()),
        "d1_bias": float(df["d1_err"].mean()),
        "d1_rmse": float(np.sqrt(np.mean(df["d1_err"] ** 2))),
        "d1_cov95_pct": float(df["d1_covered"].mean() * 100.0),
        "surface_beta": beta_grid.round(4).tolist(),
        "surface_d1": d1_grid.round(4).tolist(),
        "surface_log10_loss": surf.round(4).tolist(),
        "trials": records,
    }
    (REPORTS_DIR / "smm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[exp3] Done | beta_hat={summary['beta_mean_hat']:.4f} (RMSE={summary['beta_rmse']:.4f}, cov95={summary['beta_cov95_pct']:.0f}%) "
        f"| d1_hat={summary['d1_mean_hat']:.4f} (RMSE={summary['d1_rmse']:.4f}, cov95={summary['d1_cov95_pct']:.0f}%) "
        f"| corr(beta,d1)={summary['param_corr_beta_d1']:.3f}"
    )
    return summary


if __name__ == "__main__":
    run()

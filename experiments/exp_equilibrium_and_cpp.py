"""Experiment 1: Equilibrium properties, Risk-Free Limit, Debt-Laffer, Dilution & C++17 Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sovereign_debt import CPP_AVAILABLE, SovereignParams, pricing_residual, solve_equilibrium
from sovereign_debt.simulator import simulate_panel, simulate_trace, summarize_panel


REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not CPP_AVAILABLE:
        raise RuntimeError("C++17 library must be compiled before running experiments.")

    # 1. Exact risk-free analytical limit verification
    rf_checks = []
    for label, lam, cz in [("Short-Term (lambda=1.0)", 1.0, 0.0), ("Medium (lambda=0.20)", 0.20, 0.015), ("Long-Term (lambda=0.05)", 0.05, 0.03)]:
        p_rf = SovereignParams(
            nb=61, ny=9, b_min=-0.10, loss_mode="cap", y_def_cap_ratio=0.50,
            lambda_mat=lam, coupon_z=cz, rho_b=0.002, rho_d=0.002, tol_v=1e-9, tol_q=1e-9,
        )
        eq_rf = solve_equilibrium(p_rf, backend="cpp17")
        q_rf = p_rf.risk_free_price()
        rf_checks.append({
            "contract": label,
            "q_rf_analytical": q_rf,
            "max_abs_q_err": float(np.max(np.abs(eq_rf.q - q_rf))),
            "max_abs_spread_bp": float(np.max(np.abs(eq_rf.annualized_spread_bp()))),
            "max_dprob": float(np.max(eq_rf.dprob)),
            "converged": eq_rf.converged,
        })

    # 2. Baseline Chatterjee-Eyigungor Long-Term Bond vs Arellano Short-Term Bond
    base_lt = SovereignParams(
        nb=101, ny=13, b_min=-1.05, beta=0.953, gamma=2.0, r=0.01,
        lambda_mat=0.05, coupon_z=0.03, theta_reentry=0.0385,
        loss_mode="quadratic", d0=-0.18819, d1=0.24558,
        rho_y=0.90, sigma_eps=0.025, rho_b=0.0025, rho_d=0.0025,
        howard_steps=12, max_iter=1000, tol_v=1e-6, tol_q=5e-6,
    )
    eq_lt = solve_equilibrium(base_lt, backend="cpp17")
    panel_lt = simulate_panel(eq_lt, n_paths=200, n_burnin=200, n_periods=400, seed=2026)

    # Maturity dilution sweep (identical preferences & quadratic default cost!)
    maturity_rows = []
    laffer_curves = {}
    spread_curves = {}
    for lam, cz, label in [
        (1.00, 0.000, "1Q (lambda=1.00)"),
        (0.25, 0.015, "4Q (lambda=0.25)"),
        (0.10, 0.025, "10Q (lambda=0.10)"),
        (0.05, 0.030, "20Q (lambda=0.05)"),
        (0.03, 0.032, "33Q (lambda=0.03)"),
    ]:
        p_m = SovereignParams(
            nb=101, ny=13, b_min=-1.05, beta=0.953, gamma=2.0, r=0.01,
            lambda_mat=lam, coupon_z=cz, theta_reentry=0.0385,
            loss_mode="quadratic", d0=-0.18819, d1=0.24558,
            rho_y=0.90, sigma_eps=0.025, rho_b=0.0025, rho_d=0.0025,
            howard_steps=12, max_iter=1000, tol_v=1e-6, tol_q=5e-6,
        )
        eq_m = solve_equilibrium(p_m, backend="cpp17")
        pan_m = simulate_panel(eq_m, n_paths=200, n_burnin=200, n_periods=400, seed=2026)
        mom = summarize_panel(pan_m)
        mid_y = p_m.ny // 2
        row = {
            "label": label,
            "lambda_mat": lam,
            "avg_maturity_q": 1.0 / lam,
            "coupon_z": cz,
            "q_rf": p_m.risk_free_price(),
            "converged": eq_m.converged,
            "iters": eq_m.iters,
            "pricing_residual": pricing_residual(eq_m),
            "v_zero_debt": eq_m.welfare_at_zero_debt(),
            "max_laffer_rev": float(np.max(eq_m.laffer_revenue(mid_y) / p_m.risk_free_price())),
            "solve_ms": eq_m.solve_seconds * 1000.0,
        }
        row.update(mom)
        maturity_rows.append(row)

        if lam in (1.00, 0.25, 0.05):
            # Normalized Debt-Laffer revenue q/q_rf * (-b') so maturities share exact scale
            laffer_curves[label] = {
                "debt": (-eq_m.b_grid).tolist(),
                "rev_norm": (eq_m.laffer_revenue(mid_y) / p_m.risk_free_price()).tolist(),
                "q_norm_mid": (eq_m.q[:, mid_y] / p_m.risk_free_price()).tolist(),
                "q_norm_low": (eq_m.q[:, 3] / p_m.risk_free_price()).tolist(),
                "q_norm_high": (eq_m.q[:, -4] / p_m.risk_free_price()).tolist(),
            }
            spread_curves[label] = {
                "debt": (-eq_m.b_grid).tolist(),
                "spread_bp_mid": eq_m.annualized_spread_bp()[:, mid_y].tolist(),
                "spread_bp_low": eq_m.annualized_spread_bp()[:, 3].tolist(),
                "spread_bp_high": eq_m.annualized_spread_bp()[:, -4].tolist(),
            }

    pd.DataFrame(maturity_rows).to_csv(REPORTS_DIR / "maturity_dilution.csv", index=False)

    # Save crisis trace from baseline long-term bond model (pick seed showing at least 1 default)
    chosen_trace = None
    for s in range(1, 80):
        tr = simulate_trace(eq_lt, n_periods=140, seed=s)
        if sum(tr["in_default"]) >= 6 and sum(tr["in_default"]) <= 45:
            chosen_trace = tr
            chosen_trace["seed"] = s
            break
    if chosen_trace is None:
        chosen_trace = simulate_trace(eq_lt, n_periods=140, seed=7)
        chosen_trace["seed"] = 7

    # 3. C++17 vs pure-Python parity & scaling benchmark across grid sizes
    bench_rows = []
    parity_max_err = 0.0
    for nb, ny in [(41, 7), (61, 9), (81, 11), (101, 13)]:
        p_b = SovereignParams(
            nb=nb, ny=ny, b_min=-1.05, beta=0.953, lambda_mat=0.05, coupon_z=0.03,
            howard_steps=8, max_iter=80, rho_b=0.003, rho_d=0.003, tol_v=1e-7, tol_q=1e-7,
        )
        # Warmup C++17 once
        _ = solve_equilibrium(p_b, backend="cpp17")
        t_cpp = []
        for _ in range(3):
            eq_c = solve_equilibrium(p_b, backend="cpp17")
            t_cpp.append(eq_c.solve_seconds)
        cpp_med = float(np.median(t_cpp))

        # Python reference (1 run for larger grids to keep runtime crisp)
        eq_p = solve_equilibrium(p_b, backend="python")
        py_sec = eq_p.solve_seconds
        max_err = float(max(
            np.max(np.abs(eq_c.V - eq_p.V)),
            np.max(np.abs(eq_c.q - eq_p.q)),
            np.max(np.abs(eq_c.dprob - eq_p.dprob)),
        ))
        parity_max_err = max(parity_max_err, max_err)

        # Panel simulation throughput (country-quarters / sec)
        n_paths, n_burn, n_per = 120, 150, 300
        t0 = time.perf_counter()
        _ = simulate_panel(eq_c, n_paths=n_paths, n_burnin=n_burn, n_periods=n_per, seed=99, backend="cpp17")
        sim_cpp_s = time.perf_counter() - t0
        total_cq = n_paths * (n_burn + n_per)

        t0 = time.perf_counter()
        _ = simulate_panel(eq_c, n_paths=n_paths, n_burnin=n_burn, n_periods=n_per, seed=99, backend="python")
        sim_py_s = time.perf_counter() - t0

        bench_rows.append({
            "grid": f"{nb}x{ny}",
            "nb": nb,
            "ny": ny,
            "n_states": nb * ny,
            "iters": eq_c.iters,
            "cpp_solve_ms": cpp_med * 1000.0,
            "py_solve_ms": py_sec * 1000.0,
            "solve_speedup": py_sec / max(cpp_med, 1e-9),
            "parity_max_abs_err": max_err,
            "cpp_sim_ms": sim_cpp_s * 1000.0,
            "py_sim_ms": sim_py_s * 1000.0,
            "sim_speedup": sim_py_s / max(sim_cpp_s, 1e-9),
            "cpp_sim_mc_per_sec": (total_cq / max(sim_cpp_s, 1e-9)) / 1e6,
        })

    pd.DataFrame(bench_rows).to_csv(REPORTS_DIR / "cpp_benchmark.csv", index=False)

    # Also store baseline price heatmap (downsampled nicely for dashboard < 300 KB)
    b_step = max(1, eq_lt.b_grid.shape[0] // 35)
    summary = {
        "baseline_params": base_lt.to_dict(),
        "baseline_moments": summarize_panel(panel_lt),
        "baseline_iters": eq_lt.iters,
        "baseline_residual": pricing_residual(eq_lt),
        "rf_checks": rf_checks,
        "maturity_dilution": maturity_rows,
        "laffer_curves": laffer_curves,
        "spread_curves": spread_curves,
        "crisis_trace": chosen_trace,
        "cpp_benchmark": bench_rows,
        "global_parity_max_err": parity_max_err,
        "heatmap_q_norm": {
            "b": (-eq_lt.b_grid[::b_step]).round(4).tolist(),
            "y": eq_lt.y_grid.round(4).tolist(),
            "q_norm": (eq_lt.q[::b_step, :] / base_lt.risk_free_price()).round(4).tolist(),
            "dprob": eq_lt.dprob[::b_step, :].round(4).tolist(),
        },
    }
    (REPORTS_DIR / "equilibrium_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[exp1] Done | Base LT def_rate={summary['baseline_moments']['def_rate_ann']*100:.2f}% "
        f"| debt/Y={summary['baseline_moments']['mean_debt_to_y']*100:.1f}% "
        f"| spread={summary['baseline_moments']['mean_spread_ann_bp']:.0f} bp "
        f"| max_parity_err={parity_max_err:.2e} "
        f"| max_solve_speedup={max(r['solve_speedup'] for r in bench_rows):.1f}x"
    )
    return summary


if __name__ == "__main__":
    run()

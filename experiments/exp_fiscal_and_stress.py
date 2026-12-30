"""Experiment 2: Optimal Fiscal Rules, GDP-Indexed Bonds, CAC Recovery, Pareto Frontier & Stress Tests."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from sovereign_debt import SovereignParams
from sovereign_debt.fiscal_opt import evaluate_policy_regime, pareto_frontier_mask
from sovereign_debt.simulator import PANEL_COLUMNS
from sovereign_debt.stats import mean_ci_bootstrap, paired_comparison


REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    base = SovereignParams(
        nb=101, ny=13, b_min=-1.05, beta=0.953, gamma=2.0, r=0.01,
        lambda_mat=0.05, coupon_z=0.03, theta_reentry=0.0385,
        loss_mode="quadratic", d0=-0.18819, d1=0.24558,
        rho_y=0.90, sigma_eps=0.025, rho_b=0.0025, rho_d=0.0025,
        howard_steps=12, max_iter=1000, tol_v=1e-6, tol_q=5e-6,
    )

    n_paths, n_burn, n_per, seed = 200, 200, 400, 2026
    regimes_spec = [
        ("Baseline (LT, No Rule)", {}),
        ("Short-Term Benchmark (1Q)", {"lambda_mat": 1.0, "coupon_z": 0.0}),
        ("Hard Cap 45% GDP", {"debt_cap_ratio": 0.45}),
        ("Hard Cap 35% GDP", {"debt_cap_ratio": 0.35}),
        ("Hard Cap 25% GDP", {"debt_cap_ratio": 0.25}),
        ("Countercyclical Brake (40%, s=0.8)", {"debt_cap_ratio": 0.40, "countercyclical_slope": 0.8}),
        ("GDP-Indexed (eta=0.5)", {"gdp_index_eta": 0.5}),
        ("GDP-Indexed (eta=1.0)", {"gdp_index_eta": 1.0}),
        ("CAC Recovery (psi=0.35)", {"recovery_psi": 0.35}),
        ("CAC Recovery (psi=0.50)", {"recovery_psi": 0.50}),
        ("Combined: Brake + GDP-Idx (eta=0.5)", {"debt_cap_ratio": 0.45, "countercyclical_slope": 0.6, "gdp_index_eta": 0.5}),
    ]

    rows = []
    panels: dict[str, np.ndarray] = {}
    v0_base = None

    for name, kw in regimes_spec:
        row, pan, v0 = evaluate_policy_regime(
            name, base, v_baseline_ref=v0_base,
            n_paths=n_paths, n_burnin=n_burn, n_periods=n_per, seed=seed, **kw
        )
        if v0_base is None:
            v0_base = v0
        panels[name] = pan
        # Add bootstrap 95% CIs across the 200 country paths
        for mname in ["def_rate_ann", "mean_debt_to_y", "mean_spread_ann_bp", "cons_cv", "def_loss_share"]:
            ci = mean_ci_bootstrap(pan[:, PANEL_COLUMNS.index(mname)], n_boot=1500, seed=42)
            row[f"{mname}_ci_lo"] = ci["ci_lo"]
            row[f"{mname}_ci_hi"] = ci["ci_hi"]
        rows.append(row)

    # Paired statistical tests vs Baseline
    base_pan = panels["Baseline (LT, No Rule)"]
    stat_tests = []
    for name, _ in regimes_spec[1:]:
        pan = panels[name]
        def_cmp = paired_comparison(base_pan[:, 1] * 100.0, pan[:, 1] * 100.0, seed=42)
        sp_cmp = paired_comparison(base_pan[:, 3], pan[:, 3], seed=42)
        cv_cmp = paired_comparison(base_pan[:, 8] * 100.0, pan[:, 8] * 100.0, seed=42)
        stat_tests.append({
            "regime": name,
            "def_rate_pp_diff": def_cmp["diff_mean"],
            "def_rate_pp_ci_lo": def_cmp["diff_ci_lo"],
            "def_rate_pp_ci_hi": def_cmp["diff_ci_hi"],
            "def_rate_wilcoxon_p": def_cmp["wilcoxon_p"],
            "spread_bp_diff": sp_cmp["diff_mean"],
            "spread_bp_ci_lo": sp_cmp["diff_ci_lo"],
            "spread_bp_ci_hi": sp_cmp["diff_ci_hi"],
            "spread_wilcoxon_p": sp_cmp["wilcoxon_p"],
            "cons_cv_pp_diff": cv_cmp["diff_mean"],
            "cons_cv_wilcoxon_p": cv_cmp["wilcoxon_p"],
        })

    # Dense Pareto frontier sweep over (debt_cap_ratio, gdp_index_eta)
    pareto_rows = []
    for cap in [0.20, 0.28, 0.36, 0.44, 0.52, 0.65, 10.0]:
        for eta in [0.0, 0.35, 0.75, 1.0]:
            label = f"cap={cap if cap < 5 else 'inf'}_eta={eta}"
            r_p, _, _ = evaluate_policy_regime(
                label, base, v_baseline_ref=v0_base,
                n_paths=120, n_burnin=160, n_periods=300, seed=314,
                debt_cap_ratio=cap, gdp_index_eta=eta,
            )
            pareto_rows.append({
                "label": label,
                "debt_cap_ratio": cap if cap < 5 else 1.0,
                "gdp_index_eta": eta,
                "def_rate_ann_pct": float(r_p["def_rate_ann"]) * 100.0,
                "cev_pct": float(r_p["cev_pct"]),
                "mean_debt_to_y_pct": float(r_p["mean_debt_to_y"]) * 100.0,
                "mean_spread_bp": float(r_p["mean_spread_ann_bp"]),
            })
    p_df = pd.DataFrame(pareto_rows)
    p_df["is_pareto"] = pareto_frontier_mask(
        p_df["def_rate_ann_pct"].to_numpy(), p_df["cev_pct"].to_numpy()
    )
    p_df.to_csv(REPORTS_DIR / "pareto_fiscal_grid.csv", index=False)

    # Stress-test matrix: sudden-stop global rate hikes (r) & macro volatility surges (sigma_eps)
    stress_scenarios = [
        ("Normal (r=4.1% ann, sig=2.5%)", 0.010, 0.025),
        ("Rate Hike (r=8.2% ann, sig=2.5%)", 0.020, 0.025),
        ("Severe Rate Shock (r=12.6% ann)", 0.030, 0.025),
        ("High Volatility (sig=3.5%)", 0.010, 0.035),
        ("Twin Crisis (r=8.2%, sig=3.5%)", 0.020, 0.035),
    ]
    stress_policies = [
        ("Baseline (LT, No Rule)", {}),
        ("Hard Cap 35% GDP", {"debt_cap_ratio": 0.35}),
        ("GDP-Indexed (eta=1.0)", {"gdp_index_eta": 1.0}),
        ("Combined Brake+GDP-Idx", {"debt_cap_ratio": 0.45, "countercyclical_slope": 0.6, "gdp_index_eta": 0.5}),
    ]
    stress_rows = []
    for s_name, r_val, sig_val in stress_scenarios:
        v_sc_base = None
        for p_name, p_kw in stress_policies:
            sc_base = SovereignParams(**{**base.to_dict(), "r": r_val, "sigma_eps": sig_val})
            r_s, pan_s, v_sc = evaluate_policy_regime(
                p_name, sc_base, v_baseline_ref=v_sc_base,
                n_paths=140, n_burnin=160, n_periods=320, seed=777, **p_kw
            )
            if v_sc_base is None:
                v_sc_base = v_sc
            stress_rows.append({
                "scenario": s_name,
                "r_q": r_val,
                "sigma_eps": sig_val,
                "policy": p_name,
                "def_rate_ann_pct": float(r_s["def_rate_ann"]) * 100.0,
                "mean_debt_to_y_pct": float(r_s["mean_debt_to_y"]) * 100.0,
                "mean_spread_bp": float(r_s["mean_spread_ann_bp"]),
                "cons_cv_pct": float(r_s["cons_cv"]) * 100.0,
                "cev_vs_sc_base_pct": float(r_s["cev_pct"]),
            })

    pd.DataFrame(rows).to_csv(REPORTS_DIR / "fiscal_regimes.csv", index=False)
    pd.DataFrame(stat_tests).to_csv(REPORTS_DIR / "fiscal_stat_tests.csv", index=False)
    pd.DataFrame(stress_rows).to_csv(REPORTS_DIR / "stress_test_matrix.csv", index=False)

    out = {
        "fiscal_regimes": rows,
        "stat_tests": stat_tests,
        "pareto_frontier_count": int(p_df["is_pareto"].sum()),
        "pareto_total": int(len(p_df)),
        "stress_matrix": stress_rows,
    }
    (REPORTS_DIR / "fiscal_stress_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[exp2] Done | {len(rows)} regimes, {len(p_df)} Pareto grid ({out['pareto_frontier_count']} optimal), {len(stress_rows)} stress cells")
    return out


if __name__ == "__main__":
    run()

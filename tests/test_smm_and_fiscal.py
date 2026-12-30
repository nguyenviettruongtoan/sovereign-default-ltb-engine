"""Tests for SMM structural estimation, fiscal rules, and Pareto frontier."""

from __future__ import annotations

import numpy as np

from sovereign_debt.fiscal_opt import evaluate_policy_regime, pareto_frontier_mask
from sovereign_debt.smm import build_optimal_weight, compute_moments_and_cov, estimate_smm
from sovereign_debt.types import SovereignParams


def test_debt_cap_strictly_bounds_simulated_debt() -> None:
    base = SovereignParams(nb=51, ny=9, b_min=-0.70, max_iter=400, rho_b=0.003, rho_d=0.003)
    row_unc, _, v0 = evaluate_policy_regime("unconstrained", base, n_paths=40, n_burnin=100, n_periods=200, seed=11)
    row_cap, _, _ = evaluate_policy_regime(
        "hard_cap_25pct", base, v_baseline_ref=v0, n_paths=40, n_burnin=100, n_periods=200, seed=11, debt_cap_ratio=0.25
    )
    assert row_cap["mean_debt_to_y"] <= 0.35
    assert row_cap["mean_debt_to_y"] < row_unc["mean_debt_to_y"]
    assert row_cap["def_rate_ann"] <= row_unc["def_rate_ann"] + 1e-4


def test_pareto_frontier_dominance() -> None:
    x_cost = np.array([0.01, 0.02, 0.03, 0.05])
    y_gain = np.array([0.10, 0.25, 0.20, 0.40])
    mask = pareto_frontier_mask(x_cost, y_gain)
    assert list(mask) == [True, True, False, True]


def test_smm_recovers_true_parameters_direction() -> None:
    base = SovereignParams(nb=41, ny=7, b_min=-0.65, rho_b=0.004, rho_d=0.004, max_iter=300)
    true_params = SovereignParams(nb=41, ny=7, b_min=-0.65, beta=0.953, d1=0.245, rho_b=0.004, rho_d=0.004, max_iter=300)
    target, cov = compute_moments_and_cov(true_params, n_paths=60, n_burnin=100, n_periods=180, seed=77)
    W = build_optimal_weight(cov)
    theta_init = np.array([0.935, 0.22], dtype=np.float64)
    init_err = np.linalg.norm(theta_init - np.array([0.953, 0.245]))
    res = estimate_smm(
        target_moments=target,
        weight_matrix=W,
        base_params=base,
        theta_init=theta_init,
        n_paths=60,
        n_burnin=100,
        n_periods=180,
        seed=77,
        maxiter=25,
    )
    assert res["success"]
    # Objective must strictly decrease from initial guess
    from sovereign_debt.smm import smm_objective
    init_loss, _ = smm_objective(theta_init, base, target, W, 60, 100, 180, 77)
    assert float(res["loss"]) < init_loss
    assert np.linalg.norm(res["theta_hat"] - np.array([0.953, 0.245])) <= init_err + 0.02

"""Exact mathematical theorem & analytical limit tests for sovereign default equilibrium."""

from __future__ import annotations

import numpy as np
import pytest

from sovereign_debt.discretization import build_grids, rouwenhorst, stationary_distribution, tauchen
from sovereign_debt.solver import (
    consumption_equivalent_variation,
    pricing_residual,
    solve_equilibrium,
)
from sovereign_debt.types import SovereignParams


def test_rouwenhorst_exact_moments() -> None:
    rho = 0.90
    sigma_eps = 0.025
    z, P = rouwenhorst(15, rho, sigma_eps)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-13)
    pi = stationary_distribution(P)
    mean_z = float(pi @ z)
    var_z = float(pi @ ((z - mean_z) ** 2))
    cov1 = float(sum(pi[i] * P[i, j] * z[i] * z[j] for i in range(15) for j in range(15)))
    target_var = sigma_eps ** 2 / (1.0 - rho ** 2)
    assert abs(mean_z) < 1e-12
    assert abs(var_z - target_var) / target_var < 1e-10
    assert abs(cov1 / var_z - rho) < 1e-10


def test_tauchen_stochastic_matrix() -> None:
    z, P = tauchen(11, 0.85, 0.03)
    assert z.shape == (11,)
    assert np.all(P >= 0.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("lambda_mat,coupon_z", [(1.0, 0.0), (0.05, 0.03), (0.20, 0.015)])
def test_risk_free_limit_exact(lambda_mat: float, coupon_z: float) -> None:
    """With severe default penalty and small debt range, q == q_rf and spread == 0 bp."""
    params = SovereignParams(
        nb=41,
        ny=7,
        b_min=-0.10,
        loss_mode="cap",
        y_def_cap_ratio=0.50,  # catastrophic default loss -> d(b,y) ~ 0 everywhere
        lambda_mat=lambda_mat,
        coupon_z=coupon_z,
        rho_b=0.002,
        rho_d=0.002,
        tol_v=1e-9,
        tol_q=1e-9,
    )
    eq = solve_equilibrium(params)
    assert eq.converged
    assert np.max(eq.dprob) < 1e-8
    q_rf = params.risk_free_price()
    assert np.max(np.abs(eq.q - q_rf)) < 1e-6
    assert np.max(np.abs(eq.annualized_spread_bp())) < 0.05


def test_arellano_short_term_monotonicity_and_residual() -> None:
    """Bond price is non-decreasing in b' (less debt) and y, with tiny residual."""
    params = SovereignParams(
        nb=81,
        ny=11,
        b_min=-0.50,
        beta=0.953,
        gamma=2.0,
        r=0.017,
        lambda_mat=1.0,
        coupon_z=0.0,
        theta_reentry=0.282,
        loss_mode="cap",
        y_def_cap_ratio=0.969,
        rho_y=0.945,
        sigma_eps=0.025,
        rho_b=0.003,
        rho_d=0.003,
        tol_v=1e-7,
        tol_q=1e-7,
    )
    eq = solve_equilibrium(params)
    assert eq.converged
    assert pricing_residual(eq) < 5e-6
    assert np.all(eq.q >= -1e-12)
    assert np.all(eq.q <= params.risk_free_price() + 1e-8)
    # Near-zero violations due to discrete choice smoothing tolerance
    db = np.diff(eq.q, axis=0)
    dy = np.diff(eq.q, axis=1)
    assert np.mean(db < -1e-4) < 0.01
    assert np.mean(dy < -1e-4) < 0.01
    # Debt-Laffer curve strictly lower at extreme debt than intermediate peak
    mid_y = params.ny // 2
    rev = eq.laffer_revenue(mid_y)
    assert rev.max() > rev[0]
    assert rev.max() > rev[-1]


def test_long_term_dilution_raises_spread_vs_short_term() -> None:
    """At the same debt stock & output, long-term bonds (lambda=0.05) face steeper price discounts
    than short-term bonds (lambda=1.0) normalized by q_rf due to dilution risk."""
    common = dict(
        nb=81,
        ny=11,
        b_min=-0.70,
        beta=0.953,
        gamma=2.0,
        r=0.01,
        theta_reentry=0.0385,
        loss_mode="quadratic",
        d0=-0.18819,
        d1=0.24558,
        rho_y=0.90,
        sigma_eps=0.025,
        rho_b=0.003,
        rho_d=0.003,
        tol_v=1e-7,
        tol_q=1e-7,
    )
    eq_st = solve_equilibrium(SovereignParams(lambda_mat=1.0, coupon_z=0.0, **common))
    eq_lt = solve_equilibrium(SovereignParams(lambda_mat=0.05, coupon_z=0.03, **common))
    assert eq_st.converged and eq_lt.converged
    mid_y = common["ny"] // 2
    # Evaluate annualized spread at moderate debt b ~ -0.35
    b_idx = int(np.argmin(np.abs(eq_lt.b_grid + 0.35)))
    sp_st = eq_st.annualized_spread_bp()[b_idx, mid_y]
    sp_lt = eq_lt.annualized_spread_bp()[b_idx, mid_y]
    assert sp_lt > sp_st


def test_recovery_zero_reduces_to_zero_qd() -> None:
    params = SovereignParams(nb=41, ny=7, b_min=-0.50, recovery_psi=0.0)
    eq = solve_equilibrium(params)
    assert eq.converged
    assert np.max(np.abs(eq.qd)) == 0.0
    # Default value must be independent of b when psi == 0
    assert np.max(np.abs(eq.VD - eq.VD[0:1, :])) < 1e-12


def test_recovery_positive_raises_bond_price() -> None:
    base = dict(nb=51, ny=9, b_min=-0.60, rho_b=0.003, rho_d=0.003, max_iter=600)
    eq0 = solve_equilibrium(SovereignParams(recovery_psi=0.0, **base))
    eq1 = solve_equilibrium(SovereignParams(recovery_psi=0.35, **base))
    assert eq0.converged and eq1.converged
    assert np.max(eq1.qd) > 0.0
    # Higher creditor recovery raises pricing in default-prone states
    assert float(eq1.q.mean()) > float(eq0.q.mean())


def test_cev_exact_algebra() -> None:
    beta, gamma = 0.95, 2.0
    c_base = 1.0
    alpha = 0.025  # +2.5% permanent consumption gain
    v0 = ((c_base ** (1.0 - gamma) - 1.0) / (1.0 - gamma)) / (1.0 - beta)
    v1 = ((((1.0 + alpha) * c_base) ** (1.0 - gamma) - 1.0) / (1.0 - gamma)) / (1.0 - beta)
    cev = consumption_equivalent_variation(v0, v1, beta, gamma)
    assert abs(float(cev) - alpha) < 1e-12

    # Log utility case (gamma = 1)
    v0_log = np.log(c_base) / (1.0 - beta)
    v1_log = np.log((1.0 + alpha) * c_base) / (1.0 - beta)
    cev_log = consumption_equivalent_variation(v0_log, v1_log, beta, 1.0)
    assert abs(float(cev_log) - alpha) < 1e-12

"""Simulated Method of Moments (SMM) structural estimation & identification diagnostics.

Estimates structural sovereign-default parameters theta = (beta, d1, lambda_mat)
or (beta, d1) from observed empirical moments (annualized default rate, mean debt/Y,
mean spread, spread std, corr(TB/Y, log y)) using C++17-accelerated equilibrium
solves, optimal weighting matrix from panel covariance, and numerical Jacobian
sandwich standard errors + 95% confidence-interval coverage diagnostics.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.optimize import minimize

from sovereign_debt.simulator import PANEL_COLUMNS, simulate_panel
from sovereign_debt.solver import solve_equilibrium
from sovereign_debt.types import SovereignParams


SMM_MOMENT_NAMES = [
    "def_rate_ann",
    "mean_debt_to_y",
    "mean_spread_ann_bp",
    "std_spread_ann_bp",
    "corr_tb_y",
]
SMM_MOMENT_IDX = [PANEL_COLUMNS.index(m) for m in SMM_MOMENT_NAMES]


def compute_moments_and_cov(
    params: SovereignParams,
    n_paths: int = 80,
    n_burnin: int = 160,
    n_periods: int = 240,
    seed: int = 1001,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve equilibrium and simulate panel to return (mean_moments, sample_cov)."""
    eq = solve_equilibrium(params)
    panel = simulate_panel(eq, n_paths=n_paths, n_burnin=n_burnin, n_periods=n_periods, seed=seed)
    sub = panel[:, SMM_MOMENT_IDX]
    mean = sub.mean(axis=0)
    cov = np.cov(sub, rowvar=False)
    return mean, cov


def build_optimal_weight(cov: np.ndarray, reg_frac: float = 1e-3) -> np.ndarray:
    """Regularized inverse covariance weighting matrix W = (Sigma + eps*diag)^(-1)."""
    diag = np.diag(np.diag(cov))
    scale = np.maximum(np.diag(cov), 1e-8)
    reg = cov + reg_frac * np.diag(scale)
    try:
        W = np.linalg.inv(reg)
        if not np.all(np.isfinite(W)):
            raise np.linalg.LinAlgError("Non-finite inverse")
        return 0.5 * (W + W.T)
    except np.linalg.LinAlgError:
        return np.diag(1.0 / scale)


def smm_objective(
    theta: np.ndarray,
    base_params: SovereignParams,
    target_moments: np.ndarray,
    weight_matrix: np.ndarray,
    n_paths: int,
    n_burnin: int,
    n_periods: int,
    seed: int,
    param_names: tuple[str, ...] = ("beta", "d1"),
    bounds: tuple[tuple[float, float], ...] = ((0.88, 0.985), (0.14, 0.36)),
) -> tuple[float, np.ndarray]:
    """Evaluate weighted GMM/SMM quadratic distance g(theta)' W g(theta)."""
    for val, (lo, hi) in zip(theta, bounds):
        if val < lo or val > hi or not np.isfinite(val):
            return 1e12, np.full_like(target_moments, 1e6)

    kw = {k: float(v) for k, v in zip(param_names, theta)}
    p = replace(base_params, **kw)
    # Keep d0 scaled proportionally if estimating only d1? No, hold d0 fixed at base_params.d0 for clean identification.
    try:
        eq = solve_equilibrium(p)
        if not eq.converged:
            return 1e10, np.full_like(target_moments, 1e5)
        panel = simulate_panel(eq, n_paths=n_paths, n_burnin=n_burnin, n_periods=n_periods, seed=seed)
        sim_m = panel[:, SMM_MOMENT_IDX].mean(axis=0)
    except Exception:
        return 1e12, np.full_like(target_moments, 1e6)

    diff = sim_m - target_moments
    loss = float(diff @ weight_matrix @ diff)
    return loss, sim_m


def estimate_smm(
    target_moments: np.ndarray,
    weight_matrix: np.ndarray,
    base_params: SovereignParams,
    theta_init: np.ndarray,
    param_names: tuple[str, ...] = ("beta", "d1"),
    bounds: tuple[tuple[float, float], ...] = ((0.88, 0.985), (0.14, 0.36)),
    n_paths: int = 60,
    n_burnin: int = 120,
    n_periods: int = 200,
    seed: int = 42,
    maxiter: int = 70,
) -> dict[str, object]:
    """Estimate structural parameters via bounded Nelder-Mead SMM optimization."""
    def obj(x: np.ndarray) -> float:
        loss, _ = smm_objective(
            x,
            base_params=base_params,
            target_moments=target_moments,
            weight_matrix=weight_matrix,
            n_paths=n_paths,
            n_burnin=n_burnin,
            n_periods=n_periods,
            seed=seed,
            param_names=param_names,
            bounds=bounds,
        )
        return loss

    # Normalize step sizes cleanly via initial simplex
    simplex = np.tile(theta_init, (len(theta_init) + 1, 1))
    for i, (lo, hi) in enumerate(bounds):
        step = 0.08 * (hi - lo)
        cand = theta_init[i] + step
        if cand > hi:
            cand = theta_init[i] - step
        simplex[i + 1, i] = np.clip(cand, lo, hi)

    res = minimize(
        obj,
        x0=theta_init,
        method="Nelder-Mead",
        options={
            "initial_simplex": simplex,
            "maxiter": maxiter,
            "xatol": 5e-4,
            "fatol": 1e-4,
        },
    )
    loss_hat, mom_hat = smm_objective(
        res.x,
        base_params=base_params,
        target_moments=target_moments,
        weight_matrix=weight_matrix,
        n_paths=n_paths,
        n_burnin=n_burnin,
        n_periods=n_periods,
        seed=seed,
        param_names=param_names,
        bounds=bounds,
    )
    return {
        "theta_hat": res.x.copy(),
        "loss": float(loss_hat),
        "moments_hat": mom_hat,
        "nfev": int(res.nfev),
        "success": bool(np.isfinite(loss_hat) and loss_hat < 1e9),
    }


def asymptotic_se_and_corr(
    theta_hat: np.ndarray,
    base_params: SovereignParams,
    sample_cov: np.ndarray,
    weight_matrix: np.ndarray,
    n_obs_paths: int,
    param_names: tuple[str, ...] = ("beta", "d1"),
    eps_rel: tuple[float, ...] = (0.002, 0.004),
    n_paths: int = 80,
    n_burnin: int = 120,
    n_periods: int = 240,
    seed: int = 999,
) -> dict[str, np.ndarray]:
    """Compute SMM asymptotic sandwich covariance (G' W G)^(-1) G' W (Sigma/N) W G (G' W G)^(-1)."""
    k = len(param_names)
    m = len(SMM_MOMENT_NAMES)
    G = np.zeros((m, k), dtype=np.float64)

    for j in range(k):
        h = eps_rel[j]
        th_p = theta_hat.copy()
        th_m = theta_hat.copy()
        th_p[j] += h
        th_m[j] -= h
        p_plus = replace(base_params, **{param_names[j]: float(th_p[j])})
        p_minus = replace(base_params, **{param_names[j]: float(th_m[j])})
        eq_p = solve_equilibrium(p_plus)
        eq_m = solve_equilibrium(p_minus)
        mp = simulate_panel(eq_p, n_paths=n_paths, n_burnin=n_burnin, n_periods=n_periods, seed=seed)[:, SMM_MOMENT_IDX].mean(axis=0)
        mm = simulate_panel(eq_m, n_paths=n_paths, n_burnin=n_burnin, n_periods=n_periods, seed=seed)[:, SMM_MOMENT_IDX].mean(axis=0)
        G[:, j] = (mp - mm) / (2.0 * h)

    bread = G.T @ weight_matrix @ G
    bread_inv = np.linalg.pinv(bread)
    meat = G.T @ weight_matrix @ (sample_cov / float(max(n_obs_paths, 1))) @ weight_matrix @ G
    vcov = bread_inv @ meat @ bread_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    denom = np.outer(np.maximum(se, 1e-12), np.maximum(se, 1e-12))
    corr = np.clip(vcov / denom, -1.0, 1.0)
    return {
        "jacobian": G,
        "vcov": vcov,
        "se": se,
        "corr": corr,
        "cond_bread": np.array([float(np.linalg.cond(bread))]),
    }

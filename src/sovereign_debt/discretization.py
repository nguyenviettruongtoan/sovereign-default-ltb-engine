"""Markov discretization (Rouwenhorst & Tauchen) and default cost schedules."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from sovereign_debt.types import SovereignParams


def rouwenhorst(ny: int, rho: float, sigma_eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretize log(y') = rho * log(y) + eps using Rouwenhorst (1995).

    Exact matching of unconditional mean (0), variance sigma_eps^2 / (1 - rho^2),
    and first-order autocorrelation rho for ANY ny >= 2 and persistence rho in (0, 1).
    """
    if ny < 2:
        return np.array([0.0], dtype=np.float64), np.array([[1.0]], dtype=np.float64)

    sigma_z = sigma_eps / np.sqrt(max(1.0 - rho * rho, 1e-12))
    psi = sigma_z * np.sqrt(ny - 1.0)
    z_grid = np.linspace(-psi, psi, ny, dtype=np.float64)

    p = 0.5 * (1.0 + rho)
    P = np.array([[p, 1.0 - p], [1.0 - p, p]], dtype=np.float64)
    for n in range(3, ny + 1):
        P_new = np.zeros((n, n), dtype=np.float64)
        P_new[:-1, :-1] += p * P
        P_new[:-1, 1:] += (1.0 - p) * P
        P_new[1:, :-1] += (1.0 - p) * P
        P_new[1:, 1:] += p * P
        P_new[1:-1, :] *= 0.5
        P = P_new

    P = P / P.sum(axis=1, keepdims=True)
    return z_grid, P


def tauchen(ny: int, rho: float, sigma_eps: float, m: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Discretize log(y') = rho * log(y) + eps using Tauchen (1986)."""
    if ny < 2:
        return np.array([0.0], dtype=np.float64), np.array([[1.0]], dtype=np.float64)

    sigma_z = sigma_eps / np.sqrt(max(1.0 - rho * rho, 1e-12))
    z_max = m * sigma_z
    z_grid = np.linspace(-z_max, z_max, ny, dtype=np.float64)
    step = z_grid[1] - z_grid[0]
    P = np.zeros((ny, ny), dtype=np.float64)

    for j in range(ny):
        mu = rho * z_grid[j]
        for jp in range(ny):
            if jp == 0:
                P[j, jp] = norm.cdf((z_grid[0] - mu + 0.5 * step) / sigma_eps)
            elif jp == ny - 1:
                P[j, jp] = 1.0 - norm.cdf((z_grid[-1] - mu - 0.5 * step) / sigma_eps)
            else:
                hi = norm.cdf((z_grid[jp] - mu + 0.5 * step) / sigma_eps)
                lo = norm.cdf((z_grid[jp] - mu - 0.5 * step) / sigma_eps)
                P[j, jp] = hi - lo

    P = P / P.sum(axis=1, keepdims=True)
    return z_grid, P


def stationary_distribution(P: np.ndarray, tol: float = 1e-14, max_iter: int = 10000) -> np.ndarray:
    """Compute ergodic distribution pi such that pi @ P = pi."""
    ny = P.shape[0]
    pi = np.full(ny, 1.0 / ny, dtype=np.float64)
    for _ in range(max_iter):
        pi_next = pi @ P
        if np.max(np.abs(pi_next - pi)) < tol:
            return pi_next / pi_next.sum()
        pi = pi_next
    return pi / pi.sum()


def build_grids(
    params: SovereignParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct (b_grid, y_grid, y_def, debt_mult, d_cap, trans, ergodic_y)."""
    b_grid = np.linspace(params.b_min, params.b_max, params.nb, dtype=np.float64)
    b_grid[-1] = 0.0  # ensure exact zero debt endpoint

    if params.discretization.lower() == "tauchen":
        z_grid, P = tauchen(params.ny, params.rho_y, params.sigma_eps, params.tauchen_m)
    else:
        z_grid, P = rouwenhorst(params.ny, params.rho_y, params.sigma_eps)

    ergodic = stationary_distribution(P)
    y_raw = np.exp(z_grid)
    # Normalize E[y] = params.y_mean so loss parameters stay interpretable
    y_grid = y_raw * (params.y_mean / float(np.dot(ergodic, y_raw)))

    if params.loss_mode.lower() == "cap":
        y_cap = params.y_def_cap_ratio * params.y_mean
        y_def = np.minimum(y_grid, y_cap)
    else:
        # Chatterjee-Eyigungor (2012) quadratic output cost
        loss = np.maximum(0.0, params.d0 * y_grid + params.d1 * (y_grid ** 2))
        y_def = np.maximum(y_grid - loss, params.c_min)

    if abs(params.gdp_index_eta) < 1e-12:
        debt_mult = np.ones(params.ny, dtype=np.float64)
    else:
        ratio = y_grid / params.y_mean
        debt_mult = np.clip(ratio ** params.gdp_index_eta, params.gdp_index_lo, params.gdp_index_hi)

    # Fiscal rule borrowing ceiling D_bar(y) = debt_cap_ratio*y_mean + countercyclical_slope*(y_mean - y)
    d_cap = params.debt_cap_ratio * params.y_mean + params.countercyclical_slope * (params.y_mean - y_grid)
    d_cap = np.clip(d_cap, 0.0, -params.b_min + 1.0)

    return b_grid, y_grid, y_def, debt_mult, d_cap, P, ergodic

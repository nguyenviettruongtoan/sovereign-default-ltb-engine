"""Unified sovereign equilibrium solver and welfare/residual diagnostics."""

from __future__ import annotations

import time
import numpy as np

from sovereign_debt._cpp_bridge import CPP_AVAILABLE, cpp_solve_equilibrium
from sovereign_debt.discretization import build_grids
from sovereign_debt.solver_py import solve_equilibrium_python
from sovereign_debt.types import EquilibriumResult, SovereignParams


def solve_equilibrium(
    params: SovereignParams,
    backend: str = "auto",
    q_init: np.ndarray | None = None,
) -> EquilibriumResult:
    """Solve sovereign default equilibrium with C++17 (default) or Python fallback."""
    b_grid, y_grid, y_def, debt_mult, d_cap, trans, ergodic_y = build_grids(params)

    use_cpp = (backend == "cpp17") or (backend == "auto" and CPP_AVAILABLE)
    if backend == "cpp17" and not CPP_AVAILABLE:
        raise RuntimeError("C++17 backend requested but sovereign_core library is not built/loaded.")

    t0 = time.perf_counter()
    if use_cpp:
        V, VR, VD, q, qd, dprob, qbar, pchoice, metrics = cpp_solve_equilibrium(
            b_grid=b_grid,
            y_grid=y_grid,
            y_def=y_def,
            debt_mult=debt_mult,
            d_cap=d_cap,
            trans=trans,
            q_init=q_init,
            beta=params.beta,
            gamma=params.gamma,
            r=params.r,
            lambda_mat=params.lambda_mat,
            coupon_z=params.coupon_z,
            theta_reentry=params.theta_reentry,
            recovery_psi=params.recovery_psi,
            rho_b=params.rho_b,
            rho_d=params.rho_d,
            c_min=params.c_min,
            damp_v=params.damp_v,
            damp_q=params.damp_q,
            max_iter=params.max_iter,
            howard_steps=params.howard_steps,
            tol_v=params.tol_v,
            tol_q=params.tol_q,
        )
        chosen_backend = "cpp17"
    else:
        V, VR, VD, q, qd, dprob, qbar, pchoice, metrics = solve_equilibrium_python(
            b_grid=b_grid,
            y_grid=y_grid,
            y_def=y_def,
            debt_mult=debt_mult,
            d_cap=d_cap,
            trans=trans,
            params=params,
            q_init=q_init,
        )
        chosen_backend = "python"
    elapsed = time.perf_counter() - t0

    return EquilibriumResult(
        params=params,
        b_grid=b_grid,
        y_grid=y_grid,
        y_def=y_def,
        debt_mult=debt_mult,
        d_cap=d_cap,
        trans=trans,
        ergodic_y=ergodic_y,
        V=V,
        VR=VR,
        VD=VD,
        q=q,
        qd=qd,
        dprob=dprob,
        qbar=qbar,
        pchoice=pchoice,
        iters=int(round(metrics[0])),
        final_dv=float(metrics[1]),
        final_dq=float(metrics[2]),
        converged=bool(metrics[3] > 0.5),
        backend=chosen_backend,
        solve_seconds=elapsed,
    )


def pricing_residual(eq: EquilibriumResult) -> float:
    """Compute exact sup-norm equilibrium bond-pricing fixed-point residual."""
    p = eq.params
    inv_1pr = 1.0 / (1.0 + p.r)
    surv = 1.0 - p.lambda_mat
    base_flow = p.base_flow()
    qbar = np.einsum("ijk,kj->ij", eq.pchoice, eq.q)
    cont_repay = eq.debt_mult[None, :] * base_flow + surv * qbar
    payoff = (1.0 - eq.dprob) * cont_repay + eq.dprob * eq.qd
    q_rhs = inv_1pr * (payoff @ eq.trans.T)
    return float(np.max(np.abs(eq.q - q_rhs)))


def consumption_equivalent_variation(
    v_base: np.ndarray | float,
    v_alt: np.ndarray | float,
    beta: float,
    gamma: float,
) -> np.ndarray | float:
    """Exact consumption-equivalent welfare gain (CEV) moving from v_base to v_alt.

    Under u(c) = (c^(1-gamma) - 1) / (1 - gamma), multiplying consumption by (1 + alpha)
    yields V_alt + shift = (1 + alpha)^(1-gamma) * (V_base + shift) where
    shift = 1 / ((1 - beta) * (1 - gamma)).
    """
    if abs(gamma - 1.0) < 1e-12:
        return np.exp((1.0 - beta) * (v_alt - v_base)) - 1.0
    shift = 1.0 / ((1.0 - beta) * (1.0 - gamma))
    ratio = (v_alt + shift) / (v_base + shift)
    return np.power(ratio, 1.0 / (1.0 - gamma)) - 1.0

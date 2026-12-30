"""Pure-Python/NumPy reference solver mirroring sovereign_core.cpp exactly.

Used both as a portable fallback and as the exact numerical parity oracle for
the native C++17 kernel in tests/test_cpp_parity.py.
"""

from __future__ import annotations

import numpy as np

from sovereign_debt.types import SovereignParams


def _crra_utility(c: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-12:
        return np.log(c)
    return (np.power(c, 1.0 - gamma) - 1.0) / (1.0 - gamma)


def _logsumexp_pair(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1e-14:
        return np.maximum(a, b)
    m = np.maximum(a, b)
    return m + scale * np.log(np.exp((a - m) / scale) + np.exp((b - m) / scale))


def _sigmoid_pair(d_val: np.ndarray, r_val: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 1e-14:
        return (d_val >= r_val).astype(np.float64)
    x = np.clip((d_val - r_val) / scale, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _interp_brackets(grid: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = grid.shape[0]
    lo = np.zeros(n, dtype=np.int64)
    hi = np.zeros(n, dtype=np.int64)
    w_hi = np.zeros(n, dtype=np.float64)
    for i, x in enumerate(targets):
        if x <= grid[0]:
            lo[i], hi[i], w_hi[i] = 0, 0, 0.0
        elif x >= grid[-1]:
            lo[i], hi[i], w_hi[i] = n - 1, n - 1, 0.0
        else:
            idx = int(np.searchsorted(grid, x, side="right")) - 1
            idx = max(0, min(n - 2, idx))
            lo[i] = idx
            hi[i] = idx + 1
            w_hi[i] = (x - grid[idx]) / (grid[idx + 1] - grid[idx])
    return lo, hi, w_hi


def solve_equilibrium_python(
    b_grid: np.ndarray,
    y_grid: np.ndarray,
    y_def: np.ndarray,
    debt_mult: np.ndarray,
    d_cap: np.ndarray,
    trans: np.ndarray,
    params: SovereignParams,
    q_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy counterpart to C++17 solve_sovereign_equilibrium."""
    nb = b_grid.shape[0]
    ny = y_grid.shape[0]
    inv_1pr = 1.0 / (1.0 + params.r)
    surv = 1.0 - params.lambda_mat
    base_flow = params.base_flow()
    q_rf = params.risk_free_price()

    rec_lo, rec_hi, rec_whi = _interp_brackets(b_grid, params.recovery_psi * b_grid)
    u_def = _crra_utility(np.maximum(y_def, params.c_min), params.gamma)

    min_bp_idx = np.zeros(ny, dtype=np.int64)
    for j in range(ny):
        b_floor = -d_cap[j]
        k = 0
        while k < nb - 1 and b_grid[k] < b_floor - 1e-12:
            k += 1
        min_bp_idx[j] = k

    q = np.full((nb, ny), q_rf, dtype=np.float64) if q_init is None else np.maximum(0.0, q_init.copy())
    qbar = q.copy()
    qd = np.zeros((nb, ny), dtype=np.float64)
    dprob = np.zeros((nb, ny), dtype=np.float64)
    v0 = u_def / (1.0 - params.beta)
    V = np.tile(v0[None, :], (nb, 1))
    VR = V.copy()
    VD = V.copy()
    pchoice = np.zeros((nb, ny, nb), dtype=np.float64)

    final_dv = np.inf
    final_dq = np.inf
    converged = 0.0
    iters_done = 0

    for it in range(1, params.max_iter + 1):
        iters_done = it
        EV = V @ trans.T
        EVD = VD @ trans.T
        EV_rec = (1.0 - rec_whi[:, None]) * EV[rec_lo, :] + rec_whi[:, None] * EV[rec_hi, :]

        VR_new = np.empty_like(VR)
        VD_new = np.empty_like(VD)
        pchoice.fill(0.0)

        for j in range(ny):
            k_min = int(min_bp_idx[j])
            bp = b_grid[k_min:]  # (m,)
            cash_in = y_grid[j] + debt_mult[j] * base_flow * b_grid  # (nb,)
            issuance = surv * b_grid[:, None] - bp[None, :]  # (nb, m)
            c = cash_in[:, None] + q[None, k_min:, j] * issuance
            feas = c > params.c_min
            c_safe = np.where(feas, c, params.c_min)
            W = np.where(feas, _crra_utility(c_safe, params.gamma) + params.beta * EV[None, k_min:, j], -1e100)
            w_max = W.max(axis=1)

            for i in range(nb):
                if w_max[i] <= -1e90:
                    VR_new[i, j] = float(_crra_utility(np.array([params.c_min]), params.gamma)[0]) + params.beta * EV[nb - 1, j]
                    pchoice[i, j, nb - 1] = 1.0
                elif params.rho_b <= 1e-14:
                    best_local = int(np.argmax(W[i]))
                    VR_new[i, j] = w_max[i]
                    pchoice[i, j, k_min + best_local] = 1.0
                else:
                    z = (W[i] - w_max[i]) / params.rho_b
                    e = np.where((W[i] > -1e90) & (z > -60.0), np.exp(np.maximum(z, -60.0)), 0.0)
                    s = float(e.sum())
                    pchoice[i, j, k_min:] = e / s
                    VR_new[i, j] = w_max[i] + params.rho_b * np.log(s)

        VD_new = u_def[None, :] + params.beta * (params.theta_reentry * EV_rec + (1.0 - params.theta_reentry) * EVD)
        dprob_new = _sigmoid_pair(VD_new, VR_new, params.rho_d)
        V_new = _logsumexp_pair(VR_new, VD_new, params.rho_d)

        # Optional Howard policy evaluation
        for _ in range(params.howard_steps):
            EV = V_new @ trans.T
            EVD = VD_new @ trans.T
            EV_rec = (1.0 - rec_whi[:, None]) * EV[rec_lo, :] + rec_whi[:, None] * EV[rec_hi, :]
            for j in range(ny):
                k_min = int(min_bp_idx[j])
                bp = b_grid[k_min:]
                cash_in = y_grid[j] + debt_mult[j] * base_flow * b_grid
                c = np.maximum(cash_in[:, None] + q[None, k_min:, j] * (surv * b_grid[:, None] - bp[None, :]), params.c_min)
                pk = pchoice[:, j, k_min:]
                flow = _crra_utility(c, params.gamma) + params.beta * EV[None, k_min:, j]
                mask = pk > 1e-15
                ent = -np.sum(np.where(mask, pk * np.log(np.where(mask, pk, 1.0)), 0.0), axis=1) if params.rho_b > 1e-14 else 0.0
                VR_new[:, j] = np.sum(np.where(mask, pk * flow, 0.0), axis=1) + params.rho_b * ent

            VD_new = u_def[None, :] + params.beta * (params.theta_reentry * EV_rec + (1.0 - params.theta_reentry) * EVD)
            if params.rho_d > 1e-14:
                dp_s = np.clip(dprob_new, 1e-15, 1.0 - 1e-15)
                d_ent = -(
                    np.where(dprob_new > 1e-15, dprob_new * np.log(dp_s), 0.0)
                    + np.where(1.0 - dprob_new > 1e-15, (1.0 - dprob_new) * np.log(1.0 - dp_s), 0.0)
                )
            else:
                d_ent = 0.0
            V_new = (1.0 - dprob_new) * VR_new + dprob_new * VD_new + params.rho_d * d_ent

        qbar_new = np.einsum("ijk,kj->ij", pchoice, q)
        cont_repay = debt_mult[None, :] * base_flow + surv * qbar_new
        payoff_state = (1.0 - dprob_new) * cont_repay + dprob_new * qd
        q_new = inv_1pr * (payoff_state @ trans.T)

        if params.recovery_psi > 0.0:
            p_rec = (1.0 - rec_whi[:, None]) * payoff_state[rec_lo, :] + rec_whi[:, None] * payoff_state[rec_hi, :]
            qd_new = inv_1pr * ((params.theta_reentry * params.recovery_psi * p_rec + (1.0 - params.theta_reentry) * qd) @ trans.T)
        else:
            qd_new = np.zeros_like(qd)

        max_dv = float(np.max(np.abs(V_new - V)))
        max_dq = float(max(np.max(np.abs(q_new - q)), np.max(np.abs(qd_new - qd))))

        V = (1.0 - params.damp_v) * V + params.damp_v * V_new
        VR = (1.0 - params.damp_v) * VR + params.damp_v * VR_new
        VD = (1.0 - params.damp_v) * VD + params.damp_v * VD_new
        dprob = (1.0 - params.damp_v) * dprob + params.damp_v * dprob_new
        q = (1.0 - params.damp_q) * q + params.damp_q * q_new
        qd = (1.0 - params.damp_q) * qd + params.damp_q * qd_new
        qbar = qbar_new

        final_dv = max_dv
        final_dq = max_dq
        if max_dv < params.tol_v and max_dq < params.tol_q and it >= 2:
            converged = 1.0
            break

    metrics = np.array([float(iters_done), final_dv, final_dq, converged], dtype=np.float64)
    return V, VR, VD, q, qd, dprob, qbar, pchoice, metrics

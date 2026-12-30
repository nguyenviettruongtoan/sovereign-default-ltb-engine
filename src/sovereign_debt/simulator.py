"""Monte Carlo panel simulation and single-country crisis trace generator."""

from __future__ import annotations

import numpy as np

from sovereign_debt._cpp_bridge import CPP_AVAILABLE, cpp_simulate_panel
from sovereign_debt.types import EquilibriumResult


PANEL_COLUMNS = [
    "def_prob_stand",
    "def_rate_ann",
    "mean_debt_to_y",
    "mean_spread_ann_bp",
    "std_spread_ann_bp",
    "corr_tb_y",
    "corr_spread_y",
    "frac_in_default",
    "cons_cv",
    "def_loss_share",
]


def _simulate_panel_python(
    eq: EquilibriumResult,
    n_paths: int,
    n_burnin: int,
    n_periods: int,
    seed: int,
) -> np.ndarray:
    p = eq.params
    nb = eq.b_grid.shape[0]
    ny = eq.y_grid.shape[0]
    surv = 1.0 - p.lambda_mat
    base_flow = p.base_flow()
    spread_bp = eq.annualized_spread_bp()
    rec_idx = np.array([int(np.argmin(np.abs(eq.b_grid - p.recovery_psi * bi))) for bi in eq.b_grid], dtype=np.int64)

    trans_cdf = np.cumsum(eq.trans, axis=1)
    trans_cdf[:, -1] = 1.0
    pchoice_cdf = np.cumsum(eq.pchoice, axis=2)
    pchoice_cdf[:, :, -1] = 1.0

    out = np.zeros((n_paths, len(PANEL_COLUMNS)), dtype=np.float64)
    mid_y = ny // 2

    for path in range(n_paths):
        rng = np.random.default_rng(seed + path * 1000003 + 17)
        b_idx = nb - 1
        y_idx = mid_y
        in_def = False

        n_stand = 0
        n_def_ev = 0
        n_def_per = 0
        dy_list: list[float] = []
        sp_list: list[float] = []
        tb_list: list[float] = []
        ly_list: list[float] = []
        c_list: list[float] = []
        sum_y = 0.0
        sum_loss = 0.0

        for t in range(n_burnin + n_periods):
            rec = t >= n_burnin
            if not in_def:
                if rng.random() < eq.dprob[b_idx, y_idx]:
                    in_def = True
                    if rec:
                        n_def_ev += 1
                        n_def_per += 1
                        cd = float(eq.y_def[y_idx])
                        c_list.append(cd)
                        sum_y += float(eq.y_grid[y_idx])
                        sum_loss += float(eq.y_grid[y_idx] - cd)
                else:
                    bp_idx = int(np.searchsorted(pchoice_cdf[b_idx, y_idx], rng.random()))
                    bp_idx = min(bp_idx, nb - 1)
                    bi = float(eq.b_grid[b_idx])
                    bp = float(eq.b_grid[bp_idx])
                    yj = float(eq.y_grid[y_idx])
                    qv = float(eq.q[bp_idx, y_idx])
                    issuance = surv * bi - bp
                    debt_service = -float(eq.debt_mult[y_idx]) * base_flow * bi
                    tb = debt_service - qv * issuance
                    if rec:
                        n_stand += 1
                        dy_list.append(-bi / yj)
                        sp_list.append(float(spread_bp[bp_idx, y_idx]))
                        tb_list.append(tb / yj)
                        ly_list.append(float(np.log(yj)))
                        c_list.append(yj - tb)
                        sum_y += yj
                    b_idx = bp_idx
            else:
                if rec:
                    n_def_per += 1
                    cd = float(eq.y_def[y_idx])
                    c_list.append(cd)
                    sum_y += float(eq.y_grid[y_idx])
                    sum_loss += float(eq.y_grid[y_idx] - cd)
                if rng.random() < p.theta_reentry:
                    in_def = False
                    b_idx = int(rec_idx[b_idx])
            y_idx = int(np.searchsorted(trans_cdf[y_idx], rng.random()))
            y_idx = min(y_idx, ny - 1)

        def_prob_s = n_def_ev / (n_stand + n_def_ev) if (n_stand + n_def_ev) > 0 else 0.0
        def_rate_ann = 1.0 - (1.0 - def_prob_s) ** 4
        c_arr = np.asarray(c_list, dtype=np.float64)
        mean_c = float(c_arr.mean())
        cons_cv = float(c_arr.std(ddof=0) / max(mean_c, 1e-12))

        if n_stand > 2:
            sp_arr = np.asarray(sp_list, dtype=np.float64)
            tb_arr = np.asarray(tb_list, dtype=np.float64)
            ly_arr = np.asarray(ly_list, dtype=np.float64)
            mean_dy = float(np.mean(dy_list))
            mean_sp = float(sp_arr.mean())
            std_sp = float(sp_arr.std(ddof=0))
            corr_tb = float(np.corrcoef(tb_arr, ly_arr)[0, 1]) if tb_arr.std() > 1e-8 and ly_arr.std() > 1e-8 else 0.0
            corr_sp = float(np.corrcoef(sp_arr, ly_arr)[0, 1]) if sp_arr.std() > 1e-8 and ly_arr.std() > 1e-8 else 0.0
        else:
            mean_dy = mean_sp = std_sp = corr_tb = corr_sp = 0.0

        out[path] = [
            def_prob_s,
            def_rate_ann,
            mean_dy,
            mean_sp,
            std_sp,
            corr_tb,
            corr_sp,
            n_def_per / float(n_periods),
            cons_cv,
            sum_loss / max(sum_y, 1e-12),
        ]
    return out


def simulate_panel(
    eq: EquilibriumResult,
    n_paths: int = 100,
    n_burnin: int = 200,
    n_periods: int = 400,
    seed: int = 2026,
    backend: str = "auto",
) -> np.ndarray:
    """Simulate n_paths sovereign economies; returns array (n_paths, 10)."""
    use_cpp = (backend == "cpp17") or (backend == "auto" and CPP_AVAILABLE)
    if use_cpp:
        return cpp_simulate_panel(
            b_grid=eq.b_grid,
            y_grid=eq.y_grid,
            y_def=eq.y_def,
            debt_mult=eq.debt_mult,
            trans=eq.trans,
            q=eq.q,
            dprob=eq.dprob,
            pchoice=eq.pchoice,
            r=eq.params.r,
            lambda_mat=eq.params.lambda_mat,
            coupon_z=eq.params.coupon_z,
            theta_reentry=eq.params.theta_reentry,
            recovery_psi=eq.params.recovery_psi,
            n_paths=n_paths,
            n_burnin=n_burnin,
            n_periods=n_periods,
            seed=seed,
        )
    return _simulate_panel_python(eq, n_paths, n_burnin, n_periods, seed)


def summarize_panel(panel: np.ndarray) -> dict[str, float]:
    """Return mean across simulated country panels for each canonical moment."""
    means = panel.mean(axis=0)
    return {col: float(means[i]) for i, col in enumerate(PANEL_COLUMNS)}


def simulate_trace(
    eq: EquilibriumResult,
    n_periods: int = 160,
    seed: int = 7,
) -> dict[str, list[float] | list[int]]:
    """Record a single sovereign trajectory for crisis-episode visualization."""
    rng = np.random.default_rng(seed)
    p = eq.params
    nb = eq.b_grid.shape[0]
    ny = eq.y_grid.shape[0]
    surv = 1.0 - p.lambda_mat
    base_flow = p.base_flow()
    spread_bp = eq.annualized_spread_bp()
    rec_idx = np.array([int(np.argmin(np.abs(eq.b_grid - p.recovery_psi * bi))) for bi in eq.b_grid], dtype=np.int64)
    trans_cdf = np.cumsum(eq.trans, axis=1)
    trans_cdf[:, -1] = 1.0
    pchoice_cdf = np.cumsum(eq.pchoice, axis=2)
    pchoice_cdf[:, :, -1] = 1.0

    b_idx = nb - 1
    y_idx = ny // 2
    in_def = False

    t_list: list[int] = []
    y_list: list[float] = []
    c_list: list[float] = []
    dy_list: list[float] = []
    sp_list: list[float] = []
    def_flag: list[int] = []

    for t in range(n_periods):
        yj = float(eq.y_grid[y_idx])
        t_list.append(t)
        y_list.append(yj)
        if not in_def:
            if rng.random() < eq.dprob[b_idx, y_idx]:
                in_def = True
                def_flag.append(1)
                c_list.append(float(eq.y_def[y_idx]))
                dy_list.append(float(-eq.b_grid[b_idx] / yj))
                sp_list.append(float("nan"))
            else:
                bp_idx = int(np.searchsorted(pchoice_cdf[b_idx, y_idx], rng.random()))
                bp_idx = min(bp_idx, nb - 1)
                bi = float(eq.b_grid[b_idx])
                bp = float(eq.b_grid[bp_idx])
                qv = float(eq.q[bp_idx, y_idx])
                tb = -float(eq.debt_mult[y_idx]) * base_flow * bi - qv * (surv * bi - bp)
                def_flag.append(0)
                c_list.append(yj - tb)
                dy_list.append(float(-bi / yj))
                sp_list.append(float(spread_bp[bp_idx, y_idx]))
                b_idx = bp_idx
        else:
            def_flag.append(1)
            c_list.append(float(eq.y_def[y_idx]))
            dy_list.append(float(-eq.b_grid[b_idx] / yj))
            sp_list.append(float("nan"))
            if rng.random() < p.theta_reentry:
                in_def = False
                b_idx = int(rec_idx[b_idx])
        y_idx = int(np.searchsorted(trans_cdf[y_idx], rng.random()))
        y_idx = min(y_idx, ny - 1)

    return {
        "t": t_list,
        "y": y_list,
        "c": c_list,
        "debt_to_y": dy_list,
        "spread_bp": sp_list,
        "in_default": def_flag,
    }

"""Fiscal rule evaluation, Pareto frontier construction, and restructuring design."""

from __future__ import annotations

from dataclasses import replace
import numpy as np

from sovereign_debt.simulator import PANEL_COLUMNS, simulate_panel, summarize_panel
from sovereign_debt.solver import consumption_equivalent_variation, pricing_residual, solve_equilibrium
from sovereign_debt.types import SovereignParams


def evaluate_policy_regime(
    name: str,
    base_params: SovereignParams,
    v_baseline_ref: float | None = None,
    n_paths: int = 120,
    n_burnin: int = 200,
    n_periods: int = 400,
    seed: int = 2026,
    **overrides: float,
) -> tuple[dict[str, float | str], np.ndarray, float]:
    """Solve and simulate a sovereign policy/fiscal regime; return (row, panel, v0)."""
    p = replace(base_params, **overrides)
    eq = solve_equilibrium(p)
    panel = simulate_panel(eq, n_paths=n_paths, n_burnin=n_burnin, n_periods=n_periods, seed=seed)
    summary = summarize_panel(panel)
    v0 = eq.welfare_at_zero_debt()
    cev_pct = (
        0.0
        if v_baseline_ref is None
        else float(consumption_equivalent_variation(v_baseline_ref, v0, p.beta, p.gamma)) * 100.0
    )
    # Approximate ergodic creditor recovery rate = mean q / q_rf weighted? Use exact mean debt service share.
    row: dict[str, float | str] = {
        "regime": name,
        "lambda_mat": p.lambda_mat,
        "debt_cap_ratio": p.debt_cap_ratio,
        "countercyclical_slope": p.countercyclical_slope,
        "gdp_index_eta": p.gdp_index_eta,
        "recovery_psi": p.recovery_psi,
        "converged": float(eq.converged),
        "pricing_residual": pricing_residual(eq),
        "solve_ms": eq.solve_seconds * 1000.0,
        "v_zero_debt": v0,
        "cev_pct": cev_pct,
        "q_rf": p.risk_free_price(),
    }
    row.update(summary)
    return row, panel, v0


def pareto_frontier_mask(x_cost: np.ndarray, y_gain: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated points minimizing x_cost and maximizing y_gain."""
    n = x_cost.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if x_cost[j] <= x_cost[i] + 1e-12 and y_gain[j] >= y_gain[i] - 1e-12:
                if x_cost[j] < x_cost[i] - 1e-12 or y_gain[j] > y_gain[i] + 1e-12:
                    keep[i] = False
                    break
    return keep


def creditor_ex_ante_spread_summary(panel: np.ndarray) -> dict[str, float]:
    """Extract mean/std of debt/GDP, default rate, and spread for quick reporting."""
    return {
        "def_rate_ann_pct": float(panel[:, PANEL_COLUMNS.index("def_rate_ann")].mean() * 100.0),
        "mean_debt_to_y_pct": float(panel[:, PANEL_COLUMNS.index("mean_debt_to_y")].mean() * 100.0),
        "mean_spread_bp": float(panel[:, PANEL_COLUMNS.index("mean_spread_ann_bp")].mean()),
    }

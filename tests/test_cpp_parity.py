"""Strict numerical parity tests between native C++17 kernel and pure-Python reference."""

from __future__ import annotations

import numpy as np
import pytest

from sovereign_debt import CPP_AVAILABLE, solve_equilibrium
from sovereign_debt.simulator import simulate_panel
from sovereign_debt.types import SovereignParams


pytestmark = pytest.mark.skipif(not CPP_AVAILABLE, reason="C++17 library not compiled")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(nb=41, ny=7, lambda_mat=1.0, coupon_z=0.0, recovery_psi=0.0, gdp_index_eta=0.0, loss_mode="cap", b_min=-0.50),
        dict(nb=41, ny=7, lambda_mat=0.05, coupon_z=0.03, recovery_psi=0.0, gdp_index_eta=0.0, loss_mode="quadratic", b_min=-0.65),
        dict(nb=41, ny=7, lambda_mat=0.05, coupon_z=0.03, recovery_psi=0.35, gdp_index_eta=0.6, debt_cap_ratio=0.55, countercyclical_slope=0.5, loss_mode="quadratic", b_min=-0.65),
    ],
)
def test_cpp_python_equilibrium_exact_parity(kwargs: dict) -> None:
    params = SovereignParams(
        rho_b=0.004,
        rho_d=0.004,
        howard_steps=6,
        max_iter=150,
        tol_v=1e-8,
        tol_q=1e-8,
        **kwargs,
    )
    eq_cpp = solve_equilibrium(params, backend="cpp17")
    eq_py = solve_equilibrium(params, backend="python")
    assert eq_cpp.backend == "cpp17"
    assert eq_py.backend == "python"
    assert eq_cpp.iters == eq_py.iters
    assert np.max(np.abs(eq_cpp.V - eq_py.V)) < 1e-10
    assert np.max(np.abs(eq_cpp.VR - eq_py.VR)) < 1e-10
    assert np.max(np.abs(eq_cpp.VD - eq_py.VD)) < 1e-10
    assert np.max(np.abs(eq_cpp.q - eq_py.q)) < 1e-10
    assert np.max(np.abs(eq_cpp.qd - eq_py.qd)) < 1e-10
    assert np.max(np.abs(eq_cpp.dprob - eq_py.dprob)) < 1e-10
    assert np.max(np.abs(eq_cpp.qbar - eq_py.qbar)) < 1e-10
    assert np.max(np.abs(eq_cpp.pchoice - eq_py.pchoice)) < 1e-10


def test_cpp_python_simulation_statistical_consistency() -> None:
    params = SovereignParams(nb=41, ny=7, b_min=-0.65, howard_steps=6, max_iter=300)
    eq = solve_equilibrium(params, backend="cpp17")
    p_cpp = simulate_panel(eq, n_paths=120, n_burnin=150, n_periods=300, seed=123, backend="cpp17")
    p_py = simulate_panel(eq, n_paths=120, n_burnin=150, n_periods=300, seed=123, backend="python")
    assert np.all(np.isfinite(p_cpp))
    assert np.all(np.isfinite(p_py))
    # Different PRNG streams (SplitMix64 vs PCG64) -> distributions match tightly
    assert abs(p_cpp[:, 2].mean() - p_py[:, 2].mean()) < 0.03  # mean debt/Y
    assert abs(p_cpp[:, 1].mean() - p_py[:, 1].mean()) < 0.015  # annualized default rate
    assert abs(p_cpp[:, 3].mean() - p_py[:, 3].mean()) < 150.0  # spread bp

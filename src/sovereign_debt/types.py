"""Core data structures for the sovereign debt default engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class SovereignParams:
    """Structural parameters for short-term and long-term sovereign default models.

    Conventions:
      - Quarterly period length by default (annualized spread = (1+ytm)^4 - (1+r)^4).
      - Debt grid b <= 0 (so debt stock D = -b >= 0).
      - lambda_mat = 1.0 gives exact Arellano (2008) 1-period discount bond.
      - lambda_mat < 1.0 gives Chatterjee-Eyigungor (2012) long-term decaying bond
        with average maturity 1 / lambda_mat quarters.
      - coupon_z applies to the surviving fraction (1 - lambda_mat); base cash flow
        per unit of debt is lambda_mat + (1 - lambda_mat) * coupon_z.
      - recovery_psi = 0.0 gives full discharge; > 0 gives exact 2D default state
        with CAC restructuring recovery upon re-entry.
      - gdp_index_eta = 0.0 gives non-contingent debt; > 0 scales debt service by
        clip((y / y_bar)^eta, 0.70, 1.30).
      - debt_cap_ratio caps borrowing (-b' <= debt_cap_ratio * y_bar); optional
        countercyclical_slope adjusts cap to D_bar(y) = ratio*y_bar + slope*(y_bar - y).
    """

    # Grid settings
    nb: int = 121
    ny: int = 15
    b_min: float = -0.85
    b_max: float = 0.0
    discretization: str = "rouwenhorst"  # "rouwenhorst" or "tauchen"
    tauchen_m: float = 3.0

    # Endowment AR(1) in logs
    rho_y: float = 0.90
    sigma_eps: float = 0.025
    y_mean: float = 1.0

    # Preferences & world risk-free rate
    beta: float = 0.953
    gamma: float = 2.0
    r: float = 0.01

    # Debt contract & default cost
    lambda_mat: float = 0.05      # 20-quarter (5-year) average maturity
    coupon_z: float = 0.03
    theta_reentry: float = 0.0385  # ~6.5-year average exclusion? (1/0.0385 ~ 26q)
    recovery_psi: float = 0.0
    loss_mode: str = "quadratic"  # "quadratic" (CE 2012) or "cap" (Arellano 2008)
    d0: float = -0.18819          # CE quadratic loss linear coeff
    d1: float = 0.24558           # CE quadratic loss quadratic coeff
    y_def_cap_ratio: float = 0.969  # Arellano cap phi_0 * y_mean

    # Policy levers (fiscal rules & GDP indexation)
    gdp_index_eta: float = 0.0
    gdp_index_lo: float = 0.70
    gdp_index_hi: float = 1.30
    debt_cap_ratio: float = 10.0          # >= |b_min| means unconstrained
    countercyclical_slope: float = 0.0    # positive allows more borrowing in busts

    # Numerical solver controls (Extreme-Value Type I taste shocks)
    rho_b: float = 0.0025
    rho_d: float = 0.0025
    c_min: float = 1e-4
    damp_v: float = 0.85
    damp_q: float = 0.60
    max_iter: int = 800
    howard_steps: int = 12
    tol_v: float = 1e-7
    tol_q: float = 1e-7

    def base_flow(self) -> float:
        return self.lambda_mat + (1.0 - self.lambda_mat) * self.coupon_z

    def risk_free_price(self) -> float:
        return self.base_flow() / (self.r + self.lambda_mat)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EquilibriumResult:
    """Solved sovereign default equilibrium on the (b, y) grid."""

    params: SovereignParams
    b_grid: np.ndarray        # (nb,)
    y_grid: np.ndarray        # (ny,)
    y_def: np.ndarray         # (ny,)
    debt_mult: np.ndarray     # (ny,)
    d_cap: np.ndarray         # (ny,)
    trans: np.ndarray         # (ny, ny)
    ergodic_y: np.ndarray     # (ny,)
    V: np.ndarray             # (nb, ny)
    VR: np.ndarray            # (nb, ny)
    VD: np.ndarray            # (nb, ny)
    q: np.ndarray             # (nb, ny)
    qd: np.ndarray            # (nb, ny)
    dprob: np.ndarray         # (nb, ny)
    qbar: np.ndarray          # (nb, ny)
    pchoice: np.ndarray       # (nb, ny, nb)
    iters: int
    final_dv: float
    final_dq: float
    converged: bool
    backend: str              # "cpp17" or "python"
    solve_seconds: float

    def annualized_spread_bp(self) -> np.ndarray:
        """Annualized yield-to-maturity spread over risk-free rate in basis points."""
        base_flow = self.params.base_flow()
        lam = self.params.lambda_mat
        rf_ann = (1.0 + self.params.r) ** 4 - 1.0
        q_safe = np.maximum(self.q, 1e-8)
        ytm = base_flow / q_safe - lam
        ytm_ann = np.maximum(1.0 + ytm, 1e-6) ** 4 - 1.0
        return (ytm_ann - rf_ann) * 10000.0

    def laffer_revenue(self, y_idx: int) -> np.ndarray:
        """Debt-Laffer curve q(b', y) * (-b') for endowment state y_idx."""
        return self.q[:, y_idx] * (-self.b_grid)

    def welfare_at_zero_debt(self) -> float:
        """Ergodic-y expected value V(b=0, y)."""
        return float(np.dot(self.ergodic_y, self.V[-1, :]))

    def expected_policy_bp(self) -> np.ndarray:
        """Expected next-period debt choice E[b' | b, y] under choice probabilities."""
        return np.einsum("ijk,k->ij", self.pchoice, self.b_grid)

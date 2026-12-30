# sovereign-default-ltb-engine

![C++17](https://img.shields.io/badge/Core-C%2B%2B17%20(-O3%20%2F%20%2FO2)-0f172a?style=flat-square&logo=cplusplus)
![Python](https://img.shields.io/badge/Python-3.10%2B-0284c7?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/Surrogate-PyTorch%20PINN-ea580c?style=flat-square&logo=pytorch)
![Dashboard](https://img.shields.io/badge/Dashboard-Plotly%2082%20KB-0d9488?style=flat-square&logo=plotly)
![License](https://img.shields.io/badge/License-MIT-334155?style=flat-square)

End-to-end **Long-Term Sovereign Debt Default Engine** combining a zero-dependency **native C++17 equilibrium solver** (`extern "C"` ABI), **20-seed Simulated Method of Moments (SMM)** structural estimation, **Pareto-optimal fiscal rules & CAC restructuring design**, and a **PyTorch monotonicity-constrained Physics-Informed Operator Surrogate** evaluated on strictly disjoint ID/OOD macro regimes.

> Full academic report with equations, proofs, statistical tests, and honest negative findings: **[PAPER.md](PAPER.md)**  
> Interactive 4-tab dark-theme research dashboard (`82.0 KB`): **[dashboard/index.html](dashboard/index.html)**

---

## Key Verified Empirical Highlights

| Pillar | Metric | Verified Result |
|---|---|---|
| **C++17 Core Parity** | Max error vs NumPy oracle (`41×7` to `101×13`) | **`5.27 × 10⁻¹⁴`** |
| **C++17 Speedup** | Equilibrium solve / MC panel simulation | **`45.6×` / `279.3×`** (**`28.74M` cq/s**) |
| **Risk-Free Limit** | Analytical $q^{\text{rf}}$ error (1Q / 5Q / 20Q) | **`2.22 × 10⁻¹⁶` / `1.11 × 10⁻¹⁵` / `2.22 × 10⁻¹⁵`** |
| **Maturity Dilution** | 1Q → 33Q debt (identical preferences & cost) | Default **`0.07% → 4.92%/yr`**, Spread **`8.8 → 623.3 bp`** |
| **Fiscal Paradox** | Hard debt cap 25%–45% GDP | Default **`0.00%`**, Welfare **`CEV = -1.26%` to `-0.50%`** |
| **Crisis-Contingent Rule** | Combined Brake + GDP-Indexed ($\eta=0.5$) | Calm **`-0.46%`** → High-Vol **`+0.12%`**, Twin Crisis **`+0.08%`** |
| **CAC Restructuring** | Recovery haircut $\psi = 0.50$ | Default **`3.49% → 0.01%`**, Welfare **`+1.54% CEV`** |
| **SMM Recovery (n=20)** | $\beta$ / $d_1$ recovery & collinearity | $\hat{\beta}=0.9529$ (RMSE `0.0003`), `corr = -0.823`, Cov95 = `85%` |
| **PINN ResNet (3 seeds)** | Monotonicity violation & OOD RMSE | Mono-$y$ viol **`4.27% → 0.07%`**, OOD **`0.190`** (vs Ridge `0.588`) |

---

## Visual Overview

| Figure | Description |
|---|---|
| `reports/figures/fig1_equilibrium_laffer_dilution.png` | Bond price schedules, Debt-Laffer curves, maturity dilution bars, crisis episode trace |
| `reports/figures/fig2_fiscal_pareto_and_stress.png` | Policy welfare CEV bars, Pareto frontier (`cap × eta`), global-shock stress heatmap |
| `reports/figures/fig3_smm_recovery_identification.png` | SMM loss contour & collinearity ridge, 20-seed $\beta$ and $d_1$ CI recovery |
| `reports/figures/fig4_cpp_scaling_and_surrogate.png` | C++17 speedup scaling, ID vs OOD surrogate RMSE, hybrid warm-start diagnostics |

---

## Repository Structure

```text
sovereign-default-ltb-engine/
├── build_cpp.py                       # Cross-platform C++17 builder (MSVC /O2, g++/clang++ -O3)
├── src/sovereign_debt/
│   ├── cpp/sovereign_core.cpp         # Native C++17 kernel (Arellano, CE 2012, Yue recovery, GDP-idx, fiscal rules)
│   ├── _cpp_bridge.py                 # Typed ctypes ABI loader + CPP_AVAILABLE flag
│   ├── types.py                       # SovereignParams & EquilibriumResult dataclasses
│   ├── discretization.py              # Rouwenhorst (1995) & Tauchen (1986) Markov chains
│   ├── solver_py.py                   # Pure-NumPy reference oracle for parity verification
│   ├── solver.py                      # Unified solver dispatch, pricing residual, CEV algebra
│   ├── simulator.py                   # Multi-seed MC panel simulator & crisis trace recorder
│   ├── smm.py                         # Simulated Method of Moments + optimal W + sandwich SEs
│   ├── fiscal_opt.py                  # Policy evaluation & non-dominated Pareto frontier
│   ├── neural_surrogate.py            # PyTorch PINN ResNet + monotonicity penalty + Ridge baseline
│   └── stats.py                       # Bootstrap 95% CI, Wilcoxon signed-rank, Cohen's d
├── experiments/                       # 4 reproducible experiment scripts + artifact renderer
├── tests/                             # 21 pytest tests (theorems, C++17 parity, SMM, zero-leakage, artifacts)
├── reports/                           # Verified CSV/JSON outputs + 4 300-DPI PNG figures
├── dashboard/index.html               # Interactive Plotly CDN dashboard (82.0 KB)
├── Dockerfile                         # Reproducible Linux container compiling C++17 kernel
├── .github/workflows/ci.yml           # Automated build, C++17 verification, pytest & dashboard check
├── PAPER.md                           # Full research paper with honest negative results
└── pyproject.toml
```

---

## Quickstart

```bash
# 1. Install dependencies & compile native C++17 kernel
python -m pip install -e ".[test]"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python build_cpp.py

# 2. Run full verification suite (21 tests)
python -m pytest -v

# 3. Reproduce all experiments, CSV/JSON metrics, 300-DPI figures & Plotly dashboard
python -m experiments.run_all
```

### Docker
```bash
docker build -t sovereign-default-ltb-engine .
docker run --rm sovereign-default-ltb-engine
```

---

## Honest Limitations & Negative Findings

1. **No unverified external data:** All country panels are generated from our reproducible structural equilibrium DGP; `smm.py` provides the interface to plug in empirical country moment vectors.
2. **SMM collinearity:** $\beta$ and $d_1$ trade off along a ridge (`corr = -0.823`), leading to slight finite-sample under-coverage (`85%` vs nominal `95%`).
3. **Convergence nuance:** `CAC Recovery (psi=0.35)` stopped at `max_iter=1000` (`converged=0.0`), though pricing residual reached `2.27e-6`.
4. **Surrogate OOD & warm-start trade-off:** Neural error grows `6.8×` on extreme OOD stress regimes, and PINN warm-starts cut iterations (`15.0%` ID / `7.5%` OOD) but incur wall-clock overhead on fast C++17 solves.

---

## Author & License

**Nguyen Viet Truong Toan** (`nvttlearncode`) — B.S. → B.Eng. in Data Science, HUIT (Ho Chi Minh City, Vietnam).  
Released under the [MIT License](LICENSE).

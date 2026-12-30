# Long-Term Sovereign Debt Default, Maturity Dilution, Optimal Fiscal Rules, and Physics-Informed Operator Surrogates

**Author:** Nguyen Viet Truong Toan (`nvttlearncode`) — Data Science Engineer, Ho Chi Minh City University of Industry and Trade (HUIT)  
**Repository:** `sovereign-default-ltb-engine`  
**Artifact Provenance:** Every table, statistic, figure, and diagnostic reported below is produced deterministically by the codebase (`experiments/run_all.py`) from structural equilibrium solves and controlled Monte Carlo panels. No unverified external country series are hardcoded.

---

## Abstract

We design, implement, and benchmark **`sovereign-default-ltb-engine`**, an end-to-end quantitative macro-finance and high-performance systems framework uniting four components: (1) a zero-dependency **native C++17 equilibrium solver** (`sovereign_core.cpp`, `extern "C"` ABI) handling Arellano (2008) short-term debt, Chatterjee–Eyigungor (2012) long-term maturity dilution, exact two-dimensional debt-recovery states ($\psi \ge 0$), GDP-indexed debt service ($\eta \ge 0$), and countercyclical fiscal debt brakes; (2) a **20-trial Simulated Method of Moments (SMM)** estimator with optimal covariance weighting and sandwich Jacobian standard errors; (3) a **constrained Pareto fiscal-rule optimizer and macro-shock stress-test suite**; and (4) a **PyTorch monotonicity-constrained Physics-Informed Residual Operator Surrogate** evaluated on strictly disjoint in-distribution (ID) and out-of-distribution (OOD) parameter regimes.

Across grids from $41\times 7$ to $101\times 13$, the C++17 kernel matches the pure-NumPy reference oracle to **$5.27\times 10^{-14}$ max absolute error** while accelerating equilibrium solves by **16.5×–45.6×** and Monte Carlo panel simulation by **61.0×–279.3×** (peak **28.74M country-quarters/s**). Holding preferences and default costs fixed, extending debt maturity from 1Q to 33Q exposes the classic dilution externality: normalized Debt-Laffer peak revenue drops from **105.0%** to **54.7%**, annualized default jumps from **0.07%** to **4.92%**, and spreads rise from **8.8 bp** to **623.3 bp**. Hard debt caps (25%–45% GDP) eliminate defaults (`0.00%/yr`) yet **strictly reduce borrower welfare** (`CEV = -0.50%` to `-1.26%`), whereas GDP-indexed debt ($\eta=1.0$) and CAC recovery ($\psi=0.50$) improve welfare (`+0.38%` and `+1.54%`). Crucially, a combined countercyclical brake + GDP-indexed rule flips from welfare-reducing in tranquil times (`-0.46%`) to **welfare-improving under high volatility (`+0.12%`) and twin crises (`+0.08%`)**. Finally, we transparently report three negative/nuanced findings: (i) strong SMM collinearity (`corr(β, d1) = -0.823`) with slight finite-sample CI under-coverage (`85%` vs nominal `95%`), (ii) a `7×` OOD degradation gap for neural surrogates, and (iii) iteration reductions from PINN warm-starts (`15.0%` ID, `7.5%` OOD) that do not always translate to wall-clock speedups over cold C++17 starts.

---

## 1. Structural Model & Equilibrium Characterization

### 1.1 Endowment Process & Asymmetric Default Costs
Log endowment follows a stationary AR(1) process discretized via Rouwenhorst (1995) to preserve exact unconditional mean, variance, and autocorrelation $\rho_y$:
$$\ln y_t = \rho_y \ln y_{t-1} + \varepsilon_t, \qquad \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\varepsilon^2).$$
During financial autarky (default), output incurs either the Arellano (2008) asymmetric ceiling $y_{\text{def}}(y) = \min(y, \phi_0 \bar{y})$ or the Chatterjee–Eyigungor (2012) quadratic loss:
$$y_{\text{def}}(y) = y - \max(0, d_0 y + d_1 y^2).$$

### 1.2 Long-Term Sovereign Bonds, GDP Indexation, and Recovery States
Let $b \le 0$ denote net foreign assets (debt stock $D = -b \ge 0$). A fraction $\lambda \in (0, 1]$ of debt matures each quarter and the surviving fraction $(1-\lambda)$ carries coupon $z$, with base quarterly cash flow $f_0 = \lambda + (1-\lambda) z$. Under GDP-indexation elasticity $\eta \ge 0$, debt service scales by $m(y;\eta) = \text{clip}((y/\bar{y})^\eta, 0.70, 1.30)$. Fiscal rules impose a potentially state-contingent borrowing limit:
$$-b' \le \bar{D}(y) = \bar{D}_0 \bar{y} + s_{\text{cc}}(\bar{y} - y).$$
The repayment budget constraint is:
$$c(b, b', y) = y + m(y;\eta) f_0 b - q(b', y)\big(b' - (1-\lambda)b\big),$$
with CRRA utility $u(c) = (c^{1-\gamma}-1)/(1-\gamma)$ ($\ln c$ if $\gamma=1$).

When a sovereign defaults with debt $b$ and re-enters with probability $\theta$ carrying fraction $\psi \in [0, 1)$ of defaulted face value (CAC restructuring recovery), both value and creditor claims obey exact 2D Bellman equations:
$$V^D(b, y) = u(y_{\text{def}}(y)) + \beta \mathbb{E}_{y'|y}\big[\theta V(\psi b, y') + (1-\theta) V^D(b, y')\big],$$
$$Q^D(b, y) = \frac{1}{1+r}\mathbb{E}_{y'|y}\Big[\theta \psi \big((1-d(\psi b,y'))[m(y')f_0 + (1-\lambda)\bar{q}(\psi b,y')] + d(\psi b,y')Q^D(\psi b,y')\big) + (1-\theta)Q^D(b,y')\Big].$$
Setting $\psi = 0$ collapses $Q^D \equiv 0$ and renders $V^D$ independent of $b$, recovering Arellano (2008) ($\lambda = 1$) and Chatterjee–Eyigungor (2012) ($\lambda < 1$) exactly.

### 1.3 Extreme-Value Taste Shocks & Fixed-Point Stability
Following Dvorkin et al. (2021), tiny Gumbel preference shocks $(\rho_b, \rho_d) = (0.0025, 0.0025)$ smooth the discrete debt and default policies via softmax/log-sum-exp operators, ensuring a Lipschitz-continuous bond-price mapping. Annualized yield-to-maturity spreads satisfy:
$$i(b', y) = \frac{f_0}{q(b', y)} - \lambda, \qquad \text{spread}_{\text{ann}}(b', y) = \big[(1+i)^4 - (1+r)^4\big] \times 10^4\ \text{bp}.$$

### 1.4 Welfare Metric (CEV)
Consumption-equivalent variation (CEV) from regime $0$ to regime $1$ at zero debt averaged over the ergodic output distribution $\pi$ satisfies:
$$\text{CEV} = \left(\frac{V_1 + \frac{1}{(1-\beta)(1-\gamma)}}{V_0 + \frac{1}{(1-\beta)(1-\gamma)}}\right)^{\frac{1}{1-\gamma}} - 1 \quad (\gamma \ne 1).$$

---

## 2. Systems Architecture & Mathematical Verification

The native kernel (`src/sovereign_debt/cpp/sovereign_core.cpp`, zero external C++ dependencies, `extern "C"` ABI) compiles cleanly with MSVC `/W4 /O2 /std:c++17` on Windows and `g++ -O3 -std=c++17 -Wall -Wextra -Werror` on Linux CI. Key optimizations preserving IEEE-754 parity include:
1. Algebraic fast-paths for integer/half-integer CRRA utility ($\gamma \in \{0.5, 1, 2, 3\}$), eliminating inner-loop `std::pow` overhead.
2. Exact caching of policy-fixed flow utility and choice entropy outside the Howard policy-evaluation loop (using the identity $\ln p_k = (W_k - W_{\max})/\rho_b - \ln Z$), avoiding redundant `pow()` and `log()` evaluations.
3. Contiguous L1-cache column buffers `q_col` and `ev_col` during debt maximization.
4. Deterministic `SplitMix64` PRNG for thread-free high-throughput Monte Carlo simulation.

### 2.1 Analytical Risk-Free Limit Verification

| Contract | Analytical $q^{\text{rf}}$ | Max $|q - q^{\text{rf}}|$ | Max $\mid\text{Spread}\mid$ (bp) | Max $d(b,y)$ | Converged |
|---|---:|---:|---:|---:|:---:|
| Short-Term ($\lambda=1.0, z=0$) | 0.990099 | $2.22\times 10^{-16}$ | $8.88\times 10^{-12}$ | 0.0 | Yes |
| Medium ($\lambda=0.20, z=0.015$) | 1.009524 | $1.11\times 10^{-15}$ | $8.88\times 10^{-12}$ | 0.0 | Yes |
| Long-Term ($\lambda=0.05, z=0.03$) | 1.308333 | $2.22\times 10^{-15}$ | $0.00$ | 0.0 | Yes |

### 2.2 C++17 vs. Pure-NumPy Benchmark & Parity (80 Outer Iterations)

| Grid ($N_b \times N_y$) | States | C++17 Solve (ms) | NumPy Solve (ms) | Solve Speedup | Max Parity Err | C++17 Sim (ms) | NumPy Sim (ms) | Sim Speedup | MC Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `41×7` | 287 | 17.2 | 783.4 | **45.6×** | $3.77\times 10^{-14}$ | 1.88 | 524.7 | **279.3×** | **28.74M cq/s** |
| `61×9` | 549 | 64.8 | 1,423.8 | **22.0×** | $5.27\times 10^{-14}$ | 2.39 | 434.2 | **181.8×** | **22.61M cq/s** |
| `81×11` | 891 | 143.0 | 2,360.5 | **16.5×** | $4.41\times 10^{-14}$ | 2.14 | 410.3 | **191.7×** | **25.23M cq/s** |
| `101×13` | 1,313 | 226.0 | 3,748.2 | **16.6×** | $8.99\times 10^{-15}$ | 7.97 | 486.3 | **61.0×** | 6.77M cq/s |

*(200 independent country paths × 400 quarters recorded after 200 burn-in quarters in simulation panels; benchmark uses 120 × 450 = 54,000 country-quarters.)*

---

## 3. Empirical Results

### 3.1 Maturity Dilution & Debt-Laffer Curves (`exp1`, 101×13 grid, 200 paths × 400Q)

Holding preferences ($\beta = 0.953, \gamma = 2.0, r = 0.01, \theta = 0.0385$) and quadratic default cost ($d_0 = -0.18819, d_1 = 0.24558$) constant:

| Avg Maturity | $\lambda$ | $z$ | Peak Laffer Rev (% $Y$) | Def. Rate (%/yr) | Mean Debt/$Y$ (%) | Mean Spread (bp) | $\text{corr}(\text{TB}/Y, \ln y)$ | $\text{corr}(\text{sp}, \ln y)$ | Time in Default | $V(0, y)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1Q | 1.00 | 0.000 | 105.0% | 0.07% | 101.1% | 8.8 | -0.057 | -0.402 | 0.52% | 0.630 |
| 4Q | 0.25 | 0.015 | 104.8% | 0.33% | 100.9% | 32.8 | -0.060 | -0.728 | 2.43% | 0.628 |
| 10Q | 0.10 | 0.025 | 95.5% | 1.71% | 92.7% | 182.5 | -0.101 | -0.600 | 10.14% | 0.574 |
| 20Q (Baseline) | 0.05 | 0.030 | 71.8% | **3.49%** | **77.3%** | **382.4** | -0.041 | -0.486 | 18.69% | 0.478 |
| 33Q | 0.03 | 0.032 | 54.7% | 4.92% | 68.5% | 623.3 | +0.023 | -0.429 | 24.71% | 0.393 |

All five equilibria converged with pricing residuals between $1.29\times 10^{-6}$ and $1.72\times 10^{-6}$. Because long-term issuers cannot commit against future debt issuances that dilute existing bondholders, lenders price dilution risk preemptively—collapsing the Debt-Laffer peak nearly in half and driving a **69× jump in default frequency** and **71× jump in spreads**.

![Figure 1](reports/figures/fig1_equilibrium_laffer_dilution.png)

### 3.2 Optimal Fiscal Rules, Welfare Paradox & Stress Tests (`exp2`, 200 paths × 400Q)

| Policy Regime | Def. Rate (%/yr) [95% CI] | Debt/$Y$ (%) | Spread (bp) [95% CI] | Cons. CV (%) | CEV (%) | Wilcoxon $p$ (Def.) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (LT 20Q, No Rule) | 3.49% [3.26, 3.73] | 77.3% | 382.4 [380.0, 384.8] | 7.24% | 0.00% | — |
| Short-Term Benchmark (1Q) | 0.07% [0.04, 0.11] | 101.1% | 8.8 [8.3, 9.1] | 6.36% | +0.74% | $9.6\times 10^{-34}$ |
| Hard Cap 45% GDP | 0.00% [0.00, 0.00] | 42.1% | 0.005 [0.005, 0.005] | 6.11% | **-0.50%** | $9.5\times 10^{-34}$ |
| Hard Cap 35% GDP | 0.00% [0.00, 0.00] | 32.6% | 0.003 [0.003, 0.003] | 6.11% | **-0.85%** | $9.5\times 10^{-34}$ |
| Hard Cap 25% GDP | 0.00% [0.00, 0.00] | 22.1% | 0.001 [0.001, 0.001] | 6.10% | **-1.26%** | $9.5\times 10^{-34}$ |
| Countercyclical Brake (40%, $s=0.8$) | 0.00% [0.00, 0.00] | 37.6% | 0.026 [0.024, 0.028] | 5.95% | **-0.64%** | $9.5\times 10^{-34}$ |
| GDP-Indexed ($\eta=0.5$) | 3.13% [2.92, 3.34] | 81.1% | 335.1 [332.2, 337.6] | 7.18% | **+0.18%** | $8.5\times 10^{-6}$ |
| GDP-Indexed ($\eta=1.0$) | 2.69% [2.49, 2.91] | 85.2% | 289.4 [286.2, 292.4] | 7.07% | **+0.38%** | $1.9\times 10^{-13}$ |
| CAC Recovery ($\psi=0.35$)* | 2.15% [1.94, 2.36] | 100.1% | 168.6 [166.1, 171.1] | 6.77% | **+0.98%** | $8.5\times 10^{-19}$ |
| CAC Recovery ($\psi=0.50$) | 0.01% [0.00, 0.03] | 103.2% | 2.1 [2.0, 2.2] | 6.16% | **+1.54%** | $9.5\times 10^{-34}$ |
| Combined: Brake + GDP-Idx ($\eta=0.5$) | 0.00% [0.00, 0.00] | 42.5% | 1.1 [0.3, 1.8] | 5.89% | **-0.46%** | $9.5\times 10^{-34}$ |

*\*Honest numerical note: `CAC Recovery (psi=0.35)` hit `max_iter=1000` (`converged=0.0`) with a small residual of $2.27\times 10^{-6}$.*

**Macro-Shock Stress-Test Finding:** In tranquil regimes ($r=4.1\%$ ann., $\sigma_\varepsilon=2.5\%$), `Combined Brake + GDP-Idx` costs `-0.46%` CEV because the borrowing cap constrains an impatient sovereign. Under **High Volatility** ($\sigma_\varepsilon=3.5\%$) and **Twin Crisis** ($r=8.2\%$ ann., $\sigma_\varepsilon=3.5\%$), it **flips strictly positive** (`+0.12%` and `+0.08%` CEV) while slashing default rates from `4.94% → 0.10%` and `3.91% → 0.23%`. Meanwhile, pure world rate hikes (`r=4.1% → 12.6%`) induce *lower* steady-state default (`3.77% → 2.10%`) via endogenous deleveraging (`77.3% → 66.8%` debt/$Y$).

![Figure 2](reports/figures/fig2_fiscal_pareto_and_stress.png)

### 3.3 20-Seed SMM Structural Identification & Collinearity (`exp3`)

Targeting five simulated moments (`def_rate_ann`, `mean_debt_to_y`, `mean_spread_ann_bp`, `std_spread_ann_bp`, `corr_tb_y`) across 20 independent observed country panels ($N=80$ paths, $T=280$ quarters, distinct simulation seed per trial):

| Parameter | True Value | Mean $\hat{\theta}$ | Bias | RMSE | Asymptotic SE | Empirical 95% CI Cov. |
|---|---:|---:|---:|---:|---:|---:|
| $\beta$ (discount factor) | 0.9530 | 0.9529 | -0.00013 | 0.00033 | 0.00015 | **85.0%** |
| $d_1$ (quadratic loss) | 0.24558 | 0.24558 | +0.000003 | 0.00011 | 0.000083 | **85.0%** |

**Identification Diagnosis:** The Jacobian condition number is `15.15`, and asymptotic parameter correlation is **$\text{corr}(\beta, d_1) = -0.823$**. Economically, higher patience ($\beta \uparrow$) and steeper default penalties ($d_1 \uparrow$) both raise sustainable debt and lower spreads—forming the elongated diagonal ridge visible in Figure 3(A). Consequently, first-order asymptotic sandwich SEs modestly understate finite-sample Nelder–Mead + simulation variance (`85%` empirical vs `95%` nominal coverage).

![Figure 3](reports/figures/fig3_smm_recovery_identification.png)

### 3.4 Physics-Informed PyTorch Operator Surrogate (`exp4`, Disjoint Splits)

Models predict $q/q_{\text{rf}} \in (0, 1)$ over $(b', y, r, \sigma_\varepsilon, \lambda)$ using 16 train / 4 val / 4 unseen ID-test / 4 extrapolative OOD-test regimes (3 seeds per neural family; standardization fitted strictly on train):

| Model | ID RMSE | OOD Stress RMSE | Mono-$b'$ Viol. (%) | Mono-$y$ Viol. (%) | Inference (ms/grid) |
|---|---:|---:|---:|---:|---:|
| Poly-2 Ridge Baseline | 0.1172 | 0.5885 | 7.50% | 7.79% | 0.12 |
| ResNet MLP (No Physics, 3 seeds) | **0.0272** | 0.2110 | **0.00%** | 4.27% | 0.75 |
| **PINN ResNet (Monotonicity, 3 seeds)** | 0.0277 | **0.1897** | **0.00%** | **0.07%** | 0.64 |

Adding the soft monotonicity penalty ($\partial q / \partial b' \ge 0$, $\partial q / \partial y \ge 0$) slashes income-monotonicity violations by **61×** (`4.27% → 0.07%`) and lowers OOD extrapolation RMSE by **10.1%** vs unconstrained ResNet (**-67.8%** vs Ridge). **Honest negative results:**
1. **OOD gap:** Even the physics-informed surrogate degrades **6.8×** from ID (`0.0277`) to extreme OOD stress (`0.1897`), proving black-box surrogates should not replace exact solvers for policy scoring.
2. **Hybrid warm-start wall-clock overhead:** Feeding PINN predictions as `q_init` cuts equilibrium outer iterations by **15.0% on ID** (up to `34.9%`) and **7.5% on OOD** (up to `32.5%`), yet wall-clock solve time (`warm_ms`) is slower than cold start in 7 of 8 cases (e.g., `219 ms` vs `128 ms`) because non-equilibrium initial guesses trigger noisier intermediate Howard policy updates and slower damping recovery.

![Figure 4](reports/figures/fig4_cpp_scaling_and_surrogate.png)

---

## 4. Limitations & Reproducibility

- **Simulated ground truth:** All empirical panels arise from our structural equilibrium DGP rather than proprietary sovereign-spread databases. The `smm.py` interface accepts arbitrary empirical moment vectors `(def_rate_ann, debt_to_y, mean_spread_bp, std_spread_bp, corr_tb_y)` for direct real-country calibration.
- **Discrete state grid:** Although Extreme-Value smoothing guarantees Lipschitz continuity, the solver operates on discrete grids ($101\times 13$ baseline); `recovery_psi > 0` matches nearest grid index during simulation while interpolating linearly in the Bellman solver.
- **Endogenous risk-free rate / global risk aversion:** Foreign lenders are risk-neutral; adding stochastic discount factors / sudden-stop risk premia is a natural extension.

**Exact Reproduction:**
```bash
python build_cpp.py
python -m experiments.run_all
python -m pytest -v
```

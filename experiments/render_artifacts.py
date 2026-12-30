"""Render 4 publication-grade 300-DPI PNG figures and an interactive Plotly CDN dashboard (< 300 KB)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
DASH = ROOT / "dashboard" / "index.html"

# Clean publication palette
C_NAVY = "#0f172a"
C_BLUE = "#0284c7"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_ROSE = "#e11d48"
C_VIOLET = "#7c3aed"
C_SLATE = "#475569"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#94a3b8")
    ax.set_axisbelow(True)


def render_fig1(eq_sum: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Normalized bond price schedule across maturities
    ax = axes[0, 0]
    styles = {
        "1Q (lambda=1.00)": (C_TEAL, "-", 2.8, 0.9),
        "4Q (lambda=0.25)": (C_BLUE, "--", 2.0, 0.95),
        "20Q (lambda=0.05)": (C_ROSE, "-", 2.4, 1.0),
    }
    for label, d in eq_sum["laffer_curves"].items():
        col, ls, lw, alp = styles[label]
        ax.plot(np.array(d["debt"]) * 100.0, d["q_norm_mid"], lw=lw, ls=ls, alpha=alp, color=col, label=label)
    ax.set_title("(A) Bond Price Schedule q/q_rf at Median Output", fontsize=11, fontweight="bold", color=C_NAVY)
    ax.set_xlabel("Debt Stock (-b' / mean Y, %)")
    ax.set_ylabel("Normalized Price q / q_rf")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    _style_ax(ax)

    # (b) Debt-Laffer revenue curve
    ax = axes[0, 1]
    for label, d in eq_sum["laffer_curves"].items():
        col, ls, lw, alp = styles[label]
        ax.plot(np.array(d["debt"]) * 100.0, np.array(d["rev_norm"]) * 100.0, lw=lw, ls=ls, alpha=alp, color=col, label=label)
    ax.set_title("(B) Sovereign Debt-Laffer Curve (Dilution Shrinks Peak)", fontsize=11, fontweight="bold", color=C_NAVY)
    ax.set_xlabel("Debt Stock (-b' / mean Y, %)")
    ax.set_ylabel("Normalized Bond Revenue (% mean Y)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax)

    # (c) Maturity dilution empirical moments bar/line dual axis
    ax = axes[1, 0]
    df_mat = pd.read_csv(REPORTS / "maturity_dilution.csv")
    x = np.arange(len(df_mat))
    bars = ax.bar(x, df_mat["mean_spread_ann_bp"], width=0.55, color=C_ROSE, alpha=0.80, label="Mean Spread (bp)")
    ax.set_xticks(x)
    ax.set_xticklabels([l.split(" ")[0] for l in df_mat["label"]], fontsize=9)
    ax.set_ylabel("Annualized Spread (bp)", color=C_ROSE)
    ax.set_ylim(0, max(df_mat["mean_spread_ann_bp"]) * 1.16)
    ax.tick_params(axis="y", labelcolor=C_ROSE)
    ax.set_title("(C) Maturity Dilution: Longer Debt Raises Spreads & Defaults", fontsize=11, fontweight="bold", color=C_NAVY)
    _style_ax(ax)
    for idx_b, (b_rect, v) in enumerate(zip(bars, df_mat["mean_spread_ann_bp"])):
        y_off = v + max(df_mat["mean_spread_ann_bp"]) * (0.045 if idx_b >= 2 else 0.06)
        ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, y_off, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_ROSE)
    ax2 = ax.twinx()
    ax2.plot(x, df_mat["def_rate_ann"] * 100.0, color=C_NAVY, marker="o", lw=2.0, label="Default Rate (%/yr)")
    ax2.set_ylabel("Annualized Default Rate (%)", color=C_NAVY)
    ax2.set_ylim(-0.2, max(df_mat["def_rate_ann"] * 100.0) * 1.16)
    ax2.spines["top"].set_visible(False)

    # (d) Crisis episode simulation trace
    ax = axes[1, 1]
    tr = eq_sum["crisis_trace"]
    t = np.array(tr["t"])
    y = np.array(tr["y"])
    dy = np.array(tr["debt_to_y"]) * 100.0
    in_def = np.array(tr["in_default"])
    ax.fill_between(t, 0, np.max(dy) * 1.28, where=in_def > 0, color="#fecdd3", alpha=0.55, label="Default / Exclusion")
    ax.plot(t, dy, color=C_BLUE, lw=1.9, label="Debt / GDP (%)")
    ax.set_ylabel("Debt / GDP (%)", color=C_BLUE)
    ax.set_xlabel("Quarter")
    ax.set_title(f"(D) Simulated Sovereign Crisis Trace (seed={tr['seed']})", fontsize=11, fontweight="bold", color=C_NAVY)
    ax.set_ylim(0, max(dy) * 1.28 + 1.0)
    _style_ax(ax)
    ax_r = ax.twinx()
    ax_r.plot(t, y, color=C_TEAL, lw=1.4, ls="--", label="Output y_t")
    ax_r.set_ylabel("Output y_t", color=C_TEAL)
    ax_r.set_ylim(min(y) * 0.96, max(y) * 1.06)
    ax_r.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", ncol=3, frameon=True, facecolor="white", framealpha=0.88, fontsize=7.0)

    fig.suptitle("Figure 1 — Sovereign Default Equilibrium, Debt-Laffer Curves & Maturity Dilution", fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGS / "fig1_equilibrium_laffer_dilution.png", dpi=300)
    plt.close(fig)


def render_fig2(fs_sum: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Policy regime comparison (CEV vs Default Rate with 95% CI)
    df_r = pd.read_csv(REPORTS / "fiscal_regimes.csv")
    df_r = df_r[df_r["regime"] != "Short-Term Benchmark (1Q)"].copy()
    ax = axes[0]
    y_pos = np.arange(len(df_r))
    cev = df_r["cev_pct"].to_numpy()
    colors = [C_TEAL if v > 0.0 else (C_SLATE if abs(v) < 1e-6 else C_ROSE) for v in cev]
    ax.barh(y_pos, cev, color=colors, alpha=0.88, height=0.65)
    ax.axvline(0.0, color=C_NAVY, lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_r["regime"], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Welfare Gain CEV vs Baseline (%)")
    ax.set_title("(A) Policy Welfare (CEV %)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    _style_ax(ax)

    # (b) Pareto frontier: Default rate vs CEV
    df_p = pd.read_csv(REPORTS / "pareto_fiscal_grid.csv")
    ax = axes[1]
    sc = ax.scatter(
        df_p["def_rate_ann_pct"], df_p["cev_pct"],
        c=df_p["gdp_index_eta"], cmap="viridis", s=58, alpha=0.85, edgecolors="white", linewidth=0.5
    )
    pf = df_p[df_p["is_pareto"]].sort_values("def_rate_ann_pct")
    ax.plot(pf["def_rate_ann_pct"], pf["cev_pct"], color=C_ROSE, lw=2.1, marker="D", markersize=5.5, label="Pareto Frontier")
    ax.axhline(0.0, color="#64748b", lw=0.8, ls=":")
    ax.set_xlabel("Annualized Default Rate (%)")
    ax.set_ylabel("Welfare Gain CEV (%)")
    ax.set_title("(B) Fiscal Rule Pareto Frontier (color = eta)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("GDP-Indexation eta", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style_ax(ax)

    # (c) Stress-test heatmap: Default rate % across scenarios & policies
    df_s = pd.read_csv(REPORTS / "stress_test_matrix.csv")
    piv = df_s.pivot(index="scenario", columns="policy", values="def_rate_ann_pct")
    ax = axes[2]
    im = ax.imshow(piv.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(piv.shape[1]))
    ax.set_xticklabels(["Baseline", "Brake+GDP", "GDP-Idx 1.0", "Hard Cap 35%"], rotation=20, ha="right", fontsize=8)
    ax.set_yticks(np.arange(piv.shape[0]))
    ax.set_yticklabels([s.split("(")[0].strip() for s in piv.index], fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iloc[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold",
                    color="white" if val > piv.to_numpy().max() * 0.55 else C_NAVY)
    ax.set_title("(C) Stress-Test Default Rate (%/yr)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle("Figure 2 — Optimal Fiscal Rules, Pareto Frontier & Global-Shock Stress Tests", fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "fig2_fiscal_pareto_and_stress.png", dpi=300)
    plt.close(fig)


def render_fig3(smm_sum: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) SMM objective contour + 20-seed estimates
    ax = axes[0]
    b_g = np.array(smm_sum["surface_beta"])
    d_g = np.array(smm_sum["surface_d1"])
    Z = np.clip(np.array(smm_sum["surface_log10_loss"]), -2.0, 4.5)
    cf = ax.contourf(d_g, b_g, Z, levels=16, cmap="magma_r", alpha=0.90)
    df_t = pd.read_csv(REPORTS / "smm_recovery_trials.csv")
    ax.scatter(df_t["d1_hat"], df_t["beta_hat"], color="#38bdf8", edgecolors="black", s=46, lw=0.6, label="SMM Estimates (n=20)", zorder=4)
    ax.scatter([smm_sum["true_d1"]], [smm_sum["true_beta"]], color="#22c55e", marker="*", s=210, edgecolors="black", lw=0.7, label="True DGP", zorder=5)
    ax.set_xlabel("Default Cost Curvature (d1)")
    ax.set_ylabel("Discount Factor (beta)")
    ax.set_title(f"(A) SMM Surface & Ridge (corr={smm_sum['param_corr_beta_d1']:.2f})", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5, loc="lower right")
    fig.colorbar(cf, ax=ax, shrink=0.85, label="log10(SMM loss), clip<=4.5")

    # (b) Recovery distribution for beta
    ax = axes[1]
    trials = np.arange(len(df_t))
    se_b = smm_sum["asym_se_beta"]
    ax.errorbar(trials, df_t["beta_hat"], yerr=1.96 * se_b, fmt="o", color=C_BLUE, ecolor="#94a3b8", capsize=2.5, markersize=4.5, label="Estimate +/- 95% CI")
    ax.axhline(smm_sum["true_beta"], color=C_ROSE, ls="--", lw=1.8, label=f"True beta={smm_sum['true_beta']:.3f}")
    ax.set_xlabel("Independent Panel Trial")
    ax.set_ylabel("Estimated beta")
    ax.set_title(f"(B) beta Recovery (RMSE={smm_sum['beta_rmse']:.4f}, Cov={smm_sum['beta_cov95_pct']:.0f}%)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)

    # (c) Recovery distribution for d1
    ax = axes[2]
    se_d = smm_sum["asym_se_d1"]
    ax.errorbar(trials, df_t["d1_hat"], yerr=1.96 * se_d, fmt="o", color=C_TEAL, ecolor="#94a3b8", capsize=2.5, markersize=4.5, label="Estimate +/- 95% CI")
    ax.axhline(smm_sum["true_d1"], color=C_ROSE, ls="--", lw=1.8, label=f"True d1={smm_sum['true_d1']:.3f}")
    ax.set_xlabel("Independent Panel Trial")
    ax.set_ylabel("Estimated d1")
    ax.set_title(f"(C) d1 Recovery (RMSE={smm_sum['d1_rmse']:.4f}, Cov={smm_sum['d1_cov95_pct']:.0f}%)", fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)

    fig.suptitle("Figure 3 — 20-Seed SMM Structural Identification, Collinearity Ridge & CI Coverage", fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "fig3_smm_recovery_identification.png", dpi=300)
    plt.close(fig)


def render_fig4(eq_sum: dict, sur_sum: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) C++17 vs pure-Python solver speedup
    df_b = pd.read_csv(REPORTS / "cpp_benchmark.csv")
    ax = axes[0]
    x = np.arange(len(df_b))
    w = 0.36
    b1 = ax.bar(x - w / 2, df_b["solve_speedup"], width=w, color=C_BLUE, label="Equilibrium Solve Speedup")
    b2 = ax.bar(x + w / 2, df_b["sim_speedup"], width=w, color=C_VIOLET, label="MC Simulation Speedup")
    ax.set_xticks(x)
    ax.set_xticklabels(df_b["grid"], fontsize=9)
    ax.set_xlabel("State-Space Grid (N_b x N_y)")
    ax.set_ylabel("Speedup vs Pure NumPy (x)")
    ax.set_ylim(0, max(df_b["sim_speedup"].max(), df_b["solve_speedup"].max()) * 1.15)
    ax.set_title(f"(A) C++17 Kernel Speedup (parity <= {eq_sum['global_parity_max_err']:.1e})", fontsize=10.2, fontweight="bold", color=C_NAVY)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + max(df_b["sim_speedup"].max(), df_b["solve_speedup"].max()) * 0.02, f"{h:.1f}x", ha="center", va="bottom", fontsize=7.0)
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)

    # (b) Surrogate ID vs OOD RMSE
    df_s = pd.DataFrame(sur_sum["model_summary"])
    ax = axes[1]
    xs = np.arange(len(df_s))
    ws = 0.35
    r1 = ax.bar(xs - ws / 2, df_s["id_rmse"], width=ws, color=C_TEAL, label="In-Dist Test RMSE")
    r2 = ax.bar(xs + ws / 2, df_s["ood_rmse"], width=ws, color=C_AMBER, label="OOD Stress RMSE")
    ax.set_xticks(xs)
    short_names = [m.replace(" (No Physics)", "\n(No Phys)").replace(" (Monotonicity)", "\n(Mono PINN)").replace(" Baseline", "\nBaseline") for m in df_s["model"]]
    ax.set_xticklabels(short_names, fontsize=8)
    ax.set_ylabel("RMSE on q / q_rf")
    ax.set_title("(B) Surrogate Generalization: ID vs OOD Gap", fontsize=10.2, fontweight="bold", color=C_NAVY)
    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + df_s["ood_rmse"].max() * 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.legend(frameon=False, fontsize=8)
    _style_ax(ax)

    # (c) Hybrid warmstart iteration reduction
    df_w = pd.read_csv(REPORTS / "surrogate_hybrid_warmstart.csv")
    ax = axes[2]
    xw = np.arange(len(df_w))
    c_bar = [C_TEAL if sp == "ID" else C_AMBER for sp in df_w["split"]]
    bars = ax.bar(xw, df_w["iter_reduction_pct"], color=c_bar, width=0.62)
    ax.axhline(0.0, color=C_NAVY, lw=0.9)
    labels_w = [f"{r['split']}\nr={r['r']:.3f},s={r['sigma_eps']:.3f}" for _, r in df_w.iterrows()]
    ax.set_xticks(xw)
    ax.set_xticklabels(labels_w, rotation=32, ha="right", fontsize=6.8)
    ax.set_ylabel("Equilibrium Iter Reduction (%)")
    ax.set_title("(C) Hybrid PINN Warmstart -> C++17 Solver", fontsize=10.2, fontweight="bold", color=C_NAVY)
    for rect, val in zip(bars, df_w["iter_reduction_pct"]):
        va = "bottom" if val >= 0 else "top"
        ax.text(rect.get_x() + rect.get_width() / 2, val + (1.2 if val >= 0 else -1.2), f"{val:.1f}%", ha="center", va=va, fontsize=6.7)
    _style_ax(ax)

    fig.suptitle("Figure 4 — Native C++17 Performance, Physics-Informed Surrogate OOD & Hybrid Acceleration", fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "fig4_cpp_scaling_and_surrogate.png", dpi=300)
    plt.close(fig)


def render_dashboard(eq_sum: dict, fs_sum: dict, smm_sum: dict, sur_sum: dict) -> None:
    DASH.parent.mkdir(parents=True, exist_ok=True)
    bm = eq_sum["baseline_moments"]
    max_solve_sp = max(r["solve_speedup"] for r in eq_sum["cpp_benchmark"])
    max_sim_mc = max(r["cpp_sim_mc_per_sec"] for r in eq_sum["cpp_benchmark"])

    payload = {
        "laffer": eq_sum["laffer_curves"],
        "heatmap": eq_sum["heatmap_q_norm"],
        "trace": eq_sum["crisis_trace"],
        "regimes": fs_sum["fiscal_regimes"],
        "pareto": pd.read_csv(REPORTS / "pareto_fiscal_grid.csv").round(4).to_dict(orient="records"),
        "stress": fs_sum["stress_matrix"],
        "smm": {
            "true_beta": smm_sum["true_beta"],
            "true_d1": smm_sum["true_d1"],
            "beta_hat": [round(t["beta_hat"], 5) for t in smm_sum["trials"]],
            "d1_hat": [round(t["d1_hat"], 5) for t in smm_sum["trials"]],
            "surface_beta": smm_sum["surface_beta"],
            "surface_d1": smm_sum["surface_d1"],
            "surface_log10_loss": np.clip(np.array(smm_sum["surface_log10_loss"]), -2.0, 4.5).round(4).tolist(),
        },
        "cpp": eq_sum["cpp_benchmark"],
        "surrogate": sur_sum["model_summary"],
        "warm": sur_sum["hybrid_warmstart"],
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sovereign Default LTB Engine — Interactive Research Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#38bdf8; --teal:#2dd4bf; --rose:#fb7185; --amber:#fbbf24; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  header {{ padding:24px 32px 14px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; }}
  h1 {{ font-size:21px; font-weight:700; letter-spacing:-0.02em; color:#f8fafc; }}
  .sub {{ font-size:13px; color:var(--muted); margin-top:4px; }}
  .badge {{ font-size:11px; padding:4px 10px; border-radius:999px; background:#0c4a6e; color:#7dd3fc; border:1px solid #0284c7; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; padding:18px 32px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }}
  .kpi .val {{ font-size:22px; font-weight:700; color:#f8fafc; margin-top:4px; }}
  .kpi .note {{ font-size:11px; color:var(--teal); margin-top:2px; }}
  .tabs {{ display:flex; gap:8px; padding:0 32px 14px; flex-wrap:wrap; }}
  .tab {{ padding:8px 14px; border-radius:8px; border:1px solid var(--border); background:var(--card); color:var(--muted); cursor:pointer; font-size:13px; font-weight:600; }}
  .tab.active {{ background:#0284c7; color:#fff; border-color:#38bdf8; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; padding:0 32px 32px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .chart {{ width:100%; height:360px; }}
  .hidden {{ display:none; }}
  footer {{ padding:14px 32px 24px; color:var(--muted); font-size:11.5px; border-top:1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>sovereign-default-ltb-engine</h1>
    <div class="sub">Long-Term Sovereign Default · C++17 Equilibrium Solver · SMM Identification · Fiscal Rules · Physics-Informed Neural Operator</div>
  </div>
  <span class="badge">nvttlearncode · HUIT</span>
</header>

<section class="kpis">
  <div class="kpi"><div class="lbl">Baseline Default Rate</div><div class="val">{bm['def_rate_ann']*100:.2f}%</div><div class="note">Annualized (LT 20Q debt)</div></div>
  <div class="kpi"><div class="lbl">Mean Debt / Output</div><div class="val">{bm['mean_debt_to_y']*100:.1f}%</div><div class="note">Quarterly Y denominator</div></div>
  <div class="kpi"><div class="lbl">Mean Sovereign Spread</div><div class="val">{bm['mean_spread_ann_bp']:.0f} bp</div><div class="note">corr(TB/Y, y) = {bm['corr_tb_y']:.2f}</div></div>
  <div class="kpi"><div class="lbl">C++17 Solve Speedup</div><div class="val">{max_solve_sp:.1f}&times;</div><div class="note">Parity err &le; {eq_sum['global_parity_max_err']:.1e}</div></div>
  <div class="kpi"><div class="lbl">MC Throughput</div><div class="val">{max_sim_mc:.2f}M</div><div class="note">Country-quarters / sec</div></div>
  <div class="kpi"><div class="lbl">SMM 95% CI Coverage</div><div class="val">{smm_sum['beta_cov95_pct']:.0f}% / {smm_sum['d1_cov95_pct']:.0f}%</div><div class="note">&beta; / d<sub>1</sub> (n=20 trials)</div></div>
</section>

<div class="tabs">
  <button class="tab active" onclick="showTab('eq',this)">1. Equilibrium &amp; Laffer</button>
  <button class="tab" onclick="showTab('fiscal',this)">2. Fiscal Rules &amp; Stress</button>
  <button class="tab" onclick="showTab('smm',this)">3. SMM Identification</button>
  <button class="tab" onclick="showTab('ml',this)">4. C++17 &amp; Neural Operator</button>
</div>

<section id="tab-eq" class="grid">
  <div class="panel"><div id="c-laffer" class="chart"></div></div>
  <div class="panel"><div id="c-heat" class="chart"></div></div>
  <div class="panel" style="grid-column:1/-1;"><div id="c-trace" class="chart" style="height:310px;"></div></div>
</section>

<section id="tab-fiscal" class="grid hidden">
  <div class="panel"><div id="c-regimes" class="chart"></div></div>
  <div class="panel"><div id="c-pareto" class="chart"></div></div>
  <div class="panel" style="grid-column:1/-1;"><div id="c-stress" class="chart" style="height:310px;"></div></div>
</section>

<section id="tab-smm" class="grid hidden">
  <div class="panel"><div id="c-smm-contour" class="chart"></div></div>
  <div class="panel"><div id="c-smm-err" class="chart"></div></div>
</section>

<section id="tab-ml" class="grid hidden">
  <div class="panel"><div id="c-cpp" class="chart"></div></div>
  <div class="panel"><div id="c-sur" class="chart"></div></div>
  <div class="panel" style="grid-column:1/-1;"><div id="c-warm" class="chart" style="height:310px;"></div></div>
</section>

<footer>Reproducible structural simulation outputs generated directly from C++17 equilibrium solves &amp; PyTorch experiments (no hardcoded metrics). Author: Nguyen Viet Truong Toan (nvttlearncode).</footer>

<script>
const D = {data_json};
const BASE = {{paper_bgcolor:'#111827',plot_bgcolor:'#111827',font:{{color:'#e5e7eb',size:11}},margin:{{l:56,r:24,t:42,b:48}},xaxis:{{gridcolor:'#1f2937'}},yaxis:{{gridcolor:'#1f2937'}}}};

function showTab(id,btn){{
  document.querySelectorAll('.grid').forEach(e=>e.classList.add('hidden'));
  document.querySelectorAll('.tab').forEach(e=>e.classList.remove('active'));
  document.getElementById('tab-'+id).classList.remove('hidden');
  btn.classList.add('active');
  setTimeout(()=>window.dispatchEvent(new Event('resize')),30);
}}

// Tab 1
Plotly.newPlot('c-laffer', Object.entries(D.laffer).map(([k,v],i)=>({{
  x:v.debt.map(x=>x*100), y:v.rev_norm.map(y=>y*100), name:k, mode:'lines',
  line:{{width:2.5,color:['#2dd4bf','#38bdf8','#fb7185'][i%3]}}
}})), {{...BASE,title:'Debt-Laffer Revenue Curve (Normalized)',xaxis:{{title:'Debt / mean Y (%)',gridcolor:'#1f2937'}},yaxis:{{title:'Bond Revenue (% mean Y)',gridcolor:'#1f2937'}}}}, {{responsive:true}});

Plotly.newPlot('c-heat', [{{
  z:D.heatmap.q_norm, x:D.heatmap.y, y:D.heatmap.b.map(x=>x*100), type:'heatmap', colorscale:'Viridis',
  colorbar:{{title:'q / q_rf'}}
}}], {{...BASE,title:'Equilibrium Normalized Bond Price Heatmap q(b\', y)',xaxis:{{title:'Output y'}},yaxis:{{title:'Debt (-b\', % Y)'}}}}, {{responsive:true}});

Plotly.newPlot('c-trace', [
  {{x:D.trace.t, y:D.trace.debt_to_y.map(x=>x*100), name:'Debt/Y (%)', line:{{color:'#38bdf8',width:2}}}},
  {{x:D.trace.t, y:D.trace.y.map(x=>x*100), name:'Output Index (y=100)', line:{{color:'#2dd4bf',width:1.6,dash:'dot'}}}},
  {{x:D.trace.t, y:D.trace.in_default.map(x=>x*80), name:'Default Episode', fill:'tozeroy', mode:'none', fillcolor:'rgba(251,113,133,0.28)'}}
], {{...BASE,title:'Simulated Sovereign Debt Crisis Trace (Baseline 20Q Debt)',xaxis:{{title:'Quarter',gridcolor:'#1f2937'}},yaxis:{{title:'% / Index',gridcolor:'#1f2937'}}}}, {{responsive:true}});

// Tab 2
const reg = D.regimes.filter(r=>r.regime!=='Short-Term Benchmark (1Q)');
Plotly.newPlot('c-regimes', [{{
  y:reg.map(r=>r.regime), x:reg.map(r=>r.cev_pct), type:'bar', orientation:'h',
  marker:{{color:reg.map(r=>r.cev_pct>=0?'#2dd4bf':'#fb7185')}}
}}], {{...BASE,margin:{{l:195,r:20,t:42,b:44}},title:'Welfare Gain vs Baseline (CEV %)',yaxis:{{autorange:'reversed',gridcolor:'#1f2937'}},xaxis:{{title:'CEV (%)',gridcolor:'#1f2937'}}}}, {{responsive:true}});

const pf = D.pareto.filter(r=>r.is_pareto).sort((a,b)=>a.def_rate_ann_pct-b.def_rate_ann_pct);
Plotly.newPlot('c-pareto', [
  {{x:D.pareto.map(r=>r.def_rate_ann_pct), y:D.pareto.map(r=>r.cev_pct), mode:'markers', name:'Policy Grid',
    marker:{{size:8,color:D.pareto.map(r=>r.gdp_index_eta),colorscale:'Viridis',showscale:true,colorbar:{{title:'eta'}}}}}},
  {{x:pf.map(r=>r.def_rate_ann_pct), y:pf.map(r=>r.cev_pct), mode:'lines+markers', name:'Pareto Frontier',
    line:{{color:'#fb7185',width:2.2}},marker:{{size:7,symbol:'diamond',color:'#fb7185'}}}}
], {{...BASE,title:'Fiscal Rule Pareto Frontier',xaxis:{{title:'Annualized Default Rate (%)',gridcolor:'#1f2937'}},yaxis:{{title:'CEV (%)',gridcolor:'#1f2937'}}}}, {{responsive:true}});

const scens = [...new Set(D.stress.map(r=>r.scenario))];
const pols = [...new Set(D.stress.map(r=>r.policy))];
Plotly.newPlot('c-stress', pols.map((pol,i)=>({{
  x:scens.map(s=>s.split('(')[0].trim()),
  y:scens.map(s=>(D.stress.find(r=>r.scenario===s&&r.policy===pol)||{{}}).def_rate_ann_pct),
  type:'bar', name:pol, marker:{{color:['#fb7185','#fbbf24','#2dd4bf','#38bdf8'][i%4]}}
}})), {{...BASE,barmode:'group',title:'Stress-Test Annualized Default Rate (%) Across Macro Shocks',yaxis:{{title:'Default Rate (%/yr)',gridcolor:'#1f2937'}}}}, {{responsive:true}});

// Tab 3
Plotly.newPlot('c-smm-contour', [
  {{z:D.smm.surface_log10_loss, x:D.smm.surface_d1, y:D.smm.surface_beta, type:'contour', colorscale:'Magma', reversescale:true, colorbar:{{title:'log10 L'}}}},
  {{x:D.smm.d1_hat, y:D.smm.beta_hat, mode:'markers', name:'20 SMM Trials', marker:{{color:'#38bdf8',size:8,line:{{color:'#000',width:1}}}}}},
  {{x:[D.smm.true_d1], y:[D.smm.true_beta], mode:'markers', name:'True DGP', marker:{{color:'#22c55e',size:14,symbol:'star',line:{{color:'#000',width:1}}}}}}
], {{...BASE,title:'SMM Loss Surface & Identification Ridge',xaxis:{{title:'d1 (default cost curvature)'}},yaxis:{{title:'beta (discount factor)'}}}}, {{responsive:true}});

Plotly.newPlot('c-smm-err', [
  {{x:D.smm.beta_hat.map((_,i)=>i), y:D.smm.beta_hat.map(v=>v-D.smm.true_beta), mode:'markers+lines', name:'beta err', line:{{color:'#38bdf8'}}}},
  {{x:D.smm.d1_hat.map((_,i)=>i), y:D.smm.d1_hat.map(v=>v-D.smm.true_d1), mode:'markers+lines', name:'d1 err', line:{{color:'#2dd4bf'}}}}
], {{...BASE,title:'Parameter Estimation Errors Across 20 Independent Panels',xaxis:{{title:'Trial',gridcolor:'#1f2937'}},yaxis:{{title:'hat - true',gridcolor:'#1f2937'}}}}, {{responsive:true}});

// Tab 4
Plotly.newPlot('c-cpp', [
  {{x:D.cpp.map(r=>r.grid), y:D.cpp.map(r=>r.solve_speedup), type:'bar', name:'Solve Speedup (x)', marker:{{color:'#38bdf8'}}}},
  {{x:D.cpp.map(r=>r.grid), y:D.cpp.map(r=>r.sim_speedup), type:'bar', name:'MC Sim Speedup (x)', marker:{{color:'#a78bfa'}}}}
], {{...BASE,barmode:'group',title:'Native C++17 Kernel Speedup vs Pure NumPy',xaxis:{{title:'Grid (N_b x N_y)'}},yaxis:{{title:'Speedup (x)',gridcolor:'#1f2937'}}}}, {{responsive:true}});

Plotly.newPlot('c-sur', [
  {{x:D.surrogate.map(r=>r.model), y:D.surrogate.map(r=>r.id_rmse), type:'bar', name:'In-Dist RMSE', marker:{{color:'#2dd4bf'}}}},
  {{x:D.surrogate.map(r=>r.model), y:D.surrogate.map(r=>r.ood_rmse), type:'bar', name:'OOD Stress RMSE', marker:{{color:'#fbbf24'}}}}
], {{...BASE,barmode:'group',title:'Surrogate Generalization: ID vs OOD Stress Regimes',yaxis:{{title:'RMSE (q/q_rf)',gridcolor:'#1f2937'}}}}, {{responsive:true}});

Plotly.newPlot('c-warm', [{{
  x:D.warm.map(r=>`${{r.split}} r=${{r.r}} s=${{r.sigma_eps}}`),
  y:D.warm.map(r=>r.iter_reduction_pct),
  type:'bar', marker:{{color:D.warm.map(r=>r.split==='ID'?'#2dd4bf':'#fbbf24')}}
}}], {{...BASE,title:'Hybrid PINN Warmstart -> C++17 Equilibrium Iteration Reduction (%)',yaxis:{{title:'Iter Reduction (%)',gridcolor:'#1f2937'}}}}, {{responsive:true}});
</script>
</body>
</html>
"""
    DASH.write_text(html, encoding="utf-8")
    print(f"[render] Dashboard written: {DASH} ({DASH.stat().st_size / 1024:.1f} KB)")


def run() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    eq_sum = json.loads((REPORTS / "equilibrium_summary.json").read_text(encoding="utf-8"))
    fs_sum = json.loads((REPORTS / "fiscal_stress_summary.json").read_text(encoding="utf-8"))
    smm_sum = json.loads((REPORTS / "smm_summary.json").read_text(encoding="utf-8"))
    sur_sum = json.loads((REPORTS / "surrogate_summary.json").read_text(encoding="utf-8"))

    render_fig1(eq_sum)
    render_fig2(fs_sum)
    render_fig3(smm_sum)
    render_fig4(eq_sum, sur_sum)
    render_dashboard(eq_sum, fs_sum, smm_sum, sur_sum)
    print("[render] All 4 figures (300 DPI) + dashboard generated.")


if __name__ == "__main__":
    run()

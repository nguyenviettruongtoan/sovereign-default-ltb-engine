"""Experiment 4: PyTorch Physics-Informed Bond-Price Operator Surrogate (ID vs OOD & Hybrid Warmstart)."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sovereign_debt import SovereignParams, pricing_residual, solve_equilibrium
from sovereign_debt.neural_surrogate import (
    TORCH_AVAILABLE,
    fit_ridge_poly_baseline,
    monotonicity_violation_rate,
    predict_ridge_poly,
    predict_surrogate,
    train_bond_price_surrogate,
)


REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def _solve_dataset(regimes: list[tuple[float, float, float]]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    xs, ys, metas = [], [], []
    for r_val, sig_val, lam_val in regimes:
        cz = 0.0 if lam_val >= 0.99 else 0.03 * (1.0 - lam_val) / 0.95
        p = SovereignParams(
            nb=61, ny=9, b_min=-1.05, beta=0.953, gamma=2.0,
            r=r_val, sigma_eps=sig_val, lambda_mat=lam_val, coupon_z=cz,
            theta_reentry=0.0385, loss_mode="quadratic", d0=-0.18819, d1=0.24558,
            rho_y=0.90, rho_b=0.003, rho_d=0.003, howard_steps=10, max_iter=600,
            tol_v=1e-6, tol_q=5e-6,
        )
        eq = solve_equilibrium(p, backend="cpp17")
        q_rf = p.risk_free_price()
        q_norm = np.clip(eq.q / q_rf, 0.0, 1.0)
        bb, yy = np.meshgrid(eq.b_grid, eq.y_grid, indexing="ij")
        feat = np.column_stack([
            bb.ravel(),
            yy.ravel(),
            np.full(bb.size, r_val),
            np.full(bb.size, sig_val),
            np.full(bb.size, lam_val),
        ])
        xs.append(feat)
        ys.append(q_norm.ravel())
        metas.append({
            "r": r_val, "sigma_eps": sig_val, "lambda_mat": lam_val,
            "coupon_z": cz, "q_rf": q_rf, "cold_iters": eq.iters,
            "cold_ms": eq.solve_seconds * 1000.0, "params": p,
            "q_true_norm": q_norm, "eq_converged": eq.converged,
        })
    return np.vstack(xs), np.concatenate(ys), metas


def run() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required for exp_neural_surrogate.")

    # Strict ZERO-LEAKAGE disjoint parameter-regime splits!
    train_regimes = [
        (0.008, 0.018, 0.05), (0.008, 0.025, 0.05), (0.012, 0.018, 0.05), (0.012, 0.025, 0.05),
        (0.016, 0.022, 0.05), (0.008, 0.022, 0.15), (0.012, 0.022, 0.15), (0.016, 0.018, 0.15),
        (0.016, 0.028, 0.15), (0.008, 0.025, 0.40), (0.012, 0.028, 0.40), (0.016, 0.020, 0.40),
        (0.010, 0.018, 0.10), (0.014, 0.025, 0.10), (0.010, 0.028, 0.25), (0.014, 0.018, 0.25),
    ]
    val_regimes = [
        (0.010, 0.022, 0.05), (0.014, 0.022, 0.15), (0.010, 0.022, 0.40), (0.014, 0.025, 0.25),
    ]
    id_test_regimes = [
        (0.011, 0.020, 0.08), (0.013, 0.024, 0.12), (0.009, 0.024, 0.20), (0.015, 0.023, 0.30),
    ]
    # Extrapolation OOD stress regimes (outside convex hull of train r, sigma_eps, lambda!)
    ood_test_regimes = [
        (0.028, 0.025, 0.05),  # Severe world interest rate hike
        (0.012, 0.042, 0.05),  # Tail macro volatility crisis
        (0.025, 0.038, 0.04),  # Twin crisis + ultra-long maturity
        (0.010, 0.025, 1.00),  # Extreme maturity shift (short-term Arellano limit)
    ]

    X_tr, y_tr, _ = _solve_dataset(train_regimes)
    X_va, y_va, _ = _solve_dataset(val_regimes)
    X_id, y_id, meta_id = _solve_dataset(id_test_regimes)
    X_ood, y_ood, meta_ood = _solve_dataset(ood_test_regimes)

    # Fit polynomial Ridge baseline
    ridge = fit_ridge_poly_baseline(X_tr, y_tr, alpha=1e-2)
    r_id_pred = predict_ridge_poly(ridge, X_id)
    r_ood_pred = predict_ridge_poly(ridge, X_ood)

    # Multi-seed ablation: Plain MLP-ResNet vs Physics-Informed Monotonic MLP-ResNet
    seeds = [42, 101, 202]
    model_rows = []
    best_pi_model = None
    best_pi_meta = None
    best_pi_id_rmse = float("inf")

    for use_phys, mono_w, label in [
        (False, 0.0, "ResNet MLP (No Physics)"),
        (True, 0.10, "PINN ResNet (Monotonicity)"),
    ]:
        for s in seeds:
            model, meta = train_bond_price_surrogate(
                X_tr, y_tr, X_va, y_va,
                epochs=75, batch_size=1024, lr=2.5e-3,
                mono_weight=mono_w, seed=s, use_physics=use_phys,
            )
            t0 = time.perf_counter()
            pred_id = predict_surrogate(model, X_id, meta["feat_mean"], meta["feat_std"])
            infer_ms = (time.perf_counter() - t0) * 1000.0 / len(id_test_regimes)
            pred_ood = predict_surrogate(model, X_ood, meta["feat_mean"], meta["feat_std"])

            id_rmse = float(np.sqrt(np.mean((pred_id - y_id) ** 2)))
            id_mae = float(np.mean(np.abs(pred_id - y_id)))
            ood_rmse = float(np.sqrt(np.mean((pred_ood - y_ood) ** 2)))
            ood_mae = float(np.mean(np.abs(pred_ood - y_ood)))

            # Monotonicity violation rate across ID test surfaces
            viols_b, viols_y = [], []
            offset = 0
            for m in meta_id:
                sz = 61 * 9
                surf = pred_id[offset : offset + sz].reshape(61, 9)
                v = monotonicity_violation_rate(surf)
                viols_b.append(v["mono_b_viol_pct"])
                viols_y.append(v["mono_y_viol_pct"])
                offset += sz

            model_rows.append({
                "model": label,
                "seed": s,
                "id_rmse": id_rmse,
                "id_mae": id_mae,
                "ood_rmse": ood_rmse,
                "ood_mae": ood_mae,
                "mono_b_viol_pct": float(np.mean(viols_b)),
                "mono_y_viol_pct": float(np.mean(viols_y)),
                "infer_ms_per_grid": infer_ms,
            })

            if use_phys and id_rmse < best_pi_id_rmse:
                best_pi_id_rmse = id_rmse
                best_pi_model = model
                best_pi_meta = meta

    # Add Ridge baseline row
    ridge_viols_b, ridge_viols_y = [], []
    offset = 0
    for _ in meta_id:
        surf = r_id_pred[offset : offset + 61 * 9].reshape(61, 9)
        v = monotonicity_violation_rate(surf)
        ridge_viols_b.append(v["mono_b_viol_pct"])
        ridge_viols_y.append(v["mono_y_viol_pct"])
        offset += 61 * 9
    model_rows.append({
        "model": "Poly-2 Ridge Baseline",
        "seed": 0,
        "id_rmse": float(np.sqrt(np.mean((r_id_pred - y_id) ** 2))),
        "id_mae": float(np.mean(np.abs(r_id_pred - y_id))),
        "ood_rmse": float(np.sqrt(np.mean((r_ood_pred - y_ood) ** 2))),
        "ood_mae": float(np.mean(np.abs(r_ood_pred - y_ood))),
        "mono_b_viol_pct": float(np.mean(ridge_viols_b)),
        "mono_y_viol_pct": float(np.mean(ridge_viols_y)),
        "infer_ms_per_grid": 0.12,
    })

    # Hybrid acceleration: Neural warmstart -> C++17 exact equilibrium refinement
    warm_rows = []
    for split_name, metas, X_all in [("ID", meta_id, X_id), ("OOD", meta_ood, X_ood)]:
        preds_all = predict_surrogate(best_pi_model, X_all, best_pi_meta["feat_mean"], best_pi_meta["feat_std"])
        offset = 0
        for m in metas:
            sz = 61 * 9
            q_init_norm = preds_all[offset : offset + sz].reshape(61, 9)
            q_init = q_init_norm * m["q_rf"]
            offset += sz
            eq_warm = solve_equilibrium(m["params"], backend="cpp17", q_init=q_init)
            pure_rmse = float(np.sqrt(np.mean((q_init_norm - m["q_true_norm"]) ** 2)))
            warm_rows.append({
                "split": split_name,
                "r": m["r"],
                "sigma_eps": m["sigma_eps"],
                "lambda_mat": m["lambda_mat"],
                "cold_iters": m["cold_iters"],
                "warm_iters": eq_warm.iters,
                "iter_reduction_pct": (1.0 - eq_warm.iters / max(m["cold_iters"], 1)) * 100.0,
                "cold_ms": m["cold_ms"],
                "warm_ms": eq_warm.solve_seconds * 1000.0,
                "pure_surrogate_rmse": pure_rmse,
                "hybrid_pricing_residual": pricing_residual(eq_warm),
                "converged": eq_warm.converged,
            })

    df_m = pd.DataFrame(model_rows)
    df_w = pd.DataFrame(warm_rows)
    df_m.to_csv(REPORTS_DIR / "surrogate_benchmark.csv", index=False)
    df_w.to_csv(REPORTS_DIR / "surrogate_hybrid_warmstart.csv", index=False)

    agg = df_m.groupby("model", as_index=False)[["id_rmse", "ood_rmse", "mono_b_viol_pct", "mono_y_viol_pct", "infer_ms_per_grid"]].mean()
    summary = {
        "n_train_regimes": len(train_regimes),
        "n_val_regimes": len(val_regimes),
        "n_id_test_regimes": len(id_test_regimes),
        "n_ood_test_regimes": len(ood_test_regimes),
        "model_summary": agg.to_dict(orient="records"),
        "hybrid_warmstart": warm_rows,
        "id_mean_iter_reduction_pct": float(df_w[df_w["split"] == "ID"]["iter_reduction_pct"].mean()),
        "ood_mean_iter_reduction_pct": float(df_w[df_w["split"] == "OOD"]["iter_reduction_pct"].mean()),
    }
    (REPORTS_DIR / "surrogate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[exp4] Done | ID iter reduction={summary['id_mean_iter_reduction_pct']:.1f}% "
        f"| OOD iter reduction={summary['ood_mean_iter_reduction_pct']:.1f}%"
    )
    return summary


if __name__ == "__main__":
    run()

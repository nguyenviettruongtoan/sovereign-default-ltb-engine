"""Zero-leakage and inductive-bias tests for the PyTorch bond-price operator surrogate."""

from __future__ import annotations

import numpy as np
import pytest

from sovereign_debt.neural_surrogate import (
    TORCH_AVAILABLE,
    fit_ridge_poly_baseline,
    monotonicity_violation_rate,
    predict_ridge_poly,
    predict_surrogate,
    standardize_features,
    train_bond_price_surrogate,
)


def test_standardizer_fits_only_on_train() -> None:
    X_tr = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    X_ood = np.array([[100.0, -50.0]], dtype=np.float64)
    mean, std, (tr_s, ood_s) = standardize_features(X_tr, X_tr, X_ood)
    assert np.allclose(mean, [1.0, 2.0])
    assert np.allclose(std, [1.0, 1.0])
    assert np.allclose(tr_s.mean(axis=0), [0.0, 0.0])
    assert np.allclose(ood_s, [[99.0, -52.0]])


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
def test_surrogate_bounds_and_monotonicity() -> None:
    # Synthetic monotone surface q(b', y, r, sigma, lambda) in (0, 1)
    rng = np.random.default_rng(12)
    b = rng.uniform(-0.8, 0.0, size=600)
    y = rng.uniform(0.8, 1.2, size=600)
    r = rng.uniform(0.005, 0.02, size=600)
    sig = rng.uniform(0.015, 0.04, size=600)
    lam = rng.uniform(0.05, 0.5, size=600)
    X = np.column_stack([b, y, r, sig, lam])
    z = 3.0 * b + 4.0 * (y - 1.0) - 8.0 * sig + 2.0 * lam
    t = 1.0 / (1.0 + np.exp(-z))

    model, meta = train_bond_price_surrogate(
        X[:450], t[:450], X[450:], t[450:], epochs=25, batch_size=128, mono_weight=0.1, seed=7
    )
    preds = predict_surrogate(model, X[450:], meta["feat_mean"], meta["feat_std"])
    assert np.all((preds >= 0.0) & (preds <= 1.0))
    assert float(np.sqrt(np.mean((preds - t[450:]) ** 2))) < 0.15

    # Check monotonicity on a dense (b', y) slice
    b_g = np.linspace(-0.8, 0.0, 21)
    y_g = np.linspace(0.85, 1.15, 9)
    grid = np.array([[bv, yv, 0.01, 0.025, 0.1] for bv in b_g for yv in y_g])
    q_slice = predict_surrogate(model, grid, meta["feat_mean"], meta["feat_std"]).reshape(21, 9)
    viols = monotonicity_violation_rate(q_slice)
    assert viols["mono_b_viol_pct"] < 5.0
    assert viols["mono_y_viol_pct"] < 5.0

    # Ridge baseline sanity
    ridge = fit_ridge_poly_baseline(X[:450], t[:450])
    r_pred = predict_ridge_poly(ridge, X[450:])
    assert np.all((r_pred >= 0.0) & (r_pred <= 1.0))

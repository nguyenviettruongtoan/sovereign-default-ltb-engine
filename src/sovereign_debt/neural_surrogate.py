"""PyTorch Physics-Informed Sovereign Bond-Price Operator Surrogate.

Learns the normalized equilibrium bond-price ratio:
    q_hat(b', y; r, sigma_eps, lambda_mat) = q(b', y) / q_rf(r, lambda_mat) in [0, 1]

with economic inductive biases:
  - Sigmoid output guarantees exact economic bounds 0 < q_hat < 1 (no negative prices
    or arbitrage above risk-free price).
  - Monotonicity penalty enforces dq/db' >= 0 (higher debt -b' cannot increase price)
    and dq/dy >= 0 (higher income cannot lower price).
  - Zero-leakage parameter-regime split: train/val/OOD-test sets are strictly disjoint
    on (r, sigma_eps, lambda_mat) triples.
  - Hybrid refinement: feed neural surrogate prediction q_init into the native C++17
    solver to measure equilibrium iteration reduction vs cold start!
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class BondPriceOperatorNet(nn.Module):
        """Compact residual MLP mapping normalized state & regime params to q / q_rf."""

        def __init__(self, in_dim: int = 5, hidden_dim: int = 96, n_blocks: int = 3):
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.SiLU(),
            )
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(n_blocks)
            ])
            self.act = nn.SiLU()
            self.head = nn.Linear(hidden_dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_proj(x)
            for blk in self.blocks:
                h = self.act(h + blk(h))
            return torch.sigmoid(self.head(h)).squeeze(-1)


def standardize_features(
    X_train: np.ndarray,
    *others: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Leak-free standardization fitted strictly on X_train."""
    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), 1e-8)
    outs = [(arr - mean) / std for arr in others]
    return mean, std, outs


def train_bond_price_surrogate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 120,
    batch_size: int = 2048,
    lr: float = 2e-3,
    mono_weight: float = 0.08,
    seed: int = 42,
    use_physics: bool = True,
) -> tuple[object, dict[str, np.ndarray | float]]:
    """Train the PyTorch operator surrogate with optional monotonicity physics loss."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to train BondPriceOperatorNet.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    feat_mean, feat_std, (X_tr_s, X_va_s) = standardize_features(X_train, X_train, X_val)
    x_tr = torch.tensor(X_tr_s, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    x_va = torch.tensor(X_va_s, dtype=torch.float32)
    y_va = torch.tensor(y_val, dtype=torch.float32)

    model = BondPriceOperatorNet(in_dim=X_train.shape[1], hidden_dim=96, n_blocks=3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    n = x_tr.shape[0]
    best_val = float("inf")
    best_state = None
    tr_hist: list[float] = []
    va_hist: list[float] = []

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            opt.zero_grad()

            if use_physics and mono_weight > 0.0:
                xb.requires_grad_(True)
                pred = model(xb)
                mse = loss_fn(pred, yb)
                grads = torch.autograd.grad(pred.sum(), xb, create_graph=True)[0]
                # Feature 0 is b' (ascending <= 0), Feature 1 is y (ascending > 0).
                # Economic monotonicity: dq/db' >= 0 and dq/dy >= 0.
                mono_b = torch.relu(-grads[:, 0]).mean()
                mono_y = torch.relu(-grads[:, 1]).mean()
                loss = mse + mono_weight * (mono_b + mono_y)
            else:
                pred = model(xb)
                loss = loss_fn(pred, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.detach().item())
            n_batches += 1

        sched.step()
        model.eval()
        with torch.no_grad():
            va_pred = model(x_va)
            va_mse = float(loss_fn(va_pred, y_va).item())
        tr_hist.append(ep_loss / max(n_batches, 1))
        va_hist.append(va_mse)
        if va_mse < best_val:
            best_val = va_mse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, {
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "best_val_mse": best_val,
        "train_loss_final": tr_hist[-1],
        "val_rmse": float(np.sqrt(best_val)),
    }


def predict_surrogate(model: object, X: np.ndarray, feat_mean: np.ndarray, feat_std: np.ndarray) -> np.ndarray:
    """Predict normalized q / q_rf on arbitrary feature array."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required.")
    x_s = (X - feat_mean) / feat_std
    with torch.no_grad():
        preds = model(torch.tensor(x_s, dtype=torch.float32)).numpy()
    return np.clip(preds.astype(np.float64), 0.0, 1.0)


def fit_ridge_poly_baseline(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 1e-2) -> dict[str, np.ndarray]:
    """Closed-form quadratic polynomial Ridge baseline fitted strictly on X_train."""
    mean, std, (X_s,) = standardize_features(X_train, X_train)
    Phi = _poly2_features(X_s)
    eye = np.eye(Phi.shape[1], dtype=np.float64)
    eye[0, 0] = 0.0
    w = np.linalg.solve(Phi.T @ Phi + alpha * eye, Phi.T @ y_train)
    return {"mean": mean, "std": std, "w": w}


def predict_ridge_poly(state: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    X_s = (X - state["mean"]) / state["std"]
    Phi = _poly2_features(X_s)
    return np.clip(Phi @ state["w"], 0.0, 1.0)


def _poly2_features(X_s: np.ndarray) -> np.ndarray:
    n, d = X_s.shape
    cols = [np.ones((n, 1), dtype=np.float64), X_s]
    for i in range(d):
        for j in range(i, d):
            cols.append((X_s[:, i] * X_s[:, j])[:, None])
    return np.hstack(cols)


def monotonicity_violation_rate(q_grid: np.ndarray) -> dict[str, float]:
    """Measure fraction of grid steps violating dq/db' >= 0 or dq/dy >= 0."""
    db_diff = np.diff(q_grid, axis=0)  # ascending b' -> should be >= 0
    dy_diff = np.diff(q_grid, axis=1)  # ascending y  -> should be >= 0
    return {
        "mono_b_viol_pct": float(np.mean(db_diff < -1e-6) * 100.0),
        "mono_y_viol_pct": float(np.mean(dy_diff < -1e-6) * 100.0),
    }

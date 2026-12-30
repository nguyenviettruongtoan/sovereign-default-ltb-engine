"""Statistical inference utilities: bootstrap 95% CIs, Wilcoxon, Cohen's d."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def mean_ci_bootstrap(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Nonparametric bootstrap 95% confidence interval for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.shape[0]
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci_lo": mean, "ci_hi": mean, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    ci_lo = float(np.quantile(boot_means, alpha / 2.0))
    ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": mean, "std": std, "ci_lo": ci_lo, "ci_hi": ci_hi, "n": int(n)}


def paired_comparison(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI on (b - a), Wilcoxon signed-rank p-value, and Cohen's d_z."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_b - arr_a
    diff = diff[np.isfinite(diff)]
    ci = mean_ci_bootstrap(diff, n_boot=n_boot, seed=seed)
    sd = float(diff.std(ddof=1)) if diff.shape[0] > 1 else 0.0
    cohen_d = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    if diff.shape[0] >= 5 and np.any(np.abs(diff) > 1e-14):
        try:
            pval = float(wilcoxon(diff).pvalue)
        except ValueError:
            pval = 1.0
    else:
        pval = 1.0
    return {
        "diff_mean": ci["mean"],
        "diff_ci_lo": ci["ci_lo"],
        "diff_ci_hi": ci["ci_hi"],
        "cohen_dz": cohen_d,
        "wilcoxon_p": pval,
    }

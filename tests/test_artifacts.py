"""Verify generated CSV/JSON reports, PNG figures, and Plotly dashboard size/content."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
DASH = ROOT / "dashboard" / "index.html"


def test_required_csv_and_json_artifacts_exist_and_clean() -> None:
    csv_files = [
        "maturity_dilution.csv",
        "cpp_benchmark.csv",
        "fiscal_regimes.csv",
        "fiscal_stat_tests.csv",
        "pareto_fiscal_grid.csv",
        "stress_test_matrix.csv",
        "smm_recovery_trials.csv",
        "surrogate_benchmark.csv",
        "surrogate_hybrid_warmstart.csv",
    ]
    for name in csv_files:
        p = REPORTS / name
        assert p.exists(), f"Missing {p}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty {p}"
        num_cols = df.select_dtypes(include="number")
        assert not num_cols.isna().any().any(), f"NaN values in {p}"

    json_files = [
        "equilibrium_summary.json",
        "fiscal_stress_summary.json",
        "smm_summary.json",
        "surrogate_summary.json",
    ]
    for name in json_files:
        p = REPORTS / name
        assert p.exists(), f"Missing {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0


def test_figures_and_dashboard_limits() -> None:
    figs = [
        "fig1_equilibrium_laffer_dilution.png",
        "fig2_fiscal_pareto_and_stress.png",
        "fig3_smm_recovery_identification.png",
        "fig4_cpp_scaling_and_surrogate.png",
    ]
    for f in figs:
        p = FIGS / f
        assert p.exists(), f"Missing figure {p}"
        assert p.stat().st_size > 20_000, f"Figure too small: {p}"

    assert DASH.exists(), "Missing dashboard/index.html"
    sz = DASH.stat().st_size
    assert 5_000 < sz < 300_000, f"Dashboard size out of range: {sz} bytes"
    html = DASH.read_text(encoding="utf-8")
    assert "cdn.plot.ly" in html
    assert "Plotly.newPlot" in html

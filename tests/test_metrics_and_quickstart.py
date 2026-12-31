"""Unit tests for evaluation metrics, statistical consistency, and Quick Start smoke test."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from akf.evaluation.metrics import (
    chi2_consistency_bounds,
    compute_ale,
    compute_armse,
    compute_nees,
    compute_nis,
    compute_rmse_component,
    compute_rmse_euclidean,
    innovation_acf,
    summarize_seeds,
)


def test_rmse_euclidean_vs_component_sqrt_n_identity() -> None:
    rng = np.random.default_rng(0)
    x_true = rng.normal(size=(10, 25, 3))
    x_est = x_true + rng.normal(scale=0.5, size=(10, 25, 3))
    r_eucl = compute_rmse_euclidean(x_est, x_true)
    r_comp = compute_rmse_component(x_est, x_true)
    np.testing.assert_allclose(r_eucl, math.sqrt(3.0) * r_comp, rtol=1e-12)
    assert math.isclose(compute_armse(r_eucl), math.sqrt(3.0) * compute_armse(r_comp), rel_tol=1e-12)


def test_ale_exact_order_of_magnitude() -> None:
    Q_true = np.eye(3)
    Q_est = np.broadcast_to(np.eye(3) * 10.0, (4, 10, 3, 3)).copy()
    ale = compute_ale(Q_est, Q_true)
    np.testing.assert_allclose(ale, np.ones(10), atol=1e-12)


def test_nees_nis_and_chi2_bounds() -> None:
    rng = np.random.default_rng(42)
    M, T, d = 50, 40, 3
    errors = rng.normal(size=(M, T, d))
    covs = np.broadcast_to(np.eye(d), (M, T, d, d)).copy()
    nees = compute_nees(errors, covs)
    nis = compute_nis(errors, covs)
    np.testing.assert_allclose(nees, nis)
    mean_nees = nees.mean(axis=0)
    lo, hi = chi2_consistency_bounds(dim=d, n_runs=M, confidence=0.95)
    assert 0.0 < lo < d < hi
    in_bounds_ratio = float(np.mean((mean_nees >= lo) & (mean_nees <= hi)))
    assert in_bounds_ratio > 0.75


def test_innovation_acf_and_summarize_seeds() -> None:
    rng = np.random.default_rng(1)
    white = rng.normal(size=500)
    lags, acf = innovation_acf(white, max_lag=10)
    assert lags[0] == 0 and math.isclose(acf[0], 1.0)
    assert np.max(np.abs(acf[1:])) < 0.2

    summary = summarize_seeds([1.0, 1.1, 0.9, 1.05, 0.95])
    assert summary["n"] == 5
    assert math.isclose(summary["mean"], 1.0, abs_tol=1e-12)
    assert summary["ci95_low"] < summary["mean"] < summary["ci95_high"]


def test_quickstart_example_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "quickstart_lorenz.py"
    out_png = tmp_path / "quickstart.png"
    proc = subprocess.run(
        [sys.executable, str(script), "--num-traj", "6", "--seq-len", "40", "--save-plot", str(out_png)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Neural-MLE AKF (M4 online)" in proc.stdout
    assert out_png.exists() and out_png.stat().st_size > 1000

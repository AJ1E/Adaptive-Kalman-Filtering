"""Unit tests for evaluation metrics, statistical consistency, and Quick Start smoke test."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from akf.evaluation.metrics import (
    chi2_consistency_bounds,
    clopper_pearson_ci,
    compute_ale,
    compute_armse,
    compute_convergence_step,
    compute_nees,
    compute_nis,
    compute_rmse_component,
    compute_rmse_euclidean,
    holm_bonferroni_adjust,
    innovation_acf,
    paired_bootstrap_bca_ci,
    paired_comparison_stats,
    summarize_seeds,
)
from akf.utils.io import build_reproducibility_manifest, save_json, sha256_file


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


@pytest.mark.parametrize("use_config", [False, True])
def test_quickstart_example_smoke(tmp_path: Path, use_config: bool) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "quickstart_lorenz.py"
    out_png = tmp_path / "quickstart.png"
    args = [sys.executable, str(script)]
    if use_config:
        config = tmp_path / "quickstart.yaml"
        config.write_text(
            "system: {num_traj: 9, seq_len: 11, seed: 51, q2: 0.95}\n"
            "online_m4: {window_size: 4}\n"
            f"save_plot: '{tmp_path.as_posix()}/ignored.png'\n",
            encoding="utf-8",
        )
        args.extend(["--config", str(config), "--seed", "42"])
    proc = subprocess.run(
        [*args, "--num-traj", "6", "--seq-len", "40", "--save-plot", str(out_png)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    q2 = 0.95 if use_config else 1.0
    assert f"N=6, T=40, q^2={q2}, r^2=1.0, seed=42" in proc.stdout
    assert "Neural-MLE AKF (M4 online)" in proc.stdout
    assert out_png.exists() and out_png.stat().st_size > 1000

    labels = ("Oracle IEKF", "Mismatched EKF", "Neural-MLE AKF (M4 online)")
    rows: dict[str, list[float]] = {}
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        for label in labels:
            if stripped.startswith(label):
                rows[label] = [float(tok) for tok in stripped.split()[-3:]]
    for label in labels:
        assert label in rows, f"Missing {label!r} row in:\n{proc.stdout}"
        assert len(rows[label]) == 3
        assert all(math.isfinite(v) for v in rows[label])
    neural_armse = rows["Neural-MLE AKF (M4 online)"][0]
    mismatched_armse = rows["Mismatched EKF"][0]
    assert neural_armse < mismatched_armse



def test_paired_bootstrap_bca_ci_and_fallbacks() -> None:
    diffs = np.array([0.12, 0.18, 0.25, 0.31, 0.09, 0.22, 0.27, 0.15])
    lo, hi = paired_bootstrap_bca_ci(diffs, n_resamples=4000, confidence=0.95, seed=7)
    mean = float(np.mean(diffs))
    assert 0.0 < lo < mean < hi < 1.0
    assert (lo, hi) == paired_bootstrap_bca_ci(diffs, n_resamples=4000, confidence=0.95, seed=7)

    flat = np.full(6, 0.5)
    lo_flat, hi_flat = paired_bootstrap_bca_ci(flat, n_resamples=2000, seed=1)
    assert lo_flat == 0.5 and hi_flat == 0.5

    lo_small, hi_small = paired_bootstrap_bca_ci([0.1, 0.3], n_resamples=2000, seed=1)
    assert lo_small <= 0.2 <= hi_small

    lo_empty, hi_empty = paired_bootstrap_bca_ci([])
    assert math.isnan(lo_empty) and math.isnan(hi_empty)
    with pytest.raises(ValueError):
        paired_bootstrap_bca_ci(diffs, confidence=1.0)
    with pytest.raises(ValueError):
        paired_bootstrap_bca_ci(diffs, n_resamples=0)


def test_paired_comparison_stats_missing_pairs_and_degenerate() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, np.nan])
    b = np.array([1.5, 2.2, 2.8, 4.1, 5.3, 2.0])
    stats = paired_comparison_stats(a, b, practical_margin_pct=10.0, n_resamples=3000, seed=3)
    assert stats["n_total"] == 6
    assert stats["n_valid_pairs"] == 5
    assert stats["n_discordant_failures"] == 1
    assert math.isclose(stats["mean_diff"], -0.18, abs_tol=1e-12)
    assert stats["t_ci_low"] < stats["mean_diff"] < stats["t_ci_high"]
    assert stats["bca_ci_low"] <= stats["mean_diff"] <= stats["bca_ci_high"]
    assert 0.0 < stats["wilcoxon_pvalue"] <= 1.0
    assert stats["cohens_dz"] < 0.0
    assert stats["within_practical_margin"] is True
    tight = paired_comparison_stats(a, b, practical_margin_pct=2.0, n_resamples=3000, seed=3)
    assert tight["within_practical_margin"] is False

    same = paired_comparison_stats([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_resamples=1000, seed=1)
    assert same["mean_diff"] == 0.0
    assert same["t_stat"] == 0.0 and same["t_pvalue"] == 1.0
    assert same["wilcoxon_pvalue"] == 1.0
    assert same["cohens_dz"] == 0.0
    assert same["bca_ci_low"] == 0.0 and same["bca_ci_high"] == 0.0

    empty = paired_comparison_stats([np.nan, np.nan], [1.0, 2.0], n_resamples=500)
    assert empty["n_valid_pairs"] == 0
    assert empty["n_discordant_failures"] == 2
    assert math.isnan(empty["mean_diff"])
    assert empty["within_practical_margin"] is False
    with pytest.raises(ValueError):
        paired_comparison_stats([1.0, 2.0], [1.0])


def test_holm_bonferroni_adjust_step_down() -> None:
    adjusted = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02], atol=1e-15)
    assert holm_bonferroni_adjust([]) == []
    np.testing.assert_allclose(holm_bonferroni_adjust([0.6, 0.7, 0.9]), [1.0, 1.0, 1.0], atol=1e-15)
    with_nan = holm_bonferroni_adjust([0.01, float("nan"), 0.04])
    assert math.isnan(with_nan[1])
    np.testing.assert_allclose([with_nan[0], with_nan[2]], [0.03, 0.08], atol=1e-15)


def test_clopper_pearson_ci_exact_boundaries() -> None:
    lo, hi = clopper_pearson_ci(0, 10)
    assert lo == 0.0
    assert math.isclose(hi, 1.0 - 0.025 ** (1.0 / 10.0), rel_tol=1e-12)
    lo, hi = clopper_pearson_ci(10, 10)
    assert hi == 1.0
    assert math.isclose(lo, 0.025 ** (1.0 / 10.0), rel_tol=1e-12)
    lo, hi = clopper_pearson_ci(5, 10)
    assert math.isclose(lo, 0.18708602844739855, rel_tol=1e-10)
    assert math.isclose(hi, 0.8129139715526015, rel_tol=1e-10)
    lo90, hi90 = clopper_pearson_ci(3, 7, confidence=0.90)
    lo95, hi95 = clopper_pearson_ci(3, 7, confidence=0.95)
    assert lo95 < lo90 < hi90 < hi95
    with pytest.raises(ValueError):
        clopper_pearson_ci(11, 10)
    with pytest.raises(ValueError):
        clopper_pearson_ci(-1, 10)
    with pytest.raises(ValueError):
        clopper_pearson_ci(0, 0)


def test_compute_convergence_step_sustained_transient_and_late_violation() -> None:
    res = compute_convergence_step(np.full(150, 0.05), threshold=0.10, sustain_steps=100)
    assert res["converged"] is True
    assert res["convergence_step"] == 100
    assert res["confirmation_step"] == 100 and res["step"] == 100
    assert res["late_violations"] == 0
    assert res["final_window_sustained"] is True

    transient = np.concatenate([np.full(50, 0.05), np.full(150, 0.5)])
    res = compute_convergence_step(transient, threshold=0.10, sustain_steps=100)
    assert res["converged"] is False
    assert res["convergence_step"] is None
    assert res["late_violations"] == 150
    assert res["final_window_sustained"] is False

    late = np.full(150, 0.05)
    late[110] = 0.5
    res = compute_convergence_step(late, threshold=0.10, sustain_steps=100)
    assert res["converged"] is True
    assert res["convergence_step"] == 100
    assert res["late_violations"] == 1
    assert res["final_window_sustained"] is False

    q = np.full(150, 0.05)
    r = np.full(150, 0.05)
    r[30] = 0.5
    res = compute_convergence_step(q, r, threshold=0.10, sustain_steps=100)
    assert res["convergence_step"] == 131

    q_nan = np.full(120, 0.05)
    q_nan[0] = np.nan
    res = compute_convergence_step(q_nan, threshold=0.10, sustain_steps=100)
    assert res["convergence_step"] == 101
    with pytest.raises(ValueError):
        compute_convergence_step(q, sustain_steps=0)
    with pytest.raises(ValueError):
        compute_convergence_step(q, r[:-1])


def test_save_json_atomic_write(tmp_path: Path) -> None:
    out_path = tmp_path / "nested" / "result.json"
    written = save_json({"b": 1, "a": [1.0, float("nan")]}, out_path)
    assert written == out_path
    assert out_path.exists()
    assert not out_path.with_name(out_path.name + ".tmp").exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["b"] == 1 and math.isnan(loaded["a"][1])

    save_json({"x": 2}, out_path, allow_nan=False)
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"x": 2}
    with pytest.raises(ValueError):
        save_json({"x": float("nan")}, out_path, allow_nan=False)
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"x": 2}
    assert not out_path.with_name(out_path.name + ".tmp").exists()


def test_save_json_sanitizes_nonfinite_values(tmp_path: Path) -> None:
    data = {"values": [float("nan"), {"bounds": (math.inf, -math.inf)}, 1.25, "NaN"]}
    path = save_json(data, tmp_path / "strict.json", allow_nan=False, sanitize_nonfinite=True)
    payload = path.read_text(encoding="utf-8")
    assert payload.count("null") == 3
    assert json.loads(payload, parse_constant=pytest.fail) == {
        "values": [None, {"bounds": [None, None]}, 1.25, "NaN"]
    }
    assert math.isnan(data["values"][0])


def test_save_json_sanitizes_numpy_scalars(tmp_path: Path) -> None:
    data = {"values": [np.float32(np.nan), np.float64(np.inf), (np.float16(-np.inf), np.float32(1.5))]}
    path = save_json(data, tmp_path / "numpy.json", allow_nan=False, sanitize_nonfinite=True)
    assert json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail) == {
        "values": [None, None, [None, 1.5]]
    }


def test_build_reproducibility_manifest_structure(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "src" / "akf").mkdir(parents=True)
    (repo_root / "configs" / "demo.yaml").write_text("seed: 42\n", encoding="utf-8")
    (repo_root / "src" / "akf" / "__init__.py").write_text(
        '__version__ = "9.9.9"\n', encoding="utf-8"
    )
    metrics_dir = repo_root / "results" / "metrics"
    figures_dir = repo_root / "assets" / "figures"
    metrics_dir.mkdir(parents=True)
    figures_dir.mkdir(parents=True)
    (metrics_dir / "summary.csv").write_text("method,value\nekf,1.0\n", encoding="utf-8")
    (metrics_dir / "ignored.txt").write_text("skip", encoding="utf-8")
    (figures_dir / "fig.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    (metrics_dir / "reproducibility_manifest.json").write_text("{}", encoding="utf-8")
    manifest = build_reproducibility_manifest(repo_root, metrics_dir, figures_dir)
    assert manifest["schema_version"] == "1.0"
    assert manifest["package_version"] == "9.9.9"
    for key in (
        "generated_utc",
        "git_commit",
        "git_commit_short",
        "git_branch",
        "git_dirty",
        "runtime",
        "metrics_sha256",
        "configs_sha256",
        "figures_sha256",
    ):
        assert key in manifest
    assert manifest["metrics_sha256"] == {
        "results/metrics/summary.csv": sha256_file(metrics_dir / "summary.csv")
    }
    assert manifest["configs_sha256"] == {
        "configs/demo.yaml": sha256_file(repo_root / "configs" / "demo.yaml")
    }
    assert manifest["figures_sha256"] == {
        "assets/figures/fig.png": sha256_file(figures_dir / "fig.png")
    }
    assert isinstance(manifest["runtime"], dict)
    assert "python_version" in manifest["runtime"] and "torch_version" in manifest["runtime"]


def test_manifest_verifier_detects_changes(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_reproducibility.py"
    metrics = tmp_path / "results" / "metrics"
    figures = tmp_path / "assets" / "figures"
    configs = tmp_path / "configs"
    files = [metrics / "data.json", configs / "settings.yaml", figures / "chart.svg"]
    for path in files:
        path.parent.mkdir(parents=True)
        path.write_text("{}", encoding="utf-8")
    manifest = build_reproducibility_manifest(tmp_path, metrics, figures)
    save_json(manifest, metrics / "reproducibility_manifest.json", allow_nan=False)
    cmd = [sys.executable, str(script), "--repo-root", str(tmp_path), "--check-manifest"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    for path in files:
        path.write_text("changed", encoding="utf-8")
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 1
    for path in files:
        assert f"SHA-256 mismatch for {path.relative_to(tmp_path).as_posix()}" in result.stderr
    result = subprocess.run([*cmd, "--allow-dirty-manifest"], check=True, capture_output=True, text=True)
    assert result.stdout.count("WARNING") == len(files)


def _run_verifier(root: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_reproducibility.py"
    return subprocess.run(
        [sys.executable, str(script), "--repo-root", str(root), *flags],
        capture_output=True, text=True, timeout=120,
    )


def test_level4_tuned_baselines_fallback(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    metrics = tmp_path / "results/metrics"
    metrics.mkdir(parents=True)
    shutil.copyfile(root / "results/metrics/gins_baseline_tuning.csv", metrics / "gins_baseline_tuning.csv")
    shutil.copyfile(root / "configs/navigation/tuned_baselines.yaml", metrics / "tuned_baselines.yaml")
    proc = _run_verifier(tmp_path, "--check-metrics")
    assert proc.returncode == 0, proc.stderr
    assert "verified selected winners" in proc.stdout
    # A present but invalid frozen config must take precedence over the fallback.
    frozen = tmp_path / "configs/navigation/tuned_baselines.yaml"
    frozen.parent.mkdir(parents=True)
    frozen.write_text("{}", encoding="utf-8")
    proc = _run_verifier(tmp_path, "--check-metrics")
    assert proc.returncode == 1 and "missing baselines" in proc.stderr


def test_write_manifest_cli(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "configs/navigation/tuned_baselines.yaml",
        "results/metrics/gins_baseline_tuning.csv",
        "assets/figures/fig1_architecture.svg",
    ):
        (tmp_path / rel).parent.mkdir(parents=True)
        shutil.copyfile(root / rel, tmp_path / rel)
    path = tmp_path / "results/metrics/reproducibility_manifest.json"
    path.write_bytes(b"{}")
    proc = _run_verifier(tmp_path, "--write-manifest", "--check-manifest")
    assert proc.returncode == 0, proc.stderr
    assert "verified 3 manifest SHA-256 digests" in proc.stdout
    payload = path.read_bytes()
    assert b"\n" in payload and b"\r" not in payload
    manifest = json.loads(payload, parse_constant=pytest.fail)
    assert list(manifest["metrics_sha256"]) == ["results/metrics/gins_baseline_tuning.csv"]


def test_verify_position_traces_and_optional_diagnostics(tmp_path: Path) -> None:
    metrics = tmp_path / "results/metrics"
    metrics.mkdir(parents=True)
    header = "method,pos_n,pos_e,pos_d,pos_3d,vel_n,vel_e,vel_d,roll,pitch,yaw"
    row = "KF(Ref),0,0,0,5,0,0,0,0,0,0"
    (metrics / "gins_synthetic_summary.csv").write_text(
        f"{header},nan_detected,skipped_updates\n{row},False,0\n", encoding="utf-8"
    )
    (metrics / "gins_i2nav_summary.csv").write_text(
        f"dataset,quality_max_m,{header}\nD1,5,{row}\nD3,5,{row}\n", encoding="utf-8"
    )
    synthetic = metrics / "gins_synthetic_traces.npz"
    d3 = metrics / "gins_i2nav_d3_traces.npz"
    np.savez(synthetic, kf_ref_pos_err=[1.0, 7.0])
    np.savez(d3, kf_ref_pos_err=[5.0])
    proc = _run_verifier(tmp_path, "--check-metrics")
    assert proc.returncode == 0, proc.stderr

    np.savez(synthetic, kf_ref_pos_err=[5.002])
    np.savez(d3, other_pos_err=[5.0])
    proc = _run_verifier(tmp_path, "--check-metrics")
    assert proc.returncode == 1
    assert "trace RMSE=5.002" in proc.stderr
    assert "missing trace key 'kf_ref_pos_err'" in proc.stderr


def test_verify_reproducibility_script_passes() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "verify_reproducibility.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--repo-root", str(repo_root)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[PASS] metrics" in proc.stdout
    assert "[PASS] links" in proc.stdout
    assert "[PASS] figures" in proc.stdout
    assert "All selected reproducibility checks passed." in proc.stdout

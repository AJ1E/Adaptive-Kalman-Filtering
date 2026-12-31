#!/usr/bin/env python3
"""Offline reproducibility contract validator for the public artifact repository.

Checks (offline, using SciPy for confidence intervals and PyYAML for tuning results):
- Every CSV under ``results/metrics/`` is non-empty, has expected columns, and parses cleanly.
- ``lorenz_unit_noise_summary.csv`` (and ``lorenz_unit_noise_30seed_summary.csv`` when present)
  are recomputed from their raw per-seed CSV and agree within ``1e-6``.
- Initialization, noise grid and architecture summaries agree with raw results.
- Navigation position RMSE agrees with NPZ traces and tuning winners match frozen settings.
- Metric JSON is strict RFC 8259 and manifest SHA-256 digests match the files on disk.
- Relative Markdown/HTML links and image links in ``README.md``, ``README_CN.md`` and
  ``docs/*.md`` resolve to existing files.
- Expected figure files under ``assets/figures/`` exist, are non-empty, and have valid headers.

Usage:
    python scripts/verify_reproducibility.py --repo-root .
    python scripts/verify_reproducibility.py --write-manifest --check-manifest
    python scripts/verify_reproducibility.py --check-metrics --check-links --check-figures
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote

import numpy as np
import yaml

TOLERANCE = 1e-6
MANIFEST = Path("results/metrics/reproducibility_manifest.json")

EXPECTED_FIGURES = (
    "fig1_architecture",
    "fig2_hero_overview",
    "fig3_lorenz_states_and_error",
    "fig4_nees_nis_consistency",
    "fig5_noise_grid_heatmaps",
    "fig6_m1_m4_and_training",
    "fig7_architecture_and_efficiency",
    "fig8_gnss_ins_navigation",
    "fig9_init_robustness",
    "fig10_multiseed_and_gate",
)
FIGURE_FORMATS = ("png", "svg", "pdf")

_UNIT_NOISE_SUMMARY_COLUMNS = [
    "regime",
    "method",
    "n_seeds",
    "failed_seeds",
    "armse_eucl_mean",
    "armse_eucl_std",
    "armse_eucl_ci95_low",
    "armse_eucl_ci95_high",
    "armse_comp_mean",
    "median_rmse_mean",
    "final_ale_q_mean",
    "final_ale_r_mean",
    "mean_elapsed_sec",
]

# Required column subsets (and non-numeric text columns) for known metric CSVs.
METRICS_SCHEMAS: dict[str, dict[str, object]] = {
    "gins_baseline_tuning.csv": {
        "required": [
            "baseline", "candidate_id", "selected", "status", "error", "q_mult", "rho", "tau",
            "r0", "n_iter", "interval", "ecdm_schedule", "forgetting", "window", "pos_3d",
            "outage_pos_3d", "recovery_pos_3d", "peak_pos_3d", "outage_peak_pos_3d",
            "gnss_accepted", "gnss_rejected", "elapsed_sec",
        ],
        "text": {"baseline", "candidate_id", "status", "error", "ecdm_schedule"},
    },
    "gins_d3_gate_ablation.csv": {
        "boolean": {"nan_detected"},
        "counts": {"skipped_updates"},
        "required": [
            "dataset", "method", "quality_max_m", "pos_n", "pos_e", "pos_d", "pos_3d",
            "vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw", "outage_pos_3d",
            "recovery_pos_3d", "peak_pos_3d", "gnss_accepted", "gnss_rejected", "elapsed_sec",
        ],
        "text": {"dataset", "method"},
    },
    "gins_i2nav_summary.csv": {
        "boolean": {"nan_detected"},
        "counts": {"skipped_updates"},
        "required": [
            "dataset", "method", "quality_max_m", "pos_n", "pos_e", "pos_d", "pos_3d",
            "vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw",
        ],
        "text": {"dataset", "method"},
    },
    "gins_synthetic_summary.csv": {
        "boolean": {"nan_detected"},
        "counts": {"skipped_updates"},
        "required": [
            "method", "pos_n", "pos_e", "pos_d", "pos_3d",
            "vel_n", "vel_e", "vel_d", "roll", "pitch", "yaw",
        ],
        "text": {"method"},
    },
    "lorenz_arch_ablation.csv": {
        "required": [
            "variant", "architecture", "num_params", "n_ok", "n_failed",
            "armse_mean", "armse_std", "armse_ci95_low", "armse_ci95_high", "mean_elapsed_sec",
        ],
        "text": {"variant", "architecture"},
    },
    "lorenz_arch_ablation_raw.csv": {
        "required": [
            "architecture", "hidden_dims", "variant", "num_params", "seed",
            "armse_euclidean", "elapsed_sec", "failed",
        ],
        "text": {"architecture", "hidden_dims", "variant"},
    },
    "lorenz_compute_benchmark.csv": {
        "required": ["backend", "workers", "n_tasks", "wall_time_sec", "tasks_per_sec"],
        "text": {"backend"},
    },
    "lorenz_init_robustness_raw.csv": {
        "required": [
            "alpha", "beta", "method", "seed", "failed", "error_type", "elapsed_sec",
            "armse_euclidean", "last200_armse", "ratio_to_oracle", "final_ale_q", "final_ale_r",
            "last200_ale_q", "last200_ale_r", "converged", "convergence_step", "late_violations",
            "final_window_sustained", "r_only_converged", "config_id",
        ],
        "text": {"method", "error_type", "config_id"},
        "boolean": {"converged", "final_window_sustained", "r_only_converged"},
    },
    "lorenz_init_robustness_summary.csv": {
        "required": [
            "alpha", "beta", "method", "n_seeds", "failed_seeds", "converged_seeds",
            "armse_mean", "armse_std", "ratio_mean", "ratio_median", "final_ale_q_mean",
            "final_ale_r_mean", "median_conv_step", "fail_ci95_low", "fail_ci95_high",
        ],
        "text": {"method"},
    },
    "lorenz_propagator_controls_30seed.csv": {
        "required": ["seed", "ukf_taylor5", "ekf_full_jacobian"],
        "text": set(),
    },
    "lorenz_noise_grid_5x5.csv": {
        "required": [
            "method", "r2", "q2", "n_ok", "n_failed", "armse_mean", "armse_std",
            "ale_q_mean", "ale_r_mean",
        ],
        "text": {"method"},
    },
    "lorenz_noise_grid_raw.csv": {
        "required": [
            "r2", "q2", "seed", "method", "armse_euclidean",
            "final_ale_q", "final_ale_r", "failed",
        ],
        "text": {"method"},
    },
    "lorenz_offline_training_curves.csv": {
        "required": ["mode", "epoch", "train_nll", "val_nll"],
        "text": {"mode"},
    },
    "lorenz_unit_noise_30seed_raw.csv": {
        "required": [
            "regime", "method", "seed", "armse_euclidean", "armse_component",
            "median_rmse_euclidean", "final_ale_q", "final_ale_r", "elapsed_sec",
            "failed", "data_seed", "actor_seed", "n_streams", "best_val_epoch",
        ],
        "text": {"regime", "method"},
    },
    "lorenz_unit_noise_paired_stats.csv": {
        "required": [
            "family", "method_a", "method_b", "n_total", "n_valid_pairs",
            "n_discordant_failures", "mean_a", "mean_b", "mean_diff", "std_diff",
            "median_diff", "pct_diff", "pct_diff_per_seed_mean", "t_stat", "t_pvalue",
            "t_ci_low", "t_ci_high", "bca_ci_low", "bca_ci_high", "wilcoxon_stat",
            "wilcoxon_pvalue", "cohens_dz", "practical_margin_pct", "within_practical_margin",
            "t_pvalue_holm", "wilcoxon_pvalue_holm",
        ],
        "text": {"family", "method_a", "method_b"},
        "boolean": {"within_practical_margin"},
    },
    "lorenz_unit_noise_raw.csv": {
        "required": [
            "regime", "method", "seed", "armse_euclidean", "armse_component",
            "median_rmse_euclidean", "final_ale_q", "final_ale_r",
            "elapsed_sec", "failed", "best_val_epoch",
        ],
        "text": {"regime", "method"},
    },
    "lorenz_unit_noise_summary.csv": {
        "required": list(_UNIT_NOISE_SUMMARY_COLUMNS),
        "text": {"regime", "method"},
    },
    "lorenz_unit_noise_30seed_summary.csv": {
        "required": [*_UNIT_NOISE_SUMMARY_COLUMNS, "n_valid"],
        "text": {"regime", "method"},
    },
}

# Explicit mapping of unit-noise summary column -> aggregation rule.
_UNIT_NOISE_EXPLICIT: dict[str, tuple[str, str]] = {
    "armse_eucl_mean": ("mean", "armse_euclidean"),
    "armse_eucl_std": ("std", "armse_euclidean"),
    "armse_comp_mean": ("mean", "armse_component"),
    "median_rmse_mean": ("mean", "median_rmse_euclidean"),
    "final_ale_q_mean": ("mean", "final_ale_q"),
    "final_ale_r_mean": ("mean", "final_ale_r"),
    "mean_elapsed_sec": ("mean", "elapsed_sec"),
}
_CI_COLUMN_RE = re.compile(r"^armse_eucl_ci(\d+)?_(low|high)$")


def _t_critical(probability: float, df: int) -> float:
    from scipy.stats import t as student_t

    return float(student_t.ppf(probability, df=df))


def _read_csv_rows(path: Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Read a CSV into (header, [(line_number, row), ...]) ignoring blank rows."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        raw_rows = list(reader)
    non_empty: list[tuple[int, list[str]]] = []
    for idx, row in enumerate(raw_rows, start=1):
        if any(cell.strip() for cell in row):
            non_empty.append((idx, row))
    if not non_empty:
        return [], []
    header = [cell.strip() for cell in non_empty[0][1]]
    return header, non_empty[1:]


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token}")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def validate_metrics(repo_root: Path) -> tuple[list[str], list[str]]:
    """Validate metric CSVs, JSON, summaries and frozen tuning choices."""
    problems: list[str] = []
    notes: list[str] = []
    metrics_dir = repo_root / "results" / "metrics"
    if not metrics_dir.is_dir():
        return [f"metrics directory missing: {metrics_dir}"], notes
    json_files = sorted(metrics_dir.rglob("*.json"))
    for path in json_files:
        try:
            _read_json(path)
        except (OSError, ValueError) as exc:
            problems.append(f"metrics/{path.name}: invalid RFC 8259 JSON ({exc})")
    if not problems:
        notes.append(f"validated {len(json_files)} strict JSON files")
    csv_files = sorted(metrics_dir.glob("*.csv"))
    if not csv_files:
        return [f"no CSV files found under {metrics_dir}"], notes

    for path in csv_files:
        prefix = f"metrics/{path.name}"
        if path.stat().st_size == 0:
            problems.append(f"{prefix}: file is empty (0 bytes)")
            continue
        try:
            header, rows = _read_csv_rows(path)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            problems.append(f"{prefix}: failed to parse CSV ({exc})")
            continue
        if not header:
            problems.append(f"{prefix}: missing header row")
            continue
        if len(set(header)) != len(header):
            problems.append(f"{prefix}: duplicate column names in header")
        if not rows:
            problems.append(f"{prefix}: header present but no data rows")
            continue
        schema = METRICS_SCHEMAS.get(path.name, {})
        required = list(schema.get("required", []))
        text_columns = set(schema.get("text", set()))  # type: ignore[arg-type]
        boolean_columns = schema.get("boolean", set())
        count_columns = schema.get("counts", set())
        missing = [col for col in required if col not in header]
        if missing:
            problems.append(f"{prefix}: missing expected columns: {', '.join(missing)}")
        width = len(header)
        for line_no, row in rows:
            if len(row) != width:
                problems.append(
                    f"{prefix}: line {line_no}: expected {width} columns, got {len(row)}"
                )
                continue
            if not required:
                continue
            for col_idx, col_name in enumerate(header):
                if col_name in text_columns:
                    continue
                cell = row[col_idx].strip()
                if cell == "":
                    continue
                if col_name in count_columns:
                    if not cell.isdecimal():
                        problems.append(f"{prefix}: line {line_no}: invalid count {col_name}={cell!r}")
                    continue
                if col_name in boolean_columns:
                    if cell.lower() not in {"true", "false", "0", "1"}:
                        problems.append(f"{prefix}: line {line_no}: invalid boolean {col_name}={cell!r}")
                    continue
                try:
                    float(cell)
                except ValueError:
                    problems.append(
                        f"{prefix}: line {line_no}: column '{col_name}' is not numeric: {cell!r}"
                    )
    if not any(p.startswith("metrics/") for p in problems):
        notes.append(f"validated {len(csv_files)} metric CSV files (non-empty, schema, numeric parse)")

    for stem, suffix in (
        ("lorenz_unit_noise", "_summary"),
        ("lorenz_unit_noise_30seed", "_summary"),
        ("lorenz_init_robustness", "_summary"),
        ("lorenz_noise_grid", "_5x5"),
        ("lorenz_arch_ablation", ""),
    ):
        summary_path = metrics_dir / f"{stem}{suffix}.csv"
        raw_path = metrics_dir / f"{stem}_raw.csv"
        if not summary_path.exists() and not raw_path.exists():
            continue
        summary_problems, n_groups = _verify_summary(raw_path, summary_path)
        problems.extend(summary_problems)
        if not summary_problems:
            notes.append(
                f"recomputed metrics/{summary_path.name} from {raw_path.name}: "
                f"{n_groups} groups agree within {TOLERANCE:g}"
            )

    for stem, dataset in (("gins_synthetic", None), ("gins_i2nav", "D3")):
        summary_path = metrics_dir / f"{stem}_summary.csv"
        if not summary_path.exists():
            continue
        trace_stem = f"{stem}_{dataset.lower()}" if dataset else stem
        trace_path = metrics_dir / f"{trace_stem}_traces.npz"
        trace_problems, count = _verify_position_traces(summary_path, trace_path, dataset)
        problems.extend(trace_problems)
        if count and not trace_problems:
            notes.append(f"verified {count} position RMSE values against {trace_path.name}")

    tuning = metrics_dir / "gins_baseline_tuning.csv"
    frozen = repo_root / "configs/navigation/tuned_baselines.yaml"
    if not frozen.exists():
        frozen = metrics_dir / "tuned_baselines.yaml"
    if tuning.exists() or frozen.exists():
        tuning_problems = _verify_tuning(tuning, frozen)
        problems.extend(tuning_problems)
        if not tuning_problems:
            notes.append(f"verified selected winners in {tuning.name} against {frozen.name}")

    return problems, notes


def _verify_position_traces(
    summary_path: Path, trace_path: Path, dataset: str | None
) -> tuple[list[str], int]:
    """Recompute 3D RMSE from the per-sample position error norms."""
    problems = []
    try:
        header, rows = _read_csv_rows(summary_path)
    except (OSError, UnicodeError, csv.Error) as exc:
        return [f"metrics/{summary_path.name}: cannot read summary ({exc})"], 0
    records = [dict(zip(header, row)) for _, row in rows]
    if dataset:
        records = [r for r in records if r.get("dataset") == dataset]
    if not records:
        return [], 0

    prefix = f"metrics/{trace_path.name}"
    try:
        with np.load(trace_path, allow_pickle=False) as traces:
            for record in records:
                method = record.get("method", "")
                key = re.sub(r"[^a-z0-9]+", "_", method.lower()).strip("_") + "_pos_err"
                if key not in traces.files:
                    problems.append(f"{prefix}: missing trace key {key!r} for {method}")
                    continue
                errors = traces[key]
                if errors.ndim != 1 or not errors.size or errors.dtype.kind not in "fiu":
                    problems.append(f"{prefix}: invalid position error vector for {key}")
                    continue
                expected = _parse_cell_float(record.get("pos_3d", ""))
                actual = float(np.sqrt(np.mean(np.square(errors, dtype=np.float64))))
                if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-3):
                    problems.append(
                        f"{prefix}: {method} pos_3d={expected!r} in {summary_path.name}, "
                        f"trace RMSE={actual!r} (tol=0.001)"
                    )
    except (OSError, EOFError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        problems.append(f"{prefix}: cannot read position traces ({exc})")
    return problems, len(records)


def _is_failed(value: str) -> bool:
    text = value.strip().lower()
    if text in ("", "0", "0.0", "false", "no"):
        return False
    try:
        return float(text) != 0.0
    except ValueError:
        return text in ("true", "yes", "fail", "failed")


def _parse_cell_float(value: str) -> float:
    text = value.strip()
    if text == "":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _group_stats(rows: list[dict[str, str]]) -> dict[str, Callable[[], float]]:
    """Return lazy aggregation callables for a unit-noise raw group."""
    failed_flags = [_is_failed(row.get("failed", "")) for row in rows]
    valid_rows = [row for row, flag in zip(rows, failed_flags) if not flag]

    def values(column: str) -> list[float]:
        out: list[float] = []
        for row in valid_rows:
            v = _parse_cell_float(row.get(column, ""))
            if math.isfinite(v):
                out.append(v)
        return out

    def mean_of(column: str) -> float:
        vals = values(column)
        return float(sum(vals) / len(vals)) if vals else float("nan")

    def std_of(column: str) -> float:
        vals = values(column)
        n = len(vals)
        if n < 2:
            return float("nan")
        m = sum(vals) / n
        return float(math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1)))

    stats: dict[str, Callable[[], float]] = {
        "n_seeds": lambda: float(len(rows)),
        "n_valid": lambda: float(len(valid_rows)),
        "failed_seeds": lambda: float(sum(1 for flag in failed_flags if flag)),
    }
    for summary_col, (kind, raw_col) in _UNIT_NOISE_EXPLICIT.items():
        if kind == "mean":
            stats[summary_col] = (lambda c=raw_col: mean_of(c))
        elif kind == "std":
            stats[summary_col] = (lambda c=raw_col: std_of(c))
    return stats


def _column_expected(column: str, rows: list[dict[str, str]], stats_cache: dict[str, Any]) -> float | None:
    if column in stats_cache:
        return stats_cache[column]()
    match = _CI_COLUMN_RE.match(column)
    if not match:
        return None
    digits, suffix = match.group(1), match.group(2)
    confidence = 0.95 if digits is None else (int(digits) / 100.0 if int(digits) > 1 else float(digits))
    idx = 0 if suffix == "low" else 1
    return _ci_from_rows(rows, "armse_euclidean", confidence, idx)


def _ci_from_rows(
    rows: list[dict[str, str]], column: str, confidence: float, idx: int
) -> float:
    valid_rows = [row for row in rows if not _is_failed(row.get("failed", ""))]
    vals = []
    for row in valid_rows:
        v = _parse_cell_float(row.get(column, ""))
        if math.isfinite(v):
            vals.append(v)
    n = len(vals)
    if n < 2:
        return float("nan")
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1))
    half = _t_critical(0.5 + confidence / 2.0, n - 1) * sd / math.sqrt(n)
    return m - half if idx == 0 else m + half


def _values_close(expected: float, actual: float) -> bool:
    if math.isnan(expected) and math.isnan(actual):
        return True
    if math.isnan(expected) or math.isnan(actual):
        return False
    if math.isinf(expected) or math.isinf(actual):
        return expected == actual
    return abs(expected - actual) <= TOLERANCE


def _init_stats(rows: list[dict[str, str]]) -> dict[str, float]:
    """Recompute counts, sample statistics and exact binomial failure intervals."""
    from scipy.stats import binomtest

    def values(column: str) -> list[float]:
        parsed = (_parse_cell_float(row.get(column, "")) for row in rows)
        return [v for v in parsed if math.isfinite(v)]

    n = len(rows)
    failed = sum(_is_failed(row.get("failed", "")) for row in rows)
    interval = binomtest(failed, n).proportion_ci(confidence_level=0.95, method="exact")
    armse = values("armse_euclidean")
    ratios = values("ratio_to_oracle")
    steps = values("convergence_step")
    return {
        "n_seeds": n,
        "failed_seeds": failed,
        "converged_seeds": sum(row.get("converged", "").lower() in ("true", "1") for row in rows),
        "armse_mean": statistics.fmean(armse) if armse else math.nan,
        "armse_std": statistics.stdev(armse) if len(armse) > 1 else math.nan,
        "ratio_mean": statistics.fmean(ratios) if ratios else math.nan,
        "ratio_median": statistics.median(ratios) if ratios else math.nan,
        "final_ale_q_mean": statistics.fmean(values("final_ale_q") or [math.nan]),
        "final_ale_r_mean": statistics.fmean(values("final_ale_r") or [math.nan]),
        "median_conv_step": statistics.median(steps) if steps else math.nan,
        "fail_ci95_low": interval.low,
        "fail_ci95_high": interval.high,
    }


def _sweep_stats(rows: list[dict[str, str]], *, architecture: bool) -> dict[str, float]:
    """Match finite score aggregation and count failures separately in both sweeps."""
    def values(column: str) -> list[float]:
        parsed = (_parse_cell_float(row.get(column, "")) for row in rows)
        return [v for v in parsed if math.isfinite(v)]

    scores = values("armse_euclidean")
    n = len(scores)
    mean = statistics.fmean(scores) if n else math.nan
    std = statistics.stdev(scores) if n > 1 else math.nan
    estimates = {
        "n_ok": n,
        "n_failed": sum(_is_failed(row.get("failed", "")) for row in rows),
        "armse_mean": mean,
        "armse_std": std,
    }
    if architecture:
        half = _t_critical(0.975, n - 1) * std / math.sqrt(n) if n > 1 else math.nan
        estimates.update(
            armse_ci95_low=mean - half,
            armse_ci95_high=mean + half,
            # Failed runs still contribute their elapsed time.
            mean_elapsed_sec=statistics.fmean(values("elapsed_sec") or [math.nan]),
        )
    else:
        estimates.update(
            ale_q_mean=statistics.fmean(values("final_ale_q") or [math.nan]),
            ale_r_mean=statistics.fmean(values("final_ale_r") or [math.nan]),
        )
    return estimates


def _verify_summary(raw_path: Path, summary_path: Path) -> tuple[list[str], int]:
    problems: list[str] = []
    prefix = f"metrics/{summary_path.name}"
    try:
        raw_header, raw_rows = _read_csv_rows(raw_path)
        summary_header, summary_rows = _read_csv_rows(summary_path)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return [f"{prefix}: failed to read raw/summary CSV ({exc})"], 0
    if not raw_rows:
        return [f"{prefix}: raw file {raw_path.name} has no data rows"], 0
    if not summary_rows:
        return [f"{prefix}: summary file has no data rows"], 0
    robustness = summary_path.name == "lorenz_init_robustness_summary.csv"
    architecture = summary_path.name == "lorenz_arch_ablation.csv"
    grid = summary_path.name == "lorenz_noise_grid_5x5.csv"
    if robustness:
        keys = ("alpha", "beta", "method")
    elif architecture:
        keys = ("variant", "architecture", "num_params")
    elif grid:
        keys = ("method", "r2", "q2")
    else:
        keys = ("regime", "method")
    if not set(keys).issubset(raw_header) or not set(keys).issubset(summary_header):
        return [f"{prefix}: missing grouping columns {keys} in raw or summary"], 0

    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for _line_no, row in raw_rows:
        rec = dict(zip(raw_header, row))
        key = tuple(rec.get(k, "") for k in keys)
        groups.setdefault(key, []).append(rec)

    seen: set[tuple[str, ...]] = set()
    for line_no, row in summary_rows:
        rec = dict(zip(summary_header, row))
        key = tuple(rec.get(k, "") for k in keys)
        if key in seen:
            problems.append(f"{prefix}: duplicate summary row for group {key}")
            continue
        seen.add(key)
        if key not in groups:
            problems.append(f"{prefix}: summary group {key} not present in {raw_path.name}")
            continue
        rows = groups[key]
        if robustness:
            estimates = _init_stats(rows)
        elif architecture or grid:
            estimates = _sweep_stats(rows, architecture=architecture)
        else:
            stats = _group_stats(rows)
            estimates = {col: _column_expected(col, rows, stats) for col in summary_header}
        for col, expected in estimates.items():
            if expected is None:
                continue
            actual = _parse_cell_float(rec.get(col, ""))
            if not _values_close(expected, actual):
                problems.append(
                    f"{prefix}: line {line_no} group {key} column '{col}': "
                    f"summary={actual!r} recomputed={expected!r} (tol={TOLERANCE:g})"
                )
    missing_groups = [key for key in groups if key not in seen]
    if missing_groups:
        problems.append(
            f"{prefix}: missing summary rows for raw groups: {', '.join(str(k) for k in missing_groups)}"
        )
    return problems, len(seen)


def _verify_tuning(csv_path: Path, yaml_path: Path) -> list[str]:
    """Check the selected candidate, parameters and scores against the frozen YAML."""
    prefix = f"metrics/{csv_path.name}"
    try:
        config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        header, rows = _read_csv_rows(csv_path)
    except (OSError, UnicodeError, yaml.YAMLError, csv.Error) as exc:
        return [f"{prefix}: cannot load tuning artifacts ({exc})"]
    if not isinstance(config, dict) or not isinstance(config.get("baselines"), dict):
        return [f"{prefix}: missing baselines in {yaml_path.name}"]
    baselines = config["baselines"]
    scores = config.get("selection_metrics")
    if not isinstance(scores, dict) or scores.keys() != baselines.keys():
        return [f"{prefix}: selection_metrics and baselines disagree in {yaml_path.name}"]

    groups: dict[str, list[dict[str, str]]] = {}
    for _, row in rows:
        record = dict(zip(header, row))
        groups.setdefault(record.get("baseline", ""), []).append(record)
    problems = []
    if groups.keys() != baselines.keys():
        problems.append(f"{prefix}: baseline names disagree with {yaml_path.name}")

    def rank(row: dict[str, str]) -> tuple[float, float]:
        pos = _parse_cell_float(row.get("pos_3d", ""))
        outage = _parse_cell_float(row.get("outage_pos_3d", ""))
        if row.get("status") != "ok" or not math.isfinite(pos):
            return math.inf, math.inf
        return pos, outage if math.isfinite(outage) else math.inf

    parameter_columns = {
        "q_mult", "rho", "tau", "r0", "n_iter", "interval", "ecdm_schedule", "forgetting", "window"
    }
    for name, candidates in groups.items():
        selected = [row for row in candidates if row.get("selected") == "1"]
        if len(selected) != 1 or any(row.get("selected") not in ("0", "1") for row in candidates):
            problems.append(f"{prefix}: expected one selected winner for {name}")
            continue
        winner = selected[0]
        if not math.isfinite(rank(winner)[0]) or rank(winner) != min(map(rank, candidates)):
            problems.append(f"{prefix}: {name} winner does not minimize pos_3d with outage tie-break")
        params, metrics = baselines.get(name), scores.get(name)
        if not isinstance(params, dict) or not isinstance(metrics, dict):
            problems.append(f"{prefix}: missing frozen parameters or scores for {name}")
            continue
        populated = {key for key in parameter_columns if winner.get(key)}
        if params.keys() - {"candidate_id"} != populated:
            problems.append(f"{prefix}: {name} parameter names disagree with {yaml_path.name}")
        for fields in (params, metrics):
            if not fields.get("candidate_id") or fields["candidate_id"] != winner.get("candidate_id"):
                problems.append(f"{prefix}: {name} candidate_id disagrees with {yaml_path.name}")
            for key, expected in fields.items():
                if key == "candidate_id":
                    continue
                actual = str(len(candidates)) if key == "n_candidates" else winner.get(key, "")
                if isinstance(expected, (int, float)):
                    matches = _values_close(expected, _parse_cell_float(actual))
                else:
                    matches = actual == expected
                if not matches:
                    problems.append(f"{prefix}: {name} {key}={actual!r}, expected {expected!r}")
    return problems


_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HTML_LINK_RE = re.compile(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", flags=re.IGNORECASE)
_EXTERNAL_PREFIXES = (
    "http://", "https://", "mailto:", "tel:", "data:", "javascript:", "ftp://", "//",
)


def _extract_link_targets(line: str) -> list[str]:
    cleaned = _INLINE_CODE_RE.sub("", line)
    targets = [m.group(1) for m in _MD_LINK_RE.finditer(cleaned)]
    targets.extend(m.group(1) for m in _HTML_LINK_RE.finditer(cleaned))
    return targets


def _normalize_target(raw_target: str) -> str | None:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        parts = target.split()
        target = parts[0] if parts else ""
    if not target:
        return None
    if target.startswith("#"):
        return None
    if target.lower().startswith(_EXTERNAL_PREFIXES):
        return None
    target = target.split("#", 1)[0].split("?", 1)[0]
    target = unquote(target).strip()
    return target or None


def validate_links(repo_root: Path) -> tuple[list[str], list[str]]:
    """Verify relative Markdown and HTML links in READMEs and docs resolve on disk."""
    problems: list[str] = []
    notes: list[str] = []
    markdown_files: list[Path] = []
    for name in ("README.md", "README_CN.md"):
        p = repo_root / name
        if p.is_file():
            markdown_files.append(p)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        markdown_files.extend(sorted(docs_dir.glob("*.md")))
    if not markdown_files:
        return [f"no Markdown documentation found under {repo_root}"], notes

    n_links = 0
    for md_path in markdown_files:
        try:
            lines = md_path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            problems.append(f"links: failed to read {md_path}: {exc}")
            continue
        in_fence = False
        for line_no, line in enumerate(lines, start=1):
            if _FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for raw_target in _extract_link_targets(line):
                target = _normalize_target(raw_target)
                if target is None:
                    continue
                n_links += 1
                if target.startswith("/"):
                    resolved = repo_root / target.lstrip("/")
                else:
                    resolved = md_path.parent / target
                if not resolved.exists():
                    rel_md = md_path.relative_to(repo_root).as_posix()
                    problems.append(
                        f"links: {rel_md}:{line_no}: broken link target {raw_target!r} "
                        f"(resolved: {resolved})"
                    )
    if not problems:
        notes.append(f"checked {n_links} relative links across {len(markdown_files)} Markdown files")
    return problems, notes


def _is_valid_figure(path: Path) -> bool:
    try:
        size = path.stat().st_size
        if size <= 0:
            return False
        with path.open("rb") as f:
            head = f.read(8192)
    except OSError:
        return False
    suffix = path.suffix.lower()
    if suffix == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix == ".pdf":
        return head.startswith(b"%PDF-")
    if suffix == ".svg":
        text = head.decode("utf-8", errors="ignore").lower()
        return "<svg" in text
    return False


def validate_figures(repo_root: Path) -> tuple[list[str], list[str]]:
    """Verify expected figures exist, are non-empty, and have valid PNG/SVG/PDF headers."""
    problems: list[str] = []
    notes: list[str] = []
    figures_dir = repo_root / "assets" / "figures"
    checked = 0
    for stem in EXPECTED_FIGURES:
        for ext in FIGURE_FORMATS:
            path = figures_dir / f"{stem}.{ext}"
            rel = f"assets/figures/{stem}.{ext}"
            if not path.is_file():
                problems.append(f"figures: missing expected figure {rel}")
                continue
            checked += 1
            if path.stat().st_size == 0:
                problems.append(f"figures: empty figure file {rel}")
            elif not _is_valid_figure(path):
                problems.append(f"figures: invalid or corrupt {ext.upper()} header in {rel}")
    if not problems:
        notes.append(f"verified {checked} figures (PNG/SVG/PDF non-empty and valid headers)")
    return problems, notes


def validate_manifest(repo_root: Path, allow_dirty: bool = False) -> tuple[list[str], list[str]]:
    """Check each recorded digest against the raw bytes of its repository file."""
    try:
        manifest = _read_json(repo_root / MANIFEST)
    except (OSError, ValueError) as exc:
        return [f"manifest: cannot read {MANIFEST} ({exc})"], []
    if not isinstance(manifest, dict):
        return ["manifest: expected a JSON object"], []

    problems: list[str] = []
    notes: list[str] = []
    checked = 0
    for section in ("metrics_sha256", "configs_sha256", "figures_sha256"):
        entries = manifest.get(section)
        if not isinstance(entries, dict) or not entries:
            problems.append(f"manifest: missing or empty {section}")
            continue
        for name, expected in entries.items():
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                problems.append(f"manifest: invalid SHA-256 for {name}")
                continue
            try:
                path = (repo_root / name).resolve()
                if Path(name).anchor or not path.is_relative_to(repo_root):
                    problems.append(f"manifest: invalid repository path {name!r}")
                    continue
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
            except (OSError, ValueError, RuntimeError) as exc:
                problems.append(f"manifest: cannot read {name} ({exc})")
                continue
            if digest.hexdigest() != expected.lower():
                message = f"manifest: SHA-256 mismatch for {name}"
                if allow_dirty:
                    notes.append(f"WARNING: {message} (--allow-dirty-manifest)")
                else:
                    problems.append(message)
            else:
                checked += 1
    notes.append(f"verified {checked} manifest SHA-256 digests")
    return problems, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline reproducibility contract validator (no network access)."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root directory.")
    parser.add_argument(
        "--check-figures", action="store_true", help="Verify expected figure files exist and are valid."
    )
    parser.add_argument(
        "--check-links", action="store_true", help="Verify relative Markdown/HTML links resolve."
    )
    parser.add_argument(
        "--check-metrics", action="store_true", help="Validate metric CSVs and recompute summaries."
    )
    parser.add_argument(
        "--check-manifest", action="store_true", help="Require the manifest and verify all SHA-256 digests."
    )
    parser.add_argument(
        "--allow-dirty-manifest", action="store_true",
        help="Warn on digest mismatches during local regeneration. Missing files still fail.",
    )
    parser.add_argument(
        "--write-manifest", action="store_true",
        help="Regenerate the strict JSON manifest before any explicitly selected checks.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    if not repo_root.is_dir():
        print(f"[FAIL] repository root not found: {repo_root}", file=sys.stderr)
        return 2

    if args.write_manifest:
        from akf.utils.io import build_reproducibility_manifest, save_json

        path = repo_root / MANIFEST
        try:
            manifest = build_reproducibility_manifest(repo_root, path.parent, repo_root / "assets/figures")
            save_json(manifest, path, allow_nan=False)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[FAIL] cannot write {MANIFEST}: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote {path}")

    any_selected = (
        args.check_figures or args.check_links or args.check_metrics or args.check_manifest or args.write_manifest
    )
    run_metrics = args.check_metrics or not any_selected
    run_links = args.check_links or not any_selected
    run_figures = args.check_figures or not any_selected
    run_manifest = args.check_manifest or (not any_selected and (repo_root / MANIFEST).exists())

    all_problems: list[str] = []
    notes: list[str] = []

    if run_metrics:
        problems, section_notes = validate_metrics(repo_root)
        all_problems.extend(problems)
        notes.extend(section_notes)
        print(f"[{'PASS' if not problems else 'FAIL'}] metrics ({len(problems)} problem(s))")
    if run_links:
        problems, section_notes = validate_links(repo_root)
        all_problems.extend(problems)
        notes.extend(section_notes)
        print(f"[{'PASS' if not problems else 'FAIL'}] links ({len(problems)} problem(s))")
    if run_figures:
        problems, section_notes = validate_figures(repo_root)
        all_problems.extend(problems)
        notes.extend(section_notes)
        print(f"[{'PASS' if not problems else 'FAIL'}] figures ({len(problems)} problem(s))")

    if run_manifest:
        problems, section_notes = validate_manifest(repo_root, args.allow_dirty_manifest)
        all_problems.extend(problems)
        notes.extend(section_notes)
        print(f"[{'PASS' if not problems else 'FAIL'}] manifest ({len(problems)} problem(s))")

    for note in notes:
        print(f"  - {note}")
    if all_problems:
        print(f"\nReproducibility verification failed with {len(all_problems)} problem(s):", file=sys.stderr)
        for problem in all_problems:
            print(f"  * {problem}", file=sys.stderr)
        return 1
    print("\nAll selected reproducibility checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

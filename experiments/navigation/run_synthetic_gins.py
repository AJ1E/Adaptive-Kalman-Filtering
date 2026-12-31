"""Experiment 2A: Zero-download synthetic 21-state GNSS/INS benchmark with 20 s GNSS outage.

Evaluates the full navigation method set on the self-contained synthetic trajectory:

* ``INS-only``, ``KF(Ref)``, ``KF(Mis-100x)`` (physical 100x Q/R miscalibration),
  ``KF(Mis-Asym)`` (100x Q, 0.01x R) and
  ``KF(Mis-I)`` (legacy isotropic ``Q = I_21`` / ``R = I_3`` strawman);
* ``Neural-AKF M4 (21d)`` and ``Neural-AKF M4 (18d)``;
* the classical segment-adaptive baselines in two variants: ``* (tuned)`` built from the
  frozen leak-free validation winners in ``configs/navigation/tuned_baselines.yaml``
  (physically block-scaled ``q0``) and ``* (legacy)`` isotropic-port parameters.

Outputs ``gins_synthetic_summary.csv`` (9-axis RMSE plus segment/counter metrics) and
``gins_synthetic_traces.npz`` under ``--out-dir`` (default ``results/metrics``).
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from akf.filters.navigation_baselines import NavPICDAKF, NavSHAKF, NavVBAKF
from akf.systems.navigation.dataset import generate_synthetic_gins_dataset
from akf.systems.navigation.gins_runner import (
    FilterAdapter,
    compute_segment_metrics,
    detect_gnss_outages,
    evaluate_navigation_errors,
    run,
)
from akf.systems.navigation.neural_gins import NeuralGINSFilter
from akf.utils.io import load_yaml

if __package__:
    from . import tune_nav_baselines as tune
else:
    import tune_nav_baselines as tune

DEFAULT_SYNTHETIC: Dict[str, Any] = {
    "duration_s": 120.0,
    "imu_hz": 50.0,
    "gnss_hz": 1.0,
    "outage_window": [50.0, 70.0],
    "gnss_pos_std_m": [0.35, 0.35, 0.55],
    "seed": 42,
}
DEFAULT_NEURAL: Dict[str, Any] = {
    "mode": "M4",
    "epochs": 1,
    "window": 10,
    "lr": 0.005,
    "hidden_dims": [32, 32],
    "parameterization": "log_diag",
    "q_mode": "driving_18d",
    "q_discretization": "endpoint",
    "joseph": True,
    "init_q_scale": None,
    "init_r_scale": 0.16,
}
DEFAULT_EVALUATION: Dict[str, Any] = {
    "output_interval": 0.5,
    "outage_min_gap_s": 5.0,
    "recovery_sec": 20.0,
}
TUNED_BASELINES = ("VBAKF", "PICDAKF", "SHAKF", "IAKF")
LEGACY_BASELINES = ("VBAKF", "PICDAKF", "SHAKF")
SUMMARY_SEGMENT_KEYS = ("outage_pos_3d", "recovery_pos_3d", "peak_pos_3d")


def _legacy_adapter(baseline: str) -> Any:
    """Return the historical isotropic-port adapter for ``baseline``."""
    if baseline == "VBAKF":
        return NavVBAKF(q0=1e-5, r0=0.25)
    if baseline == "PICDAKF":
        return NavPICDAKF(ecdm_schedule="cheng_algorithm1", init_log_q=-11.5, init_log_r=-1.5)
    if baseline == "SHAKF":
        return NavSHAKF(q0=1e-5, r0=0.25)
    raise ValueError(f"Unknown legacy baseline {baseline!r}.")


def _primary_outage(outages: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Return the longest outage window, or ``(0.0, 0.0)`` when none was detected."""
    if not outages:
        return (0.0, 0.0)
    return max(outages, key=lambda window: window[1] - window[0])


def _neural_filter(neural: Dict[str, Any], q_mode: str, output_interval: float, seed: int) -> NeuralGINSFilter:
    """Build a Neural-AKF M4 filter with the configured hyper-parameters."""
    kwargs = dict(neural)
    kwargs["q_mode"] = q_mode
    if q_mode != "driving_18d":
        # Trapezoidal discretization is only defined for the scaled driving-noise map.
        kwargs["q_discretization"] = "endpoint"
    return NeuralGINSFilter(output_interval=output_interval, seed=seed, **kwargs)


def _summary_row(name: str, result: Dict[str, Any], eval_out: Dict[str, Any], segments: Dict[str, float]) -> Dict[str, Any]:
    """Assemble one summary row (9-axis RMSE plus segment metrics and run counters)."""
    row: Dict[str, Any] = {"method": name, **eval_out["rmse"]}
    for key in SUMMARY_SEGMENT_KEYS:
        row[key] = float(segments[key])
    row["gnss_accepted"] = int(result["gnss_accepted"])
    row["gnss_rejected"] = int(result["gnss_rejected"])
    row["elapsed_sec"] = float(result["elapsed_sec"])
    row["nan_detected"] = bool(result.get("nan_detected", False))
    row["skipped_updates"] = int(result.get("skipped_updates", 0))
    if row["nan_detected"] or row["skipped_updates"]:
        warnings.warn(
            f"Synthetic {name}: non-finite neural training values, "
            f"nan_detected={row['nan_detected']}, skipped_updates={row['skipped_updates']}",
            RuntimeWarning,
            stacklevel=2,
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-contained synthetic 21-state GNSS/INS benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--config", type=Path, default=Path("configs/navigation/synthetic_demo.yaml"))
    parser.add_argument("--tuned-config", type=Path, default=Path("configs/navigation/tuned_baselines.yaml"))
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-interval", type=float, default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = load_yaml(args.config) if args.config.exists() else {}
    if not args.config.exists():
        print(f"[warn] {args.config} not found; falling back to built-in synthetic defaults.")
    synthetic = {**DEFAULT_SYNTHETIC, **(config.get("synthetic") or {})}
    neural = {**DEFAULT_NEURAL, **(config.get("neural_m4") or {})}
    evaluation = {**DEFAULT_EVALUATION, **(config.get("evaluation") or {})}
    if args.duration is not None:
        synthetic["duration_s"] = args.duration
    if args.seed is not None:
        synthetic["seed"] = args.seed
    if args.output_interval is not None:
        evaluation["output_interval"] = args.output_interval
    output_interval = float(evaluation["output_interval"])
    seed = int(synthetic["seed"])

    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=float(synthetic["duration_s"]),
        imu_hz=float(synthetic["imu_hz"]),
        gnss_hz=float(synthetic["gnss_hz"]),
        outage_window=tuple(synthetic["outage_window"]) if synthetic["outage_window"] else None,
        gnss_pos_std_m=tuple(synthetic["gnss_pos_std_m"]),
        seed=seed,
    )
    outages = detect_gnss_outages(gnss[:, 0], min_gap_s=float(evaluation["outage_min_gap_s"]))
    recovery_sec = float(evaluation["recovery_sec"])
    print(f"[synthetic] {len(outages)} detected GNSS outage window(s): {outages}")

    methods: Dict[str, Dict[str, Any]] = {}
    methods["INS-only"] = run(imu, gnss, cfg, mode="ins", output_interval=output_interval)
    methods["KF(Ref)"] = run(imu, gnss, cfg, mode="ref", output_interval=output_interval)
    methods["KF(Mis-100x)"] = run(
        imu,
        gnss,
        cfg,
        mode="ref",
        adapter=FilterAdapter(q_scale=100.0, r_scale=100.0),
        output_interval=output_interval,
    )
    methods["KF(Mis-Asym)"] = run(
        imu,
        gnss,
        cfg,
        mode="ref",
        adapter=FilterAdapter(q_scale=100.0, r_scale=0.01),
        output_interval=output_interval,
    )
    methods["KF(Mis-I)"] = run(imu, gnss, cfg, mode="mis", output_interval=output_interval)

    if args.tuned_config.exists():
        tuned = tune.load_tuned_params(args.tuned_config)
        for baseline in TUNED_BASELINES:
            methods[f"{baseline} (tuned)"] = run(
                imu,
                gnss,
                cfg,
                mode="ref",
                adapter=tune.tuned_adapter(baseline, tuned),
                segment_adaptive=True,
                output_interval=output_interval,
            )
    else:
        print(
            f"[warn] {args.tuned_config} not found; run "
            "`python experiments/navigation/tune_nav_baselines.py` to add the tuned baselines."
        )
    for baseline in LEGACY_BASELINES:
        methods[f"{baseline} (legacy)"] = run(
            imu,
            gnss,
            cfg,
            mode="ref",
            adapter=_legacy_adapter(baseline),
            segment_adaptive=True,
            output_interval=output_interval,
        )

    for label, q_mode in (("Neural-AKF M4 (21d)", "direct_21d"), ("Neural-AKF M4 (18d)", "driving_18d")):
        nf = _neural_filter(neural, q_mode, output_interval, seed)
        methods[label] = nf.fit(imu, gnss, cfg)[-1]

    rows: List[Dict[str, Any]] = []
    traces: Dict[str, np.ndarray] = {}
    for name, res in methods.items():
        ev = evaluate_navigation_errors(res, truth)
        segments = compute_segment_metrics(ev, outages, recovery_sec=recovery_sec)
        rows.append(_summary_row(name, res, ev, segments))
        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        traces[f"{key}_time"] = ev["time"]
        traces[f"{key}_pos_err"] = ev["pos_err_norm"]
        traces[f"{key}_err_ned"] = ev["err_pos_ned"]
    # Flat (start, end) pair for scripts/generate_figures.py plus the full detected list.
    start, end = _primary_outage(outages)
    traces["outage_window_sec"] = np.array([start, end], dtype=np.float64)
    traces["outage_windows_sec"] = np.asarray(outages, dtype=np.float64).reshape(-1, 2)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "gins_synthetic_summary.csv", index=False)
    np.savez_compressed(args.out_dir / "gins_synthetic_traces.npz", **traces)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

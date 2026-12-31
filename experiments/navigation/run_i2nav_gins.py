"""Experiment 2B: Real-world 21-state GNSS/INS benchmark on public i2Nav-WHU datasets (D2, D3, D4).

Datasets are NOT bundled in the repository; download them via:
    python scripts/download_i2nav_data.py --out-dir data/raw/i2nav --subset d2_d3

Every dataset runs INS-only, KF(Ref), KF(Mis-100x), KF(Mis-Asym), KF(Mis-I),
Neural-AKF M4 (21d, 21d with common initial R, and 18d), and the classical
segment-adaptive baselines with frozen tuned or historical isotropic parameters.

Outage windows are derived from the GNSS epochs themselves with ``detect_gnss_outages``
(no hardcoded dataset timestamps).  When ``--run-gate-ablation`` is active and D3 is part
of the run, the receiver uncertainty gate is additionally swept over
``quality_max_m in {None, 5.0, 2.0}`` for the gate-sensitive methods and written to
``gins_d3_gate_ablation.csv``.
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from akf.filters.navigation_baselines import NavPICDAKF, NavSHAKF, NavVBAKF
from akf.systems.navigation.causal_align import causal_coarse_align
from akf.systems.navigation.dataset import load_numeric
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

TUNED_BASELINES = ("VBAKF", "PICDAKF", "SHAKF", "IAKF")
LEGACY_BASELINES = ("VBAKF", "PICDAKF", "SHAKF")
GATE_ABLATION_VALUES: Tuple[Optional[float], ...] = (None, 5.0, 2.0)
GATE_ABLATION_METHODS = (
    "KF(Ref)",
    "Neural-AKF M4 (21d)",
    "Neural-AKF M4 (18d)",
    "VBAKF (tuned)",
    "PICDAKF (tuned)",
    "SHAKF (tuned)",
)
SUMMARY_SEGMENT_KEYS = ("outage_pos_3d", "recovery_pos_3d", "peak_pos_3d")


def _load_gnss(path: Path) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if data.shape[1] == 7:
        return data
    if data.shape[1] == 13:
        # GNSS-POSVEL.txt: [t, lat, lon, h, vN, vE, vD, std_N, std_E, std_D, ...]
        return np.column_stack([data[:, :4], data[:, 7:10]])
    if data.shape[1] >= 7:
        return data[:, :7]
    raise ValueError(f"Unsupported GNSS column count {data.shape[1]} in {path}.")


def _legacy_adapter(baseline: str) -> Any:
    """Return the historical isotropic-port adapter for ``baseline``."""
    if baseline == "VBAKF":
        return NavVBAKF(q0=1e-5, r0=0.25)
    if baseline == "PICDAKF":
        return NavPICDAKF(ecdm_schedule="cheng_algorithm1", init_log_q=-11.0, init_log_r=-1.5)
    if baseline == "SHAKF":
        return NavSHAKF(q0=1e-5, r0=0.25)
    raise ValueError(f"Unknown legacy baseline {baseline!r}.")


def _common_method(defaults: Dict[str, Any]) -> str:
    return f"Neural-AKF M4 (21d, r0={defaults['common_init_r_scale']:g})"


def _neural_filter(
    q_mode: str,
    output_interval: float,
    quality_max_m: Optional[float],
    defaults: Dict[str, Any],
    *,
    common_init: bool = False,
) -> NeuralGINSFilter:
    """Build the online Neural-AKF M4 filter used on the real datasets."""
    return NeuralGINSFilter(
        mode="M4",
        epochs=1,
        window=defaults["window"],
        lr=defaults["lr"],
        hidden_dims=defaults["hidden_dims"],
        parameterization=defaults["parameterization"],
        q_mode=q_mode,
        init_r_scale=defaults["common_init_r_scale" if common_init else "init_r_scale"],
        output_interval=output_interval,
        quality_max_m=quality_max_m,
        seed=defaults["seed"],
    )


def _run_methods(
    imu: np.ndarray,
    gnss: np.ndarray,
    ds_cfg: Dict[str, Any],
    tuned: Dict[str, Dict[str, Any]],
    output_interval: float,
    quality_max_m: Optional[float],
    methods: Sequence[str],
    neural_defaults: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Run the requested subset of methods on one dataset with a fixed gate."""
    runs: Dict[str, Dict[str, Any]] = {}
    for name in methods:
        if name == "INS-only":
            runs[name] = run(imu, gnss, ds_cfg, mode="ins", output_interval=output_interval)
        elif name == "KF(Ref)":
            runs[name] = run(
                imu, gnss, ds_cfg, mode="ref", output_interval=output_interval, quality_max_m=quality_max_m
            )
        elif name == "KF(Mis-100x)":
            runs[name] = run(
                imu,
                gnss,
                ds_cfg,
                mode="ref",
                adapter=FilterAdapter(q_scale=100.0, r_scale=100.0),
                output_interval=output_interval,
                quality_max_m=quality_max_m,
            )
        elif name == "KF(Mis-Asym)":
            runs[name] = run(
                imu,
                gnss,
                ds_cfg,
                mode="ref",
                adapter=FilterAdapter(q_scale=100.0, r_scale=0.01),
                output_interval=output_interval,
                quality_max_m=quality_max_m,
            )
        elif name == "KF(Mis-I)":
            runs[name] = run(
                imu, gnss, ds_cfg, mode="mis", output_interval=output_interval, quality_max_m=quality_max_m
            )
        elif name in ("Neural-AKF M4 (21d)", "Neural-AKF M4 (18d)", _common_method(neural_defaults)):
            neural = _neural_filter(
                "driving_18d" if name == "Neural-AKF M4 (18d)" else "direct_21d",
                output_interval,
                quality_max_m,
                neural_defaults,
                common_init=name == _common_method(neural_defaults),
            )
            runs[name] = neural.fit(imu, gnss, ds_cfg)[-1]
        elif name.endswith(" (tuned)") and name[: -len(" (tuned)")] in TUNED_BASELINES:
            runs[name] = run(
                imu,
                gnss,
                ds_cfg,
                mode="ref",
                adapter=tune.tuned_adapter(name[: -len(" (tuned)")], tuned),
                segment_adaptive=True,
                output_interval=output_interval,
                quality_max_m=quality_max_m,
            )
        elif name.endswith(" (legacy)") and name[: -len(" (legacy)")] in LEGACY_BASELINES:
            runs[name] = run(
                imu,
                gnss,
                ds_cfg,
                mode="ref",
                adapter=_legacy_adapter(name[: -len(" (legacy)")]),
                segment_adaptive=True,
                output_interval=output_interval,
                quality_max_m=quality_max_m,
            )
        else:
            raise ValueError(f"Unknown method {name!r}.")
    return runs


def _primary_outage(outages: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
    """Return the longest outage window (0, 0) if none; used for figure-compatible traces."""
    if not outages:
        return (0.0, 0.0)
    return max(outages, key=lambda window: window[1] - window[0])


def _summary_row(
    dataset: str,
    method: str,
    quality_max_m: Optional[float],
    result: Dict[str, Any],
    eval_out: Dict[str, Any],
    segments: Dict[str, float],
) -> Dict[str, Any]:
    """Assemble one summary row (9-axis RMSE plus segment metrics and run counters)."""
    row: Dict[str, Any] = {
        "dataset": dataset,
        "method": method,
        "quality_max_m": quality_max_m,
        **eval_out["rmse"],
    }
    for key in SUMMARY_SEGMENT_KEYS:
        row[key] = float(segments[key])
    row["gnss_accepted"] = int(result["gnss_accepted"])
    row["gnss_rejected"] = int(result["gnss_rejected"])
    row["elapsed_sec"] = float(result["elapsed_sec"])
    row["nan_detected"] = bool(result.get("nan_detected", False))
    row["skipped_updates"] = int(result.get("skipped_updates", 0))
    if row["nan_detected"] or row["skipped_updates"]:
        warnings.warn(
            f"{dataset} {method} (quality_max_m={quality_max_m}): non-finite neural training values, "
            f"nan_detected={row['nan_detected']}, skipped_updates={row['skipped_updates']}",
            RuntimeWarning,
            stacklevel=2,
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 21-state GNSS/INS benchmark on i2Nav-WHU datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/navigation/i2nav_datasets.yaml"))
    parser.add_argument("--tuned-config", type=Path, default=Path("configs/navigation/tuned_baselines.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/i2nav"))
    parser.add_argument("--datasets", nargs="+", default=["D2", "D3"])
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--output-interval", type=float, default=0.5)
    parser.add_argument("--outage-min-gap", type=float, default=5.0)
    parser.add_argument("--recovery-sec", type=float, default=20.0)
    parser.add_argument(
        "--run-gate-ablation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sweep the D3 receiver uncertainty gate (default: enabled when D3 is requested).",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    cfg_all = config["datasets"]
    neural_defaults = config["neural_defaults"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tuned = tune.load_tuned_params(args.tuned_config)

    all_methods = [
        "INS-only",
        "KF(Ref)",
        "KF(Mis-100x)",
        "KF(Mis-Asym)",
        "KF(Mis-I)",
        "Neural-AKF M4 (21d)",
        _common_method(neural_defaults),
        "Neural-AKF M4 (18d)",
        *[f"{baseline} (tuned)" for baseline in TUNED_BASELINES],
        *[f"{baseline} (legacy)" for baseline in LEGACY_BASELINES],
    ]
    gate_ablation = (
        args.run_gate_ablation if args.run_gate_ablation is not None else "D3" in args.datasets
    )

    rows: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    d3_traces: Dict[str, Any] = {}

    for ds_id in args.datasets:
        if ds_id not in cfg_all:
            raise ValueError(f"Unknown dataset {ds_id!r}; expected one of {list(cfg_all)}.")
        ds_cfg = dict(cfg_all[ds_id])
        imu_path = args.data_dir / ds_cfg["imu"]
        gnss_path = args.data_dir / ds_cfg["gnss"]
        truth_path = args.data_dir / ds_cfg["truth"]
        for p in (imu_path, gnss_path, truth_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing dataset file {p}. Run `python scripts/download_i2nav_data.py` first "
                    "or pass `--data-dir <path>` pointing to your local i2Nav-WHU files."
                )

        imu = load_numeric(imu_path, 7)
        gnss = _load_gnss(gnss_path)
        truth = load_numeric(truth_path, 11)

        if ds_cfg.get("causal_alignment", False):
            aligned = causal_coarse_align(imu, gnss, np.array(ds_cfg["lever_body"]))
            ds_cfg["window"] = [aligned["start_time"], ds_cfg["window"][1]]
            ds_cfg["initial_position"] = aligned["initial_position"]
            ds_cfg["initial_velocity"] = aligned["initial_velocity"]
            ds_cfg["initial_attitude"] = aligned["initial_attitude"]
            print(f"[{ds_id}] Causal zero-truth alignment at t={aligned['start_time']:.2f}s (baseline={aligned['baseline_m']:.2f}m)")

        qmax = ds_cfg.get("quality_max_m", None)
        t_start, t_end = float(ds_cfg["window"][0]), float(ds_cfg["window"][1])
        window_gnss = gnss[(gnss[:, 0] >= t_start) & (gnss[:, 0] <= t_end)]
        outages = detect_gnss_outages(window_gnss[:, 0], min_gap_s=args.outage_min_gap)
        print(
            f"[{ds_id}] Running {len(all_methods)} methods (qmax={qmax}); "
            f"{len(outages)} detected outage window(s): {outages}"
        )

        runs = _run_methods(imu, gnss, ds_cfg, tuned, args.output_interval, qmax, all_methods, neural_defaults)

        t0_d3 = float(truth[0, 1]) if ds_id == "D3" else 0.0
        for name, res in runs.items():
            ev = evaluate_navigation_errors(res, truth)
            segments = compute_segment_metrics(ev, outages, recovery_sec=args.recovery_sec)
            rows.append(_summary_row(ds_id, name, qmax, res, ev, segments))
            if ds_id == "D3":
                key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                # Store only relative elapsed seconds and scalar 3D error norm (no raw third-party coordinates)
                d3_traces[f"{key}_time"] = ev["time"] - t0_d3
                d3_traces[f"{key}_pos_err"] = ev["pos_err_norm"]

        if ds_id == "D3":
            # Keep the flat (start, end) pair consumed by scripts/generate_figures.py,
            # expressed in relative seconds so no absolute third-party time is stored.
            start, end = _primary_outage(outages)
            d3_traces["outage_window_sec"] = np.array(
                [start - t0_d3, end - t0_d3], dtype=np.float64
            )
            d3_traces["outage_windows_rel_sec"] = np.asarray(
                [[s - t0_d3, e - t0_d3] for s, e in outages], dtype=np.float64
            ).reshape(-1, 2)

        if gate_ablation and ds_id == "D3":
            for gate in GATE_ABLATION_VALUES:
                gate_runs = _run_methods(
                    imu, gnss, ds_cfg, tuned, args.output_interval, gate, GATE_ABLATION_METHODS, neural_defaults
                )
                for name, res in gate_runs.items():
                    ev = evaluate_navigation_errors(res, truth)
                    segments = compute_segment_metrics(ev, outages, recovery_sec=args.recovery_sec)
                    gate_rows.append(_summary_row(ds_id, name, gate, res, ev, segments))
                print(f"[D3] Gate ablation finished for quality_max_m={gate}.")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "gins_i2nav_summary.csv", index=False)
    if d3_traces:
        np.savez_compressed(args.out_dir / "gins_i2nav_d3_traces.npz", **d3_traces)
    if gate_rows:
        pd.DataFrame(gate_rows).to_csv(args.out_dir / "gins_d3_gate_ablation.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

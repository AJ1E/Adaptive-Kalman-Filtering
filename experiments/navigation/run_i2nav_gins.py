"""Experiment 2B: Real-world 21-state GNSS/INS benchmark on public i2Nav-WHU datasets (D2, D3, D4).

Datasets are NOT bundled in the repository; download them via:
    python scripts/download_i2nav_data.py --out-dir data/raw/i2nav --subset d2_d3
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from akf.filters.navigation_baselines import NavPICDAKF, NavVBAKF
from akf.systems.navigation.causal_align import causal_coarse_align
from akf.systems.navigation.dataset import load_numeric
from akf.systems.navigation.gins_runner import evaluate_navigation_errors, run
from akf.systems.navigation.neural_gins import NeuralGINSFilter
from akf.utils.io import load_yaml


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 21-state GNSS/INS benchmark on i2Nav-WHU datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/navigation/i2nav_datasets.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/i2nav"))
    parser.add_argument("--datasets", nargs="+", default=["D2", "D3"])
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--output-interval", type=float, default=0.5)
    args = parser.parse_args()

    cfg_all = load_yaml(args.config)["datasets"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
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
        print(f"[{ds_id}] Running KF(Ref), KF(Mis), VBAKF, PICDAKF, Neural-AKF M4 (qmax={qmax})...")

        runs = {
            "KF(Ref)": run(imu, gnss, ds_cfg, mode="ref", output_interval=args.output_interval, quality_max_m=qmax),
            "KF(Mis)": run(imu, gnss, ds_cfg, mode="mis", output_interval=args.output_interval, quality_max_m=qmax),
            "VBAKF": run(
                imu,
                gnss,
                ds_cfg,
                mode="ref",
                adapter=NavVBAKF(q0=1e-5, r0=0.25),
                segment_adaptive=True,
                output_interval=args.output_interval,
                quality_max_m=qmax,
            ),
            "PICDAKF": run(
                imu,
                gnss,
                ds_cfg,
                mode="ref",
                adapter=NavPICDAKF(ecdm_schedule="cheng_algorithm1", init_log_q=-11.0, init_log_r=-1.5),
                segment_adaptive=True,
                output_interval=args.output_interval,
                quality_max_m=qmax,
            ),
        }
        nf_18d = NeuralGINSFilter(
            mode="M4",
            epochs=1,
            window=10,
            lr=0.005,
            parameterization="log_diag",
            q_mode="driving_18d",
            init_r_scale=0.05 ** 2,
            output_interval=args.output_interval,
            quality_max_m=qmax,
            seed=42,
        )
        runs["Neural-AKF M4 (18d)"] = nf_18d.fit(imu, gnss, ds_cfg)[-1]

        nf_21d = NeuralGINSFilter(
            mode="M4",
            epochs=1,
            window=10,
            lr=0.005,
            parameterization="log_diag",
            q_mode="direct_21d",
            init_r_scale=0.05 ** 2,
            output_interval=args.output_interval,
            quality_max_m=qmax,
            seed=42,
        )
        runs["Neural-AKF M4 (21d)"] = nf_21d.fit(imu, gnss, ds_cfg)[-1]

        t0_d3 = float(truth[0, 1]) if ds_id == "D3" else 0.0
        for name, res in runs.items():
            ev = evaluate_navigation_errors(res, truth)
            rows.append({"dataset": ds_id, "method": name, "quality_max_m": qmax, **ev["rmse"]})
            if ds_id == "D3":
                key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                # Store only relative elapsed seconds and scalar 3D error norm (no raw third-party coordinates)
                d3_traces[f"{key}_time"] = ev["time"] - t0_d3
                d3_traces[f"{key}_pos_err"] = ev["pos_err_norm"]
        if ds_id == "D3":
            d3_traces["outage_window_sec"] = np.array([292875.0 - t0_d3, 292931.0 - t0_d3], dtype=np.float64)

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "gins_i2nav_summary.csv", index=False)
    if d3_traces:
        np.savez_compressed(args.out_dir / "gins_i2nav_d3_traces.npz", **d3_traces)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

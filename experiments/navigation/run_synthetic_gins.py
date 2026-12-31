"""Experiment 2A: Zero-download synthetic 21-state GNSS/INS benchmark with 20 s GNSS outage."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from akf.filters.navigation_baselines import NavPICDAKF, NavSHAKF, NavVBAKF
from akf.systems.navigation.dataset import generate_synthetic_gins_dataset
from akf.systems.navigation.gins_runner import evaluate_navigation_errors, run
from akf.systems.navigation.neural_gins import NeuralGINSFilter


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-contained synthetic 21-state GNSS/INS benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/synthetic_gins"))
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=args.duration,
        imu_hz=50.0,
        gnss_hz=1.0,
        outage_window=(50.0, 70.0),
        gnss_pos_std_m=(0.35, 0.35, 0.55),
        seed=args.seed,
    )

    methods = {}
    methods["INS-only"] = run(imu, gnss, cfg, mode="ins", output_interval=0.5)
    methods["KF(Ref)"] = run(imu, gnss, cfg, mode="ref", output_interval=0.5)
    methods["KF(Mis)"] = run(imu, gnss, cfg, mode="mis", output_interval=0.5)
    methods["VBAKF"] = run(
        imu, gnss, cfg, mode="ref", adapter=NavVBAKF(q0=1e-5, r0=0.25), segment_adaptive=True, output_interval=0.5
    )
    methods["PICDAKF"] = run(
        imu,
        gnss,
        cfg,
        mode="ref",
        adapter=NavPICDAKF(ecdm_schedule="cheng_algorithm1", init_log_q=-11.5, init_log_r=-1.5),
        segment_adaptive=True,
        output_interval=0.5,
    )
    methods["SHAKF"] = run(
        imu, gnss, cfg, mode="ref", adapter=NavSHAKF(q0=1e-5, r0=0.25), segment_adaptive=True, output_interval=0.5
    )

    nf_18d = NeuralGINSFilter(
        mode="M4",
        epochs=1,
        window=10,
        lr=0.005,
        parameterization="log_diag",
        q_mode="driving_18d",
        init_r_scale=0.16,
        output_interval=0.5,
        seed=args.seed,
    )
    methods["Neural-AKF M4 (18d)"] = nf_18d.fit(imu, gnss, cfg)[-1]

    nf_21d = NeuralGINSFilter(
        mode="M4",
        epochs=1,
        window=10,
        lr=0.005,
        parameterization="log_diag",
        q_mode="direct_21d",
        init_r_scale=0.16,
        output_interval=0.5,
        seed=args.seed,
    )
    methods["Neural-AKF M4 (21d)"] = nf_21d.fit(imu, gnss, cfg)[-1]

    rows = []
    traces = {}
    for name, res in methods.items():
        ev = evaluate_navigation_errors(res, truth)
        row = {"method": name, **ev["rmse"]}
        rows.append(row)
        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        traces[f"{key}_time"] = ev["time"]
        traces[f"{key}_pos_err"] = ev["pos_err_norm"]
        traces[f"{key}_err_ned"] = ev["err_pos_ned"]

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "gins_synthetic_summary.csv", index=False)
    np.savez_compressed(args.out_dir / "gins_synthetic_traces.npz", **traces)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

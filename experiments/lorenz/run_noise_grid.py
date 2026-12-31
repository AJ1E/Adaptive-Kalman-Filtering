"""Experiment 1B: 5x5 multi-decade noise regime grid on the 3D Lorenz Attractor.

Evaluates r^2, q^2 in {0.001, 0.01, 0.1, 1.0, 10.0} across multiple seeds for:
- Oracle IEKF & Oracle UKF
- Online M4 Canonical (Cholesky + SGD, c=0.25)
- Online M4 Stabilized (log_diag + Adam, Joseph)
- Classical baselines: VBAKF & PICDAKF
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from akf import summarize_seeds
from akf.systems.lorenz import run_oracle_iekf, run_oracle_ukf
from akf.utils.io import save_json

if __package__:
    from . import run_unit_noise as unit
else:
    import run_unit_noise as unit


def _eval_cell(task, config) -> List[Dict[str, Any]]:
    r2, q2, seed = task
    system = dict(config["system"], r2=r2, q2=q2)
    online = config["online"]
    data, dyn = unit.make_problem(system, online, seed)
    oracle_options = {"dt": system["dt"], "taylor_order": system["taylor_order"]}
    rows: List[Dict[str, Any]] = []

    # Oracle IEKF (Joseph-stabilized for ill-conditioned extreme corners) & Oracle UKF
    for name, res in [
        (
            "Oracle IEKF",
            run_oracle_iekf(
                data["z_obs"],
                data["x_true"],
                data["x0"],
                data["P0"],
                data["Q_true"],
                data["R_true"],
                joseph=True,
                symmetrize=True,
                **oracle_options,
            ),
        ),
        (
            "Oracle UKF",
            run_oracle_ukf(
                data["z_obs"],
                data["x_true"],
                data["x0"],
                data["P0"],
                data["Q_true"],
                data["R_true"],
                **oracle_options,
            ),
        ),
    ]:
        rows.append(
            {
                "r2": r2,
                "q2": q2,
                "seed": seed,
                "method": name,
                "armse_euclidean": res.armse_euclidean,
                "final_ale_q": 0.0,
                "final_ale_r": 0.0,
                "failed": int(res.nan_detected),
            }
        )

    for method in unit.M4_VARIANTS:
        row = {"r2": r2, "q2": q2, "seed": seed, "method": method}
        try:
            result = unit.run_m4(method, data, dyn, online, seed)
            metrics, _, _, _ = unit.m4_metrics(result, data)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            row.update(
                armse_euclidean=float("nan"),
                final_ale_q=float("nan"),
                final_ale_r=float("nan"),
                failed=1,
                error_type=type(exc).__name__,
            )
        else:
            row.update(
                armse_euclidean=metrics["armse_euclidean"],
                final_ale_q=metrics["final_ale_q"],
                final_ale_r=metrics["final_ale_r"],
                failed=0,
                error_type="",
            )
        rows.append(row)

    for name in ("VBAKF", "PICDAKF"):
        res = unit.run_classical(name, data, dyn)
        rows.append(
            {
                "r2": r2,
                "q2": q2,
                "seed": seed,
                "method": name,
                "armse_euclidean": res.armse_euclidean,
                "final_ale_q": float(res.ale_Q_seq[-1])
                if res.ale_Q_seq is not None
                else float("nan"),
                "final_ale_r": float(res.ale_R_seq[-1])
                if res.ale_R_seq is not None
                else float("nan"),
                "failed": int(res.nan_detected),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lorenz 5x5 multi-decade noise grid.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--num-traj", type=int)
    parser.add_argument("--num-seeds", type=int)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = unit.load_config("noise_grid_5x5.yaml", args.config, inherit_unit=True)
    if args.seq_len is not None:
        config["online"]["seq_len"] = args.seq_len
    if args.num_traj is not None:
        config["online"]["num_traj"] = args.num_traj
    system = config["system"]
    seeds = system["seeds"][: args.num_seeds]
    tasks = [(r2, q2, s) for r2 in system["r2_values"] for q2 in system["q2_values"] for s in seeds]
    n_cells = len(system["r2_values"]) * len(system["q2_values"])
    all_rows: List[Dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_eval_cell, t, config) for t in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"[GRID] Completed {done}/{len(tasks)} cell-seed tasks")

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(args.out_dir / "lorenz_noise_grid_raw.csv", index=False)

    sum_rows = []
    for (method, r2, q2), grp in raw_df.groupby(["method", "r2", "q2"], sort=True):
        s_a = summarize_seeds(grp["armse_euclidean"])
        s_q = summarize_seeds(grp["final_ale_q"].dropna())
        s_r = summarize_seeds(grp["final_ale_r"].dropna())
        sum_rows.append(
            {
                "method": method,
                "r2": r2,
                "q2": q2,
                "n_ok": s_a["n"],
                "n_failed": int(grp["failed"].sum()),
                "armse_mean": s_a["mean"],
                "armse_std": s_a["std"],
                "ale_q_mean": s_q["mean"],
                "ale_r_mean": s_r["mean"],
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(args.out_dir / "lorenz_noise_grid_5x5.csv", index=False)
    save_json(
        sum_rows, args.out_dir / "lorenz_noise_grid_5x5.json",
        allow_nan=False, sanitize_nonfinite=True,
    )

    # Compute mean ratio vs Oracle IEKF across all 25 cells
    oracle = sum_df[sum_df["method"] == "Oracle IEKF"].set_index(["r2", "q2"])["armse_mean"]
    for method in sum_df["method"].unique():
        sub = sum_df[sum_df["method"] == method].set_index(["r2", "q2"])
        ratio = (sub["armse_mean"] / oracle).dropna()
        print(
            f"{method:<22} ok_cells={(sub['n_ok'] > 0).sum()}/{n_cells} "
            f"median_ratio_to_oracle={ratio.median():.4f} mean_ratio={ratio.mean():.4f} "
            f"failed_runs={int(sub['n_failed'].sum())}"
        )


if __name__ == "__main__":
    main()

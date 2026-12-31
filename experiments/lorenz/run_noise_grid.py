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
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch

from akf import (
    CovarianceActor,
    NeuralAKFTrainer,
    TrainingConfig,
    compute_ale,
    compute_armse,
    compute_rmse_euclidean,
    summarize_seeds,
)
from akf.filters.classical_lorenz import run_cd_mle_akf, run_vbakf
from akf.systems.lorenz import (
    DEFAULT_SEEDS,
    NOISE_GRID_VALUES,
    generate_lorenz_dataset,
    make_lorenz_dynamics_fn,
    run_oracle_iekf,
    run_oracle_ukf,
)
from akf.utils.io import save_json
from akf.utils.seed import set_seed


def _eval_cell(task: Tuple[float, float, int, int, int]) -> List[Dict[str, Any]]:
    r2, q2, seed, seq_len, num_traj = task
    torch.set_num_threads(1)
    set_seed(seed)
    data = generate_lorenz_dataset(
        num_traj=num_traj, seq_len=seq_len, q2=q2, r2=r2, seed=seed, dtype=torch.float64
    )
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    rows: List[Dict[str, Any]] = []

    # Oracle IEKF (Joseph-stabilized for ill-conditioned extreme corners) & Oracle UKF
    for name, res in [
        (
            "Oracle IEKF",
            run_oracle_iekf(
                data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"],
                joseph=True, symmetrize=True,
            ),
        ),
        (
            "Oracle UKF",
            run_oracle_ukf(
                data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"]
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

    # M4 Canonical (Cholesky + SGD)
    set_seed(seed)
    actor_can = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode="M4",
        hidden_dims=(32, 32),
        parameterization="cholesky",
        init_scheme="scaled_cov",
        backbone_gain=0.01,
        head_std=1e-3,
        init_q_scale=0.25,
        init_r_scale=0.25,
        eps=0.0,
    ).double()
    try:
        tr = NeuralAKFTrainer(
            actor_can,
            TrainingConfig(
                mode="M4", epochs=1, lr=0.01, window_size=5, optimizer="sgd", loss_reduction="sum"
            ),
        ).run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn)
        if tr.online_eval is not None and not tr.nan_detected:
            re = compute_rmse_euclidean(tr.online_eval.x_post, data["x_true"])
            armse = compute_armse(re)
            aq = float(compute_ale(tr.online_eval.Q_hist, data["Q_true"])[-1])
            ar = float(compute_ale(tr.online_eval.R_hist, data["R_true"])[-1])
            failed = 0
        else:
            armse, aq, ar, failed, err_type = float("nan"), float("nan"), float("nan"), 1, "nan_detected"
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        armse, aq, ar, failed, err_type = float("nan"), float("nan"), float("nan"), 1, type(exc).__name__
    else:
        if failed == 0:
            err_type = ""
    rows.append(
        {
            "r2": r2,
            "q2": q2,
            "seed": seed,
            "method": "M4 (Cholesky+SGD)",
            "armse_euclidean": armse,
            "final_ale_q": aq,
            "final_ale_r": ar,
            "failed": failed,
            "error_type": err_type,
        }
    )

    # M4 Stabilized (LogDiag + Adam + Joseph)
    set_seed(seed)
    actor_stab = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode="M4",
        hidden_dims=(32, 32),
        parameterization="log_diag",
        init_scheme="unit_cov",
        backbone_gain=0.1,
        head_std=1e-3,
        eps=0.0,
    ).double()
    try:
        tr_s = NeuralAKFTrainer(
            actor_stab,
            TrainingConfig(
                mode="M4",
                epochs=1,
                lr=0.02,
                window_size=5,
                optimizer="adam",
                loss_reduction="sum",
                joseph=True,
                symmetrize=True,
            ),
        ).run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn)
        if tr_s.online_eval is not None and not tr_s.nan_detected:
            re_s = compute_rmse_euclidean(tr_s.online_eval.x_post, data["x_true"])
            armse_s = compute_armse(re_s)
            aq_s = float(compute_ale(tr_s.online_eval.Q_hist, data["Q_true"])[-1])
            ar_s = float(compute_ale(tr_s.online_eval.R_hist, data["R_true"])[-1])
            failed_s = 0
        else:
            armse_s, aq_s, ar_s, failed_s, err_type_s = float("nan"), float("nan"), float("nan"), 1, "nan_detected"
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        armse_s, aq_s, ar_s, failed_s, err_type_s = float("nan"), float("nan"), float("nan"), 1, type(exc).__name__
    else:
        if failed_s == 0:
            err_type_s = ""
    rows.append(
        {
            "r2": r2,
            "q2": q2,
            "seed": seed,
            "method": "M4 (LogDiag+Adam)",
            "armse_euclidean": armse_s,
            "final_ale_q": aq_s,
            "final_ale_r": ar_s,
            "failed": failed_s,
            "error_type": err_type_s,
        }
    )

    # Classical baselines: VBAKF & PICDAKF
    for name, res in [
        ("VBAKF", run_vbakf(data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"])),
        ("PICDAKF", run_cd_mle_akf("PICDAKF", data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"], window_size=5)),
    ]:
        rows.append(
            {
                "r2": r2,
                "q2": q2,
                "seed": seed,
                "method": name,
                "armse_euclidean": res.armse_euclidean,
                "final_ale_q": float(res.ale_Q_seq[-1]) if res.ale_Q_seq is not None else float("nan"),
                "final_ale_r": float(res.ale_R_seq[-1]) if res.ale_R_seq is not None else float("nan"),
                "failed": int(res.nan_detected),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lorenz 5x5 multi-decade noise grid.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--seq-len", type=int, default=1000)
    parser.add_argument("--num-traj", type=int, default=50)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(DEFAULT_SEEDS[: args.num_seeds])
    tasks = [
        (r2, q2, s, args.seq_len, args.num_traj)
        for r2 in NOISE_GRID_VALUES
        for q2 in NOISE_GRID_VALUES
        for s in seeds
    ]
    all_rows: List[Dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_eval_cell, t) for t in tasks]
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
    save_json(sum_rows, args.out_dir / "lorenz_noise_grid_5x5.json")

    # Compute mean ratio vs Oracle IEKF across all 25 cells
    oracle = sum_df[sum_df["method"] == "Oracle IEKF"].set_index(["r2", "q2"])["armse_mean"]
    for method in sum_df["method"].unique():
        sub = sum_df[sum_df["method"] == method].set_index(["r2", "q2"])
        ratio = (sub["armse_mean"] / oracle).dropna()
        print(
            f"{method:<22} ok_cells={(sub['n_ok'] > 0).sum()}/25 "
            f"median_ratio_to_oracle={ratio.median():.4f} mean_ratio={ratio.mean():.4f} "
            f"failed_runs={int(sub['n_failed'].sum())}"
        )


if __name__ == "__main__":
    main()

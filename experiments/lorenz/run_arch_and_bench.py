"""Experiment 1C: Network architecture sensitivity ablation & CPU vs GPU compute benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch

from akf import (
    CovarianceActor,
    NeuralAKFTrainer,
    TrainingConfig,
    compute_armse,
    compute_rmse_euclidean,
    summarize_seeds,
)
from akf.systems.lorenz import DEFAULT_SEEDS, generate_lorenz_dataset, make_lorenz_dynamics_fn
from akf.utils.seed import CUDATimer, set_seed

ARCHS: List[Tuple[str, Tuple[int, ...]]] = [
    ("[] (0-hidden)", ()),
    ("[16]", (16,)),
    ("[32]", (32,)),
    ("[16, 16]", (16, 16)),
    ("[32, 32]", (32, 32)),
    ("[64, 32]", (64, 32)),
    ("[64, 64]", (64, 64)),
    ("[64, 128]", (64, 128)),
]


def _run_arch_job(args_tuple: Tuple[str, Tuple[int, ...], str, int, int, int]) -> Dict[str, Any]:
    label, hidden, variant, seed, seq_len, num_traj = args_tuple
    torch.set_num_threads(1)
    set_seed(seed)
    data = generate_lorenz_dataset(
        num_traj=num_traj, seq_len=seq_len, q2=1.0, r2=1.0, seed=seed, dtype=torch.float64
    )
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    set_seed(seed)
    if variant == "cholesky_sgd":
        actor = CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode="M4",
            hidden_dims=hidden,
            parameterization="cholesky",
            init_scheme="scaled_cov",
            backbone_gain=0.01,
            head_std=1e-3,
            init_q_scale=0.25,
            init_r_scale=0.25,
            eps=0.0,
        ).double()
        cfg = TrainingConfig(
            mode="M4", epochs=1, lr=0.01, window_size=5, optimizer="sgd", loss_reduction="sum"
        )
    else:
        actor = CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode="M4",
            hidden_dims=hidden,
            parameterization="log_diag",
            init_scheme="unit_cov",
            backbone_gain=0.1,
            head_std=1e-3,
            eps=0.0,
        ).double()
        cfg = TrainingConfig(
            mode="M4",
            epochs=1,
            lr=0.02,
            window_size=5,
            optimizer="adam",
            loss_reduction="sum",
            joseph=True,
            symmetrize=True,
        )
    n_params = actor.count_parameters()
    try:
        tr = NeuralAKFTrainer(actor, cfg).run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn)
        if tr.online_eval is not None and not tr.nan_detected:
            armse = compute_armse(compute_rmse_euclidean(tr.online_eval.x_post, data["x_true"]))
            failed = 0
        else:
            armse, failed = float("nan"), 1
        elapsed = tr.elapsed_sec
    except Exception:
        armse, failed, elapsed = float("nan"), 1, 0.0
    return {
        "architecture": label,
        "hidden_dims": str(list(hidden)),
        "variant": variant,
        "num_params": n_params,
        "seed": seed,
        "armse_euclidean": armse,
        "elapsed_sec": elapsed,
        "failed": failed,
    }


def _bench_single_cpu_task(seed: int) -> float:
    torch.set_num_threads(1)
    set_seed(seed)
    data = generate_lorenz_dataset(num_traj=100, seq_len=500, q2=1.0, r2=1.0, seed=seed, dtype=torch.float64)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    actor = CovarianceActor(obs_dim=3, state_dim=3, mode="M4", hidden_dims=(32, 32), parameterization="cholesky").double()
    tr = NeuralAKFTrainer(
        actor, TrainingConfig(mode="M4", epochs=1, lr=0.01, window_size=5, optimizer="sgd")
    ).run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn)
    return tr.elapsed_sec


def run_compute_benchmark(n_tasks: int = 12) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # CPU multi-process scaling (1, 4, 8, 12 workers)
    for workers in (1, 4, 8, 12):
        seeds = [100 + i for i in range(n_tasks)]
        with CUDATimer(None) as t_wall:
            if workers == 1:
                for s in seeds:
                    _bench_single_cpu_task(s)
            else:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(_bench_single_cpu_task, seeds))
        rows.append(
            {
                "backend": f"CPU ({workers}w)",
                "workers": workers,
                "n_tasks": n_tasks,
                "wall_time_sec": t_wall.elapsed_sec,
                "tasks_per_sec": n_tasks / max(t_wall.elapsed_sec, 1e-9),
            }
        )

    # Optional CUDA comparison (small-matrix 3x3 sequential loop overhead)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        # Warmup
        data_w = generate_lorenz_dataset(num_traj=100, seq_len=50, q2=1.0, r2=1.0, seed=1, device=dev, dtype=torch.float64)
        dyn = make_lorenz_dynamics_fn(detach_state=True)
        act_w = CovarianceActor(obs_dim=3, state_dim=3, mode="M4", hidden_dims=(32, 32), parameterization="cholesky").to(dev, dtype=torch.float64)
        NeuralAKFTrainer(act_w, TrainingConfig(mode="M4", epochs=1, lr=0.01, window_size=5, optimizer="sgd")).run_online_m4(
            data_w["z_obs"], data_w["x0"], data_w["P0"], dyn
        )

        with CUDATimer(dev) as t_gpu:
            for s in [100 + i for i in range(n_tasks)]:
                data = generate_lorenz_dataset(num_traj=100, seq_len=500, q2=1.0, r2=1.0, seed=s, device=dev, dtype=torch.float64)
                act = CovarianceActor(obs_dim=3, state_dim=3, mode="M4", hidden_dims=(32, 32), parameterization="cholesky").to(dev, dtype=torch.float64)
                NeuralAKFTrainer(act, TrainingConfig(mode="M4", epochs=1, lr=0.01, window_size=5, optimizer="sgd")).run_online_m4(
                    data["z_obs"], data["x0"], data["P0"], dyn
                )
        gpu_name = torch.cuda.get_device_name(0)
        rows.append(
            {
                "backend": f"GPU ({gpu_name})",
                "workers": 1,
                "n_tasks": n_tasks,
                "wall_time_sec": t_gpu.elapsed_sec,
                "tasks_per_sec": n_tasks / max(t_gpu.elapsed_sec, 1e-9),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run architecture ablation and compute benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (label, hidden, variant, seed, 2000, 100)
        for label, hidden in ARCHS
        for variant in ("cholesky_sgd", "log_diag_adam")
        for seed in DEFAULT_SEEDS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        raw_rows = list(pool.map(_run_arch_job, jobs))
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(args.out_dir / "lorenz_arch_ablation_raw.csv", index=False)

    sum_rows = []
    for (variant, arch, n_params), grp in raw_df.groupby(
        ["variant", "architecture", "num_params"], sort=False
    ):
        st = summarize_seeds(grp["armse_euclidean"])
        sum_rows.append(
            {
                "variant": variant,
                "architecture": arch,
                "num_params": int(n_params),
                "n_ok": st["n"],
                "n_failed": int(grp["failed"].sum()),
                "armse_mean": st["mean"],
                "armse_std": st["std"],
                "armse_ci95_low": st["ci95_low"],
                "armse_ci95_high": st["ci95_high"],
                "mean_elapsed_sec": float(grp["elapsed_sec"].mean()),
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(args.out_dir / "lorenz_arch_ablation.csv", index=False)
    print("=== Architecture Ablation ===")
    print(sum_df.to_string(index=False))

    bench_rows = run_compute_benchmark(n_tasks=12)
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(args.out_dir / "lorenz_compute_benchmark.csv", index=False)
    print("\n=== Compute Benchmark ===")
    print(bench_df.to_string(index=False))


if __name__ == "__main__":
    main()

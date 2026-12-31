"""Lorenz initialization sensitivity with matched starts and seed-level checkpoints.

NPZ arrays are indexed by (alpha, beta, seed, method) coordinate vectors.
ALE arrays have shape (runs, T), and diagonal means have shape (runs, T, 3)
after averaging across trajectories. VBAKF has no Q estimates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from akf import compute_ale, compute_armse, compute_rmse_euclidean
from akf.evaluation.metrics import clopper_pearson_ci, compute_convergence_step
from akf.systems.lorenz import run_oracle_iekf

if __package__:
    from . import run_unit_noise as unit
else:
    import run_unit_noise as unit


ORACLE = "Oracle IEKF"
METHODS = (ORACLE, *unit.M4_VARIANTS, "PSCDAKF", "PICDAKF", "VBAKF", "SHAKF")
TRACE_CELLS = set(product((0.01, 100.0), repeat=2)) | {(1.0, 1.0)}
FIELDS = ("ale_q", "ale_r", "Q_diag_mean", "R_diag_mean")
KEYS = ["alpha", "beta", "seed"]


def _adaptive(method, data, dyn, online, seed, alpha, beta):
    if method in unit.M4_VARIANTS:
        result = unit.run_m4(method, data, dyn, online, seed, scales=(alpha, beta))
        if result.nan_detected or result.online_eval is None:
            raise FloatingPointError("Invalid online run")
        return result.online_eval

    return unit.run_classical(method, data, dyn, init_q_scale=alpha, init_r_scale=beta)


def _series(method, result, data, length):
    if result.nan_detected:
        raise FloatingPointError("Non-finite filter output")
    rmse = compute_rmse_euclidean(result.x_post, data["x_true"])
    if not np.isfinite(rmse).all():
        raise FloatingPointError("Non-finite RMSE")
    if method == ORACLE:
        return rmse, np.zeros(length), np.zeros(length), np.ones((length, 3)), np.ones((length, 3))

    def covariance_series(hist, truth):
        if hist is None:
            return np.full(length, np.nan), np.full((length, 3), np.nan)
        diag = hist.detach().diagonal(dim1=-2, dim2=-1).mean(dim=0).numpy()
        return compute_ale(hist, truth), diag

    aq, q = covariance_series(result.Q_hist, data["Q_true"])
    ar, r = covariance_series(result.R_hist, data["R_true"])
    required = (ar, r) if method == "VBAKF" else (aq, ar, q, r)
    if any(len(x) != length or not np.isfinite(x).all() for x in required):
        raise FloatingPointError("Invalid trajectory")
    return rmse, aq, ar, q, r


def _run_cell(key, config):
    alpha, beta, seed = key
    online = config["online"]
    length = online["seq_len"]
    # Build scaled actor biases directly in double precision, before .double().
    torch.set_default_dtype(torch.float64)
    data, dyn = unit.make_problem(config["system"], online, seed)
    rows, traces = [], {}
    for method in METHODS:
        start = perf_counter()
        r_only = method == "VBAKF"
        row = dict(alpha=alpha, beta=beta, method=method, seed=seed, failed=0, error_type="")
        try:
            if method == ORACLE:
                result = run_oracle_iekf(
                    data["z_obs"],
                    data["x_true"],
                    data["x0"],
                    data["P0"],
                    data["Q_true"],
                    data["R_true"],
                    dt=config["system"].get("dt", 0.02),
                    taylor_order=config["system"].get("taylor_order", 5),
                    joseph=True,
                    symmetrize=True,
                )
            else:
                result = _adaptive(method, data, dyn, online, seed, alpha, beta)
            rmse, aq, ar, q, r = _series(method, result, data, length)
        except (FloatingPointError, RuntimeError) as exc:
            if method == ORACLE:
                raise
            row.update(failed=1, error_type=type(exc).__name__)
            rmse = aq = ar = np.full(length, np.nan)
            q = r = np.full((length, 3), np.nan)
        row["elapsed_sec"] = perf_counter() - start
        armse = compute_armse(rmse) if not row["failed"] else np.nan
        if method == ORACLE:
            oracle_armse = armse
        conv = compute_convergence_step(
            ar if r_only else aq, None if r_only else ar, **config["convergence"]
        )
        row.update(
            armse_euclidean=armse,
            last200_armse=compute_armse(rmse[-200:]) if not row["failed"] else np.nan,
            ratio_to_oracle=armse / oracle_armse,
            final_ale_q=aq[-1],
            final_ale_r=ar[-1],
            last200_ale_q=aq[-200:].mean(),
            last200_ale_r=ar[-200:].mean(),
            converged=conv["converged"],
            convergence_step=conv["convergence_step"],
            late_violations=np.nan if row["failed"] else conv["late_violations"],
            final_window_sustained=conv["final_window_sustained"],
            r_only_converged=conv["converged"] if r_only else None,
        )
        rows.append(row)
        if seed == 42 and (alpha, beta) in TRACE_CELLS:
            traces[(*key, method)] = (aq, ar, q, r)
    return rows, traces


def _summary(raw):
    grouped = raw.groupby(["alpha", "beta", "method"])
    summary = grouped.agg(
        n_seeds=("seed", "size"),
        failed_seeds=("failed", "sum"),
        converged_seeds=("converged", "sum"),
        armse_mean=("armse_euclidean", "mean"),
        armse_std=("armse_euclidean", "std"),
        ratio_mean=("ratio_to_oracle", "mean"),
        ratio_median=("ratio_to_oracle", "median"),
        final_ale_q_mean=("final_ale_q", "mean"),
        final_ale_r_mean=("final_ale_r", "mean"),
        median_conv_step=("convergence_step", "median"),
    )
    summary["fail_ci95_low"], summary["fail_ci95_high"] = zip(
        *(clopper_pearson_ci(int(k), int(n)) for k, n in zip(summary.failed_seeds, summary.n_seeds))
    )
    return summary.reset_index()


def _save_traces(path, traces, length):
    keys = sorted(traces)
    arrays = {name: np.array([key[i] for key in keys]) for i, name in enumerate([*KEYS, "method"])}
    for i, name in enumerate(FIELDS):
        shape = (len(keys), length) if i < 2 else (len(keys), length, 3)
        arrays[name] = np.asarray([traces[key][i] for key in keys]).reshape(shape)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _resume(raw_path, trace_path, config_id):
    if not raw_path.exists():
        return {}, {}
    raw = pd.read_csv(raw_path, float_precision="round_trip")
    if not raw["config_id"].eq(config_id).all():
        raise ValueError("Checkpoint settings differ. Use a separate --out-dir or omit --resume.")
    traces = {}
    if trace_path.exists():
        with np.load(trace_path) as archive:
            arrays = [archive[name] for name in FIELDS]
            for i, key in enumerate(zip(*(archive[k] for k in [*KEYS, "method"]))):
                traces[key] = tuple(a[i] for a in arrays)
    completed = {}
    for key, rows in raw.groupby(KEYS):
        if sorted(rows.method) != sorted(METHODS):
            continue
        if (
            key[2] == 42
            and key[:2] in TRACE_CELLS
            and any((*key, m) not in traces for m in METHODS)
        ):
            continue
        completed[key] = rows.to_dict("records")
    return completed, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--alphas", type=float, nargs="+")
    parser.add_argument("--betas", type=float, nargs="+")
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--num-traj", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = unit.load_config("init_robustness.yaml", args.config)
    system, online, grid = config["system"], config["online"], config["grid"]
    for section, keys in [
        (system, ("seeds",)),
        (online, ("seq_len", "num_traj")),
        (grid, ("alphas", "betas")),
    ]:
        for name in keys:
            if getattr(args, name) is not None:
                section[name] = getattr(args, name)
    if (system["q2"], system["r2"]) != (1, 1):
        parser.error("This initialization experiment requires fixed unit noise")
    if min(args.workers, online["seq_len"], online["num_traj"]) < 1:
        parser.error("Worker count and online sizes must be positive")
    axes = (grid["alphas"], grid["betas"], system["seeds"])
    if any(not axis or len(set(axis)) != len(axis) for axis in axes):
        parser.error("Grid coordinates and seeds must be nonempty and unique")
    if any(not np.isfinite(x) or x <= 0 for x in [*axes[0], *axes[1]]):
        parser.error("Initialization scales must be finite and positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "lorenz_init_robustness_raw.csv"
    trace_path = args.out_dir / "lorenz_init_robustness_traces.npz"
    summary_path = args.out_dir / "lorenz_init_robustness_summary.csv"
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    completed, traces = _resume(raw_path, trace_path, config_id) if args.resume else ({}, {})
    keys = list(product(*axes))
    pending = [key for key in keys if key not in completed]

    def raw_frame():
        frame = pd.DataFrame([r for key in keys if key in completed for r in completed[key]])
        frame["config_id"] = config_id
        frame["convergence_step"] = pd.to_numeric(frame["convergence_step"])
        return frame

    if pending:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as pool:
            jobs = {pool.submit(_run_cell, key, config): key for key in pending}
            for job in as_completed(jobs):
                key = jobs[job]
                completed[key], new_traces = job.result()
                # Commit trace data before marking its cell complete in the raw CSV.
                if new_traces or len(completed) == 1:
                    traces.update(new_traces)
                    _save_traces(trace_path, traces, online["seq_len"])
                tmp = raw_path.with_suffix(".tmp.csv")
                raw_frame().to_csv(tmp, index=False)
                tmp.replace(raw_path)
                print(f"[DONE] {len(completed)}/{len(keys)} {key}", flush=True)
    raw = raw_frame()
    _summary(raw).to_csv(summary_path, index=False)
    print(f"Saved {len(raw)} runs ({raw.failed.sum()} failed), {len(traces)} traces.")


if __name__ == "__main__":
    main()

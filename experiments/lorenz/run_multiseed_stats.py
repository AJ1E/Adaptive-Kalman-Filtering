"""Confirmatory paired Lorenz benchmark. Each seed contributes one row per method.

B=1 independent-stream metrics stack all independent stream posteriors and
covariances across streams before computing RMSE/ALE with the exact same
cross-trajectory RMS definition as pooled-batch runs (avoiding Jensen's
inequality bias from averaging per-trajectory L2 norms). Elapsed time is summed
over the independent runs. Any failed stream invalidates that seed's estimate.
Holm correction is separate for each family and test statistic.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from akf.evaluation.metrics import (
    compute_ale,
    compute_armse,
    compute_median_rmse,
    compute_rmse_component,
    compute_rmse_euclidean,
    holm_bonferroni_adjust,
    paired_comparison_stats,
)
from akf.systems.lorenz import DEFAULT_SEEDS, run_oracle_iekf, run_oracle_ukf

if __package__:
    from . import run_unit_noise as unit
else:
    import run_unit_noise as unit


CAN = "M4 (Cholesky+SGD)"
STAB = "M4 (LogDiag+Adam)"
SINGLE = {
    CAN: "M4 Single-Stream (Cholesky+SGD, B=1)",
    STAB: "M4 Single-Stream (LogDiag+Adam, B=1)",
}
FAMILIES = {
    "online": [
        (CAN, "Oracle IEKF"),
        (CAN, "Oracle UKF"),
        (STAB, "Oracle IEKF"),
        (STAB, "Oracle UKF"),
        (STAB, CAN),
    ],
    "offline": [
        (f"{mode} (Cholesky+SGD, best_val)", f"Oracle {oracle} (offline test)")
        for mode in ("M1", "M2", "M3")
        for oracle in ("IEKF", "UKF")
    ],
    "secondary": [
        (CAN, "PSCDAKF"),
        (CAN, "PICDAKF"),
        (CAN, "VBAKF"),
        (CAN, "SHAKF"),
        (SINGLE[STAB], "Oracle IEKF (N=10 matched)"),
        (SINGLE[STAB], "PSCDAKF (N=10 matched)"),
        (SINGLE[CAN], "Oracle IEKF (N=10 matched)"),
    ],
}


def _independent_streams(method, data, dyn, online, seed, actor_seed):
    count = min(online["single_stream_count"], online["num_traj"])
    row = {
        "regime": "online",
        "method": SINGLE[method],
        "seed": seed,
        "n_streams": count,
        "failed": 0,
    }
    x_posts, q_hists, r_hists = [], [], []
    elapsed_total = 0.0
    for i in range(count):
        # x0, P0 and true covariances are shared, unbatched constants.
        stream = dict(data, z_obs=data["z_obs"][i : i + 1], x_true=data["x_true"][i : i + 1])
        try:
            result = unit.run_m4(method, stream, dyn, online, actor_seed)
            if result.nan_detected or result.online_eval is None or result.online_eval.nan_detected:
                row.update(failed=1, error_type="NaNDetected", armse_euclidean=np.nan)
                return row
            x_posts.append(result.online_eval.x_post)
            q_hists.append(result.online_eval.Q_hist)
            r_hists.append(result.online_eval.R_hist)
            elapsed_total += float(result.elapsed_sec)
        except (FloatingPointError, RuntimeError) as exc:
            row.update(failed=1, error_type=type(exc).__name__, armse_euclidean=np.nan)
            return row

    x_post_all = torch.cat(x_posts, dim=0)
    q_hist_all = torch.cat(q_hists, dim=0)
    r_hist_all = torch.cat(r_hists, dim=0)
    x_true_sub = data["x_true"][:count]
    re = compute_rmse_euclidean(x_post_all, x_true_sub)
    rc = compute_rmse_component(x_post_all, x_true_sub)
    ale_q = compute_ale(q_hist_all, data["Q_true"])
    ale_r = compute_ale(r_hist_all, data["R_true"])
    row.update(
        armse_euclidean=compute_armse(re),
        armse_component=compute_armse(rc),
        median_rmse_euclidean=compute_median_rmse(re),
        final_ale_q=float(ale_q[-1]),
        final_ale_r=float(ale_r[-1]),
        elapsed_sec=elapsed_total,
    )
    return row


def _matched_n10_references(data, dyn, config, seed):
    from akf.filters.classical_lorenz import run_cd_mle_akf

    online = config["online"]
    count = min(online["single_stream_count"], online["num_traj"])
    z10 = data["z_obs"][:count]
    x10 = data["x_true"][:count]
    iekf = run_oracle_iekf(
        z10, x10, data["x0"], data["P0"], data["Q_true"], data["R_true"],
        dt=float(config["system"]["dt"]),
        taylor_order=int(config["system"]["taylor_order"]),
    )
    psc = run_cd_mle_akf(
        "PSCDAKF", z10, x10, data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"], window_size=10
    )
    return [
        {
            "regime": "online",
            "method": "Oracle IEKF (N=10 matched)",
            "seed": seed,
            "n_streams": count,
            "failed": int(iekf.nan_detected),
            "armse_euclidean": iekf.armse_euclidean,
            "armse_component": iekf.armse_component,
            "median_rmse_euclidean": iekf.median_rmse_euclidean,
            "final_ale_q": 0.0,
            "final_ale_r": 0.0,
            "elapsed_sec": iekf.elapsed_sec,
        },
        {
            "regime": "online",
            "method": "PSCDAKF (N=10 matched)",
            "seed": seed,
            "n_streams": count,
            "failed": int(psc.nan_detected),
            "armse_euclidean": psc.armse_euclidean,
            "armse_component": psc.armse_component,
            "median_rmse_euclidean": psc.median_rmse_euclidean,
            "final_ale_q": float(psc.ale_Q_seq[-1]),
            "final_ale_r": float(psc.ale_R_seq[-1]),
            "elapsed_sec": psc.elapsed_sec,
        },
    ]


def _propagator_controls(seed, data, system):
    """Reuse the online Oracle UKF (expm) in the raw CSV as the paired reference."""
    inputs = {key: data[key] for key in ("z_obs", "x_true", "x0", "P0", "Q_true", "R_true")}
    inputs.update(dt=system["dt"], taylor_order=system["taylor_order"])
    ukf = run_oracle_ukf(**inputs, propagator="taylor5")
    ekf = run_oracle_iekf(**inputs, linearization="full_jacobian")
    return {
        "seed": seed,
        "ukf_taylor5": ukf.armse_euclidean,
        "ekf_full_jacobian": ekf.armse_euclidean,
    }


def _run_block(seed, config, skip_offline, skip_propagator_controls):
    online = config["online"]
    actor_seed = seed + config["actor_seed_offset"]
    data, dyn = unit.make_problem(config["system"], online, seed)
    rows = unit.evaluate_online(seed, config, data, dyn)["rows"]
    for method in SINGLE:
        rows.append(_independent_streams(method, data, dyn, online, seed, actor_seed))
    rows.extend(_matched_n10_references(data, dyn, config, seed))
    if not skip_offline:
        rows.extend(unit._run_offline_seed(seed, config)["rows"])
    for row in rows:
        row["data_seed"] = seed + (
            config["offline"]["seed_offset"] if row["regime"] == "offline" else 0
        )
        if row["method"].startswith(("M1", "M2", "M3", "M4")):
            row["actor_seed"] = actor_seed
        if not np.isfinite(row["armse_euclidean"]):
            row["failed"] = 1
    controls = None if skip_propagator_controls else _propagator_controls(seed, data, config["system"])
    return rows, controls


def paired_stats(raw, options, skip_offline):
    # Preserve every seed in both arrays, including failed or missing pairs.
    values = raw["armse_euclidean"].where(raw["failed"] == 0)
    wide = raw.assign(score=values).pivot(index="seed", columns="method", values="score")
    rows = []
    for family, pairs in FAMILIES.items():
        if family == "offline" and skip_offline:
            continue
        comparisons = []
        for a, b in pairs:
            stats = paired_comparison_stats(wide[a].to_numpy(), wide[b].to_numpy(), **options)
            comparisons.append({"family": family, "method_a": a, "method_b": b, **stats})
        for key in ("t_pvalue", "wilcoxon_pvalue"):
            adjusted = holm_bonferroni_adjust([r[key] for r in comparisons])
            for row, p in zip(comparisons, adjusted):
                row[f"{key}_holm"] = p
        rows.extend(comparisons)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--num-seeds", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--online-len", type=int)
    parser.add_argument("--online-traj", type=int)
    parser.add_argument("--skip-offline", action="store_true")
    parser.add_argument(
        "--skip-propagator-controls", action="store_true",
        help="Skip the Taylor-5 UKF and full-Jacobian EKF controls.",
    )
    args = parser.parse_args()

    config = unit.load_config("multiseed_30.yaml", args.config, inherit_unit=True)
    online, offline = config["online"], config["offline"]
    if args.epochs is not None:
        offline["epochs"] = args.epochs
    if args.online_len is not None:
        online["seq_len"] = args.online_len
    if args.online_traj is not None:
        online["num_traj"] = args.online_traj
    seeds = config["system"]["seeds"]
    if args.num_seeds is not None and not 1 <= args.num_seeds <= len(seeds):
        parser.error("--num-seeds must select a nonempty prefix of the configured seeds")
    seeds = seeds[: args.num_seeds]
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds).intersection(DEFAULT_SEEDS):
        parser.error("Confirmatory seeds must be unique and disjoint from the pilot")
    if min(online["num_traj"], online["seq_len"], online["single_stream_count"], args.workers) < 1:
        parser.error("Online sizes and worker count must be positive")
    blocks = {
        s + offset
        for s in seeds
        for offset in (0, offline["seed_offset"], config["actor_seed_offset"])
    }
    if len(blocks) != 3 * len(seeds):
        parser.error("Online, offline, and actor seed ranges must be disjoint")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    controls = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as pool:
        for block, control in pool.map(
            _run_block, seeds, repeat(config), repeat(args.skip_offline), repeat(args.skip_propagator_controls)
        ):
            rows.extend(block)
            if control is not None:
                controls.append(control)
            print(f"[DONE] seed={block[0]['seed']} methods={len(block)}", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(args.out_dir / "lorenz_unit_noise_30seed_raw.csv", index=False)
    if controls:
        pd.DataFrame(controls).to_csv(args.out_dir / "lorenz_propagator_controls_30seed.csv", index=False)
    summary = pd.DataFrame(unit.summarize_rows(raw))
    summary["n_valid"] = summary["n_seeds"]
    summary["n_seeds"] = len(seeds)
    summary.to_csv(args.out_dir / "lorenz_unit_noise_30seed_summary.csv", index=False)
    stats = paired_stats(raw, config["statistics"], args.skip_offline)
    stats.to_csv(args.out_dir / "lorenz_unit_noise_paired_stats.csv", index=False)
    print(f"Saved {len(raw)} runs, {len(summary)} summaries and {len(stats)} paired comparisons.")


if __name__ == "__main__":
    main()

"""Leak-free validation tuning of the four classical 21-state navigation AKF baselines.

The enumerated grid search (18/12/18/18 candidates) covers a physically block-scaled
process-noise prior (``q0 = make_block_q_diag(scale=q_mult)``) plus its own
hyper-parameters.  Tuning runs on an *independent synthetic validation trajectory*
that is disjoint from every evaluation split:

* synthetic **test** benchmark: seed 42, 120 s, outage 50-70 s, GNSS std (0.35, 0.35, 0.55);
* **validation** trajectory (this script): seed 101, 150 s, outage 60-85 s,
  GNSS std (0.45, 0.45, 0.70);
* the real i2Nav-WHU D2/D3 datasets are never read here.

Selection metric: full-trajectory 3D position RMSE (``pos_3d``) with the outage-window
RMSE (``outage_pos_3d``) as tie-breaker.  Every candidate is written to
``results/metrics/gins_baseline_tuning.csv`` and the single frozen winner per baseline
is written to ``configs/navigation/tuned_baselines.yaml``.

Usage:
    python experiments/navigation/tune_nav_baselines.py
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from akf.filters.navigation_baselines import (
    DEFAULT_NAV_BLOCK_STD,
    NavIAKF,
    NavPICDAKF,
    NavSHAKF,
    NavVBAKF,
    make_block_q_diag,
)
from akf.systems.navigation.dataset import generate_synthetic_gins_dataset
from akf.systems.navigation.gins_runner import (
    compute_segment_metrics,
    detect_gnss_outages,
    evaluate_navigation_errors,
    run,
)

# --- Independent validation split (never used by any evaluation benchmark) -----------
VALIDATION_SEED = 101
VALIDATION_DURATION_S = 150.0
VALIDATION_IMU_HZ = 50.0
VALIDATION_GNSS_HZ = 1.0
VALIDATION_OUTAGE_WINDOW: Tuple[float, float] = (60.0, 85.0)
VALIDATION_GNSS_POS_STD_M: Tuple[float, float, float] = (0.45, 0.45, 0.70)
OUTPUT_INTERVAL = 0.5
OUTAGE_MIN_GAP_S = 5.0
RECOVERY_SEC = 20.0

# --- Equal-budget grids --------------------------------------------------------------
Q_MULT_GRID: Tuple[float, ...] = (0.1, 1.0, 10.0)
BASELINE_ORDER: Tuple[str, ...] = ("VBAKF", "PICDAKF", "SHAKF", "IAKF")
GRIDS: Dict[str, Dict[str, Sequence[Any]]] = {
    "VBAKF": {"q_mult": Q_MULT_GRID, "rho": (0.95, 0.98, 0.995), "tau": (3.0, 5.0)},
    "PICDAKF": {
        "q_mult": Q_MULT_GRID,
        "interval": (5, 10),
        "ecdm_schedule": ("cheng_algorithm1", "grouped_backtrack"),
    },
    "SHAKF": {"q_mult": Q_MULT_GRID, "forgetting": (0.95, 0.98, 0.995), "r0": (0.05, 0.25)},
    "IAKF": {"q_mult": Q_MULT_GRID, "window": (10, 20, 40), "r0": (0.05, 0.25)},
}
#: Parameters held fixed across a baseline's whole grid.
FIXED: Dict[str, Dict[str, Any]] = {
    "VBAKF": {"r0": 0.25, "n_iter": 5},
    "PICDAKF": {"r0": 0.25},
}
#: Parameters frozen into ``configs/navigation/tuned_baselines.yaml``.
FROZEN_KEYS: Dict[str, Tuple[str, ...]] = {
    "VBAKF": ("q_mult", "rho", "tau", "r0", "n_iter"),
    "PICDAKF": ("q_mult", "interval", "ecdm_schedule", "r0"),
    "SHAKF": ("q_mult", "forgetting", "r0"),
    "IAKF": ("q_mult", "window", "r0"),
}
_INT_KEYS = frozenset({"n_iter", "interval", "window"})

_PARAM_COLUMNS = [
    "q_mult",
    "rho",
    "tau",
    "r0",
    "n_iter",
    "interval",
    "ecdm_schedule",
    "forgetting",
    "window",
]
_METRIC_COLUMNS = [
    "pos_3d",
    "outage_pos_3d",
    "recovery_pos_3d",
    "peak_pos_3d",
    "outage_peak_pos_3d",
    "gnss_accepted",
    "gnss_rejected",
    "elapsed_sec",
]
CSV_COLUMNS = ["baseline", "candidate_id", "selected", "status", "error", *_PARAM_COLUMNS, *_METRIC_COLUMNS]

_VALIDATION: Optional[Dict[str, Any]] = None


def candidate_grid(baseline: str) -> List[Dict[str, Any]]:
    """Return the ordered candidate parameter dicts for ``baseline`` (grid + fixed values)."""
    axes = GRIDS[baseline]
    names = list(axes)
    candidates: List[Dict[str, Any]] = []
    for combo in product(*(axes[name] for name in names)):
        params: Dict[str, Any] = dict(zip(names, combo))
        params.update(FIXED.get(baseline, {}))
        candidates.append(params)
    return candidates


def build_adapter(baseline: str, params: Dict[str, Any]) -> Any:
    """Instantiate a fresh segment-adaptive adapter for ``baseline`` from ``params``.

    ``q_mult`` always enters through the shared physically block-scaled prior
    (:func:`make_block_q_diag` / ``DEFAULT_NAV_BLOCK_STD``), never through the legacy
    isotropic scalar port.
    """
    q_mult = float(params["q_mult"])
    q0 = make_block_q_diag(scale=q_mult)
    if baseline == "VBAKF":
        return NavVBAKF(
            q0=q0,
            rho=float(params["rho"]),
            tau=float(params["tau"]),
            r0=float(params["r0"]),
            n_iter=int(round(float(params["n_iter"]))),
        )
    if baseline == "PICDAKF":
        return NavPICDAKF(
            interval=int(round(float(params["interval"]))),
            ecdm_schedule=str(params["ecdm_schedule"]),
            init_log_q=np.log(DEFAULT_NAV_BLOCK_STD**2 * q_mult),
            init_log_r=float(np.log(float(params["r0"]))),
        )
    if baseline == "SHAKF":
        return NavSHAKF(
            q0=q0,
            forgetting=float(params["forgetting"]),
            r0=float(params["r0"]),
        )
    if baseline == "IAKF":
        return NavIAKF(
            q0=q0,
            window=int(round(float(params["window"]))),
            r0=float(params["r0"]),
        )
    raise ValueError(f"Unknown baseline {baseline!r}; expected one of {list(BASELINE_ORDER)}.")


def load_tuned_params(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load the frozen ``{baseline: params}`` mapping from a tuned-baselines YAML file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file does not expose a ``baselines`` mapping.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing tuned baseline config {config_path}. Run "
            "`python experiments/navigation/tune_nav_baselines.py` first."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    baselines = data.get("baselines") if isinstance(data, dict) else None
    if not isinstance(baselines, dict):
        raise ValueError(f"{config_path} must contain a 'baselines' mapping.")
    return {str(name): dict(params) for name, params in baselines.items()}


def tuned_adapter(baseline: str, tuned: Dict[str, Dict[str, Any]]) -> Any:
    """Build the frozen tuned adapter for ``baseline`` from a loaded tuned config."""
    if baseline not in tuned:
        raise KeyError(f"Baseline {baseline!r} missing from tuned config; found {sorted(tuned)}.")
    return build_adapter(baseline, tuned[baseline])


def validation_bundle() -> Dict[str, Any]:
    """Generate (once per process) and cache the independent validation trajectory."""
    global _VALIDATION
    if _VALIDATION is None:
        imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
            duration_s=VALIDATION_DURATION_S,
            imu_hz=VALIDATION_IMU_HZ,
            gnss_hz=VALIDATION_GNSS_HZ,
            outage_window=VALIDATION_OUTAGE_WINDOW,
            gnss_pos_std_m=VALIDATION_GNSS_POS_STD_M,
            seed=VALIDATION_SEED,
        )
        _VALIDATION = {
            "imu": imu,
            "gnss": gnss,
            "truth": truth,
            "cfg": cfg,
            "outages": detect_gnss_outages(gnss[:, 0], min_gap_s=OUTAGE_MIN_GAP_S),
        }
    return _VALIDATION


def _init_worker() -> None:
    """Warm the validation trajectory once per worker process."""
    validation_bundle()


def _evaluate(task: Tuple[str, int, Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate one candidate on the validation trajectory."""
    baseline, index, params = task
    row: Dict[str, Any] = {name: np.nan for name in CSV_COLUMNS}
    row.update(
        baseline=baseline,
        candidate_id=f"{baseline}-{index:02d}",
        selected=0,
        status="ok",
        error="",
        **params,
    )
    started = perf_counter()
    try:
        bundle = validation_bundle()
        result = run(
            bundle["imu"],
            bundle["gnss"],
            bundle["cfg"],
            mode="ref",
            adapter=build_adapter(baseline, params),
            segment_adaptive=True,
            output_interval=OUTPUT_INTERVAL,
        )
        eval_out = evaluate_navigation_errors(result, bundle["truth"])
        segments = compute_segment_metrics(
            eval_out, bundle["outages"], recovery_sec=RECOVERY_SEC
        )
        row.update(
            pos_3d=float(segments["pos_3d"]),
            outage_pos_3d=float(segments["outage_pos_3d"]),
            recovery_pos_3d=float(segments["recovery_pos_3d"]),
            peak_pos_3d=float(segments["peak_pos_3d"]),
            outage_peak_pos_3d=float(segments["outage_peak_pos_3d"]),
            gnss_accepted=int(result["gnss_accepted"]),
            gnss_rejected=int(result["gnss_rejected"]),
        )
    except Exception as exc:  # noqa: BLE001 - one bad candidate must not abort the sweep
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    row["elapsed_sec"] = float(perf_counter() - started)
    return row


def _selection_key(row: Dict[str, Any]) -> Tuple[int, float, float]:
    """Sort key: successful finite candidates first, then ``pos_3d``, then ``outage_pos_3d``."""
    pos = float(row["pos_3d"])
    outage = float(row["outage_pos_3d"])
    ok = row["status"] == "ok" and np.isfinite(pos)
    return (
        0 if ok else 1,
        pos if ok else float("inf"),
        outage if ok and np.isfinite(outage) else float("inf"),
    )


def _plain(value: Any) -> Any:
    """Convert numpy scalars to plain Python objects for YAML serialization."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _frozen_value(key: str, value: Any) -> Any:
    """Serialize one frozen parameter, keeping integer-valued knobs as YAML integers."""
    if key in _INT_KEYS:
        return int(round(float(value)))
    return _plain(value)


def tune(workers: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the enumerated grid search (18/12/18/18 candidates) and return ``(candidates_df, frozen_config)``."""
    tasks: List[Tuple[str, int, Dict[str, Any]]] = [
        (baseline, index, params)
        for baseline in BASELINE_ORDER
        for index, params in enumerate(candidate_grid(baseline))
    ]
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), initializer=_init_worker
        ) as pool:
            rows = list(pool.map(_evaluate, tasks, chunksize=1))
    else:
        rows = [_evaluate(task) for task in tasks]

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df = df.sort_values(["baseline", "pos_3d"], kind="mergesort").reset_index(drop=True)

    frozen: Dict[str, Any] = {}
    selection_metrics: Dict[str, Any] = {}
    for baseline in BASELINE_ORDER:
        sub = df[df["baseline"] == baseline]
        if sub.empty:
            raise RuntimeError(f"No candidates evaluated for baseline {baseline!r}.")
        best = min(sub.to_dict("records"), key=_selection_key)
        if best["status"] != "ok":
            raise RuntimeError(f"All tuning candidates failed for baseline {baseline!r}.")
        df.loc[df["candidate_id"] == best["candidate_id"], "selected"] = 1
        frozen[baseline] = {
            key: _frozen_value(key, best[key]) for key in FROZEN_KEYS[baseline]
        }
        frozen[baseline]["candidate_id"] = str(best["candidate_id"])
        selection_metrics[baseline] = {
            "candidate_id": str(best["candidate_id"]),
            "n_candidates": int(len(sub)),
            "pos_3d": float(best["pos_3d"]),
            "outage_pos_3d": float(best["outage_pos_3d"]),
            "recovery_pos_3d": float(best["recovery_pos_3d"]),
            "peak_pos_3d": float(best["peak_pos_3d"]),
        }

    config: Dict[str, Any] = {
        "schema_version": 1,
        "description": (
            "Frozen classical navigation baseline hyper-parameters selected by a leak-free "
            "grid search on an independent synthetic validation trajectory "
            "(experiments/navigation/tune_nav_baselines.py). Neither the synthetic test "
            "split (seed 42 / 120 s / outage 50-70 s) nor the i2Nav-WHU D2/D3 datasets "
            "are used for tuning."
        ),
        "selection_metric": "pos_3d",
        "tie_breaker": "outage_pos_3d",
        "validation": {
            "seed": VALIDATION_SEED,
            "duration_s": VALIDATION_DURATION_S,
            "imu_hz": VALIDATION_IMU_HZ,
            "gnss_hz": VALIDATION_GNSS_HZ,
            "outage_window": list(VALIDATION_OUTAGE_WINDOW),
            "gnss_pos_std_m": list(VALIDATION_GNSS_POS_STD_M),
            "output_interval": OUTPUT_INTERVAL,
            "outage_min_gap_s": OUTAGE_MIN_GAP_S,
            "recovery_sec": RECOVERY_SEC,
        },
        "baselines": frozen,
        "selection_metrics": selection_metrics,
    }
    return df, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-csv", type=Path, default=Path("results/metrics/gins_baseline_tuning.csv")
    )
    parser.add_argument(
        "--out-yaml", type=Path, default=Path("configs/navigation/tuned_baselines.yaml")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory overriding both --out-csv and --out-yaml file locations.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 1),
        help="Worker processes for the candidate sweep (1 disables multiprocessing).",
    )
    args = parser.parse_args()
    if args.out_dir is not None:
        args.out_csv = args.out_dir / args.out_csv.name
        args.out_yaml = args.out_dir / args.out_yaml.name

    started = perf_counter()
    df, config = tune(max(1, int(args.workers)))
    elapsed = perf_counter() - started

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_yaml.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    with args.out_yaml.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

    print(f"Evaluated {len(df)} candidates in {elapsed:.1f}s (workers={args.workers}).")
    for baseline in BASELINE_ORDER:
        metrics = config["selection_metrics"][baseline]
        chosen = config["baselines"][baseline]
        print(
            f"  {baseline:<8} {chosen}  pos_3d={metrics['pos_3d']:.4f} m "
            f"outage={metrics['outage_pos_3d']:.4f} m ({metrics['n_candidates']} candidates)"
        )
    print(f"Saved all candidates -> {args.out_csv}")
    print(f"Saved frozen winners  -> {args.out_yaml}")


if __name__ == "__main__":
    main()

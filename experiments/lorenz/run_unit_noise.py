"""Experiment 1A: Lorenz Attractor unit-noise benchmark (q^2 = 1.0, r^2 = 1.0, 5 seeds).

Evaluates offline modes (M1, M2, M3 with best_val checkpoints), online mode (M4 canonical
Cholesky+SGD and stabilized log_diag+Adam), Oracle IEKF/UKF, and 7 classical online
adaptive baselines (SHAKF, VBAKF, VBRAKF, SCDAKF, PSCDAKF, ICDAKF, PICDAKF).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from akf import (
    CovarianceActor,
    NeuralAKFTrainer,
    TrainingConfig,
    chi2_consistency_bounds,
    compute_ale,
    compute_armse,
    compute_median_rmse,
    compute_nees,
    compute_nis,
    compute_rmse_component,
    compute_rmse_euclidean,
    innovation_acf,
    summarize_seeds,
)
from akf.filters.classical_lorenz import run_cd_mle_akf, run_shakf, run_vbakf, run_vbrakf
from akf.systems.lorenz import (
    generate_lorenz_dataset,
    make_lorenz_dynamics_fn,
    run_oracle_iekf,
    run_oracle_ukf,
    split_offline_dataset,
)
from akf.utils.io import load_yaml, save_json
from akf.utils.seed import set_seed

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "lorenz"
M4_VARIANTS = {
    "M4 (Cholesky+SGD)": "canonical_cholesky_sgd",
    "M4 (LogDiag+Adam)": "stabilized_log_diag_adam",
}


def load_config(default: str, override: Path | None, *, inherit_unit: bool = False) -> dict:
    """Overlay YAML sections on the published defaults, before CLI overrides."""

    def merge(base, updates):
        for key, value in updates.items():
            if isinstance(value, dict):
                merge(base.setdefault(key, {}), value)
            else:
                base[key] = value

    config = load_yaml(CONFIG_DIR / "unit_noise.yaml") if inherit_unit else {}
    merge(config, load_yaml(CONFIG_DIR / default))
    if override is not None:
        merge(config, load_yaml(override))
    system = config["system"]
    if system.get("name", "lorenz") != "lorenz" or system.get("dtype", "float64") != "float64":
        raise ValueError("Lorenz benchmarks require the lorenz system and float64")
    return config


def make_problem(system, settings, seed):
    """Use the configured data discretization and the pilot Taylor filter dynamics."""
    torch.set_num_threads(1)
    set_seed(seed)
    dt, order = system.get("dt", 0.02), system.get("taylor_order", 5)
    data = generate_lorenz_dataset(
        num_traj=settings["num_traj"],
        seq_len=settings["seq_len"],
        q2=system["q2"],
        r2=system["r2"],
        seed=seed,
        dtype=torch.float64,
        dt=dt,
        taylor_order=order,
        discretization=system.get("discretization", "expm"),
    )
    return data, make_lorenz_dynamics_fn(dt=dt, order=order, detach_state=True)


def run_m4(method, data, dyn, online, actor_seed, *, trace=False, scales=None):
    """Construct a fresh actor and optimizer for each pooled or independent run."""
    variant = online[M4_VARIANTS[method]]
    canonical = variant["parameterization"] == "cholesky"
    q, r = scales or (variant["init_q_scale"], variant["init_r_scale"])
    set_seed(actor_seed)
    actor = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode="M4",
        hidden_dims=online["hidden_dims"],
        parameterization=variant["parameterization"],
        init_scheme="scaled_cov" if canonical or scales or (q, r) != (1, 1) else "unit_cov",
        backbone_gain=0.01 if canonical else 0.1,
        # Random head weights make the first output observation-dependent.
        head_std=0.0 if scales else 1e-3,
        init_q_scale=q,
        init_r_scale=r,
        eps=variant.get("eps", 0.0),
        log_bound=variant.get("log_bound", 12.0),
    ).double()
    if scales:
        with torch.no_grad():
            initial = actor(data["z_obs"][:, 0])
            for cov, scale in zip(initial, scales):
                expected = torch.eye(3, dtype=cov.dtype) * scale
                torch.testing.assert_close(cov, expected.expand_as(cov), rtol=1e-12, atol=1e-14)
    config = TrainingConfig(
        mode="M4",
        epochs=1,
        lr=variant["lr"],
        window_size=online["window_size"],
        optimizer=variant["optimizer"],
        loss_reduction="sum",
        joseph=variant.get("joseph", False),
        symmetrize=variant.get("symmetrize", False),
    )
    return NeuralAKFTrainer(actor, config).run_online_m4(
        data["z_obs"], data["x0"], data["P0"], dyn, store_innovations=trace
    )


def m4_metrics(result, data):
    ev = result.online_eval
    if ev is None or result.nan_detected or ev.nan_detected:
        raise FloatingPointError("Invalid M4 trajectory")
    re = compute_rmse_euclidean(ev.x_post, data["x_true"])
    aq = compute_ale(ev.Q_hist, data["Q_true"])
    ar = compute_ale(ev.R_hist, data["R_true"])
    metrics = {
        "armse_euclidean": compute_armse(re),
        "armse_component": compute_armse(compute_rmse_component(ev.x_post, data["x_true"])),
        "median_rmse_euclidean": compute_median_rmse(re),
        "final_ale_q": float(aq[-1]),
        "final_ale_r": float(ar[-1]),
        "elapsed_sec": result.elapsed_sec,
    }
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError("Non-finite M4 metrics")
    return metrics, re, aq, ar


BASELINES = {"SHAKF": run_shakf, "VBAKF": run_vbakf, "VBRAKF": run_vbrakf}
CD_WINDOWS = {"SCDAKF": 5, "PSCDAKF": 10, "ICDAKF": 5, "PICDAKF": 5}


def run_classical(method, data, dyn, **scales):
    args = (
        data["z_obs"],
        data["x_true"],
        data["x0"],
        data["P0"],
        dyn,
        data["Q_true"],
        data["R_true"],
    )
    if method in CD_WINDOWS:
        return run_cd_mle_akf(method, *args, window_size=CD_WINDOWS[method], **scales)
    return BASELINES[method](*args, **scales)


def _run_offline_seed(seed: int, config: dict) -> Dict[str, Any]:
    system, offline = config["system"], config["offline"]
    data, dyn = make_problem(system, offline, seed + offline.get("seed_offset", 0))
    splits = split_offline_dataset(data, *offline["split"])
    if offline["checkpoint_selection"] != "best_val":
        raise ValueError("Offline evaluation requires best_val checkpoints")
    rows: List[Dict[str, Any]] = []
    curves: Dict[str, Dict[str, List[float]]] = {}

    # Oracle baselines on test split
    for name, fn in [
        ("Oracle IEKF (offline test)", run_oracle_iekf),
        ("Oracle UKF (offline test)", run_oracle_ukf),
    ]:
        res = fn(
            splits["test"]["z_obs"],
            splits["test"]["x_true"],
            splits["test"]["x0"],
            splits["test"]["P0"],
            splits["test"]["Q_true"],
            splits["test"]["R_true"],
            dt=system["dt"],
            taylor_order=system["taylor_order"],
        )
        rows.append(
            {
                "regime": "offline",
                "method": name,
                "seed": seed,
                "armse_euclidean": res.armse_euclidean,
                "armse_component": res.armse_component,
                "median_rmse_euclidean": res.median_rmse_euclidean,
                "final_ale_q": 0.0,
                "final_ale_r": 0.0,
                "elapsed_sec": res.elapsed_sec,
                "failed": int(res.nan_detected),
            }
        )

    # Canonical Cholesky + SGD for M1, M2, M3
    for mode, win in [("M1", None), ("M2", None), ("M3", offline["m3_window_size"])]:
        set_seed(seed + config.get("actor_seed_offset", 0))
        actor = CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode=mode,
            seq_len=offline["seq_len"] if mode == "M1" else None,
            hidden_dims=offline["hidden_dims"],
            parameterization=offline["parameterization"],
            init_scheme=offline["init_scheme"],
            backbone_gain=offline["backbone_gain"],
            head_std=offline["head_std"],
            eps=offline["eps"],
        ).double()
        cfg = TrainingConfig(
            mode=mode,
            epochs=offline["epochs"],
            lr=offline["lr"],
            window_size=win,
            optimizer=offline["optimizer"],
            loss_reduction=offline["loss_reduction"],
            solver="consistent",
            joseph=False,
            symmetrize=False,
            fail_on_invalid=False,
        )
        trainer = NeuralAKFTrainer(actor, cfg)
        tr = trainer.train(
            splits["train"]["z_obs"],
            splits["train"]["x0"],
            splits["train"]["P0"],
            dyn,
            z_val=splits["val"]["z_obs"],
        )
        if tr.best_val_state_dict is None or tr.best_val_epoch is None:
            rows.append(
                {
                    "regime": "offline",
                    "method": f"{mode} (Cholesky+SGD, best_val)",
                    "seed": seed,
                    "armse_euclidean": float("nan"),
                    "armse_component": float("nan"),
                    "median_rmse_euclidean": float("nan"),
                    "final_ale_q": float("nan"),
                    "final_ale_r": float("nan"),
                    "elapsed_sec": tr.elapsed_sec,
                    "failed": 1,
                    "best_val_epoch": tr.best_val_epoch,
                }
            )
        else:
            actor.load_state_dict(tr.best_val_state_dict)
            ev = trainer.evaluate(
                splits["test"]["z_obs"], splits["test"]["x0"], splits["test"]["P0"], dyn
            )
            re = compute_rmse_euclidean(ev.x_post, splits["test"]["x_true"])
            rc = compute_rmse_component(ev.x_post, splits["test"]["x_true"])
            ale_q = compute_ale(ev.Q_hist, splits["test"]["Q_true"])
            ale_r = compute_ale(ev.R_hist, splits["test"]["R_true"])
            rows.append(
                {
                    "regime": "offline",
                    "method": f"{mode} (Cholesky+SGD, best_val)",
                    "seed": seed,
                    "armse_euclidean": compute_armse(re),
                    "armse_component": compute_armse(rc),
                    "median_rmse_euclidean": compute_median_rmse(re),
                    "final_ale_q": float(ale_q[-1]),
                    "final_ale_r": float(ale_r[-1]),
                    "elapsed_sec": tr.elapsed_sec,
                    "failed": int(tr.nan_detected or ev.nan_detected),
                    "best_val_epoch": tr.best_val_epoch,
                }
            )
        if seed == 42:
            curves[mode] = {
                "train_nll": tr.train_nll_history,
                "val_nll": tr.val_nll_history,
            }

    return {"rows": rows, "curves": curves}


def _run_online_seed(seed: int, config: dict) -> Dict[str, Any]:
    data, dyn = make_problem(config["system"], config["online"], seed)
    return evaluate_online(seed, config, data, dyn, trace=(seed == 42))


def evaluate_online(seed, config, data, dyn, *, trace=False):
    system, online = config["system"], config["online"]
    num_traj = online["num_traj"]
    actor_seed = seed + config.get("actor_seed_offset", 0)
    rows: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}

    # 1. Oracle IEKF & UKF
    iekf = run_oracle_iekf(
        data["z_obs"],
        data["x_true"],
        data["x0"],
        data["P0"],
        data["Q_true"],
        data["R_true"],
        store_innovations=trace,
        dt=system["dt"],
        taylor_order=system["taylor_order"],
    )
    ukf = run_oracle_ukf(
        data["z_obs"],
        data["x_true"],
        data["x0"],
        data["P0"],
        data["Q_true"],
        data["R_true"],
        propagator="expm",
        dt=system["dt"],
        taylor_order=system["taylor_order"],
    )
    for name, res in [("Oracle IEKF", iekf), ("Oracle UKF", ukf)]:
        rows.append(
            {
                "regime": "online",
                "method": name,
                "seed": seed,
                "armse_euclidean": res.armse_euclidean,
                "armse_component": res.armse_component,
                "median_rmse_euclidean": res.median_rmse_euclidean,
                "final_ale_q": 0.0,
                "final_ale_r": 0.0,
                "elapsed_sec": res.elapsed_sec,
                "failed": int(res.nan_detected),
            }
        )

    # Online M4. Keep only the pilot diagnostics when explicitly requested.
    m4_traces = {}
    for name in M4_VARIANTS:
        try:
            result = run_m4(name, data, dyn, online, actor_seed, trace=trace)
            metrics, re, aq, ar = m4_metrics(result, data)
        except (FloatingPointError, RuntimeError) as exc:
            metrics = {"failed": 1, "error_type": type(exc).__name__, "armse_euclidean": np.nan}
        else:
            metrics["failed"] = 0
            if trace:
                m4_traces[name] = (result, re, aq, ar)
        rows.append({"regime": "online", "method": name, "seed": seed, **metrics})

    for name in (*BASELINES, *CD_WINDOWS):
        res = run_classical(name, data, dyn)
        rows.append(
            {
                "regime": "online",
                "method": name,
                "seed": seed,
                "armse_euclidean": res.armse_euclidean,
                "armse_component": res.armse_component,
                "median_rmse_euclidean": res.median_rmse_euclidean,
                "final_ale_q": float(res.ale_Q_seq[-1])
                if res.ale_Q_seq is not None
                else float("nan"),
                "final_ale_r": float(res.ale_R_seq[-1])
                if res.ale_R_seq is not None
                else float("nan"),
                "elapsed_sec": res.elapsed_sec,
                "failed": int(res.nan_detected),
            }
        )

    if trace and len(m4_traces) == 2:
        tr_can, re_can, ale_q_can, ale_r_can = m4_traces["M4 (Cholesky+SGD)"]
        _, re_stab, ale_q_stab, ale_r_stab = m4_traces["M4 (LogDiag+Adam)"]
        err_m4 = (tr_can.online_eval.x_post - data["x_true"]).numpy()
        P_m4 = tr_can.online_eval.P_post.numpy()
        nees_m4 = compute_nees(err_m4, P_m4).mean(axis=0)
        assert tr_can.online_eval.innov_hist is not None and tr_can.online_eval.S_hist is not None
        nis_m4 = compute_nis(
            tr_can.online_eval.innov_hist.numpy(), tr_can.online_eval.S_hist.numpy()
        ).mean(axis=0)
        err_iekf = (iekf.x_post - data["x_true"]).numpy()
        nees_iekf = compute_nees(err_iekf, iekf.P_post.numpy()).mean(axis=0)
        assert iekf.innov_hist is not None and iekf.S_hist is not None
        nis_iekf = compute_nis(iekf.innov_hist.numpy(), iekf.S_hist.numpy()).mean(axis=0)
        start = 100 if online["seq_len"] > 125 else 0
        max_lag = min(25, online["seq_len"] - start - 1)
        lags, acf_m4 = innovation_acf(
            tr_can.online_eval.innov_hist[0, start:, 0].numpy(), max_lag=max_lag
        )
        _, acf_iekf = innovation_acf(iekf.innov_hist[0, start:, 0].numpy(), max_lag=max_lag)
        lo, hi = chi2_consistency_bounds(dim=3, n_runs=num_traj, confidence=0.95)
        traces = {
            "x_true_0": data["x_true"][0].numpy(),
            "z_obs_0": data["z_obs"][0].numpy(),
            "x_m4_0": tr_can.online_eval.x_post[0].numpy(),
            "P_m4_0": P_m4[0],
            "x_iekf_0": iekf.x_post[0].numpy(),
            "err_m4_mc": err_m4[:, :400, 0],
            "model_std_m4_x1": np.sqrt(P_m4[0, :400, 0, 0]),
            "rmse_iekf": iekf.rmse_euclidean_seq,
            "rmse_m4_can": re_can,
            "rmse_m4_stab": re_stab,
            "ale_q_m4_can": ale_q_can,
            "ale_r_m4_can": ale_r_can,
            "ale_q_m4_stab": ale_q_stab,
            "ale_r_m4_stab": ale_r_stab,
            "Q_diag_m4_can": np.diagonal(
                tr_can.online_eval.Q_hist.numpy(), axis1=-2, axis2=-1
            ).mean(axis=0),
            "R_diag_m4_can": np.diagonal(
                tr_can.online_eval.R_hist.numpy(), axis1=-2, axis2=-1
            ).mean(axis=0),
            "nees_m4": nees_m4,
            "nis_m4": nis_m4,
            "nees_iekf": nees_iekf,
            "nis_iekf": nis_iekf,
            "chi2_bounds": np.array([lo, hi]),
            "acf_lags": lags,
            "acf_m4": acf_m4,
            "acf_iekf": acf_iekf,
            "n_runs": np.array([num_traj]),
        }

    return {"rows": rows, "traces": traces}


def summarize_rows(raw_df):
    summary_rows = []
    for (regime, method), grp in raw_df.groupby(["regime", "method"], sort=False):
        failed = int(grp["failed"].sum())
        grp = grp[grp["failed"] == 0]
        s_eucl = summarize_seeds(grp["armse_euclidean"])
        s_comp = summarize_seeds(grp["armse_component"])
        s_med = summarize_seeds(grp["median_rmse_euclidean"])
        s_aq = summarize_seeds(grp["final_ale_q"].dropna())
        s_ar = summarize_seeds(grp["final_ale_r"].dropna())
        summary_rows.append(
            {
                "regime": regime,
                "method": method,
                "n_seeds": s_eucl["n"],
                "failed_seeds": failed,
                "armse_eucl_mean": s_eucl["mean"],
                "armse_eucl_std": s_eucl["std"],
                "armse_eucl_ci95_low": s_eucl["ci95_low"],
                "armse_eucl_ci95_high": s_eucl["ci95_high"],
                "armse_comp_mean": s_comp["mean"],
                "median_rmse_mean": s_med["mean"],
                "final_ale_q_mean": s_aq["mean"],
                "final_ale_r_mean": s_ar["mean"],
                "mean_elapsed_sec": float(grp["elapsed_sec"].mean()),
            }
        )
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lorenz unit-noise 5-seed benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--online-len", type=int)
    parser.add_argument("--online-traj", type=int)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config("unit_noise.yaml", args.config)
    if args.epochs is not None:
        config["offline"]["epochs"] = args.epochs
    if args.online_len is not None:
        config["online"]["seq_len"] = args.online_len
    if args.online_traj is not None:
        config["online"]["num_traj"] = args.online_traj
    seeds = config["system"]["seeds"]
    all_rows: List[Dict[str, Any]] = []
    curves_42: Dict[str, Any] = {}
    traces_42: Dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as pool:
        futs_off = {pool.submit(_run_offline_seed, s, config): ("off", s) for s in seeds}
        futs_on = {pool.submit(_run_online_seed, s, config): ("on", s) for s in seeds}
        for fut in as_completed({**futs_off, **futs_on}):
            kind, s = futs_off.get(fut) or futs_on[fut]
            out = fut.result()
            all_rows.extend(out["rows"])
            if kind == "off" and out["curves"]:
                curves_42 = out["curves"]
            if kind == "on" and out["traces"]:
                traces_42 = out["traces"]
            print(f"[DONE] {kind} seed={s}")

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(args.out_dir / "lorenz_unit_noise_raw.csv", index=False)

    summary_rows = summarize_rows(raw_df)
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(args.out_dir / "lorenz_unit_noise_summary.csv", index=False)
    save_json(
        summary_rows, args.out_dir / "lorenz_unit_noise_summary.json",
        allow_nan=False, sanitize_nonfinite=True,
    )

    if curves_42:
        curve_rows = []
        for mode, hist in curves_42.items():
            for ep, (tn, vn) in enumerate(zip(hist["train_nll"], hist["val_nll"]), start=1):
                curve_rows.append({"mode": mode, "epoch": ep, "train_nll": tn, "val_nll": vn})
        pd.DataFrame(curve_rows).to_csv(
            args.out_dir / "lorenz_offline_training_curves.csv", index=False
        )
    if traces_42:
        np.savez_compressed(args.out_dir / "lorenz_online_traces.npz", **traces_42)

    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()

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
    DEFAULT_SEEDS,
    generate_lorenz_dataset,
    make_lorenz_dynamics_fn,
    run_oracle_iekf,
    run_oracle_ukf,
    split_offline_dataset,
)
from akf.utils.io import save_json
from akf.utils.seed import set_seed


def _run_offline_seed(seed: int, epochs: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    set_seed(seed)
    data = generate_lorenz_dataset(num_traj=100, seq_len=100, q2=1.0, r2=1.0, seed=seed, dtype=torch.float64)
    splits = split_offline_dataset(data, 70, 15, 15)
    dyn = make_lorenz_dynamics_fn(detach_state=True)

    rows: List[Dict[str, Any]] = []
    curves: Dict[str, Dict[str, List[float]]] = {}

    # Oracle baselines on test split
    for name, fn in [("Oracle IEKF (offline test)", run_oracle_iekf), ("Oracle UKF (offline test)", run_oracle_ukf)]:
        res = fn(
            splits["test"]["z_obs"],
            splits["test"]["x_true"],
            splits["test"]["x0"],
            splits["test"]["P0"],
            splits["test"]["Q_true"],
            splits["test"]["R_true"],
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
    for mode, win in [("M1", None), ("M2", None), ("M3", 20)]:
        set_seed(seed)
        actor = CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode=mode,
            seq_len=100 if mode == "M1" else None,
            hidden_dims=(32, 32),
            parameterization="cholesky",
            init_scheme="unit_cov",
            backbone_gain=0.01,
            head_std=1e-3,
            eps=0.0,
        ).double()
        cfg = TrainingConfig(
            mode=mode,
            epochs=epochs,
            lr=0.01,
            window_size=win,
            optimizer="sgd",
            loss_reduction="sum",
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
        if tr.best_val_state_dict is not None:
            actor.load_state_dict(tr.best_val_state_dict)
        ev = trainer.evaluate(splits["test"]["z_obs"], splits["test"]["x0"], splits["test"]["P0"], dyn)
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


def _run_online_seed(seed: int, seq_len: int, num_traj: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    set_seed(seed)
    data = generate_lorenz_dataset(
        num_traj=num_traj, seq_len=seq_len, q2=1.0, r2=1.0, seed=seed, dtype=torch.float64
    )
    dyn = make_lorenz_dynamics_fn(detach_state=True)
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
        store_innovations=(seed == 42),
    )
    ukf = run_oracle_ukf(
        data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"]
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

    # 2. Online M4 Canonical (Cholesky + SGD)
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
    tr_can = NeuralAKFTrainer(
        actor_can,
        TrainingConfig(
            mode="M4", epochs=1, lr=0.01, window_size=5, optimizer="sgd", loss_reduction="sum"
        ),
    ).run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn, store_innovations=(seed == 42))
    assert tr_can.online_eval is not None
    re_can = compute_rmse_euclidean(tr_can.online_eval.x_post, data["x_true"])
    rc_can = compute_rmse_component(tr_can.online_eval.x_post, data["x_true"])
    ale_q_can = compute_ale(tr_can.online_eval.Q_hist, data["Q_true"])
    ale_r_can = compute_ale(tr_can.online_eval.R_hist, data["R_true"])
    rows.append(
        {
            "regime": "online",
            "method": "M4 (Cholesky+SGD)",
            "seed": seed,
            "armse_euclidean": compute_armse(re_can),
            "armse_component": compute_armse(rc_can),
            "median_rmse_euclidean": compute_median_rmse(re_can),
            "final_ale_q": float(ale_q_can[-1]),
            "final_ale_r": float(ale_r_can[-1]),
            "elapsed_sec": tr_can.elapsed_sec,
            "failed": int(tr_can.nan_detected),
        }
    )

    # 3. Online M4 Stabilized (log_diag + Adam + Joseph)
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
    tr_stab = NeuralAKFTrainer(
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
    ).run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn, store_innovations=(seed == 42))
    assert tr_stab.online_eval is not None
    re_stab = compute_rmse_euclidean(tr_stab.online_eval.x_post, data["x_true"])
    rc_stab = compute_rmse_component(tr_stab.online_eval.x_post, data["x_true"])
    ale_q_stab = compute_ale(tr_stab.online_eval.Q_hist, data["Q_true"])
    ale_r_stab = compute_ale(tr_stab.online_eval.R_hist, data["R_true"])
    rows.append(
        {
            "regime": "online",
            "method": "M4 (LogDiag+Adam)",
            "seed": seed,
            "armse_euclidean": compute_armse(re_stab),
            "armse_component": compute_armse(rc_stab),
            "median_rmse_euclidean": compute_median_rmse(re_stab),
            "final_ale_q": float(ale_q_stab[-1]),
            "final_ale_r": float(ale_r_stab[-1]),
            "elapsed_sec": tr_stab.elapsed_sec,
            "failed": int(tr_stab.nan_detected),
        }
    )

    # 4. Classical online adaptive baselines
    classical_calls = [
        ("SHAKF", lambda: run_shakf(data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"])),
        ("VBAKF", lambda: run_vbakf(data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"])),
        ("VBRAKF", lambda: run_vbrakf(data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"])),
        ("SCDAKF", lambda: run_cd_mle_akf("SCDAKF", data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"], window_size=5)),
        ("PSCDAKF", lambda: run_cd_mle_akf("PSCDAKF", data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"], window_size=10)),
        ("ICDAKF", lambda: run_cd_mle_akf("ICDAKF", data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"], window_size=5)),
        ("PICDAKF", lambda: run_cd_mle_akf("PICDAKF", data["z_obs"], data["x_true"], data["x0"], data["P0"], dyn, data["Q_true"], data["R_true"], window_size=5)),
    ]
    for name, fn in classical_calls:
        res = fn()
        rows.append(
            {
                "regime": "online",
                "method": name,
                "seed": seed,
                "armse_euclidean": res.armse_euclidean,
                "armse_component": res.armse_component,
                "median_rmse_euclidean": res.median_rmse_euclidean,
                "final_ale_q": float(res.ale_Q_seq[-1]) if res.ale_Q_seq is not None else float("nan"),
                "final_ale_r": float(res.ale_R_seq[-1]) if res.ale_R_seq is not None else float("nan"),
                "elapsed_sec": res.elapsed_sec,
                "failed": int(res.nan_detected),
            }
        )

    if seed == 42:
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
        lags, acf_m4 = innovation_acf(tr_can.online_eval.innov_hist[0, 100:, 0].numpy(), max_lag=25)
        _, acf_iekf = innovation_acf(iekf.innov_hist[0, 100:, 0].numpy(), max_lag=25)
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
            "Q_diag_m4_can": np.diagonal(tr_can.online_eval.Q_hist.numpy(), axis1=-2, axis2=-1).mean(axis=0),
            "R_diag_m4_can": np.diagonal(tr_can.online_eval.R_hist.numpy(), axis1=-2, axis2=-1).mean(axis=0),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lorenz unit-noise 5-seed benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--online-len", type=int, default=2000)
    parser.add_argument("--online-traj", type=int, default=100)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(DEFAULT_SEEDS)
    all_rows: List[Dict[str, Any]] = []
    curves_42: Dict[str, Any] = {}
    traces_42: Dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as pool:
        futs_off = {pool.submit(_run_offline_seed, s, args.epochs): ("off", s) for s in seeds}
        futs_on = {
            pool.submit(_run_online_seed, s, args.online_len, args.online_traj): ("on", s)
            for s in seeds
        }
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

    summary_rows = []
    for (regime, method), grp in raw_df.groupby(["regime", "method"], sort=False):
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
                "failed_seeds": int(grp["failed"].sum()),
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
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(args.out_dir / "lorenz_unit_noise_summary.csv", index=False)
    save_json(summary_rows, args.out_dir / "lorenz_unit_noise_summary.json")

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

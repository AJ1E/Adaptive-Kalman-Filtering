"""Quick Start: Unsupervised Neural-MLE Adaptive Kalman Filtering on the 3D Lorenz Attractor.

Runs in ~5 seconds on a standard CPU:
1. Generates 30 noisy 3D chaotic Lorenz trajectories (q^2 = 1.0, r^2 = 1.0, T = 300).
2. Evaluates Oracle IEKF (known Q, R), Mismatched EKF (10x wrong Q, R), VBAKF, and
   unsupervised online Neural-MLE AKF (M4, zero ground-truth labels).
3. Prints RMSE, covariance identification error (ALE), and saves a summary plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from akf import (
    CovarianceActor,
    NeuralAKFTrainer,
    TrainingConfig,
    compute_ale,
    compute_armse,
    compute_rmse_euclidean,
)
from akf.filters.classical_lorenz import run_vbakf
from akf.systems.lorenz import (
    generate_lorenz_dataset,
    make_lorenz_dynamics_fn,
    run_oracle_iekf,
)
from akf.utils.io import load_yaml
from akf.utils.plotting import PALETTE, apply_ieee_style
from akf.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick Start demo for Neural-MLE AKF on Lorenz.")
    parser.add_argument("--config", type=Path, help="YAML overrides for configs/lorenz/quickstart.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-traj", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--save-plot", type=Path)
    args = parser.parse_args()

    config = load_yaml(Path(__file__).resolve().parents[1] / "configs/lorenz/quickstart.yaml")
    system, online = config["system"], config["online_m4"]
    if args.config is not None:
        overrides = load_yaml(args.config)
        system.update(overrides.get("system", {}))
        online.update(overrides.get("online_m4", {}))
        if "save_plot" in overrides:
            config["save_plot"] = overrides["save_plot"]
    for key in ("seed", "num_traj", "seq_len"):
        if getattr(args, key) is None:
            setattr(args, key, int(system[key]))
    if args.save_plot is None:
        args.save_plot = Path(config.get("save_plot", "outputs/quickstart_lorenz.png"))
    dt, order = float(system["dt"]), int(system["taylor_order"])
    q2, r2 = float(system["q2"]), float(system["r2"])

    matplotlib.use("Agg")
    torch.set_num_threads(1)
    set_seed(args.seed)

    data = generate_lorenz_dataset(
        num_traj=args.num_traj,
        seq_len=args.seq_len,
        q2=q2,
        r2=r2,
        dt=dt,
        taylor_order=order,
        discretization=system["discretization"],
        seed=args.seed,
        dtype=torch.float64,
    )
    dynamics_fn = make_lorenz_dynamics_fn(dt=dt, order=order, detach_state=True)

    # 1. Oracle IEKF (reference filter with true Q, R)
    oracle = run_oracle_iekf(
        data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"],
        dt=dt, taylor_order=order,
    )

    # 2. Mismatched EKF (10x wrong Q, 0.1x wrong R, Joseph-stabilized)
    mismatched = run_oracle_iekf(
        data["z_obs"],
        data["x_true"],
        data["x0"],
        data["P0"],
        data["Q_true"] * 10.0,
        data["R_true"] * 0.1,
        dt=dt,
        taylor_order=order,
        joseph=True,
        symmetrize=True,
    )

    # 3. Classical online baseline: VBAKF (Huang et al., 2018)
    vbakf = run_vbakf(
        data["z_obs"],
        data["x_true"],
        data["x0"],
        data["P0"],
        dynamics_fn,
        Q_true=data["Q_true"],
        R_true=data["R_true"],
    )

    # 4. Unsupervised Online Neural-MLE AKF (M4)
    set_seed(args.seed)
    actor = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode=online["mode"],
        hidden_dims=online["hidden_dims"],
        parameterization=online["parameterization"],
        init_scheme=online["init_scheme"],
        backbone_gain=0.01,
        head_std=1e-3,
        init_q_scale=online["init_q_scale"],
        init_r_scale=online["init_r_scale"],
        eps=0.0,
    ).double()
    trainer = NeuralAKFTrainer(
        actor,
        TrainingConfig(
            mode=online["mode"],
            epochs=1,
            lr=online["lr"],
            window_size=online["window_size"],
            optimizer=online["optimizer"],
            joseph=online["joseph"],
            symmetrize=online["symmetrize"],
            loss_reduction="sum",
        ),
    )
    m4_train = trainer.run_online_m4(data["z_obs"], data["x0"], data["P0"], dynamics_fn)
    assert m4_train.online_eval is not None
    m4_rmse_seq = compute_rmse_euclidean(m4_train.online_eval.x_post, data["x_true"])
    m4_armse = compute_armse(m4_rmse_seq)
    m4_ale_q = compute_ale(m4_train.online_eval.Q_hist, data["Q_true"])
    m4_ale_r = compute_ale(m4_train.online_eval.R_hist, data["R_true"])

    print("=" * 68)
    print(f"Lorenz Quick Start (N={args.num_traj}, T={args.seq_len}, q^2={q2}, r^2={r2}, seed={args.seed})")
    print("=" * 68)
    print(f"{'Method':<28} {'ARMSE (Eucl.)':>14} {'Final ALE(Q)':>12} {'Final ALE(R)':>12}")
    print("-" * 68)
    print(f"{'Oracle IEKF (true Q, R)':<28} {oracle.armse_euclidean:>14.4f} {'0.0000':>12} {'0.0000':>12}")
    print(f"{'Mismatched EKF (10Q, 0.1R)':<28} {mismatched.armse_euclidean:>14.4f} {'1.0000':>12} {'1.0000':>12}")
    print(f"{'VBAKF (Huang et al., 2018)':<28} {vbakf.armse_euclidean:>14.4f} {'N/A':>12} {float(vbakf.ale_R_seq[-1]):>12.4f}")
    print(f"{'Neural-MLE AKF (M4 online)':<28} {m4_armse:>14.4f} {float(m4_ale_q[-1]):>12.4f} {float(m4_ale_r[-1]):>12.4f}")
    print("=" * 68)

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    t = np.arange(1, args.seq_len + 1) * dt
    axes[0].plot(t, oracle.rmse_euclidean_seq, color=PALETTE["oracle_iekf"], ls="--", label="Oracle IEKF")
    axes[0].plot(t, mismatched.rmse_euclidean_seq, color=PALETTE["kf_mis"], ls=":", label="Mismatched EKF")
    axes[0].plot(t, vbakf.rmse_euclidean_seq, color=PALETTE["vbakf"], ls="-.", label="VBAKF")
    axes[0].plot(t, m4_rmse_seq, color=PALETTE["m4"], lw=1.6, label="Neural-MLE AKF (M4)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Euclidean RMSE")
    axes[0].set_title("(a) Online State Estimation Error")
    axes[0].legend(loc="upper right")

    axes[1].plot(t, m4_ale_q, color=PALETTE["m2"], lw=1.5, label=r"$\mathrm{ALE}(Q)$")
    axes[1].plot(t, m4_ale_r, color=PALETTE["m4"], lw=1.5, ls="--", label=r"$\mathrm{ALE}(R)$")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"Covariance Error ($\log_{10}$ ALE)")
    axes[1].set_title("(b) Unsupervised Covariance Identification")
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    args.save_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save_plot, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved quickstart figure to: {args.save_plot}")


if __name__ == "__main__":
    main()

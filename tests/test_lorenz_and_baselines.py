"""Unit tests for the 3D Lorenz system, Oracle IEKF/UKF, and classical adaptive baselines."""

from __future__ import annotations

import pytest
import torch

from akf.filters.classical_lorenz import (
    _CD_COST_PENALTY,
    _cd_cost_term,
    run_cd_mle_akf,
    run_shakf,
    run_vbakf,
    run_vbrakf,
)
from akf.models.actor import CovarianceActor
from akf.systems.lorenz import (
    generate_lorenz_dataset,
    lorenz_F_expm,
    lorenz_F_taylor,
    lorenz_full_jacobian_taylor,
    make_lorenz_dynamics_fn,
    run_oracle_iekf,
    run_oracle_ukf,
    split_offline_dataset,
)
from akf.training.trainer import NeuralAKFTrainer, TrainingConfig


def test_lorenz_taylor5_matches_expm_and_full_jacobian() -> None:
    x = torch.tensor([[1.2, -3.4, 21.5], [-5.0, 2.0, 15.0]], dtype=torch.float64)
    F_exp = lorenz_F_expm(x, dt=0.02)
    F_tay = lorenz_F_taylor(x, dt=0.02, order=5)
    assert torch.allclose(F_exp, F_tay, atol=1e-4, rtol=1e-4)

    # Verify analytic full Jacobian against central finite differences
    _, J_analytic = lorenz_full_jacobian_taylor(x, dt=0.02, order=5)
    eps = 1e-7
    J_fd = torch.zeros_like(J_analytic)
    for col in range(3):
        xp = x.clone()
        xm = x.clone()
        xp[:, col] += eps
        xm[:, col] -= eps
        gp = torch.bmm(lorenz_F_taylor(xp, dt=0.02, order=5), xp.unsqueeze(-1)).squeeze(-1)
        gm = torch.bmm(lorenz_F_taylor(xm, dt=0.02, order=5), xm.unsqueeze(-1)).squeeze(-1)
        J_fd[:, :, col] = (gp - gm) / (2.0 * eps)
    assert torch.allclose(J_analytic, J_fd, atol=1e-6, rtol=1e-6)


def test_lorenz_dataset_reproducibility_and_split() -> None:
    d1 = generate_lorenz_dataset(num_traj=20, seq_len=30, q2=1.0, r2=1.0, seed=123)
    d2 = generate_lorenz_dataset(num_traj=20, seq_len=30, q2=1.0, r2=1.0, seed=123)
    assert torch.equal(d1["x_true"], d2["x_true"])
    assert torch.equal(d1["z_obs"], d2["z_obs"])
    splits = split_offline_dataset(d1, n_train=12, n_val=4, n_test=4)
    assert splits["train"]["z_obs"].shape == (12, 30, 3)
    assert splits["val"]["z_obs"].shape == (4, 30, 3)
    assert splits["test"]["z_obs"].shape == (4, 30, 3)


def test_oracle_iekf_and_ukf_beat_raw_observations() -> None:
    data = generate_lorenz_dataset(num_traj=15, seq_len=80, q2=1.0, r2=1.0, seed=42)
    iekf = run_oracle_iekf(
        data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"]
    )
    ukf = run_oracle_ukf(
        data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"]
    )
    # Raw observation Euclidean RMSE for r^2 = 1.0 in 3D is ~sqrt(3) ≈ 1.732
    assert not iekf.nan_detected and not ukf.nan_detected
    assert iekf.armse_euclidean < 1.55
    assert ukf.armse_euclidean < 1.55
    iekf_fj = run_oracle_iekf(
        data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"],
        linearization="full_jacobian", joseph=True, symmetrize=True,
    )
    ukf_t5 = run_oracle_ukf(
        data["z_obs"], data["x_true"], data["x0"], data["P0"], data["Q_true"], data["R_true"],
        propagator="taylor5",
    )
    assert not iekf_fj.nan_detected and not ukf_t5.nan_detected
    assert iekf_fj.armse_euclidean < 1.55 and ukf_t5.armse_euclidean < 1.55


@pytest.mark.parametrize("variant", ["SCDAKF", "PSCDAKF", "ICDAKF", "PICDAKF"])
def test_cd_mle_akf_variants_run_cleanly(variant: str) -> None:
    data = generate_lorenz_dataset(num_traj=4, seq_len=40, q2=1.0, r2=1.0, seed=42)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    res = run_cd_mle_akf(
        variant,
        data["z_obs"],
        data["x_true"],
        data["x0"],
        data["P0"],
        dyn,
        Q_true=data["Q_true"],
        R_true=data["R_true"],
        window_size=5,
    )
    assert not res.nan_detected
    assert res.armse_euclidean < 2.5
    assert res.extra["implementation_status"] == "verified_literature"


def test_shakf_vbakf_vbrakf_run_cleanly() -> None:
    data = generate_lorenz_dataset(num_traj=4, seq_len=40, q2=1.0, r2=1.0, seed=42)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    for fn in (run_shakf, run_vbakf, run_vbrakf):
        res = fn(
            data["z_obs"],
            data["x_true"],
            data["x0"],
            data["P0"],
            dyn,
            Q_true=data["Q_true"],
            R_true=data["R_true"],
        )
        assert not res.nan_detected
        assert res.armse_euclidean < 3.0
        if fn is run_shakf:
            # Verify R_est is NOT trapped at 1e-8 floor (ALE_R << 8.0)
            assert float(res.ale_R_seq[-1]) < 2.0



@pytest.mark.parametrize("init_q_scale,init_r_scale", [(0.01, 100.0), (100.0, 0.01)])
def test_baselines_honor_initial_covariance_scales(
    init_q_scale: float, init_r_scale: float
) -> None:
    data = generate_lorenz_dataset(num_traj=2, seq_len=2, q2=1.0, r2=1.0, seed=42)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    F1, _ = dyn(data["x0"].unsqueeze(0), 1)
    x_pred1 = torch.bmm(F1, data["x0"].view(1, 3, 1)).squeeze(-1)
    data["z_obs"][:, 0, :] = x_pred1.expand_as(data["z_obs"][:, 0, :])
    eye = torch.eye(3, dtype=torch.float64)
    common = {
        "z_obs": data["z_obs"],
        "x_true": data["x_true"],
        "x0": data["x0"],
        "P0": data["P0"],
        "dynamics_fn": dyn,
        "Q_true": data["Q_true"],
        "R_true": data["R_true"],
        "init_q_scale": init_q_scale,
        "init_r_scale": init_r_scale,
    }

    shakf = run_shakf(**common)
    assert not shakf.nan_detected
    assert torch.allclose(shakf.Q_hist[0, 0], eye * init_q_scale, atol=1e-12)
    assert torch.allclose(shakf.R_hist[0, 0], eye * init_r_scale, atol=1e-12)

    base_pred_cov = F1[0] @ data["P0"] @ F1[0].T
    base_pred_cov = 0.5 * (base_pred_cov + base_pred_cov.transpose(-1, -2))
    for fn in (run_vbakf, run_vbrakf):
        res = fn(**common, num_vb_iters=0)
        assert not res.nan_detected
        implied_q = res.P_post[0, 0] - base_pred_cov
        assert torch.allclose(implied_q, eye * init_q_scale, atol=1e-10)
        assert torch.allclose(res.R_hist[0, 0], eye * init_r_scale, atol=1e-10)

    for variant in ("PSCDAKF", "PICDAKF"):
        res = run_cd_mle_akf(variant, window_size=3, num_cd_cycles=1, **common)
        assert not res.nan_detected
        assert torch.allclose(res.Q_hist[0, 0], eye * init_q_scale, atol=1e-10)
        assert torch.allclose(res.R_hist[0, 0], eye * init_r_scale, atol=1e-10)


def test_cd_cost_term_penalizes_indefinite_innovation_covariance() -> None:
    innov = torch.ones((2, 3), dtype=torch.float64)
    S = torch.stack(
        [
            torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)),
            torch.eye(3, dtype=torch.float64),
        ]
    )
    # det(diag(-1, -1, 1)) = +1 > 0 yet the matrix is indefinite and must be rejected.
    assert float(torch.linalg.det(S[0])) > 0.0
    terms = _cd_cost_term(innov, S, cholesky_ok=False)
    assert terms[0].item() == _CD_COST_PENALTY
    assert torch.isfinite(terms[1]).item()
    assert terms[1].item() < _CD_COST_PENALTY


@pytest.mark.parametrize("seed", [42, 2025])
def test_multi_seed_m4_pipeline_bitwise_deterministic(seed: int) -> None:
    dyn = make_lorenz_dynamics_fn(detach_state=True)

    def _run() -> dict[str, torch.Tensor]:
        data = generate_lorenz_dataset(num_traj=2, seq_len=10, q2=1.0, r2=1.0, seed=seed)
        torch.manual_seed(seed)
        actor = CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode="M4",
            hidden_dims=(8, 8),
            parameterization="cholesky",
            init_scheme="scaled_cov",
            backbone_gain=0.01,
            head_std=1e-3,
            init_q_scale=0.25,
            init_r_scale=0.25,
            eps=0.0,
        ).double()
        trainer = NeuralAKFTrainer(
            actor,
            TrainingConfig(
                mode="M4",
                epochs=1,
                lr=0.01,
                window_size=4,
                optimizer="sgd",
                loss_reduction="sum",
                joseph=True,
                symmetrize=True,
            ),
        )
        res = trainer.run_online_m4(data["z_obs"], data["x0"], data["P0"], dyn)
        assert res.online_eval is not None
        ev = res.online_eval
        return {
            "z_obs": data["z_obs"],
            "x_true": data["x_true"],
            "x_post": ev.x_post,
            "P_post": ev.P_post,
            "Q_hist": ev.Q_hist,
            "R_hist": ev.R_hist,
            "r_hist": ev.r_hist,
        }

    first = _run()
    second = _run()
    for key, value in first.items():
        assert torch.equal(value, second[key]), f"Non-deterministic output in {key!r}"


def test_offline_training_flags_nonfinite_validation_as_no_checkpoint() -> None:
    data = generate_lorenz_dataset(num_traj=4, seq_len=12, q2=1.0, r2=1.0, seed=42)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    z_val = data["z_obs"][:2].clone()
    z_val[:, 0, 0] = float("nan")

    actor = CovarianceActor(
        mode="M2",
        obs_dim=3,
        state_dim=3,
        hidden_dims=(8,),
        parameterization="cholesky",
        init_q_scale=1.0,
        init_r_scale=1.0,
    ).double()
    trainer = NeuralAKFTrainer(
        actor,
        TrainingConfig(
            mode="M2",
            epochs=2,
            lr=1e-3,
            optimizer="sgd",
            eval_every=1,
            fail_on_invalid=False,
        ),
    )
    res = trainer.train(
        data["z_obs"][2:],
        data["x0"],
        data["P0"],
        dyn,
        z_val=z_val,
    )
    assert res.best_val_epoch is None
    assert res.best_val_state_dict is None

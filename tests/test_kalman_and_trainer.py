"""Unit tests for differentiable Kalman recursion, NLL, and M1–M4 trainer."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal

from akf.filters.kalman import (
    batched_kf_step,
    consistent_kf_step,
    gaussian_log_likelihood,
    kalman_predict,
    kalman_update,
)
from akf.models.actor import CovarianceActor
from akf.systems.lorenz import (
    generate_lorenz_dataset,
    make_lorenz_dynamics_fn,
    split_offline_dataset,
)
from akf.training.trainer import NeuralAKFTrainer, TrainingConfig


def test_gaussian_log_likelihood_matches_scipy() -> None:
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3))
    S_np = A @ A.T + np.eye(3)
    innov_np = rng.normal(size=(5, 3))

    r_torch, ok = gaussian_log_likelihood(
        torch.tensor(innov_np, dtype=torch.float64),
        torch.tensor(np.broadcast_to(S_np, (5, 3, 3)).copy(), dtype=torch.float64),
        include_const=True,
    )
    assert ok
    r_scipy = np.array([multivariate_normal.logpdf(e, mean=np.zeros(3), cov=S_np) for e in innov_np])
    np.testing.assert_allclose(r_torch.numpy(), r_scipy, rtol=1e-12, atol=1e-12)


def test_joseph_standard_and_consistent_step_agree() -> None:
    torch.manual_seed(1)
    B, n, m = 4, 3, 3
    x = torch.randn((B, n), dtype=torch.float64)
    A = torch.randn((B, n, n), dtype=torch.float64)
    P = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    F = torch.eye(n, dtype=torch.float64) + 0.05 * torch.randn((B, n, n), dtype=torch.float64)
    H = torch.eye(m, dtype=torch.float64)
    Q = torch.eye(n, dtype=torch.float64) * 0.5
    R = torch.eye(m, dtype=torch.float64) * 0.8
    z = torch.randn((B, m), dtype=torch.float64)

    s_std = batched_kf_step(x, P, z, F, H, Q, R, joseph=False, symmetrize=False)
    s_jos = batched_kf_step(x, P, z, F, H, Q, R, joseph=True, symmetrize=True)
    s_con = consistent_kf_step(x, P, z, F, H, Q, R)

    assert torch.allclose(s_std["x_post"], s_jos["x_post"], atol=1e-12)
    assert torch.allclose(s_std["P_post"], s_jos["P_post"], atol=1e-12)
    assert torch.allclose(s_std["x_post"], s_con["x_post"], atol=1e-12)
    assert torch.allclose(s_std["P_post"], s_con["P_post"], atol=1e-12)
    assert torch.allclose(s_std["r_k"], s_con["r_k"], atol=1e-12)


def test_kalman_predict_update_consistency() -> None:
    x = torch.ones((2, 3), dtype=torch.float64)
    P = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(2, -1, -1).clone()
    F = torch.eye(3, dtype=torch.float64)
    H = torch.eye(3, dtype=torch.float64)
    Q = torch.eye(3, dtype=torch.float64)
    R = torch.eye(3, dtype=torch.float64)
    z = torch.full((2, 3), 3.0, dtype=torch.float64)
    xp, Pp = kalman_predict(x, P, F, Q)
    x_post, P_post, innov, S, K, ok = kalman_update(xp, Pp, z, H, R, joseph=True)
    assert ok
    # P^- = 2I, R = I -> S = 3I, K = (2/3)I, x^+ = 1 + (2/3)*2 = 7/3, P^+ = (2/3)I
    assert torch.allclose(K, torch.eye(3, dtype=torch.float64) * (2.0 / 3.0), atol=1e-12)
    assert torch.allclose(x_post, torch.full((2, 3), 7.0 / 3.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(P_post, torch.eye(3, dtype=torch.float64) * (2.0 / 3.0), atol=1e-12)
    assert torch.allclose(innov, torch.full((2, 3), 2.0, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(S, torch.eye(3, dtype=torch.float64) * 3.0, atol=1e-12)


def test_non_spd_indefinite_innovation_cov_is_rejected() -> None:
    # Indefinite diag(-1, -1, 1) has positive determinant (+1) but is NOT SPD; must return NaN!
    innov = torch.ones((2, 3), dtype=torch.float64)
    S = torch.stack(
        [
            torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64)),
            torch.eye(3, dtype=torch.float64),
        ]
    )
    r_k, ok = gaussian_log_likelihood(innov, S)
    assert not ok
    assert torch.isnan(r_k[0]).item()
    assert torch.isfinite(r_k[1]).item()


def test_trainer_cosine_mean_consistent_and_qdim_guard() -> None:
    data = generate_lorenz_dataset(num_traj=6, seq_len=15, q2=1.0, r2=1.0, seed=42)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    actor = CovarianceActor(obs_dim=3, state_dim=3, mode="M2", hidden_dims=(8, 8)).double()
    cfg = TrainingConfig(
        mode="M2",
        epochs=2,
        lr=0.01,
        lr_schedule="cosine",
        loss_reduction="mean",
        solver="consistent",
        joseph=False,
        symmetrize=False,
    )
    res = NeuralAKFTrainer(actor, cfg).train(data["z_obs"], data["x0"], data["P0"], dyn)
    assert res.epochs_completed == 2
    assert not res.nan_detected

    bad_actor = CovarianceActor(obs_dim=3, state_dim=21, q_dim=18, mode="M2", hidden_dims=(8,))
    with pytest.raises(ValueError, match="q_dim"):
        NeuralAKFTrainer(bad_actor, TrainingConfig(mode="M2", epochs=1))


@pytest.mark.parametrize("mode,epochs,win,expected_updates", [
    ("M1", 3, None, 3),
    ("M2", 3, None, 3),
    ("M3", 2, 10, 4),
    ("M4", 1, 5, 4),
])
def test_trainer_m1_through_m4_update_counts(
    mode: str, epochs: int, win: int | None, expected_updates: int
) -> None:
    data = generate_lorenz_dataset(num_traj=10, seq_len=20, q2=1.0, r2=1.0, seed=42)
    splits = split_offline_dataset(data, n_train=6, n_val=2, n_test=2)
    dyn = make_lorenz_dynamics_fn(detach_state=True)

    actor = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode=mode,
        seq_len=20 if mode == "M1" else None,
        hidden_dims=(16, 16),
        parameterization="cholesky",
        init_scheme="unit_cov",
    ).double()
    cfg = TrainingConfig(
        mode=mode,
        epochs=epochs,
        lr=0.005,
        window_size=win,
        optimizer="adam",
        joseph=True,
        symmetrize=True,
    )
    trainer = NeuralAKFTrainer(actor, cfg)
    if mode == "M4":
        res = trainer.run_online_m4(splits["test"]["z_obs"], splits["test"]["x0"], splits["test"]["P0"], dyn)
        assert res.online_eval is not None
        assert res.online_eval.x_post.shape == (2, 20, 3)
    else:
        res = trainer.train(
            splits["train"]["z_obs"],
            splits["train"]["x0"],
            splits["train"]["P0"],
            dyn,
            z_val=splits["val"]["z_obs"],
        )
        assert res.best_val_state_dict is not None
        assert len(res.val_nll_history) == epochs
    assert res.num_updates == expected_updates
    assert not res.nan_detected

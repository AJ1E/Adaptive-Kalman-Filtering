"""Unit tests for differentiable Kalman recursion, NLL, and M1–M4 trainer."""

from __future__ import annotations

import math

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
from akf.models.covariance import is_positive_definite
from akf.systems.lorenz import (
    generate_lorenz_dataset,
    make_lorenz_dynamics_fn,
    split_offline_dataset,
)
from akf.training.trainer import EvalResult, NeuralAKFTrainer, TrainingConfig, TrainResult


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



def test_scalar_kf_closed_form_exact() -> None:
    x_prev = torch.tensor([[2.0]], dtype=torch.float64)
    P_prev = torch.tensor([[[1.5]]], dtype=torch.float64)
    F = torch.tensor([[1.2]], dtype=torch.float64)
    Q = torch.tensor([[0.3]], dtype=torch.float64)
    H = torch.tensor([[0.8]], dtype=torch.float64)
    R = torch.tensor([[0.5]], dtype=torch.float64)
    z = torch.tensor([[3.1]], dtype=torch.float64)

    f, q, h, r, x0, p0, z0 = 1.2, 0.3, 0.8, 0.5, 2.0, 1.5, 3.1
    x_pred = f * x0
    P_pred = f * f * p0 + q
    innov = z0 - h * x_pred
    S = h * h * P_pred + r
    K = P_pred * h / S
    x_post = x_pred + K * innov
    P_post = (1.0 - K * h) * P_pred
    r_k = -0.5 * (math.log(2.0 * math.pi) + math.log(S) + innov * innov / S)

    out = batched_kf_step(x_prev, P_prev, z, F, H, Q, R, joseph=False, symmetrize=False)
    np.testing.assert_allclose(out["x_pred"].item(), x_pred, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["P_pred"].item(), P_pred, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["innov"].item(), innov, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["S_k"].item(), S, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["K_k"].item(), K, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["x_post"].item(), x_post, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["P_post"].item(), P_post, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["r_k"].item(), r_k, rtol=1e-12, atol=1e-12)

    for out_alt in (
        batched_kf_step(x_prev, P_prev, z, F, H, Q, R, joseph=True, symmetrize=True),
        consistent_kf_step(x_prev, P_prev, z, F, H, Q, R, joseph=True, symmetrize=True),
    ):
        np.testing.assert_allclose(out_alt["x_post"].item(), x_post, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_alt["P_post"].item(), P_post, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_alt["r_k"].item(), r_k, rtol=1e-12, atol=1e-12)


def test_2d_linear_gaussian_kf_matches_numpy_reference() -> None:
    rng = np.random.default_rng(123)
    n, m, T = 2, 2, 10
    A0 = rng.normal(size=(n, n))
    P0_np = A0 @ A0.T + np.eye(n)
    x0_np = rng.normal(size=(n,))
    Bq = rng.normal(size=(n, n))
    Q_np = 0.1 * (Bq @ Bq.T) + 0.05 * np.eye(n)
    Br = rng.normal(size=(m, m))
    R_np = 0.1 * (Br @ Br.T) + 0.05 * np.eye(m)
    H_np = rng.normal(size=(m, n)) + 2.0 * np.eye(m, n)
    F_seq_np = np.stack([np.eye(n) + 0.1 * rng.normal(size=(n, n)) for _ in range(T)])
    z_np = rng.normal(size=(T, m))

    x_np, P_np = x0_np.copy(), P0_np.copy()
    xs_ref, Ps_ref, ll_ref = [], [], []
    for k in range(T):
        Fk = F_seq_np[k]
        x_pred = Fk @ x_np
        P_pred = Fk @ P_np @ Fk.T + Q_np
        innov = z_np[k] - H_np @ x_pred
        S = H_np @ P_pred @ H_np.T + R_np
        K = np.linalg.solve(S, H_np @ P_pred).T
        x_np = x_pred + K @ innov
        I_KH = np.eye(n) - K @ H_np
        P_np = I_KH @ P_pred @ I_KH.T + K @ R_np @ K.T
        P_np = 0.5 * (P_np + P_np.T)
        _, logdet = np.linalg.slogdet(S)
        quad = float(innov @ np.linalg.solve(S, innov))
        ll_ref.append(-0.5 * (m * math.log(2.0 * math.pi) + logdet + quad))
        xs_ref.append(x_np)
        Ps_ref.append(P_np)
    xs_ref = np.array(xs_ref)
    Ps_ref = np.array(Ps_ref)
    ll_ref_total = float(np.sum(ll_ref))

    x_t = torch.tensor(x0_np[None, :], dtype=torch.float64)
    P_t = torch.tensor(P0_np[None], dtype=torch.float64)
    F_t = torch.tensor(F_seq_np, dtype=torch.float64)
    H_t = torch.tensor(H_np, dtype=torch.float64)
    Q_t = torch.tensor(Q_np, dtype=torch.float64)
    R_t = torch.tensor(R_np, dtype=torch.float64)
    z_t = torch.tensor(z_np, dtype=torch.float64)

    xs_t, Ps_t, r_t = [], [], []
    for k in range(T):
        out = batched_kf_step(
            x_t, P_t, z_t[k : k + 1], F_t[k], H_t, Q_t, R_t, joseph=True, symmetrize=True
        )
        x_t, P_t = out["x_post"], out["P_post"]
        xs_t.append(x_t[0])
        Ps_t.append(P_t[0])
        r_t.append(out["r_k"][0])
    np.testing.assert_allclose(torch.stack(xs_t).numpy(), xs_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(torch.stack(Ps_t).numpy(), Ps_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(float(torch.stack(r_t).sum()), ll_ref_total, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("invalid_mode", ["singular", "indefinite"])
def test_mixed_valid_invalid_batch_non_contamination(invalid_mode: str) -> None:
    torch.manual_seed(3)
    B, n, m = 3, 3, 2
    x = torch.randn((B, n), dtype=torch.float64)
    A = torch.randn((B, n, n), dtype=torch.float64)
    P = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    F = torch.eye(n, dtype=torch.float64) + 0.1 * torch.randn((B, n, n), dtype=torch.float64)
    H = torch.eye(n, dtype=torch.float64)[:m].repeat(B, 1, 1)
    Q = torch.eye(n, dtype=torch.float64).repeat(B, 1, 1) * 0.2
    z = torch.randn((B, m), dtype=torch.float64)
    R = torch.eye(m, dtype=torch.float64).repeat(B, 1, 1)
    if invalid_mode == "singular":
        P[1] = 0.0
        Q[1] = 0.0
        R[1] = 0.0
    else:
        S_bad = H[1] @ P[1] @ H[1].transpose(-1, -2)
        R[1] = -S_bad - torch.eye(m, dtype=torch.float64)

    out = batched_kf_step(
        x, P, z, F, H, Q, R, joseph=True, symmetrize=True, fail_on_invalid=False
    )
    assert not out["cholesky_ok"]
    assert torch.isnan(out["x_post"][1]).all().item()
    assert torch.isnan(out["P_post"][1]).all().item()
    assert torch.isnan(out["r_k"][1]).item()
    for idx in (0, 2):
        single = batched_kf_step(
            x[idx : idx + 1],
            P[idx : idx + 1],
            z[idx : idx + 1],
            F[idx : idx + 1],
            H[idx : idx + 1],
            Q[idx : idx + 1],
            R[idx : idx + 1],
            joseph=True,
            symmetrize=True,
            fail_on_invalid=False,
        )
        assert torch.equal(out["x_post"][idx : idx + 1], single["x_post"])
        assert torch.equal(out["P_post"][idx : idx + 1], single["P_post"])
        assert torch.equal(out["r_k"][idx : idx + 1], single["r_k"])
    with pytest.raises(FloatingPointError):
        batched_kf_step(x, P, z, F, H, Q, R, joseph=True, symmetrize=True, fail_on_invalid=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper,lower", [(2.0, 1.0), (4.0, 0.5)])
def test_consistent_kf_step_rejects_asymmetric_innovation(dtype, upper, lower) -> None:
    # Both determinants are -1. The second lower triangle alone passes Cholesky.
    bad = torch.tensor([[1.0, upper], [lower, 1.0]], dtype=dtype)
    eye = torch.eye(2, dtype=dtype)
    zero = torch.zeros_like(eye)
    x = torch.zeros((2, 2), dtype=dtype)
    args = (x, eye.expand(2, -1, -1), x, eye, zero, zero, torch.stack([eye, bad]))
    out = consistent_kf_step(*args, fail_on_invalid=False)
    assert out["cholesky_ok"] is False
    assert torch.linalg.det(out["S_k"][1]).item() == -1.0
    for key in ("x_post", "P_post", "K_k", "r_k"):
        assert torch.isfinite(out[key][0]).all()
        assert torch.isnan(out[key][1]).all()
    with pytest.raises(FloatingPointError, match="trajectory=1"):
        consistent_kf_step(*args, fail_on_invalid=True)


def test_consistent_kf_step_detects_singular_system() -> None:
    x = torch.zeros((2, 2), dtype=torch.float64)
    P = torch.eye(2, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1)
    z = torch.ones((2, 2), dtype=torch.float64)
    F = torch.eye(2, dtype=torch.float64)
    H = torch.zeros((2, 2), dtype=torch.float64)
    Q = torch.eye(2, dtype=torch.float64) * 0.1
    R = torch.zeros((2, 2), dtype=torch.float64)

    out = consistent_kf_step(
        x, P, z, F, H, Q, R, joseph=True, symmetrize=True, fail_on_invalid=False
    )
    assert out["cholesky_ok"] is False
    assert torch.isnan(out["x_post"]).all().item()
    assert torch.isnan(out["P_post"]).all().item()
    assert torch.isnan(out["K_k"]).all().item()
    assert torch.isnan(out["r_k"]).all().item()
    with pytest.raises(FloatingPointError):
        consistent_kf_step(x, P, z, F, H, Q, R, joseph=True, symmetrize=True, fail_on_invalid=True)


@pytest.mark.parametrize("noise_scale", [1e-6, 1e4])
def test_extreme_noise_stress_preserves_spd_posterior(noise_scale: float) -> None:
    torch.manual_seed(0)
    B, n, m = 2, 3, 2
    A = torch.randn((B, n, n), dtype=torch.float64)
    P = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    x = torch.randn((B, n), dtype=torch.float64)
    F = torch.eye(n, dtype=torch.float64) + 0.1 * torch.randn((B, n, n), dtype=torch.float64)
    H = torch.randn((B, m, n), dtype=torch.float64)
    z = torch.randn((B, m), dtype=torch.float64)
    Q = torch.eye(n, dtype=torch.float64) * noise_scale
    R = torch.eye(m, dtype=torch.float64) * noise_scale

    out = batched_kf_step(x, P, z, F, H, Q, R, joseph=True, symmetrize=True)
    assert out["cholesky_ok"]
    assert torch.isfinite(out["x_post"]).all().item()
    assert is_positive_definite(out["P_post"])
    assert torch.allclose(out["P_post"], out["P_post"].transpose(-1, -2), atol=1e-12)



def test_singular_observation_matrix_update_equals_prediction() -> None:
    torch.manual_seed(11)
    B, n, m = 3, 3, 2
    A = torch.randn((B, n, n), dtype=torch.float64)
    P = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    x = torch.randn((B, n), dtype=torch.float64)
    F = torch.eye(n, dtype=torch.float64) + 0.1 * torch.randn((B, n, n), dtype=torch.float64)
    Q = torch.eye(n, dtype=torch.float64) * 0.1
    R = torch.eye(m, dtype=torch.float64) * 0.5
    z = torch.randn((B, m), dtype=torch.float64)
    H_zero = torch.zeros((m, n), dtype=torch.float64)

    out = batched_kf_step(x, P, z, F, H_zero, Q, R, joseph=True, symmetrize=True)
    assert out["cholesky_ok"]
    assert torch.allclose(out["K_k"], torch.zeros_like(out["K_k"]), atol=1e-15)
    assert torch.allclose(out["x_post"], out["x_pred"], atol=1e-14)
    assert torch.allclose(out["P_post"], out["P_pred"], atol=1e-14)


def test_rank_deficient_observation_matrix_equals_consistent_reduction() -> None:
    torch.manual_seed(4)
    B, n, m = 2, 3, 2
    A = torch.randn((B, n, n), dtype=torch.float64)
    P = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    x = torch.randn((B, n), dtype=torch.float64)
    F = torch.eye(n, dtype=torch.float64) + 0.05 * torch.randn((B, n, n), dtype=torch.float64)
    Q = torch.eye(n, dtype=torch.float64) * 0.1
    H_dup = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    z = torch.randn((B, m), dtype=torch.float64)
    out_dup = batched_kf_step(
        x, P, z, F, H_dup, Q, torch.eye(m, dtype=torch.float64), joseph=True, symmetrize=True
    )
    out_mean = batched_kf_step(
        x,
        P,
        z.mean(dim=-1, keepdim=True),
        F,
        H_dup[:1],
        Q,
        torch.tensor([[0.5]], dtype=torch.float64),
        joseph=True,
        symmetrize=True,
    )
    assert out_dup["cholesky_ok"] and out_mean["cholesky_ok"]
    assert torch.allclose(out_dup["x_post"], out_mean["x_post"], atol=1e-12)
    assert torch.allclose(out_dup["P_post"], out_mean["P_post"], atol=1e-12)
    null_dir = torch.tensor([1.0, -1.0], dtype=torch.float64)
    assert torch.allclose(
        out_dup["K_k"] @ null_dir, torch.zeros((B, n), dtype=torch.float64), atol=1e-12
    )


def test_batched_recursion_equals_independent_single_runs() -> None:
    torch.manual_seed(17)
    B, n, m, T = 4, 3, 2, 6
    A = torch.randn((B, n, n), dtype=torch.float64)
    P0 = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    x0 = torch.randn((B, n), dtype=torch.float64)
    F_seq = torch.eye(n, dtype=torch.float64).unsqueeze(0).unsqueeze(0) + 0.05 * torch.randn(
        (T, B, n, n), dtype=torch.float64
    )
    H_seq = torch.randn((T, B, m, n), dtype=torch.float64)
    Q = torch.eye(n, dtype=torch.float64) * 0.15
    R = torch.eye(m, dtype=torch.float64) * 0.4
    z = torch.randn((B, T, m), dtype=torch.float64)

    def _run(sel: slice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_curr, P_curr = x0[sel].clone(), P0[sel].clone()
        xs, Ps, rs = [], [], []
        for k in range(T):
            out = batched_kf_step(
                x_curr, P_curr, z[sel, k, :], F_seq[k, sel], H_seq[k, sel], Q, R,
                joseph=True, symmetrize=True,
            )
            x_curr, P_curr = out["x_post"], out["P_post"]
            xs.append(x_curr)
            Ps.append(P_curr)
            rs.append(out["r_k"])
        return torch.stack(xs, dim=1), torch.stack(Ps, dim=1), torch.stack(rs, dim=1)

    x_batch, P_batch, r_batch = _run(slice(0, B))
    for i in range(B):
        x_single, P_single, r_single = _run(slice(i, i + 1))
        assert torch.allclose(x_batch[i : i + 1], x_single, atol=1e-12)
        assert torch.allclose(P_batch[i : i + 1], P_single, atol=1e-12)
        assert torch.allclose(r_batch[i : i + 1], r_single, atol=1e-12)


def test_batched_kf_step_gradcheck_wrt_q_and_r() -> None:
    torch.manual_seed(5)
    B, n, m = 2, 2, 2
    A = torch.randn((B, n, n), dtype=torch.float64)
    P = A @ A.transpose(-1, -2) + torch.eye(n, dtype=torch.float64)
    x = torch.randn((B, n), dtype=torch.float64)
    F = torch.eye(n, dtype=torch.float64).unsqueeze(0).repeat(B, 1, 1)
    H = torch.eye(m, n, dtype=torch.float64).unsqueeze(0).repeat(B, 1, 1)
    z = torch.randn((B, m), dtype=torch.float64)
    Q0 = torch.eye(n, dtype=torch.float64) * 0.7 + torch.tensor(
        [[0.0, 0.1], [0.1, 0.0]], dtype=torch.float64
    )
    R0 = torch.eye(m, dtype=torch.float64) * 0.5 + torch.tensor(
        [[0.0, 0.05], [0.05, 0.0]], dtype=torch.float64
    )

    def _fn(Q_raw: torch.Tensor, R_raw: torch.Tensor) -> torch.Tensor:
        Q = 0.5 * (Q_raw + Q_raw.transpose(-1, -2))
        R = 0.5 * (R_raw + R_raw.transpose(-1, -2))
        out = batched_kf_step(x, P, z, F, H, Q, R, joseph=True, symmetrize=True)
        return out["r_k"]

    assert torch.autograd.gradcheck(
        _fn,
        (Q0.clone().requires_grad_(True), R0.clone().requires_grad_(True)),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_online_m4_is_strictly_causal() -> None:
    torch.manual_seed(9)
    data = generate_lorenz_dataset(num_traj=2, seq_len=12, q2=1.0, r2=1.0, seed=7)
    dyn = make_lorenz_dynamics_fn(detach_state=True)
    t_future = 5
    z_pert = data["z_obs"].clone()
    z_pert[:, t_future:, :] += 5.0 * torch.randn_like(z_pert[:, t_future:, :])

    def _run(z_seq: torch.Tensor) -> EvalResult:
        torch.manual_seed(123)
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
        res = trainer.run_online_m4(z_seq, data["x0"], data["P0"], dyn)
        assert res.online_eval is not None
        return res.online_eval

    e1 = _run(data["z_obs"])
    e2 = _run(z_pert)
    assert torch.equal(e1.x_post[:, :t_future], e2.x_post[:, :t_future])
    assert torch.equal(e1.P_post[:, :t_future], e2.P_post[:, :t_future])
    assert torch.equal(e1.Q_hist[:, :t_future], e2.Q_hist[:, :t_future])
    assert torch.equal(e1.R_hist[:, :t_future], e2.R_hist[:, :t_future])
    assert not torch.equal(e1.x_post[:, t_future:], e2.x_post[:, t_future:])


def test_validation_selection_depends_only_on_validation_observations() -> None:
    data = generate_lorenz_dataset(num_traj=8, seq_len=10, q2=1.0, r2=1.0, seed=11)
    splits = split_offline_dataset(data, n_train=4, n_val=2, n_test=2)
    dyn = make_lorenz_dynamics_fn(detach_state=True)

    def _run(z_val: torch.Tensor) -> TrainResult:
        torch.manual_seed(5)
        actor = CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode="M2",
            hidden_dims=(8, 8),
            parameterization="cholesky",
            init_scheme="unit_cov",
        ).double()
        cfg = TrainingConfig(
            mode="M2", epochs=3, lr=0.01, optimizer="adam", joseph=True, symmetrize=True
        )
        return NeuralAKFTrainer(actor, cfg).train(
            splits["train"]["z_obs"],
            splits["train"]["x0"],
            splits["train"]["P0"],
            dyn,
            z_val=z_val,
        )

    res_a = _run(splits["val"]["z_obs"])
    res_b = _run(splits["val"]["z_obs"])
    assert res_a.best_val_epoch is not None and res_a.best_val_epoch == res_b.best_val_epoch
    assert res_a.best_val_state_dict is not None and res_b.best_val_state_dict is not None
    assert res_a.val_nll_history == res_b.val_nll_history
    assert set(res_a.best_val_state_dict) == set(res_b.best_val_state_dict)
    for key, tensor in res_a.best_val_state_dict.items():
        assert torch.equal(tensor, res_b.best_val_state_dict[key])
    res_c = _run(splits["val"]["z_obs"] + 3.0)
    assert res_c.val_nll_history != res_a.val_nll_history

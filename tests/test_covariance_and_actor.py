"""Unit tests for SPD covariance parameterizations and CovarianceActor."""

from __future__ import annotations

import math

import pytest
import torch

from akf.models.actor import CovarianceActor
from akf.models.covariance import (
    ensure_spd,
    is_positive_definite,
    tril_size,
    vec_to_cholesky_cov,
    vec_to_diag_cov,
    vec_to_log_diag_cov,
)


def test_tril_size_and_validation() -> None:
    assert tril_size(1) == 1
    assert tril_size(3) == 6
    assert tril_size(21) == 231
    with pytest.raises(ValueError):
        tril_size(0)


def test_cholesky_cov_is_spd_and_differentiable() -> None:
    torch.manual_seed(0)
    vec = torch.randn((8, 6), dtype=torch.float64, requires_grad=True)
    cov, L = vec_to_cholesky_cov(vec, dim=3, eps=1e-6)
    assert cov.shape == (8, 3, 3)
    assert L.shape == (8, 3, 3)
    assert is_positive_definite(cov)
    assert torch.allclose(cov, L @ L.transpose(-1, -2), atol=1e-12)
    loss = cov.sum()
    loss.backward()
    assert vec.grad is not None and torch.isfinite(vec.grad).all()


@pytest.mark.parametrize("square", [True, False])
def test_diag_cov_is_spd(square: bool) -> None:
    vec = torch.tensor([[-5.0, 0.0, 3.0]], dtype=torch.float64, requires_grad=True)
    cov, L = vec_to_diag_cov(vec, dim=3, eps=1e-6, square=square)
    assert is_positive_definite(cov)
    assert torch.allclose(cov, L @ L.transpose(-1, -2), atol=1e-12)
    cov.sum().backward()
    assert vec.grad is not None and torch.isfinite(vec.grad).all()


def test_log_diag_cov_bounds_and_spd() -> None:
    vec = torch.tensor([[-100.0, 0.0, 100.0]], dtype=torch.float64, requires_grad=True)
    cov, _ = vec_to_log_diag_cov(vec, dim=3, log_bound=10.0)
    assert is_positive_definite(cov)
    diag = torch.diagonal(cov.detach(), dim1=-2, dim2=-1)
    assert float(diag.min()) > 1e-5
    assert float(diag.max()) < 1e5
    assert torch.allclose(diag[0, 1], torch.tensor(1.0, dtype=torch.float64), atol=1e-12)


def test_ensure_spd_repairs_asymmetry() -> None:
    mat = torch.tensor([[[1.0, 0.2], [0.0, 1.0]]], dtype=torch.float64)
    fixed = ensure_spd(mat, jitter=1e-5)
    assert is_positive_definite(fixed)


@pytest.mark.parametrize("param", ["cholesky", "diagonal_sq", "diagonal", "log_diag"])
def test_actor_init_scales_and_modes(param: str) -> None:
    torch.manual_seed(42)
    actor = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode="M4",
        hidden_dims=(32, 32),
        parameterization=param,
        init_scheme="scaled_cov",
        backbone_gain=0.01,
        head_std=0.0,
        init_q_scale=0.25,
        init_r_scale=2.0,
        eps=0.0,
    ).double()
    z = torch.randn((4, 3), dtype=torch.float64)
    Q, R = actor(z)
    assert Q.shape == (4, 3, 3) and R.shape == (4, 3, 3)
    assert is_positive_definite(Q) and is_positive_definite(R)
    assert torch.allclose(Q, torch.eye(3, dtype=torch.float64) * 0.25, atol=1e-5)
    assert torch.allclose(R, torch.eye(3, dtype=torch.float64) * 2.0, atol=1e-5)


def test_actor_m1_and_theoretical_param_count() -> None:
    actor = CovarianceActor(
        obs_dim=3, state_dim=3, mode="M1", seq_len=100, hidden_dims=(32, 32), parameterization="cholesky"
    )
    z_3d = torch.randn((5, 100, 3))
    Q, R = actor(z_3d)
    assert Q.shape == (5, 3, 3) and R.shape == (5, 3, 3)
    theo = actor.theoretical_param_count()
    assert theo["C_sum"] == actor.count_parameters()
    assert theo["C1"] == 301 * 32
    assert theo["C2"] == 33 * 32
    assert theo["C3"] == 33 * 6
    assert theo["C4"] == 33 * 6


def test_actor_no_hidden_layer_and_validation() -> None:
    actor = CovarianceActor(obs_dim=3, state_dim=3, mode="M2", hidden_dims=(), parameterization="cholesky")
    Q, R = actor(torch.randn((2, 3)))
    assert Q.shape == (2, 3, 3) and R.shape == (2, 3, 3)
    assert actor.count_parameters() == (3 + 1) * 6 * 2
    with pytest.raises(ValueError):
        CovarianceActor(obs_dim=3, state_dim=3, mode="M1", seq_len=None)
    with pytest.raises(ValueError):
        CovarianceActor(obs_dim=3, state_dim=3, mode="INVALID")



def test_covariance_mappings_gradcheck_float64() -> None:
    vec_chol = torch.tensor(
        [[0.2, -0.3, 0.4], [-0.1, 0.5, -0.2]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda v: vec_to_cholesky_cov(v, dim=2, eps=1e-6)[0],
        (vec_chol,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )

    vec_diag = torch.tensor(
        [[-1.0, 0.5, 2.0], [0.3, -0.7, 1.2]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda v: vec_to_diag_cov(v, dim=3, eps=1e-6, square=True)[0],
        (vec_diag,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )
    assert torch.autograd.gradcheck(
        lambda v: vec_to_diag_cov(v, dim=3, eps=1e-6, square=False)[0],
        (vec_diag,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )

    vec_log = torch.tensor(
        [[-1.0, 0.5, 2.0], [0.3, -0.7, 1.2]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda v: vec_to_log_diag_cov(v, dim=3, log_bound=10.0)[0],
        (vec_log,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    "parameterization,jitter,eps",
    [("cholesky", 1e-3, 1e-6), ("log_diag", 0.0, 0.0)],
)
@pytest.mark.parametrize("init_q_scale,init_r_scale", [(0.01, 100.0), (100.0, 0.01)])
def test_actor_arbitrary_init_scales_accuracy(
    parameterization: str,
    jitter: float,
    eps: float,
    init_q_scale: float,
    init_r_scale: float,
) -> None:
    actor = CovarianceActor(
        obs_dim=3,
        state_dim=3,
        mode="M4",
        hidden_dims=(8, 8),
        parameterization=parameterization,
        init_scheme="scaled_cov",
        backbone_gain=0.0,
        head_std=0.0,
        init_q_scale=init_q_scale,
        init_r_scale=init_r_scale,
        eps=eps,
        jitter=jitter,
    ).double()
    z = torch.randn((3, 3), dtype=torch.float64)
    Q, R = actor(z)
    eye = torch.eye(3, dtype=torch.float64)
    assert is_positive_definite(Q) and is_positive_definite(R)
    assert torch.allclose(Q, eye * init_q_scale, atol=1e-5, rtol=1e-5)
    assert torch.allclose(R, eye * init_r_scale, atol=1e-5, rtol=1e-5)
    assert torch.allclose(Q[0], Q[1], atol=1e-12)
    assert torch.allclose(R[0], R[2], atol=1e-12)


def test_actor_log_diag_unreachable_target_raises() -> None:
    with pytest.raises(ValueError, match="unreachable"):
        CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode="M4",
            hidden_dims=(8, 8),
            parameterization="log_diag",
            init_scheme="scaled_cov",
            init_q_scale=math.exp(10.0),
            init_r_scale=1.0,
            eps=0.0,
            log_bound=2.0,
        )
    with pytest.raises(ValueError, match="unreachable"):
        CovarianceActor(
            obs_dim=3,
            state_dim=3,
            mode="M4",
            hidden_dims=(8, 8),
            parameterization="log_diag",
            init_scheme="scaled_cov",
            init_q_scale=1.0,
            init_r_scale=math.exp(-10.0),
            eps=0.0,
            log_bound=2.0,
        )


def test_negative_eps_and_jitter_are_rejected() -> None:
    with pytest.raises(ValueError, match="eps"):
        CovarianceActor(obs_dim=3, state_dim=3, mode="M2", eps=-1e-6)
    with pytest.raises(ValueError, match="jitter"):
        CovarianceActor(obs_dim=3, state_dim=3, mode="M2", jitter=-1e-3)
    vec = torch.zeros((1, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="eps"):
        vec_to_cholesky_cov(vec, dim=2, eps=-1e-6)
    with pytest.raises(ValueError, match="jitter"):
        vec_to_cholesky_cov(vec, dim=2, jitter=-1e-3)
    with pytest.raises(ValueError, match="eps"):
        vec_to_diag_cov(vec, dim=3, eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        vec_to_log_diag_cov(vec, dim=3, eps=-1e-6)
    with pytest.raises(ValueError, match="eps"):
        vec_to_log_diag_cov(vec, dim=3, eps=float("nan"))

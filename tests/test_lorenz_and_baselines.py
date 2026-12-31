"""Unit tests for the 3D Lorenz system, Oracle IEKF/UKF, and classical adaptive baselines."""

from __future__ import annotations

import pytest
import torch

from akf.filters.classical_lorenz import run_cd_mle_akf, run_shakf, run_vbakf, run_vbrakf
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

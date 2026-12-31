"""Unit tests for the 21-state GNSS/INS mechanization, ESKF, neural filter, and baselines."""

from __future__ import annotations

import numpy as np
import pytest

from akf.filters.navigation_baselines import NavIAKF, NavPICDAKF, NavSHAKF, NavVBAKF
from akf.systems.navigation.causal_align import causal_coarse_align
from akf.systems.navigation.dataset import generate_synthetic_gins_dataset, split_imu_increment
from akf.systems.navigation.eskf import predict_error, update_error
from akf.systems.navigation.gins_runner import evaluate_navigation_errors, run
from akf.systems.navigation.navigation import (
    error_dynamics,
    noise_input_matrix,
    normal_gravity,
    observation_matrix,
    radii,
    skew,
)
from akf.systems.navigation.neural_gins import NeuralGINSFilter


def test_geodesy_and_matrix_shapes() -> None:
    rm, rn = radii(np.deg2rad(30.5))
    assert 6.3e6 < rm < rn < 6.4e6
    g = normal_gravity(np.deg2rad(30.5), 20.0)
    assert 9.78 < g < 9.82
    S = skew(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(S, -S.T)

    H = observation_matrix(np.eye(3), np.array([0.1, -0.2, 0.3]))
    G = noise_input_matrix(np.eye(3))
    Phi = error_dynamics(
        np.deg2rad(30.5), 20.0, np.array([5.0, 0.0, 0.0]), np.eye(3), np.array([0.0, 0.0, -9.8]), np.zeros(3), [3600.0] * 4
    )
    assert H.shape == (3, 21)
    assert G.shape == (21, 18)
    assert Phi.shape == (21, 21)


def test_eskf_predict_and_update_preserve_spd() -> None:
    x = np.zeros(21)
    P = np.eye(21) * 0.5
    Phi = np.zeros((21, 21))
    G = noise_input_matrix(np.eye(3))
    Qc = np.eye(18) * 1e-4
    xp, Pp = predict_error(x, P, Phi, G, Qc, dt=0.02)
    assert np.allclose(Pp, Pp.T)
    assert np.linalg.eigvalsh(Pp).min() > 0.0

    H = observation_matrix(np.eye(3), np.zeros(3))
    R = np.eye(3) * 0.25
    xu, Pu = update_error(xp, Pp, np.array([0.2, -0.1, 0.3]), H, R)
    assert np.allclose(Pu, Pu.T)
    assert np.linalg.eigvalsh(Pu).min() > 0.0
    assert np.isfinite(xu).all()


def test_split_imu_increment_exact_conservation() -> None:
    inc = np.array([0.01, -0.02, 0.03, 0.1, -0.05, -0.2])
    first, rest = split_imu_increment(1.0, 1.02, inc, 1.005)
    np.testing.assert_allclose(first + rest, inc, atol=1e-15)
    np.testing.assert_allclose(first, 0.25 * inc, atol=1e-15)


def test_synthetic_gins_kf_ref_vs_ins_and_neural_m4() -> None:
    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=50.0, imu_hz=25.0, gnss_hz=1.0, outage_window=(20.0, 30.0), seed=7
    )
    res_ins = run(imu, gnss, cfg, mode="ins", output_interval=0.5)
    res_ref = run(imu, gnss, cfg, mode="ref", output_interval=0.5, quality_max_m=5.0)
    err_ins = evaluate_navigation_errors(res_ins, truth)["rmse"]["pos_3d"]
    err_ref = evaluate_navigation_errors(res_ref, truth)["rmse"]["pos_3d"]
    assert np.isfinite(err_ref)
    assert err_ref < err_ins

    # Neural-MLE AKF (driving_18d trapezoidal & direct_21d + frozen evaluate)
    for q_mode, q_disc in [("driving_18d", "trapezoidal"), ("direct_21d", "endpoint")]:
        nf = NeuralGINSFilter(
            mode="M4",
            epochs=1,
            window=5,
            lr=0.005,
            parameterization="log_diag",
            q_mode=q_mode,
            q_discretization=q_disc,
            init_r_scale=0.16,
            output_interval=0.5,
            seed=7,
        )
        res_m4 = nf.fit(imu, gnss, cfg)[-1]
        err_m4 = evaluate_navigation_errors(res_m4, truth)["rmse"]["pos_3d"]
        assert np.isfinite(err_m4)
        assert nf.updates >= 1
        assert err_m4 < err_ins
        res_ev = nf.evaluate(imu, gnss, cfg)
        assert np.isfinite(evaluate_navigation_errors(res_ev, truth)["rmse"]["pos_3d"])


@pytest.mark.parametrize("adapter_cls", [NavSHAKF, NavIAKF, NavVBAKF, NavPICDAKF])
def test_navigation_classical_baselines_run_on_synthetic(adapter_cls) -> None:
    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=20.0, imu_hz=20.0, gnss_hz=1.0, outage_window=None, seed=11
    )
    adapter = adapter_cls()
    res = run(imu, gnss, cfg, mode="ref", adapter=adapter, segment_adaptive=True, output_interval=0.5)
    err = evaluate_navigation_errors(res, truth)["rmse"]["pos_3d"]
    assert np.isfinite(err)
    assert err < 50.0

    if adapter_cls is NavPICDAKF:
        alt = NavPICDAKF(ecdm_schedule="grouped_backtrack")
        res_alt = run(imu, gnss, cfg, mode="ref", adapter=alt, segment_adaptive=True, output_interval=0.5)
        assert np.isfinite(evaluate_navigation_errors(res_alt, truth)["rmse"]["pos_3d"])


def test_causal_coarse_alignment_without_truth() -> None:
    imu, gnss, _truth, cfg = generate_synthetic_gins_dataset(
        duration_s=20.0, imu_hz=25.0, gnss_hz=1.0, outage_window=None, seed=5
    )
    aligned = causal_coarse_align(imu, gnss, np.array(cfg["lever_body"]))
    assert aligned["baseline_m"] >= 5.0
    assert aligned["start_time"] > imu[0, 0]
    assert len(aligned["initial_position"]) == 3
    assert len(aligned["initial_velocity"]) == 3
    assert len(aligned["initial_attitude"]) == 3

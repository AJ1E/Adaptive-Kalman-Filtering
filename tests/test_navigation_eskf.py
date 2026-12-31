"""Unit tests for the 21-state GNSS/INS mechanization, ESKF, neural filter, and baselines."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from akf.filters.navigation_baselines import (
    DEFAULT_NAV_BLOCK_STD,
    NavIAKF,
    NavPICDAKF,
    NavSHAKF,
    NavVBAKF,
    make_block_q_diag,
)
from akf.systems.navigation.causal_align import causal_coarse_align
from akf.systems.navigation.dataset import generate_synthetic_gins_dataset, split_imu_increment
from akf.systems.navigation.eskf import predict_error, update_error
from akf.systems.navigation.gins_runner import (
    FilterAdapter,
    compute_segment_metrics,
    detect_gnss_outages,
    evaluate_navigation_errors,
    run,
)
from akf.systems.navigation.mechanization import ned_delta_to_geodetic, position_rate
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


@pytest.mark.parametrize("invalid", ["loss", "gradient"])
def test_neural_gins_skips_nonfinite_step(invalid: str) -> None:
    nf = NeuralGINSFilter()
    params = list(nf.actor.parameters())
    before = [p.detach().clone() for p in params]
    nf.p = params[0] * 2
    loss = sum(p.sum() for p in params)
    if invalid == "loss":
        loss = loss * float("nan")
    else:
        # Keep the forward pass finite and corrupt only the last parameter's gradient.
        params[-1].register_hook(lambda grad: torch.full_like(grad, float("inf")))
    nf.losses.append(loss)
    assert not nf.nan_detected
    nf._step()
    assert nf.nan_detected
    assert nf.skipped_updates == 1
    assert nf.updates == 0 and not nf.gradient_norms and not nf.optimizer.state
    assert not nf.losses and not nf.p.requires_grad
    for param, original in zip(params, before):
        assert param.grad is None
        assert torch.isfinite(param).all() and torch.equal(param, original)


def test_neural_gins_fit_reports_skipped_final_window_and_resets() -> None:
    imu, gnss, _, cfg = generate_synthetic_gins_dataset(
        duration_s=10.0, imu_hz=25.0, gnss_hz=1.0, outage_window=(4.0, 6.0), seed=7
    )
    nf = NeuralGINSFilter(window=20)
    hook = next(nf.actor.parameters()).register_hook(lambda grad: torch.full_like(grad, torch.nan))
    failed = nf.fit(imu, gnss, cfg)[-1]
    hook.remove()
    assert failed["nan_detected"] is True
    assert failed["skipped_updates"] == 1
    assert failed["completed_updates"] == 0
    healthy = nf.fit(imu, gnss, cfg)[-1]
    assert healthy["nan_detected"] is False
    assert healthy["skipped_updates"] == 0
    assert healthy["completed_updates"] == 1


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
        nf.nan_detected = True
        res_m4 = nf.fit(imu, gnss, cfg)[-1]
        assert not nf.nan_detected
        assert res_m4["nan_detected"] is False
        assert res_m4["skipped_updates"] == 0
        assert res_m4["completed_updates"] == nf.updates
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


# ---------------------------------------------------------------------------
# Track 4C: leak-free tuning primitives, outage detection, and segment metrics
# ---------------------------------------------------------------------------


def test_ned_delta_to_geodetic_matches_position_rate() -> None:
    position = np.array([np.deg2rad(30.5), np.deg2rad(114.4), 25.0])
    delta_ned = np.array([10.0, -20.0, 5.0])
    delta = ned_delta_to_geodetic(position, delta_ned)

    rm, rn = radii(position[0])
    expected = np.array(
        [
            delta_ned[0] / (rm + position[2]),
            delta_ned[1] / ((rn + position[2]) * np.cos(position[0])),
            -delta_ned[2],
        ]
    )
    np.testing.assert_allclose(delta, expected, rtol=1e-12)
    np.testing.assert_allclose(delta, position_rate(position, delta_ned), rtol=0.0, atol=0.0)

    # Sign convention used by closed-loop feedback: a positive NED error is removed by
    # subtracting the geodetic delta, and a positive down error lowers the height.
    corrected = position - ned_delta_to_geodetic(position, np.array([1.0, 0.0, 0.0]))
    assert corrected[0] < position[0]
    lowered = position + ned_delta_to_geodetic(position, np.array([0.0, 0.0, 2.0]))
    assert lowered[2] == pytest.approx(position[2] - 2.0, abs=1e-12)

    # First-order round trip: the applied NED delta is recovered from the geodetic delta.
    # A 10-20 m offset only perturbs the curvature radii at the ~1e-6 relative level.
    shifted = position + delta
    rm_s, rn_s = radii(shifted[0])
    recovered = np.array(
        [
            delta[0] * (rm_s + shifted[2]),
            delta[1] * (rn_s + shifted[2]) * np.cos(shifted[0]),
            -delta[2],
        ]
    )
    np.testing.assert_allclose(recovered, delta_ned, rtol=1e-5)


def test_filter_adapter_physical_misspecification_ladder() -> None:
    adapter = FilterAdapter(q_scale=100.0, r_scale=100.0)
    assert adapter.mismatch is False
    # No structural override: the physical Q_c is scaled inside the runner, R is scaled here.
    assert adapter.process(np.eye(18), 0.02, np.eye(21)) is None
    np.testing.assert_allclose(adapter.measurement(np.diag([0.1, 0.2, 0.3])), np.diag([10.0, 20.0, 30.0]))

    with pytest.raises(ValueError):
        FilterAdapter(q_scale=-1.0)
    with pytest.raises(ValueError):
        FilterAdapter(r_scale=0.0)

    legacy = FilterAdapter(mismatch=True)
    np.testing.assert_allclose(legacy.process(np.eye(18), 0.02), np.eye(21))
    np.testing.assert_allclose(legacy.measurement(np.diag([0.1, 0.2, 0.3])), np.eye(3))

    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=20.0, imu_hz=20.0, gnss_hz=1.0, outage_window=(8.0, 12.0), seed=13
    )
    res_ref = run(imu, gnss, cfg, mode="ref", output_interval=0.5)
    res_mis = run(
        imu, gnss, cfg, mode="ref", adapter=FilterAdapter(q_scale=100.0, r_scale=100.0), output_interval=0.5
    )
    err_ref = evaluate_navigation_errors(res_ref, truth)["rmse"]["pos_3d"]
    err_mis = evaluate_navigation_errors(res_mis, truth)["rmse"]["pos_3d"]
    assert np.isfinite(err_ref) and np.isfinite(err_mis)
    # A 100x Q/R miscalibration changes the estimate but keeps the run numerically valid.
    assert err_mis != pytest.approx(err_ref, rel=1e-6)
    assert res_mis["gnss_accepted"] == res_ref["gnss_accepted"] > 0


def test_make_block_q_diag_shapes_scaling_and_validation() -> None:
    q = make_block_q_diag()
    assert q.shape == (21,)
    np.testing.assert_allclose(q, np.square(np.repeat(DEFAULT_NAV_BLOCK_STD, 3)), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(make_block_q_diag(scale=10.0), 10.0 * q, rtol=1e-12)
    np.testing.assert_allclose(make_block_q_diag(scale=0.1), 0.1 * q, rtol=1e-12)

    # 7 block values are expanded 3x; 21 per-axis values are accepted verbatim.
    np.testing.assert_allclose(make_block_q_diag(np.arange(1.0, 8.0)), np.repeat(np.square(np.arange(1.0, 8.0)), 3))
    per_axis = np.linspace(1e-3, 2e-2, 21)
    np.testing.assert_allclose(make_block_q_diag(per_axis), np.square(per_axis))

    with pytest.raises(ValueError):
        make_block_q_diag(np.ones(8))
    with pytest.raises(ValueError):
        make_block_q_diag(np.r_[np.ones(6), -1.0])
    with pytest.raises(ValueError):
        make_block_q_diag(np.r_[np.ones(6), np.nan])
    with pytest.raises(ValueError):
        make_block_q_diag(scale=0.0)


@pytest.mark.parametrize("adapter_cls", [NavSHAKF, NavIAKF, NavVBAKF])
def test_vector_q0_initialization_scales_floor(adapter_cls) -> None:
    q_mult = 10.0
    q0 = make_block_q_diag(scale=q_mult)
    adapter = adapter_cls(q0=q0, r0=0.25)

    np.testing.assert_allclose(np.diag(adapter.segment_q), q0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.diag(adapter.segment_r), np.full(3, 0.25))
    # Vector q0 derives a scale-aware Q floor so tiny gyro-bias variances are not clamped.
    assert adapter.q_floor == pytest.approx(min(1e-9, 0.01 * float(np.min(q0))))
    assert adapter.cov_floor == pytest.approx(1e-9)

    # Scalar q0 keeps the legacy floor and an explicit q_floor always wins.
    scalar = adapter_cls(q0=1e-4, r0=0.25)
    assert scalar.q_floor == pytest.approx(1e-9)
    explicit = adapter_cls(q0=q0, r0=0.25, q_floor=1e-11)
    assert explicit.q_floor == pytest.approx(1e-11)

    with pytest.raises(ValueError):
        adapter_cls(q0=np.r_[q0[:20], -1.0])
    with pytest.raises(ValueError):
        adapter_cls(q0=np.ones(8))


def test_vector_q0_initialization_for_picdakf() -> None:
    q_mult = 0.1
    block_var = DEFAULT_NAV_BLOCK_STD**2 * q_mult
    adapter = NavPICDAKF(
        interval=5,
        ecdm_schedule="grouped_backtrack",
        init_log_q=np.log(block_var),
        init_log_r=np.log(0.25),
    )
    np.testing.assert_allclose(adapter.phi[:7], np.log(block_var))
    assert adapter.phi[7] == pytest.approx(np.log(0.25))

    q, r = adapter._covariances(adapter.phi)
    np.testing.assert_allclose(np.diag(q), make_block_q_diag(scale=q_mult), rtol=1e-12)
    np.testing.assert_allclose(np.diag(r), np.full(3, 0.25))

    # init_log_q is a 7-block vector (each block is expanded 3x inside _covariances).
    with pytest.raises(ValueError):
        NavPICDAKF(init_log_q=np.log(make_block_q_diag(scale=q_mult)))
    with pytest.raises(ValueError):
        NavPICDAKF(init_log_q=np.log(block_var), init_log_r=np.full(3, np.log(0.25)))


def test_vector_q0_baselines_run_on_synthetic() -> None:
    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=15.0, imu_hz=20.0, gnss_hz=1.0, outage_window=None, seed=17
    )
    adapters = [
        NavSHAKF(q0=make_block_q_diag(scale=10.0), r0=0.25),
        NavIAKF(q0=make_block_q_diag(scale=10.0), r0=0.05),
        NavVBAKF(q0=make_block_q_diag(scale=10.0), r0=0.25),
        NavPICDAKF(init_log_q=np.log(DEFAULT_NAV_BLOCK_STD**2 * 10.0), init_log_r=np.log(0.25)),
    ]
    for adapter in adapters:
        res = run(imu, gnss, cfg, mode="ref", adapter=adapter, segment_adaptive=True, output_interval=0.5)
        assert np.isfinite(evaluate_navigation_errors(res, truth)["rmse"]["pos_3d"])
        assert res["gnss_accepted"] > 0


def test_detect_gnss_outages_from_epoch_gaps() -> None:
    times = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 30.0])
    assert detect_gnss_outages(times, min_gap_s=5.0) == [(2.0, 10.0), (11.0, 30.0)]
    assert detect_gnss_outages(times, min_gap_s=10.0) == [(11.0, 30.0)]
    assert detect_gnss_outages(times, min_gap_s=100.0) == []
    assert detect_gnss_outages(np.array([]), min_gap_s=5.0) == []
    assert detect_gnss_outages(np.array([1.0]), min_gap_s=5.0) == []
    with pytest.raises(ValueError):
        detect_gnss_outages(times, min_gap_s=0.0)

    imu, gnss, _truth, _cfg = generate_synthetic_gins_dataset(
        duration_s=40.0, imu_hz=20.0, gnss_hz=1.0, outage_window=(20.0, 30.0), seed=19
    )
    outages = detect_gnss_outages(gnss[:, 0], min_gap_s=5.0)
    assert len(outages) == 1
    start, end = outages[0]
    assert start <= 20.0 < 30.0 <= end


def test_compute_segment_metrics_full_outage_recovery() -> None:
    eval_out = {
        "time": np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        "pos_err_norm": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    }
    seg = compute_segment_metrics(eval_out, [(2.0, 3.0)], recovery_sec=1.0)
    assert seg["pos_3d"] == pytest.approx(np.sqrt(np.mean(np.square(eval_out["pos_err_norm"]))))
    assert seg["peak_pos_3d"] == pytest.approx(6.0)
    assert seg["outage_pos_3d"] == pytest.approx(np.sqrt((9.0 + 16.0) / 2.0))
    assert seg["outage_peak_pos_3d"] == pytest.approx(4.0)
    # Recovery samples lie strictly after the outage window (no overlap).
    assert seg["recovery_pos_3d"] == pytest.approx(5.0)

    empty = compute_segment_metrics(eval_out, [(10.0, 20.0)], recovery_sec=5.0)
    assert np.isnan(empty["outage_pos_3d"]) and np.isnan(empty["outage_peak_pos_3d"])
    assert np.isnan(empty["recovery_pos_3d"])
    assert empty["pos_3d"] == pytest.approx(seg["pos_3d"])

    with pytest.raises(ValueError):
        compute_segment_metrics({"time": np.array([]), "pos_err_norm": np.array([])})
    with pytest.raises(ValueError):
        compute_segment_metrics({"time": np.array([0.0, 1.0]), "pos_err_norm": np.array([1.0])})
    with pytest.raises(ValueError):
        compute_segment_metrics(eval_out, [(2.0, 3.0)], recovery_sec=0.0)


def test_gnss_accept_reject_counters_and_elapsed() -> None:
    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=20.0, imu_hz=20.0, gnss_hz=1.0, outage_window=(8.0, 12.0), seed=23
    )
    n_epochs = len(gnss)
    assert n_epochs > 0

    res_ins = run(imu, gnss, cfg, mode="ins", output_interval=0.5)
    assert res_ins["gnss_accepted"] == 0 and res_ins["gnss_rejected"] == 0
    assert res_ins["elapsed_sec"] > 0.0

    res_open = run(imu, gnss, cfg, mode="ref", output_interval=0.5)
    assert res_open["gnss_accepted"] == n_epochs
    assert res_open["gnss_rejected"] == 0
    assert res_open["elapsed_sec"] > 0.0

    # A zero-metre gate rejects every epoch; the run still completes with finite errors.
    res_gated = run(imu, gnss, cfg, mode="ref", output_interval=0.5, quality_max_m=0.0)
    assert res_gated["gnss_accepted"] == 0
    assert res_gated["gnss_rejected"] == n_epochs
    assert np.isfinite(evaluate_navigation_errors(res_gated, truth)["rmse"]["pos_3d"])


def test_gnss_gate_rejects_nonfinite_and_nonpositive_std() -> None:
    imu, gnss, truth, cfg = generate_synthetic_gins_dataset(
        duration_s=15.0, imu_hz=20.0, gnss_hz=1.0, outage_window=(6.0, 9.0), seed=29
    )
    corrupted = gnss.copy()
    corrupted[0, 4:7] = [np.nan, 100.0, 100.0]
    corrupted[1, 4:7] = [-0.1, 0.5, 0.5]
    corrupted[2, 1] = np.nan

    res_ref = run(imu, corrupted, cfg, mode="ref", output_interval=0.5, quality_max_m=5.0)
    assert res_ref["gnss_rejected"] == 3
    assert res_ref["gnss_accepted"] == len(corrupted) - 3
    assert np.isfinite(evaluate_navigation_errors(res_ref, truth)["rmse"]["pos_3d"])

    neural = NeuralGINSFilter(
        mode="M4",
        epochs=1,
        window=5,
        lr=0.005,
        parameterization="log_diag",
        q_mode="direct_21d",
        init_r_scale=0.16,
        output_interval=0.5,
        quality_max_m=5.0,
        seed=42,
    )
    res_m4 = neural.fit(imu, corrupted, cfg)[-1]
    assert res_m4["gnss_rejected"] == 3
    assert res_m4["gnss_accepted"] == len(corrupted) - 3
    assert np.isfinite(evaluate_navigation_errors(res_m4, truth)["rmse"]["pos_3d"])

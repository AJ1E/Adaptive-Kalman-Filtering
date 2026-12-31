"""Position-only 21-state closed-loop GNSS/INS runner and 9-axis error evaluator."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from akf.systems.navigation.dataset import interpolate_truth, split_imu_increment
from akf.systems.navigation.eskf import predict_error, update_error
from akf.systems.navigation.mechanization import (
    NavigationState,
    mechanize,
    ned_delta_to_geodetic,
)
from akf.systems.navigation.navigation import (
    compensate_increment,
    error_dynamics,
    noise_input_matrix,
    observation_matrix,
    radii,
    wrap_angle_deg,
)


@dataclass
class FilterAdapter:
    """Adapter interface for overriding process/measurement covariances or updates.

    ``mismatch=True`` keeps the legacy extreme strawman (``Q_d = I_21``, ``R = I_3``)
    for traceability. ``q_scale``/``r_scale`` implement the physical
    mis-specification ladder: they scale the physically derived continuous-time
    ``Q_c`` and the receiver ``R`` without changing the model structure, so e.g.
    ``q_scale=100.0, r_scale=100.0`` is a realistic 100x miscalibration.
    """

    mismatch: bool = False
    q_scale: Optional[float] = None
    r_scale: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("q_scale", "r_scale"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be positive and finite when provided.")

    def process(self, qc: np.ndarray, dt: float, f: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        return np.eye(21) if self.mismatch else None

    def measurement(self, r: np.ndarray) -> np.ndarray:
        if self.mismatch:
            return np.eye(3)
        if self.r_scale is not None:
            return np.asarray(r, dtype=np.float64) * self.r_scale
        return r

    def update(
        self,
        x: np.ndarray,
        p: np.ndarray,
        z: np.ndarray,
        h: np.ndarray,
        r: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return update_error(x, p, z, h, r)


def sensor_std(cfg: Dict[str, Any]) -> np.ndarray:
    """Convert IMU bias/scale-factor 1-sigma specifications to SI units."""
    n = cfg["imu_noise"]
    # Unit conventions of the configuration block:
    # - gb_std in deg/h  -> rad/s          (deg2rad / 3600)
    # - ab_std in mGal   -> m/s^2          (1 mGal = 1e-5 m/s^2, hence ab_std * 1e-5)
    # - gs_std and as_std in ppm -> dimensionless (* 1e-6)
    return np.array(
        [
            np.deg2rad(n["gb_std"]) / 3600.0,
            n["ab_std"] * 1e-5,
            n["gs_std"] * 1e-6,
            n["as_std"] * 1e-6,
        ],
        dtype=np.float64,
    )


def initial_covariance(cfg: Dict[str, Any]) -> np.ndarray:
    """Construct the initial 21x21 diagonal error covariance ``P_0`` in SI units."""
    s = np.r_[
        cfg["position_std"],
        cfg["velocity_std"],
        np.deg2rad(cfg["attitude_std"]),
        np.repeat(sensor_std(cfg), 3),
    ]
    return np.diag(s * s)


def spectral_density(cfg: Dict[str, Any]) -> np.ndarray:
    """Construct the 18x18 continuous-time IMU noise spectral density matrix ``Q_c``."""
    n = cfg["imu_noise"]
    tau = n["corr_time"] * 3600.0
    a = np.array([n["vrw"] / 60.0, np.deg2rad(n["arw"]) / 60.0], dtype=np.float64)
    vals = np.r_[np.repeat(a * a, 3), np.repeat(2.0 * sensor_std(cfg) ** 2 / tau, 3)]
    return np.diag(vals)


def feedback(
    state: NavigationState, sensor: np.ndarray, dx: np.ndarray
) -> tuple[NavigationState, np.ndarray]:
    """Apply closed-loop error-state feedback to position, velocity, attitude, and IMU biases."""
    pos = state.position - ned_delta_to_geodetic(state.position, dx[:3])
    vel = state.velocity - dx[3:6]
    quat = (Rotation.from_rotvec(-dx[6:9]) * Rotation.from_quat(state.quaternion)).as_quat()
    return NavigationState(pos, vel, quat), sensor + dx[9:21]


def gnss_residual(
    state: NavigationState, gnss_llh: np.ndarray, lever: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute NED meter position innovation and 3x21 observation matrix ``H``."""
    lat, _, height = state.position
    rm, rn = radii(lat)
    diff = state.position - np.r_[np.deg2rad(gnss_llh[:2]), gnss_llh[2]]
    dr = np.array([rm + height, (rn + height) * np.cos(lat), -1.0], dtype=np.float64)
    cbn = Rotation.from_quat(state.quaternion).as_matrix()
    return dr * diff + cbn @ lever, observation_matrix(cbn, lever)


def run(
    imu: np.ndarray,
    gnss: np.ndarray,
    cfg: Dict[str, Any],
    mode: str = "ref",
    adapter: Any = None,
    output_interval: float = 1.0,
    segment_adaptive: bool = False,
    record_gnss: bool = False,
    quality_max_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Run closed-loop 21-state GNSS/INS strapdown navigation filtering."""
    if mode not in ("ins", "ref", "mis"):
        raise ValueError(f"Unknown mode: {mode!r}.")
    adapter = adapter or FilterAdapter(mode == "mis")
    if segment_adaptive and (mode == "ins" or not hasattr(adapter, "segment_update")):
        raise ValueError("segment_adaptive=True requires an adapter implementing segment_update.")

    t0, t1 = cfg["window"]
    p = np.array(cfg["initial_position"], dtype=np.float64)
    p[:2] = np.deg2rad(p[:2])
    state = NavigationState(
        p,
        np.array(cfg["initial_velocity"], dtype=np.float64),
        Rotation.from_euler("xyz", cfg["initial_attitude"], degrees=True).as_quat(),
    )
    sensor = np.zeros(12, dtype=np.float64)
    x = np.zeros(21, dtype=np.float64)
    cov = initial_covariance(cfg)
    qc = None if segment_adaptive else spectral_density(cfg)
    segment = np.eye(21, dtype=np.float64)
    last_gnss = t0
    last_g = np.zeros((21, 18), dtype=np.float64)
    tau = cfg["imu_noise"]["corr_time"] * 3600.0
    lever = np.array(cfg["lever_body"], dtype=np.float64)

    gi = int(np.searchsorted(gnss[:, 0], t0, side="right"))
    ii = int(np.searchsorted(imu[:, 0], t0, side="right"))
    if ii == 0:
        raise ValueError("Initial window time precedes IMU data.")

    prev_t = t0
    previous = imu[ii - 1, 1:7].copy()
    gnss_accepted = 0
    gnss_rejected = 0
    started = time.perf_counter()
    times, positions, velocities, quaternions, covariances = [], [], [], [], []
    gnss_times, gnss_positions, gnss_velocities, gnss_quaternions = [], [], [], []
    next_output = t0

    def record(t: float) -> None:
        times.append(t)
        positions.append(state.position.copy())
        velocities.append(state.velocity.copy())
        quaternions.append(state.quaternion.copy())
        if segment_adaptive:
            cov_display = segment @ cov @ segment.T
            covariances.append(np.diag(cov_display).copy())
        else:
            covariances.append(np.diag(cov).copy())

    record(t0)
    next_output += output_interval

    def propagate(raw: np.ndarray, dt: float) -> None:
        nonlocal state, previous, x, cov, segment, last_g
        corrected = np.r_[
            compensate_increment(raw[:3], sensor[:3], sensor[6:9], dt),
            compensate_increment(raw[3:], sensor[3:6], sensor[9:12], dt),
        ]
        if mode != "ins":
            cbn = Rotation.from_quat(state.quaternion).as_matrix()
            f = error_dynamics(
                state.position[0],
                state.position[2],
                state.velocity,
                cbn,
                corrected[3:] / dt,
                corrected[:3] / dt,
                [tau] * 4,
            )
            g = noise_input_matrix(cbn)
            # Sign-convention flip: ``error_dynamics`` models the attitude error as a
            # right rotation of the body frame, while ``observation_matrix`` uses
            # ``H = [I, 0, -[C l]_x, 0]``, i.e. the opposite rotation sense. Negating the
            # attitude block row and column of ``F`` and the attitude block row of ``G`` is a
            # similarity transform on the attitude subspace that maps the error state onto
            # the convention expected by ``H`` without changing the underlying physics.
            f[6:9, :] *= -1.0
            f[:, 6:9] *= -1.0
            g[6:9, :] *= -1.0
            last_g = g
            if segment_adaptive:
                if (
                    getattr(adapter, "q_discretization", "endpoint") == "trapezoidal"
                    and getattr(adapter, "_segment_start_g", None) is None
                ):
                    adapter._segment_start_g = g.copy()
                segment = (np.eye(21) + f * dt) @ segment
            else:
                qoverride = adapter.process(qc, dt, f)
                if qoverride is None:
                    qc_used = qc
                    q_scale = getattr(adapter, "q_scale", None)
                    if q_scale is not None and not getattr(adapter, "mismatch", False):
                        # Physical mis-specification ladder: scale the derived Q_c.
                        qc_used = qc * float(q_scale)
                    x, cov = predict_error(x, cov, f, g, qc_used, dt)
                else:
                    tr = np.eye(21) + f * dt
                    x = tr @ x
                    cov = tr @ cov @ tr.T + qoverride
                    cov = 0.5 * (cov + cov.T)
        state = mechanize(state, previous, corrected, dt)
        previous = corrected

    for row in imu[ii:]:
        end = row[0]
        if end > t1:
            break
        if end <= prev_t:
            continue
        raw = row[1:7].copy()
        if prev_t == t0 and imu[ii - 1, 0] < t0:
            raw *= (end - t0) / (end - imu[ii - 1, 0])
        start = prev_t
        while gi < len(gnss) and gnss[gi, 0] <= end:
            gt = gnss[gi, 0]
            if gt > start:
                if gt < end:
                    first, rest = split_imu_increment(start, end, raw, gt)
                    propagate(first, gt - start)
                    raw = rest
                else:
                    propagate(raw, end - start)
                    raw = np.zeros(6)
                start = gt
            if mode != "ins" and gt >= t0:
                accept = bool(np.all(np.isfinite(gnss[gi, 1:4])))
                if accept and gnss.shape[1] >= 7:
                    gnss_std = gnss[gi, 4:7]
                    if not (np.all(np.isfinite(gnss_std)) and np.all(gnss_std > 0.0)):
                        accept = False
                    elif quality_max_m is not None and float(np.max(gnss_std)) > quality_max_m:
                        accept = False
                if accept:
                    gnss_accepted += 1
                else:
                    gnss_rejected += 1
                if accept:
                    z, h = gnss_residual(state, gnss[gi, 1:4], lever)
                    if segment_adaptive:
                        if getattr(adapter, "accepts_noise_map", False):
                            x, cov = adapter.segment_update(
                                x, cov, z, h, segment, gt - last_gnss, last_g
                            )
                        else:
                            x, cov = adapter.segment_update(x, cov, z, h, segment, gt - last_gnss)
                        segment = np.eye(21, dtype=np.float64)
                        last_gnss = gt
                        if getattr(adapter, "q_discretization", "endpoint") == "trapezoidal":
                            adapter._segment_start_g = None
                    else:
                        r = adapter.measurement(np.diag(gnss[gi, 4:7] ** 2))
                        x, cov = adapter.update(x, cov, z, h, r)
                    state, sensor = feedback(state, sensor, x)
                    x.fill(0.0)
                    if record_gnss:
                        gnss_times.append(gt)
                        gnss_positions.append(state.position.copy())
                        gnss_velocities.append(state.velocity.copy())
                        gnss_quaternions.append(state.quaternion.copy())
            gi += 1
        if end > start:
            propagate(raw, end - start)
        prev_t = end
        if output_interval <= 0.0 or end >= next_output:
            record(end)
            if output_interval > 0.0:
                next_output += output_interval

    result: Dict[str, Any] = {
        "time": np.array(times),
        "position": np.array(positions),
        "velocity": np.array(velocities),
        "quaternion": np.array(quaternions),
        "covariance_diagonal": np.array(covariances),
        "sensor": sensor,
        "gnss_accepted": gnss_accepted,
        "gnss_rejected": gnss_rejected,
        "elapsed_sec": float(time.perf_counter() - started),
    }
    if record_gnss:
        result["gnss_time"] = np.array(gnss_times)
        result["gnss_position"] = np.array(gnss_positions).reshape(-1, 3)
        result["gnss_velocity"] = np.array(gnss_velocities).reshape(-1, 3)
        result["gnss_quaternion"] = np.array(gnss_quaternions).reshape(-1, 4)
    return result


def evaluate_navigation_errors(
    result: Dict[str, Any], truth: np.ndarray
) -> Dict[str, Any]:
    """Compute 9-axis NED position (m), velocity (m/s), and attitude (deg) errors against truth."""
    times = result["time"]
    t_min, t_max = float(truth[0, 1]), float(truth[-1, 1])
    mask = (times >= t_min) & (times <= t_max)
    eval_t = times[mask]
    ref = interpolate_truth(truth, eval_t)

    est_pos = result["position"][mask]
    est_vel = result["velocity"][mask]
    est_quat = result["quaternion"][mask]
    est_att = Rotation.from_quat(est_quat).as_euler("xyz", degrees=True)

    # Convert geodetic position difference to local NED meters
    lat_ref = np.deg2rad(ref[:, 0])
    lon_ref = np.deg2rad(ref[:, 1])
    h_ref = ref[:, 2]
    rm, rn = radii(lat_ref)
    err_pos = np.column_stack(
        [
            (est_pos[:, 0] - lat_ref) * (rm + h_ref),
            (est_pos[:, 1] - lon_ref) * (rn + h_ref) * np.cos(lat_ref),
            -(est_pos[:, 2] - h_ref),
        ]
    )
    err_vel = est_vel - ref[:, 3:6]
    err_att = wrap_angle_deg(est_att - ref[:, 6:9])

    pos_rmse = np.sqrt(np.mean(err_pos ** 2, axis=0))
    vel_rmse = np.sqrt(np.mean(err_vel ** 2, axis=0))
    att_rmse = np.sqrt(np.mean(err_att ** 2, axis=0))
    pos_3d_rmse = float(np.sqrt(np.sum(pos_rmse ** 2)))
    pos_err_norm = np.linalg.norm(err_pos, axis=1)

    return {
        "time": eval_t,
        "err_pos_ned": err_pos,
        "err_vel_ned": err_vel,
        "err_att_deg": err_att,
        "pos_err_norm": pos_err_norm,
        "rmse": {
            "pos_n": float(pos_rmse[0]),
            "pos_e": float(pos_rmse[1]),
            "pos_d": float(pos_rmse[2]),
            "pos_3d": pos_3d_rmse,
            "vel_n": float(vel_rmse[0]),
            "vel_e": float(vel_rmse[1]),
            "vel_d": float(vel_rmse[2]),
            "roll": float(att_rmse[0]),
            "pitch": float(att_rmse[1]),
            "yaw": float(att_rmse[2]),
        },
    }


def detect_gnss_outages(gnss_times: np.ndarray, min_gap_s: float = 5.0) -> list[tuple[float, float]]:
    """Derive outage windows ``(t_start, t_end)`` directly from gaps in GNSS epochs."""
    if not np.isfinite(min_gap_s) or min_gap_s <= 0.0:
        raise ValueError("min_gap_s must be positive and finite.")
    times = np.asarray(gnss_times, dtype=np.float64).reshape(-1)
    if times.size < 2:
        return []
    gaps = np.diff(times)
    return [
        (float(times[i]), float(times[i + 1]))
        for i in np.flatnonzero(gaps >= min_gap_s)
    ]


def compute_segment_metrics(
    eval_out: Dict[str, Any],
    outage_windows: Sequence[Tuple[float, float]] = (),
    recovery_sec: float = 20.0,
) -> Dict[str, float]:
    """Compute full-trajectory, outage-window, and post-outage recovery 3D position metrics.

    ``outage_windows`` holds ``(t_start, t_end)`` pairs; recovery samples are taken in
    ``(t_end, t_end + recovery_sec]`` so they never overlap the outage samples. Metrics
    without samples are reported as ``nan``.
    """
    if not np.isfinite(recovery_sec) or recovery_sec <= 0.0:
        raise ValueError("recovery_sec must be positive and finite.")
    times = np.asarray(eval_out["time"], dtype=np.float64).reshape(-1)
    norm = np.asarray(eval_out["pos_err_norm"], dtype=np.float64).reshape(-1)
    if times.size == 0 or norm.size != times.size:
        raise ValueError("eval_out must provide aligned non-empty 'time' and 'pos_err_norm'.")

    def rmse(mask: np.ndarray) -> float:
        return float(np.sqrt(np.mean(norm[mask] ** 2))) if np.any(mask) else float("nan")

    def peak(mask: np.ndarray) -> float:
        return float(np.max(norm[mask])) if np.any(mask) else float("nan")

    full = np.ones(times.shape, dtype=bool)
    outage = np.zeros(times.shape, dtype=bool)
    recovery = np.zeros(times.shape, dtype=bool)
    for start, end in outage_windows:
        outage |= (times >= float(start)) & (times <= float(end))
        recovery |= (times > float(end)) & (times <= float(end) + recovery_sec)
    recovery &= ~outage

    return {
        "pos_3d": rmse(full),
        "peak_pos_3d": peak(full),
        "outage_pos_3d": rmse(outage),
        "outage_peak_pos_3d": peak(outage),
        "recovery_pos_3d": rmse(recovery),
    }

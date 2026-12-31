"""GNSS/INS data I/O, truth interpolation, auditing, and synthetic trajectory generation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from akf.systems.navigation.mechanization import position_rate
from akf.systems.navigation.navigation import earth_rates, normal_gravity, radii


def load_numeric(path: str | Path, columns: int) -> np.ndarray:
    """Load whitespace-delimited numeric navigation text files with column validation."""
    data = np.loadtxt(Path(path), dtype=np.float64, ndmin=2)
    if data.shape[1] != columns or data.shape[0] == 0:
        raise ValueError(f"{path}: expected nonempty {columns}-column data, got {data.shape}.")
    return data


def interpolate_truth(
    truth: np.ndarray,
    times: np.ndarray,
    duplicate_policy: str = "last",
) -> np.ndarray:
    """Interpolate 11-column ``truth.nav`` onto evaluation timestamps without extrapolation.

    Columns: ``[week, sec, lat_deg, lon_deg, h_m, vN, vE, vD, roll_deg, pitch_deg, yaw_deg]``.
    Heading is unwrapped prior to linear interpolation.
    """
    a = np.asarray(truth, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 11 or len(a) < 2 or not np.all(np.isfinite(a)):
        raise ValueError("truth must be a finite, nonempty 11-column array.")
    if not np.all(np.isfinite(t)) or np.any(np.diff(a[:, 1]) < 0):
        raise ValueError("times must be finite and truth must be time-ordered.")
    if duplicate_policy not in ("first", "last"):
        raise ValueError("duplicate_policy must be 'first' or 'last'.")
    if duplicate_policy == "last":
        keep = np.r_[a[1:, 1] != a[:-1, 1], True]
    else:
        keep = np.r_[True, a[1:, 1] != a[:-1, 1]]
    a = a[keep].copy()
    if len(a) < 2 or np.any(t < a[0, 1]) or np.any(t > a[-1, 1]):
        raise ValueError("At least two distinct truth timestamps and no extrapolation required.")
    a[:, 10] = np.rad2deg(np.unwrap(np.deg2rad(a[:, 10])))
    return np.stack([np.interp(t, a[:, 1], a[:, i]) for i in range(2, 11)], axis=-1)


def split_imu_increment(
    start_time: float,
    end_time: float,
    increment: np.ndarray,
    split_time: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split an IMU increment linearly at an interior GNSS measurement timestamp."""
    increment = np.asarray(increment, dtype=np.float64)
    if increment.shape != (6,) or not np.all(np.isfinite(increment)):
        raise ValueError("increment must contain six finite values.")
    if not np.all(np.isfinite([start_time, end_time, split_time])) or not (
        start_time < split_time < end_time
    ):
        raise ValueError("split_time must lie strictly inside (start_time, end_time).")
    fraction = (split_time - start_time) / (end_time - start_time)
    first = fraction * increment
    return first, increment - first


def audit_numeric(
    path: str | Path,
    columns: int,
    time_column: int = 0,
    position_columns: Optional[list[int]] = None,
    outage_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute SHA-256 digest, duration, monotonicity, and gap audit for a navigation file."""
    path = Path(path)
    data = load_numeric(path, columns)
    t = data[:, time_column]
    finite = np.isfinite(data)
    valid_t = t[np.isfinite(t)]
    dt = np.diff(valid_t)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    report: Dict[str, Any] = {
        "path": str(path.name),
        "sha256": h.hexdigest(),
        "rows": int(len(data)),
        "columns": int(columns),
        "nonfinite_values": int((~finite).sum()),
        "time_start": float(valid_t[0]),
        "time_end": float(valid_t[-1]),
        "duration_s": float(valid_t[-1] - valid_t[0]),
        "nonincreasing_time_steps": int(np.sum(dt <= 0)),
    }
    if position_columns is not None:
        report["position_min"] = np.nanmin(data[:, position_columns], axis=0).tolist()
        report["position_max"] = np.nanmax(data[:, position_columns], axis=0).tolist()
    if outage_threshold is not None:
        idx = np.flatnonzero(dt > outage_threshold)
        report["gaps"] = [
            {
                "last_before": float(valid_t[i]),
                "first_after": float(valid_t[i + 1]),
                "gap_seconds": float(dt[i]),
            }
            for i in idx
        ]
    return report


def generate_synthetic_gins_dataset(
    duration_s: float = 120.0,
    imu_hz: float = 50.0,
    gnss_hz: float = 1.0,
    outage_window: Optional[Tuple[float, float]] = (50.0, 70.0),
    gnss_pos_std_m: Tuple[float, float, float] = (0.35, 0.35, 0.55),
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate a self-contained synthetic vehicle GNSS/INS dataset with optional GNSS outage.

    Produces ``(imu, gnss, truth, cfg)`` using the exact same column conventions as
    the public i2Nav-WHU KF-GINS benchmarks so users can run the entire 21-state
    navigation pipeline out of the box without downloading external datasets.

    Note:
        The returned ``cfg`` uses known-state initialization (taken from ``truth[1]``)
        with explicit prior uncertainties, mirroring standard known-PVA navigation
        benchmarks (e.g., i2Nav D1–D3). For zero-truth initialization from IMU + GNSS
        alone, pass the generated arrays to ``causal_coarse_align``.

    Args:
        duration_s: Total trajectory duration in seconds.
        imu_hz: IMU sampling rate in Hz (default 50 Hz for fast CPU benchmarks).
        gnss_hz: GNSS position update rate in Hz.
        outage_window: Optional ``(t_start, t_end)`` GNSS outage interval in seconds.
        gnss_pos_std_m: True 1-sigma GNSS position noise ``[N, E, D]`` in meters.
        seed: Random seed.

    Returns:
        Tuple ``(imu, gnss, truth, cfg)``.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / float(imu_hz)
    n_steps = int(round(duration_s * imu_hz)) + 1
    times = np.arange(n_steps, dtype=np.float64) * dt

    # Smooth figure-8 / curved ground vehicle trajectory in NED around (30.5 N, 114.4 E)
    lat0_deg, lon0_deg, h0 = 30.50, 114.40, 25.0
    lat0, lon0 = np.deg2rad(lat0_deg), np.deg2rad(lon0_deg)

    # Analytic smooth velocity profile (m/s)
    omega = 2.0 * np.pi / 80.0
    speed_base = 10.0
    heading = 0.8 * np.sin(omega * times) + 0.015 * times
    heading_rate = 0.8 * omega * np.cos(omega * times) + 0.015
    speed = speed_base + 2.0 * np.sin(0.5 * omega * times)
    speed_dot = 2.0 * 0.5 * omega * np.cos(0.5 * omega * times)

    vn = speed * np.cos(heading)
    ve = speed * np.sin(heading)
    vd = 0.15 * np.sin(omega * times)
    an = speed_dot * np.cos(heading) - speed * np.sin(heading) * heading_rate
    ae = speed_dot * np.sin(heading) + speed * np.cos(heading) * heading_rate
    ad = 0.15 * omega * np.cos(omega * times)

    # Integrate true geodetic position
    pos_lat = np.empty(n_steps, dtype=np.float64)
    pos_lon = np.empty(n_steps, dtype=np.float64)
    pos_h = np.empty(n_steps, dtype=np.float64)
    pos_lat[0], pos_lon[0], pos_h[0] = lat0, lon0, h0
    for i in range(1, n_steps):
        p_prev = np.array([pos_lat[i - 1], pos_lon[i - 1], pos_h[i - 1]])
        v_mid = np.array(
            [0.5 * (vn[i - 1] + vn[i]), 0.5 * (ve[i - 1] + ve[i]), 0.5 * (vd[i - 1] + vd[i])]
        )
        dp = position_rate(p_prev, v_mid) * dt
        pos_lat[i] = pos_lat[i - 1] + dp[0]
        pos_lon[i] = pos_lon[i - 1] + dp[1]
        pos_h[i] = pos_h[i - 1] + dp[2]

    # Small realistic roll/pitch + heading attitude
    roll = np.deg2rad(1.2 * np.sin(omega * times))
    pitch = np.deg2rad(0.6 * np.cos(0.5 * omega * times))
    yaw = heading

    # True constant IMU biases (within ADIS16465-class spec)
    true_bg = np.deg2rad(np.array([15.0, -12.0, 20.0])) / 3600.0  # rad/s
    true_ba = np.array([25.0, -20.0, 30.0]) * 1e-5  # m/s^2
    arw_rad = np.deg2rad(0.1) / 60.0  # rad/sqrt(s)
    vrw_mps = 0.1 / 60.0  # m/s/sqrt(s)

    imu = np.zeros((n_steps, 7), dtype=np.float64)
    imu[:, 0] = times
    truth = np.zeros((n_steps, 11), dtype=np.float64)
    truth[:, 0] = 0.0
    truth[:, 1] = times
    truth[:, 2] = np.rad2deg(pos_lat)
    truth[:, 3] = np.rad2deg(pos_lon)
    truth[:, 4] = pos_h
    truth[:, 5] = vn
    truth[:, 6] = ve
    truth[:, 7] = vd
    truth[:, 8] = np.rad2deg(roll)
    truth[:, 9] = np.rad2deg(pitch)
    truth[:, 10] = np.rad2deg(yaw)

    rots = [
        Rotation.from_euler("xyz", [roll[i], pitch[i], yaw[i]], degrees=False)
        for i in range(n_steps)
    ]

    for i in range(n_steps):
        cbn = rots[i].as_matrix()
        v_i = np.array([vn[i], ve[i], vd[i]])
        a_i = np.array([an[i], ae[i], ad[i]])
        wie, wen = earth_rates(pos_lat[i], pos_h[i], v_i)
        g_n = np.array([0.0, 0.0, normal_gravity(pos_lat[i], pos_h[i])])
        # Specific force in NED: f^n = a^n + (2*wie + wen) x v^n - g^n
        f_n = a_i + np.cross(2.0 * wie + wen, v_i) - g_n
        f_b = cbn.T @ f_n

        # Angular rate in body frame from adjacent attitude quaternions
        if i == 0:
            rot_rel = rots[0].inv() * rots[1]
        else:
            rot_rel = rots[i - 1].inv() * rots[i]
        dtheta_nb_b = rot_rel.as_rotvec()
        dtheta_in_b = cbn.T @ ((wie + wen) * dt)
        dtheta_true = dtheta_nb_b + dtheta_in_b
        dvel_true = f_b * dt

        # Add IMU bias and white noise
        gyro_noise = rng.normal(0.0, arw_rad * np.sqrt(dt), size=3)
        accel_noise = rng.normal(0.0, vrw_mps * np.sqrt(dt), size=3)
        imu[i, 1:4] = dtheta_true + true_bg * dt + gyro_noise
        imu[i, 4:7] = dvel_true + true_ba * dt + accel_noise

    # Build GNSS position measurements with optional outage
    lever = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    gnss_step = max(1, int(round(imu_hz / gnss_hz)))
    gnss_rows = []
    pos_std = np.asarray(gnss_pos_std_m, dtype=np.float64)
    for i in range(gnss_step, n_steps, gnss_step):
        t_i = times[i]
        if outage_window is not None and outage_window[0] <= t_i <= outage_window[1]:
            continue
        rm, rn = radii(pos_lat[i])
        noise_ned = rng.normal(0.0, pos_std)
        lat_meas = pos_lat[i] + noise_ned[0] / (rm + pos_h[i])
        lon_meas = pos_lon[i] + noise_ned[1] / ((rn + pos_h[i]) * np.cos(pos_lat[i]))
        h_meas = pos_h[i] - noise_ned[2]
        gnss_rows.append(
            [t_i, np.rad2deg(lat_meas), np.rad2deg(lon_meas), h_meas, pos_std[0], pos_std[1], pos_std[2]]
        )
    gnss = np.asarray(gnss_rows, dtype=np.float64)

    cfg: Dict[str, Any] = {
        "window": [float(times[1]), float(times[-1])],
        "initial_position": [float(truth[1, 2]), float(truth[1, 3]), float(truth[1, 4])],
        "initial_velocity": [float(truth[1, 5]), float(truth[1, 6]), float(truth[1, 7])],
        "initial_attitude": [float(truth[1, 8]), float(truth[1, 9]), float(truth[1, 10])],
        "position_std": [0.2, 0.2, 0.2],
        "velocity_std": [0.1, 0.1, 0.1],
        "attitude_std": [0.3, 0.3, 0.8],
        "lever_body": lever.tolist(),
        "imu_noise": {
            "arw": 0.1,
            "vrw": 0.1,
            "gb_std": 50.0,
            "ab_std": 50.0,
            "gs_std": 1000.0,
            "as_std": 1000.0,
            "corr_time": 1.0,
        },
        "outage_window": list(outage_window) if outage_window is not None else None,
    }
    return imu, gnss, truth, cfg

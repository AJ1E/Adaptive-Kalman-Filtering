"""Strictly causal zero-truth IMU/GNSS coarse alignment for navigation initialization.

Estimates initial roll and pitch from stationary/low-acceleration IMU specific force,
and initial yaw and horizontal velocity from causal GNSS displacement — without
ever reading ground-truth navigation files.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation

from akf.systems.navigation.navigation import radii


def causal_coarse_align(
    imu: np.ndarray,
    gnss: np.ndarray,
    lever_body: np.ndarray,
    level_window_s: float = 1.0,
    min_baseline_m: float = 5.0,
) -> Dict[str, Any]:
    """Compute strictly causal initial position, velocity, and attitude from IMU + GNSS.

    Args:
        imu: 7-column IMU array ``[t, dtheta_x..z, dvel_x..z]``.
        gnss: >=4-column GNSS array ``[t, lat_deg, lon_deg, h_m, ...]``.
        lever_body: 3-vector IMU-to-GNSS lever arm in body frame (meters).
        level_window_s: Initial IMU averaging window (seconds) for roll/pitch leveling.
        min_baseline_m: Minimum horizontal GNSS displacement (meters) for heading estimate.

    Returns:
        Dictionary containing ``start_time``, ``initial_position``, ``initial_velocity``,
        ``initial_attitude``, and alignment diagnostics.
    """
    t_imu0 = float(imu[0, 0])
    level_mask = (imu[:, 0] >= t_imu0) & (imu[:, 0] <= t_imu0 + level_window_s)
    if int(level_mask.sum()) < 2:
        raise ValueError("Insufficient IMU samples in leveling window.")

    dv_sum = np.sum(imu[level_mask, 4:7], axis=0)
    dt_level = float(imu[level_mask, 0][-1] - imu[level_mask, 0][0])
    f_b = dv_sum / max(dt_level, 1e-6)
    # In stationary NED, specific force in body frame opposes gravity: f^n ≈ [0, 0, -g]
    roll = float(np.arctan2(-f_b[1], -f_b[2]))
    pitch = float(np.arctan2(f_b[0], np.sqrt(f_b[1] ** 2 + f_b[2] ** 2)))

    # Scan GNSS causally until horizontal displacement >= min_baseline_m
    lat0 = np.deg2rad(gnss[0, 1])
    lon0 = np.deg2rad(gnss[0, 2])
    h0 = float(gnss[0, 3])
    rm, rn = radii(lat0)

    align_idx = None
    dn_tot = de_tot = 0.0
    for idx in range(1, len(gnss)):
        dn = (np.deg2rad(gnss[idx, 1]) - lat0) * (rm + h0)
        de = (np.deg2rad(gnss[idx, 2]) - lon0) * (rn + h0) * np.cos(lat0)
        dist = float(np.hypot(dn, de))
        if dist >= min_baseline_m and gnss[idx, 0] > t_imu0 + level_window_s:
            align_idx = idx
            dn_tot, de_tot = float(dn), float(de)
            break

    if align_idx is None:
        raise ValueError(
            f"GNSS horizontal displacement never reached min_baseline_m={min_baseline_m} m."
        )

    yaw = float(np.arctan2(de_tot, dn_tot))
    att_deg = np.rad2deg([roll, pitch, yaw])
    cbn = Rotation.from_euler("xyz", att_deg, degrees=True).as_matrix()

    # Backward finite difference velocity at align_idx
    dt_v = float(gnss[align_idx, 0] - gnss[align_idx - 1, 0])
    if dt_v <= 0.0:
        raise ValueError(f"Non-positive GNSS timestamp interval dt_v={dt_v} at alignment index {align_idx}.")
    lat_k = np.deg2rad(gnss[align_idx, 1])
    lon_k = np.deg2rad(gnss[align_idx, 2])
    h_k = float(gnss[align_idx, 3])
    rm_k, rn_k = radii(lat_k)
    vn = (lat_k - np.deg2rad(gnss[align_idx - 1, 1])) * (rm_k + h_k) / dt_v
    ve = (lon_k - np.deg2rad(gnss[align_idx - 1, 2])) * (rn_k + h_k) * np.cos(lat_k) / dt_v
    vd = -(h_k - float(gnss[align_idx - 1, 3])) / dt_v

    # Compensate GNSS antenna lever arm to obtain IMU center geodetic position
    lever_n = cbn @ np.asarray(lever_body, dtype=np.float64)
    lat_imu = lat_k - lever_n[0] / (rm_k + h_k)
    lon_imu = lon_k - lever_n[1] / ((rn_k + h_k) * np.cos(lat_k))
    h_imu = h_k + lever_n[2]

    return {
        "start_time": float(gnss[align_idx, 0]),
        "initial_position": [float(np.rad2deg(lat_imu)), float(np.rad2deg(lon_imu)), float(h_imu)],
        "initial_velocity": [float(vn), float(ve), float(vd)],
        "initial_attitude": [float(att_deg[0]), float(att_deg[1]), float(att_deg[2])],
        "baseline_m": float(np.hypot(dn_tot, de_tot)),
        "align_gnss_index": int(align_idx),
    }

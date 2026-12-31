"""NED strapdown inertial navigation mechanization with coning and sculling compensation.

Follows the standard two-sample coning/sculling strapdown update convention
used in open-source GNSS/INS mechanization libraries (e.g., i2Nav-WHU KF-GINS).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from akf.systems.navigation.navigation import earth_rates, normal_gravity, radii, skew


@dataclass
class NavigationState:
    """Strapdown navigation state in geodetic/NED coordinates."""

    position: np.ndarray  # [lat (rad), lon (rad), height (m)]
    velocity: np.ndarray  # [vN, vE, vD] (m/s)
    quaternion: np.ndarray  # scipy [x, y, z, w] body-to-NED rotation


def position_rate(position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Convert NED velocity (m/s) to geodetic coordinate rates ``[dlat, dlon, dh]``."""
    lat, _, height = position
    rm, rn = radii(lat)
    return np.array(
        [
            velocity[0] / (rm + height),
            velocity[1] / ((rn + height) * np.cos(lat)),
            -velocity[2],
        ],
        dtype=np.float64,
    )


def ned_delta_to_geodetic(position: np.ndarray, delta_ned_m: np.ndarray) -> np.ndarray:
    """Convert a local NED position increment (m) into a geodetic delta ``[dlat, dlon, dh]``.

    Wraps :func:`position_rate` with the exact same curvature math, treating the NED
    increment as an equivalent velocity over a unit interval.
    """
    return position_rate(position, np.asarray(delta_ned_m, dtype=np.float64))


def mechanize(
    state: NavigationState,
    previous_increment: np.ndarray,
    increment: np.ndarray,
    dt: float,
) -> NavigationState:
    """Propagate navigation state across one IMU interval ``dt``.

    Args:
        state: Current ``NavigationState``.
        previous_increment: Previous IMU increment ``[dtheta (rad), dvel (m/s)]``, shape ``(6,)``.
        increment: Current IMU increment ``[dtheta (rad), dvel (m/s)]``, shape ``(6,)``.
        dt: Time interval in seconds (must be positive).
    """
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive and finite.")
    previous_increment = np.asarray(previous_increment, dtype=np.float64)
    increment = np.asarray(increment, dtype=np.float64)
    if previous_increment.shape != (6,) or increment.shape != (6,):
        raise ValueError("IMU increments must have shape (6,).")

    p = np.asarray(state.position, dtype=np.float64)
    v = np.asarray(state.velocity, dtype=np.float64)
    rot = Rotation.from_quat(state.quaternion)
    a0, u0 = previous_increment[:3], previous_increment[3:]
    a, u = increment[:3], increment[3:]

    scull = u + np.cross(a, u) / 2.0 + (np.cross(a0, u) + np.cross(u0, a)) / 12.0
    ie, en = earth_rates(p[0], p[2], v)

    def dv(pos: np.ndarray, vel: np.ndarray, wie: np.ndarray, wen: np.ndarray) -> np.ndarray:
        force = (np.eye(3) - skew((wie + wen) * dt / 2.0)) @ rot.apply(scull)
        grav = np.array([0.0, 0.0, normal_gravity(pos[0], pos[2])], dtype=np.float64)
        return force + (grav - np.cross(2.0 * wie + wen, vel)) * dt

    vm = v + dv(p, v, ie, en) / 2.0
    pm = p + position_rate(p, vm) * dt / 2.0
    ie, en = earth_rates(pm[0], pm[2], vm)
    v1 = v + dv(pm, vm, ie, en)
    vm = (v + v1) / 2.0
    pm = p + position_rate(p, vm) * dt / 2.0
    p1 = p + position_rate(pm, vm) * dt
    ie, en = earth_rates(pm[0], pm[2], vm)

    q1 = (
        Rotation.from_rotvec(-(ie + en) * dt)
        * rot
        * Rotation.from_rotvec(a + np.cross(a0, a) / 12.0)
    ).as_quat()
    return NavigationState(p1, v1, q1)

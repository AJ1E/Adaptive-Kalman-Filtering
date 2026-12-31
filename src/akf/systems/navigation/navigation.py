"""WGS-84 geodesy, 21-state INS error dynamics, and GNSS position observation matrices."""

from __future__ import annotations

import numpy as np

WGS84_A = 6378137.0
WGS84_E2 = 6.6943799901413165e-3
OMEGA_E = 7.292115e-5


def skew(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric matrix ``[v]_x``."""
    x, y, z = np.asarray(v, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def radii(latitude_rad: float) -> tuple[float, float]:
    """Return WGS-84 meridian (R_M) and transverse (R_N) radii of curvature."""
    d = 1.0 - WGS84_E2 * np.sin(latitude_rad) ** 2
    return WGS84_A * (1.0 - WGS84_E2) / d ** 1.5, WGS84_A / np.sqrt(d)


def earth_rates(latitude_rad: float, height: float, velocity_ned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Earth rotation rate ``omega_ie^n`` and transport rate ``omega_en^n`` in NED."""
    vn, ve, _ = np.asarray(velocity_ned, dtype=np.float64)
    rm, rn = radii(latitude_rad)
    wie = np.array([OMEGA_E * np.cos(latitude_rad), 0.0, -OMEGA_E * np.sin(latitude_rad)])
    wen = np.array([ve / (rn + height), -vn / (rm + height), -ve * np.tan(latitude_rad) / (rn + height)])
    return wie, wen


def normal_gravity(latitude_rad: float, height: float) -> float:
    """Compute WGS-84 normal gravity magnitude (m/s^2) at given latitude and ellipsoidal height."""
    s = np.sin(latitude_rad) ** 2
    g0 = 9.7803253359 * (1.0 + 0.00193185265241 * s) / np.sqrt(1.0 - WGS84_E2 * s)
    return float(g0 * (1.0 - 2.0 * height / WGS84_A + 3.0 * (height / WGS84_A) ** 2))


def compensate_increment(
    delta: np.ndarray, bias: np.ndarray, scale: np.ndarray, dt: float
) -> np.ndarray:
    """Compensate raw IMU angular or velocity increment for estimated bias and scale factor."""
    delta, bias, scale = (np.asarray(x, dtype=np.float64) for x in (delta, bias, scale))
    if dt <= 0 or np.any(1.0 + scale == 0.0):
        raise ValueError("Positive dt and nonzero (1 + scale) required.")
    return (delta - bias * dt) / (1.0 + scale)


def observation_matrix(cbn: np.ndarray, lever_body: np.ndarray) -> np.ndarray:
    """Construct the 3x21 GNSS position observation matrix with lever-arm coupling."""
    h = np.zeros((3, 21), dtype=np.float64)
    h[:, :3] = np.eye(3)
    h[:, 6:9] = -skew(np.asarray(cbn, dtype=np.float64) @ np.asarray(lever_body, dtype=np.float64))
    return h


def noise_input_matrix(cbn: np.ndarray) -> np.ndarray:
    """Construct the 21x18 continuous-time IMU noise input matrix ``G``."""
    g = np.zeros((21, 18), dtype=np.float64)
    g[3:6, :3] = cbn
    g[6:9, 3:6] = cbn
    g[9:21, 6:18] = np.eye(12)
    return g


def error_dynamics(
    latitude: float,
    height: float,
    velocity_ned: np.ndarray,
    cbn: np.ndarray,
    force_body: np.ndarray,
    gyro_body: np.ndarray,
    correlation_times: np.ndarray | list[float],
) -> np.ndarray:
    """Construct the 21x21 continuous-time error-state dynamics matrix ``Phi``.

    State ordering (3 components each):
    ``[delta_p_ned, delta_v_ned, phi_ned, b_g, b_a, s_g, s_a]``.
    ``correlation_times`` orders the four first-order Gauss-Markov correlation
    constants (seconds) as ``[tau_bg, tau_ba, tau_sg, tau_sa]``.
    """
    vn, ve, vd = np.asarray(velocity_ned, dtype=np.float64)
    cbn = np.asarray(cbn, dtype=np.float64)
    force = np.asarray(force_body, dtype=np.float64)
    gyro = np.asarray(gyro_body, dtype=np.float64)
    tau = np.asarray(correlation_times, dtype=np.float64)
    if tau.shape != (4,) or np.any(tau <= 0.0):
        raise ValueError("Four positive correlation times are required.")

    rm, rn = radii(latitude)
    m, n = rm + height, rn + height
    s, c, t = np.sin(latitude), np.cos(latitude), np.tan(latitude)
    w = OMEGA_E
    grav = normal_gravity(latitude, height)

    p = np.zeros((21, 21), dtype=np.float64)
    p[:3, :3] = [[-vd / m, 0.0, vn / m], [ve * t / n, -(vd + vn * t) / n, ve / n], [0.0, 0.0, 0.0]]
    p[:3, 3:6] = np.eye(3)
    p[3:6, :3] = [
        [
            -2.0 * ve * w * c / m - ve ** 2 / (c * c * m * n),
            0.0,
            vn * vd / m ** 2 - ve ** 2 * t / n ** 2,
        ],
        [
            2.0 * w * (vn * c - vd * s) / m + vn * ve / (c * c * m * n),
            0.0,
            (ve * vd + vn * ve * t) / n ** 2,
        ],
        [
            2.0 * w * ve * s / m,
            0.0,
            -(ve ** 2) / n ** 2 - vn ** 2 / m ** 2 + 2.0 * grav / (np.sqrt(rm * rn) + height),
        ],
    ]
    p[3:6, 3:6] = [
        [vd / m, -2.0 * (w * s + ve * t / n), vn / m],
        [2.0 * w * s + ve * t / n, (vd + vn * t) / n, 2.0 * w * c + ve / n],
        [-2.0 * vn / m, -2.0 * (w * c + ve / n), 0.0],
    ]
    p[3:6, 6:9] = skew(cbn @ force)
    p[3:6, 12:15] = cbn
    p[3:6, 18:21] = cbn @ np.diag(force)
    p[6:9, :3] = [
        [-w * s / m, 0.0, ve / n ** 2],
        [0.0, 0.0, -vn / m ** 2],
        [-w * c / m - ve / (c * c * m * n), 0.0, -ve * t / n ** 2],
    ]
    p[6:9, 3:6] = [[0.0, 1.0 / n, 0.0], [-1.0 / m, 0.0, 0.0], [0.0, -t / n, 0.0]]
    ie, en = earth_rates(latitude, height, velocity_ned)
    p[6:9, 6:9] = -skew(ie + en)
    p[6:9, 9:12] = -cbn
    p[6:9, 15:18] = -cbn @ np.diag(gyro)
    for i, value in enumerate(tau):
        p[9 + 3 * i : 12 + 3 * i, 9 + 3 * i : 12 + 3 * i] = -np.eye(3) / value
    return p


def wrap_angle_deg(angle: np.ndarray | float) -> np.ndarray:
    """Wrap degrees to ``(-180, 180]``."""
    a = (np.asarray(angle, dtype=np.float64) + 180.0) % 360.0 - 180.0
    return np.where(a == -180.0, 180.0, a)

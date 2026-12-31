"""21-state Error-State Kalman Filter (ESKF) linear prediction and Joseph update primitives."""

from __future__ import annotations

import numpy as np


def predict_error(
    x: np.ndarray,
    covariance: np.ndarray,
    phi: np.ndarray,
    noise_map: np.ndarray,
    spectral_density: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """First-order error transition and trapezoidal discrete process-noise propagation."""
    x, covariance, phi, noise_map, spectral_density = (
        np.asarray(a, dtype=np.float64)
        for a in (x, covariance, phi, noise_map, spectral_density)
    )
    if x.shape != (21,) or covariance.shape != (21, 21) or phi.shape != (21, 21):
        raise ValueError("Expected 21-dimensional state, covariance, and dynamics.")
    if noise_map.shape != (21, 18) or spectral_density.shape != (18, 18):
        raise ValueError("Expected 21x18 noise map and 18x18 spectral density.")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")

    transition = np.eye(21) + phi * dt
    intensity = noise_map @ spectral_density @ noise_map.T
    discrete_noise = (transition @ intensity @ transition.T + intensity) * (dt / 2.0)
    predicted = transition @ covariance @ transition.T + discrete_noise
    return transition @ x, 0.5 * (predicted + predicted.T)


def update_error(
    x: np.ndarray,
    covariance: np.ndarray,
    innovation: np.ndarray,
    observation: np.ndarray,
    measurement_covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform a Joseph-form ESKF measurement update."""
    x, covariance, innovation, observation, measurement_covariance = (
        np.asarray(a, dtype=np.float64)
        for a in (x, covariance, innovation, observation, measurement_covariance)
    )
    m = innovation.size
    if (
        x.shape != (21,)
        or covariance.shape != (21, 21)
        or innovation.shape != (m,)
        or observation.shape != (m, 21)
        or measurement_covariance.shape != (m, m)
    ):
        raise ValueError("Incompatible state or measurement dimensions.")

    cross = covariance @ observation.T
    residual_covariance = observation @ cross + measurement_covariance
    gain = np.linalg.solve(residual_covariance, cross.T).T
    x_new = x + gain @ (innovation - observation @ x)
    ikh = np.eye(21) - gain @ observation
    p_new = ikh @ covariance @ ikh.T + gain @ measurement_covariance @ gain.T
    return x_new, 0.5 * (p_new + p_new.T)

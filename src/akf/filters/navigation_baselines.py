"""Classical segment-adaptive baselines for 21-state GNSS/INS navigation.

Implements:
- ``NavSHAKF``: Forgetting-factor innovation covariance matching (literature approximation).
- ``NavIAKF``: Sliding-window innovation covariance matching (literature approximation).
- ``NavVBAKF``: Variational Bayesian AKF (Huang et al., IEEE TAC 2018, Algorithm 1).
- ``NavPICDAKF``: Grouped-parameter coordinate-descent MLE AKF supporting both
  ``ecdm_schedule='cheng_algorithm1'`` (Cheng et al., IEEE/CAA JAS 2025) and
  ``ecdm_schedule='grouped_backtrack'`` (multi-coordinate line search).
"""

from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np


def positive_definite(matrix: np.ndarray, floor: float = 1e-9) -> Tuple[np.ndarray, int]:
    """Project a symmetric matrix onto the positive-definite cone with eigenvalue floor."""
    a = np.asarray(matrix, dtype=np.float64)
    a = 0.5 * (a + a.T)
    values, vectors = np.linalg.eigh(a)
    return (vectors * np.maximum(values, floor)) @ vectors.T, int(np.any(values < floor))


class NavSHAKF:
    """Causal Sage-Husa forgetting-factor innovation covariance matching for 21-state GNSS/INS."""

    implementation_status = "literature_approximation"

    def __init__(self, forgetting: float = 0.98, floor: float = 1e-9, q0: float = 1e-4, r0: float = 0.25) -> None:
        if not 0.0 <= forgetting < 1.0 or floor <= 0.0 or q0 <= 0.0 or r0 <= 0.0:
            raise ValueError("Invalid NavSHAKF parameters.")
        self.forgetting = forgetting
        self.floor = floor
        self.segment_q = np.eye(21, dtype=np.float64) * q0
        self.segment_r = np.eye(3, dtype=np.float64) * r0
        self.steps = 0
        self.projections = 0

    def segment_update(
        self, x: np.ndarray, p: np.ndarray, z: np.ndarray, h: np.ndarray, transition: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if dt <= 0.0:
            raise ValueError("Segment duration dt must be positive.")
        propagated = transition @ p @ transition.T
        prior = propagated + self.segment_q * dt
        xp = transition @ x
        innovation = z - h @ xp
        gain = np.linalg.solve(h @ prior @ h.T + self.segment_r, (prior @ h.T).T).T
        correction = gain @ innovation
        a = np.eye(21) - gain @ h
        posterior, c0 = positive_definite(a @ prior @ a.T + gain @ self.segment_r @ gain.T, self.floor)
        self.projections += c0
        self.steps += 1
        d = (1.0 - self.forgetting) / (1.0 - self.forgetting ** self.steps)
        r_sample = np.outer(innovation, innovation) - h @ prior @ h.T
        q_sample = (np.outer(correction, correction) + posterior - propagated) / dt
        self.segment_r, c1 = positive_definite((1.0 - d) * self.segment_r + d * r_sample, self.floor)
        self.segment_q, c2 = positive_definite((1.0 - d) * self.segment_q + d * q_sample, self.floor)
        self.projections += c1 + c2
        return xp + correction, posterior


class NavIAKF:
    """Causal windowed innovation covariance matching for 21-state GNSS/INS."""

    implementation_status = "literature_approximation"

    def __init__(self, window: int = 20, floor: float = 1e-9, q0: float = 1e-4, r0: float = 0.25) -> None:
        if window < 1 or floor <= 0.0 or q0 <= 0.0 or r0 <= 0.0:
            raise ValueError("Invalid NavIAKF parameters.")
        self.window: deque[np.ndarray] = deque(maxlen=window)
        self.floor = floor
        self.segment_q = np.eye(21, dtype=np.float64) * q0
        self.segment_r = np.eye(3, dtype=np.float64) * r0
        self.projections = 0

    def segment_update(
        self, x: np.ndarray, p: np.ndarray, z: np.ndarray, h: np.ndarray, transition: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if dt <= 0.0:
            raise ValueError("Segment duration dt must be positive.")
        xp = transition @ x
        prior = transition @ p @ transition.T + self.segment_q * dt
        innovation = z - h @ xp
        projected = h @ prior @ h.T
        gain = np.linalg.solve(projected + self.segment_r, (prior @ h.T).T).T
        a = np.eye(len(x)) - gain @ h
        posterior, c0 = positive_definite(a @ prior @ a.T + gain @ self.segment_r @ gain.T, self.floor)
        self.projections += c0
        self.window.append(np.outer(innovation, innovation) - projected)
        self.segment_r, c1 = positive_definite(np.mean(self.window, axis=0), self.floor)
        self.projections += c1
        return xp + gain @ innovation, posterior


class NavVBAKF:
    """Segment-wise Variational Bayesian AKF for 21-state GNSS/INS (Huang et al., IEEE TAC 2018)."""

    implementation_status = "verified_literature"

    def __init__(
        self,
        rho: float = 0.98,
        tau: float = 3.0,
        n_iter: int = 5,
        floor: float = 1e-9,
        q0: float = 1e-4,
        r0: float = 0.25,
    ) -> None:
        if not 0.0 < rho <= 1.0 or tau <= 0.0 or n_iter < 1 or floor <= 0.0 or q0 <= 0.0 or r0 <= 0.0:
            raise ValueError("Invalid NavVBAKF parameters.")
        self.rho, self.tau, self.n_iter, self.floor = rho, tau, int(n_iter), floor
        self.segment_q = np.eye(21, dtype=np.float64) * q0
        self.segment_r = np.eye(3, dtype=np.float64) * r0
        self.u = 4.0 + tau
        self.U = tau * self.segment_r.copy()
        self.projections = 0

    def _spd(self, matrix: np.ndarray) -> np.ndarray:
        res, count = positive_definite(matrix, self.floor)
        self.projections += count
        return res

    def segment_update(
        self, x: np.ndarray, p: np.ndarray, z: np.ndarray, h: np.ndarray, transition: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        if dt <= 0.0:
            raise ValueError("Segment duration dt must be positive.")
        xp = transition @ x
        predicted = self._spd(transition @ p @ transition.T + self.segment_q * dt)
        t_prior = 21.0 + self.tau + 1.0
        T_prior = self.tau * predicted
        u_prior = self.rho * (self.u - 4.0) + 4.0
        U_prior = self.rho * self.U
        t, u = t_prior + 1.0, u_prior + 1.0
        U = U_prior.copy()
        updated, posterior = xp.copy(), predicted.copy()

        for _ in range(self.n_iter):
            delta = updated - xp
            residual = z - h @ updated
            A = posterior + np.outer(delta, delta)
            B = np.outer(residual, residual) + h @ posterior @ h.T
            T = T_prior + A
            U = U_prior + B
            prior = self._spd(T / (t - 22.0))
            r = self._spd(U / (u - 4.0))
            gain = np.linalg.solve(h @ prior @ h.T + r, (prior @ h.T).T).T
            updated = xp + gain @ (z - h @ xp)
            a = np.eye(21) - gain @ h
            posterior = self._spd(a @ prior @ a.T + gain @ r @ gain.T)

        self.u, self.U = u, U
        self.segment_r = self._spd(U / (u - 4.0))
        return updated, posterior


def _nav_update_step(
    x: np.ndarray,
    p: np.ndarray,
    z: np.ndarray,
    h: np.ndarray,
    f: np.ndarray,
    dt: float,
    q: np.ndarray,
    r: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xp = f @ x
    prior = f @ p @ f.T + q * dt
    nu = z - h @ xp
    s = h @ prior @ h.T + r
    k = np.linalg.solve(s, (prior @ h.T).T).T
    a = np.eye(21) - k @ h
    post, _ = positive_definite(a @ prior @ a.T + k @ r @ k.T)
    return xp + k @ nu, post, nu, s


class NavPICDAKF:
    """Windowed coordinate-descent MLE AKF for 21-state GNSS/INS (Cheng et al., 2025)."""

    def __init__(
        self,
        window: int = 20,
        interval: int = 10,
        threshold: float = 30.0,
        delta: float = 0.5,
        max_backtracks: int = 5,
        ecdm_schedule: str = "cheng_algorithm1",
        rho_init: float = 1.5,
        rho_bound: float = 1.01,
        step_update_factor: float = 0.999,
        init_log_q: float = -9.2,
        init_log_r: float = -2.0,
    ) -> None:
        if ecdm_schedule not in ("cheng_algorithm1", "grouped_backtrack"):
            raise ValueError("ecdm_schedule must be 'cheng_algorithm1' or 'grouped_backtrack'.")
        self.window: deque = deque(maxlen=window)
        self.interval = interval
        self.threshold = threshold
        self.delta = delta
        self.max_backtracks = max_backtracks
        self.ecdm_schedule = ecdm_schedule
        self.rho_bound = rho_bound
        self.step_update_factor = step_update_factor
        self.phi = np.array([init_log_q] * 7 + [init_log_r], dtype=np.float64)
        self.rho = np.full(8, float(rho_init), dtype=np.float64)
        self.next_coord = 0
        self.steps = 0
        self.adaptations = 0
        self.implementation_status = (
            "literature_inspired_adaptation"
            if ecdm_schedule == "cheng_algorithm1"
            else "repository_adaptation"
        )

    def _covariances(self, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return np.diag(np.repeat(np.exp(phi[:7]), 3)), np.eye(3) * np.exp(phi[7])

    def window_nll(self, phi: np.ndarray | None = None) -> float:
        q, r = self._covariances(self.phi if phi is None else phi)
        if not self.window:
            return 0.0
        x, p = self.window[0][0].copy(), self.window[0][1].copy()
        total = 0.0
        prev_actual = None
        for entry in self.window:
            x_ref, _, z, h, f, dt, x_actual = entry
            if prev_actual is not None:
                x = x_ref + x - prev_actual
            nu = z - h @ (f @ x)
            s = h @ (f @ p @ f.T + q * dt) @ h.T + r
            sign, logdet = np.linalg.slogdet(s)
            if sign <= 0:
                return float("inf")
            total += float(logdet + nu @ np.linalg.solve(s, nu))
            x, p, _, _ = _nav_update_step(x, p, z, h, f, dt, q, r)
            prev_actual = x_actual
        return float(total)

    def _adapt(self) -> None:
        if self.ecdm_schedule == "cheng_algorithm1":
            best = self.window_nll()
            i = int(self.next_coord)
            rho_j = float(self.rho[i])
            cand = self.phi.copy()
            cand[i] = np.clip(self.phi[i] + np.log(rho_j), -60.0, 12.0)
            val = self.window_nll(cand)
            if np.isfinite(best) and val < best:
                self.phi = cand
            else:
                rho_j = 1.0 / rho_j
            if rho_j > 1.0:
                self.rho[i] = max(self.rho_bound, self.step_update_factor * rho_j)
            else:
                self.rho[i] = min(1.0 / self.rho_bound, rho_j / self.step_update_factor)
            self.next_coord = (i + 1) % 8
        else:
            best = self.window_nll()
            for i in range(8):
                step = self.delta
                for _ in range(self.max_backtracks):
                    cands = []
                    for d in (-1.0, 1.0):
                        c = self.phi.copy()
                        c[i] = np.clip(c[i] + d * step, -60.0, 12.0)
                        cands.append((self.window_nll(c), c))
                    val, c = min(cands, key=lambda v: v[0])
                    if val < best - 1e-10:
                        self.phi, best = c, val
                    else:
                        step *= 0.5
        self.adaptations += 1

    def segment_update(
        self, x: np.ndarray, p: np.ndarray, z: np.ndarray, h: np.ndarray, transition: np.ndarray, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        q, r = self._covariances(self.phi)
        xp, pp, nu, s = _nav_update_step(x, p, z, h, transition, dt, q, r)
        self.window.append(
            (x.copy(), p.copy(), z.copy(), h.copy(), transition.copy(), dt, xp.copy())
        )
        self.steps += 1
        if self.steps % self.interval == 0 or float(nu @ np.linalg.solve(s, nu)) > self.threshold:
            self._adapt()
        return xp, pp

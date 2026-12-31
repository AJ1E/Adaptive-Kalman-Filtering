"""State estimation accuracy, covariance identification, and statistical consistency metrics.

Explicitly distinguishes two RMSE conventions that differ by a factor of ``sqrt(n)``:

- ``compute_rmse_euclidean``: ``sqrt(mean_i ||x_hat_{i,k} - x_{i,k}||_2^2)`` (3D Euclidean error norm).
- ``compute_rmse_component``: ``sqrt(mean_{i,j} (x_hat_{i,k,j} - x_{i,k,j})^2) = euclidean / sqrt(n)``.

Also provides:
- Average Log Error (ALE) for diagonal covariance identification across orders of magnitude.
- Exact chi-squared Normalized Estimation Error Squared (NEES) and Normalized Innovation
  Squared (NIS) consistency diagnostics and innovation autocorrelation (ACF).
- Multi-seed statistical aggregation with exact Student-t 95% confidence intervals.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import chi2
from scipy.stats import t as student_t


def _to_numpy(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def compute_rmse_component(
    x_est: np.ndarray | torch.Tensor,
    x_true: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Compute per-component RMSE sequence of shape ``(T,)``.

    ``RMSE_comp(k) = sqrt( (1 / (n * N)) * sum_{i=1}^N sum_{j=1}^n (e_{i,k,j})^2 )``
    """
    est = _to_numpy(x_est).astype(np.float64)
    tru = _to_numpy(x_true).astype(np.float64)
    if est.shape != tru.shape:
        raise ValueError(f"Shape mismatch: {est.shape} vs {tru.shape}.")
    if est.ndim == 2:
        est = est[None, :, :]
        tru = tru[None, :, :]
    sq_err = (est - tru) ** 2
    return np.sqrt(np.mean(sq_err, axis=(0, 2)))


def compute_rmse_euclidean(
    x_est: np.ndarray | torch.Tensor,
    x_true: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Compute Euclidean-norm RMSE sequence of shape ``(T,)``.

    ``RMSE_eucl(k) = sqrt( (1 / N) * sum_{i=1}^N ||x_hat_{i,k} - x_{i,k}||_2^2 )``
    ``             = sqrt(n) * RMSE_comp(k)``
    """
    est = _to_numpy(x_est).astype(np.float64)
    tru = _to_numpy(x_true).astype(np.float64)
    if est.shape != tru.shape:
        raise ValueError(f"Shape mismatch: {est.shape} vs {tru.shape}.")
    if est.ndim == 2:
        est = est[None, :, :]
        tru = tru[None, :, :]
    sq_norm = np.sum((est - tru) ** 2, axis=-1)
    return np.sqrt(np.mean(sq_norm, axis=0))


def compute_armse(rmse_seq: np.ndarray | torch.Tensor) -> float:
    """Compute time-averaged RMSE (ARMSE) over a time series."""
    arr = _to_numpy(rmse_seq).astype(np.float64)
    return float(np.mean(arr))


def compute_median_rmse(rmse_seq: np.ndarray | torch.Tensor) -> float:
    """Compute temporal median of a stepwise RMSE sequence."""
    arr = _to_numpy(rmse_seq).astype(np.float64)
    return float(np.median(arr))


def compute_boxplot_stats(rmse_seq: np.ndarray | torch.Tensor) -> Dict[str, float]:
    """Return summary distribution statistics for a stepwise RMSE sequence."""
    arr = _to_numpy(rmse_seq).astype(np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compute_ale(
    cov_est: np.ndarray | torch.Tensor,
    cov_true: np.ndarray | torch.Tensor,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute diagonal Average Log Error (ALE) sequence in base-10 log space.

    ``ALE_k = mean_{i,p} |log10(diag(W_est)_{i,k,p}) - log10(diag(W_true)_{i,k,p})|``

    Args:
        cov_est: Estimated covariance sequence of shape ``(N, T, d, d)`` or ``(T, d, d)``.
        cov_true: Ground-truth covariance of shape ``(d, d)``, ``(T, d, d)``, or ``(N, T, d, d)``.
        eps: Positive clamp before ``log10``.

    Returns:
        Array of shape ``(T,)``.
    """
    est = _to_numpy(cov_est).astype(np.float64)
    tru = _to_numpy(cov_true).astype(np.float64)
    if est.ndim == 3:
        est = est[None, :, :, :]
    N, T, n, _ = est.shape

    if tru.ndim == 2:
        tru_diag = np.broadcast_to(np.diag(tru)[None, None, :], (N, T, n))
    elif tru.ndim == 3:
        tru_diag = np.diagonal(tru, axis1=-2, axis2=-1)[None, :, :]
        tru_diag = np.broadcast_to(tru_diag, (N, T, n))
    elif tru.ndim == 4:
        tru_diag = np.diagonal(tru, axis1=-2, axis2=-1)
    else:
        raise ValueError(f"Unsupported cov_true shape: {tru.shape}.")

    est_diag = np.diagonal(est, axis1=-2, axis2=-1)
    diff = np.abs(np.log10(np.clip(est_diag, eps, None)) - np.log10(np.clip(tru_diag, eps, None)))
    return np.mean(diff, axis=(0, 2))


def compute_nees(
    errors: np.ndarray | torch.Tensor,
    covariances: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Compute Normalized Estimation Error Squared (NEES): ``e_k^T P_k^{-1} e_k``.

    Args:
        errors: Estimation errors ``x_hat - x_true`` of shape ``(..., d)``.
        covariances: Posterior covariances ``P_k`` of shape ``(..., d, d)``.

    Returns:
        Array of NEES values of shape ``(...)``.
    """
    e = _to_numpy(errors).astype(np.float64)
    P = _to_numpy(covariances).astype(np.float64)
    sol = np.linalg.solve(P, e[..., None])[..., 0]
    return np.sum(e * sol, axis=-1)


def compute_nis(
    innovations: np.ndarray | torch.Tensor,
    innov_covs: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Compute Normalized Innovation Squared (NIS): ``nu_k^T S_k^{-1} nu_k``."""
    return compute_nees(innovations, innov_covs)


def chi2_consistency_bounds(
    dim: int,
    n_runs: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Exact two-sided chi-squared acceptance region for M-run average NEES/NIS.

    Under filter consistency, the average NEES/NIS over ``M`` independent runs
    follows ``chi2(df = M * dim) / M``.
    """
    if dim <= 0 or n_runs <= 0:
        raise ValueError(f"dim and n_runs must be positive, got dim={dim}, n_runs={n_runs}.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}.")
    alpha = 1.0 - confidence
    df = int(dim) * int(n_runs)
    low, high = chi2.ppf([alpha / 2.0, 1.0 - alpha / 2.0], df=df) / float(n_runs)
    return float(low), float(high)


def innovation_acf(
    series: np.ndarray | torch.Tensor,
    max_lag: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sample autocorrelation function (ACF) of a 1D innovation sequence."""
    y = _to_numpy(series).astype(np.float64).ravel()
    y = y - np.mean(y)
    denom = float(np.dot(y, y))
    lags = np.arange(0, max_lag + 1)
    if denom <= 0.0:
        return lags, np.zeros_like(lags, dtype=np.float64)
    acf = np.empty(max_lag + 1, dtype=np.float64)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = float(np.dot(y[:-lag], y[lag:]) / denom)
    return lags, acf


def wrap_angle_deg(angle_deg: np.ndarray | float) -> np.ndarray:
    """Wrap angle differences in degrees to ``(-180, 180]``."""
    arr = np.asarray(angle_deg, dtype=np.float64)
    wrapped = (arr + 180.0) % 360.0 - 180.0
    return np.where(wrapped == -180.0, 180.0, wrapped)


def wrap_angle_rad(angle_rad: np.ndarray | float) -> np.ndarray:
    """Wrap angle differences in radians to ``(-pi, pi]``."""
    arr = np.asarray(angle_rad, dtype=np.float64)
    return (arr + np.pi) % (2.0 * np.pi) - np.pi


def compute_axis_armse(
    est: np.ndarray | torch.Tensor,
    true: np.ndarray | torch.Tensor,
    wrap_deg_indices: Sequence[int] = (),
) -> np.ndarray:
    """Compute per-axis RMS errors for multi-axis navigation states of shape ``(T, D)``."""
    e = _to_numpy(est).astype(np.float64)
    t = _to_numpy(true).astype(np.float64)
    if e.shape != t.shape or e.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays (T, D), got {e.shape} and {t.shape}.")
    diff = e - t
    for idx in wrap_deg_indices:
        diff[:, idx] = wrap_angle_deg(diff[:, idx])
    return np.sqrt(np.mean(diff ** 2, axis=0))


def summarize_seeds(values: Iterable[float], confidence: float = 0.95) -> Dict[str, Any]:
    """Summarize multi-seed metrics with sample SD (ddof=1) and exact Student-t CI."""
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = len(finite)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "sem": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "values": [float(v) for v in arr],
        }
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if n > 1 else float("nan")
    sem = std / (n ** 0.5) if n > 1 else float("nan")
    if n > 1:
        t_crit = float(student_t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half_ci = t_crit * sem
        ci_low, ci_high = mean - half_ci, mean + half_ci
    else:
        ci_low, ci_high = float("nan"), float("nan")
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "median": float(np.median(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "values": [float(v) for v in arr],
    }

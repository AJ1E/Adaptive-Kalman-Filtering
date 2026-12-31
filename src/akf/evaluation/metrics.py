"""State estimation accuracy, covariance identification, and statistical consistency metrics.

Explicitly distinguishes two RMSE conventions that differ by a factor of ``sqrt(n)``:

- ``compute_rmse_euclidean``: ``sqrt(mean_i ||x_hat_{i,k} - x_{i,k}||_2^2)`` (3D Euclidean error norm).
- ``compute_rmse_component``: ``sqrt(mean_{i,j} (x_hat_{i,k,j} - x_{i,k,j})^2) = euclidean / sqrt(n)``.

Also provides:
- Average Log Error (ALE) for diagonal covariance identification across orders of magnitude.
- Exact chi-squared Normalized Estimation Error Squared (NEES) and Normalized Innovation
  Squared (NIS) consistency diagnostics and innovation autocorrelation (ACF).
- Multi-seed statistical aggregation with exact Student-t confidence intervals.
- Paired statistical inference across whole seeds: paired Student-t, bias-corrected and
  accelerated (BCa) bootstrap, Wilcoxon signed-rank, Holm-Bonferroni familywise correction,
  and exact Clopper-Pearson binomial intervals.
- Pre-registered sustained convergence detection for ALE trajectories.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import beta, chi2, norm, wilcoxon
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
    """Summarize multi-seed metrics with sample SD (ddof=1) and exact Student-t CI.

    ``ci_low``/``ci_high`` are computed at the requested ``confidence`` level and
    echoed with a ``confidence`` key. The legacy ``ci95_low``/``ci95_high`` keys
    are retained as backward-compatible aliases of ``ci_low``/``ci_high``.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}.")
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
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "confidence": float(confidence),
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
        "ci_low": ci_low,
        "ci_high": ci_high,
        "confidence": float(confidence),
        "values": [float(v) for v in arr],
    }


def paired_bootstrap_bca_ci(
    diffs: Sequence[float] | np.ndarray,
    n_resamples: int = 20000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Exact bias-corrected and accelerated (BCa) bootstrap CI for paired differences.

    Resamples whole-seed differences (the bootstrap unit is the seed) and returns
    the two-sided BCa interval at the requested ``confidence``. Falls back cleanly
    to the percentile bootstrap interval when ``n < 3``, the jackknife variance is
    zero, or the BCa acceleration/quantile adjustment is not finite/valid.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}.")
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan")

    theta_hat = float(np.mean(arr))
    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_resamples), dtype=np.float64)
    chunk = 4096
    for start in range(0, int(n_resamples), chunk):
        m = min(chunk, int(n_resamples) - start)
        idx = rng.integers(0, n, size=(m, n))
        boot[start : start + m] = arr[idx].mean(axis=1)

    alpha = 1.0 - float(confidence)
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    percentile = (
        float(np.quantile(boot, lo_q)),
        float(np.quantile(boot, hi_q)),
    )
    if n < 3:
        return percentile

    # Jackknife acceleration estimate.
    total = float(np.sum(arr))
    jack = (total - arr) / (n - 1.0)
    jack_mean = float(np.mean(jack))
    u = jack_mean - jack
    denom = float(np.sum(u ** 2))
    if not np.isfinite(denom) or denom <= 0.0:
        return percentile
    acceleration = float(np.sum(u ** 3) / (6.0 * denom ** 1.5))
    if not np.isfinite(acceleration):
        return percentile

    # Bias-correction z0 from bootstrap proportion below the observed statistic.
    prop_less = float(np.mean(boot < theta_hat))
    if prop_less <= 0.0 or prop_less >= 1.0:
        return percentile
    z0 = float(norm.ppf(prop_less))
    if not np.isfinite(z0):
        return percentile

    adjusted_quantiles = []
    for q in (lo_q, hi_q):
        z = float(norm.ppf(q))
        denom_z = 1.0 - acceleration * (z0 + z)
        if not np.isfinite(denom_z) or denom_z <= 0.0:
            return percentile
        z_adj = z0 + (z0 + z) / denom_z
        q_adj = float(norm.cdf(z_adj))
        if not np.isfinite(q_adj):
            return percentile
        adjusted_quantiles.append(min(1.0, max(0.0, q_adj)))

    low, high = np.quantile(boot, adjusted_quantiles)
    low_f, high_f = float(low), float(high)
    if not (np.isfinite(low_f) and np.isfinite(high_f)):
        return percentile
    return low_f, high_f


def paired_comparison_stats(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    practical_margin_pct: float = 0.5,
    n_resamples: int = 20000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired statistical inference for two methods evaluated on the same seeds.

    Computes ``d = a - b`` on finite paired entries only and reports paired
    Student-t inference, BCa bootstrap CI, Wilcoxon signed-rank test, Cohen's
    ``d_z``, and whether the relative difference lies within
    ``practical_margin_pct`` percent. ``n_discordant_failures`` counts pairs
    excluded because at least one member is non-finite/missing.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}.")
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: {a_arr.shape} vs {b_arr.shape}.")
    a_flat = a_arr.ravel()
    b_flat = b_arr.ravel()
    n_total = int(a_flat.size)
    valid = np.isfinite(a_flat) & np.isfinite(b_flat)
    n_valid = int(np.sum(valid))
    n_discordant = n_total - n_valid
    margin = float(practical_margin_pct)
    nan = float("nan")

    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid_pairs": 0,
            "n_discordant_failures": n_discordant,
            "mean_a": nan,
            "mean_b": nan,
            "mean_diff": nan,
            "std_diff": nan,
            "median_diff": nan,
            "pct_diff": nan,
            "pct_diff_per_seed_mean": nan,
            "t_stat": nan,
            "t_pvalue": nan,
            "t_ci_low": nan,
            "t_ci_high": nan,
            "bca_ci_low": nan,
            "bca_ci_high": nan,
            "wilcoxon_stat": nan,
            "wilcoxon_pvalue": nan,
            "cohens_dz": nan,
            "practical_margin_pct": margin,
            "within_practical_margin": False,
        }

    av = a_flat[valid]
    bv = b_flat[valid]
    d = av - bv
    mean_a = float(np.mean(av))
    mean_b = float(np.mean(bv))
    mean_diff = float(np.mean(d))
    std_diff = float(np.std(d, ddof=1)) if n_valid > 1 else nan
    median_diff = float(np.median(d))
    pct_diff = float(100.0 * mean_diff / mean_b) if mean_b != 0.0 else nan
    if np.any(bv != 0.0):
        nz = bv != 0.0
        pct_diff_per_seed_mean = float(np.mean(100.0 * d[nz] / bv[nz]))
    else:
        pct_diff_per_seed_mean = nan

    # Paired Student-t test and CI (two-sided).
    if n_valid > 1:
        if std_diff > 0.0 and np.isfinite(std_diff):
            se = std_diff / math.sqrt(n_valid)
            t_stat = float(mean_diff / se)
            t_pvalue = float(2.0 * student_t.sf(abs(t_stat), df=n_valid - 1))
            t_crit = float(student_t.ppf(0.5 + confidence / 2.0, df=n_valid - 1))
            t_ci_low = float(mean_diff - t_crit * se)
            t_ci_high = float(mean_diff + t_crit * se)
        else:
            # Degenerate zero-variance differences: exact limit of the t statistic.
            if mean_diff == 0.0:
                t_stat = 0.0
                t_pvalue = 1.0
            else:
                t_stat = math.copysign(float("inf"), mean_diff)
                t_pvalue = 0.0
            t_ci_low = float(mean_diff)
            t_ci_high = float(mean_diff)
    else:
        t_stat = nan
        t_pvalue = nan
        t_ci_low = nan
        t_ci_high = nan

    bca_low, bca_high = paired_bootstrap_bca_ci(
        d, n_resamples=n_resamples, confidence=confidence, seed=seed
    )

    # Wilcoxon signed-rank test (all-zero differences are trivially p = 1).
    if np.all(d == 0.0):
        wilcoxon_stat = 0.0
        wilcoxon_pvalue = 1.0
    else:
        try:
            w_res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            wilcoxon_stat = float(w_res.statistic)
            wilcoxon_pvalue = float(w_res.pvalue)
        except ValueError:
            wilcoxon_stat = 0.0
            wilcoxon_pvalue = 1.0

    if n_valid > 1 and np.isfinite(std_diff) and std_diff > 0.0:
        cohens_dz = float(mean_diff / std_diff)
    elif n_valid > 1 and std_diff == 0.0:
        cohens_dz = 0.0 if mean_diff == 0.0 else math.copysign(float("inf"), mean_diff)
    else:
        cohens_dz = nan

    within = bool(np.isfinite(pct_diff) and abs(pct_diff) <= margin)
    return {
        "n_total": n_total,
        "n_valid_pairs": n_valid,
        "n_discordant_failures": n_discordant,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "median_diff": median_diff,
        "pct_diff": pct_diff,
        "pct_diff_per_seed_mean": pct_diff_per_seed_mean,
        "t_stat": t_stat,
        "t_pvalue": t_pvalue,
        "t_ci_low": t_ci_low,
        "t_ci_high": t_ci_high,
        "bca_ci_low": bca_low,
        "bca_ci_high": bca_high,
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_pvalue": wilcoxon_pvalue,
        "cohens_dz": cohens_dz,
        "practical_margin_pct": margin,
        "within_practical_margin": within,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Exact step-down Holm-Bonferroni familywise adjusted p-values, clipped to [0, 1].

    Adjusted values preserve input order. Non-finite entries propagate unchanged
    while still contributing to the total family size ``m = len(p_values)``
    (conservative multiplicity control), sorted after all finite p-values.
    """
    p = np.asarray(list(p_values), dtype=np.float64)
    m = int(p.size)
    if m == 0:
        return []
    sort_key = np.where(np.isfinite(p), p, np.inf)
    order = np.argsort(sort_key, kind="mergesort")
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = p[idx]
        if not np.isfinite(value):
            adjusted[idx] = value
            continue
        raw = max(0.0, float(value)) * (m - rank)
        running_max = max(running_max, raw)
        adjusted[idx] = min(1.0, max(0.0, running_max))
    return [float(v) for v in adjusted]


def clopper_pearson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval for a failure rate.

    Args:
        k: Number of failures (0 <= k <= n).
        n: Number of trials (n > 0).
        confidence: Two-sided confidence level in (0, 1).

    Returns:
        ``(lower, upper)`` bounds in [0, 1].
    """
    k_int = int(k)
    n_int = int(n)
    if n_int <= 0:
        raise ValueError(f"n must be positive, got n={n}.")
    if k_int < 0 or k_int > n_int:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}.")
    alpha = 1.0 - float(confidence)
    lower = 0.0 if k_int == 0 else float(beta.ppf(alpha / 2.0, k_int, n_int - k_int + 1))
    upper = 1.0 if k_int == n_int else float(beta.ppf(1.0 - alpha / 2.0, k_int + 1, n_int - k_int))
    return max(0.0, min(1.0, lower)), max(0.0, min(1.0, upper))


def compute_convergence_step(
    ale_q_seq: Sequence[float] | np.ndarray,
    ale_r_seq: Sequence[float] | np.ndarray | None = None,
    threshold: float = 0.10,
    sustain_steps: int = 100,
) -> Dict[str, Any]:
    """Pre-registered sustained convergence check for ALE trajectories.

    A trajectory is converged when it first completes ``sustain_steps`` consecutive
    steps with ``ale_q <= threshold`` (and ``ale_r <= threshold`` when provided);
    non-finite entries are treated as violations. Returns the 1-indexed
    ``convergence_step`` (end of that first qualifying window, or ``None``),
    ``converged``, ``late_violations`` (violations after confirmation, or all
    violations when never converged), and ``final_window_sustained`` (whether the
    final ``sustain_steps`` steps all satisfy the threshold).
    """
    sustain = int(sustain_steps)
    if sustain < 1:
        raise ValueError(f"sustain_steps must be >= 1, got {sustain_steps}.")
    q = np.asarray(ale_q_seq, dtype=np.float64).ravel()
    ok = np.isfinite(q) & (q <= float(threshold))
    if ale_r_seq is not None:
        r = np.asarray(ale_r_seq, dtype=np.float64).ravel()
        if r.size != q.size:
            raise ValueError(
                f"ale_q_seq and ale_r_seq must have equal length, got {q.size} vs {r.size}."
            )
        ok = ok & np.isfinite(r) & (r <= float(threshold))
    n_steps = int(ok.size)

    run = 0
    conv_index: int | None = None
    for idx in range(n_steps):
        if bool(ok[idx]):
            run += 1
            if run >= sustain:
                conv_index = idx
                break
        else:
            run = 0

    converged = conv_index is not None
    confirmation_step = int(conv_index + 1) if conv_index is not None else None
    if converged and conv_index is not None:
        late_violations = int(np.sum(~ok[conv_index + 1 :]))
    else:
        late_violations = int(np.sum(~ok))
    final_window_sustained = bool(n_steps >= sustain and np.all(ok[-sustain:]))

    return {
        "convergence_step": confirmation_step,
        "confirmation_step": confirmation_step,
        "step": confirmation_step,
        "converged": converged,
        "late_violations": late_violations,
        "final_window_sustained": final_window_sustained,
        "threshold": float(threshold),
        "sustain_steps": sustain,
        "n_steps": n_steps,
    }

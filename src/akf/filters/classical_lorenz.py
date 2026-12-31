"""Classical online adaptive Kalman filtering baselines for 3D nonlinear state estimation.

Implements:
- ``run_shakf``: Sage-Husa forgetting-factor adaptive Kalman filter (literature approximation).
- ``run_vbakf``: Variational Bayesian AKF (Huang et al., IEEE TAC 2018, Algorithm 1).
- ``run_vbrakf``: Beta-Gamma hierarchical robust variational AKF (literature approximation).
- ``run_cd_mle_akf``: Exploratory Coordinate Descent MLE AKF family — SCDAKF, PSCDAKF,
  ICDAKF, and PICDAKF (Cheng et al., IEEE/CAA JAS 2025, Algorithms 1–5).

Every result records its ``implementation_status`` explicitly so verified literature
transcriptions and working approximations are never conflated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch

from akf.evaluation.metrics import (
    compute_ale,
    compute_armse,
    compute_boxplot_stats,
    compute_median_rmse,
    compute_rmse_component,
    compute_rmse_euclidean,
)
from akf.filters.kalman import (
    batched_kf_step,
    gaussian_log_likelihood,
    kalman_predict,
    kalman_update,
)
from akf.utils.seed import CUDATimer


@dataclass
class OnlineBaselineResult:
    """Output container for classical online adaptive Kalman filters."""

    name: str
    x_post: torch.Tensor
    P_post: torch.Tensor
    Q_hist: Optional[torch.Tensor]
    R_hist: torch.Tensor
    rmse_component_seq: object
    rmse_euclidean_seq: object
    armse_component: float
    armse_euclidean: float
    median_rmse_component: float
    median_rmse_euclidean: float
    boxplot_euclidean: Dict[str, float]
    ale_Q_seq: Optional[object]
    ale_R_seq: Optional[object]
    elapsed_sec: float
    cholesky_failures: int
    nan_detected: bool
    extra: Dict[str, object] = field(default_factory=dict)


def _clamp_spd_spectrum(
    mat: torch.Tensor,
    min_eig: float = 1e-8,
    max_eig: Optional[float] = None,
) -> Tuple[torch.Tensor, int, int]:
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    low_hits = int((evals < min_eig).any(dim=-1).sum().item())
    high_hits = int((evals > max_eig).any(dim=-1).sum().item()) if max_eig is not None else 0
    evals_clamped = torch.clamp(evals, min=min_eig, max=max_eig)
    out = torch.bmm(evecs * evals_clamped.unsqueeze(-2), evecs.transpose(-1, -2))
    out = 0.5 * (out + out.transpose(-1, -2))
    return out, low_hits, high_hits


def _ensure_spd_diag_floor(mat: torch.Tensor, min_diag: float = 1e-8) -> torch.Tensor:
    out, _, _ = _clamp_spd_spectrum(mat, min_eig=min_diag, max_eig=None)
    return out


def _pack_online_result(
    name: str,
    x_post: torch.Tensor,
    P_post: torch.Tensor,
    Q_hist: Optional[torch.Tensor],
    R_hist: torch.Tensor,
    x_true: torch.Tensor,
    Q_true: Optional[torch.Tensor],
    R_true: Optional[torch.Tensor],
    elapsed_sec: float,
    chol_fail: int,
    nan_detected: bool,
    extra: Optional[Dict[str, object]] = None,
) -> OnlineBaselineResult:
    rc = compute_rmse_component(x_post, x_true)
    re = compute_rmse_euclidean(x_post, x_true)
    ale_q = compute_ale(Q_hist, Q_true) if (Q_hist is not None and Q_true is not None) else None
    ale_r = compute_ale(R_hist, R_true) if (R_hist is not None and R_true is not None) else None
    return OnlineBaselineResult(
        name=name,
        x_post=x_post,
        P_post=P_post,
        Q_hist=Q_hist,
        R_hist=R_hist,
        rmse_component_seq=rc,
        rmse_euclidean_seq=re,
        armse_component=compute_armse(rc),
        armse_euclidean=compute_armse(re),
        median_rmse_component=compute_median_rmse(rc),
        median_rmse_euclidean=compute_median_rmse(re),
        boxplot_euclidean=compute_boxplot_stats(re),
        ale_Q_seq=ale_q,
        ale_R_seq=ale_r,
        elapsed_sec=elapsed_sec,
        cholesky_failures=chol_fail,
        nan_detected=nan_detected,
        extra=dict(extra) if extra is not None else {},
    )


def _validate_init_scales(init_q_scale: float, init_r_scale: float) -> None:
    for name, value in (("init_q_scale", init_q_scale), ("init_r_scale", init_r_scale)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {value}.")


@torch.no_grad()
def run_shakf(
    z_obs: torch.Tensor,
    x_true: torch.Tensor,
    x0: torch.Tensor,
    P0: torch.Tensor,
    dynamics_fn: Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]],
    Q_true: Optional[torch.Tensor] = None,
    R_true: Optional[torch.Tensor] = None,
    forgetting_b: float = 0.96,
    min_cov: float = 1e-8,
    max_cov: float = 1e4,
    r_mode: str = "keep_prev",
    init_q_scale: float = 1.0,
    init_r_scale: float = 1.0,
) -> OnlineBaselineResult:
    """Sage-Husa Adaptive Kalman Filter (forgetting-factor covariance matching)."""
    _validate_init_scales(init_q_scale, init_r_scale)
    if r_mode not in ("keep_prev", "diag_clamp"):
        raise ValueError(f"Unsupported r_mode: {r_mode!r}.")
    if not (0.0 <= forgetting_b < 1.0):
        raise ValueError(f"forgetting_b must lie in [0, 1), got {forgetting_b}.")
    if min_cov <= 0.0 or max_cov <= min_cov:
        raise ValueError("Require 0 < min_cov < max_cov.")

    B, T, m = z_obs.shape
    n = x0.shape[-1]
    device, dtype = z_obs.device, z_obs.dtype

    x_curr = x0.unsqueeze(0).expand(B, -1).clone()
    P_curr = P0.unsqueeze(0).expand(B, -1, -1).clone()
    Q_est = (init_q_scale * torch.eye(n, device=device, dtype=dtype)).repeat(B, 1, 1)
    R_est = (init_r_scale * torch.eye(m, device=device, dtype=dtype)).repeat(B, 1, 1)

    x_hist = z_obs.new_empty((B, T, n))
    P_hist = z_obs.new_empty((B, T, n, n))
    Q_hist = z_obs.new_empty((B, T, n, n))
    R_hist = z_obs.new_empty((B, T, m, m))
    chol_fail = 0
    nan_detected = False

    with CUDATimer(device) as timer:
        for k in range(1, T + 1):
            d_k = (1.0 - forgetting_b) / (1.0 - forgetting_b ** float(k))
            z_k = z_obs[:, k - 1, :]
            F_k, H_k = dynamics_fn(x_curr, k)
            F_b = F_k.unsqueeze(0).expand(B, -1, -1) if F_k.ndim == 2 else F_k
            H_b = H_k.unsqueeze(0).expand(B, -1, -1) if H_k.ndim == 2 else H_k

            x_pred, P_pred = kalman_predict(x_curr, P_curr, F_b, Q_est)
            z_pred = torch.bmm(H_b, x_pred.unsqueeze(-1)).squeeze(-1)
            innov = z_k - z_pred

            yyT = torch.bmm(innov.unsqueeze(-1), innov.unsqueeze(1))
            HPH = torch.bmm(torch.bmm(H_b, P_pred), H_b.transpose(-1, -2))
            R_cand = (1.0 - d_k) * R_est + d_k * (yyT - HPH)

            if r_mode == "diag_clamp":
                r_diag = torch.clamp(torch.diagonal(R_cand, dim1=-2, dim2=-1), min=min_cov, max=max_cov)
                R_est = torch.diag_embed(r_diag)
            else:
                R_sym = 0.5 * (R_cand + R_cand.transpose(-1, -2))
                evals_r = torch.linalg.eigvalsh(R_sym)
                ok_r = ((evals_r[:, 0] > min_cov) & (evals_r[:, -1] <= max_cov)).view(B, 1, 1)
                # Keep previous SPD R_est whenever R_cand is non-SPD (including k=1 where
                # d_1=1 yields rank-1 e e^T - H P^- H^T; avoids trapping R at min_cov floor)
                R_est = torch.where(ok_r, R_sym, R_est)

            x_post, P_post, _, _, K_k, ok_u = kalman_update(
                x_pred, P_pred, z_k, H_b, R_est, joseph=True, symmetrize=True
            )
            if not ok_u:
                chol_fail += 1

            Ky = torch.bmm(K_k, innov.unsqueeze(-1))
            KyKyT = torch.bmm(Ky, Ky.transpose(-1, -2))
            FPF = torch.bmm(torch.bmm(F_b, P_curr), F_b.transpose(-1, -2))
            Q_cand = (1.0 - d_k) * Q_est + d_k * (KyKyT + P_post - FPF)
            Q_sym = 0.5 * (Q_cand + Q_cand.transpose(-1, -2))
            evals_q = torch.linalg.eigvalsh(Q_sym)
            ok_q = ((evals_q[:, 0] > min_cov) & (evals_q[:, -1] <= max_cov)).view(B, 1, 1)
            Q_est = torch.where(ok_q, Q_sym, Q_est)

            x_curr, P_curr = x_post, P_post
            if not (
                torch.isfinite(x_curr).all().item()
                and torch.isfinite(Q_est).all().item()
                and torch.isfinite(R_est).all().item()
            ):
                nan_detected = True

            x_hist[:, k - 1, :] = x_curr
            P_hist[:, k - 1, :, :] = P_curr
            Q_hist[:, k - 1, :, :] = Q_est
            R_hist[:, k - 1, :, :] = R_est

    return _pack_online_result(
        "SHAKF",
        x_hist,
        P_hist,
        Q_hist,
        R_hist,
        x_true,
        Q_true,
        R_true,
        timer.elapsed_sec,
        chol_fail,
        nan_detected,
        extra={
            "forgetting_b": forgetting_b,
            "r_mode": r_mode,
            "implementation_status": "literature_approximation",
        },
    )


@torch.no_grad()
def run_vbakf(
    z_obs: torch.Tensor,
    x_true: torch.Tensor,
    x0: torch.Tensor,
    P0: torch.Tensor,
    dynamics_fn: Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]],
    Q_true: Optional[torch.Tensor] = None,
    R_true: Optional[torch.Tensor] = None,
    tau_P: float = 3.0,
    tau_R: float = 3.0,
    rho: float = 1.0 - math.exp(-4.0),
    num_vb_iters: int = 10,
    min_cov: float = 1e-8,
    init_q_scale: float = 1.0,
    init_r_scale: float = 1.0,
) -> OnlineBaselineResult:
    """Variational Bayesian Adaptive Kalman Filter (Huang et al., IEEE TAC 2018, Alg. 1)."""
    _validate_init_scales(init_q_scale, init_r_scale)
    B, T, m = z_obs.shape
    n = x0.shape[-1]
    device, dtype = z_obs.device, z_obs.dtype

    x_curr = x0.unsqueeze(0).expand(B, -1).clone()
    P_curr = P0.unsqueeze(0).expand(B, -1, -1).clone()
    Q_nom = (init_q_scale * torch.eye(n, device=device, dtype=dtype)).expand(B, -1, -1)

    u_curr = float(m + float(tau_R) + 1.0)
    U_curr = (float(tau_R) * init_r_scale * torch.eye(m, device=device, dtype=dtype)).repeat(B, 1, 1)

    x_hist = z_obs.new_empty((B, T, n))
    P_hist = z_obs.new_empty((B, T, n, n))
    R_hist = z_obs.new_empty((B, T, m, m))
    chol_fail = 0
    nan_detected = False

    with CUDATimer(device) as timer:
        for k in range(1, T + 1):
            z_k = z_obs[:, k - 1, :]
            F_k, H_k = dynamics_fn(x_curr, k)
            F_b = F_k.unsqueeze(0).expand(B, -1, -1) if F_k.ndim == 2 else F_k
            H_b = H_k.unsqueeze(0).expand(B, -1, -1) if H_k.ndim == 2 else H_k

            x_pred, P_pred_nom = kalman_predict(x_curr, P_curr, F_b, Q_nom)
            P_pred_nom = 0.5 * (P_pred_nom + P_pred_nom.transpose(-1, -2))

            t_hat = float(tau_P) + n + 1.0
            T_hat = float(tau_P) * P_pred_nom
            u_hat = float(rho) * (u_curr - m - 1.0) + m + 1.0
            U_hat = float(rho) * U_curr
            u_post = u_hat + 1.0
            t_post = t_hat + 1.0

            x_vb = x_pred.clone()
            P_vb = P_pred_nom.clone()
            U_post = U_hat
            R_est = _ensure_spd_diag_floor(U_hat / max(u_hat - m - 1.0, 1e-6), min_diag=min_cov)

            for _ in range(int(num_vb_iters)):
                dx = x_vb - x_pred
                A_k = torch.bmm(dx.unsqueeze(-1), dx.unsqueeze(1)) + P_vb
                T_post = T_hat + A_k
                err = z_k - torch.bmm(H_b, x_vb.unsqueeze(-1)).squeeze(-1)
                B_k = torch.bmm(err.unsqueeze(-1), err.unsqueeze(1)) + torch.bmm(
                    torch.bmm(H_b, P_vb), H_b.transpose(-1, -2)
                )
                U_post = U_hat + B_k
                P_pred_est = _ensure_spd_diag_floor(
                    T_post / max(t_post - n - 1.0, 1e-6), min_diag=min_cov
                )
                R_est = _ensure_spd_diag_floor(
                    U_post / max(u_post - m - 1.0, 1e-6), min_diag=min_cov
                )
                x_vb, P_vb, _, _, _, ok_u = kalman_update(
                    x_pred, P_pred_est, z_k, H_b, R_est, joseph=True, symmetrize=True
                )
                if not ok_u:
                    chol_fail += 1

            x_curr, P_curr = x_vb, P_vb
            u_curr, U_curr = u_post, U_post
            if not (torch.isfinite(x_curr).all().item() and torch.isfinite(R_est).all().item()):
                nan_detected = True

            x_hist[:, k - 1, :] = x_curr
            P_hist[:, k - 1, :, :] = P_curr
            R_hist[:, k - 1, :, :] = R_est

    return _pack_online_result(
        "VBAKF",
        x_hist,
        P_hist,
        None,
        R_hist,
        x_true,
        Q_true,
        R_true,
        timer.elapsed_sec,
        chol_fail,
        nan_detected,
        extra={
            "tau_P": float(tau_P),
            "tau_R": float(tau_R),
            "rho": float(rho),
            "num_vb_iters": int(num_vb_iters),
            "implementation_status": "verified_literature",
        },
    )


@torch.no_grad()
def run_vbrakf(
    z_obs: torch.Tensor,
    x_true: torch.Tensor,
    x0: torch.Tensor,
    P0: torch.Tensor,
    dynamics_fn: Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]],
    Q_true: Optional[torch.Tensor] = None,
    R_true: Optional[torch.Tensor] = None,
    tau_P: float = 3.0,
    tau_R: float = 3.0,
    rho: float = 1.0 - math.exp(-4.0),
    num_vb_iters: int = 10,
    e0: float = 0.85,
    a0: float = 5.0,
    b0: float = 50.0,
    min_cov: float = 1e-8,
    init_q_scale: float = 1.0,
    init_r_scale: float = 1.0,
) -> OnlineBaselineResult:
    """Beta-Gamma hierarchical robust variational Bayesian AKF (literature approximation)."""
    _validate_init_scales(init_q_scale, init_r_scale)
    eff_e0 = min(max(float(e0), 1e-6), 1.0 - 1e-6)
    eff_f0 = 1.0 - eff_e0
    eff_a0, eff_b0 = float(a0), float(b0)

    B, T, m = z_obs.shape
    n = x0.shape[-1]
    device, dtype = z_obs.device, z_obs.dtype

    x_curr = x0.unsqueeze(0).expand(B, -1).clone()
    P_curr = P0.unsqueeze(0).expand(B, -1, -1).clone()
    Q_nom = (init_q_scale * torch.eye(n, device=device, dtype=dtype)).expand(B, -1, -1)

    u_curr = float(m + float(tau_R) + 1.0)
    U_curr = (float(tau_R) * init_r_scale * torch.eye(m, device=device, dtype=dtype)).repeat(B, 1, 1)
    init_log_lam = float(torch.digamma(torch.tensor(eff_a0, dtype=torch.float64)).item()) - math.log(eff_b0)

    x_hist = z_obs.new_empty((B, T, n))
    P_hist = z_obs.new_empty((B, T, n, n))
    R_hist = z_obs.new_empty((B, T, m, m))
    chol_fail = 0
    nan_detected = False

    with CUDATimer(device) as timer:
        for k in range(1, T + 1):
            z_k = z_obs[:, k - 1, :]
            F_k, H_k = dynamics_fn(x_curr, k)
            F_b = F_k.unsqueeze(0).expand(B, -1, -1) if F_k.ndim == 2 else F_k
            H_b = H_k.unsqueeze(0).expand(B, -1, -1) if H_k.ndim == 2 else H_k

            x_pred, P_pred_nom = kalman_predict(x_curr, P_curr, F_b, Q_nom)
            P_pred_nom = 0.5 * (P_pred_nom + P_pred_nom.transpose(-1, -2))

            t_hat = float(tau_P) + n + 1.0
            T_hat = float(tau_P) * P_pred_nom
            u_hat = float(rho) * (u_curr - m - 1.0) + m + 1.0
            U_hat = float(rho) * U_curr
            u_post = u_hat + 1.0
            t_post = t_hat + 1.0

            P_pred_est = P_pred_nom.clone()
            R_est = _ensure_spd_diag_floor(U_hat / max(u_hat - m - 1.0, 1e-6), min_diag=min_cov)

            prob_p = torch.full((B,), eff_e0, device=device, dtype=dtype)
            prob_r = torch.full((B,), eff_e0, device=device, dtype=dtype)
            lam_p = torch.full((B,), eff_a0 / eff_b0, device=device, dtype=dtype)
            lam_r = torch.full((B,), eff_a0 / eff_b0, device=device, dtype=dtype)
            log_lam_p = torch.full((B,), init_log_lam, device=device, dtype=dtype)
            log_lam_r = torch.full((B,), init_log_lam, device=device, dtype=dtype)
            e_p, f_p = prob_p + eff_e0, (1.0 - prob_p) + eff_f0
            e_r, f_r = prob_r + eff_e0, (1.0 - prob_r) + eff_f0

            x_vb = x_pred.clone()
            P_vb = P_pred_est.clone()
            U_post = U_hat

            for _ in range(int(num_vb_iters)):
                w_p = torch.clamp(prob_p + (1.0 - prob_p) * lam_p, min=1e-8).view(B, 1, 1)
                w_r = torch.clamp(prob_r + (1.0 - prob_r) * lam_r, min=1e-8).view(B, 1, 1)
                x_vb, P_vb, _, _, _, ok_u = kalman_update(
                    x_pred, P_pred_est / w_p, z_k, H_b, R_est / w_r, joseph=True, symmetrize=True
                )
                if not ok_u:
                    chol_fail += 1

                dx = x_vb - x_pred
                A_k = torch.bmm(dx.unsqueeze(-1), dx.unsqueeze(1)) + P_vb
                err = z_k - torch.bmm(H_b, x_vb.unsqueeze(-1)).squeeze(-1)
                B_k = torch.bmm(err.unsqueeze(-1), err.unsqueeze(1)) + torch.bmm(
                    torch.bmm(H_b, P_vb), H_b.transpose(-1, -2)
                )

                # Cyclicity of the trace allows a solve instead of an explicit inverse.
                p_solved = torch.linalg.solve(P_pred_est, A_k)
                r_solved = torch.linalg.solve(R_est, B_k)
                tr_p = torch.diagonal(p_solved, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
                tr_r = torch.diagonal(r_solved, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)

                elog_pi_p = torch.digamma(e_p) - torch.digamma(e_p + f_p)
                elog_1m_p = torch.digamma(f_p) - torch.digamma(e_p + f_p)
                prob_p = torch.sigmoid(
                    (elog_pi_p - 0.5 * tr_p) - (elog_1m_p + 0.5 * n * log_lam_p - 0.5 * lam_p * tr_p)
                )

                elog_pi_r = torch.digamma(e_r) - torch.digamma(e_r + f_r)
                elog_1m_r = torch.digamma(f_r) - torch.digamma(e_r + f_r)
                prob_r = torch.sigmoid(
                    (elog_pi_r - 0.5 * tr_r) - (elog_1m_r + 0.5 * m * log_lam_r - 0.5 * lam_r * tr_r)
                )

                a_p = eff_a0 + 0.5 * n * (1.0 - prob_p)
                b_p = torch.clamp(eff_b0 + 0.5 * (1.0 - prob_p) * tr_p, min=1e-12)
                lam_p = a_p / b_p
                log_lam_p = torch.digamma(a_p) - torch.log(b_p)

                a_r = eff_a0 + 0.5 * m * (1.0 - prob_r)
                b_r = torch.clamp(eff_b0 + 0.5 * (1.0 - prob_r) * tr_r, min=1e-12)
                lam_r = a_r / b_r
                log_lam_r = torch.digamma(a_r) - torch.log(b_r)

                e_p, f_p = eff_e0 + prob_p, eff_f0 + (1.0 - prob_p)
                e_r, f_r = eff_e0 + prob_r, eff_f0 + (1.0 - prob_r)

                w_p = torch.clamp(prob_p + (1.0 - prob_p) * lam_p, min=1e-8).view(B, 1, 1)
                w_r = torch.clamp(prob_r + (1.0 - prob_r) * lam_r, min=1e-8).view(B, 1, 1)
                P_pred_est = _ensure_spd_diag_floor(
                    (T_hat + w_p * A_k) / max(t_post - n - 1.0, 1e-6), min_diag=min_cov
                )
                U_post = U_hat + w_r * B_k
                R_est = _ensure_spd_diag_floor(
                    U_post / max(u_post - m - 1.0, 1e-6), min_diag=min_cov
                )

            x_curr, P_curr = x_vb, P_vb
            u_curr, U_curr = u_post, U_post
            if not (torch.isfinite(x_curr).all().item() and torch.isfinite(R_est).all().item()):
                nan_detected = True

            x_hist[:, k - 1, :] = x_curr
            P_hist[:, k - 1, :, :] = P_curr
            R_hist[:, k - 1, :, :] = R_est

    return _pack_online_result(
        "VBRAKF",
        x_hist,
        P_hist,
        None,
        R_hist,
        x_true,
        Q_true,
        R_true,
        timer.elapsed_sec,
        chol_fail,
        nan_detected,
        extra={
            "e0": eff_e0,
            "a0": eff_a0,
            "b0": eff_b0,
            "implementation_status": "literature_approximation",
        },
    )


_CD_COST_PENALTY = 1e30


@torch.no_grad()
def _cd_cost_term(innov: torch.Tensor, S_k: torch.Tensor, cholesky_ok: bool) -> torch.Tensor:
    # A batch-wide flag cannot identify which replay trajectories are usable.
    likelihood, _ = gaussian_log_likelihood(innov, S_k, include_const=False)
    term = -2.0 * likelihood
    return torch.where(torch.isfinite(term), term, torch.full_like(term, _CD_COST_PENALTY))


@torch.no_grad()
def _cd_calc_step(
    x_prev: torch.Tensor,
    P_prev: torch.Tensor,
    z_j: torch.Tensor,
    F_j: torch.Tensor,
    H_j: torch.Tensor,
    Q_mat: torch.Tensor,
    R_mat: torch.Tensor,
    joseph: bool,
    symmetrize: bool,
    x_safe: torch.Tensor,
    P_safe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_pred, P_pred = kalman_predict(x_prev, P_prev, F_j, Q_mat)
    x_post, P_post, innov, S_k, _, ok = kalman_update(
        x_pred, P_pred, z_j, H_j, R_mat, joseph=joseph, symmetrize=symmetrize
    )
    term = _cd_cost_term(innov, S_k, ok)
    bad = (~torch.isfinite(x_post).all(dim=-1)) | (
        ~torch.isfinite(P_post).all(dim=-1).all(dim=-1)
    )
    if bool(bad.any().item()):
        x_post = torch.where(bad.unsqueeze(-1), x_safe, x_post)
        P_post = torch.where(bad.view(-1, 1, 1), P_safe, P_post)
        term = torch.where(bad, torch.full_like(term, _CD_COST_PENALTY), term)
    return term, x_post, P_post


@torch.no_grad()
def _cd_fixed_backtrack_window_cost(
    x_anchors: List[torch.Tensor],
    P_anchors: List[torch.Tensor],
    z_ext: torch.Tensor,
    F_ext: List[torch.Tensor],
    H_ext: List[torch.Tensor],
    Q_mat: torch.Tensor,
    R_mat: torch.Tensor,
    backtrack_length: int,
    joseph: bool,
    symmetrize: bool,
) -> torch.Tensor:
    B = z_ext.shape[0]
    total = z_ext.new_zeros((B,))
    failed = torch.zeros_like(total, dtype=torch.bool)
    for idx in range(len(x_anchors)):
        x, P = x_anchors[idx], P_anchors[idx]
        x_safe, P_safe = x, P
        term = z_ext.new_zeros((B,))
        for j in range(backtrack_length):
            pos = idx + j
            term, x, P = _cd_calc_step(
                x, P, z_ext[:, pos, :], F_ext[pos], H_ext[pos], Q_mat, R_mat,
                joseph, symmetrize, x_safe, P_safe,
            )
            # Only the last term is scored, but every replay step must succeed.
            failed |= ~torch.isfinite(term) | (term >= _CD_COST_PENALTY)
        total = total + term
    return total.masked_fill(failed | ~torch.isfinite(total), _CD_COST_PENALTY)


@torch.no_grad()
def _cd_point_backtrack_window_cost(
    x_anchor: torch.Tensor,
    P_anchor: torch.Tensor,
    z_win: torch.Tensor,
    F_win: List[torch.Tensor],
    H_win: List[torch.Tensor],
    Q_mat: torch.Tensor,
    R_mat: torch.Tensor,
    joseph: bool,
    symmetrize: bool,
) -> torch.Tensor:
    B = z_win.shape[0]
    x, P = x_anchor, P_anchor
    total = z_win.new_zeros((B,))
    failed = torch.zeros_like(total, dtype=torch.bool)
    for idx in range(z_win.shape[1]):
        term, x, P = _cd_calc_step(
            x, P, z_win[:, idx, :], F_win[idx], H_win[idx], Q_mat, R_mat,
            joseph, symmetrize, x_anchor, P_anchor,
        )
        failed |= ~torch.isfinite(term) | (term >= _CD_COST_PENALTY)
        total = total + term
    return total.masked_fill(failed | ~torch.isfinite(total), _CD_COST_PENALTY)


@torch.no_grad()
def _ecdm_one_step(
    log_theta: torch.Tensor,
    rho: torch.Tensor,
    next_coord: int,
    cost_old: torch.Tensor,
    cost_ex: torch.Tensor,
    *,
    min_log_var: float,
    max_log_var: float,
    rho_bound: float,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    d = int(next_coord)
    cand = log_theta.clone()
    cand[:, d] = torch.clamp(
        log_theta[:, d] + torch.log(rho[:, d]), min=min_log_var, max=max_log_var
    )
    accept = (
        torch.isfinite(cost_old) & torch.isfinite(cost_ex)
        & (cost_ex < _CD_COST_PENALTY) & (cost_old > cost_ex)
    )
    new_theta = log_theta.clone()
    new_theta[:, d] = torch.where(accept, cand[:, d], log_theta[:, d])
    rho_d = torch.where(accept, rho[:, d], 1.0 / rho[:, d])
    rho_next = torch.where(
        rho_d > 1.0,
        torch.clamp(alpha * rho_d, min=rho_bound),
        torch.clamp(rho_d / alpha, max=1.0 / rho_bound),
    )
    new_rho = rho.clone()
    new_rho[:, d] = rho_next
    return new_theta, new_rho, (d + 1) % int(log_theta.shape[-1]), accept


@torch.no_grad()
def run_cd_mle_akf(
    variant: str,
    z_obs: torch.Tensor,
    x_true: torch.Tensor,
    x0: torch.Tensor,
    P0: torch.Tensor,
    dynamics_fn: Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]],
    Q_true: Optional[torch.Tensor] = None,
    R_true: Optional[torch.Tensor] = None,
    window_size: int = 5,
    num_cd_cycles: int = 1,
    min_log_var: float = -12.0,
    max_log_var: float = 8.0,
    joseph: bool = True,
    symmetrize: bool = True,
    rho_init: float = 1.5,
    rho_bound: float = 1.01,
    step_update_factor: float = 0.999,
    backtrack_length: int = 3,
    init_q_scale: float = 1.0,
    init_r_scale: float = 1.0,
) -> OnlineBaselineResult:
    """Exploratory Coordinate Descent MLE AKF family (Cheng et al., IEEE/CAA JAS 2025).

    Supports all four variants:
        - ``"SCDAKF"``: Sliding window + fixed-length backtracking.
        - ``"PSCDAKF"``: Sliding window + point backtracking.
        - ``"ICDAKF"``: Intermittent window + fixed-length backtracking.
        - ``"PICDAKF"``: Intermittent window + point backtracking.
    """
    _validate_init_scales(init_q_scale, init_r_scale)
    valid_variants = ("SCDAKF", "PSCDAKF", "ICDAKF", "PICDAKF")
    if variant not in valid_variants:
        raise ValueError(f"variant must be in {valid_variants}, got {variant!r}.")
    if window_size < 1 or backtrack_length < 1 or num_cd_cycles < 1:
        raise ValueError("window_size, backtrack_length, and num_cd_cycles must be >= 1.")

    intermittent = variant in ("ICDAKF", "PICDAKF")
    backtracking = variant in ("PSCDAKF", "PICDAKF")
    B, T, m = z_obs.shape
    n = x0.shape[-1]
    device, dtype = z_obs.device, z_obs.dtype
    dim_total = n + m
    N = int(window_size)
    backtrack_len = int(backtrack_length)

    log_q, log_r = math.log(init_q_scale), math.log(init_r_scale)
    if not (min_log_var <= log_q <= max_log_var and min_log_var <= log_r <= max_log_var):
        raise ValueError(
            f"Logarithms of init_q_scale and init_r_scale must lie in [{min_log_var}, {max_log_var}]."
        )
    log_theta = torch.empty((B, dim_total), device=device, dtype=dtype)
    log_theta[:, :n] = log_q
    log_theta[:, n:] = log_r
    rho = torch.full((B, dim_total), float(rho_init), device=device, dtype=dtype)
    next_coord = 0

    def _build_candidate(theta: torch.Tensor, coord: int) -> torch.Tensor:
        cand = theta.clone()
        cand[:, coord] = torch.clamp(
            theta[:, coord] + torch.log(rho[:, coord]), min=min_log_var, max=max_log_var
        )
        return cand

    def _covs(theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.diag_embed(torch.exp(theta[:, :n])),
            torch.diag_embed(torch.exp(theta[:, n:])),
        )

    log_theta_ex = _build_candidate(log_theta, next_coord)
    x_curr = x0.unsqueeze(0).expand(B, -1).clone()
    P_curr = P0.unsqueeze(0).expand(B, -1, -1).clone()

    x_posts: List[torch.Tensor] = [x_curr.clone()]
    P_posts: List[torch.Tensor] = [P_curr.clone()]
    xbase = 0
    F_list: List[torch.Tensor] = []
    H_list: List[torch.Tensor] = []
    fbase = 1

    x_hist = z_obs.new_empty((B, T, n))
    P_hist = z_obs.new_empty((B, T, n, n))
    Q_hist = z_obs.new_empty((B, T, n, n))
    R_hist = z_obs.new_empty((B, T, m, m))
    chol_fail = 0
    nan_detected = False
    n_accept = 0
    n_reject = 0
    n_updates = 0

    first_k = N if backtracking else (N + backtrack_len - 1)
    keep = N + backtrack_len + 3

    def _window_cost(theta: torch.Tensor, k: int) -> torch.Tensor:
        Q_mat, R_mat = _covs(theta)
        if backtracking:
            t0 = k - N
            return _cd_point_backtrack_window_cost(
                x_posts[t0 - xbase],
                P_posts[t0 - xbase],
                z_obs[:, t0:k, :],
                [F_list[t - fbase] for t in range(t0 + 1, k + 1)],
                [H_list[t - fbase] for t in range(t0 + 1, k + 1)],
                Q_mat, R_mat, joseph, symmetrize,
            )
        t_ext0 = k - N + 2 - backtrack_len
        return _cd_fixed_backtrack_window_cost(
            [x_posts[t - xbase] for t in range(k - N + 1 - backtrack_len, k - backtrack_len + 1)],
            [P_posts[t - xbase] for t in range(k - N + 1 - backtrack_len, k - backtrack_len + 1)],
            z_obs[:, t_ext0 - 1 : k, :],
            [F_list[t - fbase] for t in range(t_ext0, k + 1)],
            [H_list[t - fbase] for t in range(t_ext0, k + 1)],
            Q_mat, R_mat, backtrack_len, joseph, symmetrize,
        )

    with CUDATimer(device) as timer:
        for k in range(1, T + 1):
            z_k = z_obs[:, k - 1, :]
            F_k, H_k = dynamics_fn(x_curr, k)
            F_b = F_k.unsqueeze(0).expand(B, -1, -1) if F_k.ndim == 2 else F_k
            H_b = H_k.unsqueeze(0).expand(B, -1, -1) if H_k.ndim == 2 else H_k
            F_list.append(F_b)
            H_list.append(H_b)

            should_update = (k >= first_k) and ((k % N == 0) if intermittent else True)
            if should_update:
                for _ in range(int(num_cd_cycles)):
                    coord = int(next_coord)
                    cost_old = _window_cost(log_theta, k)
                    cost_ex = _window_cost(log_theta_ex, k)
                    log_theta, rho, next_coord, accept = _ecdm_one_step(
                        log_theta, rho, coord, cost_old, cost_ex,
                        min_log_var=min_log_var, max_log_var=max_log_var,
                        rho_bound=float(rho_bound), alpha=float(step_update_factor),
                    )
                    n_accept += int(accept.sum().item())
                    n_reject += int((~accept).sum().item())
                    n_updates += 1
                    log_theta_ex = _build_candidate(log_theta, next_coord)

            Q_cur, R_cur = _covs(log_theta)
            step = batched_kf_step(
                x_curr, P_curr, z_k, F_b, H_b, Q_cur, R_cur,
                joseph=joseph, symmetrize=symmetrize,
            )
            if not step["cholesky_ok"]:
                chol_fail += 1
            x_curr = step["x_post"]  # type: ignore[assignment]
            P_curr = step["P_post"]  # type: ignore[assignment]

            x_posts.append(x_curr.clone())
            P_posts.append(P_curr.clone())
            while len(x_posts) > keep:
                x_posts.pop(0)
                P_posts.pop(0)
                xbase += 1
            while len(F_list) > keep:
                F_list.pop(0)
                H_list.pop(0)
                fbase += 1

            if not (
                torch.isfinite(x_curr).all().item()
                and torch.isfinite(Q_cur).all().item()
                and torch.isfinite(R_cur).all().item()
            ):
                nan_detected = True

            x_hist[:, k - 1, :] = x_curr
            P_hist[:, k - 1, :, :] = P_curr
            Q_hist[:, k - 1, :, :] = Q_cur
            R_hist[:, k - 1, :, :] = R_cur

    return _pack_online_result(
        variant,
        x_hist,
        P_hist,
        Q_hist,
        R_hist,
        x_true,
        Q_true,
        R_true,
        timer.elapsed_sec,
        chol_fail,
        nan_detected,
        extra={
            "window_size": N,
            "backtrack_length": backtrack_len,
            "ecdm_updates": n_updates,
            "ecdm_accept_count": n_accept,
            "ecdm_reject_count": n_reject,
            "implementation_status": "verified_literature",
        },
    )

"""Differentiable batched Kalman filter recursion and Gaussian innovation log-likelihood.

Implements batched prediction, update (standard ``(I - K H) P^-`` and Joseph
stabilized forms), single-Cholesky gain/likelihood reuse, and a consistent
right-solve variant that avoids asymmetric triangle assumptions when covariance
symmetrization is disabled.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch


def _broadcast_mat(mat: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Broadcast a 2D ``(r, c)`` or ``(1, r, c)`` matrix to ``(B, r, c)``."""
    if mat.ndim == 2:
        return mat.unsqueeze(0).expand(batch_size, -1, -1)
    if mat.ndim == 3:
        if mat.shape[0] == 1 and batch_size > 1:
            return mat.expand(batch_size, -1, -1)
        if mat.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: matrix has B={mat.shape[0]}, state has B={batch_size}."
            )
        return mat
    raise ValueError(f"Expected 2D or 3D matrix tensor, got ndim={mat.ndim}.")


def kalman_predict(
    x_prev: torch.Tensor,
    P_prev: torch.Tensor,
    F_k: torch.Tensor,
    Q_k: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched Kalman prediction step.

    Computes:
        ``x_k^- = F_k x_{k-1}^+``
        ``P_k^- = F_k P_{k-1}^+ F_k^T + Q_k``

    Args:
        x_prev: Posterior state at ``k-1``, shape ``(B, n)``.
        P_prev: Posterior covariance at ``k-1``, shape ``(B, n, n)``.
        F_k: State transition matrix, shape ``(n, n)`` or ``(B, n, n)``.
        Q_k: Process noise covariance, shape ``(n, n)`` or ``(B, n, n)``.

    Returns:
        Tuple ``(x_pred, P_pred)`` of shapes ``(B, n)`` and ``(B, n, n)``.
    """
    B = x_prev.shape[0]
    F_b = _broadcast_mat(F_k, B)
    Q_b = _broadcast_mat(Q_k, B)

    x_pred = torch.bmm(F_b, x_prev.unsqueeze(-1)).squeeze(-1)
    P_pred = torch.bmm(torch.bmm(F_b, P_prev), F_b.transpose(-1, -2)) + Q_b
    return x_pred, P_pred


def gaussian_log_likelihood(
    innov: torch.Tensor,
    S_k: torch.Tensor,
    include_const: bool = True,
    L_S: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, bool]:
    """Compute batched Gaussian observation log-likelihood from innovations.

    ``r_k = -0.5 * (m * ln(2*pi) + ln|S_k| + e_k^T S_k^{-1} e_k)``

    Args:
        innov: Innovation vectors ``e_k = z_k - H_k x_k^-``, shape ``(B, m)``.
        S_k: Innovation covariance ``S_k = H_k P_k^- H_k^T + R_k``, shape ``(B, m, m)``.
        include_const: Whether to include the ``-0.5 * m * ln(2*pi)`` constant.
        L_S: Optional precomputed lower Cholesky factor of ``S_k``.

    Returns:
        Tuple ``(r_k, cholesky_ok)`` where ``r_k`` has shape ``(B,)`` and
        ``cholesky_ok`` indicates whether all ``S_k`` passed Cholesky factorization.
    """
    m = innov.shape[-1]
    if L_S is not None:
        cholesky_ok = True
    else:
        L_S, info = torch.linalg.cholesky_ex(S_k)
        cholesky_ok = bool((info == 0).all().item())

    if cholesky_ok:
        logdet = 2.0 * torch.log(torch.diagonal(L_S, dim1=-2, dim2=-1)).sum(dim=-1)
        sol = torch.cholesky_solve(innov.unsqueeze(-1), L_S)
        quad = torch.bmm(innov.unsqueeze(1), sol).squeeze(-1).squeeze(-1)
    else:
        # Reject any non-SPD innovation covariance explicitly (never accept sign>0 indefinite matrices)
        L_chk, info_chk = torch.linalg.cholesky_ex(S_k)
        valid = info_chk == 0
        nan_vec = torch.full((innov.shape[0],), float("nan"), device=S_k.device, dtype=S_k.dtype)
        logdet = nan_vec.clone()
        quad = nan_vec.clone()
        if bool(valid.any().item()):
            L_v = L_chk[valid]
            e_v = innov[valid]
            logdet[valid] = 2.0 * torch.log(torch.diagonal(L_v, dim1=-2, dim2=-1)).sum(dim=-1)
            sol_v = torch.cholesky_solve(e_v.unsqueeze(-1), L_v)
            quad[valid] = torch.bmm(e_v.unsqueeze(1), sol_v).squeeze(-1).squeeze(-1)

    const = m * math.log(2.0 * math.pi) if include_const else 0.0
    r_k = -0.5 * (const + logdet + quad)
    return r_k, cholesky_ok


def kalman_update(
    x_pred: torch.Tensor,
    P_pred: torch.Tensor,
    z_k: torch.Tensor,
    H_k: torch.Tensor,
    R_k: torch.Tensor,
    joseph: bool = False,
    symmetrize: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Batched Kalman measurement update step.

    Args:
        x_pred: Prior state ``x_k^-``, shape ``(B, n)``.
        P_pred: Prior covariance ``P_k^-``, shape ``(B, n, n)``.
        z_k: Measurement ``z_k``, shape ``(B, m)``.
        H_k: Observation matrix, shape ``(m, n)`` or ``(B, m, n)``.
        R_k: Measurement noise covariance, shape ``(m, m)`` or ``(B, m, m)``.
        joseph: If True, use the numerically stabilized Joseph form
            ``(I - K H) P^- (I - K H)^T + K R K^T``; if False, use ``(I - K H) P^-``.
        symmetrize: If True, enforce ``0.5 * (P_post + P_post^T)``.

    Returns:
        Tuple ``(x_post, P_post, innov, S_k, K_k, cholesky_ok)``.
    """
    B, n = x_pred.shape
    H_b = _broadcast_mat(H_k, B)
    R_b = _broadcast_mat(R_k, B)

    z_pred = torch.bmm(H_b, x_pred.unsqueeze(-1)).squeeze(-1)
    innov = z_k - z_pred

    HP = torch.bmm(H_b, P_pred)
    S_k = torch.bmm(HP, H_b.transpose(-1, -2)) + R_b

    L_S, info = torch.linalg.cholesky_ex(S_k)
    cholesky_ok = bool((info == 0).all().item())
    rhs = torch.bmm(H_b, P_pred.transpose(-1, -2))
    if cholesky_ok:
        K_T = torch.cholesky_solve(rhs, L_S)
    else:
        K_T = torch.linalg.solve(S_k, rhs)
    K_k = K_T.transpose(-1, -2)

    x_post = x_pred + torch.bmm(K_k, innov.unsqueeze(-1)).squeeze(-1)

    eye_n = torch.eye(n, device=P_pred.device, dtype=P_pred.dtype).unsqueeze(0)
    I_KH = eye_n - torch.bmm(K_k, H_b)
    if joseph:
        P_post = torch.bmm(torch.bmm(I_KH, P_pred), I_KH.transpose(-1, -2)) + torch.bmm(
            torch.bmm(K_k, R_b), K_k.transpose(-1, -2)
        )
    else:
        P_post = torch.bmm(I_KH, P_pred)

    if symmetrize:
        P_post = 0.5 * (P_post + P_post.transpose(-1, -2))

    return x_post, P_post, innov, S_k, K_k, cholesky_ok


def batched_kf_step(
    x_prev: torch.Tensor,
    P_prev: torch.Tensor,
    z_k: torch.Tensor,
    F_k: torch.Tensor,
    H_k: torch.Tensor,
    Q_k: torch.Tensor,
    R_k: torch.Tensor,
    joseph: bool = False,
    symmetrize: bool = False,
    include_const: bool = True,
    fail_on_invalid: bool = False,
) -> Dict[str, object]:
    """Execute one complete batched Kalman filter step with single-Cholesky reuse.

    Returns a dictionary containing ``x_pred``, ``P_pred``, ``x_post``, ``P_post``,
    ``innov``, ``S_k``, ``K_k``, ``r_k``, and ``cholesky_ok``.
    """
    x_pred, P_pred = kalman_predict(x_prev, P_prev, F_k, Q_k)

    B, n = x_pred.shape
    H_b = _broadcast_mat(H_k, B)
    R_b = _broadcast_mat(R_k, B)

    z_pred = torch.bmm(H_b, x_pred.unsqueeze(-1)).squeeze(-1)
    innov = z_k - z_pred

    HP = torch.bmm(H_b, P_pred)
    S_k = torch.bmm(HP, H_b.transpose(-1, -2)) + R_b

    L_S, info = torch.linalg.cholesky_ex(S_k)
    cholesky_ok = bool((info == 0).all().item())
    if fail_on_invalid and not cholesky_ok:
        i = int((info != 0).nonzero()[0, 0])
        bad = S_k[i].detach()
        raise FloatingPointError(
            f"Innovation covariance Cholesky failed: trajectory={i}, pivot={int(info[i])}, "
            f"asymmetry={float((bad - bad.T).abs().max()):.3e}"
        )

    rhs = torch.bmm(H_b, P_pred.transpose(-1, -2))
    if cholesky_ok:
        K_T = torch.cholesky_solve(rhs, L_S)
        r_k, _ = gaussian_log_likelihood(innov, S_k, include_const=include_const, L_S=L_S)
    else:
        K_T = torch.linalg.solve(S_k, rhs)
        r_k, _ = gaussian_log_likelihood(innov, S_k, include_const=include_const, L_S=None)

    K_k = K_T.transpose(-1, -2)
    x_post = x_pred + torch.bmm(K_k, innov.unsqueeze(-1)).squeeze(-1)

    eye_n = torch.eye(n, device=P_pred.device, dtype=P_pred.dtype).unsqueeze(0)
    I_KH = eye_n - torch.bmm(K_k, H_b)
    if joseph:
        P_post = torch.bmm(torch.bmm(I_KH, P_pred), I_KH.transpose(-1, -2)) + torch.bmm(
            torch.bmm(K_k, R_b), K_k.transpose(-1, -2)
        )
    else:
        P_post = torch.bmm(I_KH, P_pred)

    if symmetrize:
        P_post = 0.5 * (P_post + P_post.transpose(-1, -2))

    return {
        "x_pred": x_pred,
        "P_pred": P_pred,
        "x_post": x_post,
        "P_post": P_post,
        "innov": innov,
        "S_k": S_k,
        "K_k": K_k,
        "r_k": r_k,
        "cholesky_ok": cholesky_ok,
    }


def consistent_kf_step(
    x_prev: torch.Tensor,
    P_prev: torch.Tensor,
    z_k: torch.Tensor,
    F_k: torch.Tensor,
    H_k: torch.Tensor,
    Q_k: torch.Tensor,
    R_k: torch.Tensor,
    *,
    include_const: bool = True,
    fail_on_invalid: bool = True,
) -> Dict[str, object]:
    """Solve ``K S = P^- H^T`` directly via ``solve_ex`` without altering ``S`` or ``P``.

    Useful in strict floating-point diagnostics when standard ``(I - K H) P^-``
    updates without symmetrization are tested against finite-precision drift.
    """
    x_pred, P_pred = kalman_predict(x_prev, P_prev, F_k, Q_k)
    B, n = x_pred.shape
    H_b = _broadcast_mat(H_k, B)
    R_b = _broadcast_mat(R_k, B)
    innov = z_k - torch.bmm(H_b, x_pred.unsqueeze(-1)).squeeze(-1)
    S_k = torch.bmm(torch.bmm(H_b, P_pred), H_b.transpose(-1, -2)) + R_b

    L_S, info = torch.linalg.cholesky_ex(S_k)
    cholesky_ok = bool((info == 0).all().item())
    if fail_on_invalid and not cholesky_ok:
        i = int((info != 0).nonzero()[0, 0])
        bad = S_k[i].detach()
        raise FloatingPointError(
            f"Innovation covariance Cholesky failed: trajectory={i}, pivot={int(info[i])}, "
            f"asymmetry={float((bad - bad.T).abs().max()):.3e}"
        )

    rhs = torch.bmm(P_pred, H_b.transpose(-1, -2)).transpose(-1, -2)
    K_T, solve_info = torch.linalg.solve_ex(S_k.transpose(-1, -2), rhs)
    if fail_on_invalid and (solve_info != 0).any():
        raise FloatingPointError("Singular Kalman gain linear system.")
    K_k = K_T.transpose(-1, -2)

    r_k, _ = gaussian_log_likelihood(
        innov, S_k, include_const=include_const, L_S=L_S if cholesky_ok else None
    )
    x_post = x_pred + torch.bmm(K_k, innov.unsqueeze(-1)).squeeze(-1)
    eye_n = torch.eye(n, device=P_pred.device, dtype=P_pred.dtype).unsqueeze(0)
    P_post = torch.bmm(eye_n - torch.bmm(K_k, H_b), P_pred)
    return {
        "x_pred": x_pred,
        "P_pred": P_pred,
        "x_post": x_post,
        "P_post": P_post,
        "innov": innov,
        "S_k": S_k,
        "K_k": K_k,
        "r_k": r_k,
        "cholesky_ok": cholesky_ok,
    }

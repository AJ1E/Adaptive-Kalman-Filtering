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


def _valid_cholesky(
    S_k: torch.Tensor,
    L_S: torch.Tensor,
    info: Optional[torch.Tensor] = None,
    *,
    check_symmetry: bool = True,
) -> torch.Tensor:
    """Check both triangles of the input as Cholesky only reads the lower one."""
    valid = (
        torch.isfinite(S_k).all(dim=(-2, -1))
        & torch.isfinite(L_S).all(dim=(-2, -1))
        & (L_S.diagonal(dim1=-2, dim2=-1) > 0).all(dim=-1)
    )
    if info is not None:
        valid &= info == 0
    if check_symmetry:
        valid &= torch.isclose(S_k, S_k.transpose(-1, -2), atol=1e-6, rtol=1e-5).all(dim=(-2, -1))
    return valid


def _log_likelihood(
    innov: torch.Tensor, L_S: torch.Tensor, include_const: bool
) -> torch.Tensor:
    """Evaluate only on trajectories with a valid factor."""
    logdet = 2.0 * torch.log(torch.diagonal(L_S, dim1=-2, dim2=-1)).sum(dim=-1)
    sol = torch.cholesky_solve(innov.unsqueeze(-1), L_S)
    quad = torch.bmm(innov.unsqueeze(1), sol).squeeze(-1).squeeze(-1)
    const = innov.shape[-1] * math.log(2.0 * math.pi) if include_const else 0.0
    return -0.5 * (const + logdet + quad)


def _masked_likelihood(
    innov: torch.Tensor, L_S: torch.Tensor, valid: torch.Tensor, include_const: bool
) -> torch.Tensor:
    r_k = innov.new_full((innov.shape[0],), float("nan"))
    if valid.any():
        r_k[valid] = _log_likelihood(innov[valid], L_S[valid], include_const)
    return r_k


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
    info = None
    if L_S is None:
        L_S, info = torch.linalg.cholesky_ex(S_k)
    valid = _valid_cholesky(S_k, L_S, info)
    if valid.all():
        return _log_likelihood(innov, L_S, include_const), True
    return _masked_likelihood(innov, L_S, valid, include_const), False


def _solve_innovation(
    S_k: torch.Tensor,
    rhs: torch.Tensor,
    innov: Optional[torch.Tensor],
    *,
    include_const: bool = True,
    fail_on_invalid: bool = False,
    consistent: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
    """Reuse one factorization for the gain and optional innovation likelihood."""
    L_S, info = torch.linalg.cholesky_ex(S_k)
    # The consistent solver deliberately uses both triangles of a drifting S.
    valid = _valid_cholesky(S_k, L_S, info, check_symmetry=not consistent)
    all_valid = bool(valid.all().item())
    if fail_on_invalid and not all_valid:
        i = int((~valid).nonzero()[0, 0])
        bad = S_k[i].detach()
        raise FloatingPointError(
            f"Innovation covariance Cholesky failed: trajectory={i}, pivot={int(info[i])}, "
            f"asymmetry={float((bad - bad.T).abs().max()):.3e}"
        )

    if consistent:
        # Never send non-finite entries to the linear solver.
        system = S_k if all_valid else S_k[valid]
        solution, solve_info = torch.linalg.solve_ex(
            system.transpose(-1, -2), rhs if all_valid else rhs[valid]
        )
        solved = (solve_info == 0) & torch.isfinite(solution).all(dim=(-2, -1))
        all_solved = bool(solved.all().item())
        if not all_solved:
            if fail_on_invalid:
                raise FloatingPointError("Singular Kalman gain linear system.")
            solution = solution.masked_fill(~solved[:, None, None], float("nan"))
        if all_valid:
            K_T = solution
            valid = solved
            all_valid = all_solved
        else:
            K_T = torch.full_like(rhs, float("nan"))
            K_T[valid] = solution
            valid = valid.masked_scatter(valid, solved)
    elif all_valid:
        K_T = torch.cholesky_solve(rhs, L_S)
    else:
        K_T = torch.full_like(rhs, float("nan"))
        if valid.any():
            K_T[valid] = torch.cholesky_solve(rhs[valid], L_S[valid])

    r_k = None
    if innov is not None:
        if all_valid:
            r_k = _log_likelihood(innov, L_S, include_const)
        else:
            r_k = _masked_likelihood(innov, L_S, valid, include_const)
    return K_T.transpose(-1, -2), r_k, all_valid


def _measurement_update(
    x_pred: torch.Tensor,
    P_pred: torch.Tensor,
    z_k: torch.Tensor,
    H_k: torch.Tensor,
    R_k: torch.Tensor,
    joseph: bool,
    symmetrize: bool,
    fail_on_invalid: bool,
    *,
    consistent: bool = False,
    include_const: Optional[bool] = None,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, Optional[torch.Tensor]
]:
    B, n = x_pred.shape
    H_b = _broadcast_mat(H_k, B)
    R_b = _broadcast_mat(R_k, B)
    innov = z_k - torch.bmm(H_b, x_pred.unsqueeze(-1)).squeeze(-1)
    S_k = torch.bmm(torch.bmm(H_b, P_pred), H_b.transpose(-1, -2)) + R_b
    if consistent:
        rhs = torch.bmm(P_pred, H_b.transpose(-1, -2)).transpose(-1, -2)
    else:
        rhs = torch.bmm(H_b, P_pred.transpose(-1, -2))
    K_k, r_k, cholesky_ok = _solve_innovation(
        S_k, rhs, innov if include_const is not None else None,
        include_const=bool(include_const), fail_on_invalid=fail_on_invalid, consistent=consistent,
    )
    # An all-NaN gain row propagates through both forms of the posterior update.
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

    return x_post, P_post, innov, S_k, K_k, cholesky_ok, r_k


def kalman_update(
    x_pred: torch.Tensor,
    P_pred: torch.Tensor,
    z_k: torch.Tensor,
    H_k: torch.Tensor,
    R_k: torch.Tensor,
    joseph: bool = False,
    symmetrize: bool = False,
    fail_on_invalid: bool = False,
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
        fail_on_invalid: Raise for invalid innovation covariances instead of returning NaNs.

    Returns:
        Tuple ``(x_post, P_post, innov, S_k, K_k, cholesky_ok)``.
    """
    x_post, P_post, innov, S_k, K_k, ok, _ = _measurement_update(
        x_pred, P_pred, z_k, H_k, R_k, joseph, symmetrize, fail_on_invalid
    )
    return x_post, P_post, innov, S_k, K_k, ok


def _kf_step(
    x_prev: torch.Tensor,
    P_prev: torch.Tensor,
    z_k: torch.Tensor,
    F_k: torch.Tensor,
    H_k: torch.Tensor,
    Q_k: torch.Tensor,
    R_k: torch.Tensor,
    *,
    consistent: bool,
    joseph: bool,
    symmetrize: bool,
    include_const: bool,
    fail_on_invalid: bool,
) -> Dict[str, object]:
    x_pred, P_pred = kalman_predict(x_prev, P_prev, F_k, Q_k)
    x_post, P_post, innov, S_k, K_k, cholesky_ok, r_k = _measurement_update(
        x_pred, P_pred, z_k, H_k, R_k, joseph, symmetrize, fail_on_invalid,
        consistent=consistent, include_const=include_const,
    )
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
    return _kf_step(
        x_prev, P_prev, z_k, F_k, H_k, Q_k, R_k,
        consistent=False, joseph=joseph, symmetrize=symmetrize,
        include_const=include_const, fail_on_invalid=fail_on_invalid,
    )


def consistent_kf_step(
    x_prev: torch.Tensor,
    P_prev: torch.Tensor,
    z_k: torch.Tensor,
    F_k: torch.Tensor,
    H_k: torch.Tensor,
    Q_k: torch.Tensor,
    R_k: torch.Tensor,
    *,
    joseph: bool = False,
    symmetrize: bool = False,
    include_const: bool = True,
    fail_on_invalid: bool = True,
) -> Dict[str, object]:
    """Solve ``K S = P^- H^T`` directly via ``solve_ex`` using the full innovation matrix.

    Useful in strict floating-point diagnostics when standard ``(I - K H) P^-``
    updates without symmetrization are tested against finite-precision drift.
    """
    return _kf_step(
        x_prev, P_prev, z_k, F_k, H_k, Q_k, R_k,
        consistent=True, joseph=joseph, symmetrize=symmetrize,
        include_const=include_const, fail_on_invalid=fail_on_invalid,
    )

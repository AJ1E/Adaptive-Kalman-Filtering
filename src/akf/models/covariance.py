"""Strictly positive-definite covariance matrix parameterizations.

Provides differentiable mappings from unconstrained neural network outputs
to symmetric positive-definite (SPD) process and measurement noise covariance
matrices (Q and R):

- Full Cholesky parameterization: ``cov = L @ L^T`` with Softplus diagonal.
- Diagonal parameterizations: ``diagonal_sq`` (``diag(softplus(u)^2)``),
  ``diagonal`` (``diag(softplus(u))``), and bounded ``log_diag``
  (``diag(exp(clip(u)))``) for multi-decade noise regimes.

Strict SPD in floating point assumes a representable positive floor
(``eps > 0`` or ``jitter > 0``). With zero floors, extreme finite logits
can cause underflow in IEEE-754 arithmetic.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def tril_size(dim: int) -> int:
    """Return the number of lower-triangular entries ``dim * (dim + 1) // 2``."""
    if dim <= 0:
        raise ValueError(f"Matrix dimension must be a positive integer, got {dim}.")
    return dim * (dim + 1) // 2


_TRIL_CACHE: dict[tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tril_indices(
    dim: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (dim, device)
    cached = _TRIL_CACHE.get(key)
    if cached is None:
        rows, cols = torch.tril_indices(dim, dim, device=device)
        diag_mask = rows == cols
        cached = (rows, cols, diag_mask)
        _TRIL_CACHE[key] = cached
    return cached


def _validate_floors(eps: float, jitter: float = 0.0) -> None:
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps}.")
    if not math.isfinite(jitter) or jitter < 0.0:
        raise ValueError(f"jitter must be finite and non-negative, got {jitter}.")


def vec_to_cholesky_cov(
    vec: torch.Tensor,
    dim: int,
    eps: float = 1e-6,
    beta: float = 1.0,
    jitter: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map an unconstrained vector to an SPD covariance via Cholesky factorization.

    Args:
        vec: Unconstrained lower-triangular parameters of shape ``(..., dim*(dim+1)//2)``.
        dim: Matrix dimension ``d``.
        eps: Softplus diagonal floor. Use positive eps or jitter to guard against underflow.
        beta: Softplus sharpness parameter.
        jitter: Optional isotropic diagonal jitter added to ``L @ L^T``.

    Returns:
        Tuple ``(cov, L)`` where ``cov = L @ L^T + jitter * I``, both of shape
        ``(..., dim, dim)``.
    """
    _validate_floors(eps, jitter)
    expected = tril_size(dim)
    if vec.shape[-1] != expected:
        raise ValueError(f"Expected last dimension {expected} for dim={dim}, got {vec.shape[-1]}.")

    rows, cols, diag_mask = _get_tril_indices(dim, vec.device)
    tril_vals = torch.where(diag_mask, F.softplus(vec, beta=beta) + eps, vec)

    L = vec.new_zeros((*vec.shape[:-1], dim, dim))
    L[..., rows, cols] = tril_vals
    cov = torch.matmul(L, L.transpose(-1, -2))
    if jitter > 0.0:
        eye = torch.eye(dim, device=vec.device, dtype=vec.dtype)
        cov = cov + jitter * eye
    return cov, L


def vec_to_diag_cov(
    vec: torch.Tensor,
    dim: int,
    eps: float = 1e-6,
    square: bool = True,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map an unconstrained vector to a diagonal SPD covariance via Softplus.

    Args:
        vec: Unconstrained vector of shape ``(..., dim)``.
        dim: Matrix dimension ``d``.
        eps: Use a positive Softplus floor to guard against underflow.
        square: If True, ``L = diag(softplus(vec) + eps)`` and ``cov = L^2``;
            if False, ``cov = diag(softplus(vec) + eps)`` directly.
        beta: Softplus sharpness parameter.

    Returns:
        Tuple ``(cov, L)`` of shape ``(..., dim, dim)``.
    """
    _validate_floors(eps)
    if vec.shape[-1] != dim:
        raise ValueError(f"Expected last dimension {dim}, got {vec.shape[-1]}.")
    pos = F.softplus(vec, beta=beta) + eps
    if square:
        L = torch.diag_embed(pos)
        cov = torch.diag_embed(pos * pos)
    else:
        cov = torch.diag_embed(pos)
        L = torch.diag_embed(torch.sqrt(pos))
    return cov, L


def vec_to_log_diag_cov(
    vec: torch.Tensor,
    dim: int,
    log_bound: float = 12.0,
    eps: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map an unconstrained vector to a diagonal SPD covariance in log-variance space.

    Uses smooth bounded exponentiation ``var = exp(log_bound * tanh(vec / log_bound)) + eps``,
    which preserves constant relative gradient sensitivity across multiple orders of
    magnitude (e.g., ``10^-3`` to ``10^1``) when the exponential range fits the working dtype.

    Args:
        vec: Unconstrained log-variance logits of shape ``(..., dim)``.
        dim: Matrix dimension ``d``.
        log_bound: Symmetric bound on natural log-variance (default ``12.0``,
            spanning ``[e^-12, e^12] ≈ [6.1e-6, 1.6e5]``).
        eps: Optional non-negative variance floor.

    Returns:
        Tuple ``(cov, L)`` of shape ``(..., dim, dim)``.
    """
    _validate_floors(eps)
    if vec.shape[-1] != dim:
        raise ValueError(f"Expected last dimension {dim}, got {vec.shape[-1]}.")
    if not math.isfinite(log_bound) or log_bound <= 0.0:
        raise ValueError(f"log_bound must be positive and finite, got {log_bound}.")
    bounded = log_bound * torch.tanh(vec / log_bound)
    var = torch.exp(bounded) + eps
    cov = torch.diag_embed(var)
    L = torch.diag_embed(torch.sqrt(var))
    return cov, L


def ensure_spd(mat: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    """Symmetrize a matrix batch and optionally add isotropic diagonal jitter."""
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    if jitter > 0.0:
        dim = mat.shape[-1]
        eye = torch.eye(dim, device=mat.device, dtype=mat.dtype)
        sym = sym + jitter * eye
    return sym


def is_positive_definite(mat: torch.Tensor, rtol: float = 1e-5, atol: float = 1e-6) -> bool:
    """Return True if all matrices in ``mat`` are finite, symmetric, and strictly SPD."""
    if mat.ndim < 2 or mat.shape[-1] != mat.shape[-2]:
        return False
    if not torch.isfinite(mat).all().item():
        return False
    if not torch.allclose(mat, mat.transpose(-1, -2), rtol=rtol, atol=atol):
        return False
    _, info = torch.linalg.cholesky_ex(mat)
    return bool((info == 0).all().item())

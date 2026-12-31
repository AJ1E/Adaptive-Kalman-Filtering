"""Lightweight MLP Covariance Actor for Neural Maximum-Likelihood AKF.

Maps observation sequences (M1) or step-wise observations (M2–M4) to strictly
positive-definite process noise covariance ``Q`` and measurement noise
covariance ``R`` matrices via dual linear output heads.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from akf.models.covariance import (
    _validate_floors,
    tril_size,
    vec_to_cholesky_cov,
    vec_to_diag_cov,
    vec_to_log_diag_cov,
)


def _inv_softplus(y: float, beta: float = 1.0) -> float:
    """Analytic inverse of ``softplus(x; beta) = log(1 + exp(beta * x)) / beta``."""
    if y <= 0.0:
        raise ValueError(f"inv_softplus input must be positive, got {y}.")
    val = beta * y
    if val > 20.0:
        return y
    return math.log(math.expm1(val)) / beta


class CovarianceActor(nn.Module):
    """Lightweight neural covariance estimator producing ``(Q, R)``.

    Architecture:
        - ReLU MLP backbone with configurable ``hidden_dims`` (default ``(32, 32)``).
        - Dual linear heads ``head_q`` and ``head_r`` producing unconstrained parameters
          for ``Q`` and ``R``.
        - Differentiable SPD mapping via one of:
          ``"cholesky"`` (full ``d(d+1)/2`` lower-triangular factor),
          ``"diagonal_sq"`` (``diag((softplus(u) + eps)^2)``),
          ``"diagonal"`` (``diag(softplus(u) + eps)``), or
          ``"log_diag"`` (bounded ``diag(exp(u))``).

    Training/inference modes:
        - ``"M1"``: Offline sequence-level estimation (flattened ``T * m`` input -> constant ``Q, R``).
        - ``"M2"``: Offline step-level estimation (step observation ``z_k`` -> ``Q_k, R_k``, full-sequence gradient).
        - ``"M3"``: Offline sliding-window estimation (step observation ``z_k`` -> ``Q_k, R_k``, TBPTT window ``w``).
        - ``"M4"``: Online single-pass sliding-window estimation (causal step-wise adaptation).
    """

    VALID_MODES = ("M1", "M2", "M3", "M4")
    VALID_PARAMS = ("cholesky", "diagonal_sq", "diagonal", "log_diag")

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        mode: str = "M2",
        seq_len: Optional[int] = None,
        hidden_dims: Sequence[int] = (32, 32),
        parameterization: str = "cholesky",
        eps: float = 1e-6,
        softplus_beta: float = 1.0,
        jitter: float = 0.0,
        q_dim: Optional[int] = None,
        init_scheme: str = "unit_cov",
        backbone_gain: float = 0.5,
        head_std: float = 1e-3,
        init_q_scale: float = 1.0,
        init_r_scale: float = 1.0,
        log_bound: float = 12.0,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be in {self.VALID_MODES}, got {mode!r}.")
        if parameterization not in self.VALID_PARAMS:
            raise ValueError(
                f"parameterization must be in {self.VALID_PARAMS}, got {parameterization!r}."
            )
        if mode == "M1" and (seq_len is None or seq_len <= 0):
            raise ValueError("M1 mode requires a positive integer seq_len.")

        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.q_dim = int(q_dim) if q_dim is not None else int(state_dim)
        self.mode = mode
        self.seq_len = int(seq_len) if seq_len is not None else None
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.parameterization = parameterization
        self.eps = float(eps)
        self.softplus_beta = float(softplus_beta)
        self.jitter = float(jitter)
        _validate_floors(self.eps, self.jitter)
        self.init_scheme = init_scheme
        self.backbone_gain = float(backbone_gain)
        self.head_std = float(head_std)
        self.init_q_scale = float(init_q_scale)
        self.init_r_scale = float(init_r_scale)
        self.log_bound = float(log_bound)

        self.input_dim = (self.seq_len * self.obs_dim) if mode == "M1" else self.obs_dim

        layers = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()

        if parameterization == "cholesky":
            self.q_out_dim = tril_size(self.q_dim)
            self.r_out_dim = tril_size(self.obs_dim)
        else:
            self.q_out_dim = self.q_dim
            self.r_out_dim = self.obs_dim

        self.head_q = nn.Linear(prev_dim, self.q_out_dim)
        self.head_r = nn.Linear(prev_dim, self.r_out_dim)

        self._apply_init(init_scheme)

    def _target_bias_for_scale(self, scale: float) -> float:
        """Compute output head diagonal bias so initial covariance equals ``scale * I``."""
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Initial covariance scale must be finite and positive, got {scale}.")
        if self.parameterization == "log_diag":
            if scale <= self.eps:
                raise ValueError(f"log_diag scale must exceed eps ({self.eps}), got {scale}.")
            target_log = math.log(scale - self.eps)
            if not math.isfinite(self.log_bound) or abs(target_log) >= self.log_bound * 0.999:
                raise ValueError(f"Scale {scale} is unreachable with log_bound={self.log_bound}.")
            return self.log_bound * math.atanh(target_log / self.log_bound)
        if self.parameterization == "cholesky":
            if scale <= self.jitter:
                raise ValueError(f"Cholesky scale must exceed jitter ({self.jitter}), got {scale}.")
            target_diag = math.sqrt(scale - self.jitter)
        elif self.parameterization == "diagonal_sq":
            target_diag = math.sqrt(scale)
        else:
            target_diag = scale
        if target_diag <= self.eps:
            raise ValueError(
                f"Target diagonal ({target_diag}) must exceed eps ({self.eps}) for "
                f"{self.parameterization!r} parameterization."
            )
        return _inv_softplus(target_diag - self.eps, beta=self.softplus_beta)

    def _apply_init(self, init_scheme: str) -> None:
        if init_scheme == "default":
            return
        if init_scheme == "xavier":
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
            return
        if init_scheme in ("unit_cov", "scaled_cov"):
            for m in self.backbone.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=self.backbone_gain)
                    nn.init.zeros_(m.bias)
            if self.head_std > 0.0:
                nn.init.normal_(self.head_q.weight, mean=0.0, std=self.head_std)
                nn.init.normal_(self.head_r.weight, mean=0.0, std=self.head_std)
            else:
                nn.init.zeros_(self.head_q.weight)
                nn.init.zeros_(self.head_r.weight)
            nn.init.zeros_(self.head_q.bias)
            nn.init.zeros_(self.head_r.bias)

            q_scale = 1.0 if init_scheme == "unit_cov" else self.init_q_scale
            r_scale = 1.0 if init_scheme == "unit_cov" else self.init_r_scale
            q_bias = self._target_bias_for_scale(q_scale)
            r_bias = self._target_bias_for_scale(r_scale)
            with torch.no_grad():
                if self.parameterization == "cholesky":
                    qr, qc = torch.tril_indices(self.q_dim, self.q_dim)
                    rr, rc = torch.tril_indices(self.obs_dim, self.obs_dim)
                    self.head_q.bias[qr == qc] = q_bias
                    self.head_r.bias[rr == rc] = r_bias
                else:
                    self.head_q.bias.fill_(q_bias)
                    self.head_r.bias.fill_(r_bias)
            return
        raise ValueError(f"Unknown init_scheme: {init_scheme!r}.")

    def forward(self, z_input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning positive-definite covariance matrices ``(Q, R)``.

        Args:
            z_input: For M1, shape ``(B, T, m)`` or ``(B, T*m)``;
                for M2–M4, shape ``(B, m)``.

        Returns:
            Tuple ``(Q, R)`` of shapes ``(B, q_dim, q_dim)`` and ``(B, m, m)``.
        """
        if self.mode == "M1":
            if z_input.ndim == 3:
                B, T, m = z_input.shape
                if T != self.seq_len or m != self.obs_dim:
                    raise ValueError(
                        f"M1 expects (B, {self.seq_len}, {self.obs_dim}), got {tuple(z_input.shape)}."
                    )
                x = z_input.reshape(B, T * m)
            elif z_input.ndim == 2:
                if z_input.shape[-1] != self.input_dim:
                    raise ValueError(
                        f"Flattened M1 input expects last dim {self.input_dim}, got {z_input.shape[-1]}."
                    )
                x = z_input
            else:
                raise ValueError(f"Invalid M1 input shape: {tuple(z_input.shape)}.")
        else:
            if z_input.ndim != 2 or z_input.shape[-1] != self.obs_dim:
                raise ValueError(
                    f"{self.mode} expects (B, {self.obs_dim}), got {tuple(z_input.shape)}."
                )
            x = z_input

        feat = self.backbone(x)
        q_raw = self.head_q(feat)
        r_raw = self.head_r(feat)

        if self.parameterization == "cholesky":
            Q, _ = vec_to_cholesky_cov(
                q_raw, self.q_dim, eps=self.eps, beta=self.softplus_beta, jitter=self.jitter
            )
            R, _ = vec_to_cholesky_cov(
                r_raw, self.obs_dim, eps=self.eps, beta=self.softplus_beta, jitter=self.jitter
            )
        elif self.parameterization == "diagonal_sq":
            Q, _ = vec_to_diag_cov(
                q_raw, self.q_dim, eps=self.eps, square=True, beta=self.softplus_beta
            )
            R, _ = vec_to_diag_cov(
                r_raw, self.obs_dim, eps=self.eps, square=True, beta=self.softplus_beta
            )
        elif self.parameterization == "diagonal":
            Q, _ = vec_to_diag_cov(
                q_raw, self.q_dim, eps=self.eps, square=False, beta=self.softplus_beta
            )
            R, _ = vec_to_diag_cov(
                r_raw, self.obs_dim, eps=self.eps, square=False, beta=self.softplus_beta
            )
        else:
            Q, _ = vec_to_log_diag_cov(q_raw, self.q_dim, log_bound=self.log_bound, eps=self.eps)
            R, _ = vec_to_log_diag_cov(r_raw, self.obs_dim, log_bound=self.log_bound, eps=self.eps)
        return Q, R

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def theoretical_param_count(self) -> Dict[str, int]:
        """Compute layer-wise analytic parameter counts for a 2-hidden-layer MLP."""
        if len(self.hidden_dims) != 2:
            return {"C_sum": self.count_parameters()}
        h1, h2 = self.hidden_dims
        c1 = self.input_dim * h1 + h1
        c2 = h1 * h2 + h2
        c3 = h2 * self.q_out_dim + self.q_out_dim
        c4 = h2 * self.r_out_dim + self.r_out_dim
        return {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C_sum": c1 + c2 + c3 + c4}

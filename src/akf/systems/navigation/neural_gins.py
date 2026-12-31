"""Neural-MLE Adaptive Kalman Filter integrated with 21-state closed-loop GNSS/INS."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from akf.filters.kalman import gaussian_log_likelihood, kalman_update
from akf.filters.navigation_baselines import DEFAULT_NAV_BLOCK_STD
from akf.models.actor import CovarianceActor
from akf.systems.navigation.gins_runner import initial_covariance, run


class NeuralGINSFilter:
    """Closed-loop 21-state GNSS/INS Neural-MLE Adaptive Kalman Filter.

    Supports both ``direct_21d`` (direct 21-state process noise covariance) and
    ``driving_18d`` (18-dimensional IMU driving noise mapped through ``G`` with
    endpoint or trapezoidal discretization). Navigation feedback is detached
    from autograd after each GNSS update.

    ``init_q_scale=None`` keeps the physically scaled per-block prior (the shared
    ``DEFAULT_NAV_BLOCK_STD`` for ``direct_21d``); a float replaces it with a uniform
    per-axis process-noise variance. ``init_r_scale=None`` defaults to ``0.05 ** 2``.
    Every ``run()`` result records ``elapsed_sec`` plus GNSS accept/reject counts.
    """

    accepts_noise_map = True

    def __init__(
        self,
        mode: str = "M4",
        epochs: int = 1,
        window: int = 10,
        lr: float = 0.003,
        hidden_dims: Sequence[int] = (32, 32),
        parameterization: str = "log_diag",
        q_mode: str = "driving_18d",
        seed: int = 42,
        joseph: bool = True,
        scale_q: bool = True,
        grad_clip: Optional[float] = 10.0,
        init_q_scale: Optional[float] = None,
        init_r_scale: Optional[float] = None,
        q_discretization: str = "endpoint",
        optimizer: str = "adam",
        loss_reduction: str = "sum",
        output_interval: float = 1.0,
        quality_max_m: Optional[float] = None,
    ) -> None:
        if mode not in ("M2", "M3", "M4") or epochs < 1 or window < 1:
            raise ValueError("Invalid mode, epochs, or window.")
        if mode == "M4" and epochs != 1:
            raise ValueError("M4 requires epochs=1.")
        if q_mode not in ("direct_21d", "driving_18d"):
            raise ValueError(f"Invalid q_mode: {q_mode!r}.")
        if q_discretization not in ("endpoint", "trapezoidal"):
            raise ValueError(f"Invalid q_discretization: {q_discretization!r}.")
        if optimizer not in ("adam", "sgd") or loss_reduction not in ("sum", "mean"):
            raise ValueError("Invalid optimizer or loss_reduction.")
        if q_discretization == "trapezoidal" and (q_mode != "driving_18d" or not scale_q):
            raise ValueError("Trapezoidal discretization requires scaled driving_18d noise.")

        torch.manual_seed(seed)
        self.mode = mode
        self.epochs = epochs
        self.window = window
        self.q_mode = q_mode
        self.joseph = joseph
        self.scale_q = scale_q
        self.grad_clip = grad_clip
        self.q_discretization = q_discretization
        self.loss_reduction = loss_reduction
        self.output_interval = output_interval
        self.quality_max_m = quality_max_m
        self._segment_start_g: Optional[np.ndarray] = None

        q_dim = 21 if q_mode == "direct_21d" else 18
        r_scale = 0.05 ** 2 if init_r_scale is None else float(init_r_scale)
        # Physically scaled per-block standard deviations (position/vel/att/biases/scales)
        if q_mode == "driving_18d":
            default_block_std = [2e-3, 3e-5, 1e-5, 1e-4, 1e-5, 1e-5]
        else:
            default_block_std = DEFAULT_NAV_BLOCK_STD
        # init_q_scale=None -> physical per-block variances; a float -> uniform per-axis variance.
        q_scale = 1.0 if init_q_scale is None else float(init_q_scale)
        if not np.isfinite(q_scale) or q_scale <= 0.0:
            raise ValueError(f"init_q_scale must be positive and finite, got {init_q_scale}.")
        if not np.isfinite(r_scale) or r_scale <= 0.0:
            raise ValueError(f"init_r_scale must be positive and finite, got {init_r_scale}.")
        self.q_block_var = torch.tensor(
            np.repeat(np.square(default_block_std), 3) if init_q_scale is None else np.full(q_dim, q_scale),
            dtype=torch.float64,
        )
        self.actor = CovarianceActor(
            obs_dim=3,
            state_dim=21,
            mode=mode,
            hidden_dims=hidden_dims,
            parameterization=parameterization,
            q_dim=q_dim,
            init_scheme="scaled_cov",
            backbone_gain=0.05,
            head_std=1e-3,
            init_q_scale=1.0,
            init_r_scale=r_scale,
        ).double()

        opt_cls = torch.optim.Adam if optimizer == "adam" else torch.optim.SGD
        self.optimizer = opt_cls(self.actor.parameters(), lr=lr)
        self.updates = 0
        self.skipped_updates = 0
        self.nan_detected: bool = False
        self.gradient_norms: List[float] = []
        self.epoch_nll: List[Optional[float]] = []
        self.training = True
        self.p: Optional[torch.Tensor] = None
        self.losses: List[torch.Tensor] = []
        self._epoch_nll: List[float] = []

    def _step(self) -> None:
        if not self.losses:
            return
        self.optimizer.zero_grad()
        losses = torch.stack(self.losses)
        loss = losses.mean() if self.loss_reduction == "mean" else losses.sum()
        # Release the completed window even when its update must be skipped.
        self.losses.clear()
        if self.p is not None:
            self.p = self.p.detach()
        if not torch.isfinite(loss).item():
            self.nan_detected = True
            self.skipped_updates += 1
            return
        loss.backward()
        if any(
            p.grad is not None and not torch.isfinite(p.grad).all().item()
            for p in self.actor.parameters()
        ):
            self.optimizer.zero_grad(set_to_none=True)
            self.nan_detected = True
            self.skipped_updates += 1
            return
        norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(),
            self.grad_clip if self.grad_clip is not None else float("inf"),
        )
        self.gradient_norms.append(float(norm))
        self.optimizer.step()
        self.updates += 1

    def segment_update(
        self,
        x: np.ndarray,
        cov: np.ndarray,
        z: np.ndarray,
        h: np.ndarray,
        segment: np.ndarray,
        dt: float,
        g: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perform one GNSS segment measurement update and optional sliding-window step."""
        assert self.p is not None
        zt = torch.as_tensor(z, dtype=torch.float64).reshape(1, 3)
        q_raw, r = self.actor(zt)
        scale_mat = torch.diag(torch.sqrt(self.q_block_var)).unsqueeze(0)
        q = scale_mat @ q_raw @ scale_mat.transpose(-1, -2)
        if self.q_mode == "driving_18d":
            gt = torch.as_tensor(g, dtype=torch.float64).unsqueeze(0)
            q_end = gt @ q @ gt.transpose(-1, -2)
            if self.q_discretization == "trapezoidal":
                if self._segment_start_g is None:
                    raise ValueError("Missing segment start noise map for trapezoidal integration.")
                gs = torch.as_tensor(self._segment_start_g, dtype=torch.float64).unsqueeze(0)
                fg = torch.as_tensor(segment, dtype=torch.float64).unsqueeze(0) @ gs
                q = 0.5 * (fg @ q @ fg.transpose(-1, -2) + q_end)
            else:
                q = q_end
        if self.scale_q:
            q = q * float(dt)

        f = torch.as_tensor(segment, dtype=torch.float64).unsqueeze(0)
        pred = f @ self.p @ f.transpose(-1, -2) + q
        dx, self.p, innov, s, _, ok = kalman_update(
            torch.zeros((1, 21), dtype=torch.float64),
            pred,
            zt,
            torch.as_tensor(h, dtype=torch.float64),
            r,
            joseph=self.joseph,
            symmetrize=True,
        )
        likelihood, good = gaussian_log_likelihood(innov, s)
        if not ok or not good:
            raise FloatingPointError("Innovation covariance is not positive definite.")

        if self.training:
            self.losses.append(-likelihood.sum())
            self._epoch_nll.append(float(-likelihood.detach().sum()))

        dx_np = dx.detach().numpy()[0].copy()
        p_np = self.p.detach().numpy()[0].copy()
        if self.training and self.mode != "M2" and len(self.losses) == self.window:
            self._step()
        return dx_np, p_np

    def fit(self, imu: np.ndarray, gnss: np.ndarray, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Run M2/M3 epochs or one M4 pass, reporting cumulative diagnostics for this fit."""
        self.training = True
        self.nan_detected = False
        self.skipped_updates = 0
        initial_updates = self.updates
        results: List[Dict[str, Any]] = []
        for _ in range(self.epochs):
            self.p = torch.as_tensor(initial_covariance(cfg), dtype=torch.float64).unsqueeze(0)
            self._segment_start_g = None
            self.losses = []
            self._epoch_nll = []
            res = run(
                imu,
                gnss,
                cfg,
                mode="ref",
                adapter=self,
                output_interval=self.output_interval,
                segment_adaptive=True,
                quality_max_m=self.quality_max_m,
            )
            self._step()
            res.update(
                nan_detected=self.nan_detected,
                skipped_updates=self.skipped_updates,
                completed_updates=self.updates - initial_updates,
            )
            results.append(res)
            self.epoch_nll.append(float(np.mean(self._epoch_nll)) if self._epoch_nll else None)
        return results

    def evaluate(self, imu: np.ndarray, gnss: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a frozen neural covariance actor without parameter updates."""
        self.training = False
        self.p = torch.as_tensor(initial_covariance(cfg), dtype=torch.float64).unsqueeze(0)
        self._segment_start_g = None
        self.losses = []
        try:
            with torch.no_grad():
                return run(
                    imu,
                    gnss,
                    cfg,
                    mode="ref",
                    adapter=self,
                    output_interval=self.output_interval,
                    segment_adaptive=True,
                    quality_max_m=self.quality_max_m,
                )
        finally:
            self.training = True

"""Unified M1–M4 unsupervised maximum-likelihood training and online adaptation engine.

All four learning regimes optimize the exact Gaussian innovation negative
log-likelihood using only observations ``z`` (zero ground-truth state supervision):

- **M1 (Offline Sequence)**: Maps full sequence ``z_{1:T}`` to constant ``(Q, R)``,
  updated once per epoch.
- **M2 (Offline Step)**: Maps ``z_k -> (Q_k, R_k)`` at every step, updated once
  per epoch after summing NLL across ``k = 1..T``.
- **M3 (Offline Windowed TBPTT)**: Maps ``z_k -> (Q_k, R_k)``, updating parameters
  every ``w`` steps while detaching ``(x_k, P_k)`` at window boundaries.
- **M4 (Online Sliding Window)**: Single-pass causal adaptation (``epochs=1``),
  updating parameters every ``w`` steps directly on streaming observations.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from akf.filters.kalman import batched_kf_step, consistent_kf_step
from akf.models.actor import CovarianceActor
from akf.utils.seed import CUDATimer

DynamicsFn = Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]]


@dataclass
class TrainingConfig:
    """Configuration for ``NeuralAKFTrainer``."""

    mode: str = "M2"
    epochs: int = 500
    lr: float = 0.01
    window_size: Optional[int] = None
    optimizer: str = "sgd"  # "sgd", "adam", or "adamw"
    lr_schedule: str = "constant"  # "constant" or "cosine"
    min_lr: float = 1e-4
    loss_reduction: str = "sum"  # "sum" (exact NLL) or "mean" (per-step average)
    weight_decay: float = 0.0
    grad_clip: Optional[float] = None
    joseph: bool = False
    symmetrize: bool = False
    solver: str = "cholesky"  # "cholesky" or "consistent"
    include_nll_const: bool = True
    eval_every: int = 1
    early_stop_on_nan: bool = True
    record_online_traces: bool = False
    fail_on_invalid: bool = False


@dataclass
class EvalResult:
    """Container for offline evaluation or single-pass online filtering outputs."""

    x_post: torch.Tensor  # (B, T, n)
    P_post: torch.Tensor  # (B, T, n, n)
    Q_hist: torch.Tensor  # (B, T, q_dim, q_dim)
    R_hist: torch.Tensor  # (B, T, m, m)
    r_hist: torch.Tensor  # (B, T)
    innov_hist: Optional[torch.Tensor]  # (B, T, m)
    S_hist: Optional[torch.Tensor]  # (B, T, m, m)
    nll_total: float
    nll_per_step: float
    elapsed_sec: float
    cholesky_failures: int
    nan_detected: bool


@dataclass
class TrainResult:
    """Container for full M1–M4 training history and dual checkpoints."""

    mode: str
    num_updates: int
    epochs_completed: int
    train_nll_history: List[float] = field(default_factory=list)
    val_nll_history: List[float] = field(default_factory=list)
    grad_norm_history: List[float] = field(default_factory=list)
    grad_clip_events: int = 0
    cholesky_failures: int = 0
    nan_detected: bool = False
    best_val_epoch: Optional[int] = None
    best_val_nll: Optional[float] = None
    best_val_state_dict: Optional[Dict[str, torch.Tensor]] = None
    final_state_dict: Optional[Dict[str, torch.Tensor]] = None
    elapsed_sec: float = 0.0
    online_eval: Optional[EvalResult] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _expand_init_state(
    x0: torch.Tensor, P0: torch.Tensor, batch_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x0.ndim == 1:
        x0_b = x0.unsqueeze(0).expand(batch_size, -1).clone()
    elif x0.ndim == 2 and x0.shape[0] == batch_size:
        x0_b = x0.clone()
    else:
        raise ValueError(f"x0 shape {tuple(x0.shape)} is incompatible with batch_size={batch_size}.")

    if P0.ndim == 2:
        P0_b = P0.unsqueeze(0).expand(batch_size, -1, -1).clone()
    elif P0.ndim == 3 and P0.shape[0] == batch_size:
        P0_b = P0.clone()
    else:
        raise ValueError(f"P0 shape {tuple(P0.shape)} is incompatible with batch_size={batch_size}.")
    return x0_b, P0_b


class NeuralAKFTrainer:
    """Unified M1–M4 unsupervised Neural-MLE Adaptive Kalman Filter trainer."""

    def __init__(self, actor: CovarianceActor, config: TrainingConfig) -> None:
        if actor.mode != config.mode:
            raise ValueError(
                f"Actor mode ({actor.mode}) does not match config mode ({config.mode})."
            )
        if actor.q_dim != actor.state_dim:
            raise ValueError(
                f"NeuralAKFTrainer requires actor.q_dim ({actor.q_dim}) == actor.state_dim "
                f"({actor.state_dim}); for mapped driving noise use NeuralGINSFilter."
            )
        if config.loss_reduction not in ("sum", "mean"):
            raise ValueError(f"loss_reduction must be 'sum' or 'mean', got {config.loss_reduction!r}.")
        if config.solver not in ("cholesky", "consistent"):
            raise ValueError(f"solver must be 'cholesky' or 'consistent', got {config.solver!r}.")
        if config.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {config.lr_schedule!r}.")
        if config.mode in ("M3", "M4") and (config.window_size is None or config.window_size <= 0):
            raise ValueError(f"{config.mode} requires a positive integer window_size.")
        if config.mode == "M4" and config.epochs != 1:
            raise ValueError(f"M4 is a single-pass online mode and requires epochs=1, got {config.epochs}.")

        self.actor = actor
        self.config = config
        self.mode = config.mode

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_name = self.config.optimizer.lower()
        if opt_name == "adam":
            return torch.optim.Adam(
                self.actor.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
            )
        if opt_name == "adamw":
            return torch.optim.AdamW(
                self.actor.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
            )
        if opt_name == "sgd":
            return torch.optim.SGD(
                self.actor.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
            )
        raise ValueError(f"Unsupported optimizer: {self.config.optimizer!r}.")

    def _kf_step(
        self,
        x_prev: torch.Tensor,
        P_prev: torch.Tensor,
        z_k: torch.Tensor,
        F_k: torch.Tensor,
        H_k: torch.Tensor,
        Q_k: torch.Tensor,
        R_k: torch.Tensor,
    ) -> Dict[str, object]:
        if self.config.solver == "consistent" and not self.config.joseph and not self.config.symmetrize:
            return consistent_kf_step(
                x_prev,
                P_prev,
                z_k,
                F_k,
                H_k,
                Q_k,
                R_k,
                include_const=self.config.include_nll_const,
                fail_on_invalid=self.config.fail_on_invalid,
            )
        return batched_kf_step(
            x_prev,
            P_prev,
            z_k,
            F_k,
            H_k,
            Q_k,
            R_k,
            joseph=self.config.joseph,
            symmetrize=self.config.symmetrize,
            include_const=self.config.include_nll_const,
            fail_on_invalid=self.config.fail_on_invalid,
        )

    def _step_optimizer(
        self,
        optimizer: torch.optim.Optimizer,
        loss: torch.Tensor,
        result: TrainResult,
    ) -> bool:
        if not torch.isfinite(loss).item():
            result.nan_detected = True
            return False

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        total_sq = 0.0
        for p in self.actor.parameters():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all().item():
                    result.nan_detected = True
                    return False
                total_sq += float(p.grad.detach().pow(2).sum().item())
        grad_norm = total_sq ** 0.5
        result.grad_norm_history.append(grad_norm)

        if self.config.grad_clip is not None and self.config.grad_clip > 0.0:
            if grad_norm > self.config.grad_clip:
                result.grad_clip_events += 1
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=self.config.grad_clip)

        optimizer.step()
        result.num_updates += 1
        return True

    @torch.no_grad()
    def evaluate(
        self,
        z_eval: torch.Tensor,
        x0: torch.Tensor,
        P0: torch.Tensor,
        dynamics_fn: DynamicsFn,
        store_cov_history: bool = True,
        store_innovations: bool = False,
    ) -> EvalResult:
        """Evaluate a frozen actor without gradient updates."""
        self.actor.eval()
        B, T, m = z_eval.shape
        x_curr, P_curr = _expand_init_state(x0, P0, B)
        n = x_curr.shape[-1]
        device = z_eval.device

        x_hist = z_eval.new_empty((B, T, n))
        P_hist = z_eval.new_empty((B, T, n, n))
        Q_hist = z_eval.new_empty((B, T, n, n)) if store_cov_history else z_eval.new_empty((0,))
        R_hist = z_eval.new_empty((B, T, m, m)) if store_cov_history else z_eval.new_empty((0,))
        r_hist = z_eval.new_empty((B, T))
        innov_hist = z_eval.new_empty((B, T, m)) if store_innovations else None
        S_hist = z_eval.new_empty((B, T, m, m)) if store_innovations else None
        chol_fail = 0
        nan_detected = False

        with CUDATimer(device) as timer:
            Q_fixed: Optional[torch.Tensor] = None
            R_fixed: Optional[torch.Tensor] = None
            if self.mode == "M1":
                Q_fixed, R_fixed = self.actor(z_eval)

            for k in range(1, T + 1):
                z_k = z_eval[:, k - 1, :]
                if self.mode == "M1":
                    assert Q_fixed is not None and R_fixed is not None
                    Q_k, R_k = Q_fixed, R_fixed
                else:
                    Q_k, R_k = self.actor(z_k)

                F_k, H_k = dynamics_fn(x_curr, k)
                step = self._kf_step(x_curr, P_curr, z_k, F_k, H_k, Q_k, R_k)
                x_curr = step["x_post"]  # type: ignore[assignment]
                P_curr = step["P_post"]  # type: ignore[assignment]
                r_k = step["r_k"]  # type: ignore[assignment]
                if not step["cholesky_ok"]:
                    chol_fail += 1
                if not (torch.isfinite(x_curr).all().item() and torch.isfinite(r_k).all().item()):
                    nan_detected = True

                x_hist[:, k - 1, :] = x_curr
                P_hist[:, k - 1, :, :] = P_curr
                r_hist[:, k - 1] = r_k
                if store_cov_history:
                    Q_hist[:, k - 1, :, :] = Q_k
                    R_hist[:, k - 1, :, :] = R_k
                if innov_hist is not None and S_hist is not None:
                    innov_hist[:, k - 1, :] = step["innov"]  # type: ignore[assignment]
                    S_hist[:, k - 1, :, :] = step["S_k"]  # type: ignore[assignment]

        nll_total = float((-r_hist.sum(dim=-1).mean()).item())
        return EvalResult(
            x_post=x_hist,
            P_post=P_hist,
            Q_hist=Q_hist,
            R_hist=R_hist,
            r_hist=r_hist,
            innov_hist=innov_hist,
            S_hist=S_hist,
            nll_total=nll_total,
            nll_per_step=nll_total / max(T, 1),
            elapsed_sec=timer.elapsed_sec,
            cholesky_failures=chol_fail,
            nan_detected=nan_detected,
        )

    def train(
        self,
        z_train: torch.Tensor,
        x0: torch.Tensor,
        P0: torch.Tensor,
        dynamics_fn: DynamicsFn,
        z_val: Optional[torch.Tensor] = None,
        x0_val: Optional[torch.Tensor] = None,
        P0_val: Optional[torch.Tensor] = None,
        dynamics_val_fn: Optional[DynamicsFn] = None,
        store_online_innovations: bool = False,
    ) -> TrainResult:
        """Train (M1–M3) or run online adaptation (M4) using unsupervised NLL."""
        B, T, m = z_train.shape
        device = z_train.device
        optimizer = self._build_optimizer()
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(self.config.epochs, 1), eta_min=self.config.min_lr
            )
            if self.config.lr_schedule == "cosine" and self.config.epochs > 1
            else None
        )
        result = TrainResult(mode=self.mode, num_updates=0, epochs_completed=0)

        w = T if self.mode in ("M1", "M2") else int(self.config.window_size)  # type: ignore[arg-type]
        record_traces = self.config.record_online_traces or (self.mode == "M4")

        with CUDATimer(device) as timer:
            for epoch in range(1, self.config.epochs + 1):
                self.actor.train()
                x_curr, P_curr = _expand_init_state(x0, P0, B)
                n = x_curr.shape[-1]

                if record_traces and epoch == self.config.epochs:
                    x_hist = z_train.new_empty((B, T, n))
                    P_hist = z_train.new_empty((B, T, n, n))
                    Q_hist = z_train.new_empty((B, T, n, n))
                    R_hist = z_train.new_empty((B, T, m, m))
                    r_hist = z_train.new_empty((B, T))
                    innov_hist = z_train.new_empty((B, T, m)) if store_online_innovations else None
                    S_hist = z_train.new_empty((B, T, m, m)) if store_online_innovations else None
                else:
                    x_hist = P_hist = Q_hist = R_hist = r_hist = innov_hist = S_hist = None

                Q_fixed: Optional[torch.Tensor] = None
                R_fixed: Optional[torch.Tensor] = None
                if self.mode == "M1":
                    Q_fixed, R_fixed = self.actor(z_train)

                window_r: Optional[torch.Tensor] = None
                window_steps = 0
                epoch_nll_sum = 0.0
                aborted = False

                for k in range(1, T + 1):
                    z_k = z_train[:, k - 1, :]
                    if self.mode == "M1":
                        assert Q_fixed is not None and R_fixed is not None
                        Q_k, R_k = Q_fixed, R_fixed
                    else:
                        Q_k, R_k = self.actor(z_k)

                    F_k, H_k = dynamics_fn(x_curr, k)
                    step = self._kf_step(x_curr, P_curr, z_k, F_k, H_k, Q_k, R_k)
                    x_curr = step["x_post"]  # type: ignore[assignment]
                    P_curr = step["P_post"]  # type: ignore[assignment]
                    r_k = step["r_k"]  # type: ignore[assignment]

                    if not step["cholesky_ok"]:
                        result.cholesky_failures += 1

                    if x_hist is not None:
                        x_hist[:, k - 1, :] = x_curr.detach()
                        P_hist[:, k - 1, :, :] = P_curr.detach()
                        Q_hist[:, k - 1, :, :] = Q_k.detach()
                        R_hist[:, k - 1, :, :] = R_k.detach()
                        r_hist[:, k - 1] = r_k.detach()
                        if innov_hist is not None and S_hist is not None:
                            innov_hist[:, k - 1, :] = step["innov"].detach()  # type: ignore[union-attr]
                            S_hist[:, k - 1, :, :] = step["S_k"].detach()  # type: ignore[union-attr]

                    window_r = r_k if window_r is None else (window_r + r_k)
                    window_steps += 1

                    if (k % w == 0) or (k == T):
                        raw_loss = -window_r.mean()
                        epoch_nll_sum += float(raw_loss.detach().item())
                        loss = (
                            raw_loss / float(window_steps)
                            if self.config.loss_reduction == "mean"
                            else raw_loss
                        )
                        ok = self._step_optimizer(optimizer, loss, result)
                        if not ok and self.config.early_stop_on_nan:
                            aborted = True
                            break
                        x_curr = x_curr.detach()
                        P_curr = P_curr.detach()
                        window_r = None
                        window_steps = 0

                if aborted:
                    break

                result.train_nll_history.append(epoch_nll_sum)
                result.epochs_completed = epoch
                if scheduler is not None:
                    scheduler.step()

                if x_hist is not None:
                    nll_tot = float((-r_hist.sum(dim=-1).mean()).item())
                    result.online_eval = EvalResult(
                        x_post=x_hist,
                        P_post=P_hist,
                        Q_hist=Q_hist,
                        R_hist=R_hist,
                        r_hist=r_hist,
                        innov_hist=innov_hist,
                        S_hist=S_hist,
                        nll_total=nll_tot,
                        nll_per_step=nll_tot / max(T, 1),
                        elapsed_sec=0.0,
                        cholesky_failures=result.cholesky_failures,
                        nan_detected=result.nan_detected,
                    )

                if z_val is not None and (
                    epoch % self.config.eval_every == 0 or epoch == self.config.epochs
                ):
                    val_dyn = dynamics_val_fn if dynamics_val_fn is not None else dynamics_fn
                    val_x0 = x0_val if x0_val is not None else x0
                    val_P0 = P0_val if P0_val is not None else P0
                    val_res = self.evaluate(
                        z_val, val_x0, val_P0, val_dyn, store_cov_history=False
                    )
                    result.val_nll_history.append(val_res.nll_total)
                    if not val_res.nan_detected and (
                        result.best_val_nll is None or val_res.nll_total < result.best_val_nll
                    ):
                        result.best_val_nll = val_res.nll_total
                        result.best_val_epoch = epoch
                        result.best_val_state_dict = copy.deepcopy(self.actor.state_dict())

        result.elapsed_sec = timer.elapsed_sec
        if result.online_eval is not None:
            result.online_eval.elapsed_sec = timer.elapsed_sec
        result.final_state_dict = copy.deepcopy(self.actor.state_dict())
        return result

    def run_online_m4(
        self,
        z_seq: torch.Tensor,
        x0: torch.Tensor,
        P0: torch.Tensor,
        dynamics_fn: DynamicsFn,
        store_innovations: bool = False,
    ) -> TrainResult:
        """Run single-pass online M4 filtering and sliding-window adaptation."""
        if self.mode != "M4":
            raise ValueError(f"run_online_m4 requires mode='M4', got {self.mode!r}.")
        return self.train(
            z_train=z_seq,
            x0=x0,
            P0=P0,
            dynamics_fn=dynamics_fn,
            store_online_innovations=store_innovations,
        )

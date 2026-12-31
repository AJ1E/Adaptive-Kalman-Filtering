"""3D Chaotic Lorenz Attractor state-space system and Oracle IEKF / UKF filters.

Continuous-time pseudo-linear formulation:
    ``dx/dt = A(x) x``, where
    ``A(x) = [[-10, 10, 0], [28, -1, -x_1], [0, x_1, -8/3]]``.

Discrete-time transitions are formed via exact matrix exponential ``exp(A(x) dt)``
(used for ground-truth trajectory simulation) or J-th order truncated Taylor
expansion ``I + sum_{j=1}^J (A(x) dt)^j / j!`` (default ``J=5, dt=0.02``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch

from akf.evaluation.metrics import (
    compute_armse,
    compute_boxplot_stats,
    compute_median_rmse,
    compute_rmse_component,
    compute_rmse_euclidean,
)
from akf.filters.kalman import batched_kf_step, gaussian_log_likelihood, kalman_update
from akf.utils.seed import CUDATimer, set_seed

LORENZ_DIM = 3
LORENZ_DT = 0.02
LORENZ_TAYLOR_ORDER = 5
LORENZ_X0 = (1.0, 1.0, 1.0)
LORENZ_P0_SCALE = 100.0

DEFAULT_SEEDS = (42, 1024, 2025, 3407, 7777)
NOISE_GRID_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)


@dataclass
class OracleFilterResult:
    """Output container for Oracle IEKF and Oracle UKF filters."""

    name: str
    x_post: torch.Tensor  # (N, T, 3)
    P_post: torch.Tensor  # (N, T, 3, 3)
    r_hist: torch.Tensor  # (N, T)
    innov_hist: Optional[torch.Tensor]  # (N, T, 3)
    S_hist: Optional[torch.Tensor]  # (N, T, 3, 3)
    nll_total: float
    rmse_component_seq: object
    rmse_euclidean_seq: object
    armse_component: float
    armse_euclidean: float
    median_rmse_component: float
    median_rmse_euclidean: float
    boxplot_euclidean: Dict[str, float]
    elapsed_sec: float
    cholesky_failures: int
    nan_detected: bool


def lorenz_A_matrix(x: torch.Tensor, detach_state: bool = False) -> torch.Tensor:
    """Construct the continuous-time Lorenz matrix ``A(x)`` of shape ``(..., 3, 3)``."""
    src = x.detach() if detach_state else x
    x1 = src[..., 0]
    batch_shape = x1.shape
    A = src.new_zeros((*batch_shape, 3, 3))
    A[..., 0, 0] = -10.0
    A[..., 0, 1] = 10.0
    A[..., 1, 0] = 28.0
    A[..., 1, 1] = -1.0
    A[..., 1, 2] = -x1
    A[..., 2, 1] = x1
    A[..., 2, 2] = -8.0 / 3.0
    return A


def lorenz_F_taylor(
    x: torch.Tensor,
    dt: float = LORENZ_DT,
    order: int = LORENZ_TAYLOR_ORDER,
    detach_state: bool = False,
) -> torch.Tensor:
    """Compute J-th order truncated Taylor transition ``F_k = I + sum_{j=1}^J (A(x) dt)^j / j!``."""
    A_dt = lorenz_A_matrix(x, detach_state=detach_state) * dt
    eye = torch.eye(3, device=A_dt.device, dtype=A_dt.dtype).expand_as(A_dt)
    F = eye.clone()
    term = eye.clone()
    for j in range(1, order + 1):
        term = torch.matmul(term, A_dt) / float(j)
        F = F + term
    return F


def lorenz_F_expm(
    x: torch.Tensor,
    dt: float = LORENZ_DT,
    detach_state: bool = False,
) -> torch.Tensor:
    """Compute exact matrix-exponential transition ``exp(A(x) dt)``."""
    A_dt = lorenz_A_matrix(x, detach_state=detach_state) * dt
    return torch.matrix_exp(A_dt)


def lorenz_full_jacobian_taylor(
    x: torch.Tensor,
    dt: float = LORENZ_DT,
    order: int = LORENZ_TAYLOR_ORDER,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute both ``F_taylor(x)`` and exact analytic Jacobian ``J = d(F(x)x)/dx``."""
    A_dt = lorenz_A_matrix(x, detach_state=True) * dt
    batch_shape = A_dt.shape[:-2]
    eye = torch.eye(3, device=A_dt.device, dtype=A_dt.dtype).expand_as(A_dt)

    dM = x.new_zeros((*batch_shape, 3, 3))
    dM[..., 1, 2] = -dt
    dM[..., 2, 1] = dt

    powers = [eye]
    for _ in range(1, order + 1):
        powers.append(torch.matmul(powers[-1], A_dt))

    F = eye.clone()
    dF_dx1 = x.new_zeros((*batch_shape, 3, 3))
    fact = 1.0
    for j in range(1, order + 1):
        fact *= float(j)
        F = F + powers[j] / fact
        sum_prod = x.new_zeros((*batch_shape, 3, 3))
        for p in range(j):
            sum_prod = sum_prod + torch.matmul(torch.matmul(powers[p], dM), powers[j - 1 - p])
        dF_dx1 = dF_dx1 + sum_prod / fact

    col0 = torch.matmul(dF_dx1, x.detach().unsqueeze(-1)).squeeze(-1)
    J_full = F.clone()
    J_full[..., :, 0] = J_full[..., :, 0] + col0
    return F, J_full


def make_lorenz_dynamics_fn(
    dt: float = LORENZ_DT,
    order: int = LORENZ_TAYLOR_ORDER,
    detach_state: bool = True,
    use_expm: bool = False,
) -> Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]]:
    """Create a ``dynamics_fn(x_prev, k) -> (F_k, H_k)`` callback for ``NeuralAKFTrainer``."""

    def dynamics_fn(x_prev: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if use_expm:
            F_k = lorenz_F_expm(x_prev, dt=dt, detach_state=detach_state)
        else:
            F_k = lorenz_F_taylor(x_prev, dt=dt, order=order, detach_state=detach_state)
        H_k = torch.eye(3, device=x_prev.device, dtype=x_prev.dtype)
        return F_k, H_k

    return dynamics_fn


@torch.no_grad()
def generate_lorenz_dataset(
    num_traj: int,
    seq_len: int,
    q2: float,
    r2: float,
    seed: int,
    discretization: str = "expm",
    dt: float = LORENZ_DT,
    taylor_order: int = LORENZ_TAYLOR_ORDER,
    x0: Tuple[float, float, float] = LORENZ_X0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Dict[str, torch.Tensor]:
    """Generate synthetic 3D Lorenz trajectories with isotropic Gaussian noise.

    Args:
        num_traj: Number of independent trajectories ``N``.
        seq_len: Trajectory length ``T``.
        q2: Process noise variance (``Q = q2 * I_3``).
        r2: Measurement noise variance (``R = r2 * I_3``).
        seed: Random seed for reproducible generation.
        discretization: ``"expm"`` (exact matrix exponential) or ``"taylor5"``.
    """
    set_seed(seed)
    dev = torch.device(device)
    x0_t = torch.tensor(x0, device=dev, dtype=dtype)
    q = math.sqrt(q2)
    r = math.sqrt(r2)

    x_true = torch.empty((num_traj, seq_len, 3), device=dev, dtype=dtype)
    z_obs = torch.empty((num_traj, seq_len, 3), device=dev, dtype=dtype)

    x_prev = x0_t.unsqueeze(0).expand(num_traj, -1).clone()
    for k in range(seq_len):
        if discretization == "expm":
            F_true = lorenz_F_expm(x_prev, dt=dt)
        elif discretization == "taylor5":
            F_true = lorenz_F_taylor(x_prev, dt=dt, order=taylor_order)
        else:
            raise ValueError(f"Unknown discretization: {discretization!r}.")

        w_k = torch.randn((num_traj, 3), device=dev, dtype=dtype) * q
        v_k = torch.randn((num_traj, 3), device=dev, dtype=dtype) * r
        x_curr = torch.bmm(F_true, x_prev.unsqueeze(-1)).squeeze(-1) + w_k
        z_curr = x_curr + v_k
        x_true[:, k, :] = x_curr
        z_obs[:, k, :] = z_curr
        x_prev = x_curr

    Q_true = torch.eye(3, device=dev, dtype=dtype) * q2
    R_true = torch.eye(3, device=dev, dtype=dtype) * r2
    P0 = torch.eye(3, device=dev, dtype=dtype) * LORENZ_P0_SCALE
    return {
        "x_true": x_true,
        "z_obs": z_obs,
        "x0": x0_t,
        "P0": P0,
        "Q_true": Q_true,
        "R_true": R_true,
        "q2": q2,
        "r2": r2,
        "seed": seed,
        "discretization": discretization,
    }


def split_offline_dataset(
    dataset: Dict[str, torch.Tensor],
    n_train: int = 70,
    n_val: int = 15,
    n_test: int = 15,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Split a Lorenz trajectory dataset into disjoint train / val / test partitions."""
    x_true = dataset["x_true"]
    z_obs = dataset["z_obs"]
    total = x_true.shape[0]
    if n_train + n_val + n_test != total:
        raise ValueError(
            f"Split counts sum to {n_train + n_val + n_test}, expected {total}."
        )

    def _slice(s: int, e: int) -> Dict[str, torch.Tensor]:
        return {
            "x_true": x_true[s:e],
            "z_obs": z_obs[s:e],
            "x0": dataset["x0"],
            "P0": dataset["P0"],
            "Q_true": dataset["Q_true"],
            "R_true": dataset["R_true"],
        }

    return {
        "train": _slice(0, n_train),
        "val": _slice(n_train, n_train + n_val),
        "test": _slice(n_train + n_val, total),
    }


def _build_oracle_result(
    name: str,
    x_post: torch.Tensor,
    P_post: torch.Tensor,
    r_hist: torch.Tensor,
    x_true: torch.Tensor,
    elapsed_sec: float,
    chol_fail: int,
    nan_detected: bool,
    innov_hist: Optional[torch.Tensor] = None,
    S_hist: Optional[torch.Tensor] = None,
) -> OracleFilterResult:
    rmse_comp = compute_rmse_component(x_post, x_true)
    rmse_eucl = compute_rmse_euclidean(x_post, x_true)
    nll_total = float((-r_hist.sum(dim=-1).mean()).item())
    return OracleFilterResult(
        name=name,
        x_post=x_post,
        P_post=P_post,
        r_hist=r_hist,
        innov_hist=innov_hist,
        S_hist=S_hist,
        nll_total=nll_total,
        rmse_component_seq=rmse_comp,
        rmse_euclidean_seq=rmse_eucl,
        armse_component=compute_armse(rmse_comp),
        armse_euclidean=compute_armse(rmse_eucl),
        median_rmse_component=compute_median_rmse(rmse_comp),
        median_rmse_euclidean=compute_median_rmse(rmse_eucl),
        boxplot_euclidean=compute_boxplot_stats(rmse_eucl),
        elapsed_sec=elapsed_sec,
        cholesky_failures=chol_fail,
        nan_detected=nan_detected,
    )


@torch.no_grad()
def run_oracle_iekf(
    z_obs: torch.Tensor,
    x_true: torch.Tensor,
    x0: torch.Tensor,
    P0: torch.Tensor,
    Q_true: torch.Tensor,
    R_true: torch.Tensor,
    linearization: str = "pseudo",
    dt: float = LORENZ_DT,
    taylor_order: int = LORENZ_TAYLOR_ORDER,
    joseph: bool = False,
    symmetrize: bool = False,
    store_innovations: bool = False,
) -> OracleFilterResult:
    """Run Oracle IEKF with known ground-truth ``(Q_true, R_true)``."""
    B, T, _ = z_obs.shape
    device = z_obs.device
    x_curr = x0.unsqueeze(0).expand(B, -1).clone()
    P_curr = P0.unsqueeze(0).expand(B, -1, -1).clone()
    H_k = torch.eye(3, device=device, dtype=z_obs.dtype)

    x_hist = z_obs.new_empty((B, T, 3))
    P_hist = z_obs.new_empty((B, T, 3, 3))
    r_hist = z_obs.new_empty((B, T))
    innov_hist = z_obs.new_empty((B, T, 3)) if store_innovations else None
    S_hist = z_obs.new_empty((B, T, 3, 3)) if store_innovations else None
    chol_fail = 0
    nan_detected = False

    with CUDATimer(device) as timer:
        for k in range(T):
            z_k = z_obs[:, k, :]
            if linearization == "pseudo":
                F_k = lorenz_F_taylor(x_curr, dt=dt, order=taylor_order, detach_state=True)
                step = batched_kf_step(
                    x_curr,
                    P_curr,
                    z_k,
                    F_k,
                    H_k,
                    Q_true,
                    R_true,
                    joseph=joseph,
                    symmetrize=symmetrize,
                )
            elif linearization == "full_jacobian":
                F_k, J_k = lorenz_full_jacobian_taylor(x_curr, dt=dt, order=taylor_order)
                x_pred = torch.bmm(F_k, x_curr.unsqueeze(-1)).squeeze(-1)
                P_pred = (
                    torch.bmm(torch.bmm(J_k, P_curr), J_k.transpose(-1, -2))
                    + Q_true.unsqueeze(0)
                )
                x_post, P_post, innov, S_k, _, ok_u = kalman_update(
                    x_pred, P_pred, z_k, H_k, R_true, joseph=joseph, symmetrize=symmetrize
                )
                r_k, ok_ll = gaussian_log_likelihood(innov, S_k)
                step = {
                    "x_post": x_post,
                    "P_post": P_post,
                    "innov": innov,
                    "S_k": S_k,
                    "r_k": r_k,
                    "cholesky_ok": ok_u and ok_ll,
                }
            else:
                raise ValueError(f"Unknown IEKF linearization: {linearization!r}.")

            x_curr = step["x_post"]  # type: ignore[assignment]
            P_curr = step["P_post"]  # type: ignore[assignment]
            r_k = step["r_k"]  # type: ignore[assignment]
            if not step["cholesky_ok"]:
                chol_fail += 1
            if not (torch.isfinite(x_curr).all().item() and torch.isfinite(r_k).all().item()):
                nan_detected = True

            x_hist[:, k, :] = x_curr
            P_hist[:, k, :, :] = P_curr
            r_hist[:, k] = r_k
            if innov_hist is not None and S_hist is not None:
                innov_hist[:, k, :] = step["innov"]  # type: ignore[assignment]
                S_hist[:, k, :, :] = step["S_k"]  # type: ignore[assignment]

    return _build_oracle_result(
        name=f"IEKF({linearization})",
        x_post=x_hist,
        P_post=P_hist,
        r_hist=r_hist,
        x_true=x_true,
        elapsed_sec=timer.elapsed_sec,
        chol_fail=chol_fail,
        nan_detected=nan_detected,
        innov_hist=innov_hist,
        S_hist=S_hist,
    )


@torch.no_grad()
def run_oracle_ukf(
    z_obs: torch.Tensor,
    x_true: torch.Tensor,
    x0: torch.Tensor,
    P0: torch.Tensor,
    Q_true: torch.Tensor,
    R_true: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
    propagator: str = "expm",
    dt: float = LORENZ_DT,
    taylor_order: int = LORENZ_TAYLOR_ORDER,
    jitter: float = 1e-9,
) -> OracleFilterResult:
    """Run batched Oracle UKF (Wan & Van Der Merwe scaled sigma points)."""
    B, T, _ = z_obs.shape
    n = 3
    device = z_obs.device
    dtype = z_obs.dtype

    lam = alpha ** 2 * (n + kappa) - n
    gamma = math.sqrt(n + lam)
    num_sigma = 2 * n + 1

    w_m = torch.full((num_sigma,), 0.5 / (n + lam), device=device, dtype=dtype)
    w_c = torch.full((num_sigma,), 0.5 / (n + lam), device=device, dtype=dtype)
    w_m[0] = lam / (n + lam)
    w_c[0] = lam / (n + lam) + (1.0 - alpha ** 2 + beta)

    x_curr = x0.unsqueeze(0).expand(B, -1).clone()
    P_curr = P0.unsqueeze(0).expand(B, -1, -1).clone()
    eye_n = torch.eye(n, device=device, dtype=dtype).unsqueeze(0)

    x_hist = z_obs.new_empty((B, T, n))
    P_hist = z_obs.new_empty((B, T, n, n))
    r_hist = z_obs.new_empty((B, T))
    chol_fail = 0
    nan_detected = False

    with CUDATimer(device) as timer:
        for k in range(T):
            z_k = z_obs[:, k, :]
            P_sym = 0.5 * (P_curr + P_curr.transpose(-1, -2))
            L_P, info_p = torch.linalg.cholesky_ex(P_sym)
            if not bool((info_p == 0).all().item()):
                chol_fail += 1
                L_P, info_p = torch.linalg.cholesky_ex(P_sym + jitter * eye_n)
                if not bool((info_p == 0).all().item()):
                    evals, evecs = torch.linalg.eigh(P_sym)
                    evals = torch.clamp(evals, min=jitter)
                    P_sym = torch.bmm(evecs * evals.unsqueeze(-2), evecs.transpose(-1, -2))
                    L_P = torch.linalg.cholesky(P_sym)

            scaled = gamma * L_P
            sigma = torch.empty((B, num_sigma, n), device=device, dtype=dtype)
            sigma[:, 0, :] = x_curr
            cols = scaled.transpose(-1, -2)
            sigma[:, 1 : n + 1, :] = x_curr.unsqueeze(1) + cols
            sigma[:, n + 1 :, :] = x_curr.unsqueeze(1) - cols

            flat_sigma = sigma.reshape(B * num_sigma, n)
            if propagator == "expm":
                F_sig = lorenz_F_expm(flat_sigma, dt=dt)
            elif propagator == "taylor5":
                F_sig = lorenz_F_taylor(flat_sigma, dt=dt, order=taylor_order)
            else:
                raise ValueError(f"Unknown UKF propagator: {propagator!r}.")
            prop_sigma = torch.bmm(F_sig, flat_sigma.unsqueeze(-1)).squeeze(-1).reshape(B, num_sigma, n)

            x_pred = torch.sum(w_m.view(1, num_sigma, 1) * prop_sigma, dim=1)
            dx = prop_sigma - x_pred.unsqueeze(1)
            P_pred = torch.einsum("s,bsi,bsj->bij", w_c, dx, dx) + Q_true.unsqueeze(0)
            P_pred = 0.5 * (P_pred + P_pred.transpose(-1, -2))

            z_pred = x_pred
            S_k = P_pred + R_true.unsqueeze(0)
            P_xz = P_pred

            L_S, info_s = torch.linalg.cholesky_ex(S_k)
            if bool((info_s == 0).all().item()):
                K_T = torch.cholesky_solve(P_xz.transpose(-1, -2), L_S)
                K_k = K_T.transpose(-1, -2)
                logdet = 2.0 * torch.log(torch.diagonal(L_S, dim1=-2, dim2=-1)).sum(dim=-1)
                innov = z_k - z_pred
                sol = torch.cholesky_solve(innov.unsqueeze(-1), L_S)
                quad = torch.bmm(innov.unsqueeze(1), sol).squeeze(-1).squeeze(-1)
            else:
                chol_fail += 1
                innov = z_k - z_pred
                K_T = torch.linalg.solve(S_k, P_xz.transpose(-1, -2))
                K_k = K_T.transpose(-1, -2)
                _, logdet = torch.linalg.slogdet(S_k)
                sol = torch.linalg.solve(S_k, innov.unsqueeze(-1))
                quad = torch.bmm(innov.unsqueeze(1), sol).squeeze(-1).squeeze(-1)

            r_k = -0.5 * (n * math.log(2.0 * math.pi) + logdet + quad)
            x_curr = x_pred + torch.bmm(K_k, innov.unsqueeze(-1)).squeeze(-1)
            P_curr = P_pred - torch.bmm(torch.bmm(K_k, S_k), K_k.transpose(-1, -2))
            P_curr = 0.5 * (P_curr + P_curr.transpose(-1, -2))

            if not (torch.isfinite(x_curr).all().item() and torch.isfinite(r_k).all().item()):
                nan_detected = True

            x_hist[:, k, :] = x_curr
            P_hist[:, k, :, :] = P_curr
            r_hist[:, k] = r_k

    return _build_oracle_result(
        name=f"UKF({propagator},a={alpha})",
        x_post=x_hist,
        P_post=P_hist,
        r_hist=r_hist,
        x_true=x_true,
        elapsed_sec=timer.elapsed_sec,
        chol_fail=chol_fail,
        nan_detected=nan_detected,
    )

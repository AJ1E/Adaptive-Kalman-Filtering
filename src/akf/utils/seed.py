"""Deterministic seeding, device/dtype resolution, and synchronized timing utilities."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def get_device(prefer: str = "cpu") -> torch.device:
    """Resolve compute device ('cpu', 'cuda', or 'auto')."""
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if prefer == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no GPU is available in this environment.")
    return torch.device(prefer)


def resolve_dtype(dtype_name: str | torch.dtype) -> torch.dtype:
    """Resolve a dtype name string into ``torch.float32`` or ``torch.float64``."""
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
        "float64": torch.float64,
        "fp64": torch.float64,
        "double": torch.float64,
    }
    key = str(dtype_name).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}.")
    return mapping[key]


def get_runtime_metadata(
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    repo_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect non-sensitive hardware/software metadata for reproducible experiment logs."""
    git_hash = "unknown"
    try:
        git_hash = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=repo_dir,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        pass

    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_hash,
        "os": platform.system(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": str(device) if device is not None else "unspecified",
        "dtype": str(dtype) if dtype is not None else "unspecified",
        "torch_num_threads": torch.get_num_threads(),
    }
    if torch.cuda.is_available():
        idx = device.index if (device is not None and device.type == "cuda" and device.index is not None) else 0
        props = torch.cuda.get_device_properties(idx)
        meta["gpu_name"] = props.name
        meta["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return meta


class CUDATimer:
    """Wall-clock timer with optional CUDA synchronization."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device
        self.elapsed_sec: float = 0.0
        self._start: float = 0.0

    def _sync(self) -> None:
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def __enter__(self) -> "CUDATimer":
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._sync()
        self.elapsed_sec = time.perf_counter() - self._start

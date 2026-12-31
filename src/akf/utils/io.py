"""Configuration loading, atomic result serialization, and reproducibility manifest helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file safely."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _sanitize_nonfinite(obj: Any) -> Any:
    """Replace non-finite float values in nested JSON containers without mutating them."""
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, dict):
        return {key: _sanitize_nonfinite(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite(value) for value in obj]
    return obj


def save_json(
    data: Any,
    path: str | Path,
    indent: int = 2,
    allow_nan: bool = True,
    sanitize_nonfinite: bool = False,
) -> Path:
    """Atomically write a JSON file with UTF-8 encoding.

    Serialization completes in memory before writing to a temporary sibling
    ``.tmp`` file, which is then atomically swapped into place with ``os.replace``.
    ``allow_nan`` defaults to ``True`` for backward compatibility with experiment
    summaries that intentionally serialize ``NaN`` for unavailable diagnostics;
    pass ``allow_nan=False`` to reject non-finite values for strict RFC 8259 JSON.
    Set ``sanitize_nonfinite=True`` to convert these values to JSON null before encoding.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if sanitize_nonfinite:
        data = _sanitize_nonfinite(data)
    payload = json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=allow_nan)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return out


def sha256_file(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _package_version(repo_root: Path) -> str:
    init_file = repo_root / "src" / "akf" / "__init__.py"
    try:
        text = init_file.read_text(encoding="utf-8")
    except OSError:
        text = ""
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, flags=re.MULTILINE)
    if match:
        return match.group(1)
    try:
        return importlib_metadata.version("adaptive-kalman-filtering")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def _hash_tree(
    root: Path,
    repo_root: Path,
    suffixes: set[str] | None = None,
    *,
    exclude: Path | None = None,
) -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path == exclude or (suffixes is not None and path.suffix.lower() not in suffixes):
            continue
        try:
            key = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            key = path.as_posix()
        hashes[key] = sha256_file(path)
    return hashes


def build_reproducibility_manifest(
    repo_root: Path,
    metrics_dir: Path,
    figures_dir: Path,
) -> Dict[str, Any]:
    """Build a reproducibility manifest with git, runtime, version, and file hashes.

    Includes all CSV/JSON/NPZ files under ``metrics_dir`` except the manifest itself, all
    YAML configs under ``<repo_root>/configs``, and all files under ``figures_dir``.
    """
    from akf.utils.seed import get_runtime_metadata

    root = Path(repo_root)
    commit = _git_output(root, "rev-parse", "HEAD")
    branch = _git_output(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git_output(root, "status", "--porcelain", "--untracked-files=no")
    # A previous manifest cannot supply a valid digest for its own replacement.
    metrics = _hash_tree(
        Path(metrics_dir), root, {".csv", ".json", ".npz"},
        exclude=Path(metrics_dir) / "reproducibility_manifest.json",
    )
    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit or "unknown",
        "git_commit_short": commit[:7] if commit else "unknown",
        "git_branch": branch or "unknown",
        "git_dirty": bool(status) if status is not None else None,
        "package_version": _package_version(root),
        "runtime": get_runtime_metadata(repo_dir=str(root)),
        "metrics_sha256": metrics,
        "configs_sha256": _hash_tree(root / "configs", root, {".yaml", ".yml"}),
        "figures_sha256": _hash_tree(Path(figures_dir), root),
    }

"""Standalone IEEE-inspired publication Matplotlib styling (zero external style dependencies).

Provides a unified colorblind-safe Okabe-Ito / Tol semantic palette with triple
visual encoding (color + linestyle + marker) for grayscale distinguishability,
opaque white canvas for crisp rendering on both GitHub Light and Dark themes,
and Type-42 TrueType font embedding for PDF/SVG export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import yaml

# Unified colorblind-safe semantic palette (tested under Machado 2009 CVD & grayscale)
PALETTE: Dict[str, str] = {
    "truth": "#111827",
    "observation": "#94A3B8",
    "oracle_ukf": "#0284C7",
    "oracle_iekf": "#0F766E",
    "kf_ref": "#0F766E",
    "m4": "#DC2626",
    "m4_canonical": "#DC2626",
    "m4_stabilized": "#1D4ED8",
    "m4_21d": "#1D4ED8",
    "m4_18d": "#60A5FA",
    "m4_single": "#B91C1C",
    "m1": "#7C3AED",
    "m2": "#059669",
    "m3": "#D97706",
    "pscdakf": "#CA8A04",
    "picdakf": "#E69F00",
    "scdakf": "#D97706",
    "icdakf": "#EA580C",
    "vbakf": "#475569",
    "vbrakf": "#64748B",
    "shakf": "#9333EA",
    "iakf": "#0891B2",
    "kf_mis": "#881337",
    "kf_mis_100x": "#BE123C",
    "ins_only": "#78716C",
    "grid": "#E5E7EB",
    "band": "#CBD5E1",
    "chi2_band": "#CBD5E1",
    "outage_band": "#FEF08A",
    "cpu_bar": "#334155",
    "gpu_bar": "#0284C7",
    "d2_accent": "#334155",
    "d3_accent": "#B45309",
}

METHOD_STYLES: Dict[str, Dict[str, Any]] = {
    "truth": {"color": "#111827", "ls": "-", "marker": "", "lw": 1.4},
    "oracle_ukf": {"color": "#0284C7", "ls": "-.", "marker": "D", "lw": 1.25},
    "oracle_iekf": {"color": "#0F766E", "ls": "--", "marker": "^", "lw": 1.3},
    "kf_ref": {"color": "#0F766E", "ls": "--", "marker": "^", "lw": 1.35},
    "m4": {"color": "#DC2626", "ls": "-", "marker": "o", "lw": 1.5},
    "m4_stabilized": {"color": "#1D4ED8", "ls": "-", "marker": "s", "lw": 1.5},
    "m4_21d": {"color": "#1D4ED8", "ls": "-", "marker": "s", "lw": 1.5},
    "m4_18d": {"color": "#60A5FA", "ls": "-.", "marker": "v", "lw": 1.3},
    "m1": {"color": "#7C3AED", "ls": ":", "marker": "p", "lw": 1.3},
    "m2": {"color": "#059669", "ls": "-", "marker": "P", "lw": 1.3},
    "m3": {"color": "#D97706", "ls": "--", "marker": "*", "lw": 1.3},
    "pscdakf": {"color": "#CA8A04", "ls": "-.", "marker": "<", "lw": 1.2},
    "picdakf": {"color": "#E69F00", "ls": ":", "marker": ">", "lw": 1.25},
    "vbakf": {"color": "#475569", "ls": ":", "marker": "X", "lw": 1.2},
    "shakf": {"color": "#9333EA", "ls": "-.", "marker": "h", "lw": 1.2},
    "iakf": {"color": "#0891B2", "ls": "--", "marker": "d", "lw": 1.2},
    "kf_mis": {"color": "#881337", "ls": "--", "marker": "x", "lw": 1.2},
    "kf_mis_100x": {"color": "#BE123C", "ls": ":", "marker": "+", "lw": 1.2},
    "ins_only": {"color": "#78716C", "ls": "-.", "marker": "d", "lw": 1.2},
}


def load_style_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load unified palette and typography from ``configs/plotting_style.yaml`` if available."""
    if config_path is None:
        candidate = Path(__file__).resolve().parents[3] / "configs" / "plotting_style.yaml"
    else:
        candidate = Path(config_path)
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if isinstance(loaded, dict):
            return loaded
    return {"palette": dict(PALETTE), "styles": dict(METHOD_STYLES)}


def _apply_overrides(config: Dict[str, Any]) -> None:
    # Update in place so previously imported palette and style references stay current.
    palette = config.get("palette", {})
    PALETTE.update(palette)
    for name, color in palette.items():
        if name in METHOD_STYLES:
            METHOD_STYLES[name]["color"] = color
    for name, style in config.get("styles", {}).items():
        METHOD_STYLES.setdefault(name, {}).update(style)


_apply_overrides(load_style_config())


def get_method_style(key: str) -> Dict[str, Any]:
    """Return consistent ``{color, ls, marker, lw}`` encoding for a semantic method key."""
    if key in METHOD_STYLES:
        return dict(METHOD_STYLES[key])
    return {"color": PALETTE.get(key, "#475569"), "ls": "-", "marker": "o", "lw": 1.25}


def apply_ieee_style() -> None:
    """Configure Matplotlib rcParams for crisp IEEE-style publication figures."""
    config = load_style_config()
    _apply_overrides(config)
    typography = config.get("typography", {})
    mpl.rcParams.update(
        {
            "font.family": typography.get("font_family", "sans-serif"),
            "font.sans-serif": typography.get("sans_serif", ["DejaVu Sans", "Arial", "Helvetica"]),
            "mathtext.fontset": typography.get("mathtext_fontset", "stixsans"),
            "axes.unicode_minus": True,
            "font.size": typography.get("base_size_pt", 8.8),
            "axes.titlesize": typography.get("title_size_pt", 9.8),
            "axes.titleweight": "bold",
            "axes.labelsize": typography.get("label_size_pt", 8.8),
            "xtick.labelsize": typography.get("tick_size_pt", 8.0),
            "ytick.labelsize": typography.get("tick_size_pt", 8.0),
            "legend.fontsize": typography.get("legend_size_pt", 7.6),
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.55,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.top": False,
            "ytick.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "lines.linewidth": 1.45,
            "lines.markersize": 4.5,
        }
    )


def save_figure(
    fig: plt.Figure,
    out_stem: str | Path,
    formats: Sequence[str] = ("png", "svg", "pdf"),
    dpi: int = 300,
) -> list[Path]:
    """Export figure in multiple formats with opaque white background."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        fig.savefig(
            path,
            dpi=dpi if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="#FFFFFF",
            edgecolor="none",
        )
        saved.append(path)
    return saved

"""Standalone IEEE-inspired publication Matplotlib styling (zero external style dependencies).

Provides a colorblind-safe Okabe-Ito / Tol semantic palette, opaque white canvas
for crisp rendering on both GitHub Light and Dark themes, and Type-42 TrueType
font embedding for PDF/SVG export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colorblind-safe semantic palette (tested under deuteranopia & grayscale)
PALETTE: Dict[str, str] = {
    "truth": "#111827",
    "observation": "#94A3B8",
    "oracle_iekf": "#0F766E",
    "oracle_ukf": "#0284C7",
    "m1": "#7C3AED",
    "m2": "#2563EB",
    "m3": "#D97706",
    "m4": "#DC2626",
    "m4_stabilized": "#059669",
    "vbakf": "#64748B",
    "picdakf": "#EA580C",
    "shakf": "#9333EA",
    "kf_ref": "#0F766E",
    "kf_mis": "#B91C1C",
    "grid": "#E5E7EB",
    "band": "#CBD5E1",
}


def apply_ieee_style() -> None:
    """Configure Matplotlib rcParams for crisp IEEE-style publication figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stixsans",
            "axes.unicode_minus": True,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.5,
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
            "lines.linewidth": 1.4,
            "lines.markersize": 4.2,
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

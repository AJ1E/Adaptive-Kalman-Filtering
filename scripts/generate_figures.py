"""Reproduce Figs. 2–10 from the archived Lorenz and GNSS/INS benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.stats import chi2

try:
    from akf.utils.plotting import PALETTE, apply_ieee_style, get_method_style, save_figure
except ModuleNotFoundError as exc:
    # A metrics-only checkout can use the same plotting module without the
    # training imports (including PyTorch) in akf.__init__.
    if exc.name not in {"akf", "torch"}:
        raise
    from runpy import run_path

    _style = run_path(str(Path(__file__).resolve().parents[1] / "src/akf/utils/plotting.py"))
    PALETTE = _style["PALETTE"]
    get_method_style = _style["get_method_style"]
    apply_ieee_style = _style["apply_ieee_style"]
    save_figure = _style["save_figure"]

ORACLE = "Oracle IEKF"
CANONICAL = "M4 (Cholesky+SGD)"
STABILIZED = "M4 (LogDiag+Adam)"
REF = "KF(Ref)"
M21 = "Neural-AKF M4 (21d)"
M21_R025 = "Neural-AKF M4 (21d, r0=0.25)"
M18 = "Neural-AKF M4 (18d)"
PIC = "PICDAKF (tuned)"
VB = "VBAKF (tuned)"
LEGACY = "PICDAKF (legacy)"
ASYM = "KF(Mis-Asym)"
GATE_METHODS = [REF, M21, PIC, VB, M18]
NAV_KEYS = {
    REF: "kf_ref",
    M21: "m4_21d",
    M21_R025: "m4_21d",
    M18: "m4_18d",
    PIC: "picdakf",
    LEGACY: "picdakf",
    VB: "vbakf",
    "SHAKF (tuned)": "shakf",
    "IAKF (tuned)": "iakf",
    ASYM: "kf_mis",
    "KF(Mis-I)": "kf_mis",
    "KF(Mis-100x)": "kf_mis_100x",
    "INS-only": "ins_only",
}
DT = 0.02  # Lorenz sampling period in configs/lorenz/unit_noise.yaml
ALE_LIMIT = 0.10  # configs/lorenz/init_robustness.yaml
WHITE = "#FFFFFF"
INK = PALETTE["truth"]
SLATE = PALETTE["d2_accent"]
BAND = PALETTE["band"]
SMALL = 7.6
RMSE = "3D position RMSE (m)"
ONLINE = "lorenz_online_traces.npz"
PAIRS = "lorenz_unit_noise_paired_stats.csv"
INIT = "lorenz_init_robustness_traces.npz"
REAL = "gins_i2nav_summary.csv"
D3 = "gins_i2nav_d3_traces.npz"


def _legend(ax, **kwargs):
    opts = dict(
        framealpha=1.0,
        facecolor=WHITE,
        columnspacing=1.15,
        handletextpad=0.55,
        borderaxespad=0.0,
        fontsize=SMALL,
    )
    return ax.legend(**(opts | kwargs))


def _line(ax, x, y, key, label=None, *, offset=0, **kwargs):
    style = get_method_style(key)
    stride = max(1, len(x) // 12)
    opts = dict(markevery=(offset % stride, stride), ms=3.8, mew=0.6)
    return ax.plot(x, y, label=label, **(style | opts | kwargs))[0]


def _forest(ax, stats, letter, *, compact):
    """Scale both absolute BCa bounds by the same reference mean as pct_diff."""
    pairs = stats.loc[stats.method_b.str.startswith(ORACLE)]
    margin = pairs.practical_margin_pct.unique().item()
    n = pairs.n_valid_pairs.unique().item()
    ax.axvspan(-margin, margin, color=BAND, alpha=0.46, lw=0)
    ax.axvline(0, color=SLATE, lw=0.85)
    ax.grid(axis="y", visible=False)
    blocks = [
        ("online", "Online   N = 100"),
        ("secondary", "Online   B = 1   /   N = 10 matched"),
        ("offline", "Offline   T = 100"),
    ]
    ticks, labels = [], []
    y = 0
    for family, title in blocks:
        if y:
            ax.axhline(y - 0.58, color=BAND, lw=0.8)
        ax.text(
            margin * 0.12,
            y,
            title,
            ha="left",
            va="center",
            fontsize=SMALL,
            weight="bold",
            color=SLATE,
        )
        y += 1
        for row in pairs[pairs.family == family].itertuples():
            if family == "offline":
                name = row.method_a.split()[0]
                key = name.lower()
            else:
                canonical = "Cholesky" in row.method_a
                name = "M4 Canonical" if canonical else "M4 Stabilized"
                key = "m4" if canonical else "m4_stabilized"
                if family == "secondary":
                    name = "M4 Cholesky" if canonical else "M4 LogDiag"
            style = get_method_style(key)
            low, high = np.array([row.bca_ci_low, row.bca_ci_high]) * 100 / row.mean_b
            mean = row.pct_diff
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - low], [high - mean]],
                capsize=3,
                capthick=1.15,
                color=style["color"],
                fmt=style["marker"],
                mfc=WHITE if family == "secondary" else style["color"],
                mec=PALETTE[key],
                ms=4.8,
                lw=1.5,
                zorder=3,
            )
            ax.annotate(
                f"{mean:+.2f}%",
                (low if mean < 0 else high, y),
                (-6 if mean < 0 else 6, 0),
                ha="right" if mean < 0 else "left",
                textcoords="offset points",
                va="center",
                color=INK,
                fontsize=SMALL,
            )
            ticks.append(y)
            labels.append(name)
            y += 1
        y += 0.35
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.6, -0.65)
    right = (100 * pairs.bca_ci_high / pairs.mean_b).max()
    ax.set_xlim(
        min(-margin, (100 * pairs.bca_ci_low / pairs.mean_b).min()) - 0.1, max(margin, right) + 0.44
    )
    ax.set_title(f"({letter}) Paired ARMSE vs. Oracle IEKF  ·  {n} seeds", pad=9)
    ax.set_xlabel(
        f"Mean diff (%) · BCa 95% CI (normalized by ref. mean) · ±{margin:g}% margin",
        fontsize=8 if compact else 8.8,
    )


def _outage(ax, tr, real, letter, *, wide=False, full=False):
    start, end = tr["outage_window_sec"]
    gate = real.loc[real.dataset == "D3", "quality_max_m"].unique().item()
    window = end - start
    left, right = start - window, end + window
    ax.axvspan(start, end, color=PALETTE["outage_band"], alpha=0.4, lw=0)
    for edge in (start, end):
        ax.axvline(edge, color=SLATE, ls="--", lw=0.95)
    methods = [REF, M21, PIC, VB, LEGACY]
    if full:
        methods.insert(2, M18)
        methods.append(ASYM)
    for i, method in enumerate(methods):
        prefix = method.lower().replace("(", " ").replace(")", "").replace("-", " ")
        prefix = "_".join(prefix.split())
        t = tr[prefix + "_time"]
        visible = (t >= left) & (t <= right)
        err = tr[prefix + "_pos_err"][visible]
        style = {"mfc": WHITE, "ls": "--"} if method == LEGACY else {}
        _line(
            ax,
            t[visible],
            err,
            NAV_KEYS[method],
            method.removeprefix("Neural-AKF "),
            offset=i * 4,
            zorder=4 if method == REF else 3,
            **style,
        )
    ax.set(
        xlim=(left, right), yscale="log", xlabel="Elapsed time (s)", ylabel="3D position error (m)"
    )
    ax.margins(y=0.09)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_title(
        f"({letter}) i2Nav-WHU D3  ·  {window:g} s GNSS outage  ·  {gate:g} m gate",
        pad=28 if wide else 44,
    )
    _legend(
        ax,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=5 if wide else (4 if full else 3),
        handlelength=1.85,
        columnspacing=0.95,
    )
    ax.text(
        (start + end) / 2,
        0.055,
        "GNSS outage",
        transform=ax.get_xaxis_transform(),
        ha="center",
        fontsize=SMALL,
        color=SLATE,
        weight="bold",
    )


def _lorenz3d(ax, tr):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(to_rgba(WHITE))
        axis.set_major_locator(MaxNLocator(4))
    for key, name, label in [
        ("truth", "x_true_0", "Ground truth"),
        ("m4", "x_m4_0", "M4 Canonical"),
    ]:
        states = tr[name][:400]
        ax.plot(
            *states.T, **(get_method_style(key) | dict(lw=1.05, ms=3, markevery=36)), label=label
        )
    ax.view_init(elev=23, azim=-58)
    ax.set_box_aspect((1.35, 1.5, 1.02), zoom=1.12)
    ax.tick_params(pad=0)
    for axis, name in zip((ax.xaxis, ax.yaxis, ax.zaxis), ("x₁", "x₂", "x₃")):
        axis.set_label_text(name)
        axis.labelpad = 1
    ax.set_title("(a) Lorenz-63 tracking  ·  400 steps", pad=10)
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=2)


def _corner_traces(ax, tr, quantity=None):
    """Plot individual archived trajectories, not averages over starts or seeds."""
    corners = [(0.01, 0.01), (100, 100), (100, 0.01), (0.01, 100)]
    colors = [PALETTE["m4_stabilized"], PALETTE["d3_accent"], SLATE, PALETTE["observation"]]
    overview = quantity is None
    curves = (
        [(i, q) for i in range(2) for q in ("Q", "R")]
        if overview
        else [(i, quantity) for i in range(4)]
    )
    for i, q in curves:
        a, b = corners[i]
        mask = (tr["method"] == STABILIZED) & (tr["alpha"] == a) & (tr["beta"] == b)
        index = np.flatnonzero(mask).item()
        values = tr[f"ale_{q.lower()}"][index]
        label = f"({a:g}, {b:g})"
        if overview:
            label = f"{q}  {label}"
        ax.plot(
            np.arange(1, len(values) + 1),
            values,
            color=colors[i],
            label=label,
            ls="--" if overview and q == "R" else "-",
            lw=1.05,
            marker=("s", "o", "^", "D")[i],
            markevery=(60 * i, 250),
            ms=3.2,
        )
    ax.axhline(ALE_LIMIT, color=INK, ls="--", lw=1.1, label=f"ALE = {ALE_LIMIT:.2f}")
    ax.set(
        yscale="log",
        xlabel="Online step",
        ylabel="Average log error" if overview else f"ALE({quantity})",
    )
    ax.margins(x=0.01)
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_ylim(0.015, 6)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    if overview:
        ax.set_title(f"(c) {STABILIZED}  ·  mis-specified starts", pad=44)
        _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=3)


def hero(tr, paired, d3, real, init=None):
    wide = init is None
    fig = plt.figure(figsize=(10.4, 6.8) if wide else (10.6, 7.2))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.974,
        bottom=0.082,
        top=0.927,
        wspace=0.35,
        hspace=0.60,
        height_ratios=(1.07, 1),
    )
    _lorenz3d(fig.add_subplot(grid[0, 0], projection="3d"), tr)
    _forest(fig.add_subplot(grid[0, 1]), paired, "b", compact=True)
    if not wide:
        _corner_traces(fig.add_subplot(grid[1, 0]), init)
    _outage(
        fig.add_subplot(grid[1, :] if wide else grid[1, 1]),
        d3,
        real,
        "c" if wide else "d",
        wide=wide,
    )
    return fig


def states(tr):
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(8.8, 7.2),
        sharex=True,
        gridspec_kw=dict(top=0.877, bottom=0.085, left=0.088, right=0.975, hspace=0.22),
    )
    t = np.arange(1, 401) * DT
    for d, ax in enumerate(axes[:3]):
        ax.scatter(
            t[::4],
            tr["z_obs_0"][:400:4, d],
            s=10,
            color=PALETTE["observation"],
            label="Observation (every 4th)",
        )
        for key, name, label, offset in [
            ("truth", "x_true_0", "Ground truth", 0),
            ("oracle_iekf", "x_iekf_0", ORACLE, 10),
            ("m4", "x_m4_0", "M4 Canonical", 25),
        ]:
            _line(ax, t, tr[name][:400, d], key, label, offset=offset, lw=1.0)
        ax.set_ylabel(("x₁(t)", "x₂(t)", "x₃(t)")[d])
        ax.margins(x=0)
    fig.suptitle("Lorenz-63 state tracking and uncertainty at unit noise", weight="bold", y=0.975)
    _legend(axes[0], bbox_to_anchor=(0.5, 1.24), loc="upper center", ncol=4)
    err = tr["err_m4_mc"][:, :400]
    sd = 2 * tr["model_std_m4_x1"][:400]
    mc = 2 * err.std(axis=0, ddof=1)
    ax = axes[-1]
    ax.fill_between(t, -sd, sd, color=BAND, label="Model ±2 SD")
    for sign in (1, -1):
        ax.plot(
            t,
            sign * mc,
            color=SLATE,
            ls="--",
            lw=1,
            label=f"Empirical ±2 SD (N = {len(err)})" if sign == 1 else None,
        )
    _line(ax, t, err[0], "m4", "M4 single-run error", lw=0.95)
    ax.set(xlabel="Time (s)", ylabel="x₁ error")
    # Reserve separate rows for the error legend and its data.
    for i, panel in enumerate(axes):
        panel.set_position([0.088, (0.717, 0.522, 0.327, 0.085)[i], 0.885, 0.16])
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3)
    return fig


def _ellipses(ax, tr):
    truth = tr["x_true_0"][:250, :2]
    est = tr["x_m4_0"][:250, :2]
    _line(ax, *truth.T, "truth", "Truth", lw=1.05)
    _line(ax, *est.T, "m4", "M4", lw=0.95, ms=2.8)
    for i, step in enumerate((20, 60, 110, 175, 225)):
        cov = tr["P_m4_0"][step, :2, :2]
        values, vecs = np.linalg.eigh((cov + cov.T) / 2)
        diameters = 2 * np.sqrt(chi2.ppf(0.95, 2) * np.maximum(values, 0))
        angle = np.degrees(np.arctan2(*vecs[::-1, 0]))
        ax.add_patch(
            Ellipse(
                est[step],
                *diameters,
                angle=angle,
                facecolor=to_rgba(PALETTE["m4"], 0.18),
                edgecolor=INK,
                lw=1.1,
                zorder=6,
                label="95% ellipse" if i == 0 else None,
            )
        )
    bounds = np.vstack([truth, est])
    ax.set(
        xlim=(bounds[:, 0].min() - 4, bounds[:, 0].max() + 4),
        ylim=(bounds[:, 1].min() - 4, bounds[:, 1].max() + 4),
        xlabel="x₁",
        ylabel="x₂",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("(d) State trajectory and covariance  ·  250 steps", pad=26)
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=3)


def consistency(tr):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9.8, 7.0),
        gridspec_kw=dict(
            left=0.085, right=0.972, top=0.936, bottom=0.084, wspace=0.24, hspace=0.52
        ),
    )
    lo, hi = tr["chi2_bounds"]
    t = DT * np.arange(1, len(tr["nees_m4"]) + 1)
    for ax, letter, metric in zip(axes[0], "ab", ("nees", "nis")):
        ax.axhspan(lo, hi, color=PALETTE["chi2_band"], lw=0, label="95% χ² band")
        ax.axhline(3, color=INK, ls=":", lw=1, label="Expected mean")
        for key, suffix, label in [("m4", "m4", "M4"), ("oracle_iekf", "iekf", ORACLE)]:
            data = tr[f"{metric}_{suffix}"]
            coverage = np.mean((lo <= data) & (data <= hi))
            _line(
                ax,
                t,
                data,
                key,
                f"{label} ({coverage:.1%})",
                zorder=4 if suffix == "iekf" else 3,
                lw=0.83,
                offset=72 if suffix == "iekf" else 0,
            )
            peak = np.argmax(data)
            if data[peak] > 7.5:
                ax.annotate(
                    f"{label} peak {data[peak]:.2f}",
                    (t[peak], 7.45),
                    (0.15, 0.86),
                    textcoords="axes fraction",
                    fontsize=8,
                    color=PALETTE[key],
                    arrowprops=dict(arrowstyle="->", color=PALETTE[key], lw=1),
                )
        ax.set(
            xlim=(0, t[-1]), ylim=(0, 7.5), xlabel="Time (s)", ylabel=f"Average {metric.upper()}"
        )
        ax.set_title(f"({letter}) {metric.upper()}  ·  fraction of steps in the 95% band", pad=9)
        _legend(ax, loc="lower right", bbox_to_anchor=(0.98, 0.04), ncol=2)
    ax = axes[1, 0]
    lags = tr["acf_lags"][1:16]
    # The experiment discards the first 100 innovations for long sequences.
    count = len(t) - 100 if len(t) > 125 else len(t)
    bound = 1.96 / np.sqrt(count)
    ax.axhspan(-bound, bound, color=PALETTE["chi2_band"], lw=0, label="95% white-noise bounds")
    for key, suffix, shift, label in [
        ("oracle_iekf", "iekf", -0.19, ORACLE),
        ("m4", "m4", 0.19, "M4"),
    ]:
        ax.bar(lags + shift, tr[f"acf_{suffix}"][1:16], width=0.38, color=PALETTE[key], label=label)
    ax.set(xticks=lags, xlabel="Lag (steps)", ylabel="Innovation ACF (x₁)")
    ax.axhline(0, color=SLATE, lw=0.65)
    ax.set_title(f"(c) Innovation autocorrelation  ·  {count} samples", pad=26)
    _legend(ax, loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=3)
    _ellipses(axes[1, 1], tr)
    return fig


def _heatmap(ax, table, norm, *, absolute=False, failed=None):
    """Choose black or white numerals by relative luminance of each actual cell."""
    arr = table.to_numpy(dtype=float)
    nrows, ncols = arr.shape
    x_edges = np.arange(ncols + 1, dtype=float) - 0.5
    y_edges = np.arange(nrows + 1, dtype=float) - 0.5
    image = ax.pcolormesh(
        x_edges,
        y_edges,
        arr,
        norm=norm,
        cmap="viridis" if absolute else "magma_r",
        shading="flat",
        edgecolors="none",
    )
    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(-0.5, nrows - 0.5)
    for (i, j), v in np.ndenumerate(arr):
        if failed is not None and failed.iloc[i, j]:
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5), 1, 1, facecolor=INK, hatch="//", edgecolor=SLATE, lw=0.6
                )
            )
            label, color = "FAIL", WHITE
        else:
            rgb = np.array(image.cmap(norm(v))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            color = WHITE if linear @ [0.2126, 0.7152, 0.0722] < 0.179 else "black"
            label = f"{v:.2f}" if absolute else (f"{v:.1f}×" if v >= 10 else f"{v:.2f}×")
        ax.text(j, i, label, ha="center", va="center", weight="bold", fontsize=8.0, color=color)
    ax.grid(False)
    ax.set_xticks(range(ncols), [f"{v:g}" for v in table.columns])
    ax.set_yticks(range(nrows), [f"{v:g}" for v in table.index])
    ax.tick_params(direction="out", length=3)
    return image


def _scale(fig, image, bounds, ticks, label, *, horizontal=False):
    cb = fig.colorbar(
        image, cax=fig.add_axes(bounds), orientation="horizontal" if horizontal else "vertical"
    )
    cb.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
    cb.ax.minorticks_off()
    cb.set_label(label)


def grid_heatmaps(data):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9.2, 7.8),
        gridspec_kw=dict(left=0.088, right=0.882, bottom=0.075, top=0.94, wspace=0.53, hspace=0.34),
    )
    methods = [ORACLE, CANONICAL, STABILIZED, "PICDAKF"]
    tables = [
        data.loc[data.method == m].pivot(index="r2", columns="q2", values="armse_mean")
        for m in methods
    ]
    oracle = tables[0]
    ratios = [tbl / oracle for tbl in tables[1:]]
    top = max(20, 10 * np.ceil(np.max(ratios) / 10))
    norm = LogNorm(min(1, np.min(ratios)), top)
    image = _heatmap(axes[0, 0], oracle, LogNorm(), absolute=True)
    axes[0, 0].set_title("(a) Oracle IEKF  ·  true Q and R", pad=9)
    _scale(fig, image, [0.414, 0.57, 0.015, 0.37], [0.05, 0.1, 0.2, 0.5, 1, 2, 4], "ARMSE")
    for ax, table, title in zip(
        axes.flat[1:], ratios, ["(b) M4 Canonical", "(c) M4 Stabilized", "(d) PICDAKF"]
    ):
        image = _heatmap(ax, table, norm)
        ax.set_title(title, pad=9)
    _scale(
        fig,
        image,
        [0.9, 0.075, 0.016, 0.865],
        sorted({1, 2, 5, 10, 20, top}),
        "ARMSE / Oracle IEKF  ·  (b)–(d)",
    )
    for ax in axes.flat:
        ax.set(xlabel="Process variance  q²", ylabel="Observation variance  r²")
    return fig


def training(tr, curves):
    fig = plt.figure(figsize=(10.2, 6.6))
    gs = fig.add_gridspec(
        2, 2, left=0.085, right=0.977, top=0.928, bottom=0.085, hspace=0.45, wspace=0.25
    )
    ax = fig.add_subplot(gs[0, 0])
    inset = ax.inset_axes([0.155, 0.47, 0.41, 0.36], zorder=5)
    for i, mode in enumerate(["M1", "M2", "M3"]):
        subset = curves[curves["mode"] == mode].sort_values("epoch")
        _line(ax, subset.epoch, subset.val_nll, mode.lower(), mode, offset=i * 12, lw=1.0)
        zoom = subset[subset.epoch.between(1, 40)]
        _line(inset, zoom.epoch, zoom.val_nll, mode.lower(), offset=i, lw=1, ms=3.0)
    inset.margins(y=0.2)
    inset.set_xticks([1, 10, 20, 30, 40])
    inset.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    inset.yaxis.set_major_locator(MaxNLocator(4))
    inset.tick_params(labelsize=SMALL, pad=2)
    inset.set_title("Epochs 1–40", fontsize=8)
    ax.set(xlabel="Epoch", ylabel="Validation NLL (100 steps)")
    ax.set_title("(a) Offline validation loss", pad=9)
    _legend(ax, loc="upper right", bbox_to_anchor=(0.99, 0.98))
    ax = fig.add_subplot(gs[0, 1])
    steps = np.arange(1, len(tr["rmse_iekf"]) + 1)
    t = steps * DT
    ax.axhline(1, ls=":", color=INK, lw=1.1, label="True variance")
    for label, ls, offset in [("Q", "-", 0), ("R", "--", 75)]:
        diag = tr[f"{label}_diag_m4_can"]
        _line(
            ax,
            t,
            diag.mean(axis=1),
            "m4",
            f"{label} diagonal mean",
            ls=ls,
            offset=offset,
            mfc=WHITE if label == "R" else PALETTE["m4"],
        )
        band_opts = (
            dict(
                facecolor=to_rgba(PALETTE["m4"], 0.16),
                edgecolor=to_rgba(PALETTE["m4"], 0.45),
                lw=0.7,
                ls="-",
                zorder=1,
            )
            if label == "Q"
            else dict(
                facecolor=to_rgba(PALETTE["oracle_ukf"], 0.14),
                edgecolor=to_rgba(SLATE, 0.7),
                lw=0.95,
                ls="--",
                zorder=2,
            )
        )
        ax.fill_between(
            t,
            diag.min(axis=1),
            diag.max(axis=1),
            label=f"{label} 3-axis range",
            **band_opts,
        )
    ax.set(xlabel="Time (s)", ylabel="Variance")
    ax.set_title("(b) Online M4 variance estimates  ·  start at 0.25 I", pad=9)
    ax.margins(x=0)
    _legend(ax, loc="lower right", bbox_to_anchor=(0.98, 0.045))
    ax = fig.add_subplot(gs[1, :])
    late = ax.inset_axes([0.38, 0.34, 0.59, 0.44], zorder=5)
    tail = t >= t[-1] / 4
    for i, (key, suffix, label) in enumerate(
        [
            ("m4", "m4_can", "M4 Canonical"),
            ("m4_stabilized", "m4_stab", "M4 Stabilized"),
            ("oracle_iekf", "iekf", ORACLE),
        ]
    ):
        cumulative = np.cumsum(tr[f"rmse_{suffix}"]) / steps
        _line(ax, t, cumulative, key, label, offset=i * 53)
        _line(late, t[tail], cumulative[tail], key, offset=i * 40, lw=1.1, ms=3.5)
    late.set_xlim(t[tail][0], t[-1])
    late.tick_params(labelsize=SMALL, pad=2)
    late.yaxis.set_major_locator(MaxNLocator(4))
    late.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    late.set_xlabel("Time (s)", fontsize=8, labelpad=1)
    # A logarithmic time axis keeps both the first update and the steady state visible.
    ax.set(
        xscale="log", xlim=(t[0], t[-1]), xlabel="Time (s, log scale)", ylabel="Cumulative ARMSE"
    )
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 40]
    ax.set_xticks([v for v in ticks if v <= t[-1]])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_title("(c) Cumulative online ARMSE", pad=9)
    _legend(ax, loc="upper right", bbox_to_anchor=(0.99, 0.955), ncol=3)
    return fig


def architecture(data, bench, unit):
    fig, (ax, cpu) = plt.subplots(
        1,
        2,
        figsize=(10.0, 4.8),
        gridspec_kw=dict(left=0.072, right=0.974, top=0.886, bottom=0.18, wspace=0.24),
    )
    oracle = unit.loc[(unit.regime == "online") & (unit.method == ORACLE), "armse_eucl_mean"].item()
    detail = ax.inset_axes([0.30, 0.27, 0.67, 0.43], zorder=5)
    zoom_limits = (1.345, 1.379)
    labels = data[data.variant == "cholesky_sgd"].sort_values("num_params").architecture.tolist()
    x = np.arange(len(labels))
    for panel in (ax, detail):
        panel.axhline(
            oracle,
            color=PALETTE["oracle_iekf"],
            ls=get_method_style("oracle_iekf")["ls"],
            lw=1.1,
            label=f"Oracle IEKF ({oracle:.4f})",
        )
        panel.set_xlim(-0.45, len(x) - 0.55)
        for variant, key, label in [
            ("cholesky_sgd", "m4", "M4 Canonical"),
            ("log_diag_adam", "m4_stabilized", "M4 Stabilized"),
        ]:
            rows = data[data.variant == variant].set_index("architecture").loc[labels]
            keep = (
                rows.armse_mean.between(*zoom_limits)
                if panel is detail
                else rows.armse_mean.notna()
            )
            panel.errorbar(
                x[keep],
                rows.armse_mean[keep],
                yerr=rows.armse_std[keep],
                label=label,
                capsize=2,
                ms=4,
                **get_method_style(key),
            )
    zero_hidden = data[
        (data.variant == "cholesky_sgd") & data.architecture.str.contains("0-hidden")
    ]
    for failed in zero_hidden[zero_hidden.n_failed > 0].itertuples():
        ax.annotate(
            f"0-hidden\n{failed.n_failed}/{failed.n_failed + failed.n_ok} failed\n"
            f"mean {failed.armse_mean:.2f}",
            (labels.index(failed.architecture), failed.armse_mean),
            xytext=(0.17, 0.78),
            textcoords="axes fraction",
            fontsize=8,
            color=PALETTE["m4"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["m4"]),
        )
    short = [s.replace(", ", "×").strip("[]") if not s.startswith("[]") else "0" for s in labels]
    ax.set_xticks(x, short, rotation=28, ha="right")
    ax.set(
        xlabel="Hidden layer widths", ylabel="ARMSE (mean ± SD of successful runs)", ylim=(0, None)
    )
    detail.set(ylim=zoom_limits)
    detail.set_xticks(x, short, rotation=45, ha="right")
    detail.tick_params(labelsize=6.8, pad=1)
    detail.set_yticks([1.345, 1.355, 1.365, 1.375])
    ax.set_title("(a) M4 architecture sensitivity", pad=11)
    _legend(ax, loc="upper right", bbox_to_anchor=(0.99, 0.985))
    gpu = bench.backend.str.startswith("GPU")
    colors = [PALETTE["gpu_bar" if g else "cpu_bar"] for g in gpu]
    names = [
        b.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "").replace(" (", "\n(")
        for b in bench.backend
    ]
    bars = cpu.bar(names, bench.tasks_per_sec, color=colors, width=0.62)
    cpu.grid(axis="x", visible=False)
    cpu.set_ylim(0, bench.tasks_per_sec.max() * 1.15)
    cpu.bar_label(bars, fmt="%.3f", padding=4, fontsize=8.5, weight="bold")
    cpu.set_ylabel("Throughput (tasks/s)")
    cpu.set_xlabel("Backend (w = workers)")
    cpu.set_title("(b) Sequential 3 × 3 AKF throughput  ·  T = 500", pad=11)
    return fig


def _dumbbell(ax, synthetic, real):
    labels = []
    sets = [("Synthetic", synthetic)] + [(d, real.loc[d]) for d in ("D2", "D3")]
    for group, (dataset, sample) in enumerate(sets):
        if group:
            ax.axhline(group * 3 - 0.5, color=PALETTE["observation"], lw=0.9)
        for method in ("VBAKF", "PICDAKF", "SHAKF"):
            y = len(labels)
            labels.append(f"{dataset}   {method}")
            before = sample.loc[f"{method} (legacy)"]
            after = sample.loc[f"{method} (tuned)"]
            style = get_method_style(method.lower())
            ax.hlines(y, after, before, color=style["color"], lw=1.5)
            for point, fill in [(before, WHITE), (after, style["color"])]:
                ax.plot(point, y, marker=style["marker"], ms=6, color=style["color"], mfc=fill)
            ax.annotate(
                f"{before / after:.1f}×",
                (max(before, after), y),
                (7, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                weight="bold",
            )
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xscale="log", xlabel=RMSE, ylim=(len(labels) - 0.45, -0.55))
    ax.set_xlim(right=ax.get_xlim()[1] * 2.5)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_title("(b) Validation-tuned vs. legacy baselines", pad=44)
    handles = [
        Line2D([], [], color=SLATE, marker="o", ls="none", mfc=fill, label=name)
        for fill, name in [
            (SLATE, "← Validation-tuned block scales"),
            (WHITE, "Legacy isotropic"),
        ]
    ]
    _legend(ax, handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)


def _synthetic(ax, sample):
    methods = [
        M21,
        "KF(Mis-100x)",
        REF,
        M18,
        PIC,
        VB,
        ASYM,
        "SHAKF (tuned)",
        "INS-only",
        "KF(Mis-I)",
        "IAKF (tuned)",
    ]
    values = sample.loc[methods]
    left = values.min() / 1.5
    for y, (name, value) in enumerate(values.items()):
        style = get_method_style(NAV_KEYS[name])
        ax.hlines(y, left, value, color=BAND, lw=1.3)
        ax.plot(value, y, color=style["color"], marker=style["marker"], ms=6)
        txt = f"{value:.2f}" if value < 100 else f"{value:.0f}"
        ax.annotate(txt, (value, y), (7, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(methods)), [m.removeprefix("Neural-AKF ") for m in methods])
    ax.set(
        xscale="log",
        xlim=(left, max(1e4, values.max() * 4)),
        ylim=(len(methods) - 0.45, -0.55),
        xlabel=RMSE,
    )
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_title("(c) Synthetic GNSS/INS  ·  120 s", pad=11)


def _real_comparison(ax, real):
    methods = [
        "KF(Mis-100x)",
        M21_R025,
        REF,
        M21,
        PIC,
        VB,
        M18,
        ASYM,
        "SHAKF (tuned)",
        "KF(Mis-I)",
    ]
    x = np.array([0.0, 1.32, 2.38, 3.22, 4.18, 5.24, 6.14, 7.22, 8.38, 9.38])
    d2, d3 = [real.loc[d].loc[methods].to_numpy() for d in ("D2", "D3")]
    ax.vlines(x, d2, d3, lw=1.6, color=BAND)
    for values, key, marker, title, dy in [
        (d2, "d2_accent", "o", "D2", -6.5),
        (d3, "d3_accent", "s", "D3", 6.5),
    ]:
        ax.scatter(x, values, color=PALETTE[key], s=28, marker=marker, label=title, zorder=4)
        for i, v in enumerate(values):
            txt = (
                f"{v:.3f}"
                if v < 1
                else f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"
            )
            ax.annotate(
                txt,
                (x[i], v),
                (0, dy),
                textcoords="offset points",
                ha="center",
                va="top" if dy < 0 else "bottom",
                fontsize=6.6,
                color=PALETTE[key],
            )
    ax.set(
        yscale="log", ylabel=RMSE, xlim=(-0.82, x[-1] + 0.68), ylim=(d2.min() / 3.8, d3.max() * 3.8)
    )
    tick_labels = [
        "KF\n(Mis-100x)",
        "M4 (21d)\nr0=0.25",
        "KF(Ref)",
        "M4\n(21d)",
        "PICDAKF\n(tuned)",
        "VBAKF\n(tuned)",
        "M4\n(18d)",
        "KF\n(Mis-Asym)",
        "SHAKF\n(tuned)",
        "KF\n(Mis-I)",
    ]
    ax.set_xticks(x, tick_labels, fontsize=6.4)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_title("(d) i2Nav-WHU  ·  paired route comparison", pad=11)
    _legend(ax, loc="upper left", bbox_to_anchor=(0.025, 0.96), ncol=2)


def navigation(tr, syn, real):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.4, 7.6),
        gridspec_kw=dict(left=0.125, right=0.985, top=0.883, bottom=0.087, wspace=0.36, hspace=0.39),
    )
    _outage(axes[0, 0], tr, real, "a", full=True)
    synthetic = syn.set_index("method").pos_3d
    runs = real.set_index(["dataset", "method"]).pos_3d
    _dumbbell(axes[0, 1], synthetic, runs)
    _synthetic(axes[1, 0], synthetic)
    _real_comparison(axes[1, 1], runs)
    return fig


def _outcomes(ax, raw):
    methods = [STABILIZED, CANONICAL, "PSCDAKF", "PICDAKF", "VBAKF", "SHAKF"]
    enriched = raw.copy()
    enriched["no_later_viol"] = (
        enriched["converged"].fillna(False).astype(bool) & (enriched["late_violations"] == 0)
    )
    counts = (
        enriched.groupby("method")[
            ["converged", "final_window_sustained", "no_later_viol", "failed"]
        ]
        .sum()
        .loc[methods]
    )
    total = enriched.groupby("method").size().loc[methods].unique().item()
    y = np.arange(len(methods))
    styles = [
        ("First sustained", SLATE, ""),
        ("Final 100", PALETTE["observation"], "///"),
        ("No later viol.", PALETTE["oracle_iekf"], "\\\\\\"),
        ("Failed", PALETTE["d3_accent"], ""),
    ]
    for i, (name, color, hatch) in enumerate(styles):
        vals = counts.iloc[:, i].to_numpy()
        bars = ax.barh(
            y + (i - 1.5) * 0.215,
            vals,
            height=0.17,
            color=color,
            label=name,
            hatch=hatch,
            edgecolor=WHITE,
            lw=0.45,
        )
        ax.bar_label(
            bars, labels=[str(int(v)) if v else "" for v in vals], fontsize=6.4, padding=2.5
        )
    ax.set_yticks(
        y,
        ["M4 LogDiag", "M4 Cholesky", "PSCDAKF", "PICDAKF", "VBAKF (R only)", "SHAKF"],
        fontsize=SMALL,
    )
    ax.set(xlim=(0, total), ylim=(len(y) - 0.35, -0.60), xlabel=f"Runs (out of {total} per method)")
    ax.set_xticks(np.linspace(0, total, 6))
    for pos in y[counts.sum(axis=1).to_numpy() == 0]:
        ax.text(total * 0.035, pos, "0 in all four", va="center", color=SLATE, fontsize=SMALL)
    ax.grid(axis="y", visible=False)
    ax.set_title("(f) Convergence outcomes", pad=36)
    _legend(
        ax,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.035),
        ncol=2,
        handlelength=1.1,
        columnspacing=0.9,
        fontsize=SMALL - 0.4,
    )


def robustness(summary, raw, tr):
    fig = plt.figure(figsize=(10.8, 7.2))
    gs = fig.add_gridspec(
        2,
        3,
        left=0.066,
        right=0.97,
        top=0.905,
        bottom=0.086,
        wspace=0.30,
        hspace=0.66,
        height_ratios=(1, 1),
    )
    tables = []
    for m in [STABILIZED, CANONICAL, "PSCDAKF"]:
        sub = summary[summary.method == m]
        table = sub.pivot(index="beta", columns="alpha", values="ratio_mean")
        failed = sub.pivot(index="beta", columns="alpha", values="failed_seeds")
        tables.append((m, table, failed, sub.n_seeds.sum()))
    ratios = [tbl for _, tbl, _, _ in tables]
    norm = LogNorm(min(1, np.nanmin(ratios)), max(3, np.ceil(np.nanmax(ratios))))
    for i, (name, table, failed, n) in enumerate(tables):
        ax = fig.add_subplot(gs[0, i])
        image = _heatmap(ax, table, norm, failed=failed > 0)
        title = f"({'abc'[i]}) {name}\n{failed.to_numpy().sum()}/{n} failed"
        ax.set_title(title, pad=7, fontsize=9.2)
        ax.set(xlabel="Initial Q scale  α", ylabel="Initial R scale  β")
    _scale(fig, image, [0.316, 0.508, 0.39, 0.014], [1, 1.2, 1.5, 2, 2.5, 3], "", horizontal=True)
    fig.text(0.302, 0.514, "5-seed mean ARMSE / Oracle IEKF", ha="right", va="center", fontsize=8)
    fig.text(0.72, 0.514, "Hatched cells indicate failed starts", va="center", fontsize=8)
    seed = np.unique(tr["seed"]).item()
    for i, q in enumerate(["Q", "R"]):
        ax = fig.add_subplot(gs[1, i])
        _corner_traces(ax, tr, q)
        ax.set_title(
            f"({'de'[i]}) M4 LogDiag+Adam  ·  ALE({q})  ·  seed {seed}", pad=36, fontsize=8.8
        )
        if i == 0:
            _legend(
                ax,
                loc="lower center",
                bbox_to_anchor=(1.15, 1.04),
                ncol=5,
                handlelength=1.45,
                columnspacing=0.9,
            )
    outcome = fig.add_subplot(gs[1, 2])
    box = outcome.get_position()
    outcome.set_position([box.x0 + 0.046, box.y0, box.width - 0.046, box.height])
    _outcomes(outcome, raw)
    return fig


def multiseed(paired, gate):
    fig, (ax, sensitivity) = plt.subplots(
        1,
        2,
        figsize=(10.4, 4.9),
        gridspec_kw=dict(left=0.125, right=0.975, top=0.887, bottom=0.136, wspace=0.25),
    )
    _forest(ax, paired, "a", compact=False)
    levels = [np.nan, *sorted(gate.quality_max_m.dropna().unique(), reverse=True)]
    values = gate.pivot(index="method", columns="quality_max_m", values="pos_3d").reindex(
        columns=levels
    )
    for method in GATE_METHODS:
        # Dodge the nearly coincident M4 and PICDAKF markers on a categorical axis.
        _line(
            sensitivity,
            np.arange(len(levels)) + {M21: -0.035, PIC: 0.035}.get(method, 0),
            values.loc[method],
            NAV_KEYS[method],
            method.removeprefix("Neural-AKF "),
            ms=6,
        )
    sensitivity.set_xticks(range(len(levels)), ["No gate"] + [f"{v:.1f} m" for v in levels[1:]])
    sensitivity.set(
        xlabel="GNSS quality gate",
        ylabel=RMSE,
        ylim=(0, values.loc[GATE_METHODS].max().max() * 1.15),
    )
    sensitivity.set_title("(b) i2Nav-WHU D3  ·  quality-gate sensitivity", pad=9)
    _legend(sensitivity, loc="upper left", bbox_to_anchor=(0.026, 0.97))
    sensitivity.text(
        0.975,
        0.045,
        "SHAKF (tuned) omitted for y-scale (53.6–232.6 m)",
        transform=sensitivity.transAxes,
        ha="right",
        va="bottom",
        fontsize=SMALL - 0.3,
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=WHITE, edgecolor=BAND, lw=0.8),
    )
    return fig


def _load(path):
    if path.suffix == ".csv":
        return pd.read_csv(path)
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def generate_all(
    metrics_dir: Path,
    out_dir: Path,
    skip_missing: bool = False,
    expect_count: int | None = None,
    hero_layout: str = "option_b",
    hero_only: bool = False,
) -> int:
    """Dispatch each figure only when all its own data sources are available."""
    apply_ieee_style()
    matplotlib.rcParams["axes.axisbelow"] = True
    if hero_layout not in ("option_a", "option_b"):
        raise ValueError(f"Unknown hero layout {hero_layout!r}")
    hero_inputs = (ONLINE, PAIRS, D3, REAL) + ((INIT,) if hero_layout == "option_a" else ())
    jobs = [
        ("fig2_hero_overview", hero, hero_inputs),
        ("fig3_lorenz_states_and_error", states, (ONLINE,)),
        ("fig4_nees_nis_consistency", consistency, (ONLINE,)),
        ("fig5_noise_grid_heatmaps", grid_heatmaps, ("lorenz_noise_grid_5x5.csv",)),
        ("fig6_m1_m4_and_training", training, (ONLINE, "lorenz_offline_training_curves.csv")),
        (
            "fig7_architecture_and_efficiency",
            architecture,
            (
                "lorenz_arch_ablation.csv",
                "lorenz_compute_benchmark.csv",
                "lorenz_unit_noise_summary.csv",
            ),
        ),
        ("fig8_gnss_ins_navigation", navigation, (D3, "gins_synthetic_summary.csv", REAL)),
        (
            "fig9_init_robustness",
            robustness,
            ("lorenz_init_robustness_summary.csv", "lorenz_init_robustness_raw.csv", INIT),
        ),
        ("fig10_multiseed_and_gate", multiseed, (PAIRS, "gins_d3_gate_ablation.csv")),
    ]
    generated = 0
    for stem, draw, inputs in jobs[:1] if hero_only else jobs:
        paths = [metrics_dir / file for file in inputs]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            message = f"{stem} requires {', '.join(missing)}"
            if not skip_missing:
                raise FileNotFoundError(message)
            print(f"Skipping {message}")
            continue
        fig = draw(*map(_load, paths))
        try:
            # Preserve the specified canvas even with save_figure's tight bounding box.
            fig.add_artist(
                Rectangle(
                    (0, 0),
                    1,
                    1,
                    transform=fig.transFigure,
                    facecolor=WHITE,
                    edgecolor="none",
                    zorder=-10,
                )
            )
            with matplotlib.rc_context({"savefig.pad_inches": 0}):
                save_figure(fig, out_dir / stem)
        finally:
            plt.close(fig)
        generated += 1
    print(f"Generated {generated} standalone figure(s) into {out_dir}")
    if expect_count is not None and generated != expect_count:
        raise RuntimeError(f"Expected {expect_count} generated figures, got {generated}")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--expect-count", type=int)
    parser.add_argument("--hero-layout", choices=("option_a", "option_b"), default="option_b")
    parser.add_argument(
        "--hero-only", action="store_true", help="Render only Fig. 2 for layout comparisons."
    )
    generate_all(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

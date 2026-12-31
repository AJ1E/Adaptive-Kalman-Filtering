"""Standalone public figure reproduction script (single source of truth for Figs. 2–8).

Reproduces all quantitative multi-panel figures (Figs. 2 through 8) directly
from the verified benchmark artifacts in ``results/metrics/`` using only
``akf``, ``matplotlib``, ``numpy``, ``pandas``, and ``scipy``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import chi2

from akf.evaluation.metrics import chi2_consistency_bounds
from akf.utils.plotting import PALETTE, apply_ieee_style, save_figure


def _draw_ellipse(
    ax: plt.Axes,
    mean_xy: np.ndarray,
    cov_2x2: np.ndarray,
    color: str,
    label: str | None = None,
) -> None:
    cov = 0.5 * (cov_2x2 + cov_2x2.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[order], 0.0), vecs[:, order]
    scale = float(np.sqrt(chi2.ppf(0.95, df=2)))
    ang = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    ax.add_patch(
        Ellipse(
            xy=(float(mean_xy[0]), float(mean_xy[1])),
            width=2.0 * scale * np.sqrt(vals[0]),
            height=2.0 * scale * np.sqrt(vals[1]),
            angle=ang,
            edgecolor=color,
            facecolor=color,
            alpha=0.18,
            lw=1.0,
        )
    )
    ax.add_patch(
        Ellipse(
            xy=(float(mean_xy[0]), float(mean_xy[1])),
            width=2.0 * scale * np.sqrt(vals[0]),
            height=2.0 * scale * np.sqrt(vals[1]),
            angle=ang,
            edgecolor=color,
            facecolor="none",
            lw=1.0,
            label=label,
        )
    )


def _outage_bounds(gtr: np.lib.npyio.NpzFile, is_d3: bool) -> tuple[float, float]:
    if "outage_window_sec" in gtr:
        w = gtr["outage_window_sec"]
        return float(w[0]), float(w[1])
    if is_d3:
        t0 = float(gtr["kf_ref_time"][0])
        return (292875.0 - t0, 292931.0 - t0) if t0 > 1000.0 else (415.0, 471.0)
    return 50.0, 70.0


def generate_all(
    metrics_dir: Path,
    out_dir: Path,
    skip_missing: bool = False,
    expect_count: int | None = None,
) -> int:
    matplotlib.use("Agg")
    apply_ieee_style()
    generated = 0

    unit_csv = metrics_dir / "lorenz_unit_noise_summary.csv"
    traces_npz = metrics_dir / "lorenz_online_traces.npz"
    d3_npz = metrics_dir / "gins_i2nav_d3_traces.npz"
    syn_npz = metrics_dir / "gins_synthetic_traces.npz"

    if unit_csv.exists() and traces_npz.exists():
        unit_df = pd.read_csv(unit_csv)
        tr = np.load(traces_npz)
        t = np.arange(1, len(tr["ale_q_m4_can"]) + 1) * 0.02

        # Fig 2: 4-Panel Overview
        fig = plt.figure(figsize=(10.6, 7.0))
        gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28)

        ax3d = fig.add_subplot(gs[0, 0], projection="3d")
        x_tru = tr["x_true_0"][:600]
        x_m4 = tr["x_m4_0"][:600]
        z_floor = float(np.min(x_tru[:, 2])) - 3.0
        ax3d.plot(x_tru[:, 0], x_tru[:, 1], np.full(len(x_tru), z_floor), color="#CBD5E1", lw=0.75, alpha=0.8)
        ax3d.plot(x_tru[:, 0], x_tru[:, 1], x_tru[:, 2], color=PALETTE["truth"], lw=1.1, label="Ground truth")
        ax3d.plot(x_m4[:, 0], x_m4[:, 1], x_m4[:, 2], color=PALETTE["m4"], lw=0.95, ls="--", label="Neural-MLE AKF (M4)")
        ax3d.set_xlabel("$x_1$", labelpad=1)
        ax3d.set_ylabel("$x_2$", labelpad=1)
        ax3d.set_zlabel("$x_3$", labelpad=1)
        ax3d.set_zlim(z_floor, float(np.max(x_tru[:, 2])) + 2.0)
        ax3d.view_init(elev=22, azim=-58)
        ax3d.set_title("(a) 3D Lorenz-63 Tracking (Online M4)", pad=4)
        ax3d.legend(loc="upper left", fontsize=6.8)

        ax_b = fig.add_subplot(gs[0, 1])
        rows_online = [
            ("online", "Oracle UKF", "Oracle UKF", "#64748B"),
            ("online", "Oracle IEKF", "Oracle IEKF", "#64748B"),
            ("online", "M4 (Cholesky+SGD)", "M4 (Cholesky) †", PALETTE["m4"]),
            ("online", "M4 (LogDiag+Adam)", "M4 (LogDiag) †", PALETTE["m4_stabilized"]),
            ("online", "PSCDAKF", "PSCDAKF", "#94A3B8"),
            ("online", "PICDAKF", "PICDAKF", "#94A3B8"),
            ("online", "VBAKF", "VBAKF", "#94A3B8"),
            ("online", "SHAKF", "SHAKF", "#94A3B8"),
        ]
        rows_offline = [
            ("offline", "Oracle IEKF (offline test)", "Oracle IEKF (off.)", "#64748B"),
            ("offline", "M2 (Cholesky+SGD, best_val)", "M2 (Offline) †", PALETTE["m2"]),
            ("offline", "M3 (Cholesky+SGD, best_val)", "M3 (Offline) †", PALETTE["m2"]),
        ]
        y_coords, labels, means, errs, colors = [], [], [], [], []
        y_cur = 0.0
        for reg, meth, disp, col in rows_online:
            r = unit_df[(unit_df["regime"] == reg) & (unit_df["method"] == meth)].iloc[0]
            y_coords.append(y_cur)
            labels.append(disp)
            means.append(float(r["armse_eucl_mean"]))
            errs.append(float(r["armse_eucl_ci95_high"] - r["armse_eucl_mean"]))
            colors.append(col)
            y_cur += 1.0
        sep_y = y_cur - 0.1
        y_cur += 0.7
        for reg, meth, disp, col in rows_offline:
            r = unit_df[(unit_df["regime"] == reg) & (unit_df["method"] == meth)].iloc[0]
            y_coords.append(y_cur)
            labels.append(disp)
            means.append(float(r["armse_eucl_mean"]))
            errs.append(float(r["armse_eucl_ci95_high"] - r["armse_eucl_mean"]))
            colors.append(col)
            y_cur += 1.0
        ax_b.barh(y_coords, means, xerr=errs, color=colors, height=0.68, capsize=2.0, error_kw={"lw": 0.9, "ecolor": "#1E293B"})
        ax_b.axhline(sep_y, color="#CBD5E1", ls="--", lw=0.9)
        ax_b.text(4.08, 0.15, "Online (T=2000)", ha="right", va="top", fontsize=6.5, color="#475569", style="italic")
        ax_b.text(4.08, sep_y + 0.25, "Offline (T=100)", ha="right", va="top", fontsize=6.5, color="#475569", style="italic")
        ax_b.set_yticks(y_coords)
        ax_b.set_yticklabels(labels, fontsize=7.0)
        ax_b.invert_yaxis()
        ax_b.set_xlabel("Euclidean ARMSE (Mean ± 95% CI, 5 seeds)")
        ax_b.set_title("(b) Lorenz Unit-Noise Benchmark ($q^2=r^2=1$)")
        ax_b.set_xlim(0.0, 4.15)
        for yp, mv, ev in zip(y_coords, means, errs):
            ax_b.text(mv + ev + 0.05, yp, f"{mv:.4f}", va="center", ha="left", fontsize=6.5, color="#1E293B")

        ax_c = fig.add_subplot(gs[1, 0])
        ax_c.plot(t, tr["ale_q_m4_can"], color=PALETTE["m2"], lw=1.35, label=r"M4 (Cholesky) $\mathrm{ALE}(Q)$")
        ax_c.plot(t, tr["ale_r_m4_can"], color=PALETTE["m4"], lw=1.35, ls="--", label=r"M4 (Cholesky) $\mathrm{ALE}(R)$")
        ax_c.plot(t, tr["ale_q_m4_stab"], color=PALETTE["m4_stabilized"], lw=1.15, ls="-.", label=r"M4 (LogDiag, unit init) $\mathrm{ALE}(Q)$")
        ax_c.plot(t, tr["ale_r_m4_stab"], color=PALETTE["m3"], lw=1.15, ls=":", label=r"M4 (LogDiag, unit init) $\mathrm{ALE}(R)$")
        ax_c.set_xlabel("Time (s)")
        ax_c.set_ylabel(r"Diagonal ALE ($\log_{10}$ units)")
        ax_c.set_title("(c) Online Covariance Identification Error")
        ax_c.legend(loc="upper right", fontsize=6.3)

        ax_d = fig.add_subplot(gs[1, 1])
        gins_path = d3_npz if d3_npz.exists() else syn_npz
        if gins_path.exists():
            gtr = np.load(gins_path)
            t0 = float(gtr["kf_ref_time"][0])
            for keys, lbl, col, ls in [
                (("kf_ref",), "KF(Ref)", PALETTE["kf_ref"], "--"),
                (("neural_akf_m4_21d", "neural_akf_m4__21d"), "Neural-AKF M4 (21d) †", PALETTE["m4"], "-"),
                (("neural_akf_m4_18d", "neural_akf_m4__18d"), "Neural-AKF M4 (18d) †", PALETTE["m2"], "-."),
                (("picdakf",), "PICDAKF", PALETTE["picdakf"], ":"),
            ]:
                for k in keys:
                    if f"{k}_time" in gtr:
                        ax_d.plot(gtr[f"{k}_time"] - t0, np.maximum(gtr[f"{k}_pos_err"], 0.05), color=col, ls=ls, lw=1.2, label=lbl)
                        break
            ax_d.set_yscale("log")
            ax_d.set_ylim(0.1, 8000.0)
            out_s, out_e = _outage_bounds(gtr, gins_path == d3_npz)
            if gins_path == d3_npz:
                ax_d.axvspan(out_s, out_e, color="#FDE68A", alpha=0.45, label="56 s GNSS Outage (5 m gate)")
                ax_d.set_title("(d) Vehicle GNSS/INS D3 (56 s Outage)")
            else:
                ax_d.axvspan(out_s, out_e, color="#FDE68A", alpha=0.45, label="20 s GNSS Outage")
                ax_d.set_title("(d) Synthetic 21-State GNSS/INS (20 s Outage)")
            ax_d.set_xlabel("Elapsed Time (s)")
            ax_d.set_ylabel("3D Position Error (m, log scale)")
            ax_d.legend(loc="upper left", fontsize=6.2, ncol=2)
        save_figure(fig, out_dir / "fig2_hero_overview", formats=("png", "svg", "pdf"))
        plt.close(fig)
        generated += 1

        # Fig 3: 4-Panel Lorenz State Tracking & Error Envelopes
        n_show = 400
        t_s = t[:n_show]
        x_tru = tr["x_true_0"][:n_show]
        z_obs = tr["z_obs_0"][:n_show]
        x_m4 = tr["x_m4_0"][:n_show]
        x_iekf = tr["x_iekf_0"][:n_show]
        err_mc = tr["err_m4_mc"][:, :n_show]
        model_std = tr["model_std_m4_x1"][:n_show]
        fig, axes = plt.subplots(4, 1, figsize=(8.8, 7.0), sharex=True)
        for d, name in enumerate([r"$x_1(t)$", r"$x_2(t)$", r"$x_3(t)$"]):
            axes[d].scatter(t_s[::4], z_obs[::4, d], s=5.0, color=PALETTE["observation"], alpha=0.65, label="Noisy obs. $z_k$" if d == 0 else None)
            axes[d].plot(t_s, x_tru[:, d], color=PALETTE["truth"], lw=1.25, label="Ground truth" if d == 0 else None)
            axes[d].plot(t_s, x_iekf[:, d], color=PALETTE["oracle_iekf"], lw=1.0, ls="--", label="Oracle IEKF" if d == 0 else None)
            axes[d].plot(t_s, x_m4[:, d], color=PALETTE["m4"], lw=1.0, ls=":", label="Neural-MLE AKF (M4)" if d == 0 else None)
            axes[d].set_ylabel(name)
        axes[0].set_title("Lorenz-63 State Tracking & Covariance Self-Consistency ($q^2=1, r^2=1$, First 8 s)")
        axes[0].legend(loc="upper right", ncol=4, fontsize=6.9)
        mc_std = err_mc.std(axis=0, ddof=1)
        axes[3].fill_between(t_s, -2 * model_std, 2 * model_std, color=PALETTE["m2"], alpha=0.18, label=r"Model $\pm 2\sqrt{P}$")
        axes[3].plot(t_s, 2 * mc_std, color=PALETTE["m3"], ls="--", lw=1.0, label=r"MC empirical $\pm 2$ SD (N=100)")
        axes[3].plot(t_s, -2 * mc_std, color=PALETTE["m3"], ls="--", lw=1.0)
        axes[3].plot(t_s, err_mc[0], color=PALETTE["m4"], lw=0.9, label="Single-run error")
        axes[3].axhline(0.0, color="#94A3B8", lw=0.6)
        axes[3].set_xlabel("Time (s)")
        axes[3].set_ylabel(r"$x_1$ Error")
        axes[3].legend(loc="upper right", ncol=3, fontsize=6.6)
        fig.tight_layout()
        save_figure(fig, out_dir / "fig3_lorenz_states_and_error", formats=("png", "svg", "pdf"))
        plt.close(fig)
        generated += 1

        # Fig 4: 4-Panel NEES/NIS/ACF/2D Error Ellipses
        n_runs = int(tr["n_runs"][0])
        lo, hi = chi2_consistency_bounds(dim=3, n_runs=n_runs, confidence=0.95)
        fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6))
        for ax, k_ie, k_m4, title, ylabel in [
            (axes[0, 0], "nees_iekf", "nees_m4", "(a) Average NEES (% = steps in 95% $\\chi^2$ band)", "Average NEES"),
            (axes[0, 1], "nis_iekf", "nis_m4", "(b) Average NIS (% = steps in 95% $\\chi^2$ band)", "Average NIS"),
        ]:
            ax.axhspan(lo, hi, color="#10B981", alpha=0.14, label="95% χ² region")
            ax.axhline(3.0, color="#64748B", ls=":", lw=0.8, label=f"Expected E[{ylabel.split()[-1]}] = 3")
            ie_cov = 100.0 * float(np.mean((tr[k_ie] >= lo) & (tr[k_ie] <= hi)))
            m4_cov = 100.0 * float(np.mean((tr[k_m4] >= lo) & (tr[k_m4] <= hi)))
            ax.plot(t, tr[k_ie], color=PALETTE["oracle_iekf"], ls="--", lw=1.0, label=f"Oracle IEKF ({ie_cov:.1f}%)")
            ax.plot(t, tr[k_m4], color=PALETTE["m4"], lw=1.0, label=f"Neural-MLE AKF (M4) ({m4_cov:.1f}%)")
            ax.text(
                0.98,
                0.96,
                f"M={n_runs}, d=3, df={3 * n_runs}\n95% χ²/M: [{lo:.2f}, {hi:.2f}]",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.4,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1"},
            )
            ax.set_xlabel("Time (s)")
            ax.set_ylabel(ylabel)
            ax.set_ylim(0.0, 6.5)
            ax.set_title(title)
            ax.legend(loc="lower right", fontsize=6.4)

        lags = tr["acf_lags"][1:16]
        w_b = 0.36
        bnd = 1.96 / np.sqrt(1900.0)
        axes[1, 0].axhspan(-bnd, bnd, color="#10B981", alpha=0.14, label=f"95% white-noise bound ±{bnd:.3f} (N=1900)")
        axes[1, 0].bar(lags - w_b / 2, tr["acf_iekf"][1:16], width=w_b, color=PALETTE["oracle_iekf"], label="Oracle IEKF")
        axes[1, 0].bar(lags + w_b / 2, tr["acf_m4"][1:16], width=w_b, color=PALETTE["m4"], label="Neural-MLE AKF (M4)")
        axes[1, 0].axhline(0.0, color="#475569", lw=0.7)
        axes[1, 0].set_ylim(-0.08, 0.13)
        axes[1, 0].set_xlabel("Lag $k$")
        axes[1, 0].set_ylabel("Sample ACF ($x_1$)")
        axes[1, 0].set_title("(c) Innovation Whiteness Autocorrelation (ACF)")
        axes[1, 0].legend(loc="upper right", ncol=2, fontsize=6.3)

        x_tru2 = tr["x_true_0"][:250]
        x_m42 = tr["x_m4_0"][:250]
        P_m42 = tr["P_m4_0"][:250]
        axes[1, 1].plot(x_tru2[:, 0], x_tru2[:, 1], color=PALETTE["truth"], lw=1.15, label="Ground truth")
        axes[1, 1].plot(x_m42[:, 0], x_m42[:, 1], color=PALETTE["m4"], lw=1.0, ls="--", label="M4 estimate")
        for idx_e, k_step in enumerate([20, 70, 120, 175, 225]):
            _draw_ellipse(
                axes[1, 1],
                x_m42[k_step, :2],
                P_m42[k_step, :2, :2],
                PALETTE["m2"],
                label="95% cov. ellipse ($\\chi^2_2$)" if idx_e == 0 else None,
            )
        axes[1, 1].set_aspect("equal", adjustable="datalim")
        axes[1, 1].set_xlabel("$x_1$")
        axes[1, 1].set_ylabel("$x_2$")
        axes[1, 1].set_title("(d) 2D State Trajectory & 95% Error Ellipses")
        axes[1, 1].legend(loc="lower right", fontsize=6.5)
        fig.tight_layout()
        save_figure(fig, out_dir / "fig4_nees_nis_consistency", formats=("png", "svg", "pdf"))
        plt.close(fig)
        generated += 1

        # Fig 6: 3-Panel Training NLL, Online Variance Convergence & Cumulative ARMSE
        curves_csv = metrics_dir / "lorenz_offline_training_curves.csv"
        if curves_csv.exists():
            cdf = pd.read_csv(curves_csv)
            fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
            for mode, col, ls in [("M1", PALETTE["m1"], ":"), ("M2", PALETTE["m2"], "-"), ("M3", PALETTE["m3"], "--")]:
                sub_c = cdf[cdf["mode"] == mode]
                axes[0].plot(sub_c["epoch"], sub_c["val_nll"], color=col, ls=ls, lw=1.3, label=f"{mode} Val NLL")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Validation NLL (100 steps)")
            axes[0].set_title("(a) Offline Validation NLL (M1–M3, Unit Init)")
            axes[0].legend(loc="upper right", fontsize=6.6)

            q_diag = tr["Q_diag_m4_can"]
            r_diag = tr["R_diag_m4_can"]
            axes[1].axhline(1.0, color=PALETTE["truth"], ls="--", lw=1.0, label="True $q^2=r^2=1.0$")
            axes[1].plot(t, q_diag.mean(axis=1), color=PALETTE["m2"], lw=1.35, label=r"Estimated $\mathrm{mean}(\mathrm{diag}(Q_k))$")
            axes[1].fill_between(t, q_diag.min(axis=1), q_diag.max(axis=1), color=PALETTE["m2"], alpha=0.16)
            axes[1].plot(t, r_diag.mean(axis=1), color=PALETTE["m4"], lw=1.35, ls="-.", label=r"Estimated $\mathrm{mean}(\mathrm{diag}(R_k))$")
            axes[1].fill_between(t, r_diag.min(axis=1), r_diag.max(axis=1), color=PALETTE["m4"], alpha=0.16)
            axes[1].set_xlabel("Time (s)")
            axes[1].set_ylabel("Estimated Variance")
            axes[1].set_title("(b) Online M4 Variance Identification (Init 0.25I)")
            axes[1].legend(loc="lower right", fontsize=6.5)

            cum_iekf = np.cumsum(tr["rmse_iekf"]) / np.arange(1, len(t) + 1)
            cum_can = np.cumsum(tr["rmse_m4_can"]) / np.arange(1, len(t) + 1)
            cum_stab = np.cumsum(tr["rmse_m4_stab"]) / np.arange(1, len(t) + 1)
            axes[2].plot(t, cum_iekf, color=PALETTE["oracle_iekf"], ls="--", lw=1.35, label="Oracle IEKF")
            axes[2].plot(t, cum_can, color=PALETTE["m4"], lw=1.4, label="M4 (Cholesky+SGD)")
            axes[2].plot(t, cum_stab, color=PALETTE["m4_stabilized"], lw=1.35, ls=":", label="M4 (LogDiag+Adam)")
            axes[2].set_xlabel("Time (s)")
            axes[2].set_ylabel("Cumulative ARMSE")
            axes[2].set_title("(c) Cumulative Online ARMSE Convergence")
            axes[2].set_ylim(1.30, 1.52)
            axes[2].legend(loc="upper right", fontsize=6.6)
            fig.tight_layout()
            save_figure(fig, out_dir / "fig6_m1_m4_and_training", formats=("png", "svg", "pdf"))
            plt.close(fig)
            generated += 1
    elif not skip_missing:
        raise FileNotFoundError(
            f"Missing {unit_csv} or {traces_npz}. Run experiments/lorenz/run_unit_noise.py first."
        )

    # Fig 5: 4-Panel 5x5 Noise Grid Heatmaps with Outward Ticks & Shared Colorbar
    grid_csv = metrics_dir / "lorenz_noise_grid_5x5.csv"
    if grid_csv.exists():
        df = pd.read_csv(grid_csv)
        r_vals = sorted(df["r2"].unique())
        q_vals = sorted(df["q2"].unique())
        oracle = df[df["method"] == "Oracle IEKF"].pivot(index="r2", columns="q2", values="armse_mean")
        panels = [
            ("Oracle IEKF", "(a) Oracle IEKF (True $Q, R$ Ref.)", "abs"),
            ("M4 (Cholesky+SGD)", "(b) M4 Canonical (Cholesky+SGD)", "ratio"),
            ("M4 (LogDiag+Adam)", "(c) M4 Stabilized (LogDiag+Adam)", "ratio"),
            ("PICDAKF", "(d) PICDAKF (Cheng et al., 2025)", "ratio"),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.4), sharey=True, gridspec_kw={"wspace": 0.14})
        im_ratio = None
        for idx_p, (ax, (meth, title, mode)) in enumerate(zip(axes, panels)):
            piv = df[df["method"] == meth].pivot(index="r2", columns="q2", values="armse_mean")
            if mode == "abs":
                mat = np.log10(np.clip(piv.values, 1e-4, None))
                ax.imshow(mat, cmap="viridis", aspect="auto", vmin=-1.5, vmax=0.8)
                for i in range(len(r_vals)):
                    for j in range(len(q_vals)):
                        txt_col = "white" if mat[i, j] < -0.2 else "#111827"
                        ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
            else:
                ratio = piv.values / oracle.values
                log_r = np.log10(np.clip(ratio, 1.0, 10.0))
                im_ratio = ax.imshow(log_r, cmap="magma_r", aspect="auto", vmin=0.0, vmax=1.0)
                for i in range(len(r_vals)):
                    for j in range(len(q_vals)):
                        rt = ratio[i, j]
                        txt_col = "white" if log_r[i, j] > 0.55 else "#111827"
                        lbl_txt = f"{rt:.1f}×" if rt >= 10.0 else f"{rt:.2f}×"
                        ax.text(j, i, lbl_txt, ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
            ax.set_xticks(range(len(q_vals)))
            ax.set_xticklabels([f"{v:g}" for v in q_vals])
            ax.set_yticks(range(len(r_vals)))
            ax.set_yticklabels([f"{v:g}" for v in r_vals])
            ax.tick_params(axis="x", direction="out", length=3)
            ax.tick_params(axis="y", direction="out", length=3 if idx_p == 0 else 0)
            ax.set_xlabel("$q^2$ (Process Noise)")
            ax.set_title(title, fontsize=8.0)
            ax.grid(False)
        axes[0].set_ylabel("$r^2$ (Measurement Noise)")
        cbar = fig.colorbar(im_ratio, ax=axes[1:].tolist(), fraction=0.025, pad=0.02)
        cbar.set_ticks([0.0, np.log10(2.0), np.log10(5.0), 1.0])
        cbar.set_ticklabels(["1×", "2×", "5×", "≥10×"])
        cbar.set_label("ARMSE / Oracle IEKF (log scale, saturated at ≥10×)", fontsize=7.4)
        fig.suptitle(
            "5×5 Multi-Decade Noise Grid: Oracle IEKF ARMSE (a) & Relative Ratio to Oracle IEKF (b–d, 5 Seeds)",
            fontsize=9.0,
            fontweight="bold",
            y=1.03,
        )
        save_figure(fig, out_dir / "fig5_noise_grid_heatmaps", formats=("png", "svg", "pdf"))
        plt.close(fig)
        generated += 1

    # Fig 7: Architecture Sensitivity & Compute Benchmark
    arch_csv = metrics_dir / "lorenz_arch_ablation.csv"
    bench_csv = metrics_dir / "lorenz_compute_benchmark.csv"
    if arch_csv.exists() and bench_csv.exists():
        adf = pd.read_csv(arch_csv)
        bdf = pd.read_csv(bench_csv)
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
        for var, col, mk, lbl in [
            ("cholesky_sgd", PALETTE["m4"], "o", "M4 Canonical (Cholesky+SGD)"),
            ("log_diag_adam", PALETTE["m4_stabilized"], "s", "M4 Stabilized (LogDiag+Adam)"),
        ]:
            sub_a = adf[adf["variant"] == var].sort_values("num_params")
            x_idx = np.arange(len(sub_a))
            y_raw = sub_a["armse_mean"].values
            y_val = np.clip(y_raw, 0.0, 4.0)
            y_err = np.nan_to_num(sub_a["armse_std"].values, nan=0.0)
            clipped = y_raw > 4.0
            axes[0].errorbar(x_idx[~clipped], y_val[~clipped], yerr=y_err[~clipped], color=col, marker=mk, lw=1.35, capsize=2.5, label=lbl)
            if np.any(clipped):
                axes[0].plot(x_idx[:2], y_val[:2], color=col, ls=":", lw=1.2)
                axes[0].scatter(x_idx[clipped], y_val[clipped], color=col, marker="^", s=45, zorder=5)
                for xi in x_idx[clipped]:
                    row = sub_a.iloc[xi]
                    axes[0].annotate(
                        f"clipped at 4.0;\n3/5 failed (mean {row['armse_mean']:.2f} ± {row['armse_std']:.2f})",
                        xy=(xi, 4.02),
                        xytext=(xi + 0.55, 3.25),
                        fontsize=6.5,
                        color=col,
                        arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
                    )
        arch_labels = adf[adf["variant"] == "cholesky_sgd"].sort_values("num_params")["architecture"].tolist()
        axes[0].set_xticks(range(len(arch_labels)))
        axes[0].set_xticklabels(arch_labels, rotation=26, ha="right", fontsize=7.0)
        axes[0].axhline(1.3547, color=PALETTE["oracle_iekf"], ls="--", lw=1.0, label="Oracle IEKF (1.3547)")
        axes[0].set_ylabel("Euclidean ARMSE (5 seeds, y clipped at 4.0)")
        axes[0].set_ylim(1.15, 4.40)
        axes[0].set_title("(a) Architecture Sensitivity (Hidden Depth / Width)")
        axes[0].legend(loc="upper right", fontsize=6.5)

        x_b = np.arange(len(bdf))
        bars = axes[1].bar(x_b, bdf["tasks_per_sec"], color=[PALETTE["m4"] if "GPU" in str(b) else PALETTE["m2"] for b in bdf["backend"]], width=0.58)
        axes[1].set_xticks(x_b)
        axes[1].set_xticklabels(
            [str(b).replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "") for b in bdf["backend"]],
            rotation=18,
            ha="right",
            fontsize=7.0,
        )
        axes[1].set_ylabel("Throughput (Tasks / sec)")
        axes[1].set_title("(b) 3×3 Sequential AKF Throughput (T=500): CPU vs. GPU")
        axes[1].set_ylim(0.0, float(bdf["tasks_per_sec"].max()) * 1.24)
        for bar, val in zip(bars, bdf["tasks_per_sec"]):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + 0.03, f"{val:.2f}/s", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        fig.tight_layout()
        save_figure(fig, out_dir / "fig7_architecture_and_efficiency", formats=("png", "svg", "pdf"))
        plt.close(fig)
        generated += 1

    # Fig 8: 3-Panel GNSS/INS Benchmark (Outage trace + Cleveland dot plots)
    syn_csv = metrics_dir / "gins_synthetic_summary.csv"
    i2_csv = metrics_dir / "gins_i2nav_summary.csv"
    if syn_csv.exists():
        has_i2 = i2_csv.exists() and d3_npz.exists()
        fig, axes = plt.subplots(1, 3 if has_i2 else 1, figsize=(12.0 if has_i2 else 6.2, 3.8))
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])
        syn_df = pd.read_csv(syn_csv).sort_values("pos_3d")
        if has_i2:
            gtr = np.load(d3_npz)
            t0 = float(gtr["kf_ref_time"][0])
            for keys, lbl, col, ls in [
                (("kf_ref",), "KF(Ref)", PALETTE["kf_ref"], "--"),
                (("neural_akf_m4_21d", "neural_akf_m4__21d"), "Neural-AKF M4 (21d) †", PALETTE["m4"], "-"),
                (("neural_akf_m4_18d", "neural_akf_m4__18d"), "Neural-AKF M4 (18d) †", PALETTE["m2"], "-."),
                (("picdakf",), "PICDAKF", PALETTE["picdakf"], ":"),
                (("vbakf",), "VBAKF", PALETTE["vbakf"], ":"),
            ]:
                for k in keys:
                    if f"{k}_time" in gtr:
                        axes[0].plot(gtr[f"{k}_time"] - t0, np.maximum(gtr[f"{k}_pos_err"], 0.05), color=col, ls=ls, lw=1.1, label=lbl)
                        break
            axes[0].set_yscale("log")
            axes[0].set_ylim(0.1, 10000.0)
            out_s, out_e = _outage_bounds(gtr, True)
            axes[0].axvspan(out_s, out_e, color="#FDE68A", alpha=0.5, label="56 s Outage")
            axes[0].set_xlabel("Elapsed Time (s)")
            axes[0].set_ylabel("3D Position Error (m, log scale)")
            axes[0].set_title("(a) i2Nav-WHU D3 Error (56 s Outage, 5 m Gate)")
            axes[0].legend(loc="upper left", fontsize=5.9, ncol=2)
            ax_syn, ax_i2 = axes[1], axes[2]
        else:
            ax_syn, ax_i2 = axes[0], None

        y_s = np.arange(len(syn_df))
        for yi, (_, row) in enumerate(syn_df.iterrows()):
            m, v = str(row["method"]), float(row["pos_3d"])
            col = PALETTE["kf_ref"] if "Ref" in m else PALETTE["m4"] if "21d" in m else PALETTE["m2"] if "18d" in m else "#64748B"
            ax_syn.hlines(yi, 0.15, v, color=col, lw=1.6, alpha=0.55)
            ax_syn.scatter(v, yi, color=col, s=38, zorder=4)
            ax_syn.text(v * 1.22, yi, f"{v:.2f} m", va="center", ha="left", fontsize=6.6)
        ax_syn.set_xscale("log")
        ax_syn.set_yticks(y_s)
        ax_syn.set_yticklabels(syn_df["method"], fontsize=7.0)
        ax_syn.invert_yaxis()
        ax_syn.set_xlabel("3D Position RMSE (m, log scale)")
        ax_syn.set_title("(b) Synthetic 120 s Benchmark (20 s Outage)")
        ax_syn.set_xlim(0.15, 2200.0)

        if ax_i2 is not None:
            i2_df = pd.read_csv(i2_csv)
            show_m = ["KF(Ref)", "Neural-AKF M4 (21d)", "Neural-AKF M4 (18d)", "PICDAKF", "VBAKF", "KF(Mis)"]
            x_m = np.arange(len(show_m))
            d2_v = [float(i2_df[(i2_df["dataset"] == "D2") & (i2_df["method"] == m)]["pos_3d"].iloc[0]) for m in show_m]
            d3_v = [float(i2_df[(i2_df["dataset"] == "D3") & (i2_df["method"] == m)]["pos_3d"].iloc[0]) for m in show_m]
            for xi, v2, v3 in zip(x_m, d2_v, d3_v):
                ax_i2.vlines(xi, min(v2, v3), max(v2, v3), color="#CBD5E1", lw=1.4, zorder=2)
            ax_i2.scatter(x_m, d2_v, color="#0284C7", marker="o", s=44, zorder=4, label="D2 (Multi-outage)")
            ax_i2.scatter(x_m, d3_v, color="#7C3AED", marker="s", s=44, zorder=4, label="D3 (56 s outage)")
            ax_i2.set_yscale("log")
            ax_i2.set_xticks(x_m)
            ax_i2.set_xticklabels(["KF(Ref)", "M4\n(21d)", "M4\n(18d)", "PICDAKF", "VBAKF", "KF(Mis)"], fontsize=6.6)
            ax_i2.set_ylabel("3D Position RMSE (m, log scale)")
            ax_i2.set_ylim(0.38, 16000.0)
            for xi, v2, v3 in zip(x_m, d2_v, d3_v):
                ax_i2.text(xi, v2 * 0.62, f"{v2:.1f}", ha="center", va="top", fontsize=6.0, color="#0284C7", fontweight="bold")
                ax_i2.text(xi, v3 * 1.28, f"{v3:.1f}", ha="center", va="bottom", fontsize=6.0, color="#7C3AED", fontweight="bold")
            ax_i2.set_title("(c) Public i2Nav-WHU D2 & D3 RMSE")
            ax_i2.legend(loc="upper left", fontsize=6.4)
        fig.tight_layout()
        save_figure(fig, out_dir / "fig8_gnss_ins_navigation", formats=("png", "svg", "pdf"))
        plt.close(fig)
        generated += 1

    print(f"Generated {generated} standalone figure(s) into {out_dir}")
    if expect_count is not None and generated != expect_count:
        raise RuntimeError(f"Expected {expect_count} generated figures, got {generated}")
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate figures from results/metrics/.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--expect-count", type=int, default=None)
    args = parser.parse_args()
    generate_all(args.metrics_dir, args.out_dir, skip_missing=args.skip_missing, expect_count=args.expect_count)


if __name__ == "__main__":
    main()

"""
Publication-Grade Multi-Panel Figure Generator for Paper 03:
Generates 6 vector (.pdf) and high-resolution raster (.png, 300 DPI) figures
in figures/ directly from the executed simulation outputs in results/.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, FancyArrowPatch
import matplotlib.gridspec as gridspec


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# IEEE Transactions publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "lines.linewidth": 1.35,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito inspired palette
COLORS = {
    "Passive": "#7F7F7F",
    "Skyhook": "#56B4E9",
    "LQR": "#009E73",
    "Nominal Preview-MPC": "#D55E00",
    "DC-APMPC": "#004488",
    "DC-APMPC (Fixed 30ms Model)": "#CC79A7",
    "w/o Delay Augmentation": "#E69F00",
    "w/o Online Mass Adaptation": "#CC79A7",
    "w/o Cov-Weighted Preview": "#56B4E9",
}


def save_fig(fig: plt.Figure, basename: str) -> None:
    pdf_path = FIG_DIR / f"{basename}.pdf"
    png_path = FIG_DIR / f"{basename}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  Saved {pdf_path.name} and {png_path.name}")


def draw_spring(ax, x_c: float, y_bot: float, y_top: float, width: float = 0.22, n_coils: int = 5, color="#333333"):
    ys = np.linspace(y_bot, y_top, 2 * n_coils + 3)
    xs = np.full_like(ys, x_c)
    for i in range(1, len(ys) - 1):
        xs[i] = x_c + (width if i % 2 == 1 else -width)
    ax.plot(xs, ys, color=color, lw=1.1, zorder=4)


def draw_damper(ax, x_c: float, y_bot: float, y_top: float, width: float = 0.20, color="#333333"):
    y_mid = 0.5 * (y_bot + y_top)
    h_cyl = 0.34 * (y_top - y_bot)
    ax.plot([x_c, x_c], [y_bot, y_mid - 0.5 * h_cyl], color=color, lw=1.1, zorder=4)
    ax.plot([x_c - width, x_c + width], [y_mid - 0.5 * h_cyl, y_mid - 0.5 * h_cyl], color=color, lw=1.1, zorder=4)
    ax.plot([x_c - width, x_c - width], [y_mid - 0.5 * h_cyl, y_mid + 0.5 * h_cyl], color=color, lw=1.1, zorder=4)
    ax.plot([x_c + width, x_c + width], [y_mid - 0.5 * h_cyl, y_mid + 0.5 * h_cyl], color=color, lw=1.1, zorder=4)
    ax.plot([x_c, x_c], [y_top, y_mid], color=color, lw=1.1, zorder=4)
    ax.plot([x_c - 0.72 * width, x_c + 0.72 * width], [y_mid, y_mid], color=color, lw=1.6, zorder=4)


def generate_fig1(traces: np.lib.npyio.NpzFile) -> None:
    """Fig 1: 4-DOF Nonlinear Half-Car & DC-APMPC Schematic + DFF-RLS Parameter Convergence."""
    fig = plt.figure(figsize=(7.2, 3.35))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.0, 1.0], wspace=0.26, hspace=0.28)

    # Panel (a): Schematic & Control Block Diagram
    ax_s = fig.add_subplot(gs[:, 0])
    ax_s.set_xlim(0.0, 10.0)
    ax_s.set_ylim(0.0, 7.6)
    ax_s.axis("off")

    # Control architecture blocks at top
    blk_est = FancyBboxPatch((0.15, 6.05), 4.15, 1.15, boxstyle="round,pad=0.10", fc="#EBF3FA", ec="#004488", lw=1.1)
    blk_mpc = FancyBboxPatch((5.05, 6.05), 4.80, 1.15, boxstyle="round,pad=0.10", fc="#FFF4E6", ec="#D55E00", lw=1.1)
    ax_s.add_patch(blk_est)
    ax_s.add_patch(blk_mpc)
    ax_s.text(2.22, 6.65, "Online DFF-RLS\n" + r"$\hat{m}_s,\, \hat{\delta}_{cg},\, \hat{I}_{yy}$",
              ha="center", va="center", fontsize=6.9, fontweight="bold", color="#003366")
    ax_s.text(7.45, 6.65, "Delay-Aug. DC-APMPC\n" + r"OSQP + $\gamma_{\mathrm{prev}}(j)$",
              ha="center", va="center", fontsize=6.9, fontweight="bold", color="#8C3800")
    ax_s.annotate("", xy=(4.98, 6.62), xytext=(4.38, 6.62),
                  arrowprops=dict(arrowstyle="->", color="#004488", lw=1.2))

    # Sprung chassis beam (slightly pitched)
    beam = Polygon([[1.05, 3.85], [7.35, 3.85], [7.35, 4.65], [1.05, 4.65]],
                   closed=True, fc="#D9E2EC", ec="#102A43", lw=1.3, zorder=5)
    ax_s.add_patch(beam)
    # Uncertain cargo block on rear of chassis
    cargo = FancyBboxPatch((1.35, 4.68), 1.65, 0.62, boxstyle="round,pad=0.05", fc="#F4C7AB", ec="#9C4221", lw=1.0, ls="--", zorder=5)
    ax_s.add_patch(cargo)
    ax_s.text(2.18, 4.99, r"$+\Delta m_s$", ha="center", va="center", fontsize=7.2, color="#7B2CBF", fontweight="bold")
    ax_s.text(4.35, 4.25, r"Sprung Chassis ($m_s, I_{yy}$)   $z_s, \theta$",
              ha="center", va="center", fontsize=7.6, fontweight="bold", color="#102A43", zorder=6)

    # Rear & Front corners (Rear at x=2.0, Front at x=6.4, travel -> right)
    for x_c, lbl, u_lbl in [(2.05, "r", r"$u_r(t-\tau_d)$"), (6.35, "f", r"$u_f(t-\tau_d)$")]:
        # Unsprung mass block
        um = FancyBboxPatch((x_c - 0.65, 1.85), 1.30, 0.52, boxstyle="round,pad=0.05", fc="#BCCCDC", ec="#243B53", lw=1.1, zorder=5)
        ax_s.add_patch(um)
        ax_s.text(x_c, 2.11, rf"$m_{{u{lbl}}}$", ha="center", va="center", fontsize=7.3, fontweight="bold")
        # Spring, asymmetric damper, and delayed actuator
        draw_spring(ax_s, x_c - 0.44, 2.38, 3.85, width=0.14, n_coils=4)
        draw_damper(ax_s, x_c, 2.38, 3.85, width=0.14)
        ax_s.annotate("", xy=(x_c + 0.44, 3.83), xytext=(x_c + 0.44, 2.40),
                      arrowprops=dict(arrowstyle="<->", color="#D55E00", lw=1.4))
        ax_s.text(x_c + 0.58, 3.12, u_lbl, fontsize=6.7, color="#B23A00", va="center")
        # Tire spring to road
        draw_spring(ax_s, x_c, 0.85, 1.85, width=0.15, n_coils=3, color="#222222")
        ax_s.text(x_c + 0.25, 1.32, rf"$k_{{t{lbl}}}$", fontsize=6.8, color="#222222")

    # Forward LiDAR sensor cone at front bumper (x = 7.35)
    lidar_cone = Polygon([[7.35, 4.15], [9.75, 1.05], [8.35, 0.82]], closed=True, fc="#56B4E9", alpha=0.24, ec="#0072B2", ls=":", lw=1.0)
    ax_s.add_patch(lidar_cone)
    ax_s.text(8.75, 2.55, "Noisy LiDAR\nPreview", ha="center", va="center", fontsize=6.9, color="#005082", fontweight="bold")
    ax_s.annotate("", xy=(8.6, 6.02), xytext=(8.6, 2.95),
                  arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0, ls="--"))
    ax_s.annotate("", xy=(2.25, 6.02), xytext=(3.5, 4.68),
                  arrowprops=dict(arrowstyle="->", color="#004488", lw=1.0, ls="--"))

    # Road surface profile at bottom
    xr = np.linspace(0.2, 9.8, 250)
    zr = 0.65 + 0.28 * np.exp(-((xr - 8.65) / 0.48) ** 2) + 0.04 * np.sin(4.0 * xr)
    ax_s.fill_between(xr, 0.15, zr, color="#E2E8F0", zorder=1)
    ax_s.plot(xr, zr, color="#334E68", lw=1.5, zorder=3)
    ax_s.annotate("", xy=(8.55, 5.25), xytext=(6.85, 5.25),
                  arrowprops=dict(arrowstyle="->", color="#102A43", lw=1.3))
    ax_s.text(7.70, 5.50, r"Speed $V$", ha="center", fontsize=7.4, fontweight="bold")
    ax_s.text(0.05, 7.38, "(a)", fontsize=9.5, fontweight="bold")

    # Panel (b): Online DFF-RLS Parameter Convergence (top: m_s, bottom: I_yy)
    t_c = traces["est_t_ctrl"]
    ms_true = traces["est_ms_true"]
    ms_hat = traces["est_ms_hat"]
    Iyy_true = traces["est_Iyy_true"]
    Iyy_hat = traces["est_Iyy_hat"]

    ax_m = fig.add_subplot(gs[0, 1])
    ax_m.fill_between(t_c, 0.95 * ms_true, 1.05 * ms_true, color="#004488", alpha=0.12, label=r"$\pm 5\%$ Band")
    ax_m.plot(t_c, ms_true, color="#222222", ls="--", lw=1.25, label=r"True $m_s(t)$")
    ax_m.plot(t_c, ms_hat, color="#004488", lw=1.55, label=r"DFF-RLS $\hat{m}_s(t)$")
    ax_m.axhline(750.0, color="#D55E00", ls=":", lw=1.0, label="Nominal (750 kg)")
    ax_m.axvline(5.0, color="#7F7F7F", ls="-.", lw=0.9)
    ax_m.set_ylabel("Sprung Mass (kg)")
    ax_m.set_xlim(0.0, 11.0)
    ax_m.set_ylim(510.0, 1060.0)
    ax_m.legend(loc="upper left", ncol=2, frameon=True, handlelength=1.4, columnspacing=0.7, fontsize=6.8)
    ax_m.set_title("(b) Online DFF-RLS Payload Tracking", loc="left", fontsize=8.8, fontweight="bold")
    ax_m.tick_params(labelbottom=False)

    ax_i = fig.add_subplot(gs[1, 1], sharex=ax_m)
    ax_i.fill_between(t_c, 0.95 * Iyy_true, 1.05 * Iyy_true, color="#009E73", alpha=0.12)
    ax_i.plot(t_c, Iyy_true, color="#222222", ls="--", lw=1.25, label=r"True $I_{yy}(t)$")
    ax_i.plot(t_c, Iyy_hat, color="#009E73", lw=1.55, label=r"DFF-RLS $\hat{I}_{yy}(t)$")
    ax_i.axhline(1220.0, color="#D55E00", ls=":", lw=1.0, label=r"Nominal ($1220\,\mathrm{kg\cdot m^2}$)")
    ax_i.axvline(5.0, color="#7F7F7F", ls="-.", lw=0.9)
    ax_i.text(5.15, 920.0, "Payload Step\n580→960 kg", fontsize=7.0, color="#333333")
    ax_i.set_xlabel("Time (s)")
    ax_i.set_ylabel(r"Pitch Inertia ($\mathrm{kg\cdot m^2}$)")
    ax_i.set_ylim(840.0, 1740.0)
    ax_i.legend(loc="upper left", frameon=True, fontsize=6.8)

    save_fig(fig, "fig1_system_and_estimator")


def generate_fig2(traces: np.lib.npyio.NpzFile) -> None:
    """Fig 2: Scenario 1 Speed-Bump Transient Response (Laden 960 kg, tau_d = 30 ms)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.65), sharex=True)
    t = traces["bump_t_sim"]
    mask = (t >= 2.30) & (t <= 4.35)
    tp = t[mask]

    ctrls = [
        ("Passive", "passive", "--", 1.15),
        ("Skyhook", "skyhook", "-.", 1.2),
        ("LQR", "lqr", ":", 1.3),
        ("Nominal Preview-MPC", "nominal_preview_mpc", "-", 1.25),
        ("DC-APMPC", "dc_apmpc", "-", 1.65),
    ]

    # (a) Heave acceleration
    ax = axes[0, 0]
    for label, slug, ls, lw in ctrls:
        ax.plot(tp, traces[f"bump_{slug}_acc_cg"][mask], label=label, color=COLORS[label], ls=ls, lw=lw)
    ax.set_ylabel(r"Heave Accel. $\ddot{z}_G$ ($\mathrm{m/s^2}$)")
    ax.set_title("(a) Sprung CG Vertical Acceleration", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.7, ncol=1, framealpha=0.9)

    # (b) Pitch angular acceleration
    ax = axes[0, 1]
    for label, slug, ls, lw in ctrls:
        ax.plot(tp, traces[f"bump_{slug}_acc_th"][mask], label=label, color=COLORS[label], ls=ls, lw=lw)
    ax.set_ylabel(r"Pitch Accel. $\ddot{\theta}$ ($\mathrm{rad/s^2}$)")
    ax.set_title("(b) Chassis Pitch Angular Acceleration", loc="left", fontweight="bold")

    # (c) Rear/Max critical rattle-space deflection vs +/- 80 mm hard limit
    ax = axes[1, 0]
    ax.axhline(80.0, color="#B22222", ls="--", lw=1.1, label=r"Rattle Limit ($\pm 80$ mm)")
    ax.axhline(-80.0, color="#B22222", ls="--", lw=1.1)
    for label, slug, ls, lw in ctrls:
        ax.plot(tp, traces[f"bump_{slug}_dz_r"][mask] * 1000.0, color=COLORS[label], ls=ls, lw=lw)
    # Shaded road bump profile timing at bottom
    zf_mm = traces["bump_zf_road"][mask] * 350.0 - 92.0
    zr_mm = traces["bump_zr_road"][mask] * 350.0 - 92.0
    ax.fill_between(tp, -92.0, zf_mm, color="#999999", alpha=0.22, label="Front/Rear Bump")
    ax.fill_between(tp, -92.0, zr_mm, color="#555555", alpha=0.22)
    ax.set_ylim(-94.0, 96.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Rear Deflection $\Delta z_r$ (mm)")
    ax.set_title("(c) Suspension Stroke vs. Rattle-Space Bound", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.7, framealpha=0.9)

    # (d) Front actuator force (showing 30 ms pre-actuation & +/- 4 kN saturation)
    ax = axes[1, 1]
    ax.axhline(4.0, color="#B22222", ls="--", lw=1.05, label=r"Saturation ($\pm 4.0$ kN)")
    ax.axhline(-4.0, color="#B22222", ls="--", lw=1.05)
    ax.plot(tp, traces["bump_dc_apmpc_u_cmd_f"][mask] / 1000.0, color="#66A3FF", ls=":", lw=1.1, label="DC-APMPC Cmd")
    for label, slug, ls, lw in [
        ("Skyhook", "skyhook", "-.", 1.15),
        ("LQR", "lqr", ":", 1.2),
        ("Nominal Preview-MPC", "nominal_preview_mpc", "-", 1.25),
        ("DC-APMPC", "dc_apmpc", "-", 1.65),
    ]:
        ax.plot(tp, traces[f"bump_{slug}_u_act_f"][mask] / 1000.0, label=f"{label} Act", color=COLORS[label], ls=ls, lw=lw)
    ax.set_ylim(-4.6, 4.6)
    ax.set_xlim(2.30, 4.35)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Front Force $u_f$ (kN)")
    ax.set_title(r"(d) Delayed Actuator Force ($\tau_d = 30$ ms)", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.5, ncol=2, framealpha=0.9)

    fig.tight_layout(pad=0.6)
    save_fig(fig, "fig2_speed_bump_transient")


def generate_fig3(traces: np.lib.npyio.NpzFile) -> None:
    """Fig 3: Heave & Pitch Acceleration PSD on ISO 8608 Class C Road (0.5-30 Hz)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))
    f = traces["psd_freq_hz"]
    mask = (f >= 0.5) & (f <= 30.0)
    fp = f[mask]

    ctrls = [
        ("Passive", "passive", "--", 1.2),
        ("Skyhook", "skyhook", "-.", 1.2),
        ("LQR", "lqr", ":", 1.3),
        ("Nominal Preview-MPC", "nominal_preview_mpc", "-", 1.3),
        ("DC-APMPC", "dc_apmpc", "-", 1.7),
    ]

    for idx_ax, (ax, key_prefix, ylabel, title) in enumerate([
        (axes[0], "psd_heave", r"Heave Accel. PSD ($(\mathrm{m/s^2})^2/\mathrm{Hz}$)", "(a) Vertical Heave Acceleration PSD"),
        (axes[1], "psd_pitch", r"Pitch Accel. PSD ($(\mathrm{rad/s^2})^2/\mathrm{Hz}$)", "(b) Pitch Angular Acceleration PSD"),
    ]):
        ax.axvspan(4.0, 8.0, color="#FDE68A", alpha=0.35, label="ISO 2631-1 Peak (4–8 Hz)" if idx_ax == 0 else None)
        ax.axvspan(10.0, 14.0, color="#FECACA", alpha=0.30, label="Wheel-Hop (10–14 Hz)" if idx_ax == 0 else None)
        for label, slug, ls, lw in ctrls:
            ax.semilogy(fp, np.maximum(traces[f"{key_prefix}_{slug}"][mask], 1e-6),
                        label=label if idx_ax == 0 else None, color=COLORS[label], ls=ls, lw=lw)
        ax.set_xlim(0.5, 26.0)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")

    axes[0].legend(loc="upper right", fontsize=6.6, framealpha=0.92)
    fig.tight_layout(pad=0.6)
    save_fig(fig, "fig3_iso_class_c_psd")


def generate_fig4(df_delay: pd.DataFrame, traces: np.lib.npyio.NpzFile) -> None:
    """Fig 4: Delay Robustness Sweep (0-50 ms) & 2D LiDAR Noise Sensitivity Heatmaps."""
    fig = plt.figure(figsize=(7.2, 2.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.0, 1.08], wspace=0.34)

    # Panel (a): 1D Actuator Delay Sweep
    ax0 = fig.add_subplot(gs[0])
    plot_order = [
        ("Passive", "--", "o"),
        ("Skyhook", "-.", "s"),
        ("LQR", ":", "^"),
        ("Nominal Preview-MPC", "-", "v"),
        ("DC-APMPC (Fixed 30ms Model)", "--", "d"),
        ("DC-APMPC", "-", "o"),
    ]
    for cname, ls, mk in plot_order:
        sub = df_delay[df_delay["controller"] == cname].sort_values("delay_ms")
        lbl = "DC-APMPC (Fixed 30 ms)" if "Fixed" in cname else cname
        ax0.plot(
            sub["delay_ms"],
            sub["awz_rms_ms2"],
            label=lbl,
            color=COLORS[cname],
            ls=ls,
            marker=mk,
             markersize=3.8,
            lw=1.5 if cname == "DC-APMPC" else 1.2,
        )
    ax0.set_xlabel(r"Actuator Transport Delay $\tau_d$ (ms)")
    ax0.set_ylabel(r"ISO 2631-1 $a_{wz}$ ($\mathrm{m/s^2}$)")
    ax0.set_title(r"(a) Delay Sweep ($\mathrm{SNR}=10$ dB)", loc="left", fontweight="bold", fontsize=8.5)
    ax0.legend(loc="upper left", fontsize=6.2, framealpha=0.92)

    delays = traces["grid_delays_ms"]
    noises = traces["grid_noise_mm"]
    h_nom = traces["heat_nom_awz"]
    h_dc = traces["heat_dc_awz"]
    vmin = float(min(np.min(h_nom), np.min(h_dc)))
    vmax = float(max(np.max(h_nom), np.max(h_dc)))

    for idx_h, (ax_idx, mat, title) in enumerate([
        (1, h_nom, "(b) Nominal Preview-MPC"),
        (2, h_dc, "(c) Proposed DC-APMPC"),
    ]):
        ax = fig.add_subplot(gs[ax_idx])
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="YlOrRd", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(delays)))
        ax.set_xticklabels([str(int(d)) for d in delays], fontsize=7.2)
        ax.set_yticks(np.arange(len(noises)))
        ax.set_yticklabels([str(int(n)) for n in noises], fontsize=7.2)
        ax.set_xlabel(r"Delay $\tau_d$ (ms)")
        if idx_h == 0:
            ax.set_ylabel(r"LiDAR Noise $\sigma_{v0}$ (mm)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
        ax.grid(False)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt_col = "white" if val > (vmin + 0.58 * (vmax - vmin)) else "#111111"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=6.0, color=txt_col)
        if idx_h == 1:
            cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
            cbar.set_label(r"$a_{wz}$ ($\mathrm{m/s^2}$)", fontsize=7.8)
            cbar.ax.tick_params(labelsize=7.0)

    save_fig(fig, "fig4_delay_noise_robustness")


def generate_fig5(df_s2: pd.DataFrame) -> None:
    """Fig 5: Multi-Criteria Trade-Off Across ISO Class B, C, D Roads & Payload States."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Grouped Ride Comfort awz across ISO Class B, C, D (averaged with error bars over payloads)
    ax0 = axes[0]
    ctrls = ["Passive", "Skyhook", "LQR", "Nominal Preview-MPC", "DC-APMPC"]
    classes = ["B", "C", "D"]
    x = np.arange(len(classes))
    w = 0.15

    for idx_c, cname in enumerate(ctrls):
        means = []
        mins = []
        maxs = []
        for cls in classes:
            vals = df_s2[(df_s2["iso_class"] == cls) & (df_s2["controller"] == cname)]["awz_rms_ms2"].values
            means.append(np.mean(vals))
            mins.append(np.mean(vals) - np.min(vals))
            maxs.append(np.max(vals) - np.mean(vals))
        pos = x + (idx_c - 2.0) * w
        ax0.bar(
            pos,
            means,
            width=w * 0.92,
            color=COLORS[cname],
            label=cname,
            edgecolor="#222222",
            linewidth=0.5,
            yerr=[mins, maxs],
            capsize=2.0,
            error_kw=dict(lw=0.8, ecolor="#222222"),
        )

    ax0.axhline(0.315, color="#2E7D32", ls=":", lw=1.0, zorder=5)
    ax0.text(-0.42, 0.34, "ISO 'Not Uncomfortable' (0.315)", fontsize=6.1, color="#1B5E20",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)
    ax0.axhline(0.80, color="#B22222", ls=":", lw=1.0, zorder=5)
    ax0.text(-0.42, 0.83, "ISO 'Fairly Uncomfortable' (0.80)", fontsize=6.1, color="#8B0000",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=6)
    ax0.set_xticks(x)
    ax0.set_xticklabels(["ISO Class B\n(90 km/h)", "ISO Class C\n(72 km/h)", "ISO Class D\n(54 km/h)"])
    ax0.set_ylabel(r"ISO 2631-1 $a_{wz}$ ($\mathrm{m/s^2}$)")
    ax0.set_title("(a) Comfort Across Roads & Payloads", loc="left", fontweight="bold")
    ax0.legend(loc="upper left", fontsize=6.5, framealpha=0.92)

    # Panel (b): Comfort vs Road Holding vs Actuator Power Pareto Trade-off (Laden Payload across Class B, C, D)
    ax1 = axes[1]
    markers_cls = {"B": "o", "C": "s", "D": "^"}
    sub_laden = df_s2[df_s2["payload"] == "laden"]

    for cls in classes:
        df_c = sub_laden[sub_laden["iso_class"] == cls]
        # Connect points subtly per road class to highlight Pareto shift
        for cname in ctrls:
            row = df_c[df_c["controller"] == cname].iloc[0]
            pwr = float(row["mean_power_W"])
            sz = 36.0 + 0.42 * pwr
            lbl = cname if cls == "C" else None
            ax1.scatter(
                row["awz_rms_ms2"],
                row["dtlr_avg_rms"],
                s=sz,
                color=COLORS[cname],
                marker=markers_cls[cls],
                edgecolors="#111111",
                linewidths=0.7,
                alpha=0.90,
                label=lbl,
                zorder=4,
            )

    # Annotate road classes & power scale
    for cls, y_txt in [("B", "Class B (○)"), ("C", "Class C (□)"), ("D", "Class D (△)")]:
        row_dc = sub_laden[(sub_laden["iso_class"] == cls) & (sub_laden["controller"] == "DC-APMPC")].iloc[0]
        ax1.annotate(
            y_txt,
            xy=(row_dc["awz_rms_ms2"], row_dc["dtlr_avg_rms"]),
            xytext=(-6, -13 if cls != "B" else 8),
            textcoords="offset points",
            fontsize=6.8,
            fontweight="bold",
            color="#003366",
        )
    ax1.text(0.97, 0.06, "Marker area $\propto$ Mean Power (W)", transform=ax1.transAxes,
             ha="right", fontsize=6.8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.9))
    ax1.set_xlabel(r"Ride Discomfort $a_{wz}$ ($\mathrm{m/s^2}$)")
    ax1.set_ylabel(r"Dynamic Tire Load Ratio $F_{\mathrm{dyn}}/F_{\mathrm{stat}}$")
    ax1.set_title("(b) Comfort–Road Holding–Power Frontier", loc="left", fontweight="bold")

    fig.tight_layout(pad=0.6)
    save_fig(fig, "fig5_multicriteria_tradeoff")


def generate_fig6(df_abl: pd.DataFrame, traces: np.lib.npyio.NpzFile) -> None:
    """Fig 6: Component Ablation Bar Chart + Real-Time ECU QP Solve Time Distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Ablation Study on ISO Class C Laden
    ax0 = axes[0]
    sub = df_abl[df_abl["scenario"] == "ISO_Class_C_Laden"].set_index("controller")
    order = [
        "DC-APMPC",
        "w/o Cov-Weighted Preview",
        "w/o Online Mass Adaptation",
        "w/o Delay Augmentation",
        "Nominal Preview-MPC",
    ]
    short_lbls = [
        "Full\nDC-APMPC",
        "w/o Cov.\nPreview",
        "w/o Mass\nAdapt.",
        "w/o Delay\nAugment.",
        "Nominal\nPrev.-MPC",
    ]
    x = np.arange(len(order))
    w = 0.26

    awz_vals = [sub.loc[k, "awz_rms_ms2"] for k in order]
    th_vals = [sub.loc[k, "pitch_acc_rms_rads2"] for k in order]
    dz_norm = [sub.loc[k, "peak_rattle_mm"] / 100.0 for k in order]  # scaled (100 mm = 1.0)

    ax0.bar(x - w, awz_vals, width=w, color="#004488", edgecolor="#111111", lw=0.5, label=r"$a_{wz}$ ($\mathrm{m/s^2}$)")
    ax0.bar(x, th_vals, width=w, color="#009E73", edgecolor="#111111", lw=0.5, label=r"$\ddot{\theta}_{\mathrm{rms}}$ ($\mathrm{rad/s^2}$)")
    ax0.bar(x + w, dz_norm, width=w, color="#E69F00", edgecolor="#111111", lw=0.5, label=r"Peak $|\Delta z|$ ($10^{-1}$ m)")
    ax0.axhline(0.80, color="#B22222", ls="--", lw=1.0, label="Rattle Limit (0.80)")

    ax0.set_xticks(x)
    ax0.set_xticklabels(short_lbls, fontsize=7.2)
    ax0.set_ylabel("Metric Magnitude (SI Units)")
    ax0.set_title("(a) Component Ablation Study", loc="left", fontweight="bold")
    ax0.legend(loc="upper left", fontsize=6.4, ncol=2, framealpha=0.92)

    # Panel (b): QP Per-Step Execution Time Distribution vs 10 ms ECU Deadline
    ax1 = axes[1]
    rt_specs = [
        ("LQR", "qp_times_lqr", COLORS["LQR"]),
        ("Nominal\nPrev.-MPC", "qp_times_nominal_preview_mpc", COLORS["Nominal Preview-MPC"]),
        ("w/o Delay\nAugment.", "qp_times_wo_delay_augmentation", COLORS["w/o Delay Augmentation"]),
        ("w/o Mass\nAdapt.", "qp_times_wo_online_mass_adaptation", COLORS["w/o Online Mass Adaptation"]),
        ("Proposed\nDC-APMPC", "qp_times_dc_apmpc", COLORS["DC-APMPC"]),
    ]
    data_rt = [np.maximum(traces[k], 0.012) for _, k, _ in rt_specs]
    pos_rt = np.arange(1, len(rt_specs) + 1)

    bp = ax1.boxplot(
        data_rt,
        positions=pos_rt,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.4),
        whiskerprops=dict(color="#333333", lw=1.0),
        capprops=dict(color="#333333", lw=1.0),
    )
    for patch, (_, _, col) in zip(bp["boxes"], rt_specs):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#111111")

    # Overlay 99th percentile diamonds
    p99s = [np.percentile(d, 99) for d in data_rt]
    ax1.scatter(pos_rt, p99s, marker="D", s=22, color="#B22222", zorder=5, label="99th Percentile")

    ax1.axhline(2.0, color="#0072B2", ls=":", lw=1.1, label="2.0 ms Target Budget")
    ax1.axhline(10.0, color="#B22222", ls="--", lw=1.2, label="10.0 ms ECU Deadline")
    ax1.set_yscale("log")
    ax1.set_ylim(0.01, 16.0)
    ax1.set_xticks(pos_rt)
    ax1.set_xticklabels([lbl for lbl, _, _ in rt_specs], fontsize=7.0)
    ax1.set_ylabel("Control Solve Time per Step (ms)")
    ax1.set_title("(b) Real-Time Execution Latency", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=6.4, framealpha=0.92)

    fig.tight_layout(pad=0.6)
    save_fig(fig, "fig6_ablation_and_runtime")


def main() -> None:
    print("Generating 6 publication-grade figures (.pdf and .png)...")
    traces = np.load(RESULTS_DIR / "plot_traces.npz")
    df_s2 = pd.read_csv(RESULTS_DIR / "scenario2_iso_roads.csv")
    df_s3 = pd.read_csv(RESULTS_DIR / "scenario3_delay_sweep.csv")
    df_abl = pd.read_csv(RESULTS_DIR / "ablation_study.csv")

    generate_fig1(traces)
    generate_fig2(traces)
    generate_fig3(traces)
    generate_fig4(df_s3, traces)
    generate_fig5(df_s2)
    generate_fig6(df_abl, traces)
    print("All 6 figures generated successfully!")


if __name__ == "__main__":
    main()

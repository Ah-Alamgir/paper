"""
Publication-Grade Multi-Panel Figure Generation Suite (Figures 1-6)
for EV Battery Cold-Plate Conjugate Thermo-Fluid Topology Optimization.

Generates all 6 multi-panel figures in both vector PDF and 300-DPI PNG formats
using exact numerical simulation outputs stored in `results/experiment_data.npz`
and `results/metrics.json`.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch


# Global IEEE Transactions Matplotlib Styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Colorblind-safe Okabe-Ito inspired engineering palette
PALETTE = {
    "Design A": "#7F7F7F",  # Slate Gray (Parallel)
    "Design B": "#D55E00",  # Vermilion (Serpentine)
    "Design C": "#0072B2",  # Ocean Blue (Uniform-TO)
    "Design D": "#CC79A7",  # Reddish Purple (Unconstrained Non-Uniform TO)
    "Design E": "#009E73",  # Bluish Green (Proposed LS-RTO)
}

MARKERS = {
    "Design A": "s",
    "Design B": "^",
    "Design C": "D",
    "Design D": "v",
    "Design E": "o",
}

SHORT_LABELS = {
    "Design A": "Design A (Parallel)",
    "Design B": "Design B (Serpentine)",
    "Design C": "Design C (Uniform-TO)",
    "Design D": "Design D (Unconstr.-TO)",
    "Design E": "Design E (Proposed LS-RTO)",
}


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    pdf_path = fig_dir / f"{stem}.pdf"
    png_path = fig_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def plot_fig1_domain_heat_mesh(data: dict, metrics: dict, fig_dir: Path) -> None:
    """
    Fig. 1: (a) EV pouch cell + cold plate boundary schematic & 4C non-uniform heat flux q''(x,y);
            (b) Spanwise/streamwise heat-flux profiles across tabs vs. core;
            (c) Grid independence verification across 64x40, 80x50, 96x60, 128x80 meshes.
    """
    fig = plt.figure(figsize=(7.25, 4.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.26, 1.0], height_ratios=[1.05, 0.95], hspace=0.48, wspace=0.44)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    X_mm = data["X"] * 1e3
    Y_mm = data["Y"] * 1e3
    q4c_kW = data["q_4C"] * 1e-3

    # Panel (a): 2D Non-Uniform 4C Heat Flux & Cold-Plate Schematic
    pcm = ax_a.pcolormesh(X_mm, Y_mm, q4c_kW, shading="auto", cmap="inferno")
    cs = ax_a.contour(X_mm, Y_mm, q4c_kW, levels=[10.0, 15.0, 22.0, 29.0], colors="white", linewidths=0.65, alpha=0.75)
    ax_a.clabel(cs, fmt="%.0f", fontsize=7, inline=True)

    # Annotate positive and negative tab footprints on top edge
    pos_rect = Rectangle((22, 96), 24, 6.5, facecolor="#D95F02", edgecolor="black", lw=0.9, clip_on=False)
    neg_rect = Rectangle((114, 96), 24, 6.5, facecolor="#7570B3", edgecolor="black", lw=0.9, clip_on=False)
    ax_a.add_patch(pos_rect)
    ax_a.add_patch(neg_rect)
    ax_a.text(34, 99.2, "Al (+) Tab", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", clip_on=False)
    ax_a.text(126, 99.2, "Cu (-) Tab", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", clip_on=False)

    # Annotate inlet and outlet ports at y in [40, 60] mm
    in_rect = Rectangle((-7.5, 40), 7.5, 20, facecolor="#56B4E9", edgecolor="black", lw=0.9, clip_on=False)
    out_rect = Rectangle((160.0, 40), 7.5, 20, facecolor="#E69F00", edgecolor="black", lw=0.9, clip_on=False)
    ax_a.add_patch(in_rect)
    ax_a.add_patch(out_rect)
    ax_a.annotate(
        "", xy=(1.5, 50), xytext=(-12, 50),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#0072B2"),
        annotation_clip=False,
    )
    ax_a.text(-9, 34, "$T_{\\mathrm{in}}=298.15\\,\\mathrm{K}$\nCoolant In", ha="center", va="top", fontsize=7, color="#004D80")
    ax_a.annotate(
        "", xy=(172, 50), xytext=(158.5, 50),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#D55E00"),
        annotation_clip=False,
    )
    ax_a.text(168, 34, "$p_{\\mathrm{out}}=0\\,\\mathrm{Pa}$\nCoolant Out", ha="center", va="top", fontsize=7, color="#993D00")

    # Slice indicator lines for Panel (b)
    ax_a.axhline(80.0, color="#66FFCC", ls="--", lw=1.0, label="$y=80\\,\\mathrm{mm}$ (Tab axis)")
    ax_a.axhline(50.0, color="#FFE066", ls="-.", lw=1.0, label="$y=50\\,\\mathrm{mm}$ (Midline)")

    cbar = fig.colorbar(pcm, ax=ax_a, orientation="horizontal", pad=0.14, fraction=0.055)
    cbar.set_label("4C Fast-Charging Heat Flux $q''(x,y)$ [$\\mathrm{kW/m^2}$]")

    ax_a.set_xlim(0, 160)
    ax_a.set_ylim(0, 100)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel("Streamwise Coordinate $x$ [mm]")
    ax_a.set_ylabel("Spanwise Coordinate $y$ [mm]")
    ax_a.set_title("(a) Pouch-Cell 4C Heat Flux & Cold-Plate Domain", pad=14)
    ax_a.legend(loc="lower center", frameon=True, facecolor="black", framealpha=0.55, labelcolor="white", fontsize=7.2)

    # Panel (b): Streamwise Heat Flux Profiles across C-rates & Spanwise Positions
    xc_mm = X_mm[:, 0]
    yc_mm = Y_mm[0, :]
    j_tab = int(np.argmin(np.abs(yc_mm - 80.0)))
    j_mid = int(np.argmin(np.abs(yc_mm - 50.0)))
    j_bot = int(np.argmin(np.abs(yc_mm - 20.0)))

    ax_b.plot(xc_mm, q4c_kW[:, j_tab], color="#D55E00", lw=1.8, label="4C, $y=80\\,\\mathrm{mm}$ (Tabs)")
    ax_b.plot(xc_mm, q4c_kW[:, j_mid], color="#0072B2", lw=1.5, ls="-.", label="4C, $y=50\\,\\mathrm{mm}$ (Core)")
    ax_b.plot(xc_mm, q4c_kW[:, j_bot], color="#009E73", lw=1.4, ls=":", label="4C, $y=20\\,\\mathrm{mm}$ (Bottom)")
    ax_b.axhline(float(np.mean(q4c_kW)), color="#333333", ls="--", lw=1.0, label=f"4C Spatial Mean ({np.mean(q4c_kW):.1f} $\\mathrm{{kW/m^2}}$)")
    ax_b.set_xlabel("Streamwise Coordinate $x$ [mm]")
    ax_b.set_ylabel("Heat Flux $q''$ [$\\mathrm{kW/m^2}$]")
    ax_b.set_title("(b) Localized Tab Current-Crowding Profiles")
    ax_b.grid(True, ls=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=6.8, framealpha=0.9)
    ax_b.set_xlim(0, 160)
    ax_b.set_ylim(4, 38)

    # Panel (c): Grid Convergence Study (64x40, 80x50, 96x60, 128x80)
    grid_res = metrics["grid_independence"]
    labels_g = [g["grid"] for g in grid_res]
    cells_k = [g["nc"] / 1e3 for g in grid_res]
    tmax_g = [g["T_max_K"] for g in grid_res]
    dp_g = [g["Delta_P_Pa"] for g in grid_res]

    ax_c2 = ax_c.twinx()
    l1 = ax_c.plot(cells_k, tmax_g, "o-", color="#009E73", lw=1.7, ms=5, label="$T_{\\max}$ [K]")
    l2 = ax_c2.plot(cells_k, dp_g, "s--", color="#0072B2", lw=1.6, ms=5, label="$\\Delta P$ [Pa]")

    for xk, lbl in zip(cells_k, labels_g):
        ax_c.annotate(lbl, (xk, tmax_g[cells_k.index(xk)]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.8)

    ax_c.set_xlabel("Control Volumes $N_x \\times N_y$ [$\\times 10^3$]")
    ax_c.set_ylabel("Peak Plate Temp. $T_{\\max}$ [K]", color="#009E73")
    ax_c2.set_ylabel("Pressure Drop $\\Delta P$ [Pa]", color="#0072B2")
    ax_c.set_ylim(min(tmax_g) - 0.6, max(tmax_g) + 0.9)
    ax_c2.set_ylim(min(dp_g) * 0.92, max(dp_g) * 1.08)
    ax_c.set_title("(c) Mesh Independence Verification")
    ax_c.grid(True, ls=":", alpha=0.5)
    lines = l1 + l2
    ax_c.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.2)

    save_fig(fig, fig_dir, "fig1_heat_flux_and_mesh")


def plot_fig2_topologies_velocity_pressure(data: dict, metrics: dict, fig_dir: Path) -> None:
    """
    Fig. 2: 5 x 3 Multi-Panel Comparison across Designs A-E at 4C, Re = 600:
      Col 1: Physical Material Topology gamma_bar(x,y)
      Col 2: Velocity Magnitude |u|(x,y) [m/s] + Streamlines
      Col 3: Gauge Pressure Field p(x,y) [Pa]
    """
    designs = ["Design A", "Design B", "Design C", "Design D", "Design E"]
    fig, axes = plt.subplots(5, 3, figsize=(7.16, 8.2), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.22, wspace=0.12)

    X_mm = data["X"] * 1e3
    Y_mm = data["Y"] * 1e3
    xc_mm = X_mm[:, 0]
    yc_mm = Y_mm[0, :]

    vmax_vel = max(float(np.percentile(data[f"{d}_speed"], 99.5)) for d in designs)
    vmax_p = max(float(np.percentile(data[f"{d}_p"], 99.0)) for d in ["Design A", "Design C", "Design D", "Design E"])

    m_topo = m_vel = m_pres = None

    for row, d in enumerate(designs):
        gb = data[f"{d}_gamma"]
        uc = data[f"{d}_uc"]
        vc = data[f"{d}_vc"]
        spd = data[f"{d}_speed"]
        pres = data[f"{d}_p"]
        md = metrics["nominal_4C_Re600"][d]

        # Col 0: Topology (0 = Aluminum Solid Fin, 1 = Liquid Coolant Channel)
        ax0 = axes[row, 0]
        m_topo = ax0.pcolormesh(X_mm, Y_mm, gb, shading="auto", cmap="Blues", vmin=0.0, vmax=1.0)
        ax0.contour(X_mm, Y_mm, gb, levels=[0.5], colors="#111111", linewidths=0.6)
        ax0.set_ylabel(f"{SHORT_LABELS[d].split(' (')[0]}\n({SHORT_LABELS[d].split(' (')[1][:-1]})\n$y$ [mm]", fontsize=7.5)
        ax0.text(
            4, 89, f"$V_f={md['Vf']:.2f},\\; M_{{\\mathrm{{nd}}}}={md['M_nd_pct']:.1f}\\%$",
            fontsize=6.6, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, lw=0.4),
        )

        # Col 1: Velocity Magnitude + Streamlines
        ax1 = axes[row, 1]
        masked_spd = np.ma.masked_where(gb < 0.25, spd)
        m_vel = ax1.pcolormesh(X_mm, Y_mm, spd, shading="auto", cmap="viridis", vmin=0.0, vmax=vmax_vel)
        # Streamplot requires (ny, nx) arrays on 1D x, y
        try:
            ax1.streamplot(
                xc_mm, yc_mm,
                (uc * (gb > 0.35)).T, (vc * (gb > 0.35)).T,
                color="white", linewidth=0.55, density=0.85, arrowsize=0.65,
            )
        except Exception:
            pass
        ax1.text(
            4, 89, f"$u_{{\\max}}={np.max(spd):.2f}\\,\\mathrm{{m/s}}$",
            fontsize=6.6, color="black",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, lw=0.4),
        )

        # Col 2: Gauge Pressure Contours (individual upper bound note for Serpentine)
        ax2 = axes[row, 2]
        if d == "Design B":
            # Normalize display with clear annotation because Serpentine pressure is ~6-8x higher
            m_b = ax2.pcolormesh(X_mm, Y_mm, pres / 6.0, shading="auto", cmap="plasma", vmin=0.0, vmax=vmax_p)
            note_p = f"$\\Delta P={md['Delta_P_Pa']:.0f}\\,\\mathrm{{Pa}}$ ($6\\times$ scale)"
        else:
            m_pres = ax2.pcolormesh(X_mm, Y_mm, pres, shading="auto", cmap="plasma", vmin=0.0, vmax=vmax_p)
            note_p = f"$\\Delta P={md['Delta_P_Pa']:.0f}\\,\\mathrm{{Pa}}$"
        ax2.contour(X_mm, Y_mm, gb, levels=[0.5], colors="white", linewidths=0.45, alpha=0.55)
        ax2.text(
            4, 89, note_p,
            fontsize=6.6, color="black",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.85, lw=0.4),
        )

        for c_idx in range(3):
            axes[row, c_idx].set_aspect("equal")
            axes[row, c_idx].set_xlim(0, 160)
            axes[row, c_idx].set_ylim(0, 100)

    axes[0, 0].set_title("(a) Topology $\\bar{\\gamma}(x,y)$", fontsize=8.4)
    axes[0, 1].set_title("(b) Speed $|\\mathbf{u}|$ & Streamlines", fontsize=8.4)
    axes[0, 2].set_title("(c) Pressure $p(x,y)$", fontsize=8.4)

    for c_idx in range(3):
        axes[4, c_idx].set_xlabel("$x$ [mm]")

    cbar0 = fig.colorbar(m_topo, ax=axes[:, 0], orientation="horizontal", pad=0.06, fraction=0.025)
    cbar0.set_label("Fluid Density $\\bar{\\gamma}$ (0: Al, 1: Coolant)", fontsize=7.8)
    cbar1 = fig.colorbar(m_vel, ax=axes[:, 1], orientation="horizontal", pad=0.06, fraction=0.025)
    cbar1.set_label("Velocity $|\\mathbf{u}|$ [m/s]", fontsize=7.8)
    cbar2 = fig.colorbar(m_pres, ax=axes[:, 2], orientation="horizontal", pad=0.06, fraction=0.025)
    cbar2.set_label("Pressure $p$ [Pa]", fontsize=7.8)

    save_fig(fig, fig_dir, "fig2_topologies_flow_pressure")


def plot_fig3_temperature_fields(data: dict, metrics: dict, fig_dir: Path) -> None:
    """
    Fig. 3: 2D Cold-Plate Baseplate Temperature Distributions T_b(x,y) across Designs A-E
            under 4C Fast Charging (Re = 600) + Spanwise Tab-Axis Temperature Profile (y = 80 mm).
    """
    designs = ["Design A", "Design B", "Design C", "Design D", "Design E"]
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.55))
    plt.subplots_adjust(hspace=0.38, wspace=0.33, bottom=0.18)
    ax_list = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    ax_prof = axes[1, 2]

    X_mm = data["X"] * 1e3
    Y_mm = data["Y"] * 1e3
    xc_mm = X_mm[:, 0]
    yc_mm = Y_mm[0, :]
    j_tab = int(np.argmin(np.abs(yc_mm - 80.0)))

    tmin_all = min(float(np.min(data[f"{d}_Tb"])) for d in designs)
    tmax_all = max(float(np.max(data[f"{d}_Tb"])) for d in designs)

    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    pcm = None
    for idx, d in enumerate(designs):
        ax = ax_list[idx]
        Tb = data[f"{d}_Tb"]
        gb = data[f"{d}_gamma"]
        md = metrics["nominal_4C_Re600"][d]

        pcm = ax.pcolormesh(X_mm, Y_mm, Tb, shading="auto", cmap="turbo", vmin=tmin_all, vmax=tmax_all)
        ax.contour(X_mm, Y_mm, gb, levels=[0.5], colors="white", linewidths=0.45, alpha=0.55)

        # Mark positive and negative tab centers
        ax.plot([34, 126], [80, 80], "w+", ms=5.5, mew=1.1)
        ax.set_title(f"{panel_tags[idx]} {SHORT_LABELS[d]}", fontsize=8.0)
        ax.text(
            4, 8,
            f"$T_{{\\max}}={md['T_max_K']:.2f}\\,\\mathrm{{K}}$\n$\\Delta T_{{\\max}}={md['Delta_T_max_K']:.2f}\\,\\mathrm{{K}}$",
            fontsize=6.5, color="black",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.85, lw=0.4),
        )
        ax.set_aspect("equal")
        ax.set_xlim(0, 160)
        ax.set_ylim(0, 100)
        if idx in (3, 4):
            ax.set_xlabel("$x$ [mm]")
        if idx in (0, 3):
            ax.set_ylabel("$y$ [mm]")

        # Add curve to Panel (f) tab-axis profile
        lw = 2.0 if d == "Design E" else 1.25
        ls = "-" if d in ("Design E", "Design A") else "--"
        ax_prof.plot(xc_mm, Tb[:, j_tab], color=PALETTE[d], lw=lw, ls=ls, label=d)

    ax_prof.axvline(34, color="#555555", ls=":", lw=0.8)
    ax_prof.axvline(126, color="#555555", ls=":", lw=0.8)
    ax_prof.text(34, tmax_all - 0.4, "Al+", ha="center", va="top", fontsize=6.5, color="#333333")
    ax_prof.text(126, tmax_all - 0.4, "Cu-", ha="center", va="top", fontsize=6.5, color="#333333")
    ax_prof.set_title("(f) Tab-Axis ($y=80\\,\\mathrm{mm}$)", fontsize=8.0)
    ax_prof.set_xlabel("$x$ [mm]")
    ax_prof.set_ylabel("$T_b$ [K]")
    ax_prof.set_xlim(0, 160)
    ax_prof.grid(True, ls=":", alpha=0.5)
    ax_prof.legend(loc="upper right", fontsize=6.2, framealpha=0.88)

    cax = fig.add_axes([0.14, 0.055, 0.50, 0.025])
    cbar = fig.colorbar(pcm, cax=cax, orientation="horizontal")
    cbar.set_label("Battery-Interface Temperature $T_b(x,y)$ [K] (4C, $\\mathrm{Re}=600$)", fontsize=7.8)

    save_fig(fig, fig_dir, "fig3_temperature_fields")


def plot_fig4_parametric_sweeps(metrics: dict, fig_dir: Path) -> None:
    """
    Fig. 4: Parametric Sweeps across Inlet Reynolds Numbers (Re = 200-1000 at 4C)
            and Fast-Charging Rates (2C, 3C, 4C at Re = 600):
            (a) Peak Temperature T_max vs. Re;
            (b) Temperature Non-Uniformity Delta T_max vs. Re;
            (c) Performance Evaluation Criterion PEC vs. Re;
            (d) Multi-C-Rate Thermal Uniformity Delta T_max (2C, 3C, 4C).
    """
    designs = ["Design A", "Design B", "Design C", "Design D", "Design E"]
    re_list = [int(r) for r in metrics["re_sweep"]["Re_values"]]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9))
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for d in designs:
        lw = 2.0 if d == "Design E" else 1.35
        tmax_v = [metrics["re_sweep"]["results"][str(r)][d]["T_max_K"] for r in re_list]
        dtmax_v = [metrics["re_sweep"]["results"][str(r)][d]["Delta_T_max_K"] for r in re_list]
        pec_v = [metrics["re_sweep"]["results"][str(r)][d]["PEC"] for r in re_list]

        ax_a.plot(re_list, tmax_v, marker=MARKERS[d], color=PALETTE[d], lw=lw, ms=4.8, label=SHORT_LABELS[d])
        ax_b.plot(re_list, dtmax_v, marker=MARKERS[d], color=PALETTE[d], lw=lw, ms=4.8, label=SHORT_LABELS[d])
        ax_c.plot(re_list, pec_v, marker=MARKERS[d], color=PALETTE[d], lw=lw, ms=4.8, label=SHORT_LABELS[d])

    # Safety thresholds
    ax_a.axhline(313.15, color="#B22222", ls="--", lw=0.9, label="$40^\\circ\\mathrm{C}$ Limit (313.15 K)")
    ax_b.axhline(5.0, color="#B22222", ls="--", lw=0.9, label="Pack $\\Delta T_{\\max}=5\\,\\mathrm{K}$ Spec.")
    ax_c.axhline(1.0, color="#555555", ls=":", lw=0.9)

    ax_a.set_xlabel("Inlet Reynolds Number $\\mathrm{Re}$ [-]")
    ax_a.set_ylabel("Peak Temperature $T_{\\max}$ [K]")
    ax_a.set_title("(a) Peak Cell-Plate Temp. vs. $\\mathrm{Re}$ (4C)")
    ax_a.grid(True, ls=":", alpha=0.5)

    ax_b.set_xlabel("Inlet Reynolds Number $\\mathrm{Re}$ [-]")
    ax_b.set_ylabel("Max. Temp. Spread $\\Delta T_{\\max}$ [K]")
    ax_b.set_title("(b) Thermal Uniformity vs. $\\mathrm{Re}$ (4C)")
    ax_b.grid(True, ls=":", alpha=0.5)

    ax_c.set_xlabel("Inlet Reynolds Number $\\mathrm{Re}$ [-]")
    ax_c.set_ylabel("Thermo-Hydraulic $\\mathrm{PEC}$ [-]")
    ax_c.set_title("(c) Overall $\\mathrm{PEC}$ vs. $\\mathrm{Re}$ (4C)")
    ax_c.grid(True, ls=":", alpha=0.5)

    # Panel (d): Grouped bar chart across C-rates (2C, 3C, 4C) at Re = 600
    crates = ["2.0", "3.0", "4.0"]
    x_pos = np.arange(len(crates))
    width = 0.15
    for idx, d in enumerate(designs):
        vals = [metrics["crate_sweep"]["results"][cr][d]["Delta_T_max_K"] for cr in crates]
        ax_d.bar(
            x_pos + (idx - 2) * width, vals, width=width,
            color=PALETTE[d], edgecolor="black", linewidth=0.5, label=SHORT_LABELS[d],
        )
    ax_d.axhline(5.0, color="#B22222", ls="--", lw=0.9)
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(["2C ($48\\,\\mathrm{W}$)", "3C ($103\\,\\mathrm{W}$)", "4C ($178\\,\\mathrm{W}$)"])
    ax_d.set_xlabel("Fast-Charging Rate $C_r$")
    ax_d.set_ylabel("Max. Temp. Spread $\\Delta T_{\\max}$ [K]")
    ax_d.set_title("(d) Spread vs. C-Rate ($\\mathrm{Re}=600$)")
    ax_d.grid(True, axis="y", ls=":", alpha=0.5)

    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=7.5)

    save_fig(fig, fig_dir, "fig4_re_and_crate_sweeps")


def plot_fig5_pareto_and_convergence(metrics: dict, fig_dir: Path) -> None:
    """
    Fig. 5: (a) Multi-Objective Pareto Front (Thermal Uniformity sigma_T & Peak T_max vs. Pressure Drop Delta P)
                comparing LS-RTO Pareto curve against baseline designs;
            (b) Optimization Convergence History of LS-RTO across beta-continuation stages (J, M_nd, Theta_p).
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.95))
    plt.subplots_adjust(wspace=0.33)

    pareto = metrics["pareto_front"]
    dp_p = [pt["Delta_P_Pa"] for pt in pareto]
    sigt_p = [pt["sigma_T_K"] for pt in pareto]
    wp_p = [pt["w_dp"] for pt in pareto]

    # Sort by Delta_P for clean Pareto curve
    order = np.argsort(dp_p)
    dp_sorted = [dp_p[i] for i in order]
    sig_sorted = [sigt_p[i] for i in order]

    ax_a.plot(dp_sorted, sig_sorted, "o-", color="#009E73", lw=1.8, ms=5.5, label="Proposed LS-RTO Pareto Front")
    for pt in pareto:
        ax_a.annotate(
            f"$w_P={pt['w_dp']:.2f}$",
            (pt["Delta_P_Pa"], pt["sigma_T_K"]),
            textcoords="offset points", xytext=(4, 4), fontsize=6.5, color="#00664B",
        )

    # Overlay baselines (Design A, C, D; note Design B in annotation if off-scale in Delta P)
    nom = metrics["nominal_4C_Re600"]
    for d in ["Design A", "Design C", "Design D", "Design E"]:
        ax_a.scatter(
            nom[d]["Delta_P_Pa"], nom[d]["sigma_T_K"],
            marker=MARKERS[d], s=58, color=PALETTE[d], edgecolors="black", linewidths=0.7, zorder=5,
            label=SHORT_LABELS[d],
        )
    # Indicate Serpentine (Design B) direction arrow if Delta P is much larger
    b_dp, b_sig = nom["Design B"]["Delta_P_Pa"], nom["Design B"]["sigma_T_K"]
    ax_a.annotate(
        f"Design B (Serpentine)\n$\\Delta P={b_dp:.0f}\\,\\mathrm{{Pa}},\\;\\sigma_T={b_sig:.2f}\\,\\mathrm{{K}}$",
        xy=(max(dp_sorted) * 1.02, b_sig),
        xytext=(max(dp_sorted) * 0.52, b_sig + 0.65),
        arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["Design B"]),
        fontsize=6.7, color=PALETTE["Design B"],
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF8F4", edgecolor=PALETTE["Design B"], lw=0.6),
    )

    ax_a.set_xlabel("Hydraulic Pressure Drop $\\Delta P$ [Pa]")
    ax_a.set_ylabel("Temperature Std. Dev. $\\sigma_T$ [K]")
    ax_a.set_title("(a) Thermo-Hydraulic Pareto Trade-Off Front")
    ax_a.grid(True, ls=":", alpha=0.5)
    ax_a.legend(loc="upper right", fontsize=6.5, framealpha=0.9)

    # Panel (b): LS-RTO Convergence History + Grayness M_nd + beta stages
    hist = metrics["ls_rto_history"]
    iters = [h["iter"] for h in hist]
    j_vals = [h["J_agg"] for h in hist]
    mnd_vals = [h["M_nd_pct"] for h in hist]
    betas = [h["beta"] for h in hist]

    ax_b2 = ax_b.twinx()
    l1 = ax_b.plot(iters, j_vals, "-", color="#0072B2", lw=1.7, label="Robust Objective $\\mathcal{J}_{\\mathrm{rob}}$")
    l2 = ax_b2.plot(iters, mnd_vals, "--", color="#D55E00", lw=1.5, label="Grayness $M_{\\mathrm{nd}}$ [%]")

    # Mark beta continuation jumps
    prev_b = betas[0]
    for it_v, b_v in zip(iters, betas):
        if b_v != prev_b:
            ax_b.axvline(it_v, color="#888888", ls=":", lw=0.8)
            ax_b.text(it_v + 0.8, max(j_vals) * 0.96, f"$\\beta={int(b_v)}$", fontsize=6.3, rotation=90, va="top", color="#444444")
            prev_b = b_v

    ax_b.set_xlabel("Optimization Iteration $k$")
    ax_b.set_ylabel("Robust Objective $\\mathcal{J}_{\\mathrm{rob}}$ [-]", color="#0072B2")
    ax_b2.set_ylabel("Gray-Scale Indicator $M_{\\mathrm{nd}}$ [%]", color="#D55E00")
    ax_b.set_title("(b) LS-RTO $\\beta$-Continuation Convergence")
    ax_b.grid(True, ls=":", alpha=0.45)
    lines = l1 + l2
    ax_b.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.0)

    save_fig(fig, fig_dir, "fig5_pareto_and_convergence")


def plot_fig6_manufacturing_robustness(data: dict, metrics: dict, fig_dir: Path) -> None:
    """
    Fig. 6: Manufacturing Tolerance Robustness Analysis (Signed-Distance Wall Offset delta_m in [-0.50, +0.50] mm):
            (a) Peak Temperature T_max & Spread Delta T_max vs. Etching/Machining Error delta_m;
            (b) Pressure Drop Delta P vs. Etching/Machining Error delta_m;
            (c)-(d) Visual comparison of Eroded (-0.35 mm) topologies/flows for Unconstrained TO vs. LS-RTO.
    """
    fig = plt.figure(figsize=(7.16, 4.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 0.92], hspace=0.44, wspace=0.30)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    mfg = metrics["manufacturing_robustness"]
    deltas = mfg["delta_mm_values"]

    for d, lbl in [("Design D", "Design D (Unconstr.-TO)"), ("Design E", "Design E (Proposed LS-RTO)")]:
        dtmax_curve = [mfg["results"][d][f"{dm:+.2f}"]["Delta_T_max_K"] for dm in deltas]
        dp_curve = [mfg["results"][d][f"{dm:+.2f}"]["Delta_P_Pa"] for dm in deltas]
        lw = 2.0 if d == "Design E" else 1.5
        ax_a.plot(deltas, dtmax_curve, marker=MARKERS[d], color=PALETTE[d], lw=lw, ms=5, label=lbl)
        ax_b.plot(deltas, dp_curve, marker=MARKERS[d], color=PALETTE[d], lw=lw, ms=5, label=lbl)

    ax_a.axvline(0.0, color="#666666", ls=":", lw=0.9)
    ax_a.axvspan(-0.35, 0.35, color="#009E73", alpha=0.09, label="$\\pm 0.35\\,\\mathrm{mm}$ Tolerance Band")
    ax_a.set_xlabel("Wall Dimensional Offset $\\delta_m$ [mm]")
    ax_a.set_ylabel("Max. Temp. Spread $\\Delta T_{\\max}$ [K]")
    ax_a.set_title("(a) Thermal Sensitivity to Etching/CNC Error")
    ax_a.grid(True, ls=":", alpha=0.5)
    ax_a.legend(loc="upper right", fontsize=6.7)

    ax_b.axvline(0.0, color="#666666", ls=":", lw=0.9)
    ax_b.axvspan(-0.35, 0.35, color="#009E73", alpha=0.09)
    ax_b.set_xlabel("Wall Dimensional Offset $\\delta_m$ [mm]")
    ax_b.set_ylabel("Pressure Drop $\\Delta P$ [Pa]")
    ax_b.set_title("(b) Hydraulic Sensitivity to Etching/CNC Error")
    ax_b.grid(True, ls=":", alpha=0.5)

    # Bottom panels: Eroded (-0.35 mm under-etched) temperature + channel wall overlay
    X_mm = data["X"] * 1e3
    Y_mm = data["Y"] * 1e3
    Tb_D_er = data["Design D_eroded_Tb"]
    gb_D_er = data["Design D_eroded_gamma"]
    Tb_E_er = data["Design E_eroded_Tb"]
    gb_E_er = data["Design E_eroded_gamma"]

    vmin_e = min(float(np.min(Tb_D_er)), float(np.min(Tb_E_er)))
    vmax_e = max(float(np.max(Tb_D_er)), float(np.max(Tb_E_er)))

    p1 = ax_c.pcolormesh(X_mm, Y_mm, Tb_D_er, shading="auto", cmap="turbo", vmin=vmin_e, vmax=vmax_e)
    ax_c.contour(X_mm, Y_mm, gb_D_er, levels=[0.5], colors="white", linewidths=0.55)
    m_de = mfg["results"]["Design D"]["-0.35"]
    ax_c.set_title(f"(c) Eroded Design D ($\\delta_m=-0.35\\,\\mathrm{{mm}}$)", fontsize=8.5)
    ax_c.text(
        4, 8, f"$T_{{\\max}}={m_de['T_max_K']:.2f}\\,\\mathrm{{K}},\\;\\Delta T_{{\\max}}={m_de['Delta_T_max_K']:.2f}\\,\\mathrm{{K}}$",
        fontsize=6.6, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.85, lw=0.4),
    )
    ax_c.set_aspect("equal")
    ax_c.set_xlabel("$x$ [mm]")
    ax_c.set_ylabel("$y$ [mm]")

    p2 = ax_d.pcolormesh(X_mm, Y_mm, Tb_E_er, shading="auto", cmap="turbo", vmin=vmin_e, vmax=vmax_e)
    ax_d.contour(X_mm, Y_mm, gb_E_er, levels=[0.5], colors="white", linewidths=0.55)
    m_ee = mfg["results"]["Design E"]["-0.35"]
    ax_d.set_title(f"(d) Eroded Proposed LS-RTO ($\\delta_m=-0.35\\,\\mathrm{{mm}}$)", fontsize=8.5)
    ax_d.text(
        4, 8, f"$T_{{\\max}}={m_ee['T_max_K']:.2f}\\,\\mathrm{{K}},\\;\\Delta T_{{\\max}}={m_ee['Delta_T_max_K']:.2f}\\,\\mathrm{{K}}$",
        fontsize=6.6, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.85, lw=0.4),
    )
    ax_d.set_aspect("equal")
    ax_d.set_xlabel("$x$ [mm]")
    ax_d.set_ylabel("$y$ [mm]")

    cbar = fig.colorbar(p2, ax=[ax_c, ax_d], orientation="vertical", fraction=0.028, pad=0.03)
    cbar.set_label("$T_b$ [K]", fontsize=8)

    save_fig(fig, fig_dir, "fig6_manufacturing_robustness")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(res_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    data = dict(np.load(res_dir / "experiment_data.npz"))

    plot_fig1_domain_heat_mesh(data, metrics, fig_dir)
    plot_fig2_topologies_velocity_pressure(data, metrics, fig_dir)
    plot_fig3_temperature_fields(data, metrics, fig_dir)
    plot_fig4_parametric_sweeps(metrics, fig_dir)
    plot_fig5_pareto_and_convergence(metrics, fig_dir)
    plot_fig6_manufacturing_robustness(data, metrics, fig_dir)
    print("All 6 publication-grade multi-panel figures generated successfully.")


if __name__ == "__main__":
    main()

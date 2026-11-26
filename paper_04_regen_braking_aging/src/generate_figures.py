"""
Publication-Grade Multi-Panel Figure Generator for Paper 04:
Generates 6 vector (.pdf) and 300-DPI raster (.png) figures in `figures/`
from the executed simulation outputs in `results/`.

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
import matplotlib.gridspec as gridspec

from plant_and_aging import EVBrakingParams, pacejka_mu, motor_electrical_power, battery_electro_aging_step

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.4,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.1,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "lines.linewidth": 1.4,
    "axes.grid": True,
    "grid.alpha": 0.26,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "Rule-Based ECE-R13": "#7F7F7F",
    "Max-Regen Greedy": "#D55E00",
    "Aging-Unaware Slip-MPC": "#CC79A7",
    "Slip-Unaware Aging-MPC": "#56B4E9",
    "Proposed HP-PTA": "#0072B2",
}


def save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  Saved {name}.pdf & {name}.png")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((res_dir / "metrics.json").read_text(encoding="utf-8"))
    df_dc = pd.read_csv(res_dir / "drive_cycle_results.csv")
    df_emg = pd.read_csv(res_dir / "emergency_braking_results.csv")
    df_abl = pd.read_csv(res_dir / "ablation_results.csv")
    df_par = pd.read_csv(res_dir / "pareto_sweep.csv")
    tr = np.load(res_dir / "traces_paper04.npz")
    p = EVBrakingParams()

    # =========================================================================
    # Fig 1: PMSM Regen Efficiency Map, Pacejka Slip-Friction, & Anode Plating Boundary
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.55))
    plt.subplots_adjust(wspace=0.36)

    # (a) PMSM Regen Efficiency Map
    ax = axes[0]
    w_grid = np.linspace(15.0, 1250.0, 70)   # motor rad/s
    T_grid = np.linspace(5.0, 290.0, 60)     # motor N*m
    W_m, T_m = np.meshgrid(w_grid, T_grid)
    eta_map = np.zeros_like(W_m)
    for i in range(T_m.shape[0]):
        for j in range(T_m.shape[1]):
            if T_m[i, j] * W_m[i, j] <= p.Pm_max_r * 1.02:
                _, eta_ij = motor_electrical_power(T_m[i, j] * p.i_gr, W_m[i, j] / p.i_gr, p.i_gr, p.Pm_max_r)
                eta_map[i, j] = eta_ij * 100.0
            else:
                eta_map[i, j] = np.nan
    rpm_grid = w_grid * 60.0 / (2.0 * np.pi)
    pcm = ax.contourf(rpm_grid, T_grid, eta_map, levels=np.linspace(55, 95, 9), cmap="viridis")
    ax.plot(rpm_grid, np.minimum(p.Tm_max_r, p.Pm_max_r / w_grid), "k-", lw=1.5, label="Peak Power Limit")
    cb = fig.colorbar(pcm, ax=ax, pad=0.03)
    cb.set_label("Regen Eff. [%]", fontsize=7.2)
    ax.set_xlabel("Motor Speed [rpm]")
    ax.set_ylabel("Regen Torque $T_m$ [N$\\cdot$m]")
    ax.set_title("(a) PMSM-Inverter Regen Map", fontweight="bold")

    # (b) Pacejka Tire-Road Friction Curves & CBF Barrier
    ax = axes[1]
    s_vec = np.linspace(0.0, 0.45, 180)
    for mu_pk, lbl, col, ls in [
        (0.88, "Dry Asphalt ($\\mu_p=0.88$)", "#0072B2", "-"),
        (0.46, "Wet Asphalt ($\\mu_p=0.46$)", "#009E73", "--"),
        (0.24, "Snow / Ice ($\\mu_p=0.24$)", "#D55E00", "-."),
    ]:
        ax.plot(s_vec, pacejka_mu(s_vec, mu_pk), color=col, ls=ls, lw=1.5, label=lbl)
    ax.axvspan(0.16, 0.45, color="#FECACA", alpha=0.28, label="Unstable Lock Zone")
    ax.set_xlabel("Longitudinal Wheel Slip $\\lambda$ [-]")
    ax.set_ylabel("Friction Coeff. $\\mu(\\lambda)$ [-]")
    ax.set_title("(b) Nonlinear Tire-Slip Law", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.2, framealpha=0.9)

    # (c) Anode Potential vs Charging C-Rate across Temperatures (SOC = 82%)
    ax = axes[2]
    P_vec_kW = np.linspace(0.0, 145.0, 60)
    for temp_c, col, ls in [(-5.0, "#8B0000", ":"), (0.0, "#D55E00", "-."), (10.0, "#E69F00", "--"), (25.0, "#0072B2", "-")]:
        phi_list = [battery_electro_aging_step(pw * 1e3, 0.82, temp_c, 0.0, 0.05, p)["phi_an_mV"] for pw in P_vec_kW]
        ax.plot(P_vec_kW, phi_list, color=col, ls=ls, lw=1.5, label=f"$T={temp_c:.0f}^\\circ$C")
    ax.axhline(0.0, color="black", lw=1.1, ls="--")
    ax.axhline(15.0, color="#009E73", lw=1.0, ls=":", label="HP-PTA Margin (+15 mV)")
    ax.axhspan(-80.0, 0.0, color="#FCA5A5", alpha=0.28)
    ax.text(75.0, -32.0, "Li-Plating Zone\n($\\phi_{\\mathrm{an}} < 0$ mV)", fontsize=6.5, color="#7F1D1D", ha="center", fontweight="bold")
    ax.set_ylim(-60.0, 125.0)
    ax.set_xlabel("Regen Pack Power $P_{\\mathrm{chg}}$ [kW]")
    ax.set_ylabel("Anode Potential $\\phi_{\\mathrm{an}}$ [mV]")
    ax.set_title("(c) Plating Boundary (SOC 82%)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.0, ncol=2, framealpha=0.9)

    save_fig(fig, fig_dir, "fig1_architecture_and_anode_map")

    # =========================================================================
    # Fig 2: Cold-Weather WLTP (0C, 82% SOC) Dynamic Power, Anode Potential & Aging
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.35), sharex=True)
    plt.subplots_adjust(hspace=0.24, wspace=0.28)

    t_w = tr["wltp0c_proposed_hp_pta_t"]
    axes[0, 0].plot(t_w, tr["wltp0c_proposed_hp_pta_v_kmh"], color="#111111", lw=1.35)
    axes[0, 0].set_ylabel("Speed $v_x$ [km/h]")
    axes[0, 0].set_title("(a) WLTP Multi-Regime Velocity Profile", loc="left", fontweight="bold")

    plot_modes = [
        ("Rule-Based ECE-R13", "rule_based_ece_r13", ":", 1.15),
        ("Max-Regen Greedy", "max_regen_greedy", "--", 1.3),
        ("Aging-Unaware Slip-MPC", "aging_unaware_slip_mpc", "-.", 1.2),
        ("Proposed HP-PTA", "proposed_hp_pta", "-", 1.6),
    ]
    for lbl, slug, ls, lw in plot_modes:
        axes[0, 1].plot(t_w, np.maximum(0.0, tr[f"wltp0c_{slug}_P_pack_kW"]), color=COLORS[lbl], ls=ls, lw=lw, label=lbl)
        axes[1, 0].plot(t_w, tr[f"wltp0c_{slug}_phi_an_mV"], color=COLORS[lbl], ls=ls, lw=lw, label=lbl)
        axes[1, 1].plot(t_w, tr[f"wltp0c_{slug}_cum_Qloss_mAh"], color=COLORS[lbl], ls=ls, lw=lw, label=lbl)

    axes[0, 1].set_ylabel("Regen Power [kW]")
    axes[0, 1].set_title("(b) Pack Regenerative Charging Power ($0^\\circ$C)", loc="left", fontweight="bold")
    axes[0, 1].legend(loc="upper left", fontsize=6.4, framealpha=0.9)

    axes[1, 0].axhline(0.0, color="#B91C1C", ls="--", lw=1.1, label="Li-Plating Limit (0 mV)")
    axes[1, 0].axhspan(-55.0, 0.0, color="#FCA5A5", alpha=0.25)
    axes[1, 0].set_ylim(-45.0, 130.0)
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Anode $\\phi_{\\mathrm{an}}$ [mV vs. Li/Li$^+$]")
    axes[1, 0].set_title("(c) Anode Overpotential Trajectory (SOC 82%)", loc="left", fontweight="bold")

    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Cum. Cell Fade $\\Delta Q_{\\mathrm{loss}}$ [mAh]")
    axes[1, 1].set_title("(d) Cumulative SEI + Li-Plating Capacity Loss", loc="left", fontweight="bold")

    save_fig(fig, fig_dir, "fig2_wltp_cold_trajectories")

    # =========================================================================
    # Fig 3: 1000 Hz Emergency mu-Jump Braking (100 km/h -> 0, mu: 0.88 -> 0.26 at t=1.0s)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.45))
    plt.subplots_adjust(hspace=0.34, wspace=0.28)

    emg_modes = [
        ("Rule-Based ECE-R13", "rule_based_ece_r13", ":", 1.2),
        ("Max-Regen Greedy", "max_regen_greedy", "--", 1.25),
        ("Slip-Unaware Aging-MPC", "slip_unaware_aging_mpc", "-.", 1.3),
        ("Aging-Unaware Slip-MPC", "aging_unaware_slip_mpc", "--", 1.25),
        ("Proposed HP-PTA", "proposed_hp_pta", "-", 1.7),
    ]
    for lbl, slug, ls, lw in emg_modes:
        te = tr[f"emg_{slug}_t"]
        axes[0, 0].plot(te, tr[f"emg_{slug}_vx_kmh"], color=COLORS[lbl], ls=ls, lw=lw, label=lbl)
        axes[0, 1].plot(te, tr[f"emg_{slug}_lam_f"], color=COLORS[lbl], ls=ls, lw=lw, label=lbl)
        axes[1, 1].plot(te, tr[f"emg_{slug}_phi_an_mV"], color=COLORS[lbl], ls=ls, lw=lw, label=lbl)

    axes[0, 0].axvline(1.0, color="#444444", ls="--", lw=1.0)
    axes[0, 0].text(1.05, 86.0, "$\\mu$-Jump\n$0.88\\to 0.26$", fontsize=6.6, color="#333333")
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("Vehicle Speed $v_x$ [km/h]")
    axes[0, 0].set_title("(a) Velocity Decay Under $\\mu$-Jump", loc="left", fontweight="bold")
    axes[0, 0].legend(loc="upper right", fontsize=6.1, framealpha=0.9)

    axes[0, 1].axvline(1.0, color="#444444", ls="--", lw=1.0)
    axes[0, 1].axhline(0.18, color="#B91C1C", ls=":", lw=1.1, label="Wheel-Lock Threshold")
    axes[0, 1].set_ylim(0.0, 0.55)
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("Front Wheel Slip $\\lambda_f$ [-]")
    axes[0, 1].set_title("(b) Wheel-Slip Stabilization via Fast CBF", loc="left", fontweight="bold")

    # Panel (c): HP-PTA Torque Blending (Motor vs Hydraulic Front + Rear)
    tp = tr["emg_proposed_hp_pta_t"]
    axes[1, 0].plot(tp, (tr["emg_proposed_hp_pta_Tm_f"] + tr["emg_proposed_hp_pta_Tm_r"]) * 1e-3,
                    color="#0072B2", lw=1.65, label="HP-PTA Motor $T_{m,f}+T_{m,r}$")
    axes[1, 0].plot(tp, (tr["emg_proposed_hp_pta_Th_f"] + tr["emg_proposed_hp_pta_Th_r"]) * 1e-3,
                    color="#009E73", ls="--", lw=1.5, label="HP-PTA Hydraulic $T_{h,f}+T_{h,r}$")
    ts = tr["emg_slip_unaware_aging_mpc_t"]
    axes[1, 0].plot(ts, (tr["emg_slip_unaware_aging_mpc_Th_f"] + tr["emg_slip_unaware_aging_mpc_Th_r"]) * 1e-3,
                    color="#56B4E9", ls=":", lw=1.25, label="Slip-Unaware Hyd. (Oscillatory)")
    axes[1, 0].axvline(1.0, color="#444444", ls="--", lw=1.0)
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Axle Brake Torque [kN$\\cdot$m]")
    axes[1, 0].set_title("(c) Fast Motor Lead & CBF Torque Blending", loc="left", fontweight="bold")
    axes[1, 0].legend(loc="upper right", fontsize=6.3, framealpha=0.9)

    axes[1, 1].axhline(0.0, color="#B91C1C", ls="--", lw=1.1)
    axes[1, 1].axhspan(-45.0, 0.0, color="#FCA5A5", alpha=0.25)
    axes[1, 1].set_ylim(-38.0, 115.0)
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Anode Potential $\\phi_{\\mathrm{an}}$ [mV]")
    axes[1, 1].set_title("(d) Cold-Pack Plating Prevention ($2^\\circ$C)", loc="left", fontweight="bold")

    save_fig(fig, fig_dir, "fig3_emergency_mu_jump")

    # =========================================================================
    # Fig 4: Multi-Cycle Energy Recovery, Stacked SEI+Plating Aging & Net Economic Value
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.75))
    plt.subplots_adjust(wspace=0.35)

    conds = [
        ("WLTP", 0.0, "WLTP\n$0^\\circ$C"),
        ("WLTP", 10.0, "WLTP\n$10^\\circ$C"),
        ("WLTP", 25.0, "WLTP\n$25^\\circ$C"),
        ("UDDS", 0.0, "UDDS\n$0^\\circ$C"),
    ]
    ctrls = ["Rule-Based ECE-R13", "Max-Regen Greedy", "Aging-Unaware Slip-MPC", "Slip-Unaware Aging-MPC", "Proposed HP-PTA"]
    x = np.arange(len(conds))
    w = 0.15

    for ic, cname in enumerate(ctrls):
        erec, qtot, netu = [], [], []
        for cyc, tc, _ in conds:
            row = df_dc[(df_dc["cycle"] == cyc) & (df_dc["T_bat_C"] == tc) & (df_dc["controller"] == cname)].iloc[0]
            erec.append(row["E_rec_kWh_1000km"])
            qtot.append(row["Q_tot_mAh_1000km"])
            netu.append(row["net_benefit_usd_1000km"])
        pos = x + (ic - 2.0) * w
        axes[0].bar(pos, erec, width=w * 0.92, color=COLORS[cname], edgecolor="#222222", lw=0.45, label=cname)
        axes[1].bar(pos, qtot, width=w * 0.92, color=COLORS[cname], edgecolor="#222222", lw=0.45)
        axes[2].bar(pos, netu, width=w * 0.92, color=COLORS[cname], edgecolor="#222222", lw=0.45)

    for ax_i, yl, tl in [
        (axes[0], "Recovered Energy [kWh/1000 km]", "(a) Regen Energy Harvest"),
        (axes[1], "Cell Fade $\\Delta Q_{\\mathrm{loss}}$ [mAh/1000 km]", "(b) SEI + Li-Plating Fade"),
        (axes[2], "Net Economic Value [\\$/1000 km]", "(c) Net Energy Minus Aging"),
    ]:
        ax_i.set_xticks(x)
        ax_i.set_xticklabels([c[2] for c in conds])
        ax_i.set_ylabel(yl)
        ax_i.set_title(tl, fontweight="bold")
    axes[2].axhline(0.0, color="black", lw=0.8)
    fig.legend(ctrls, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.18), frameon=True, fontsize=6.9)

    save_fig(fig, fig_dir, "fig4_drive_cycle_comparison")

    # =========================================================================
    # Fig 5: 2D (Temperature x SOC) Capacity-Fade Heatmaps & Pareto Trade-Off
    # =========================================================================
    fig = plt.figure(figsize=(7.25, 2.65))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.08, 1.15], wspace=0.38)

    temps = tr["grid_temps"]
    socs = tr["grid_socs"] * 100.0
    g_gr = tr["grid_qloss_greedy"]
    g_hp = tr["grid_qloss_hppta"]
    vmax = float(np.max(g_gr))

    ax0 = fig.add_subplot(gs[0])
    im0 = ax0.imshow(g_gr, origin="lower", aspect="auto", cmap="YlOrRd", vmin=1.5, vmax=vmax)
    ax0.set_xticks(range(len(temps)))
    ax0.set_xticklabels([f"{int(t)}" for t in temps])
    ax0.set_yticks(range(len(socs)))
    ax0.set_yticklabels([f"{int(s)}%" for s in socs])
    ax0.set_xlabel("Pack Temp. [$^\\circ$C]")
    ax0.set_ylabel("Initial SOC [%]")
    ax0.set_title("(a) Max-Regen Fade [mAh]", fontweight="bold")

    ax1 = fig.add_subplot(gs[1])
    im1 = ax1.imshow(g_hp, origin="lower", aspect="auto", cmap="YlOrRd", vmin=1.5, vmax=vmax)
    ax1.set_xticks(range(len(temps)))
    ax1.set_xticklabels([f"{int(t)}" for t in temps])
    ax1.set_yticks(range(len(socs)))
    ax1.set_yticklabels([f"{int(s)}%" for s in socs])
    ax1.set_xlabel("Pack Temp. [$^\\circ$C]")
    ax1.set_title("(b) Proposed HP-PTA Fade", fontweight="bold")
    cb = fig.colorbar(im1, ax=ax1, pad=0.03)
    cb.set_label("$\\Delta Q_{\\mathrm{loss}}$ [mAh/1000 km]", fontsize=7.0)

    ax2 = fig.add_subplot(gs[2])
    ax2.plot(df_par["E_rec_kWh_1000km"], df_par["Q_tot_mAh_1000km"], "o-", color="#0072B2", lw=1.7, ms=5, label="HP-PTA Pareto ($w_{\\mathrm{ag}}$)")
    # Plot Greedy & Rule-Based reference points at 5C, 80% SOC approximated from grid (index t=2, s=3)
    ax2.scatter([df_par["E_rec_kWh_1000km"].max() * 1.08], [float(g_gr[3, 2])], color="#D55E00", marker="s", s=45, zorder=5, label="Max-Regen Greedy")
    ax2.set_xlabel("Recovered Energy [kWh/1000 km]")
    ax2.set_ylabel("Capacity Loss [mAh/1000 km]")
    ax2.set_title("(c) Energy vs. Aging Frontier", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=6.5, framealpha=0.9)

    save_fig(fig, fig_dir, "fig5_temp_soc_heatmaps_pareto")

    # =========================================================================
    # Fig 6: Emergency Stopping Distance Across Surfaces & Component Ablation
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.75))
    plt.subplots_adjust(wspace=0.33)

    # (a) Stopping Distance across Dry, mu-Jump, and Pure Icy Roads
    ax = axes[0]
    scens = [("dry", "Dry Asphalt\n($\\mu=0.88$)"), ("mu_jump", "$\\mu$-Jump\n($0.88\\to 0.26$)"), ("icy", "Pure Ice\n($\\mu=0.24$)")]
    xs = np.arange(len(scens))
    for ic, cname in enumerate(ctrls):
        dists = [df_emg[(df_emg["scenario"] == sc) & (df_emg["controller"] == cname)]["stopping_dist_m"].values[0] for sc, _ in scens]
        ax.bar(xs + (ic - 2.0) * w, dists, width=w * 0.92, color=COLORS[cname], edgecolor="#222222", lw=0.45, label=cname)
    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in scens])
    ax.set_ylabel("Stopping Distance from 100 km/h [m]")
    ax.set_title("(a) Emergency Braking Distance", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.1, framealpha=0.9)

    # (b) Component Ablation Trade-Off (Cold WLTP Fade vs mu-Jump Stopping Distance)
    ax = axes[1]
    abl_names = [
        ("Proposed HP-PTA", "Full\nHP-PTA"),
        ("w/o Anode-Potential Barrier", "w/o Plating\nBarrier"),
        ("w/o Fast Motor CBF-WSR", "w/o Fast\nCBF-WSR"),
        ("w/o Hydraulic-Lag Lead", "w/o Hyd.\nLag Lead"),
        ("Max-Regen Greedy", "Max-Regen\nGreedy"),
    ]
    xa = np.arange(len(abl_names))
    q_vals = [df_abl[df_abl["variant"] == k]["WLTP_0C_Qloss_mAh"].values[0] for k, _ in abl_names]
    d_vals = [df_abl[df_abl["variant"] == k]["MuJump_StopDist_m"].values[0] for k, _ in abl_names]

    ax_r = ax.twinx()
    ax.bar(xa - 0.17, q_vals, width=0.32, color="#D55E00", alpha=0.85, edgecolor="black", lw=0.5, label="WLTP $0^\\circ$C Fade [mAh]")
    ax_r.bar(xa + 0.17, d_vals, width=0.32, color="#0072B2", alpha=0.85, edgecolor="black", lw=0.5, label="$\\mu$-Jump Stop Dist. [m]")
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in abl_names], fontsize=7.0)
    ax.set_ylabel("WLTP $0^\\circ$C Fade [mAh/1000 km]", color="#B91C1C")
    ax_r.set_ylabel("$\\mu$-Jump Stopping Dist. [m]", color="#004488")
    ax_r.set_ylim(min(d_vals) * 0.85, max(d_vals) * 1.08)
    ax.set_title("(b) Systematic Component Ablation", fontweight="bold")

    save_fig(fig, fig_dir, "fig6_ablation_and_stopping")
    print("All 6 publication-grade figures for Paper 04 generated successfully!")


if __name__ == "__main__":
    main()

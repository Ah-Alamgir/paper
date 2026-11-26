"""
Generates 6 publication figures for Paper 09 directly from results/.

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

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

CTRLS = ["Human IDM", "Deterministic GLOSA", "Queue-Unaware Eco-MPC", "Proposed SI-CC-EcoACC"]
SHORT = ["Human IDM", "Det. GLOSA", "Eco-MPC", "SI-CC-EcoACC"]
COLORS = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((RES / "metrics.json").read_text())
    a = np.load(RES / "corridor_trajectories.npz")
    s = m["summary"]

    # Fig 1: Space-time trajectory across 5 intersections (medium traffic)
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 2.8))
    for ip in a["int_pos"]:
        ax.axhline(ip, color="#dddddd", lw=0.8, ls="--")
    for i, c in enumerate(CTRLS):
        ax.plot(a[f"{c}__t"], a[f"{c}__x"], color=COLORS[i], lw=1.4 if i == 3 else 1.0, label=SHORT[i])
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Position [m]")
    ax.set_title("Space-time trajectories across 5-intersection corridor (medium traffic)")
    ax.legend(loc="lower right")
    fig.tight_layout(); save(fig, "fig1_spacetime_trajectories")

    # Fig 2: Speed & acceleration profiles
    fig, ax = plt.subplots(2, 1, figsize=(6.8, 3.2), sharex=True)
    for i, c in enumerate(CTRLS):
        ax[0].plot(a[f"{c}__t"], a[f"{c}__v"] * 3.6, color=COLORS[i], lw=1.3 if i == 3 else 0.9, label=SHORT[i])
        ax[1].plot(a[f"{c}__t"][:-1], a[f"{c}__a"][:len(a[f"{c}__t"])-1], color=COLORS[i], lw=1.1 if i == 3 else 0.8)
    ax[0].set_ylabel("Speed [km/h]"); ax[0].set_title("(a) Corridor speed profiles"); ax[0].legend(ncol=4, loc="upper right")
    ax[1].set_xlabel("Time [s]"); ax[1].set_ylabel("Accel. [m/s^2]"); ax[1].set_title("(b) Longitudinal acceleration")
    fig.tight_layout(); save(fig, "fig2_speed_and_accel")

    # Fig 3: EV electrical power (traction vs regen)
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 2.3))
    for i, c in enumerate(["Human IDM", "Queue-Unaware Eco-MPC", "Proposed SI-CC-EcoACC"]):
        idx = CTRLS.index(c)
        t_v = a[f"{c}__t"][:len(a[f"{c}__p_kw"])]
        ax.plot(t_v, a[f"{c}__p_kw"], color=COLORS[idx], lw=1.2 if idx == 3 else 0.9, label=SHORT[idx])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Battery Power [kW]")
    ax.set_title("EV battery traction (+) and regenerative braking (-) power")
    ax.legend(loc="upper right")
    fig.tight_layout(); save(fig, "fig3_ev_power_profile")

    # Fig 4: Energy consumption (Wh/km) across low, medium, high traffic
    lvls = ["low", "medium", "high"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    w = 0.19
    for i, c in enumerate(CTRLS):
        ax[0].bar(np.arange(3) + (i - 1.5) * w, [s[l][c]["wh_per_km"] for l in lvls], w, color=COLORS[i], label=SHORT[i])
        ax[1].bar(np.arange(3) + (i - 1.5) * w, [s[l][c]["stops"] for l in lvls], w, color=COLORS[i], label=SHORT[i])
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["Low", "Medium", "High"])
    ax[0].set_ylabel("Energy [Wh/km]"); ax[0].set_title("(a) Energy consumption vs traffic"); ax[0].legend(ncol=2, fontsize=6)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["Low", "Medium", "High"])
    ax[1].set_ylabel("Full stops"); ax[1].set_title("(b) Number of stops vs traffic")
    fig.tight_layout(); save(fig, "fig4_traffic_level_comparison")

    # Fig 5: V2X packet dropout robustness
    df_d = pd.read_csv(RES / "v2x_dropout_sweep.csv")
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 2.5))
    for i, c in enumerate(CTRLS):
        sub = df_d[df_d.controller == c]
        ax.plot(sub.drop_pct, sub.wh_per_km, "o-", ms=3.5, color=COLORS[i], label=SHORT[i])
    ax.set_xlabel("V2X packet dropout [%]"); ax.set_ylabel("Energy [Wh/km]")
    ax.set_title("Robustness to V2X communication dropout")
    ax.legend(loc="best")
    fig.tight_layout(); save(fig, "fig5_v2x_dropout_robustness")

    # Fig 6: Comfort (RMS jerk) vs Energy trade-off (medium traffic)
    fig, ax = plt.subplots(1, 1, figsize=(4.3, 2.5))
    for i, c in enumerate(CTRLS):
        d = s["medium"][c]
        ax.scatter(d["rms_jerk"], d["wh_per_km"], s=70, color=COLORS[i], label=SHORT[i])
        ax.annotate(SHORT[i], (d["rms_jerk"], d["wh_per_km"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("RMS Jerk [m/s^3] (lower = smoother)"); ax.set_ylabel("Energy [Wh/km] (lower = better)")
    ax.set_title("Energy vs ride-comfort Pareto trade-off")
    fig.tight_layout(); save(fig, "fig6_energy_comfort_tradeoff")
    print("All 6 Paper 09 figures written.")


if __name__ == "__main__":
    main()

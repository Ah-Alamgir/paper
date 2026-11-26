"""
Generates 6 publication figures for Paper 07 directly from results/metrics.json
and results/crashbox_artifacts.npz.

Author: Alamgir Md Abu Hanif
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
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

DESIGNS = [
    "Empty Thin-Walled Tube",
    "Uniform Hexagonal Honeycomb",
    "Uniform Re-Entrant Auxetic",
    "Axially-Graded Honeycomb",
    "Proposed Bi-Dir Auxetic-Hex",
]
SHORT = ["Empty", "Unif. Hex", "Unif. Aux", "Axial-Grad", "Proposed"]
COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((RES / "metrics.json").read_text())
    a = np.load(RES / "crashbox_artifacts.npz")
    ds = m["designs"]

    # Fig 1: Force-displacement curves at 0 deg and 20 deg oblique
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for i, nm in enumerate(DESIGNS):
        ax[0].plot(a[f"{nm}__0__z"], a[f"{nm}__0__F"], color=COLORS[i], lw=1.4 if i == 4 else 1.0, label=SHORT[i])
        ax[1].plot(a[f"{nm}__20__z"], a[f"{nm}__20__F"], color=COLORS[i], lw=1.4 if i == 4 else 1.0, label=SHORT[i])
    ax[0].set_title("(a) Axial impact (0 deg)"); ax[0].set_xlabel("Crush stroke [mm]"); ax[0].set_ylabel("Force [kN]")
    ax[1].set_title("(b) Oblique impact (20 deg)"); ax[1].set_xlabel("Crush stroke [mm]"); ax[1].set_ylabel("Force [kN]")
    ax[0].legend(loc="upper right")
    fig.tight_layout(); save(fig, "fig1_force_displacement")

    # Fig 2: Pareto front (EHVI-GP vs Random + Baselines)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
    Y_e, Y_r, P_Y = a["Y_ehvi"], a["Y_rand"], a["P_Y"]
    ax[0].scatter(Y_r[:, 1], Y_r[:, 0], s=10, c="#bbbbbb", label="Random (60 evals)")
    ax[0].scatter(Y_e[:, 1], Y_e[:, 0], s=12, c="#1f77b4", alpha=0.7, label="EHVI-GP (60 evals)")
    p_ord = P_Y[np.argsort(P_Y[:, 1])]
    ax[0].plot(p_ord[:, 1], p_ord[:, 0], "r-o", ms=3, lw=1.3, label="EHVI Pareto front")
    for i, nm in enumerate(DESIGNS[:-1]):
        ax[0].scatter(ds[nm]["max_PCF"], ds[nm]["exp_SEA"], marker="s", s=30, color=COLORS[i], zorder=5)
    ax[0].set_xlabel("Worst-case PCF [kN] (minimize)"); ax[0].set_ylabel("Expected SEA [kJ/kg] (maximize)")
    ax[0].set_title("(a) Multi-objective Pareto front"); ax[0].legend(loc="lower right")
    ev_x = np.arange(len(a["hv_ehvi"])) + 24
    ax[1].plot(ev_x, a["hv_ehvi"], "r-", lw=1.5, label="EHVI-GP active learning")
    ax[1].plot(ev_x, a["hv_rand"], "k--", lw=1.2, label="Random sampling")
    ax[1].set_xlabel("Total crash evaluations"); ax[1].set_ylabel("Hypervolume")
    ax[1].set_title("(b) Active-learning hypervolume convergence"); ax[1].legend(loc="lower right")
    fig.tight_layout(); save(fig, "fig2_pareto_and_hv")

    # Fig 3: Oblique angle degradation (0, 10, 20, 30 deg)
    ang = [0, 10, 20, 30]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for i, nm in enumerate(DESIGNS):
        ax[0].plot(ang, ds[nm]["sea_by_angle"], "o-", ms=3.5, color=COLORS[i], label=SHORT[i])
        ax[1].plot(ang, ds[nm]["pcf_by_angle"], "o-", ms=3.5, color=COLORS[i], label=SHORT[i])
    ax[0].set_xlabel("Impact angle [deg]"); ax[0].set_ylabel("SEA [kJ/kg]"); ax[0].set_title("(a) SEA vs impact angle")
    ax[1].set_xlabel("Impact angle [deg]"); ax[1].set_ylabel("PCF [kN]"); ax[1].set_title("(b) PCF vs impact angle")
    ax[0].legend(loc="lower left")
    fig.tight_layout(); save(fig, "fig3_oblique_angle_robustness")

    # Fig 4: Grouped bar comparison (Expected SEA, max PCF, mean CFE)
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for j, (key, lab) in enumerate([("exp_SEA", "Expected SEA [kJ/kg]"), ("max_PCF", "Max PCF [kN]"), ("mean_CFE", "Mean CFE")]):
        ax[j].bar(range(5), [ds[nm][key] for nm in DESIGNS], color=COLORS)
        ax[j].set_xticks(range(5)); ax[j].set_xticklabels(SHORT, rotation=25, fontsize=6.5)
        ax[j].set_ylabel(lab); ax[j].set_title(f"({'abc'[j]}) {lab.split(' [')[0]}")
    fig.tight_layout(); save(fig, "fig4_design_metrics_bars")

    # Fig 5: Optimal bi-directional grading profile
    x_opt = a["x_opt"]
    xi = np.linspace(0, 1, 60)
    rho_z = x_opt[1] + (x_opt[2] - x_opt[1]) * (xi ** 1.15)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    ax[0].plot(xi * 240, rho_z, "r-", lw=1.8)
    ax[0].fill_between(xi * 240, 0, rho_z, color="tab:red", alpha=0.15)
    ax[0].set_xlabel("Axial position z [mm]"); ax[0].set_ylabel("Relative core density")
    ax[0].set_title("(a) Optimal axial density grading")
    labels = ["t_w [mm]", "rho_f", "rho_r", "f_aux", "theta/40", "g_rad"]
    vals = [x_opt[0], x_opt[1], x_opt[2], x_opt[3], x_opt[4] / 40.0, x_opt[5]]
    ax[1].bar(range(6), vals, color="tab:blue")
    ax[1].set_xticks(range(6)); ax[1].set_xticklabels(labels, fontsize=6.5)
    ax[1].set_title("(b) Optimal hybrid design parameters")
    fig.tight_layout(); save(fig, "fig5_optimal_grading_profile")

    # Fig 6: SEA-CFE trade-off bubble chart (size = mass)
    fig, ax = plt.subplots(1, 1, figsize=(4.2, 2.6))
    for i, nm in enumerate(DESIGNS):
        ax.scatter(ds[nm]["mean_CFE"], ds[nm]["exp_SEA"], s=ds[nm]["mass_kg"] * 220, color=COLORS[i], alpha=0.85, label=SHORT[i])
        ax.annotate(SHORT[i], (ds[nm]["mean_CFE"], ds[nm]["exp_SEA"]), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("Mean Crush Force Efficiency (CFE)"); ax.set_ylabel("Expected SEA [kJ/kg]")
    ax.set_title("Crashworthiness trade-off (bubble size = mass)")
    fig.tight_layout(); save(fig, "fig6_sea_cfe_tradeoff")
    print("All 6 Paper 07 figures written.")


if __name__ == "__main__":
    main()

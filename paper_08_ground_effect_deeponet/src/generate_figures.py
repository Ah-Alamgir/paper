"""
Generates 6 publication figures for Paper 08 directly from results/metrics.json
and results/aero_artifacts.npz.

Author: Alamgir Md Abu Hanif
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import comb

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def cst(a_u, a_l, x):
    C = np.sqrt(np.clip(x, 0, 1)) * (1 - x)
    n = len(a_u) - 1
    B = np.array([comb(n, i) * (x ** i) * ((1 - x) ** (n - i)) for i in range(n + 1)])
    return C * (a_u @ B), -C * (a_l @ B)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((RES / "metrics.json").read_text())
    a = np.load(RES / "aero_artifacts.npz")
    x = a["x_grid"]

    # Fig 1: Surrogate Cp(x) prediction on test airfoil
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for k, idx in enumerate([0, 5]):
        ax[k].plot(x, a["cpl_te"][idx], "k-", lw=1.3, label="True lower (suction)")
        ax[k].plot(x, a["cpl_ens"][idx], "r--", lw=1.2, label="CR-DeepONet lower")
        ax[k].plot(x, a["cpu_te"][idx], "b-", lw=1.0, label="True upper")
        ax[k].plot(x, a["cpu_ens"][idx], "c--", lw=1.0, label="CR-DeepONet upper")
        ax[k].invert_yaxis()
        ax[k].set_xlabel("Chordwise x/c"); ax[k].set_ylabel("Cp")
        ax[k].set_title(f"({'ab'[k]}) Held-out test case #{idx + 1}")
    ax[0].legend(loc="lower right", fontsize=5.8)
    fig.tight_layout(); save(fig, "fig1_cp_predictions")

    # Fig 2: Parity plots (CL and CD)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    ax[0].scatter(a["cl_te"], a["cl_don"], s=12, c="tab:blue", alpha=0.5, label="Std DeepONet")
    ax[0].scatter(a["cl_te"], a["cl_ens"], s=14, c="tab:red", alpha=0.8, label="CR-DeepONet Ens")
    lo, hi = a["cl_te"].min(), a["cl_te"].max()
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[0].set_xlabel("True CL"); ax[0].set_ylabel("Predicted CL"); ax[0].set_title("(a) Lift coefficient parity"); ax[0].legend()
    ax[1].scatter(a["cd_te"], a["cd_ens"], s=14, c="tab:red", alpha=0.8)
    lo, hi = a["cd_te"].min(), a["cd_te"].max()
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[1].set_xlabel("True CD"); ax[1].set_ylabel("Predicted CD"); ax[1].set_title("(b) Drag coefficient parity (CR-DeepONet)")
    fig.tight_layout(); save(fig, "fig2_cl_cd_parity")

    # Fig 3: Surrogate RMSE bars
    sr = m["surrogates"]; names = ["MLP", "Standard DeepONet", "CR-DeepONet Ensemble"]
    cols = ["#7f7f7f", "#1f77b4", "#d62728"]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
    for j, (k, lab) in enumerate([("cp_rmse", "Cp RMSE"), ("cl_rmse", "CL RMSE"), ("cd_rmse", "CD RMSE")]):
        ax[j].bar(range(3), [sr[n][k] for n in names], color=cols)
        ax[j].set_xticks(range(3)); ax[j].set_xticklabels(["MLP", "DeepONet", "CR-Ens"], fontsize=6.5)
        ax[j].set_ylabel(lab); ax[j].set_title(f"({'abc'[j]}) {lab}")
    fig.tight_layout(); save(fig, "fig3_surrogate_rmse_bars")

    # Fig 4: Baseline vs Optimized inverted airfoil shapes + Cp
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for p, col, lab in [(a["base_p"], "k", "Baseline"), (a["opt_untr_p"], "tab:blue", "Untrusted Opt"), (a["opt_tr_p"], "tab:red", "Trust-Region Opt")]:
        yu, yl = cst(p[:3], p[3:6], x)
        ax[0].plot(x, yu, color=col, lw=1.2, label=lab); ax[0].plot(x, yl, color=col, lw=1.2)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x/c"); ax[0].set_ylabel("y/c"); ax[0].set_title("(a) Inverted wing geometries"); ax[0].legend(fontsize=6)
    ax[1].plot(x, a["base_cpl"], "k-", lw=1.2, label="Baseline suction Cp")
    ax[1].plot(x, a["tr_cpl"], "r-", lw=1.4, label="Trust-Region suction Cp")
    ax[1].plot(x, a["base_cpu"], "k--", lw=0.9); ax[1].plot(x, a["tr_cpu"], "r--", lw=0.9)
    ax[1].invert_yaxis(); ax[1].set_xlabel("x/c"); ax[1].set_ylabel("Cp"); ax[1].set_title("(b) Surface Cp at h/c = 0.18"); ax[1].legend(fontsize=6)
    fig.tight_layout(); save(fig, "fig4_optimized_airfoil_and_cp")

    # Fig 5: Ride-height sensitivity sweep h/c in [0.14..0.60]
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 2.5))
    ax.plot(a["hc_grid"], a["hc_base"], "k-o", ms=3, label="Baseline")
    ax.plot(a["hc_grid"], a["hc_untr"], "b--s", ms=3, label="Untrusted DeepONet Opt")
    ax.plot(a["hc_grid"], a["hc_tr"], "r-^", ms=3.5, label="Proposed Trust-Region CR-DeepONet")
    ax.axvline(0.18, color="gray", ls=":", lw=0.9)
    ax.set_xlabel("Ride height h/c"); ax.set_ylabel("Aerodynamic efficiency (-CL/CD)")
    ax.set_title("Physics-verified efficiency across ride heights")
    ax.legend(loc="best")
    fig.tight_layout(); save(fig, "fig5_ride_height_sweep")

    # Fig 6: Surrogate-predicted vs Physics-verified optimization gain
    opt = m["optimization"]
    fig, ax = plt.subplots(1, 1, figsize=(4.5, 2.5))
    labs = ["Baseline", "Untrusted\nDeepONet", "Trust-Region\nCR-DeepONet"]
    vals = [opt["Baseline"]["true_eff"], opt["Untrusted DeepONet"]["true_eff"], opt["Proposed Trust-Region CR-DeepONet"]["true_eff"]]
    ax.bar(range(3), vals, color=["#7f7f7f", "#1f77b4", "#d62728"])
    ax.set_xticks(range(3)); ax.set_xticklabels(labs)
    ax.set_ylabel("Physics-verified -CL/CD at h/c=0.18")
    ax.set_title("Exact solver verification of optimized airfoils")
    fig.tight_layout(); save(fig, "fig6_optimization_verification")
    print("All 6 Paper 08 figures written.")


if __name__ == "__main__":
    main()

"""
Generates 6 publication figures for Paper 10 directly from real IEEE PHM 2010 results.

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

MODELS = ["SVR", "Random Forest", "Unconstrained NN", "Proposed UMI-MSSNN"]
SHORT = ["SVR", "RF", "Unc-NN", "UMI-MSSNN"]
COLORS = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((RES / "metrics.json").read_text())
    df = pd.read_csv(RES / "loco_results.csv")
    a = np.load(RES / "phm2010_predictions.npz")
    agg = m["mean_metrics"]

    # Fig 1: Flank-wear trajectories across all 3 real PHM2010 cutters (c1, c4, c6)
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for i, tag in enumerate(["c1", "c4", "c6"]):
        yt = a[f"{tag}__true"]
        cuts = np.arange(1, len(yt) + 1)
        ax[i].plot(cuts, yt, "k-", lw=1.6, label="Measured VB")
        for j, mn in enumerate(MODELS):
            ax[i].plot(cuts, a[f"{tag}__{mn}"], color=COLORS[j], lw=1.3 if j == 3 else 0.85,
                       ls="-" if j == 3 else "--", label=SHORT[j])
        ax[i].axhline(150.0, color="gray", ls=":", lw=0.8)
        ax[i].set_xlabel("Milling cut #"); ax[i].set_ylabel("Flank wear VB [um]" if i == 0 else "")
        ax[i].set_title(f"({'abc'[i]}) LOCO test cutter {tag}")
    ax[0].legend(loc="upper left", fontsize=5.8)
    fig.tight_layout(); save(fig, "fig1_loco_wear_trajectories")

    # Fig 2: Per-cutter RMSE grouped bars
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    w = 0.19
    for j, mn in enumerate(MODELS):
        vals = [df[(df.cutter == c) & (df.model == mn)].rmse_um.values[0] for c in ["c1", "c4", "c6"]]
        ax[0].bar(np.arange(3) + (j - 1.5) * w, vals, w, color=COLORS[j], label=SHORT[j])
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["c1", "c4", "c6"])
    ax[0].set_ylabel("RMSE [um]"); ax[0].set_title("(a) LOCO flank-wear RMSE"); ax[0].legend(ncol=2, fontsize=6)
    ax[1].bar(range(4), [agg[mn]["mono_viol_mean"] for mn in MODELS], color=COLORS)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(SHORT)
    ax[1].set_ylabel("Monotonicity violations [%]"); ax[1].set_title("(b) Physical self-healing violations")
    fig.tight_layout(); save(fig, "fig2_rmse_and_monotonicity")

    # Fig 3: Step-to-step wear increment distribution (Unconstrained NN vs UMI-MSSNN on c1)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.3))
    d_unc = np.diff(a["c1__Unconstrained NN"])
    d_umi = np.diff(a["c1__Proposed UMI-MSSNN"])
    ax[0].plot(d_unc, color="tab:orange", lw=0.9, label="Unc-NN dVB")
    ax[0].axhline(0, color="k", lw=0.7, ls="--")
    ax[0].set_xlabel("Cut #"); ax[0].set_ylabel("dVB [um/cut]"); ax[0].set_title("(a) Unconstrained NN increments (negative = unphysical)")
    ax[1].plot(d_umi, color="tab:red", lw=1.1, label="UMI-MSSNN dVB")
    ax[1].axhline(0, color="k", lw=0.7, ls="--")
    ax[1].set_xlabel("Cut #"); ax[1].set_ylabel("dVB [um/cut]"); ax[1].set_title("(b) Proposed UMI-MSSNN (strictly >= 0)")
    fig.tight_layout(); save(fig, "fig3_wear_increment_physics")

    # Fig 4: Residual error curves on cutter c4
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 2.3))
    yt = a["c4__true"]; cuts = np.arange(1, len(yt) + 1)
    for j, mn in enumerate(MODELS):
        ax.plot(cuts, a[f"c4__{mn}"] - yt, color=COLORS[j], lw=1.3 if j == 3 else 0.9, label=SHORT[j])
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("Milling cut #"); ax.set_ylabel("Prediction error [um]")
    ax.set_title("Prediction residuals across tool life (cutter c4)")
    ax.legend(ncol=4, loc="upper left", fontsize=6)
    fig.tight_layout(); save(fig, "fig4_residual_curves")

    # Fig 5: Parity plot (all 3 cutters pooled)
    fig, ax = plt.subplots(1, 1, figsize=(4.2, 2.6))
    y_all = np.concatenate([a[f"{c}__true"] for c in ["c1", "c4", "c6"]])
    p_all = np.concatenate([a[f"{c}__Proposed UMI-MSSNN"] for c in ["c1", "c4", "c6"]])
    ax.scatter(y_all, p_all, s=6, c="tab:red", alpha=0.65)
    lo, hi = y_all.min(), y_all.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.9)
    ax.set_xlabel("Measured VB [um]"); ax.set_ylabel("UMI-MSSNN predicted VB [um]")
    ax.set_title("Pooled LOCO parity plot (c1, c4, c6)")
    fig.tight_layout(); save(fig, "fig5_parity_plot")

    # Fig 6: Expected manufacturing cost per cut under asymmetric replacement policy
    fig, ax = plt.subplots(1, 1, figsize=(4.4, 2.5))
    ax.bar(range(4), [agg[mn]["cost_mean"] for mn in MODELS], color=COLORS)
    ax.set_xticks(range(4)); ax.set_xticklabels(SHORT)
    ax.set_ylabel("Expected cost [USD / cut]")
    ax.set_title("Asymmetric preventive ($25) vs failure ($180) policy")
    fig.tight_layout(); save(fig, "fig6_replacement_cost")
    print("All 6 Paper 10 figures written.")


if __name__ == "__main__":
    main()

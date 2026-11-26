"""
Generates 6 publication figures for Paper 06 directly from results/metrics.json
and results/topology_maps.npz.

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

MODES = [
    "Compliance SIMP",
    "Stress-Constrained TO",
    "Deterministic Stress+Buckling TO",
    "Proposed Robust Stress+Buckling TO",
]
SHORT = ["SIMP", "Stress-TO", "Det. S+B", "Robust S+B"]
COLORS = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((RES / "metrics.json").read_text())["benchmarks"]
    maps = np.load(RES / "topology_maps.npz")

    # Fig 1: L-Bracket topologies (4 methods)
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.0))
    for i, md in enumerate(MODES):
        im = maps[f"L-Bracket__{md}__rho"]
        ax[i].imshow(im, origin="lower", cmap="gray_r", vmin=0, vmax=1)
        ax[i].set_title(f"({'abcd'[i]}) {SHORT[i]}")
        ax[i].set_xticks([]); ax[i].set_yticks([]); ax[i].grid(False)
    fig.tight_layout(); save(fig, "fig1_lbracket_topologies")

    # Fig 2: Compressed-Strut topologies + Control-Arm topologies (2x4)
    fig, ax = plt.subplots(2, 4, figsize=(7.16, 3.6))
    for r, bm in enumerate(["Compressed-Strut", "Control-Arm"]):
        for i, md in enumerate(MODES):
            im = maps[f"{bm}__{md}__rho"]
            ax[r, i].imshow(im, origin="lower", cmap="gray_r", vmin=0, vmax=1)
            ax[r, i].set_title(f"{bm[:6]}: {SHORT[i]}", fontsize=7.5)
            ax[r, i].set_xticks([]); ax[r, i].set_yticks([]); ax[r, i].grid(False)
    fig.tight_layout(); save(fig, "fig2_strut_and_controlarm_topologies")

    # Fig 3: von Mises stress maps on L-Bracket & Control-Arm (SIMP vs Proposed)
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 3.8))
    for r, bm in enumerate(["L-Bracket", "Control-Arm"]):
        vm_s = maps[f"{bm}__Compliance SIMP__vm"]
        vm_p = maps[f"{bm}__Proposed Robust Stress+Buckling TO__vm"]
        vmax = float(np.nanpercentile(vm_s, 99))
        for c, (arr, lab) in enumerate([(vm_s, "Compliance SIMP"), (vm_p, "Proposed Robust S+B")]):
            h = ax[r, c].imshow(arr, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
            ax[r, c].set_title(f"{bm}: {lab}")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].grid(False)
        fig.colorbar(h, ax=ax[r, :].tolist(), shrink=0.85, label="Relaxed von Mises stress")
    save(fig, "fig3_von_mises_stress_maps")

    # Fig 4: Load-angle robustness sweep (-15 to +15 deg) for BLF & peak stress on Control-Arm
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    for i, md in enumerate(MODES):
        sw = m["Control-Arm"][md]["sweep"]
        ang = [r["angle_deg"] for r in sw]
        ax[0].plot(ang, [r["comp"] for r in sw], "o-", ms=3, color=COLORS[i], label=SHORT[i])
        ax[1].plot(ang, [r["s_max"] for r in sw], "o-", ms=3, color=COLORS[i], label=SHORT[i])
        ax[2].plot(ang, [r["blf"] for r in sw], "o-", ms=3, color=COLORS[i], label=SHORT[i])
    ax[0].set_title("(a) Compliance vs load angle"); ax[0].set_xlabel("Load angle [deg]"); ax[0].set_ylabel("Compliance")
    ax[1].set_title("(b) Peak solid stress vs angle"); ax[1].set_xlabel("Load angle [deg]"); ax[1].set_ylabel("Max von Mises")
    ax[2].set_title("(c) Buckling factor (BLF) vs angle"); ax[2].set_xlabel("Load angle [deg]"); ax[2].set_ylabel("Critical BLF")
    ax[0].legend(loc="best")
    fig.tight_layout(); save(fig, "fig4_angle_robustness_sweep")

    # Fig 5: Worst-case (+/-12 deg) Stress & BLF grouped bars across all 3 benchmarks
    bms = ["L-Bracket", "Compressed-Strut", "Control-Arm"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
    w = 0.19
    for i, md in enumerate(MODES):
        ax[0].bar(np.arange(3) + (i - 1.5) * w, [m[b][md]["worst_smax_12"] for b in bms], w, color=COLORS[i], label=SHORT[i])
        ax[1].bar(np.arange(3) + (i - 1.5) * w, [m[b][md]["min_blf_12"] for b in bms], w, color=COLORS[i], label=SHORT[i])
    for j, (yl, tl) in enumerate([("Worst-case max stress", "(a) Peak stress under +/-12 deg"),
                                   ("Minimum critical BLF", "(b) Minimum BLF under +/-12 deg")]):
        ax[j].set_xticks(range(3)); ax[j].set_xticklabels(bms)
        ax[j].set_ylabel(yl); ax[j].set_title(tl)
    ax[0].legend(ncol=2, loc="upper right")
    fig.tight_layout(); save(fig, "fig5_benchmark_comparison_bars")

    # Fig 6: Optimization convergence history on Control-Arm
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
    for i, md in enumerate(MODES):
        h = m["Control-Arm"][md]["hist"]
        ax[0].plot(h["iter"], h["comp"], color=COLORS[i], label=SHORT[i])
        ax[1].plot(h["iter"], h["s_pnorm"], color=COLORS[i], label=SHORT[i])
        ax[2].plot(h["iter"], h["blf"], color=COLORS[i], label=SHORT[i])
    ax[0].set_title("(a) Compliance history"); ax[0].set_xlabel("Iteration"); ax[0].set_ylabel("Compliance")
    ax[1].set_title("(b) p-norm stress history"); ax[1].set_xlabel("Iteration"); ax[1].set_ylabel("p-norm stress")
    ax[2].set_title("(c) Nominal BLF history"); ax[2].set_xlabel("Iteration"); ax[2].set_ylabel("BLF")
    ax[0].legend(loc="upper right")
    fig.tight_layout(); save(fig, "fig6_convergence_history")
    print("All 6 Paper 06 figures written.")


if __name__ == "__main__":
    main()

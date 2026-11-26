"""
Figure generator for Paper 05 (PG-HOCAN). All panels are plotted directly from
results/metrics.json, results/*.csv and results/plot_artifacts.npz.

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

CLASSES = ["N", "IR7", "IR14", "IR21", "B7", "B14", "B21", "OR7", "OR14", "OR21"]
BASELINES = ["Envelope-SVM", "WDCNN + AdaBN", "DRSN-CW", "Spectral-DANN", "Proposed PG-HOCAN"]
ABL = ["w/o Order Tracking", "w/o Kinematic Comb", "w/o Domain Align.", "Proposed PG-HOCAN"]
COLORS = {"Envelope-SVM": "#8c8c8c", "WDCNN + AdaBN": "#1f77b4", "DRSN-CW": "#2ca02c",
          "Spectral-DANN": "#9467bd", "Proposed PG-HOCAN": "#d62728",
          "w/o Order Tracking": "#ff7f0e", "w/o Kinematic Comb": "#17becf", "w/o Domain Align.": "#bcbd22"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((RES / "metrics.json").read_text())
    a = np.load(RES / "plot_artifacts.npz")
    orders = m["skf6205_orders"]
    og = a["order_grid"]

    # Fig 1 -------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.4))
    x = a["x_or"]; fr = a["fr_or"]; t = np.arange(len(x)) / 12000.0
    ax[0, 0].plot(t, x, lw=0.3, color="k"); ax[0, 0].set_title("(a) Variable-speed OR021 waveform (3 HP)")
    ax[0, 0].set_xlabel("Time [s]"); ax[0, 0].set_ylabel("Accel. [norm.]")
    ax[0, 1].plot(np.arange(len(fr)) / 12000.0, np.asarray(fr) * 60.0, color="tab:blue")
    ax[0, 1].set_title("(b) Shaft speed profile"); ax[0, 1].set_xlabel("Time [s]"); ax[0, 1].set_ylabel("Speed [rpm]")
    for k, (key, lab) in enumerate([("or", "OR021"), ("ir", "IR021")]):
        axx = ax[1, k]
        f = a[f"fes_{key}"]; o = a[f"oses_{key}"]
        axx.plot(og, f / (f.max() + 1e-12), lw=0.8, color="gray", label="Frequency envelope (smeared)")
        axx.plot(og, o / (o.max() + 1e-12) + 1.05, lw=0.8, color="tab:red", label="COT order envelope (proposed)")
        tgt = orders["BPFO"] if key == "or" else orders["BPFI"]
        for h in (1, 2, 3):
            axx.axvline(h * tgt, ls="--", lw=0.6, color="k")
        axx.set_xlim(0, 20); axx.set_xlabel("Order [cycles/rev]"); axx.set_yticks([])
        axx.set_title(f"({'cd'[k]}) {lab}: {'BPFO' if key=='or' else 'BPFI'} harmonics (dashed)")
        if k == 0: axx.legend(loc="upper right")
    fig.tight_layout(); save(fig, "fig1_cot_vs_smeared_spectra")

    # Fig 2 -------------------------------------------------------------
    masks = a["masks_learned"]; slips = m["learned_slip_t1_pct"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
    for i in range(masks.shape[0]):
        ax[0].plot(og, masks[i] / (masks[i].max() + 1e-12) + i * 1.1, lw=0.7)
    ax[0].set_xlabel("Order [cycles/rev]"); ax[0].set_yticks([]); ax[0].set_xlim(0, 28)
    ax[0].set_title("(a) Learned slip-tolerant Lorentzian comb masks (T1)")
    ax[1].bar(np.arange(len(slips)), slips, color="tab:red")
    ax[1].set_xticks(range(len(slips))); ax[1].set_xticklabels(["Shaft", "BPFO", "BPFI", "BSF"][:len(slips)])
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_ylabel("Learned slip [%]")
    ax[1].set_title("(b) Learned kinematic slip (bounded to 2.5%)")
    fig.tight_layout(); save(fig, "fig2_learned_kinematic_combs")

    # Fig 3 -------------------------------------------------------------
    df = pd.read_csv(RES / "cross_domain_tasks.csv")
    tasks = ["T1", "T2", "T3", "T4", "T5", "T6"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
    w = 0.16
    for j, key in enumerate(["acc_pct", "macro_f1_pct"]):
        for i, mn in enumerate(BASELINES):
            vals = [df[(df.task_short == tk) & (df.model == mn)][key].values[0] for tk in tasks]
            ax[j].bar(np.arange(6) + (i - 2) * w, vals, w, color=COLORS[mn], label=mn)
        ax[j].set_xticks(np.arange(6)); ax[j].set_xticklabels(tasks)
        ax[j].set_ylabel("Accuracy [%]" if j == 0 else "Macro-F1 [%]"); ax[j].set_ylim(0, 105)
        ax[j].set_title("(a) Target accuracy" if j == 0 else "(b) Target macro-F1")
    ax[0].legend(ncol=2, loc="lower left")
    fig.tight_layout(); save(fig, "fig3_cross_domain_6tasks")

    # Fig 4 -------------------------------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.0))
    for k, (cmk, lab) in enumerate([("cm_wdcnn", "WDCNN + AdaBN"), ("cm_prop", "PG-HOCAN")]):
        cm = a[cmk].astype(float); cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax[k].imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax[k].set_xticks(range(10)); ax[k].set_xticklabels(CLASSES, rotation=90, fontsize=4.5)
        ax[k].set_yticks(range(10)); ax[k].set_yticklabels(CLASSES, fontsize=4.5)
        ax[k].set_title(f"({'ab'[k]}) CM: {lab}"); ax[k].grid(False)
    y = a["y_tgt"]
    for k, (pk, lab) in enumerate([("pca_wdcnn", "WDCNN + AdaBN"), ("pca_prop", "PG-HOCAN")]):
        p = a[pk]
        ax[2 + k].scatter(p[:, 0], p[:, 1], c=y, cmap="tab10", s=3)
        ax[2 + k].set_title(f"({'cd'[k]}) PCA: {lab}"); ax[2 + k].set_xticks([]); ax[2 + k].set_yticks([])
    fig.tight_layout(); save(fig, "fig4_confusion_and_pca")

    # Fig 5 -------------------------------------------------------------
    snr = pd.read_csv(RES / "snr_sweep.csv"); spd = pd.read_csv(RES / "speed_sweep.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for mn in BASELINES:
        s = snr[snr.model == mn]; ax[0].plot(s.snr_db, s.acc_pct, "o-", ms=3, color=COLORS[mn], label=mn)
        s = spd[spd.model == mn]; ax[1].plot(s.speed_var_pct, s.acc_pct, "o-", ms=3, color=COLORS[mn], label=mn)
    ax[0].set_xlabel("SNR [dB]"); ax[0].set_ylabel("Accuracy [%]"); ax[0].set_title("(a) Noise robustness (0 HP to 3 HP, 25% speed)")
    ax[1].set_xlabel("Speed fluctuation [%]"); ax[1].set_ylabel("Accuracy [%]"); ax[1].set_title("(b) Speed-fluctuation robustness (2 dB)")
    ax[0].legend(loc="lower right")
    fig.tight_layout(); save(fig, "fig5_snr_and_speed_sweeps")

    # Fig 6 -------------------------------------------------------------
    un = m["unseen_bearing_014_benchmark"]; avg = m["six_task_average"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6))
    names = BASELINES[:-1] + ABL
    ax[0].barh(range(len(names)), [un[n]["acc_pct"] for n in names], color=[COLORS[n] for n in names])
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=6.5)
    ax[0].set_xlabel("Accuracy [%]"); ax[0].set_title("(a) Unseen 0.014-in bearings (4 classes)")
    ax[1].bar(range(4), [avg[n]["acc_mean"] for n in ABL], yerr=[avg[n]["acc_std"] for n in ABL],
              color=[COLORS[n] for n in ABL], capsize=3)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["w/o COT", "w/o Comb", "w/o Align", "Full"])
    ax[1].set_ylabel("6-task mean accuracy [%]"); ax[1].set_title("(b) Component ablation (T1-T6)")
    fig.tight_layout(); save(fig, "fig6_unseen_bearing_and_ablation")
    print("All 6 Paper 05 figures written.")


if __name__ == "__main__":
    main()

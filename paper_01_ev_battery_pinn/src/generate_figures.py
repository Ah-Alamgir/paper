"""
Publication-Grade 300-DPI Vector/PNG Figure Generator for Paper 01:
EC-PINN-UQ for Knee-Aware Lithium-Ion Battery SOH Estimation.

Generates 6 multi-panel IEEE Transactions figures directly from `results/`.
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
import matplotlib.patches as mpatches

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "lines.linewidth": 1.5,
})

# Colorblind-safe Okabe-Ito palette
COLORS = {
    "True": "#111111",
    "EC-PINN-UQ (Proposed)": "#D55E00",
    "Single-Regime PINN": "#0072B2",
    "BiLSTM": "#009E73",
    "GPR": "#CC79A7",
    "SVR": "#E69F00",
    "w/o Adaptive Conformal": "#56B4E9",
}


def save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf & {name}.png")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(res_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    df_cells = pd.read_csv(res_dir / "cell_level_metrics.csv")
    df_feat = pd.read_csv(res_dir / "processed_battery_features.csv")
    df_scar = pd.read_csv(res_dir / "scarcity_sensitivity.csv")
    ic_npz = np.load(res_dir / "nasa_b0005_ic_curves.npz")
    preds = np.load(res_dir / "predictions_cache.npz")

    # =========================================================================
    # Fig 1: Real Incremental Capacity (dQ/dV) Evolution & Two-Regime Knee Aging
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))

    # (a) NASA B0005 dQ/dV curves
    ax = axes[0]
    v_grid = ic_npz["v_grid"]
    ic_cycs = ic_npz["cycles"]
    ic_sohs = ic_npz["sohs"]
    dqdv_mat = ic_npz["dqdv_curves"]
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(ic_cycs)))
    for i in range(len(ic_cycs)):
        ax.plot(v_grid, dqdv_mat[i], color=cmap[i], lw=1.6,
                label=f"Cyc {ic_cycs[i]} ({ic_sohs[i]:.1f}%)")
    ax.set_xlabel("Terminal Voltage $V$ (V)")
    ax.set_ylabel("Incremental Capacity $dQ/dV$ (Ah/V)")
    ax.set_title("(a) NASA B0005 Partial-Charge $dQ/dV$ Decay")
    ax.legend(loc="upper left", frameon=True, fontsize=6.8)

    # (b) XJTU 2C & 3C nonlinear knee degradation curves
    ax = axes[1]
    for cid, col, lbl in [
        ("2C_battery-1", "#0072B2", "XJTU 2C Cell-1"),
        ("2C_battery-4", "#56B4E9", "XJTU 2C Cell-4"),
        ("3C_battery-2", "#D55E00", "XJTU 3C Cell-2"),
        ("3C_battery-6", "#E69F00", "XJTU 3C Cell-6"),
    ]:
        sub = df_feat[df_feat["cell_id"] == cid]
        ax.plot(sub["cycle"], sub["soh_pct"], color=col, lw=1.6, label=lbl)
    ax.axhline(88.0, color="#444444", ls=":", lw=1.1, label="Knee Zone (<88% SOH)")
    ax.axhline(85.0, color="#AA0000", ls="--", lw=1.0, label="EOL Threshold (85%)")
    ax.set_xlabel("Cycle Index $n$")
    ax.set_ylabel("State of Health SOH (%)")
    ax.set_title("(b) Fast-Cycling NCM Knee-Point Trajectories")
    ax.legend(loc="lower left", frameon=True, fontsize=6.8)

    # (c) Positive correlation of IC Index vs SOH across cohorts
    ax = axes[2]
    for cohort, col, mk in [("NASA_1C", "#009E73", "o"), ("XJTU_2C", "#0072B2", "s"), ("XJTU_3C", "#D55E00", "^")]:
        sub = df_feat[df_feat["cohort"] == cohort].iloc[::4]
        ynorm = (sub["ic_index"] - sub["ic_index"].min()) / (sub["ic_index"].max() - sub["ic_index"].min() + 1e-8)
        ax.scatter(ynorm, sub["soh_pct"], s=11, alpha=0.45, color=col, marker=mk, label=cohort.replace("_", " "))
    ax.set_xlabel("Normalized Intercalation / IC Index $\\tilde{P}_{\\mathrm{IC}}$ (-)")
    ax.set_ylabel("Measured SOH (%)")
    ax.set_title("(c) Monotonic $\\partial\\mathrm{SOH}/\\partial P_{\\mathrm{IC}} > 0$ Law")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_electrochemical_ic_and_knee")

    # =========================================================================
    # Fig 2: Leave-One-Cell-Out SOH & 95% Conformal Bands on All 4 NASA Cells
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
    nasa_ids = ["B0005", "B0006", "B0007", "B0018"]
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, cid in enumerate(nasa_ids):
        ax = axes[idx // 2, idx % 2]
        cyc = preds[f"{cid}_cycles"]
        yt = preds[f"{cid}_y_true"]
        y_ec = preds[f"{cid}_pred_ec"]
        lo_ec = preds[f"{cid}_lo95_ec"]
        hi_ec = preds[f"{cid}_hi95_ec"]
        y_sr = preds[f"{cid}_pred_sr"]
        y_ls = preds[f"{cid}_pred_lstm"]
        y_gp = preds[f"{cid}_pred_gpr"]

        ax.fill_between(cyc, lo_ec, hi_ec, color=COLORS["EC-PINN-UQ (Proposed)"], alpha=0.20,
                        label="95% Adaptive Conformal Band")
        ax.plot(cyc, yt, color=COLORS["True"], lw=1.8, label="Ground Truth SOH")
        ax.plot(cyc, y_gp, color=COLORS["GPR"], ls=":", lw=1.3, label="GPR")
        ax.plot(cyc, y_ls, color=COLORS["BiLSTM"], ls="-.", lw=1.3, label="BiLSTM")
        ax.plot(cyc, y_sr, color=COLORS["Single-Regime PINN"], ls="--", lw=1.4, label="Single-Regime PINN")
        ax.plot(cyc, y_ec, color=COLORS["EC-PINN-UQ (Proposed)"], lw=1.7, label="EC-PINN-UQ (Proposed)")
        ax.axhline(80.0, color="#888888", ls="--", lw=0.9)
        ax.set_title(f"{panel_tags[idx]} NASA {cid} (Out-of-Cell LOCO Test)")
        ax.set_xlabel("Discharge Cycle")
        ax.set_ylabel("SOH (%)")
        if idx == 0:
            ax.legend(loc="upper right", ncol=2, fontsize=6.7, frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_nasa_loco_trajectories")

    # =========================================================================
    # Fig 3: High-Rate XJTU 2C & 3C Knee-Point Trajectories and Residual Zoom
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.0))
    xjtu_demo = [
        ("2C_battery_1", "XJTU 2C Cell-1"),
        ("2C_battery_4", "XJTU 2C Cell-4"),
        ("3C_battery_2", "XJTU 3C Cell-2"),
        ("3C_battery_6", "XJTU 3C Cell-6"),
    ]
    for idx, (key, title_lbl) in enumerate(xjtu_demo):
        ax = axes[idx // 2, idx % 2]
        cyc = preds[f"{key}_cycles"]
        yt = preds[f"{key}_y_true"]
        y_ec = preds[f"{key}_pred_ec"]
        lo_ec = preds[f"{key}_lo95_ec"]
        hi_ec = preds[f"{key}_hi95_ec"]
        y_sr = preds[f"{key}_pred_sr"]
        y_ls = preds[f"{key}_pred_lstm"]

        ax.fill_between(cyc, lo_ec, hi_ec, color=COLORS["EC-PINN-UQ (Proposed)"], alpha=0.22,
                        label="95% Conformal UQ")
        ax.plot(cyc, yt, color=COLORS["True"], lw=1.8, label="Measured SOH")
        ax.plot(cyc, y_ls, color=COLORS["BiLSTM"], ls="-.", lw=1.3, label="BiLSTM")
        ax.plot(cyc, y_sr, color=COLORS["Single-Regime PINN"], ls="--", lw=1.4, label="Single-Regime PINN")
        ax.plot(cyc, y_ec, color=COLORS["EC-PINN-UQ (Proposed)"], lw=1.7, label="EC-PINN-UQ (Proposed)")
        ax.axhline(88.0, color="#555555", ls=":", lw=0.9, label="Knee Onset (88%)")
        ax.axhline(85.0, color="#AA0000", ls="--", lw=0.9)
        ax.set_title(f"{panel_tags[idx]} {title_lbl} — Knee-Transition Tracking")
        ax.set_xlabel("Cycle Index")
        ax.set_ylabel("SOH (%)")
        if idx == 0:
            ax.legend(loc="lower left", fontsize=6.9, frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_xjtu_knee_trajectories")

    # =========================================================================
    # Fig 4: Multi-Cohort RMSE & Knee-Region Error Boxplots (All 27 Cells)
    # =========================================================================
    main_models = ["GPR", "SVR", "BiLSTM", "Single-Regime PINN", "EC-PINN-UQ (Proposed)"]
    short_lbls = ["GPR", "SVR", "BiLSTM", "SR-PINN", "EC-PINN-UQ\n(Ours)"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    for p_i, (col_metric, ylabel, ptitle) in enumerate([
        ("RMSE_pct", "Cell-Level Full-Trajectory RMSE (%)", "(a) Overall SOH RMSE Across 27 Cells"),
        ("Knee_RMSE_pct", "Knee-Regime (SOH $\\leq 88\\%$) RMSE (%)", "(b) Accelerated Knee-Zone RMSE Across 27 Cells"),
    ]):
        ax = axes[p_i]
        data_vecs = [df_cells[df_cells["model"] == m][col_metric].values for m in main_models]
        bp = ax.boxplot(data_vecs, tick_labels=short_lbls, patch_artist=True, widths=0.52, showmeans=True,
                        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4.5})
        box_cols = [COLORS[m] for m in main_models]
        for patch, bc in zip(bp["boxes"], box_cols):
            patch.set_facecolor(bc)
            patch.set_alpha(0.65)
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_error_boxplots_27cells")

    # =========================================================================
    # Fig 5: Uncertainty Calibration Curve & Interval Sharpness (PICP vs MPIW)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    nom_pct = np.array([float(k) * 100.0 for k in metrics["overall_27_cells"]["EC-PINN-UQ (Proposed)"]["calibration_curve_pct"].keys()])

    ax = axes[0]
    ax.plot([50, 100], [50, 100], "k--", lw=1.2, label="Ideal Calibration ($y=x$)")
    for m_name, col, mk in [
        ("GPR", COLORS["GPR"], "s"),
        ("w/o Adaptive Conformal", COLORS["w/o Adaptive Conformal"], "^"),
        ("EC-PINN-UQ (Proposed)", COLORS["EC-PINN-UQ (Proposed)"], "o"),
    ]:
        emp = np.array(list(metrics["overall_27_cells"][m_name]["calibration_curve_pct"].values()))
        lbl = "GPR (Gaussian CI)" if m_name == "GPR" else (
            "Homoscedastic Conformal" if m_name == "w/o Adaptive Conformal" else "EC-PINN-UQ (Adaptive Conformal)"
        )
        ax.plot(nom_pct, emp, color=col, marker=mk, markersize=4.8, lw=1.6, label=lbl)
    ax.set_xlabel("Nominal Confidence Level $1 - \\alpha$ (%)")
    ax.set_ylabel("Empirical Coverage Probability PICP (%)")
    ax.set_title("(a) Distribution-Free Calibration Across 27 Cells")
    ax.legend(loc="upper left", frameon=True)

    ax = axes[1]
    cohorts_order = ["NASA_1C", "XJTU_2C", "XJTU_3C"]
    x_pos = np.arange(len(cohorts_order))
    width = 0.25
    uq_models = [
        ("GPR", "GPR (Gaussian CI)", COLORS["GPR"]),
        ("w/o Adaptive Conformal", "Homoscedastic CP", COLORS["w/o Adaptive Conformal"]),
        ("EC-PINN-UQ (Proposed)", "Proposed Adaptive CP", COLORS["EC-PINN-UQ (Proposed)"]),
    ]
    for j, (m_key, m_lbl, col) in enumerate(uq_models):
        vals = [metrics["summary_by_cohort"][ch][m_key]["MPIW_95_pct_mean"] for ch in cohorts_order]
        covs = [metrics["summary_by_cohort"][ch][m_key]["PICP_95_pct_mean"] for ch in cohorts_order]
        bars = ax.bar(x_pos + (j - 1) * width, vals, width=width, color=col, alpha=0.82, edgecolor="black", lw=0.6, label=m_lbl)
        for b_rect, cv in zip(bars, covs):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, b_rect.get_height() + 0.08,
                    f"{cv:.0f}%", ha="center", va="bottom", fontsize=6.6, rotation=0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["NASA 1C", "XJTU 2C", "XJTU 3C"])
    ax.set_ylabel("95% Mean Prediction Interval Width MPIW (%)")
    ax.set_title("(b) 95% Interval Sharpness (Annotated with PICP %)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_uncertainty_calibration")

    # =========================================================================
    # Fig 6: Component Ablation Study & Small-Sample Source Scarcity
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))

    ax = axes[0]
    abl_models = [
        "Single-Regime PINN",
        "w/o Knee-Regime ODE",
        "w/o IC-Physics Deriv.",
        "EC-PINN-UQ (Proposed)",
    ]
    abl_labels = ["Single-Regime\nPINN", "w/o Knee\nODE", "w/o IC\nDerivative", "EC-PINN-UQ\n(Full)"]
    xa = np.arange(len(abl_models))
    full_vals = [metrics["overall_27_cells"][m]["RMSE_pct_mean"] for m in abl_models]
    knee_vals = [metrics["overall_27_cells"][m]["Knee_RMSE_pct_mean"] for m in abl_models]
    ax.bar(xa - 0.17, full_vals, width=0.32, color="#0072B2", alpha=0.82, edgecolor="black", lw=0.6, label="Overall RMSE (%)")
    ax.bar(xa + 0.17, knee_vals, width=0.32, color="#D55E00", alpha=0.85, edgecolor="black", lw=0.6, label="Knee-Zone RMSE (%)")
    ax.set_xticks(xa)
    ax.set_xticklabels(abl_labels)
    ax.set_ylabel("SOH Estimation Error (%)")
    ax.set_title("(a) Physics-Constraint Ablation (27-Cell Mean)")
    ax.legend(loc="upper right", frameon=True)

    ax = axes[1]
    for m_name, mk in [
        ("GPR", "s"),
        ("BiLSTM", "^"),
        ("Single-Regime PINN", "D"),
        ("EC-PINN-UQ (Proposed)", "o"),
    ]:
        sub = df_scar[df_scar["model"] == m_name].sort_values("fraction")
        ax.plot(sub["fraction"] * 100.0, sub["RMSE_pct"], color=COLORS[m_name], marker=mk, lw=1.7, markersize=5, label=m_name)
    ax.set_xlabel("Available Source Training Cells (% of 12 XJTU-3C Cells)")
    ax.set_ylabel("Unseen Test RMSE (%)")
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xticklabels(["25% (3 cells)", "50% (6 cells)", "75% (9 cells)", "100% (12 cells)"])
    ax.set_title("(b) Small-Sample Data Scarcity Robustness")
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig6_ablation_and_scarcity")


if __name__ == "__main__":
    main()

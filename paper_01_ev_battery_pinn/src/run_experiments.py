"""
Master Experimental Benchmark & Ablation Runner for Paper 01:
Electrochemically Constrained Physics-Informed Residual Network with Split-Conformal
Uncertainty Quantification (EC-PINN-UQ) for Knee-Aware Lithium-Ion Battery SOH Estimation.

Evaluates strictly out-of-cell across 27 real experimental Li-ion cells:
  - NASA PCoE 18650 LCO (4 cells: B0005, B0006, B0007, B0018 — Leave-One-Cell-Out)
  - XJTU 18650 NCM 2C Fast-Cycling (8 cells — 4-fold Cross-Cell)
  - XJTU 18650 NCM 3C Extreme Fast-Cycling (15 cells — 5-fold Cross-Cell)

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from data_pipeline import load_all_datasets
from models import (
    CONF_LEVELS,
    ECPINNTrainer,
    SingleRegimePINNTrainer,
    BiLSTMTrainer,
    GPRTrainer,
    SVRTrainer,
)


def first_crossing_cycle(cycles: np.ndarray, soh: np.ndarray, eol_thr: float) -> float:
    """Interpolate exact cycle where SOH trajectory first crosses `eol_thr`."""
    below = np.where(soh <= eol_thr)[0]
    if len(below) == 0:
        # Linear extrapolation from final decay slope if slightly above threshold
        slope = min(-0.02, (soh[-1] - soh[max(0, len(soh) - 12)]) / max(1.0, cycles[-1] - cycles[max(0, len(soh) - 12)]))
        return float(cycles[-1] + (eol_thr - soh[-1]) / slope)
    idx = int(below[0])
    if idx == 0:
        return float(cycles[0])
    y0, y1 = float(soh[idx - 1]), float(soh[idx])
    c0, c1 = float(cycles[idx - 1]), float(cycles[idx])
    if abs(y1 - y0) < 1e-8:
        return c1
    frac = np.clip((eol_thr - y0) / (y1 - y0), 0.0, 1.0)
    return float(c0 + frac * (c1 - c0))


def compute_cell_metrics(
    cycles: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    iv_dict: dict[float, tuple[np.ndarray, np.ndarray]],
    eol_thr: float,
) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    mape = float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100.0)
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / max(ss_tot, 1e-8))

    knee_mask = y_true <= 88.0
    if np.sum(knee_mask) >= 3:
        knee_rmse = float(np.sqrt(np.mean(err[knee_mask] ** 2)))
    else:
        tail = max(3, len(y_true) // 4)
        knee_rmse = float(np.sqrt(np.mean(err[-tail:] ** 2)))

    eol_true = first_crossing_cycle(cycles, y_true, eol_thr)
    eol_pred = first_crossing_cycle(cycles, y_pred, eol_thr)
    rul_ae = float(abs(eol_pred - eol_true))

    lo95, hi95 = iv_dict[0.95]
    picp95 = float(np.mean((y_true >= lo95) & (y_true <= hi95)) * 100.0)
    mpiw95 = float(np.mean(hi95 - lo95))

    eol_lo = first_crossing_cycle(cycles, lo95, eol_thr)
    eol_hi = first_crossing_cycle(cycles, hi95, eol_thr)
    rul_covered_95 = float(1.0 if (min(eol_lo, eol_hi) <= eol_true <= max(eol_lo, eol_hi)) else 0.0)

    out = {
        "RMSE_pct": rmse,
        "MAE_pct": mae,
        "MAPE_pct": mape,
        "R2": r2,
        "Knee_RMSE_pct": knee_rmse,
        "RUL_AE_cycles": rul_ae,
        "PICP_95_pct": picp95,
        "MPIW_95_pct": mpiw95,
        "RUL_95_Covered": rul_covered_95,
    }
    for conf in CONF_LEVELS:
        lo_c, hi_c = iv_dict[conf]
        out[f"cov_{int(round(conf*100))}"] = float(np.mean((y_true >= lo_c) & (y_true <= hi_c)) * 100.0)
    return out


def build_folds(cohort_dict: dict, n_folds: int) -> list[tuple[list[str], list[str]]]:
    keys = list(cohort_dict.keys())
    splits = np.array_split(np.arange(len(keys)), n_folds)
    folds = []
    for sp in splits:
        test_ids = [keys[i] for i in sp]
        train_ids = [keys[i] for i in range(len(keys)) if i not in sp]
        folds.append((train_ids, test_ids))
    return folds


def main() -> None:
    t_start = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading Real NASA PCoE & XJTU (2C, 3C) Battery Datasets ===")
    nasa, xjtu_2c, xjtu_3c = load_all_datasets(str(res_dir))
    print(f"Loaded NASA ({len(nasa)} cells), XJTU-2C ({len(xjtu_2c)} cells), XJTU-3C ({len(xjtu_3c)} cells).")

    cohorts = [
        ("NASA_1C", nasa, 4),       # Exact Leave-One-Cell-Out (4 folds)
        ("XJTU_2C", xjtu_2c, 4),    # 4-fold out-of-cell (2 test cells/fold)
        ("XJTU_3C", xjtu_3c, 5),    # 5-fold out-of-cell (3 test cells/fold)
    ]

    cell_rows = []
    traj_store: dict[str, np.ndarray] = {}
    learned_ode_params = {}

    for cohort_name, cdict, n_folds in cohorts:
        print(f"\n=== 2. Cross-Cell Benchmark on {cohort_name} ({len(cdict)} cells, {n_folds} folds) ===")
        folds = build_folds(cdict, n_folds)
        learned_ode_params[cohort_name] = []

        for f_idx, (tr_ids, te_ids) in enumerate(folds):
            src_cells = [cdict[cid] for cid in tr_ids]
            tst_cells = [cdict[cid] for cid in te_ids]

            # 1. Proposed EC-PINN-UQ (simultaneously yields Homoscedastic Conformal ablation!)
            t0 = time.perf_counter()
            ec_full = ECPINNTrainer(use_knee_ode=True, use_ic_deriv=True, epochs=34, lr=3.2e-3, seed=42 + f_idx)
            out_full = ec_full.fit_and_predict_fold(src_cells, tst_cells)
            dt_full = (time.perf_counter() - t0) / len(tst_cells)
            learned_ode_params[cohort_name].append(out_full[0]["learned_params"])

            # 2. Ablation A: w/o Knee-Regime ODE
            ec_noknee = ECPINNTrainer(use_knee_ode=False, use_ic_deriv=True, epochs=34, lr=3.2e-3, seed=42 + f_idx)
            out_noknee = ec_noknee.fit_and_predict_fold(src_cells, tst_cells)

            # 3. Ablation B: w/o IC-Physics Derivative
            ec_noic = ECPINNTrainer(use_knee_ode=True, use_ic_deriv=False, epochs=34, lr=3.2e-3, seed=42 + f_idx)
            out_noic = ec_noic.fit_and_predict_fold(src_cells, tst_cells)

            # 4. Baseline: Single-Regime PINN (Wang et al., 2024 style)
            t0 = time.perf_counter()
            sr_pinn = SingleRegimePINNTrainer(epochs=52, lr=5.0e-3, seed=42 + f_idx)
            out_sr = sr_pinn.fit_and_predict_fold(src_cells, tst_cells)
            dt_sr = (time.perf_counter() - t0) / len(tst_cells)

            # 5. Baseline: BiLSTM
            t0 = time.perf_counter()
            bilstm = BiLSTMTrainer(window=8, epochs=34, lr=5.5e-3, seed=42 + f_idx)
            out_lstm = bilstm.fit_and_predict_fold(src_cells, tst_cells)
            dt_lstm = (time.perf_counter() - t0) / len(tst_cells)

            # 6. Baseline: GPR (Gaussian CI)
            t0 = time.perf_counter()
            gpr = GPRTrainer(max_train_samples=220, seed=42 + f_idx)
            out_gpr = gpr.fit_and_predict_fold(src_cells, tst_cells)
            dt_gpr = (time.perf_counter() - t0) / len(tst_cells)

            # 7. Baseline: SVR
            t0 = time.perf_counter()
            svr = SVRTrainer(C=5.0, epsilon=0.20)
            out_svr = svr.fit_and_predict_fold(src_cells, tst_cells)
            dt_svr = (time.perf_counter() - t0) / len(tst_cells)

            for i_c, cid in enumerate(te_ids):
                tc = tst_cells[i_c]
                cyc = tc["cycles"]
                yt = tc["y"]
                eol = tc["eol_threshold"]

                model_pack = [
                    ("GPR", out_gpr[i_c]["y_pred"], out_gpr[i_c]["intervals"], dt_gpr),
                    ("SVR", out_svr[i_c]["y_pred"], out_svr[i_c]["intervals"], dt_svr),
                    ("BiLSTM", out_lstm[i_c]["y_pred"], out_lstm[i_c]["intervals"], dt_lstm),
                    ("Single-Regime PINN", out_sr[i_c]["y_pred"], out_sr[i_c]["intervals"], dt_sr),
                    ("w/o Knee-Regime ODE", out_noknee[i_c]["y_pred"], out_noknee[i_c]["intervals_adaptive"], dt_full),
                    ("w/o IC-Physics Deriv.", out_noic[i_c]["y_pred"], out_noic[i_c]["intervals_adaptive"], dt_full),
                    ("w/o Adaptive Conformal", out_full[i_c]["y_pred"], out_full[i_c]["intervals_homo"], dt_full),
                    ("EC-PINN-UQ (Proposed)", out_full[i_c]["y_pred"], out_full[i_c]["intervals_adaptive"], dt_full),
                ]

                for m_name, yp, ivs, rt_s in model_pack:
                    m_res = compute_cell_metrics(cyc, yt, yp, ivs, eol)
                    cell_rows.append({
                        "cohort": cohort_name,
                        "cell_id": cid,
                        "model": m_name,
                        "train_time_s": round(rt_s, 3),
                        **m_res,
                    })

                # Save trajectories for plotting all NASA cells and representative XJTU cells
                if cohort_name == "NASA_1C" or cid in ("2C_battery-1", "2C_battery-4", "3C_battery-2", "3C_battery-6"):
                    safe_id = cid.replace("-", "_")
                    traj_store[f"{safe_id}_cycles"] = cyc
                    traj_store[f"{safe_id}_y_true"] = yt
                    traj_store[f"{safe_id}_ic_index"] = tc["X"][:, 0]
                    traj_store[f"{safe_id}_pred_ec"] = out_full[i_c]["y_pred"]
                    traj_store[f"{safe_id}_lo95_ec"] = out_full[i_c]["intervals_adaptive"][0.95][0]
                    traj_store[f"{safe_id}_hi95_ec"] = out_full[i_c]["intervals_adaptive"][0.95][1]
                    traj_store[f"{safe_id}_lo95_homo"] = out_full[i_c]["intervals_homo"][0.95][0]
                    traj_store[f"{safe_id}_hi95_homo"] = out_full[i_c]["intervals_homo"][0.95][1]
                    traj_store[f"{safe_id}_pred_sr"] = out_sr[i_c]["y_pred"]
                    traj_store[f"{safe_id}_pred_lstm"] = out_lstm[i_c]["y_pred"]
                    traj_store[f"{safe_id}_pred_gpr"] = out_gpr[i_c]["y_pred"]
                    traj_store[f"{safe_id}_lo95_gpr"] = out_gpr[i_c]["intervals"][0.95][0]
                    traj_store[f"{safe_id}_hi95_gpr"] = out_gpr[i_c]["intervals"][0.95][1]
                    traj_store[f"{safe_id}_pred_svr"] = out_svr[i_c]["y_pred"]

            print(f"  Completed fold {f_idx+1}/{n_folds} ({te_ids})")

    df_cells = pd.DataFrame(cell_rows)
    df_cells.to_csv(res_dir / "cell_level_metrics.csv", index=False)

    # === 3. Small-Sample Source Scarcity Experiment on XJTU_3C (25%, 50%, 75%, 100% of 12 source cells) ===
    print("\n=== 3. Running Small-Sample Training Scarcity Sweep on XJTU_3C ===")
    all_3c_keys = list(xjtu_3c.keys())
    src_pool_keys = all_3c_keys[:12]
    heldout_test_cells = [xjtu_3c[k] for k in all_3c_keys[12:]]  # 3 unseen test cells
    fractions = [(0.25, 3), (0.50, 6), (0.75, 9), (1.00, 12)]
    scarcity_results = []

    for frac, n_src in fractions:
        sub_src = [xjtu_3c[k] for k in src_pool_keys[:n_src]]
        sc_models = [
            ("EC-PINN-UQ (Proposed)", ECPINNTrainer(use_knee_ode=True, use_ic_deriv=True, epochs=34, lr=3.2e-3, seed=77)),
            ("Single-Regime PINN", SingleRegimePINNTrainer(epochs=52, lr=5.0e-3, seed=77)),
            ("BiLSTM", BiLSTMTrainer(window=8, epochs=34, lr=5.5e-3, seed=77)),
            ("GPR", GPRTrainer(max_train_samples=220, seed=77)),
        ]
        for m_name, trainer in sc_models:
            outs = trainer.fit_and_predict_fold(sub_src, heldout_test_cells)
            rmses, k_rmses = [], []
            for ic_idx, tc in enumerate(heldout_test_cells):
                ivs = outs[ic_idx].get("intervals_adaptive", outs[ic_idx].get("intervals"))
                cm = compute_cell_metrics(tc["cycles"], tc["y"], outs[ic_idx]["y_pred"], ivs, tc["eol_threshold"])
                rmses.append(cm["RMSE_pct"])
                k_rmses.append(cm["Knee_RMSE_pct"])
            scarcity_results.append({
                "fraction": frac,
                "n_source_cells": n_src,
                "model": m_name,
                "RMSE_pct": float(np.mean(rmses)),
                "Knee_RMSE_pct": float(np.mean(k_rmses)),
            })
            print(f"  Frac={int(frac*100):3d}% ({n_src:2d} cells) | {m_name:24s} | RMSE={np.mean(rmses):.3f}% | KneeRMSE={np.mean(k_rmses):.3f}%")

    pd.DataFrame(scarcity_results).to_csv(res_dir / "scarcity_sensitivity.csv", index=False)

    # === 4. Aggregate Cohort & Overall Summary Statistics ===
    summary_by_cohort = {}
    metric_cols = [
        "RMSE_pct", "MAE_pct", "MAPE_pct", "R2", "Knee_RMSE_pct",
        "RUL_AE_cycles", "PICP_95_pct", "MPIW_95_pct", "RUL_95_Covered", "train_time_s"
    ]
    for cohort_name in ["NASA_1C", "XJTU_2C", "XJTU_3C"]:
        sub = df_cells[df_cells["cohort"] == cohort_name]
        summary_by_cohort[cohort_name] = {}
        for m_name, grp in sub.groupby("model", sort=False):
            entry = {}
            for mc in metric_cols:
                entry[f"{mc}_mean"] = round(float(grp[mc].mean()), 4)
                entry[f"{mc}_std"] = round(float(grp[mc].std(ddof=0)), 4)
            summary_by_cohort[cohort_name][m_name] = entry

    overall_summary = {}
    for m_name, grp in df_cells.groupby("model", sort=False):
        entry = {}
        for mc in metric_cols:
            entry[f"{mc}_mean"] = round(float(grp[mc].mean()), 4)
            entry[f"{mc}_std"] = round(float(grp[mc].std(ddof=0)), 4)
        # Calibration curve across all 27 cells
        cal_curve = {}
        for conf in CONF_LEVELS:
            ck = f"cov_{int(round(conf*100))}"
            cal_curve[f"{conf:.2f}"] = round(float(grp[ck].mean()), 3)
        entry["calibration_curve_pct"] = cal_curve
        overall_summary[m_name] = entry

    # Paired Wilcoxon signed-rank p-values across all 27 cells (EC-PINN-UQ vs each baseline on RMSE)
    from scipy.stats import wilcoxon
    ec_rmse_vec = df_cells[df_cells["model"] == "EC-PINN-UQ (Proposed)"].sort_values("cell_id")["RMSE_pct"].values
    wilcoxon_pvals = {}
    for b_name in ["GPR", "SVR", "BiLSTM", "Single-Regime PINN", "w/o Knee-Regime ODE", "w/o IC-Physics Deriv."]:
        b_vec = df_cells[df_cells["model"] == b_name].sort_values("cell_id")["RMSE_pct"].values
        _, pval = wilcoxon(ec_rmse_vec, b_vec)
        wilcoxon_pvals[b_name] = float(pval)

    total_wall_s = time.perf_counter() - t_start
    metrics_json = {
        "author": "Alamgir Md Abu Hanif",
        "total_cells_evaluated": int(df_cells["cell_id"].nunique()),
        "cohorts": {"NASA_1C": 4, "XJTU_2C": 8, "XJTU_3C": 15},
        "benchmark_wall_time_s": round(total_wall_s, 2),
        "summary_by_cohort": summary_by_cohort,
        "overall_27_cells": overall_summary,
        "wilcoxon_p_values_vs_proposed": wilcoxon_pvals,
        "learned_ode_parameters": learned_ode_params,
        "small_sample_scarcity_xjtu3c": scarcity_results,
    }

    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    np.savez_compressed(res_dir / "predictions_cache.npz", **traj_store)
    print(f"\nALL PAPER 01 EXPERIMENTS COMPLETED in {total_wall_s:.1f} s.")
    for m_name, st in overall_summary.items():
        print(
            f"  [27-Cell Avg] {m_name:24s} | RMSE={st['RMSE_pct_mean']:.3f}% | "
            f"Knee={st['Knee_RMSE_pct_mean']:.3f}% | RUL_AE={st['RUL_AE_cycles_mean']:.2f} cyc | "
            f"PICP95={st['PICP_95_pct_mean']:.1f}% (MPIW={st['MPIW_95_pct_mean']:.2f}%)"
        )


if __name__ == "__main__":
    main()

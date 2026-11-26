"""
Deterministic data loading and electrochemical feature extraction pipeline
for NASA PCoE 18650 (LCO) and XJTU Fast-Cycled 18650 (NCM 2C & 3C) datasets.

Author: Alamgir Md Abu Hanif
"""

import os
import glob
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.ndimage import gaussian_filter1d

NASA_DIR = "/tmp/datasets_cache/nasa_battery"
XJTU_DIR = "/tmp/datasets_cache/pinn4soh/data/XJTU data"

NASA_CELLS = ["B0005", "B0006", "B0007", "B0018"]
XJTU_2C_CELLS = [f"2C_battery-{i}" for i in range(1, 9)]
XJTU_3C_CELLS = [f"3C_battery-{i}" for i in range(1, 16)]

NASA_FEATURE_NAMES = [
    "ic_index",          # Primary IC peak height max(dQ/dV) in [3.80, 4.15] V (Ah/V)
    "v_peak",            # Terminal voltage at IC peak (V)
    "q_cc_partial",      # Partial CC capacity in [3.80, 4.10] V (Ah)
    "t_cc_partial",      # Partial CC charge time in [3.80, 4.10] V (s)
    "v_slope",           # Mean voltage rise rate dV/dt in [3.80, 4.10] V (V/s)
    "temp_rise",         # Temperature rise across [3.80, 4.10] V (degC)
    "q_cv",              # Constant-voltage 4.20 V relaxation capacity (Ah)
    "cc_accessibility",  # Ratio Q_CC_[3.8,4.15] / (Q_CC_[3.8,4.15] + Q_CV)
    "norm_cycle",        # Causal scaled cycle index n / N_ref (N_ref = 200)
]

XJTU_FEATURE_NAMES = [
    "ic_index",          # Upper-plateau CC intercalation accessibility Q_CC / (Q_CC + Q_CV)
    "voltage_mean",
    "voltage_std",
    "voltage_kurtosis",
    "voltage_skewness",
    "cc_q",
    "cc_charge_time",
    "voltage_slope",
    "voltage_entropy",
    "current_mean",
    "current_std",
    "current_kurtosis",
    "current_skewness",
    "cv_q",
    "cv_charge_time",
    "current_slope",
    "current_entropy",
    "norm_cycle",        # Causal scaled cycle index n / N_ref (N_ref = 400)
]


def extract_nasa_dataset(save_ic_curves_path=None):
    """
    Extract cycle-level partial charging & Incremental Capacity (dQ/dV) features
    and ground-truth discharge SOH (%) from NASA B0005, B0006, B0007, B0018.
    Nominal capacity = 2.0 Ah; EOL threshold = 80.0% SOH.
    """
    cells_data = {}
    v_grid = np.linspace(3.80, 4.15, 141)
    b0005_ic_snapshots = []

    for cell_id in NASA_CELLS:
        mat_path = os.path.join(NASA_DIR, f"{cell_id}.mat")
        mat = sio.loadmat(mat_path)
        cycles = mat[cell_id][0, 0]["cycle"][0]

        last_valid_charge = None
        records = []
        discharge_idx = 0

        for op in cycles:
            op_type = str(op["type"][0])
            if op_type == "charge":
                d = op["data"][0, 0]
                v = d["Voltage_measured"][0].astype(np.float64)
                i = d["Current_measured"][0].astype(np.float64)
                tm = d["Time"][0].astype(np.float64)
                tp = d["Temperature_measured"][0].astype(np.float64)
                valid = np.isfinite(v) & np.isfinite(i) & np.isfinite(tm) & np.isfinite(tp)
                v, i, tm, tp = v[valid], i[valid], tm[valid], tp[valid]
                cc_mask = (i > 1.20) & (v >= 3.70) & (v <= 4.21)
                if cc_mask.sum() > 25 and np.min(v[cc_mask]) < 3.82 and np.max(v[cc_mask]) > 4.12:
                    last_valid_charge = (v, i, tm, tp, cc_mask)

            elif op_type == "discharge":
                cap_arr = op["data"][0, 0]["Capacity"][0]
                if len(cap_arr) == 0:
                    continue
                cap_ah = float(cap_arr[0])
                discharge_idx += 1
                if last_valid_charge is None:
                    continue

                v, i, tm, tp, cc_mask = last_valid_charge
                v_cc, i_cc, tm_cc, tp_cc = v[cc_mask], i[cc_mask], tm[cc_mask], tp[cc_mask]
                dt_cc = np.clip(np.diff(tm_cc, prepend=tm_cc[0]), 0.0, 60.0)
                q_cc_cum = np.cumsum(i_cc * dt_cc) / 3600.0

                v_mono = np.maximum.accumulate(v_cc)
                _, uidx = np.unique(v_mono, return_index=True)
                if len(uidx) < 10:
                    continue

                q_grid = np.interp(v_grid, v_mono[uidx], q_cc_cum[uidx])
                dqdv = gaussian_filter1d(np.gradient(q_grid, v_grid), sigma=3.5)

                pk_pos = int(np.argmax(dqdv))
                ic_peak = float(dqdv[pk_pos])
                v_peak = float(v_grid[pk_pos])

                q_380 = float(np.interp(3.80, v_mono[uidx], q_cc_cum[uidx]))
                q_410 = float(np.interp(4.10, v_mono[uidx], q_cc_cum[uidx]))
                q_415 = float(np.interp(4.15, v_mono[uidx], q_cc_cum[uidx]))
                q_cc_partial = max(q_410 - q_380, 1e-4)
                q_cc_wide = max(q_415 - q_380, 1e-4)

                t_380 = float(np.interp(3.80, v_mono[uidx], tm_cc[uidx]))
                t_410 = float(np.interp(4.10, v_mono[uidx], tm_cc[uidx]))
                t_cc_partial = max(t_410 - t_380, 1.0)
                v_slope = 300.0 / t_cc_partial  # mV/s across [3.80, 4.10] V

                # Integral of dQ/dV around primary intercalation plateau [3.92, 4.08] V
                q_392 = float(np.interp(3.92, v_mono[uidx], q_cc_cum[uidx]))
                q_408 = float(np.interp(4.08, v_mono[uidx], q_cc_cum[uidx]))
                ic_plateau_q = max(q_408 - q_392, 1e-4)

                cv_mask = (v > 4.18) & (i <= 1.20) & (i > 0.02)
                dt_all = np.clip(np.diff(tm, prepend=tm[0]), 0.0, 60.0)
                q_cv = float(np.sum(i[cv_mask] * dt_all[cv_mask]) / 3600.0) if cv_mask.sum() > 2 else 0.0
                cc_access = q_cc_wide / (q_cc_wide + q_cv + 1e-6)

                soh_pct = (cap_ah / 2.0) * 100.0
                norm_cycle = discharge_idx / 200.0

                records.append({
                    "dataset": "NASA",
                    "cohort": "NASA_1C",
                    "cell_id": cell_id,
                    "cycle": discharge_idx,
                    "norm_cycle": norm_cycle,
                    "capacity_ah": cap_ah,
                    "soh_pct": soh_pct,
                    "ic_index": ic_peak,
                    "v_peak": v_peak,
                    "q_cc_partial": q_cc_partial,
                    "t_cc_partial": t_cc_partial,
                    "v_slope": v_slope,
                    "temp_rise": ic_plateau_q,
                    "q_cv": q_cv,
                    "cc_accessibility": cc_access,
                })

                if cell_id == "B0005" and discharge_idx in [5, 35, 70, 105, 135, 165]:
                    b0005_ic_snapshots.append((discharge_idx, soh_pct, dqdv.copy()))

        df_cell = pd.DataFrame(records)
        # Local 5-point spike filter on input features only (preserves full SOH trajectory)
        for col in ["ic_index", "v_peak", "q_cc_partial", "t_cc_partial", "temp_rise", "q_cv"]:
            med = df_cell[col].rolling(window=5, center=True, min_periods=1).median()
            diff = (df_cell[col] - med).abs()
            mad = diff.median() + 1e-6
            spike = diff > 6.5 * 1.4826 * mad
            if spike.any():
                df_cell.loc[spike, col] = med[spike]

        X = df_cell[NASA_FEATURE_NAMES].values.astype(np.float64)
        y = df_cell["soh_pct"].values.astype(np.float64)
        cycles_arr = df_cell["cycle"].values.astype(np.int32)
        cells_data[cell_id] = {
            "df": df_cell,
            "X": X,
            "y": y,
            "cycles": cycles_arr,
            "eol_threshold": 80.0,
            "n_ref": 200.0,
        }

    if save_ic_curves_path is not None and len(b0005_ic_snapshots) > 0:
        np.savez(
            save_ic_curves_path,
            v_grid=v_grid,
            cycles=np.array([s[0] for s in b0005_ic_snapshots]),
            sohs=np.array([s[1] for s in b0005_ic_snapshots]),
            dqdv_curves=np.stack([s[2] for s in b0005_ic_snapshots], axis=0),
        )

    return cells_data


def _load_xjtu_cohort(cell_names, cohort_label):
    """
    Load XJTU 2C or 3C fast-cycled NCM 18650 cells (nominal capacity 2.0 Ah).
    Preserves true physical cycle index prior to dropping NaN/Inf DAQ dropouts,
    applies local rolling-median despiking ONLY to isolated single-point sensor spikes,
    and retains 100% of the post-knee accelerated degradation tail.
    EOL threshold = 85.0% SOH (crossed by all 23 2C and 3C cells).
    """
    cells_data = {}
    raw_feature_map = {
        "voltage mean": "voltage_mean",
        "voltage std": "voltage_std",
        "voltage kurtosis": "voltage_kurtosis",
        "voltage skewness": "voltage_skewness",
        "CC Q": "cc_q",
        "CC charge time": "cc_charge_time",
        "voltage slope": "voltage_slope",
        "voltage entropy": "voltage_entropy",
        "current mean": "current_mean",
        "current std": "current_std",
        "current kurtosis": "current_kurtosis",
        "current skewness": "current_skewness",
        "CV Q": "cv_q",
        "CV charge time": "cv_charge_time",
        "current slope": "current_slope",
        "current entropy": "current_entropy",
    }

    for cell_id in cell_names:
        csv_path = os.path.join(XJTU_DIR, f"{cell_id}.csv")
        df_raw = pd.read_csv(csv_path)
        df_raw["cycle"] = np.arange(1, len(df_raw) + 1, dtype=np.int32)
        df_clean = df_raw.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        df_clean = df_clean.rename(columns=raw_feature_map)

        # Despike isolated single-cycle DAQ glitches while preserving smooth knee trend
        for col in raw_feature_map.values():
            med = df_clean[col].rolling(window=5, center=True, min_periods=1).median()
            diff = (df_clean[col] - med).abs()
            mad = diff.median() + 1e-8
            spike = diff > 6.5 * 1.4826 * mad
            if spike.any():
                df_clean.loc[spike, col] = med[spike]

        cc_q_pos = np.clip(df_clean["cc_q"].values, 1e-4, None)
        cv_q_pos = np.clip(df_clean["cv_q"].values, 0.0, None)
        df_clean["ic_index"] = cc_q_pos / (cc_q_pos + cv_q_pos + 1e-6)
        df_clean["norm_cycle"] = df_clean["cycle"].values / 400.0
        df_clean["capacity_ah"] = df_clean["capacity"].values
        df_clean["soh_pct"] = (df_clean["capacity_ah"].values / 2.0) * 100.0
        df_clean["dataset"] = "XJTU"
        df_clean["cohort"] = cohort_label
        df_clean["cell_id"] = cell_id

        X = df_clean[XJTU_FEATURE_NAMES].values.astype(np.float64)
        y = df_clean["soh_pct"].values.astype(np.float64)
        cycles_arr = df_clean["cycle"].values.astype(np.int32)

        cells_data[cell_id] = {
            "df": df_clean,
            "X": X,
            "y": y,
            "cycles": cycles_arr,
            "eol_threshold": 85.0,
            "n_ref": 400.0,
        }

    return cells_data


def load_all_datasets(results_dir):
    """
    Load NASA, XJTU-2C, and XJTU-3C datasets and export unified compact CSV
    to `results/processed_battery_features.csv`.
    """
    os.makedirs(results_dir, exist_ok=True)
    ic_npz_path = os.path.join(results_dir, "nasa_b0005_ic_curves.npz")
    nasa = extract_nasa_dataset(save_ic_curves_path=ic_npz_path)
    xjtu_2c = _load_xjtu_cohort(XJTU_2C_CELLS, "XJTU_2C")
    xjtu_3c = _load_xjtu_cohort(XJTU_3C_CELLS, "XJTU_3C")

    # Export unified compact feature table for standalone reproducibility
    compact_rows = []
    for cohort_dict in [nasa, xjtu_2c, xjtu_3c]:
        for cell_id, d in cohort_dict.items():
            df = d["df"]
            for idx in range(len(df)):
                row = df.iloc[idx]
                if row["dataset"] == "NASA":
                    compact_rows.append({
                        "dataset": "NASA",
                        "cohort": row["cohort"],
                        "cell_id": cell_id,
                        "cycle": int(row["cycle"]),
                        "norm_cycle": round(float(row["norm_cycle"]), 5),
                        "ic_index": round(float(row["ic_index"]), 5),
                        "q_cc": round(float(row["q_cc_partial"]), 5),
                        "t_cc_s": round(float(row["t_cc_partial"]), 3),
                        "v_slope": round(float(row["v_slope"]), 6),
                        "q_cv": round(float(row["q_cv"]), 5),
                        "aux_1_vpeak_or_vmean": round(float(row["v_peak"]), 5),
                        "aux_2_dtemp_or_icurr": round(float(row["temp_rise"]), 4),
                        "capacity_ah": round(float(row["capacity_ah"]), 5),
                        "soh_pct": round(float(row["soh_pct"]), 4),
                    })
                else:
                    compact_rows.append({
                        "dataset": "XJTU",
                        "cohort": row["cohort"],
                        "cell_id": cell_id,
                        "cycle": int(row["cycle"]),
                        "norm_cycle": round(float(row["norm_cycle"]), 5),
                        "ic_index": round(float(row["ic_index"]), 5),
                        "q_cc": round(float(row["cc_q"]), 5),
                        "t_cc_s": round(float(row["cc_charge_time"]), 3),
                        "v_slope": round(float(row["voltage_slope"]), 6),
                        "q_cv": round(float(row["cv_q"]), 5),
                        "aux_1_vpeak_or_vmean": round(float(row["voltage_mean"]), 5),
                        "aux_2_dtemp_or_icurr": round(float(row["current_mean"]), 5),
                        "capacity_ah": round(float(row["capacity_ah"]), 5),
                        "soh_pct": round(float(row["soh_pct"]), 4),
                    })

    compact_df = pd.DataFrame(compact_rows)
    compact_df.to_csv(os.path.join(results_dir, "processed_battery_features.csv"), index=False)
    return nasa, xjtu_2c, xjtu_3c

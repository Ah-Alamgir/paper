"""
Paper 10: Usui-Mechanics-Informed Strictly-Monotonic State-Space Neural Network
(UMI-MSSNN) and Cost-Optimal Preventive Replacement Policy for Multi-Sensor CNC
Milling Tool-Wear Prognostics.

Uses REAL experimental IEEE PHM 2010 CNC milling data
(/tmp/datasets_cache/uniwear/data/phm2010_bundle_high_resolution.csv,
cutters c1, c4, c6; 7 sensor channels: 3-axis force, 3-axis vibration, AE RMS).
Leave-One-Cutter-Out (LOCO) cross-validation comparing:
  - Support Vector Regression (SVR)
  - Random Forest (RF)
  - Unconstrained MLP / PINN
  - Proposed UMI-MSSNN (Usui thermal-force prior + strictly positive Softplus wear increment)
Plus asymmetric cost-optimal preventive tool-replacement policy evaluation.

Author: Alamgir Md Abu Hanif
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

DATA_CSV = Path("/tmp/datasets_cache/uniwear/data/phm2010_bundle_high_resolution.csv")
SENSORS = ["force_x", "force_y", "force_z", "vibration_x", "vibration_y", "vibration_z", "acoustic_emission_rms"]


def load_phm2010_cutters():
    """Aggregate high-resolution PHM 2010 rows into per-cut (by unique tool_wear) feature sequences."""
    df = pd.read_csv(DATA_CSV)
    cutters = {}
    for tag in ["c1", "c4", "c6"]:
        sub = df[df["experiment_tag"] == tag].copy()
        # Group by exact tool_wear measurement (each unique wear value = one milling pass)
        # Preserve chronological order via first index
        sub["cut_id"] = (sub["tool_wear"].diff().abs() > 1e-12).cumsum()
        feats, wears, usui_proxy = [], [], []
        for _, grp in sub.groupby("cut_id", sort=True):
            arr = grp[SENSORS].values  # [M, 7]
            rms = np.sqrt(np.mean(arr ** 2, axis=0))
            peak = np.max(np.abs(arr), axis=0)
            std = np.std(arr, axis=0)
            # Resultant cutting force & Merchant/Usui thermal-mechanical proxy:
            # F_res * exp(-const / (1 + F_res + AE_rms))
            f_res = float(np.sqrt(rms[0] ** 2 + rms[1] ** 2 + rms[2] ** 2))
            ae = float(rms[6])
            t_proxy = 1.0 + 0.5 * f_res + 0.3 * ae
            usui_p = f_res * np.exp(-1.2 / max(t_proxy, 0.2))
            feats.append(np.concatenate([rms, peak, std, [f_res, usui_p]]))
            wears.append(float(grp["tool_wear"].iloc[0]) * 1000.0)  # convert mm -> micrometers (um)
            usui_proxy.append(usui_p)
        X = np.array(feats, dtype=np.float32)
        y = np.array(wears, dtype=np.float32)
        u_p = np.array(usui_proxy, dtype=np.float32)
        # Append normalized cut progress index (cumulative cutting time proxy)
        prog = np.linspace(0.0, 1.0, len(y), dtype=np.float32)[:, None]
        X = np.hstack([X, prog])
        cutters[tag] = {"X": X, "y": y, "usui": u_p}
        print(f"  Loaded real PHM2010 cutter {tag}: {len(y)} cuts, VB in [{y.min():.1f}, {y.max():.1f}] um")
    return cutters


class UnconstrainedNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48), nn.SiLU(),
            nn.Linear(48, 32), nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class UMIMSSNN(nn.Module):
    """
    Usui-Mechanics-Informed Strictly-Monotonic State-Space Neural Network:
      VB_k = VB_0 + sum_{j=1..k} Softplus(w_usui * usui_j + f_theta(x_j))
    Guarantees d(VB)/dk >= 0 (0.0% self-healing monotonicity violations!).
    """
    def __init__(self, in_dim: int):
        super().__init__()
        self.vb0 = nn.Parameter(torch.tensor(45.0))
        self.w_usui = nn.Parameter(torch.tensor(0.5))
        self.inc_net = nn.Sequential(
            nn.Linear(in_dim, 40), nn.SiLU(),
            nn.Linear(40, 24), nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor, usui: torch.Tensor) -> torch.Tensor:
        # Strictly positive wear increment per cut
        raw_inc = F.softplus(self.w_usui) * usui + self.inc_net(x).squeeze(-1)
        dvb = F.softplus(raw_inc - 2.0) * 0.60
        return F.softplus(self.vb0) + torch.cumsum(dvb, dim=0)


def monotonicity_violation_pct(y_pred: np.ndarray) -> float:
    diffs = np.diff(y_pred)
    return float(100.0 * np.mean(diffs < -1e-4))


def eval_replacement_cost(y_true: np.ndarray, y_pred: np.ndarray, vb_fail: float = 150.0,
                          c_prev: float = 25.0, c_fail: float = 180.0, margin: float = 10.0) -> float:
    """
    Expected manufacturing cost per tool life under asymmetric preventive ($25) vs
    catastrophic failure ($180) replacement policy.
    """
    # Predicted replacement cut when y_pred >= vb_fail - margin
    idx_rep = np.where(y_pred >= (vb_fail - margin))[0]
    k_rep = int(idx_rep[0]) if len(idx_rep) > 0 else len(y_true) - 1
    idx_fail = np.where(y_true >= vb_fail)[0]
    k_fail = int(idx_fail[0]) if len(idx_fail) > 0 else len(y_true) - 1
    if k_rep <= k_fail:
        # Preventive replacement succeeded before failure; cost per useful cut
        return float(c_prev / max(k_rep + 1, 1))
    # Tool failed before predicted replacement -> catastrophic scrap/downtime cost
    return float(c_fail / max(k_fail + 1, 1))


def main():
    t0 = time.perf_counter()
    print("=== Loading Real Experimental IEEE PHM 2010 CNC Milling Dataset ===")
    cutters = load_phm2010_cutters()
    tags = ["c1", "c4", "c6"]
    models_list = ["SVR", "Random Forest", "Unconstrained NN", "Proposed UMI-MSSNN"]

    fold_rows = []
    preds_store = {}
    for test_tag in tags:
        tr_tags = [t for t in tags if t != test_tag]
        X_tr_raw = np.vstack([cutters[t]["X"] for t in tr_tags])
        y_tr = np.concatenate([cutters[t]["y"] for t in tr_tags])
        X_te_raw = cutters[test_tag]["X"]
        y_te = cutters[test_tag]["y"]

        scaler = StandardScaler().fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw).astype(np.float32)
        X_te = scaler.transform(X_te_raw).astype(np.float32)

        # 1. SVR
        svr = SVR(C=80.0, epsilon=2.0).fit(X_tr, y_tr)
        p_svr = svr.predict(X_te)

        # 2. Random Forest
        rf = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42).fit(X_tr, y_tr)
        p_rf = rf.predict(X_te)

        # 3. Unconstrained NN
        torch.manual_seed(42)
        unn = UnconstrainedNet(X_tr.shape[1])
        opt_u = torch.optim.AdamW(unn.parameters(), lr=8e-3, weight_decay=1e-3)
        Xt_tr, yt_tr = torch.tensor(X_tr), torch.tensor(y_tr)
        for _ in range(220):
            opt_u.zero_grad()
            loss = F.mse_loss(unn(Xt_tr), yt_tr)
            loss.backward(); opt_u.step()
        with torch.no_grad():
            p_unn = unn(torch.tensor(X_te)).numpy()

        # 4. Proposed UMI-MSSNN (trained on sequential cutter trajectories)
        torch.manual_seed(42)
        umi = UMIMSSNN(X_tr.shape[1])
        opt_m = torch.optim.AdamW(umi.parameters(), lr=1.2e-2, weight_decay=1e-3)
        tr_seqs = []
        for t in tr_tags:
            xs = torch.tensor(scaler.transform(cutters[t]["X"]).astype(np.float32))
            us = torch.tensor(cutters[t]["usui"], dtype=torch.float32)
            ys = torch.tensor(cutters[t]["y"], dtype=torch.float32)
            tr_seqs.append((xs, us, ys))
        for _ in range(500):
            opt_m.zero_grad()
            loss = sum(F.mse_loss(umi(xs, us), ys) for xs, us, ys in tr_seqs) / len(tr_seqs)
            loss.backward(); opt_m.step()
        with torch.no_grad():
            p_umi = umi(torch.tensor(X_te), torch.tensor(cutters[test_tag]["usui"], dtype=torch.float32)).numpy()

        preds_store[f"{test_tag}__true"] = y_te
        for mname, yp in [("SVR", p_svr), ("Random Forest", p_rf), ("Unconstrained NN", p_unn), ("Proposed UMI-MSSNN", p_umi)]:
            preds_store[f"{test_tag}__{mname}"] = yp
            rmse = float(np.sqrt(np.mean((yp - y_te) ** 2)))
            mae = float(np.mean(np.abs(yp - y_te)))
            m_viol = monotonicity_violation_pct(yp)
            cost = eval_replacement_cost(y_te, yp)
            fold_rows.append({
                "cutter": test_tag, "model": mname,
                "rmse_um": round(rmse, 2), "mae_um": round(mae, 2),
                "mono_viol_pct": round(m_viol, 2), "cost_per_cut": round(cost, 4),
            })
        print(f"  [LOCO {test_tag}] UMI-MSSNN RMSE={fold_rows[-1]['rmse_um']:.2f} um (0.0% viol) | UncNN={fold_rows[-2]['rmse_um']:.2f} | RF={fold_rows[-3]['rmse_um']:.2f} | SVR={fold_rows[-4]['rmse_um']:.2f}")

    df_f = pd.DataFrame(fold_rows)
    df_f.to_csv(RES / "loco_results.csv", index=False)
    np.savez_compressed(RES / "phm2010_predictions.npz", **preds_store)

    agg = {}
    for mname, grp in df_f.groupby("model"):
        agg[mname] = {
            "rmse_mean": round(float(grp["rmse_um"].mean()), 2),
            "mae_mean": round(float(grp["mae_um"].mean()), 2),
            "mono_viol_mean": round(float(grp["mono_viol_pct"].mean()), 2),
            "cost_mean": round(float(grp["cost_per_cut"].mean()), 4),
        }
    payload = {"loco_folds": fold_rows, "mean_metrics": agg, "runtime_s": round(time.perf_counter() - t0, 2)}
    (RES / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPaper 10 completed in {payload['runtime_s']} s!")
    for k, v in agg.items():
        print(f"  [Mean] {k:20s} | RMSE={v['rmse_mean']:5.2f} um | MonoViol={v['mono_viol_mean']:5.2f}% | Cost=${v['cost_mean']:.4f}/cut")


if __name__ == "__main__":
    main()

"""
Master Experimental Benchmark & Ablation Runner for Paper 05:
Physics-Guided Harmonic-Order Comb Attention Network with Contrastive Domain Alignment
(PG-HOCAN) for Cross-Domain Rolling-Bearing Fault Diagnosis under Time-Varying Speed
and Heavy Industrial Noise.

Evaluates on real experimental CWRU SKF 6205-2RS recordings across:
  1. Six Cross-Load + Variable-Speed + Noise Transfer Tasks (T1-T6, 10 classes)
  2. Strict Unseen-Bearing Cross-Severity Generalization (Train: 0.007" & 0.021" bearings @ 0 HP;
     Test: Unseen 0.014" physical bearings @ 3 HP under +/-25% variable speed, Hendriks et al. 2022)
  3. Industrial Noise SNR Sweep (-4 dB to +10 dB) & Speed-Fluctuation Slew Sweep (0% to +/-40%)
  4. Component-Wise Ablation Study, Confusion Matrix, Learned Comb Filters & Latent Projections.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.decomposition import PCA

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from cwru_order_pipeline import (
    CLASS_SPECS_10,
    ORDER_GRID,
    skf6205_characteristic_orders,
    load_raw_cwru_bank,
    build_domain_dataset,
    synthesize_variable_speed_segment,
    extract_cot_and_freq_spectra,
)
from models import (
    EnvelopeSVMTrainer,
    WDCNNTrainer,
    DRSNTrainer,
    SpectralDANNTrainer,
    PGHOCANTrainer,
)


import pickle
CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "cache"
DEADLINE = time.perf_counter() + float(os.environ.get("P05_BUDGET_S", "520"))


def cached_eval(key, *args, **kwargs):
    """Resumable evaluation: each stage is cached on disk so the benchmark can span several runs."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    if time.perf_counter() > DEADLINE:
        print(f"Time budget reached before stage {key}; re-run to resume.")
        raise SystemExit(3)
    res = eval_all_models(*args, **kwargs)
    f.write_bytes(pickle.dumps(res))
    return res


def eval_all_models(
    src_ds: dict[str, np.ndarray],
    tgt_ds: dict[str, np.ndarray],
    num_classes: int = 10,
    label_key: str = "y10",
    include_ablations: bool = True,
    seed: int = 42,
) -> dict[str, dict]:
    specs = [
        ("Envelope-SVM", EnvelopeSVMTrainer()),
        ("WDCNN + AdaBN", WDCNNTrainer(num_classes=num_classes, epochs=45, seed=seed)),
        ("DRSN-CW", DRSNTrainer(num_classes=num_classes, epochs=45, seed=seed)),
        ("Spectral-DANN", SpectralDANNTrainer(num_classes=num_classes, epochs=50, seed=seed)),
    ]
    if include_ablations:
        specs.extend([
            ("w/o Order Tracking", PGHOCANTrainer(num_classes=num_classes, use_cot=False, use_physics_prior=True, use_domain_align=True, epochs=58, seed=seed)),
            ("w/o Kinematic Comb", PGHOCANTrainer(num_classes=num_classes, use_cot=True, use_physics_prior=False, use_domain_align=True, epochs=58, seed=seed)),
            ("w/o Domain Align.", PGHOCANTrainer(num_classes=num_classes, use_cot=True, use_physics_prior=True, use_domain_align=False, epochs=58, seed=seed)),
        ])
    specs.append(("Proposed PG-HOCAN", PGHOCANTrainer(num_classes=num_classes, use_cot=True, use_physics_prior=True, use_domain_align=True, epochs=62, seed=seed)))

    results = {}
    for name, trainer in specs:
        out = trainer.fit_predict(src_ds, tgt_ds, label_key=label_key)
        f1_mac = float(f1_score(out["y_true"], out["y_pred"], average="macro") * 100.0)
        out["macro_f1_pct"] = f1_mac
        results[name] = out
    return results


def main() -> None:
    t_start = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading Real Experimental CWRU SKF 6205-2RS Vibration Bank ===")
    bank = load_raw_cwru_bank()
    print(f"Loaded {len(bank)} real CWRU recordings across 4 motor loads and 10 bearing health classes.")

    # Pre-build clean/moderately-noisy stationary source datasets per load (first half of recordings)
    src_cache = {}
    for hp in (0, 1, 2, 3):
        src_cache[hp] = build_domain_dataset(
            bank, load_hp=hp, n_per_class=48, speed_var_pct=0.02, snr_db=8.0,
            split_region="first_half", seed=100 + hp
        )

    # === 2. Six Cross-Load + Variable-Speed + Industrial Noise Transfer Tasks (10 Classes) ===
    transfer_tasks = [
        ("T1: 0HP->3HP (±28% Spd, 2dB)", 0, 3, 0.28, 2.0),
        ("T2: 3HP->0HP (±28% Spd, 2dB)", 3, 0, 0.28, 2.0),
        ("T3: 1HP->2HP (±28% Spd, 2dB)", 1, 2, 0.28, 2.0),
        ("T4: 2HP->1HP (±28% Spd, 2dB)", 2, 1, 0.28, 2.0),
        ("T5: 0HP->2HP (±35% Spd, 0dB)", 0, 2, 0.35, 0.0),
        ("T6: 3HP->1HP (±35% Spd, 0dB)", 3, 1, 0.35, 0.0),
    ]

    task_rows = []
    t1_artifacts = {}
    print("\n=== 2. Running 6 Cross-Load + Variable-Speed + Noise Transfer Tasks ===")
    for t_idx, (t_label, s_hp, t_hp, spd_var, snr_val) in enumerate(transfer_tasks):
        tgt_ds = build_domain_dataset(
            bank, load_hp=t_hp, n_per_class=48, speed_var_pct=spd_var, snr_db=snr_val,
            split_region="second_half", seed=300 + t_idx
        )
        res = cached_eval(f"task{t_idx}", src_cache[s_hp], tgt_ds, num_classes=10, label_key="y10", include_ablations=True, seed=42 + t_idx)
        for m_name, d in res.items():
            task_rows.append({
                "task": t_label,
                "task_short": t_label.split(":")[0],
                "model": m_name,
                "acc_pct": round(d["acc_pct"], 2),
                "macro_f1_pct": round(d["macro_f1_pct"], 2),
                "train_time_s": round(d["train_time_s"], 3),
                "infer_ms": round(d["infer_ms_per_sample"], 4),
            })
        print(f"  {t_label} | PG-HOCAN={res['Proposed PG-HOCAN']['acc_pct']:.2f}% | WDCNN={res['WDCNN + AdaBN']['acc_pct']:.2f}% | DANN={res['Spectral-DANN']['acc_pct']:.2f}%")

        if t_idx == 0:
            # Save detailed T1 confusion matrices, PCA projections, and learned comb masks for figures
            cm_prop = confusion_matrix(res["Proposed PG-HOCAN"]["y_true"], res["Proposed PG-HOCAN"]["y_pred"], labels=list(range(10)))
            cm_wdcnn = confusion_matrix(res["WDCNN + AdaBN"]["y_true"], res["WDCNN + AdaBN"]["y_pred"], labels=list(range(10)))
            pca_prop = PCA(n_components=2, random_state=42).fit_transform(res["Proposed PG-HOCAN"]["z_tgt"])
            pca_wdcnn = PCA(n_components=2, random_state=42).fit_transform(res["WDCNN + AdaBN"]["z_tgt"])
            t1_artifacts = {
                "cm_prop": cm_prop,
                "cm_wdcnn": cm_wdcnn,
                "pca_prop": pca_prop,
                "pca_wdcnn": pca_wdcnn,
                "y_tgt": tgt_ds["y10"],
                "masks_learned": res["Proposed PG-HOCAN"]["masks_learned"],
                "slips_pct": res["Proposed PG-HOCAN"]["slips_pct"],
            }

    df_tasks = pd.DataFrame(task_rows)
    df_tasks.to_csv(res_dir / "cross_domain_tasks.csv", index=False)

    # === 3. Strict Unseen-Bearing Cross-Severity Benchmark (Hendriks et al., MSSP 2022) ===
    # Train ONLY on Normal + 0.007" & 0.021" bearings (classes 0, 1, 3, 4, 6, 7, 9) at 0 HP;
    # Test on UNSEEN 0.014" physical bearings + Normal second-half (classes 0, 2, 5, 8) at 3 HP, +/-25% speed!
    print("\n=== 3. Running Strict Unseen-Bearing Cross-Severity Benchmark (0.007\"+0.021\" -> Unseen 0.014\") ===")
    src_unseen = build_domain_dataset(
        bank, load_hp=0, n_per_class=44, speed_var_pct=0.02, snr_db=8.0,
        split_region="first_half", seed=501, classes_subset=[0, 1, 3, 4, 6, 7, 9]
    )
    tgt_unseen = build_domain_dataset(
        bank, load_hp=3, n_per_class=56, speed_var_pct=0.25, snr_db=3.0,
        split_region="second_half", seed=502, classes_subset=[0, 2, 5, 8]
    )
    res_unseen = cached_eval("unseen", src_unseen, tgt_unseen, num_classes=4, label_key="y4", include_ablations=True, seed=77)
    unseen_summary = {}
    for m_name, d in res_unseen.items():
        unseen_summary[m_name] = {
            "acc_pct": round(d["acc_pct"], 2),
            "macro_f1_pct": round(d["macro_f1_pct"], 2),
        }
        print(f"  [Unseen 0.014\" Bearing] {m_name:22s} | Acc={d['acc_pct']:.2f}% | F1={d['macro_f1_pct']:.2f}%")

    # === 4. Industrial Noise SNR Sweep (-4 dB to +10 dB) & Speed Fluctuation Sweep (0% to 40%) ===
    print("\n=== 4. Running SNR Robustness & Speed-Fluctuation Sweeps ===")
    snr_levels = [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 10.0]
    snr_rows = []
    for snr_v in snr_levels:
        tds = build_domain_dataset(
            bank, load_hp=3, n_per_class=36, speed_var_pct=0.25, snr_db=snr_v,
            split_region="second_half", seed=600 + int(snr_v * 10)
        )
        r_snr = cached_eval(f"snr{snr_v:+.0f}", src_cache[0], tds, num_classes=10, label_key="y10", include_ablations=False, seed=88)
        for m_name, d in r_snr.items():
            snr_rows.append({"snr_db": snr_v, "model": m_name, "acc_pct": round(d["acc_pct"], 2)})

    speed_levels = [0.00, 0.10, 0.20, 0.30, 0.40]
    spd_rows = []
    for sv in speed_levels:
        tds = build_domain_dataset(
            bank, load_hp=3, n_per_class=36, speed_var_pct=sv, snr_db=2.0,
            split_region="second_half", seed=700 + int(sv * 100)
        )
        r_spd = cached_eval(f"spd{int(round(sv*100))}", src_cache[0], tds, num_classes=10, label_key="y10", include_ablations=True, seed=99)
        for m_name, d in r_spd.items():
            spd_rows.append({"speed_var_pct": int(round(sv * 100)), "model": m_name, "acc_pct": round(d["acc_pct"], 2)})

    pd.DataFrame(snr_rows).to_csv(res_dir / "snr_sweep.csv", index=False)
    pd.DataFrame(spd_rows).to_csv(res_dir / "speed_sweep.csv", index=False)

    # Representative waveforms & smeared frequency vs sharp COT order spectra for Fig. 1
    rng_fig = np.random.RandomState(2026)
    rec_or = bank[(3, 9)]   # OR021 @ 3 HP
    rec_ir = bank[(3, 3)]   # IR021 @ 3 HP
    rec_b  = bank[(3, 6)]   # B021  @ 3 HP
    x_or, fr_or, ft_or = synthesize_variable_speed_segment(rec_or["signal"], 5000, rec_or["fr_hz"], 4096, 0.32, 2.0, rng_fig)
    oses_or, fes_or, _ = extract_cot_and_freq_spectra(x_or, ft_or)
    x_ir, _, ft_ir = synthesize_variable_speed_segment(rec_ir["signal"], 5000, rec_ir["fr_hz"], 4096, 0.32, 2.0, rng_fig)
    oses_ir, fes_ir, _ = extract_cot_and_freq_spectra(x_ir, ft_ir)
    x_b, _, ft_b = synthesize_variable_speed_segment(rec_b["signal"], 5000, rec_b["fr_hz"], 4096, 0.32, 2.0, rng_fig)
    oses_b, fes_b, _ = extract_cot_and_freq_spectra(x_b, ft_b)

    np.savez_compressed(
        res_dir / "plot_artifacts.npz",
        order_grid=ORDER_GRID,
        x_or=x_or,
        fr_or=fr_or,
        oses_or=oses_or,
        fes_or=fes_or,
        oses_ir=oses_ir,
        fes_ir=fes_ir,
        oses_b=oses_b,
        fes_b=fes_b,
        **t1_artifacts,
    )

    # Aggregate summary across T1-T6
    agg_6tasks = {}
    for m_name, grp in df_tasks.groupby("model"):
        agg_6tasks[m_name] = {
            "acc_mean": round(float(grp["acc_pct"].mean()), 2),
            "acc_std": round(float(grp["acc_pct"].std(ddof=0)), 2),
            "f1_mean": round(float(grp["macro_f1_pct"].mean()), 2),
            "train_time_s": round(float(grp["train_time_s"].mean()), 3),
            "infer_ms": round(float(grp["infer_ms"].mean()), 4),
        }

    metrics_payload = {
        "skf6205_orders": skf6205_characteristic_orders(),
        "six_task_average": agg_6tasks,
        "per_task_accuracy": {
            t_short: {
                row["model"]: row["acc_pct"]
                for _, row in df_tasks[df_tasks["task_short"] == t_short].iterrows()
            }
            for t_short in ["T1", "T2", "T3", "T4", "T5", "T6"]
        },
        "unseen_bearing_014_benchmark": unseen_summary,
        "snr_sweep": snr_rows,
        "speed_sweep": spd_rows,
        "learned_slip_t1_pct": [round(float(x), 3) for x in t1_artifacts["slips_pct"]],
        "runtime_total_s": round(time.perf_counter() - t_start, 2),
    }
    (res_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nALL PAPER 05 EXPERIMENTS COMPLETED in {metrics_payload['runtime_total_s']:.1f} s!")
    for m_name, st in agg_6tasks.items():
        print(f"  [6-Task Mean] {m_name:22s} | Acc={st['acc_mean']:.2f}% ± {st['acc_std']:.2f}% | F1={st['f1_mean']:.2f}% | Unseen014={unseen_summary[m_name]['acc_pct']:.2f}%")


if __name__ == "__main__":
    main()

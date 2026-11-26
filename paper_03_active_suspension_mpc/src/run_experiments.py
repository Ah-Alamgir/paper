"""
Master Experimental Benchmark Suite for Paper 03:
Delay-Compensated Adaptive Preview Model Predictive Control (DC-APMPC) for
4-DOF Nonlinear Half-Car Active Suspension.

Executes all standardized scenarios deterministically (seed=42) on the 1000 Hz
RK4 nonlinear truth plant and exports exact numerical metrics to:
  - results/metrics.json
  - results/scenario1_bump.csv
  - results/scenario2_iso_roads.csv
  - results/scenario3_delay_sweep.csv
  - results/ablation_study.csv
  - results/plot_traces.npz

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

from plant_and_roads import (
    VehicleParams,
    get_payload_config,
    SpatialRoadProfile,
    ForwardLiDARPreviewSensor,
    rk4_step,
    plant_derivatives,
    iso2631_wk_filter,
)
from controllers import (
    PassiveController,
    SkyhookController,
    LQRController,
    UnifiedPreviewMPC,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_controller(name: str, base_params: VehicleParams, tau_d_est: float = 0.030):
    """Instantiate standardized baseline, ablation, or proposed controller."""
    if name == "Passive":
        return PassiveController()
    if name == "Skyhook":
        return SkyhookController(base_params)
    if name == "LQR":
        return LQRController(base_params)
    if name == "Nominal Preview-MPC":
        return UnifiedPreviewMPC(
            base_params,
            tau_d_est=0.0,
            use_delay_comp=False,
            use_mass_adapt=False,
            use_cov_preview=False,
        )
    if name == "w/o Delay Augmentation":
        return UnifiedPreviewMPC(
            base_params,
            tau_d_est=0.0,
            use_delay_comp=False,
            use_mass_adapt=True,
            use_cov_preview=True,
        )
    if name == "w/o Online Mass Adaptation":
        return UnifiedPreviewMPC(
            base_params,
            tau_d_est=tau_d_est,
            use_delay_comp=True,
            use_mass_adapt=False,
            use_cov_preview=True,
        )
    if name == "w/o Cov-Weighted Preview":
        return UnifiedPreviewMPC(
            base_params,
            tau_d_est=tau_d_est,
            use_delay_comp=True,
            use_mass_adapt=True,
            use_cov_preview=False,
        )
    if name == "DC-APMPC":
        return UnifiedPreviewMPC(
            base_params,
            tau_d_est=tau_d_est,
            use_delay_comp=True,
            use_mass_adapt=True,
            use_cov_preview=True,
        )
    raise ValueError(f"Unknown controller: {name}")


def simulate_closed_loop(
    ctrl_name: str,
    road: SpatialRoadProfile,
    V: float,
    T_sim: float,
    payload_mode: str = "laden",
    tau_d: float = 0.030,
    tau_d_est: float | None = None,
    snr_db: float | None = 10.0,
    sigma_v0_override: float | None = None,
    eval_start_s: float = 1.0,
    seed: int = 42,
    save_traces: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """
    Run 1000 Hz RK4 closed-loop nonlinear truth simulation with 100 Hz controller updates.
    Supports fixed payload ('unladen', 'nominal', 'laden') or mid-run payload transition
    ('step_580_to_960' shifting at t = 5.0 s).
    """
    dt = 0.001
    Ts = 0.010
    sub_steps = int(round(Ts / dt))
    N_ctrl = int(round(T_sim / Ts))
    N_sim = N_ctrl * sub_steps

    if tau_d_est is None:
        tau_d_est = tau_d

    if payload_mode == "step_580_to_960":
        ms0, dcg0, Iyy0 = get_payload_config("unladen")
    else:
        ms0, dcg0, Iyy0 = get_payload_config(payload_mode)

    plant_p = VehicleParams(ms=ms0, delta_cg=dcg0, Iyy=Iyy0, tau_d=tau_d)
    nom_p = VehicleParams()
    ctrl = make_controller(ctrl_name, nom_p, tau_d_est=tau_d_est)
    ctrl.reset()

    lidar = ForwardLiDARPreviewSensor(
        road=road,
        V=V,
        Ts=Ts,
        Np=20,
        wheelbase=plant_p.wheelbase,
        snr_db=snr_db,
        sigma_v0_override=sigma_v0_override,
        seed=seed + 1000,
    )
    rng_imu = np.random.default_rng(seed + 2000)

    delay_sub = int(round(tau_d / dt))
    u_delay_line = np.zeros((max(1, delay_sub), 2))

    # Precompute exact 1000 Hz road disturbances along trajectory (major speedup!)
    t_sim_grid = np.arange(N_sim + 1) * dt
    zf_all, dzf_all = road.eval_at_x(V * t_sim_grid, V)
    zr_all, dzr_all = road.eval_at_x(V * t_sim_grid - plant_p.wheelbase, V)
    w_all = np.column_stack([zf_all, dzf_all, zr_all, dzr_all])
    w_mid = 0.5 * (w_all[:-1] + w_all[1:])

    x = np.zeros(10)
    _, aux = plant_derivatives(x, np.zeros(2), w_all[0], plant_p)

    # Recording arrays at 1000 Hz
    acc_cg = np.zeros(N_sim)
    acc_o = np.zeros(N_sim)
    acc_th = np.zeros(N_sim)
    dz_f = np.zeros(N_sim)
    dz_r = np.zeros(N_sim)
    dtlr_f = np.zeros(N_sim)
    dtlr_r = np.zeros(N_sim)
    u_act_f = np.zeros(N_sim)
    u_act_r = np.zeros(N_sim)
    u_cmd_f = np.zeros(N_sim)
    u_cmd_r = np.zeros(N_sim)
    p_elec = np.zeros(N_sim)

    # Recording arrays at 100 Hz
    solve_ms = np.zeros(N_ctrl)
    ms_true_hist = np.zeros(N_ctrl)
    ms_hat_hist = np.zeros(N_ctrl)
    dcg_true_hist = np.zeros(N_ctrl)
    dcg_hat_hist = np.zeros(N_ctrl)
    Iyy_true_hist = np.zeros(N_ctrl)
    Iyy_hat_hist = np.zeros(N_ctrl)
    lam_m_hist = np.ones(N_ctrl)

    ms_lo, dcg_lo, Iyy_lo = get_payload_config("unladen")
    ms_hi, dcg_hi, Iyy_hi = get_payload_config("laden")

    for k in range(N_ctrl):
        t_k = k * Ts

        # Mid-run payload transition (580 kg -> 960 kg rapid ramp over [5.0, 5.25] s)
        if payload_mode == "step_580_to_960":
            alpha_p = float(np.clip((t_k - 5.0) / 0.25, 0.0, 1.0))
            plant_p.ms = (1.0 - alpha_p) * ms_lo + alpha_p * ms_hi
            plant_p.delta_cg = (1.0 - alpha_p) * dcg_lo + alpha_p * dcg_hi
            plant_p.Iyy = (1.0 - alpha_p) * Iyy_lo + alpha_p * Iyy_hi

        ms_true_hist[k] = plant_p.ms
        dcg_true_hist[k] = plant_p.delta_cg
        Iyy_true_hist[k] = plant_p.Iyy

        w_raw, vf, vr = lidar.get_preview(t_k)
        imu_meas = (
            aux["ddz_o"] + rng_imu.normal(0.0, 0.020),
            aux["ddth"] + rng_imu.normal(0.0, 0.025),
            aux["dz_f"] + rng_imu.normal(0.0, 0.0002),
            aux["ddz_f"] + rng_imu.normal(0.0, 0.0030),
            aux["dz_r"] + rng_imu.normal(0.0, 0.0002),
            aux["ddz_r"] + rng_imu.normal(0.0, 0.0030),
        )
        # Mild state feedback sensor noise on chassis/wheel measurements
        x_meas = x.copy()
        x_meas[0] += rng_imu.normal(0.0, 0.0003)
        x_meas[1] += rng_imu.normal(0.0, 0.004)
        x_meas[2] += rng_imu.normal(0.0, 0.0002)
        x_meas[3] += rng_imu.normal(0.0, 0.003)

        u_cmd, t_ms, est_tuple = ctrl.compute_control(
            x_meas, imu_meas, w_raw, vf, vr, road.road_sigma
        )
        solve_ms[k] = t_ms
        ms_hat_hist[k], dcg_hat_hist[k], Iyy_hat_hist[k] = est_tuple
        if hasattr(ctrl, "estimator"):
            lam_m_hist[k] = ctrl.estimator.last_lambda_m

        for s in range(sub_steps):
            idx = k * sub_steps + s
            if delay_sub > 0:
                u_del = u_delay_line[0].copy()
                if delay_sub > 1:
                    u_delay_line[:-1] = u_delay_line[1:]
                u_delay_line[-1] = u_cmd
            else:
                u_del = u_cmd

            x, aux = rk4_step(
                x, dt, u_del, u_del, u_del, w_all[idx], w_mid[idx], w_all[idx + 1], plant_p
            )

            acc_cg[idx] = aux["ddz_cg"]
            acc_o[idx] = aux["ddz_o"]
            acc_th[idx] = aux["ddth"]
            dz_f[idx] = aux["dz_f"]
            dz_r[idx] = aux["dz_r"]
            dtlr_f[idx] = aux["ft_f_dyn"] / aux["f_stat_f"]
            dtlr_r[idx] = aux["ft_r_dyn"] / aux["f_stat_r"]
            u_act_f[idx] = x[8]
            u_act_r[idx] = x[9]
            u_cmd_f[idx] = u_cmd[0]
            u_cmd_r[idx] = u_cmd[1]

            # Electrical/hydraulic actuator input power [W]
            pf = max(0.0, x[8] * aux["ddz_f"] / plant_p.eta_act) + plant_p.r_loss * (x[8] ** 2)
            pr = max(0.0, x[9] * aux["ddz_r"] / plant_p.eta_act) + plant_p.r_loss * (x[9] ** 2)
            p_elec[idx] = pf + pr

    i0 = int(round(eval_start_s / dt))
    acc_wz_full = iso2631_wk_filter(acc_cg, fs=1000.0)

    sl = slice(i0, N_sim)
    awz_rms = float(np.sqrt(np.mean(acc_wz_full[sl] ** 2)))
    az_rms = float(np.sqrt(np.mean(acc_cg[sl] ** 2)))
    az_peak = float(np.max(np.abs(acc_cg[sl])))
    pitch_rms = float(np.sqrt(np.mean(acc_th[sl] ** 2)))
    pitch_peak = float(np.max(np.abs(acc_th[sl])))
    dtlr_f_rms = float(np.sqrt(np.mean(dtlr_f[sl] ** 2)))
    dtlr_r_rms = float(np.sqrt(np.mean(dtlr_r[sl] ** 2)))
    dtlr_mean_rms = 0.5 * (dtlr_f_rms + dtlr_r_rms)
    peak_dz_f_mm = float(np.max(np.abs(dz_f[sl])) * 1000.0)
    peak_dz_r_mm = float(np.max(np.abs(dz_r[sl])) * 1000.0)
    peak_dz_mm = max(peak_dz_f_mm, peak_dz_r_mm)
    rattle_viol_pct = float(
        100.0 * np.mean((np.abs(dz_f[sl]) > plant_p.z_max) | (np.abs(dz_r[sl]) > plant_p.z_max))
    )
    mean_power_w = float(np.mean(p_elec[sl]))
    rms_u_n = float(np.sqrt(0.5 * (np.mean(u_act_f[sl] ** 2) + np.mean(u_act_r[sl] ** 2))))
    peak_u_n = float(max(np.max(np.abs(u_act_f[sl])), np.max(np.abs(u_act_r[sl]))))

    # Skip step 0 cold-cache JIT overhead
    qp_slice = solve_ms[5:] if len(solve_ms) > 5 else solve_ms
    qp_mean_ms = float(np.mean(qp_slice))
    qp_p95_ms = float(np.percentile(qp_slice, 95))
    qp_p99_ms = float(np.percentile(qp_slice, 99))
    qp_max_ms = float(np.max(qp_slice))

    metrics = {
        "controller": ctrl_name,
        "awz_rms_ms2": round(awz_rms, 4),
        "az_rms_ms2": round(az_rms, 4),
        "az_peak_ms2": round(az_peak, 4),
        "pitch_acc_rms_rads2": round(pitch_rms, 4),
        "pitch_acc_peak_rads2": round(pitch_peak, 4),
        "dtlr_front_rms": round(dtlr_f_rms, 4),
        "dtlr_rear_rms": round(dtlr_r_rms, 4),
        "dtlr_avg_rms": round(dtlr_mean_rms, 4),
        "peak_dz_front_mm": round(peak_dz_f_mm, 2),
        "peak_dz_rear_mm": round(peak_dz_r_mm, 2),
        "peak_rattle_mm": round(peak_dz_mm, 2),
        "rattle_violation_pct": round(rattle_viol_pct, 3),
        "mean_power_W": round(mean_power_w, 2),
        "rms_force_N": round(rms_u_n, 1),
        "peak_force_N": round(peak_u_n, 1),
        "qp_mean_ms": round(qp_mean_ms, 4),
        "qp_p95_ms": round(qp_p95_ms, 4),
        "qp_p99_ms": round(qp_p99_ms, 4),
        "qp_max_ms": round(qp_max_ms, 4),
        "final_ms_hat_kg": round(float(ms_hat_hist[-1]), 2),
        "final_Iyy_hat_kgm2": round(float(Iyy_hat_hist[-1]), 2),
    }

    traces = {}
    if save_traces:
        traces = {
            "t_sim": t_sim_grid[:-1],
            "t_ctrl": np.arange(N_ctrl) * Ts,
            "zf_road": zf_all[:-1],
            "zr_road": zr_all[:-1],
            "acc_cg": acc_cg,
            "acc_wz": acc_wz_full,
            "acc_th": acc_th,
            "dz_f": dz_f,
            "dz_r": dz_r,
            "dtlr_f": dtlr_f,
            "dtlr_r": dtlr_r,
            "u_act_f": u_act_f,
            "u_act_r": u_act_r,
            "u_cmd_f": u_cmd_f,
            "u_cmd_r": u_cmd_r,
            "solve_ms": solve_ms,
            "ms_true": ms_true_hist,
            "ms_hat": ms_hat_hist,
            "dcg_true": dcg_true_hist,
            "dcg_hat": dcg_hat_hist,
            "Iyy_true": Iyy_true_hist,
            "Iyy_hat": Iyy_hat_hist,
            "lam_m": lam_m_hist,
        }
    return metrics, traces


def main() -> None:
    t_start_total = time.perf_counter()
    np.random.seed(42)
    print("=" * 78)
    print("Paper 03 Benchmark Suite: DC-APMPC for 4-DOF Nonlinear Half-Car Suspension")
    print("=" * 78)

    main_controllers = [
        "Passive",
        "Skyhook",
        "LQR",
        "Nominal Preview-MPC",
        "DC-APMPC",
    ]
    all_controllers_with_ablation = [
        "Passive",
        "Skyhook",
        "LQR",
        "Nominal Preview-MPC",
        "w/o Delay Augmentation",
        "w/o Online Mass Adaptation",
        "w/o Cov-Weighted Preview",
        "DC-APMPC",
    ]

    npz_store: dict[str, np.ndarray] = {}
    summary_json: dict[str, object] = {}

    # -------------------------------------------------------------------------
    # 0. Online Parameter Estimator Mid-Run Step Tracking (580 kg -> 960 kg)
    # -------------------------------------------------------------------------
    print("\n[1/5] Running Online DFF-RLS Parameter Estimator Convergence Test (580 -> 960 kg)...")
    road_est = SpatialRoadProfile.iso8608("C", total_length=260.0, seed=42)
    est_metrics, est_traces = simulate_closed_loop(
        "DC-APMPC",
        road=road_est,
        V=20.0,
        T_sim=11.0,
        payload_mode="step_580_to_960",
        tau_d=0.030,
        snr_db=10.0,
        eval_start_s=1.0,
        seed=42,
        save_traces=True,
    )
    t_c = est_traces["t_ctrl"]
    ms_err_pre = np.abs(est_traces["ms_hat"][(t_c >= 2.5) & (t_c < 4.9)] - 580.0)
    ms_err_post = np.abs(est_traces["ms_hat"][t_c >= 7.5] - 960.0)
    iyy_err_post = np.abs(est_traces["Iyy_hat"][t_c >= 7.5] - 1580.0)
    dcg_err_post = np.abs(est_traces["dcg_hat"][t_c >= 7.5] - (-0.14))

    # 5% band settling time after step initiation at t = 5.0 s
    post_mask = t_c >= 5.0
    t_post = t_c[post_mask]
    within_5pct = np.abs(est_traces["ms_hat"][post_mask] - 960.0) <= (0.05 * 960.0)
    # Find earliest index after which it stays within 5%
    settle_s = 2.0
    for idx_s in range(len(within_5pct)):
        if np.all(within_5pct[idx_s:]):
            settle_s = float(t_post[idx_s] - 5.0)
            break

    summary_json["estimator_convergence"] = {
        "pre_step_true_ms_kg": 580.0,
        "post_step_true_ms_kg": 960.0,
        "pre_step_mae_ms_kg": round(float(np.mean(ms_err_pre)), 2),
        "post_step_mae_ms_kg": round(float(np.mean(ms_err_post)), 2),
        "post_step_rel_err_ms_pct": round(float(100.0 * np.mean(ms_err_post) / 960.0), 2),
        "post_step_mae_Iyy_kgm2": round(float(np.mean(iyy_err_post)), 2),
        "post_step_rel_err_Iyy_pct": round(float(100.0 * np.mean(iyy_err_post) / 1580.0), 2),
        "post_step_mae_dcg_m": round(float(np.mean(dcg_err_post)), 4),
        "settling_time_5pct_s": round(settle_s, 2),
        "step_transition_metrics": est_metrics,
    }
    for k_tr in ["t_ctrl", "ms_true", "ms_hat", "Iyy_true", "Iyy_hat", "dcg_true", "dcg_hat", "lam_m"]:
        npz_store[f"est_{k_tr}"] = est_traces[k_tr]
    print(
        f"  -> Pre-step MAE: {np.mean(ms_err_pre):.2f} kg | Post-step MAE: {np.mean(ms_err_post):.2f} kg "
        f"({100*np.mean(ms_err_post)/960:.2f}%) | 5% Settling Time: {settle_s:.2f} s"
    )

    # -------------------------------------------------------------------------
    # 1. Scenario 1: Rounded Dual-Axle Speed Bump (h = 0.07 m, V = 35 km/h = 9.722 m/s)
    #    under Laden Payload (+28% mass = 960 kg) & 30 ms Actuator Delay
    # -------------------------------------------------------------------------
    print("\n[2/5] Running Scenario 1: Rounded Speed Bump (h=0.07 m, V=35 km/h, Laden 960 kg, tau_d=30 ms)...")
    V_bump = 35.0 / 3.6  # 9.7222 m/s
    # Approach road has gentle urban asphalt texture (ISO Class B) before 70 mm cosine speed bump at x = 24 m
    road_approach = SpatialRoadProfile.iso8608("B", total_length=75.0, dx=0.002, seed=101)
    x_b = road_approach.x_grid
    z_b = road_approach.z_grid * np.clip(1.0 - (x_b - 21.5) / 1.5, 0.0, 1.0)
    x_bump_start = 24.0
    bump_len = 1.45
    mask_b = (x_b >= x_bump_start) & (x_b <= x_bump_start + bump_len)
    z_b[mask_b] += 0.5 * 0.070 * (1.0 - np.cos(2.0 * np.pi * (x_b[mask_b] - x_bump_start) / bump_len))
    road_bump = SpatialRoadProfile(x_b, z_b, road_sigma=0.024)

    scen1_rows = []
    # Evaluate window covering bump encounter & ring-down: t in [2.35, 4.80] s (x = 22.8 m to 46.7 m)
    for cname in all_controllers_with_ablation:
        m_b, tr_b = simulate_closed_loop(
            cname,
            road=road_bump,
            V=V_bump,
            T_sim=4.9,
            payload_mode="laden",
            tau_d=0.030,
            sigma_v0_override=0.0045,  # 4.5 mm LiDAR noise
            eval_start_s=2.35,
            seed=101,
            save_traces=(cname in main_controllers),
        )
        scen1_rows.append(m_b)
        print(
            f"  {cname:26s} | awz={m_b['awz_rms_ms2']:.3f} | pk_az={m_b['az_peak_ms2']:.2f} | "
            f"th_rms={m_b['pitch_acc_rms_rads2']:.3f} | pk_dz={m_b['peak_rattle_mm']:.1f} mm"
        )
        if cname in main_controllers:
            slug = cname.lower().replace(" ", "_").replace("-", "_")
            if "bump_t_sim" not in npz_store:
                npz_store["bump_t_sim"] = tr_b["t_sim"]
                npz_store["bump_zf_road"] = tr_b["zf_road"]
                npz_store["bump_zr_road"] = tr_b["zr_road"]
            for field in ["acc_cg", "acc_th", "dz_f", "dz_r", "u_act_f", "u_act_r", "u_cmd_f"]:
                npz_store[f"bump_{slug}_{field}"] = tr_b[field]

    df_s1 = pd.DataFrame(scen1_rows)
    df_s1.to_csv(RESULTS_DIR / "scenario1_bump.csv", index=False)
    summary_json["scenario1_speed_bump"] = scen1_rows

    # -------------------------------------------------------------------------
    # 2. Scenario 2: Stochastic ISO 8608 Class C (V=72 km/h) & Class D (V=54 km/h)
    #    with Noisy LiDAR Preview (SNR=10 dB), 30 ms Delay, Laden & Step Payload
    # -------------------------------------------------------------------------
    print("\n[3/5] Running Scenario 2: Stochastic ISO 8608 Class C & Class D + Ablation + Multi-Road/Payload...")
    road_c = SpatialRoadProfile.iso8608("C", total_length=250.0, seed=42)
    road_d = SpatialRoadProfile.iso8608("D", total_length=200.0, seed=43)
    road_b = SpatialRoadProfile.iso8608("B", total_length=290.0, seed=41)

    scen2_c_laden = []
    for cname in all_controllers_with_ablation:
        m_c, tr_c = simulate_closed_loop(
            cname,
            road=road_c,
            V=20.0,
            T_sim=10.5,
            payload_mode="laden",
            tau_d=0.030,
            snr_db=10.0,
            eval_start_s=1.5,
            seed=42,
            save_traces=True,
        )
        scen2_c_laden.append(m_c)
        print(
            f"  [Class C Laden] {cname:26s} | awz={m_c['awz_rms_ms2']:.3f} | th={m_c['pitch_acc_rms_rads2']:.3f} | "
            f"DTLR={m_c['dtlr_avg_rms']:.3f} | pk_dz={m_c['peak_rattle_mm']:.1f} mm | P={m_c['mean_power_W']:.1f} W | "
            f"t_qp={m_c['qp_mean_ms']:.3f} ms"
        )
        slug = cname.lower().replace(" ", "_").replace("/", "").replace("-", "_")
        npz_store[f"qp_times_{slug}"] = tr_c["solve_ms"][5:]
        if cname in main_controllers:
            # Compute Welch PSD of heave and pitch accelerations (fs = 1000 Hz)
            f_psd, psd_z = signal.welch(tr_c["acc_cg"][1500:], fs=1000.0, nperseg=2048, noverlap=1024)
            _, psd_th = signal.welch(tr_c["acc_th"][1500:], fs=1000.0, nperseg=2048, noverlap=1024)
            npz_store["psd_freq_hz"] = f_psd
            npz_store[f"psd_heave_{slug}"] = psd_z
            npz_store[f"psd_pitch_{slug}"] = psd_th

    # ISO Class D (V = 15 m/s = 54 km/h, Laden 960 kg, tau_d = 30 ms, SNR = 10 dB)
    scen2_d_laden = []
    for cname in all_controllers_with_ablation:
        m_d, _ = simulate_closed_loop(
            cname,
            road=road_d,
            V=15.0,
            T_sim=10.5,
            payload_mode="laden",
            tau_d=0.030,
            snr_db=10.0,
            eval_start_s=1.5,
            seed=43,
            save_traces=False,
        )
        scen2_d_laden.append(m_d)
        print(
            f"  [Class D Laden] {cname:26s} | awz={m_d['awz_rms_ms2']:.3f} | th={m_d['pitch_acc_rms_rads2']:.3f} | "
            f"DTLR={m_d['dtlr_avg_rms']:.3f} | pk_dz={m_d['peak_rattle_mm']:.1f} mm"
        )

    # ISO Class C with Mid-Run Step Payload Shift (580 -> 960 kg) across main controllers
    scen2_c_step = []
    for cname in main_controllers:
        m_st, _ = simulate_closed_loop(
            cname,
            road=road_est,
            V=20.0,
            T_sim=11.0,
            payload_mode="step_580_to_960",
            tau_d=0.030,
            snr_db=10.0,
            eval_start_s=1.5,
            seed=42,
            save_traces=False,
        )
        scen2_c_step.append(m_st)

    # Multi-criteria matrix across ISO Class B (25 m/s), Class C (20 m/s), Class D (15 m/s) x {unladen, nominal, laden}
    multi_matrix_rows = []
    road_specs = [
        ("B", road_b, 25.0),
        ("C", road_c, 20.0),
        ("D", road_d, 15.0),
    ]
    for r_cls, r_obj, r_vel in road_specs:
        for p_state in ["unladen", "nominal", "laden"]:
            for cname in main_controllers:
                m_mc, _ = simulate_closed_loop(
                    cname,
                    road=r_obj,
                    V=r_vel,
                    T_sim=8.0,
                    payload_mode=p_state,
                    tau_d=0.030,
                    snr_db=10.0,
                    eval_start_s=1.5,
                    seed=42,
                    save_traces=False,
                )
                row_mc = {"iso_class": r_cls, "speed_ms": r_vel, "payload": p_state, **m_mc}
                multi_matrix_rows.append(row_mc)

    df_s2 = pd.DataFrame(multi_matrix_rows)
    df_s2.to_csv(RESULTS_DIR / "scenario2_iso_roads.csv", index=False)

    ablation_names = [
        "DC-APMPC",
        "w/o Delay Augmentation",
        "w/o Online Mass Adaptation",
        "w/o Cov-Weighted Preview",
        "Nominal Preview-MPC",
    ]
    ablation_c = [r for r in scen2_c_laden if r["controller"] in ablation_names]
    ablation_d = [r for r in scen2_d_laden if r["controller"] in ablation_names]
    ablation_b = [r for r in scen1_rows if r["controller"] in ablation_names]
    df_abl = pd.DataFrame(
        [{"scenario": "ISO_Class_C_Laden", **r} for r in ablation_c]
        + [{"scenario": "ISO_Class_D_Laden", **r} for r in ablation_d]
        + [{"scenario": "Speed_Bump_Laden", **r} for r in ablation_b]
    )
    df_abl.to_csv(RESULTS_DIR / "ablation_study.csv", index=False)

    summary_json["scenario2_iso_class_c_laden"] = scen2_c_laden
    summary_json["scenario2_iso_class_d_laden"] = scen2_d_laden
    summary_json["scenario2_iso_class_c_step_payload"] = scen2_c_step
    summary_json["scenario2_multi_road_payload_matrix"] = multi_matrix_rows

    # -------------------------------------------------------------------------
    # 3. Scenario 3: Actuator Delay Sweep (0-50 ms) & 2D Delay x LiDAR Noise Grid
    # -------------------------------------------------------------------------
    print("\n[4/5] Running Scenario 3: Delay Sweep (0-50 ms) & 2D LiDAR Noise Sensitivity Grid...")
    delay_ms_list = [0, 10, 15, 20, 25, 30, 35, 40, 50]
    delay_sweep_rows = []
    for d_ms in delay_ms_list:
        tau_val = d_ms / 1000.0
        for cname in main_controllers:
            m_ds, _ = simulate_closed_loop(
                cname,
                road=road_c,
                V=20.0,
                T_sim=7.5,
                payload_mode="laden",
                tau_d=tau_val,
                tau_d_est=tau_val,
                snr_db=10.0,
                eval_start_s=1.5,
                seed=42,
                save_traces=False,
            )
            delay_sweep_rows.append({"delay_ms": d_ms, **m_ds})
        # Also test DC-APMPC with +/- 5 ms delay-mismatch (assuming fixed 30 ms when true is d_ms)
        m_mis, _ = simulate_closed_loop(
            "DC-APMPC",
            road=road_c,
            V=20.0,
            T_sim=7.5,
            payload_mode="laden",
            tau_d=tau_val,
            tau_d_est=0.030,
            snr_db=10.0,
            eval_start_s=1.5,
            seed=42,
            save_traces=False,
        )
        m_mis["controller"] = "DC-APMPC (Fixed 30ms Model)"
        delay_sweep_rows.append({"delay_ms": d_ms, **m_mis})

    df_s3 = pd.DataFrame(delay_sweep_rows)
    df_s3.to_csv(RESULTS_DIR / "scenario3_delay_sweep.csv", index=False)

    # 2D Robustness Heatmap: tau_d in {0, 10, 20, 30, 40, 50} ms x sigma_v in {0, 3, 6, 9, 12, 15} mm
    grid_delays_ms = [0, 10, 20, 30, 40, 50]
    grid_noise_mm = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]
    heat_nom = np.zeros((len(grid_noise_mm), len(grid_delays_ms)))
    heat_dc = np.zeros((len(grid_noise_mm), len(grid_delays_ms)))

    for i_n, sig_mm in enumerate(grid_noise_mm):
        for j_d, d_ms in enumerate(grid_delays_ms):
            tau_val = d_ms / 1000.0
            sig_m = sig_mm / 1000.0
            m_n, _ = simulate_closed_loop(
                "Nominal Preview-MPC",
                road=road_c,
                V=20.0,
                T_sim=6.5,
                payload_mode="laden",
                tau_d=tau_val,
                snr_db=None,
                sigma_v0_override=sig_m,
                eval_start_s=1.5,
                seed=42,
                save_traces=False,
            )
            m_p, _ = simulate_closed_loop(
                "DC-APMPC",
                road=road_c,
                V=20.0,
                T_sim=6.5,
                payload_mode="laden",
                tau_d=tau_val,
                tau_d_est=tau_val,
                snr_db=None,
                sigma_v0_override=sig_m,
                eval_start_s=1.5,
                seed=42,
                save_traces=False,
            )
            heat_nom[i_n, j_d] = m_n["awz_rms_ms2"]
            heat_dc[i_n, j_d] = m_p["awz_rms_ms2"]

    npz_store["grid_delays_ms"] = np.array(grid_delays_ms)
    npz_store["grid_noise_mm"] = np.array(grid_noise_mm)
    npz_store["heat_nom_awz"] = heat_nom
    npz_store["heat_dc_awz"] = heat_dc

    summary_json["scenario3_delay_sweep"] = delay_sweep_rows
    summary_json["scenario3_heatmap"] = {
        "delays_ms": grid_delays_ms,
        "lidar_noise_mm": grid_noise_mm,
        "nominal_preview_mpc_awz": np.round(heat_nom, 4).tolist(),
        "dc_apmpc_awz": np.round(heat_dc, 4).tolist(),
    }

    # Save all outputs
    print("\n[5/5] Saving results/metrics.json and results/plot_traces.npz...")
    total_elapsed_s = time.perf_counter() - t_start_total
    summary_json["benchmark_wall_time_s"] = round(total_elapsed_s, 2)

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    np.savez_compressed(RESULTS_DIR / "plot_traces.npz", **npz_store)
    print(f"Done! Total benchmark runtime: {total_elapsed_s:.1f} s.")


if __name__ == "__main__":
    main()

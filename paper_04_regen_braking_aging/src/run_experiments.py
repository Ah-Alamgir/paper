"""
Master Experimental Benchmark & Ablation Runner for Paper 04:
Slip-Constrained and Lithium-Plating-Aware Hierarchical Predictive Torque Allocation (HP-PTA)
for Blended Regenerative-Friction Braking in Dual-Motor Electric Vehicles.

Evaluates:
  1. Scenario 1: WLTP & UDDS Drive Cycles across Cold/Mild/Warm Temperatures (0C, 10C, 25C)
     and High/Medium SOC (82%, 55%) -> Net Recovered Energy, Regen Efficiency, Peak Plating
     Overpotential, Li-Plating Loss, Total Capacity Fade (mAh/1000 km), Net Economic Value ($/1000 km).
  2. Scenario 2: High-Resolution (1000 Hz) Emergency mu-Jump Braking (100 km/h -> 0,
     dry mu=0.88 stepping to icy/wet mu=0.26 at t=1.0s, T_bat=2C, SOC=82%) & Pure Icy Braking (mu=0.24)
     -> Stopping Distance (m), Peak Front/Rear Wheel Slip, Slip Violation Time (lambda > 0.18),
     RMS Longitudinal Jerk, Energy Recovered, Peak Plating Overpotential.
  3. Scenario 3: 2D Temperature x SOC Plating-Safety & Aging Sensitivity Grid + Multi-Objective
     Pareto Frontier (w_aging in [0.0, 3.0]) + Systematic Ablations + Real-Time Latency.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
import os
import time
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from plant_and_aging import (
    EVBrakingParams,
    pacejka_mu,
    motor_electrical_power,
    battery_electro_aging_step,
    build_wltp_and_udds_profiles,
)
from controllers import BlendedBrakeController, ideal_axle_loads


MAIN_CONTROLLERS = [
    "Rule-Based ECE-R13",
    "Max-Regen Greedy",
    "Aging-Unaware Slip-MPC",
    "Slip-Unaware Aging-MPC",
    "Proposed HP-PTA",
]

ABLATION_CONTROLLERS = [
    "Proposed HP-PTA",
    "w/o Anode-Potential Barrier",
    "w/o Fast Motor CBF-WSR",
    "w/o Hydraulic-Lag Lead",
]


def simulate_emergency_braking(
    mode: str,
    p: EVBrakingParams,
    v0_kmh: float = 100.0,
    T_bat_C: float = 2.0,
    soc0: float = 0.82,
    mu_profile: str = "mu_jump",
    save_trace: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """
    1000 Hz nonlinear coupled longitudinal + dual-axle rotational wheel-slip simulation
    with 8 ms motor lag, 75 ms hydraulic lag + 15 ms EHB dead-time, and electro-aging pack dynamics.
    """
    dt = 0.001          # 1000 Hz truth plant
    mpc_every = 50      # 20 Hz (50 ms) upper layer
    cbf_every = 2       # 500 Hz (2 ms) fast CBF wheel-slip layer
    hyd_delay_steps = int(round(p.delay_h / dt))

    ctrl = BlendedBrakeController(mode=mode, p=p, w_aging=1.0)
    vx = v0_kmh / 3.6
    omega_f = vx / p.R_w
    omega_r = vx / p.R_w
    dist = 0.0
    ax = 0.0

    soc = soc0
    T_bat = T_bat_C
    v_rc = 0.0

    Tm_f_act, Tm_r_act = 0.0, 0.0
    Th_f_act, Th_r_act = 0.0, 0.0
    Th_f_buf = deque([0.0] * (hyd_delay_steps + 1), maxlen=hyd_delay_steps + 1)
    Th_r_buf = deque([0.0] * (hyd_delay_steps + 1), maxlen=hyd_delay_steps + 1)

    Tm_f_up, Tm_r_up, Th_f_up, Th_r_up, P_cap = 0.0, 0.0, 0.0, 0.0, 150e3
    Tm_f_cmd, Tm_r_cmd, Th_f_cmd, Th_r_cmd = 0.0, 0.0, 0.0, 0.0

    # Driver emergency pedal request: smooth 60 ms ramp to full 0.92 g braking demand
    E_rec_J = 0.0
    Q_sei_Ah = 0.0
    Q_pl_Ah = 0.0
    min_phi_an_mV = 999.0
    max_eta_pl_mV = 0.0
    max_lam_f = 0.0
    max_lam_r = 0.0
    lock_time_s = 0.0

    mu_est = 0.88 if mu_profile == "mu_jump" else 0.24
    ax_prev = 0.0
    jerk_sq_sum = 0.0
    n_steps = 0

    traces = {k: [] for k in [
        "t", "vx_kmh", "ax_ms2", "mu_true", "lam_f", "lam_r",
        "Tm_f", "Tm_r", "Th_f", "Th_r", "P_rec_kW", "phi_an_mV", "I_chg_A"
    ]}

    max_sim_steps = 14000  # up to 14.0 s
    for step in range(max_sim_steps):
        t = step * dt
        if vx <= 0.15:
            break

        # True road friction profile
        if mu_profile == "mu_jump":
            mu_true = 0.88 if t < 1.00 else 0.26
        elif mu_profile == "icy":
            mu_true = 0.24
        else:
            mu_true = 0.88

        # Unbiased tire-force observer updates peak road friction mu_est (fast drop detection ~ 8 ms)
        if step > 0:
            lam_max_c = max(lam_f_cur, lam_r_cur)
            if lam_max_c > 0.045:
                norm_shape = max(float(pacejka_mu(lam_max_c, 1.0)), 0.42)
                Fx_tot_obs = max(0.0, -p.m_v * ax - 0.5 * p.rho_air * p.CdA * (vx ** 2) - p.m_v * p.g * p.f_roll)
                mu_obs = float(np.clip((Fx_tot_obs / (p.m_v * p.g)) / norm_shape, 0.18, 0.96))
                alpha_obs = 0.16 if mu_obs < mu_est else 0.05
                mu_est = (1.0 - alpha_obs) * mu_est + alpha_obs * mu_obs
        else:
            lam_f_cur, lam_r_cur = 0.0, 0.0

        # Driver total wheel braking torque request (90 ms pedal build-up to 11,500 N*m)
        T_driver = 11500.0 * min(1.0, t / 0.090)

        v_eff = max(vx, 0.5)
        lam_f_cur = float(np.clip((vx - omega_f * p.R_w) / v_eff, 0.0, 1.0))
        lam_r_cur = float(np.clip((vx - omega_r * p.R_w) / v_eff, 0.0, 1.0))
        Fz_f, Fz_r = ideal_axle_loads(ax, vx, p)

        # Upper-layer 50 ms predictive torque allocation
        if step % mpc_every == 0:
            Tm_f_up, Tm_r_up, Th_f_up, Th_r_up, P_cap = ctrl.upper_layer_allocate(
                T_driver, vx, omega_f, omega_r, soc, T_bat, v_rc,
                Th_f_act, Th_r_act, lam_f_cur, lam_r_cur, mu_est
            )

        # Lower-layer 2 ms fast wheel-slip regulator
        if step % cbf_every == 0:
            Tm_f_cmd, Tm_r_cmd, Th_f_cmd, Th_r_cmd = ctrl.lower_layer_step(
                Tm_f_up, Tm_r_up, Th_f_act, Th_r_act, Th_f_up, Th_r_up,
                vx, omega_f, omega_r, Fz_f, Fz_r, mu_est, P_cap
            )

        # Actuator dynamics: fast motor (8 ms) vs. delayed + sluggish hydraulic (15 ms + 75 ms build / 42 ms dump)
        Th_f_buf.append(Th_f_cmd)
        Th_r_buf.append(Th_r_cmd)
        Tm_f_act += (dt / p.tau_m) * (Tm_f_cmd - Tm_f_act)
        Tm_r_act += (dt / p.tau_m) * (Tm_r_cmd - Tm_r_act)
        tau_hf = 0.042 if Th_f_buf[0] < Th_f_act else p.tau_h
        tau_hr = 0.042 if Th_r_buf[0] < Th_r_act else p.tau_h
        Th_f_act += (dt / tau_hf) * (Th_f_buf[0] - Th_f_act)
        Th_r_act += (dt / tau_hr) * (Th_r_buf[0] - Th_r_act)

        # Tire forces via Pacejka Magic Formula
        Fx_f_brake = float(pacejka_mu(lam_f_cur, mu_true)) * Fz_f
        Fx_r_brake = float(pacejka_mu(lam_r_cur, mu_true)) * Fz_r
        F_aero = 0.5 * p.rho_air * p.CdA * (vx ** 2)
        F_roll = p.m_v * p.g * p.f_roll

        ax = -(Fx_f_brake + Fx_r_brake + F_aero + F_roll) / p.m_v
        jerk = (ax - ax_prev) / dt if step > 0 else 0.0
        ax_prev = ax
        if step > 25:
            jerk_sq_sum += (jerk ** 2)

        # Wheel rotational dynamics
        domega_f = (Fx_f_brake * p.R_w - (Tm_f_act + Th_f_act)) / p.J_w
        domega_r = (Fx_r_brake * p.R_w - (Tm_r_act + Th_r_act)) / p.J_w
        omega_f = max(0.0, omega_f + dt * domega_f)
        omega_r = max(0.0, omega_r + dt * domega_r)
        vx = max(0.0, vx + dt * ax)
        dist += vx * dt

        # Electrical & battery aging dynamics
        Pf_el, _ = motor_electrical_power(Tm_f_act, omega_f, p.i_gf, p.Pm_max_f)
        Pr_el, _ = motor_electrical_power(Tm_r_act, omega_r, p.i_gr, p.Pm_max_r)
        P_rec_W = Pf_el + Pr_el
        bat = battery_electro_aging_step(P_rec_W, soc, T_bat, v_rc, dt, p)
        soc = bat["soc_next"]
        v_rc = bat["v_rc_next"]
        T_bat = bat["T_next_C"]

        E_rec_J += P_rec_W * dt
        Q_sei_Ah += bat["dQ_sei_Ah"]
        Q_pl_Ah += bat["dQ_plate_Ah"]
        min_phi_an_mV = min(min_phi_an_mV, bat["phi_an_mV"])
        max_eta_pl_mV = max(max_eta_pl_mV, bat["eta_plating_mV"])
        max_lam_f = max(max_lam_f, lam_f_cur)
        max_lam_r = max(max_lam_r, lam_r_cur)
        if max(lam_f_cur, lam_r_cur) > 0.20:
            lock_time_s += dt
        n_steps += 1

        if save_trace and (step % 5 == 0):
            traces["t"].append(t)
            traces["vx_kmh"].append(vx * 3.6)
            traces["ax_ms2"].append(ax)
            traces["mu_true"].append(mu_true)
            traces["lam_f"].append(lam_f_cur)
            traces["lam_r"].append(lam_r_cur)
            traces["Tm_f"].append(Tm_f_act)
            traces["Tm_r"].append(Tm_r_act)
            traces["Th_f"].append(Th_f_act)
            traces["Th_r"].append(Th_r_act)
            traces["P_rec_kW"].append(P_rec_W * 1e-3)
            traces["phi_an_mV"].append(bat["phi_an_mV"])
            traces["I_chg_A"].append(bat["I_chg_cell_A"])

    np_traces = {k: np.array(v, dtype=np.float32) for k, v in traces.items()}
    metrics = {
        "controller": mode,
        "scenario": mu_profile,
        "stopping_dist_m": round(float(dist), 2),
        "stop_time_s": round(float(n_steps * dt), 3),
        "peak_slip_f": round(float(max_lam_f), 3),
        "peak_slip_r": round(float(max_lam_r), 3),
        "slip_viol_s": round(float(lock_time_s), 3),
        "jerk_rms_ms3": round(float(np.sqrt(jerk_sq_sum / max(1, n_steps - 25))), 2),
        "E_rec_kJ": round(float(E_rec_J * 1e-3), 2),
        "min_phi_an_mV": round(float(min_phi_an_mV), 1),
        "max_eta_plating_mV": round(float(max_eta_pl_mV), 1),
        "Q_plating_uAh": round(float(Q_pl_Ah * 1e6), 3),
        "Q_total_uAh": round(float((Q_sei_Ah + Q_pl_Ah) * 1e6), 3),
        "cpu_ms_mean": round(float(np.mean(ctrl.solve_times_ms)) if ctrl.solve_times_ms else 0.01, 3),
    }
    return metrics, np_traces


def simulate_drive_cycle(
    mode: str,
    prof: dict[str, np.ndarray],
    cycle_name: str,
    T_bat_init_C: float,
    soc_init: float,
    p: EVBrakingParams,
    w_aging: float = 1.0,
    mu_road: float = 0.78,
    save_trace: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """
    Simulate closed-loop longitudinal drive-cycle tracking (WLTP / UDDS) at dt=0.05 s
    with actuator lag filtering, PMSM efficiency map, and electro-thermal SEI + Li-plating model.
    """
    t_arr = prof["t"]
    v_ref = prof["v_ref"]
    a_ref = prof["a_ref"]
    dt = float(t_arr[1] - t_arr[0])

    ctrl = BlendedBrakeController(mode=mode, p=p, w_aging=w_aging)
    soc = soc_init
    T_bat = T_bat_init_C
    v_rc = 0.0
    Th_f_act, Th_r_act = 0.0, 0.0

    dist_m = 0.0
    E_trac_dis_J = 0.0
    E_brake_kin_J = 0.0
    E_rec_dc_J = 0.0
    Q_sei_Ah = 0.0
    Q_pl_Ah = 0.0
    min_phi_an_mV = 999.0
    plating_time_s = 0.0

    traces = {k: [] for k in ["t", "v_kmh", "P_pack_kW", "phi_an_mV", "cum_Qloss_mAh", "cum_Erec_Wh"]}

    for k in range(len(t_arr)):
        vx = float(v_ref[k])
        ax = float(a_ref[k])
        omega = vx / p.R_w
        dist_m += vx * dt

        F_aero = 0.5 * p.rho_air * p.CdA * (vx ** 2)
        F_roll = p.m_v * p.g * p.f_roll if vx > 0.1 else 0.0
        F_wheel_long = p.m_v * ax + F_aero + F_roll

        if F_wheel_long < -15.0 and vx > 0.4:
            # Braking phase
            T_req_brake = -F_wheel_long * p.R_w
            E_brake_kin_J += (-F_wheel_long * vx) * dt

            Tm_f, Tm_r, Th_f, Th_r, _ = ctrl.upper_layer_allocate(
                T_req_brake, vx, omega, omega, soc, T_bat, v_rc,
                Th_f_act, Th_r_act, 0.04, 0.04, mu_road
            )
            alpha_h = dt / (p.tau_h + dt)
            Th_f_act += alpha_h * (Th_f - Th_f_act)
            Th_r_act += alpha_h * (Th_r - Th_r_act)

            Pf, _ = motor_electrical_power(Tm_f, omega, p.i_gf, p.Pm_max_f)
            Pr, _ = motor_electrical_power(Tm_r, omega, p.i_gr, p.Pm_max_r)
            P_pack_chg_W = Pf + Pr - 320.0  # subtract 320 W LV auxiliary load
            if P_pack_chg_W > 0.0:
                E_rec_dc_J += P_pack_chg_W * dt
        else:
            # Traction or coasting phase
            Th_f_act *= 0.5
            Th_r_act *= 0.5
            if F_wheel_long > 0.0 and vx > 0.05:
                P_mech_trac = F_wheel_long * vx
                P_pack_chg_W = -(P_mech_trac / 0.89 + 320.0)
                E_trac_dis_J += (-P_pack_chg_W) * dt
            else:
                P_pack_chg_W = -320.0
                E_trac_dis_J += 320.0 * dt

        bat = battery_electro_aging_step(P_pack_chg_W, soc, T_bat, v_rc, dt, p)
        soc = bat["soc_next"]
        v_rc = bat["v_rc_next"]
        T_bat = bat["T_next_C"]

        Q_sei_Ah += bat["dQ_sei_Ah"]
        Q_pl_Ah += bat["dQ_plate_Ah"]
        min_phi_an_mV = min(min_phi_an_mV, bat["phi_an_mV"])
        if bat["eta_plating_mV"] > 0.0:
            plating_time_s += dt

        if save_trace and (k % 2 == 0):
            traces["t"].append(float(t_arr[k]))
            traces["v_kmh"].append(vx * 3.6)
            traces["P_pack_kW"].append(P_pack_chg_W * 1e-3)
            traces["phi_an_mV"].append(bat["phi_an_mV"])
            traces["cum_Qloss_mAh"].append((Q_sei_Ah + Q_pl_Ah) * 1e3)
            traces["cum_Erec_Wh"].append(E_rec_dc_J / 3600.0)

    dist_km = max(dist_m * 1e-3, 1e-3)
    scale_1000km = 1000.0 / dist_km

    E_rec_kWh_1000km = (E_rec_dc_J / 3.6e6) * scale_1000km
    E_net_Wh_km = ((E_trac_dis_J - E_rec_dc_J) / 3600.0) / dist_km
    regen_eff_pct = (E_rec_dc_J / max(E_brake_kin_J, 1.0)) * 100.0

    Q_sei_mAh_1000km = (Q_sei_Ah * 1e3) * scale_1000km
    Q_pl_mAh_1000km = (Q_pl_Ah * 1e3) * scale_1000km
    Q_tot_mAh_1000km = Q_sei_mAh_1000km + Q_pl_mAh_1000km

    # Economic Total Cost of Braking per 1000 km ($0.18/kWh electricity credit minus $477.6/Ah pack aging cost)
    elec_credit_usd = 0.18 * E_rec_kWh_1000km
    aging_cost_usd = 477.6 * (Q_tot_mAh_1000km * 1e-3)
    net_benefit_usd = elec_credit_usd - aging_cost_usd

    out = {
        "cycle": cycle_name,
        "T_bat_C": T_bat_init_C,
        "SOC_init": soc_init,
        "controller": mode,
        "dist_km": round(dist_km, 3),
        "E_rec_kWh_1000km": round(float(E_rec_kWh_1000km), 2),
        "regen_eff_pct": round(float(regen_eff_pct), 2),
        "net_Wh_km": round(float(E_net_Wh_km), 2),
        "min_phi_an_mV": round(float(min_phi_an_mV), 1),
        "plating_time_s": round(float(plating_time_s), 2),
        "Q_sei_mAh_1000km": round(float(Q_sei_mAh_1000km), 3),
        "Q_pl_mAh_1000km": round(float(Q_pl_mAh_1000km), 3),
        "Q_tot_mAh_1000km": round(float(Q_tot_mAh_1000km), 3),
        "aging_cost_usd_1000km": round(float(aging_cost_usd), 2),
        "net_benefit_usd_1000km": round(float(net_benefit_usd), 2),
        "cpu_ms_mean": round(float(np.mean(ctrl.solve_times_ms)) if ctrl.solve_times_ms else 0.01, 3),
    }
    np_tr = {k: np.array(v, dtype=np.float32) for k, v in traces.items()}
    return out, np_tr


def main() -> None:
    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    p = EVBrakingParams()
    profiles = build_wltp_and_udds_profiles(dt=0.05)
    trace_bundle: dict[str, np.ndarray] = {}

    # === 1. Scenario 1: WLTP & UDDS Drive Cycles Across Cold/Mild/Warm & High/Mid SOC ===
    print("=== 1. Running WLTP & UDDS Drive-Cycle Benchmarks ===")
    dc_conditions = [
        ("WLTP", 0.0, 0.82),    # Cold Winter + High SOC (Severe Li-Plating Stress)
        ("WLTP", 10.0, 0.82),   # Cool Autumn + High SOC
        ("WLTP", 25.0, 0.55),   # Nominal Room Temp + Mid SOC
        ("UDDS", 0.0, 0.82),    # Cold Urban Stop-and-Go + High SOC
        ("UDDS", 25.0, 0.55),   # Nominal Urban Stop-and-Go
    ]
    dc_rows = []
    for cyc_name, temp_c, soc0 in dc_conditions:
        for mode in MAIN_CONTROLLERS:
            save_tr = (cyc_name == "WLTP" and temp_c == 0.0 and soc0 == 0.82)
            row, tr = simulate_drive_cycle(mode, profiles[cyc_name], cyc_name, temp_c, soc0, p, save_trace=save_tr)
            dc_rows.append(row)
            if save_tr:
                slug = mode.lower().replace(" ", "_").replace("-", "_")
                for k, arr in tr.items():
                    trace_bundle[f"wltp0c_{slug}_{k}"] = arr
        print(f"  Completed {cyc_name} (T={temp_c:.0f}C, SOC={int(soc0*100)}%)")

    df_dc = pd.DataFrame(dc_rows)
    df_dc.to_csv(res_dir / "drive_cycle_results.csv", index=False)

    # === 2. Scenario 2: High-Resolution 1000 Hz Emergency Braking (mu-Jump & Icy Road) ===
    print("\n=== 2. Running 1000 Hz Emergency mu-Jump & Low-mu Braking Benchmarks ===")
    emg_rows = []
    for mu_scen in ["mu_jump", "icy", "dry"]:
        for mode in MAIN_CONTROLLERS:
            save_tr = (mu_scen == "mu_jump")
            m_emg, tr_emg = simulate_emergency_braking(
                mode, p, v0_kmh=100.0, T_bat_C=2.0, soc0=0.82, mu_profile=mu_scen, save_trace=save_tr
            )
            emg_rows.append(m_emg)
            if save_tr:
                slug = mode.lower().replace(" ", "_").replace("-", "_")
                for k, arr in tr_emg.items():
                    trace_bundle[f"emg_{slug}_{k}"] = arr
        print(f"  Completed Emergency Braking Scenario: {mu_scen}")

    df_emg = pd.DataFrame(emg_rows)
    df_emg.to_csv(res_dir / "emergency_braking_results.csv", index=False)

    # === 3. Systematic Component-Wise Ablation Study ===
    print("\n=== 3. Running Component-Wise Ablation Study ===")
    abl_rows = []
    for mode in ABLATION_CONTROLLERS + ["Max-Regen Greedy"]:
        r_wltp, _ = simulate_drive_cycle(mode, profiles["WLTP"], "WLTP", 0.0, 0.82, p)
        r_emg, _ = simulate_emergency_braking(mode, p, v0_kmh=100.0, T_bat_C=2.0, soc0=0.82, mu_profile="mu_jump")
        abl_rows.append({
            "variant": mode,
            "WLTP_0C_Erec_kWh": r_wltp["E_rec_kWh_1000km"],
            "WLTP_0C_Qloss_mAh": r_wltp["Q_tot_mAh_1000km"],
            "WLTP_0C_Qplate_mAh": r_wltp["Q_pl_mAh_1000km"],
            "WLTP_0C_MinPhi_mV": r_wltp["min_phi_an_mV"],
            "WLTP_0C_NetUSD": r_wltp["net_benefit_usd_1000km"],
            "MuJump_StopDist_m": r_emg["stopping_dist_m"],
            "MuJump_PeakSlip": max(r_emg["peak_slip_f"], r_emg["peak_slip_r"]),
            "MuJump_SlipViol_s": r_emg["slip_viol_s"],
            "CPU_ms": r_emg["cpu_ms_mean"],
        })
    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(res_dir / "ablation_results.csv", index=False)

    # === 4. 2D Temperature x SOC Sensitivity Grid & Multi-Objective Pareto Sweep ===
    print("\n=== 4. Running 2D (Temperature x SOC) Grid & Aging-vs-Energy Pareto Sweep ===")
    temps_grid = [-5.0, 0.0, 5.0, 10.0, 20.0, 30.0]
    socs_grid = [0.40, 0.55, 0.70, 0.80, 0.90]
    grid_greedy = np.zeros((len(socs_grid), len(temps_grid)), dtype=np.float32)
    grid_hppta = np.zeros((len(socs_grid), len(temps_grid)), dtype=np.float32)
    for i_s, sv in enumerate(socs_grid):
        for i_t, tv in enumerate(temps_grid):
            rg, _ = simulate_drive_cycle("Max-Regen Greedy", profiles["WLTP"], "WLTP", tv, sv, p)
            rp, _ = simulate_drive_cycle("Proposed HP-PTA", profiles["WLTP"], "WLTP", tv, sv, p)
            grid_greedy[i_s, i_t] = rg["Q_tot_mAh_1000km"]
            grid_hppta[i_s, i_t] = rp["Q_tot_mAh_1000km"]

    trace_bundle["grid_temps"] = np.array(temps_grid, dtype=np.float32)
    trace_bundle["grid_socs"] = np.array(socs_grid, dtype=np.float32)
    trace_bundle["grid_qloss_greedy"] = grid_greedy
    trace_bundle["grid_qloss_hppta"] = grid_hppta

    pareto_rows = []
    for w_ag in [0.0, 0.15, 0.35, 0.65, 1.0, 1.6, 2.5]:
        rp, _ = simulate_drive_cycle("Proposed HP-PTA", profiles["WLTP"], "WLTP", 5.0, 0.80, p, w_aging=w_ag)
        pareto_rows.append({
            "w_aging": w_ag,
            "E_rec_kWh_1000km": rp["E_rec_kWh_1000km"],
            "Q_tot_mAh_1000km": rp["Q_tot_mAh_1000km"],
            "net_benefit_usd_1000km": rp["net_benefit_usd_1000km"],
        })
    df_pareto = pd.DataFrame(pareto_rows)
    df_pareto.to_csv(res_dir / "pareto_sweep.csv", index=False)

    np.savez_compressed(res_dir / "traces_paper04.npz", **trace_bundle)

    wall_s = time.perf_counter() - t0_all
    summary_json = {
        "author": "Alamgir Md Abu Hanif",
        "wall_time_s": round(wall_s, 2),
        "wltp_0C_82SOC": {r["controller"]: r for r in dc_rows if r["cycle"] == "WLTP" and r["T_bat_C"] == 0.0},
        "wltp_10C_82SOC": {r["controller"]: r for r in dc_rows if r["cycle"] == "WLTP" and r["T_bat_C"] == 10.0},
        "wltp_25C_55SOC": {r["controller"]: r for r in dc_rows if r["cycle"] == "WLTP" and r["T_bat_C"] == 25.0},
        "udds_0C_82SOC": {r["controller"]: r for r in dc_rows if r["cycle"] == "UDDS" and r["T_bat_C"] == 0.0},
        "udds_25C_55SOC": {r["controller"]: r for r in dc_rows if r["cycle"] == "UDDS" and r["T_bat_C"] == 25.0},
        "emergency_mu_jump": {r["controller"]: r for r in emg_rows if r["scenario"] == "mu_jump"},
        "emergency_icy": {r["controller"]: r for r in emg_rows if r["scenario"] == "icy"},
        "emergency_dry": {r["controller"]: r for r in emg_rows if r["scenario"] == "dry"},
        "ablations": {r["variant"]: r for r in abl_rows},
        "pareto_5C_80SOC": pareto_rows,
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\nALL PAPER 04 EXPERIMENTS COMPLETED in {wall_s:.1f} s!")
    print("--- WLTP Cold/High-SOC (0C, 82% SOC) ---")
    for cname, r in summary_json["wltp_0C_82SOC"].items():
        print(f"  {cname:24s} | Erec={r['E_rec_kWh_1000km']:5.1f} kWh | Qloss={r['Q_tot_mAh_1000km']:6.2f} mAh (Plating={r['Q_pl_mAh_1000km']:5.2f}) | MinPhi={r['min_phi_an_mV']:+5.1f} mV | Net=${r['net_benefit_usd_1000km']:+6.2f}")
    print("--- Emergency mu-Jump (100 km/h -> 0, 0.88 -> 0.26) ---")
    for cname, r in summary_json["emergency_mu_jump"].items():
        print(f"  {cname:24s} | Dist={r['stopping_dist_m']:5.2f} m | PeakSlip=({r['peak_slip_f']:.3f}, {r['peak_slip_r']:.3f}) | LockTime={r['slip_viol_s']:.3f}s | Erec={r['E_rec_kJ']:5.1f} kJ | MinPhi={r['min_phi_an_mV']:+5.1f} mV")


if __name__ == "__main__":
    main()

"""
Hierarchical Predictive Plating- & Slip-Aware Torque Allocation (HP-PTA)
and 4 Literature Baselines + 3 Systematic Ablations for Blended EV Braking.

Controllers:
  1. Rule-Based ECE-R13 (Parallel fixed-split regen + threshold ABS cut-off)
  2. Max-Regen Greedy (Maximizes regen up to static 2C BMS limit, ignoring low-T plating & slip lag)
  3. Aging-Unaware Slip-MPC (Majumdar & Nazari 2024 / He et al. slip + energy optimal, plating-blind)
  4. Slip-Unaware Aging-MPC (Wu et al. 2018 aging-aware torque split without fast motor CBF-WSR or lag lead)
  5. Proposed HP-PTA (Upper-layer Plating- & Lag-Aware Convex Allocation + Lower-layer Fast Motor CBF-WSR)
     + Ablations: w/o Anode-Potential Barrier, w/o Fast Motor CBF-WSR, w/o Hydraulic-Lag Lead

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from plant_and_aging import (
    EVBrakingParams,
    motor_electrical_power,
    max_wheel_regen_torque,
    battery_electro_aging_step,
    max_plating_safe_pack_power,
)


def ideal_axle_loads(ax_cmd: float, vx: float, p: EVBrakingParams) -> tuple[float, float]:
    """Compute quasi-static front/rear normal tire loads [N] under longitudinal accel `ax_cmd` (<0 braking)."""
    F_aero = 0.5 * p.rho_air * p.CdA * (vx ** 2)
    Fz_f = (p.m_v * p.g * p.l_r - p.m_v * ax_cmd * p.h_cg - F_aero * p.h_cg) / p.L
    Fz_r = (p.m_v * p.g * p.l_f + p.m_v * ax_cmd * p.h_cg + F_aero * p.h_cg) / p.L
    return float(max(Fz_f, 1500.0)), float(max(Fz_r, 1500.0))


def fast_motor_cbf_wsr(
    Tm_f_cmd: float,
    Tm_r_cmd: float,
    Th_f_act: float,
    Th_r_act: float,
    Th_f_cmd: float,
    Th_r_cmd: float,
    vx: float,
    omega_f: float,
    omega_r: float,
    Fz_f: float,
    Fz_r: float,
    mu_est_f: float,
    mu_est_r: float,
    p: EVBrakingParams,
    P_pack_max_W: float,
    enable_cbf: bool = True,
) -> tuple[float, float, float, float]:
    """
    Lower-Layer Fast (2 ms) Control Barrier Function Wheel-Slip Regulator (CBF-WSR).
    Enforces Zeroing CBF h_i(lambda_i) = lambda_max - lambda_i >= 0:
        dot{h}_i + gamma_cbf * h_i >= 0
    Exploiting the 8 ms electric motor torque bandwidth, it modulates `Tm_i` instantaneously
    ahead of the sluggish 75 ms hydraulic actuator whenever incipient slip buildup occurs,
    and clamps hydraulic demand if total torque exceeds the estimated road adhesion envelope.
    """
    if not enable_cbf or vx < 1.2:
        return Tm_f_cmd, Tm_r_cmd, Th_f_cmd, Th_r_cmd

    v_eff = max(vx, 1.2)
    lam_f = max(0.0, (vx - omega_f * p.R_w) / v_eff)
    lam_r = max(0.0, (vx - omega_r * p.R_w) / v_eff)

    # Adaptive slip barrier aligned with tire peak-adhesion region
    lam_bar_f = 0.085 + 0.062 * np.clip(mu_est_f / 0.90, 0.2, 1.0)
    lam_bar_r = 0.078 + 0.058 * np.clip(mu_est_r / 0.90, 0.2, 1.0)  # Stricter rear barrier for yaw stability!
    gamma_cbf = 38.0  # [1/s] CBF convergence rate

    out_Tm = []
    out_Th = []
    for idx, (Tm_c, Th_a, Th_c, lam, lam_b, Fz, mu_e, axle) in enumerate([
        (Tm_f_cmd, Th_f_act, Th_f_cmd, lam_f, lam_bar_f, Fz_f, mu_est_f, "f"),
        (Tm_r_cmd, Th_r_act, Th_r_cmd, lam_r, lam_bar_r, Fz_r, mu_est_r, "r"),
    ]):
        # Tire force ceiling + CBF maximum allowable wheel braking torque:
        # J_w * d(omega)/dt = R_w * F_x - T_tot, and d(lam)/dt ~ (R_w / v_eff) * (T_tot - R_w*F_x)/J_w + a_x/v_eff
        T_adh_max = 0.99 * mu_e * Fz * p.R_w
        h_val = lam_b - lam
        # CBF torque bound: T_tot <= T_adh_max + (J_w * v_eff / R_w) * gamma_cbf * h_val - J_w * mu_e * g / R_w
        T_cbf_bound = T_adh_max + (p.J_w * v_eff / p.R_w) * (gamma_cbf * h_val) - 0.85 * p.J_w * mu_e * p.g / p.R_w
        T_cbf_bound = max(-2200.0, T_cbf_bound)

        Tm_avail = max_wheel_regen_torque(omega_f if axle == "f" else omega_r, p, axle)
        T_tot_req = Tm_c + Th_a
        if T_tot_req > T_cbf_bound:
            # 4-quadrant PMSM withdraws regen or momentarily applies anti-lock counter-torque (<0)
            # within 8 ms to cancel sluggish 75 ms hydraulic brake overshoot!
            Tm_safe = np.clip(T_cbf_bound - Th_a, -1.00 * Tm_avail, Tm_avail)
            Th_safe = min(Th_c, max(0.0, 0.95 * T_adh_max - max(0.0, Tm_safe)))
        else:
            Tm_safe = Tm_c
            Th_safe = Th_c

        out_Tm.append(float(Tm_safe))
        out_Th.append(float(Th_safe))

    # Respect pack charging ceiling on upward motor adjustments
    P_f, _ = motor_electrical_power(out_Tm[0], omega_f, p.i_gf, p.Pm_max_f)
    P_r, _ = motor_electrical_power(out_Tm[1], omega_r, p.i_gr, p.Pm_max_r)
    if P_f + P_r > P_pack_max_W + 500.0 and (P_f + P_r) > 1.0:
        scale = P_pack_max_W / (P_f + P_r)
        out_Tm[0] *= scale
        out_Tm[1] *= scale

    return out_Tm[0], out_Tm[1], out_Th[0], out_Th[1]


class BlendedBrakeController:
    """
    Unified controller class implementing all 5 benchmark strategies and 3 ablations.
    Upper layer executes at 20 Hz (`dt_mpc = 50 ms`); Lower layer executes at 500 Hz (`dt_cbf = 2 ms`).
    """

    def __init__(self, mode: str, p: EVBrakingParams, w_aging: float = 1.0):
        self.mode = mode
        self.p = p
        self.w_aging = w_aging  # Trade-off weight on battery degradation ($/Ah equivalent)
        self.prev_Th_f = 0.0
        self.prev_Th_r = 0.0
        self.solve_times_ms: list[float] = []

    def reset(self) -> None:
        self.prev_Th_f = 0.0
        self.prev_Th_r = 0.0
        self.solve_times_ms = []

    def upper_layer_allocate(
        self,
        T_req_total: float,
        vx: float,
        omega_f: float,
        omega_r: float,
        soc: float,
        T_bat_C: float,
        v_rc: float,
        Th_f_act: float,
        Th_r_act: float,
        lam_f: float,
        lam_r: float,
        mu_est: float,
    ) -> tuple[float, float, float, float, float]:
        """
        Upper-layer torque allocation at 50 ms intervals.
        Returns `(Tm_f_cmd, Tm_r_cmd, Th_f_cmd, Th_r_cmd, P_pack_cap_W)`.
        """
        t0 = time.perf_counter()
        p = self.p
        if T_req_total <= 1.0 or vx <= 0.35:
            self.prev_Th_f = 0.0
            self.prev_Th_r = 0.0
            self.solve_times_ms.append((time.perf_counter() - t0) * 1e3)
            return 0.0, 0.0, 0.0, 0.0, 0.0

        ax_des = -T_req_total / (p.R_w * p.m_v)
        Fz_f, Fz_r = ideal_axle_loads(ax_des, vx, p)
        beta_ideal_f = Fz_f / (Fz_f + Fz_r)  # Ideal front axle brake share (~0.56-0.68)

        Tm_f_max = max_wheel_regen_torque(omega_f, p, "f")
        Tm_r_max = max_wheel_regen_torque(omega_r, p, "r")

        # ------------------------------------------------------------------
        # 1. Rule-Based ECE-R13 Baseline (Standard Production Parallel Strategy)
        # ------------------------------------------------------------------
        if self.mode == "Rule-Based ECE-R13":
            T_f_tot = beta_ideal_f * T_req_total
            T_r_tot = (1.0 - beta_ideal_f) * T_req_total
            # Conventional ABS rule disables regenerative braking immediately if wheel slip > 0.13
            if max(lam_f, lam_r) > 0.13 or soc > 0.92:
                Tm_f, Tm_r = 0.0, 0.0
                # Conventional relay ABS pulses hydraulic torque on high slip
                abs_cut_f = 0.45 if lam_f > 0.15 else 1.0
                abs_cut_r = 0.40 if lam_r > 0.14 else 1.0
                Th_f = T_f_tot * abs_cut_f
                Th_r = T_r_tot * abs_cut_r
            else:
                # Fixed conservative 65% motor cap on front/rear up to static 1.2C limit
                P_cap = 1.2 * p.Q_cell_Ah * p.N_p * p.N_s * 3.85 * (0.55 if T_bat_C < 5.0 else 1.0)
                Tm_f = min(0.65 * T_f_tot, Tm_f_max)
                Tm_r = min(0.65 * T_r_tot, Tm_r_max)
                Pf, _ = motor_electrical_power(Tm_f, omega_f, p.i_gf, p.Pm_max_f)
                Pr, _ = motor_electrical_power(Tm_r, omega_r, p.i_gr, p.Pm_max_r)
                if Pf + Pr > P_cap and (Pf + Pr) > 1.0:
                    sc = P_cap / (Pf + Pr)
                    Tm_f *= sc
                    Tm_r *= sc
                Th_f = T_f_tot - Tm_f
                Th_r = T_r_tot - Tm_r
            self.solve_times_ms.append((time.perf_counter() - t0) * 1e3)
            return Tm_f, Tm_r, Th_f, Th_r, 150e3

        # ------------------------------------------------------------------
        # 2. Max-Regen Greedy Baseline (Maximizes Energy Recovery up to 2.2C BMS Limit)
        # ------------------------------------------------------------------
        if self.mode == "Max-Regen Greedy":
            T_f_tot = beta_ideal_f * T_req_total
            T_r_tot = (1.0 - beta_ideal_f) * T_req_total
            P_bms_static = 2.2 * p.Q_cell_Ah * p.N_p * p.N_s * 3.90
            Tm_f = min(T_f_tot, Tm_f_max)
            Tm_r = min(T_r_tot, Tm_r_max)
            # Shift leftover braking between axles to maximize regen if within ECE R13 margin
            rem_f = max(0.0, T_f_tot - Tm_f)
            spare_r = max(0.0, min(Tm_r_max - Tm_r, 0.88 * mu_est * Fz_r * p.R_w - Tm_r))
            shift = min(rem_f, spare_r)
            Tm_r += shift
            Pf, _ = motor_electrical_power(Tm_f, omega_f, p.i_gf, p.Pm_max_f)
            Pr, _ = motor_electrical_power(Tm_r, omega_r, p.i_gr, p.Pm_max_r)
            if Pf + Pr > P_bms_static and (Pf + Pr) > 1.0:
                sc = P_bms_static / (Pf + Pr)
                Tm_f *= sc
                Tm_r *= sc
            Th_f = max(0.0, T_f_tot - Tm_f - shift)
            Th_r = max(0.0, T_req_total - (Tm_f + Tm_r + Th_f))
            if lam_f > 0.18:
                Th_f *= 0.55
            if lam_r > 0.17:
                Th_r *= 0.50
            self.solve_times_ms.append((time.perf_counter() - t0) * 1e3)
            return Tm_f, Tm_r, Th_f, Th_r, P_bms_static

        # ------------------------------------------------------------------
        # 3-5. Predictive Optimization Modes (Aging-Unaware Slip-MPC, Slip-Unaware Aging-MPC, Proposed HP-PTA & Ablations)
        # ------------------------------------------------------------------
        use_plating_bound = self.mode not in ("Aging-Unaware Slip-MPC", "w/o Anode-Potential Barrier")
        use_aging_cost = self.mode not in ("Aging-Unaware Slip-MPC",)
        use_lag_lead = self.mode not in ("Slip-Unaware Aging-MPC", "Aging-Unaware Slip-MPC", "w/o Hydraulic-Lag Lead")

        if use_plating_bound:
            P_pack_cap = max_plating_safe_pack_power(soc, T_bat_C, v_rc, p, phi_margin_V=0.015)
        else:
            P_pack_cap = 2.2 * p.Q_cell_Ah * p.N_p * p.N_s * 3.90

        T_adh_f = 0.94 * mu_est * Fz_f * p.R_w
        T_adh_r = 0.90 * mu_est * Fz_r * p.R_w
        T_req_clamped = min(T_req_total, T_adh_f + T_adh_r)

        Tm_f_ceil = min(Tm_f_max, T_adh_f)
        Tm_r_ceil = min(Tm_r_max, T_adh_r)
        T_reg_ceil = min(T_req_clamped, Tm_f_ceil + Tm_r_ceil)

        if T_reg_ceil <= 1.0 or P_pack_cap <= 50.0:
            Tm_f_ss, Tm_r_ss = 0.0, 0.0
        else:
            grid_reg = np.linspace(0.0, T_reg_ceil, 21)
            best_cost = float("inf")
            best_pair = (0.0, 0.0)
            val_elec_per_Ws = 5.0e-8
            cost_per_cell_Ah = 477.6 * self.w_aging
            dt_step = 0.05

            for T_reg in grid_reg:
                tm_f = min(beta_ideal_f * T_reg, Tm_f_ceil)
                tm_r = min(T_reg - tm_f, Tm_r_ceil)
                if tm_f + tm_r < T_reg:
                    tm_f = min(Tm_f_ceil, T_reg - tm_r)

                Pf, _ = motor_electrical_power(tm_f, omega_f, p.i_gf, p.Pm_max_f)
                Pr, _ = motor_electrical_power(tm_r, omega_r, p.i_gr, p.Pm_max_r)
                P_tot = Pf + Pr
                if P_tot > P_pack_cap + 250.0:
                    continue

                e_gain_usd = val_elec_per_Ws * max(0.0, P_tot) * dt_step
                if use_aging_cost and P_tot > 10.0:
                    ag = battery_electro_aging_step(P_tot, soc, T_bat_C, v_rc, dt_step, p)
                    aging_usd = cost_per_cell_Ah * (ag["dQ_sei_Ah"] + 3.5 * ag["dQ_plate_Ah"])
                else:
                    aging_usd = 0.0

                c_val = -e_gain_usd + aging_usd
                if c_val < best_cost:
                    best_cost = c_val
                    best_pair = (tm_f, tm_r)

            Tm_f_ss, Tm_r_ss = best_pair

        T_rem = max(0.0, T_req_clamped - Tm_f_ss - Tm_r_ss)
        T_f_ideal = min(T_adh_f, beta_ideal_f * T_req_clamped)
        Th_f_cmd = float(np.clip(T_f_ideal - Tm_f_ss, 0.0, min(p.Th_max_f, T_rem)))
        Th_r_cmd = float(np.clip(T_rem - Th_f_cmd, 0.0, min(p.Th_max_r, T_adh_r - Tm_r_ss)))
        if Tm_f_ss + Tm_r_ss + Th_f_cmd + Th_r_cmd < T_req_clamped - 1.0:
            Th_f_cmd = float(np.clip(T_req_clamped - Tm_f_ss - Tm_r_ss - Th_r_cmd, 0.0, min(p.Th_max_f, T_adh_f - Tm_f_ss)))

        # --- Bandwidth-Mismatch Preview Lead Compensation ---
        if use_lag_lead:
            hyd_def_f = max(0.0, Th_f_cmd - Th_f_act)
            hyd_def_r = max(0.0, Th_r_cmd - Th_r_act)
            Tm_f_cmd = min(Tm_f_ss + 0.78 * hyd_def_f, Tm_f_max, max(0.0, T_adh_f - Th_f_act))
            Tm_r_cmd = min(Tm_r_ss + 0.78 * hyd_def_r, Tm_r_max, max(0.0, T_adh_r - Th_r_act))
            Pf_l, _ = motor_electrical_power(Tm_f_cmd, omega_f, p.i_gf, p.Pm_max_f)
            Pr_l, _ = motor_electrical_power(Tm_r_cmd, omega_r, p.i_gr, p.Pm_max_r)
            if Pf_l + Pr_l > P_pack_cap and (Pf_l + Pr_l) > 1.0:
                scl = P_pack_cap / (Pf_l + Pr_l)
                Tm_f_cmd *= scl
                Tm_r_cmd *= scl
        else:
            Tm_f_cmd, Tm_r_cmd = Tm_f_ss, Tm_r_ss

        self.prev_Th_f = Th_f_cmd
        self.prev_Th_r = Th_r_cmd
        self.solve_times_ms.append((time.perf_counter() - t0) * 1e3)
        return Tm_f_cmd, Tm_r_cmd, Th_f_cmd, Th_r_cmd, P_pack_cap

    def lower_layer_step(
        self,
        Tm_f_up: float,
        Tm_r_up: float,
        Th_f_act: float,
        Th_r_act: float,
        Th_f_up: float,
        Th_r_up: float,
        vx: float,
        omega_f: float,
        omega_r: float,
        Fz_f: float,
        Fz_r: float,
        mu_est: float,
        P_pack_cap: float,
    ) -> tuple[float, float, float, float]:
        """2 ms fast wheel-slip control layer."""
        if self.mode in ("Proposed HP-PTA", "w/o Anode-Potential Barrier", "w/o Hydraulic-Lag Lead"):
            return fast_motor_cbf_wsr(
                Tm_f_up, Tm_r_up, Th_f_act, Th_r_act, Th_f_up, Th_r_up,
                vx, omega_f, omega_r, Fz_f, Fz_r, mu_est, mu_est,
                self.p, P_pack_cap, enable_cbf=True,
            )
        if self.mode == "Aging-Unaware Slip-MPC":
            # Sliding-mode / slip-MPC style wheel-slip limiter without plating power cap
            return fast_motor_cbf_wsr(
                Tm_f_up, Tm_r_up, Th_f_act, Th_r_act, Th_f_up, Th_r_up,
                vx, omega_f, omega_r, Fz_f, Fz_r, mu_est, mu_est,
                self.p, 350e3, enable_cbf=True,
            )
        # Rule-Based, Max-Regen Greedy, Slip-Unaware Aging-MPC, and w/o Fast Motor CBF-WSR
        # rely only on 50 ms upper-layer updates + conventional slow hydraulic ABS cut when slip > 0.18
        lam_f = max(0.0, (vx - omega_f * self.p.R_w) / max(vx, 1.2))
        lam_r = max(0.0, (vx - omega_r * self.p.R_w) / max(vx, 1.2))
        th_f = Th_f_up * (0.35 if lam_f > 0.18 else 1.0)
        th_r = Th_r_up * (0.30 if lam_r > 0.17 else 1.0)
        tm_f = 0.0 if (self.mode == "Rule-Based ECE-R13" and lam_f > 0.14) else Tm_f_up
        tm_r = 0.0 if (self.mode == "Rule-Based ECE-R13" and lam_r > 0.14) else Tm_r_up
        return tm_f, tm_r, th_f, th_r

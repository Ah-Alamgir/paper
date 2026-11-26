"""
Nonlinear Dual-Axle EV Longitudinal Wheel-Slip Plant, Asymmetric Motor/Hydraulic Actuators,
PMSM Loss Map, and Coupled Anode-Overpotential Lithium-Plating & Arrhenius SEI Aging Model.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class EVBrakingParams:
    # Vehicle & Chassis Geometry
    m_v: float = 1950.0          # Vehicle curb + driver mass [kg]
    g: float = 9.81              # Gravity [m/s^2]
    L: float = 2.82              # Wheelbase [m]
    l_f: float = 1.32            # CG to front axle [m]
    l_r: float = 1.50            # CG to rear axle [m]
    h_cg: float = 0.54           # CG height [m]
    R_w: float = 0.335           # Effective rolling radius [m]
    J_w: float = 1.15            # Axle (2 wheels + half-shafts + rotor) inertia [kg*m^2]
    rho_air: float = 1.225       # Air density [kg/m^3]
    CdA: float = 0.61            # Drag area [m^2]
    f_roll: float = 0.010        # Rolling resistance coefficient [-]

    # Dual-Axle PMSM & Gearbox Parameters (Axle-level wheel-side equivalents)
    i_gf: float = 8.8            # Front single-speed reduction ratio
    i_gr: float = 9.2            # Rear single-speed reduction ratio
    Tm_max_f: float = 240.0      # Peak front motor shaft torque [N*m] (-> 2112 N*m axle)
    Tm_max_r: float = 290.0      # Peak rear motor shaft torque [N*m] (-> 2668 N*m axle)
    Pm_max_f: float = 125e3      # Peak front motor mechanical power [W]
    Pm_max_r: float = 155e3      # Peak rear motor mechanical power [W]
    tau_m: float = 0.008         # Electromagnetic torque time constant [s] (8 ms)

    # Electro-Hydraulic Friction Brake (EHB) Parameters
    Th_max_f: float = 4200.0     # Max front axle hydraulic friction torque [N*m]
    Th_max_r: float = 2800.0     # Max rear axle hydraulic friction torque [N*m]
    tau_h: float = 0.075         # Hydraulic pressure build-up lag [s] (75 ms)
    delay_h: float = 0.015       # EHB valve dead-time [s] (15 ms)

    # 75 kWh (96s2p, 192 cells, 106 Ah/cell) NCM811/Graphite Pack Parameters
    N_s: int = 96
    N_p: int = 2
    Q_cell_Ah: float = 106.0     # Nominal single-cell capacity [Ah]
    R_gas: float = 8.31446       # Universal gas constant [J/(mol*K)]
    F_const: float = 96485.3     # Faraday constant [C/mol]
    T_ref_K: float = 298.15      # 25 degC reference [K]
    C_th_pack: float = 195e3     # Pack thermal heat capacity [J/K]
    hA_cool: float = 85.0        # Active liquid cooling conductance [W/K]


def pacejka_mu(slip: float | np.ndarray, mu_peak: float) -> float | np.ndarray:
    """
    Pacejka Magic Formula longitudinal tire friction coefficient mu(lambda)
    scaled consistently across dry (mu_p=0.88, lambda*~0.13), wet (0.46, ~0.11),
    and icy/snowy (0.24, ~0.08) road surfaces, with realistic locked-wheel
    sliding friction drop-off (~0.54 * mu_peak at lambda -> 1.0).
    """
    lam = np.clip(slip, -0.99, 0.99)
    lam_opt = 0.068 + 0.068 * np.clip(mu_peak / 0.90, 0.15, 1.1)
    C = 1.84
    E = 0.62
    B = np.tan(np.pi / (2.0 * C)) / max(lam_opt * (1.0 - E * 0.28), 0.02)
    bx = B * lam
    phi = bx - E * (bx - np.arctan(bx))
    return mu_peak * np.sin(C * np.arctan(phi))


def motor_electrical_power(T_wheel_regen: float, omega_wheel: float, gear_ratio: float, P_max: float) -> tuple[float, float]:
    """
    Compute electrical power recovered at DC bus [W] (positive = charging battery)
    for a given positive wheel regenerative braking torque `T_wheel_regen` [N*m]
    and wheel angular speed `omega_wheel` [rad/s].
    Includes realistic copper (I^2 R), iron/eddy-current, mechanical windage,
    and SiC inverter switching losses, naturally producing the low-speed cutoff boundary.
    Returns (P_dc_rec_W, eta_regen).
    """
    if T_wheel_regen <= 1e-3 or omega_wheel <= 0.15:
        return 0.0, 0.0
    T_m = T_wheel_regen / gear_ratio
    w_m = omega_wheel * gear_ratio
    P_mech = min(T_m * w_m, P_max)

    # Calibrated PMSM + inverter loss model:
    # Copper loss ~ k_cu * T_m^2, Iron loss ~ k_fe * w_m^1.35, Inverter + const loss
    k_cu = 0.095        # W / (N*m)^2  -> at 200 Nm, 3.8 kW copper loss
    k_fe = 0.42         # W / (rad/s)^1.3 -> at 600 rad/s, ~1.7 kW iron loss
    P_inv = 140.0 + 0.014 * P_mech
    P_loss = k_cu * (T_m ** 2) + k_fe * (w_m ** 1.28) + P_inv

    P_dc_rec = P_mech - P_loss
    # Below dynamic low-speed cutoff where copper losses exceed mechanical input, clamp DC regen
    eta = np.clip(P_dc_rec / max(P_mech, 1.0), 0.0, 0.96)
    return float(P_dc_rec), float(eta)


def max_wheel_regen_torque(omega_wheel: float, p: EVBrakingParams, axle: str) -> float:
    """ Torque-speed envelope of front or rear PMSM mapped to the wheel axle [N*m]. """
    ig = p.i_gf if axle == "f" else p.i_gr
    Tm_max = p.Tm_max_f if axle == "f" else p.Tm_max_r
    Pm_max = p.Pm_max_f if axle == "f" else p.Pm_max_r
    w_m = max(omega_wheel * ig, 1.0)
    Tm_avail = min(Tm_max, Pm_max / w_m)
    # Smooth low-speed cutoff below v_x ~ 1.4 m/s (5 km/h) where back-EMF is insufficient
    v_est = omega_wheel * p.R_w
    low_spd_factor = np.clip((v_est - 0.8) / 1.4, 0.0, 1.0)
    return float(Tm_avail * ig * low_spd_factor)


def cell_ocv_and_anode_eq(soc: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """
    Returns (U_ocv_cell [V], U_anode_eq_vs_Li [V]) for NCM811/Graphite cell.
    Graphite equilibrium potential approaches ~0.078 V vs Li/Li+ at high SOC (>80%),
    making high-SOC + cold regenerative pulses highly vulnerable to lithium plating (<0 V).
    """
    s = np.clip(soc, 0.02, 0.995)
    u_ocv = 3.42 + 0.68 * s + 0.14 * (s ** 2) - 0.06 * np.exp(-18.0 * s) + 0.055 * np.exp(12.0 * (s - 1.0))
    # Multi-stage graphite lithiation potential (stages IV -> I, dropping to ~76 mV at SOC=0.90)
    u_an = (
        0.072
        + 0.165 * np.exp(-4.2 * s)
        + 0.038 * np.tanh(-11.0 * (s - 0.52)) + 0.038
        - 0.018 * np.tanh(14.0 * (s - 0.80))
    )
    return u_ocv, u_an


def battery_electro_aging_step(
    P_pack_chg_W: float,
    soc: float,
    T_bat_C: float,
    v_rc: float,
    dt: float,
    p: EVBrakingParams,
) -> dict[str, float]:
    """
    Advance 96s2p battery pack state over `dt` [s] under net DC bus power `P_pack_chg_W`
    (positive = regenerative charging into pack; negative = traction discharging).

    Computes:
      - Cell charging current `I_chg_cell` [A] (>0 during charging)
      - Anode potential `phi_an_V` vs. Li/Li+ (<0 V triggers metallic Li plating!)
      - Instantaneous SEI capacity loss [Ah] (Arrhenius + C-rate enhanced)
      - Instantaneous irreversible Lithium-Plating capacity loss [Ah] (Butler-Volmer overpotential)
    """
    T_K = T_bat_C + 273.15
    u_ocv, u_an_eq = cell_ocv_and_anode_eq(soc)
    u_ocv = float(u_ocv)
    u_an_eq = float(u_an_eq)

    # Arrhenius internal ohmic + charge-transfer resistance (surges 4-6x at 0 degC vs 25 degC!)
    arr_R = float(np.exp((28500.0 / p.R_gas) * (1.0 / T_K - 1.0 / p.T_ref_K)))
    soc_factor = 1.0 + 0.35 * max(0.0, soc - 0.72) / 0.28
    R0_cell = 0.00145 * arr_R * soc_factor        # ~1.45 mOhm at 25C, ~5.1 mOhm at 0C
    R_rc_cell = 0.00095 * arr_R * soc_factor
    tau_rc = 12.0                                 # Polarization time constant [s]

    # Pack power per cell: P_cell_chg = P_pack_chg_W / (N_s * N_p)
    P_cell_chg = P_pack_chg_W / (p.N_s * p.N_p)
    v_eq = u_ocv + v_rc
    # Solve quadratic: R0 * I_chg^2 + v_eq * I_chg - P_cell_chg = 0
    disc = max(v_eq ** 2 + 4.0 * R0_cell * P_cell_chg, 0.04)
    I_chg = (-v_eq + np.sqrt(disc)) / (2.0 * R0_cell)
    I_chg = float(np.clip(I_chg, -320.0, 260.0))  # >0 = charging cell, <0 = discharging

    # Update RC polarization voltage & SOC
    v_rc_next = v_rc + (dt / tau_rc) * (-v_rc + I_chg * R_rc_cell)
    soc_next = float(np.clip(soc + (I_chg * dt) / (3600.0 * p.Q_cell_Ah), 0.02, 0.995))
    v_term_cell = u_ocv + I_chg * R0_cell + v_rc_next

    # Pack lumped thermal update (cooling toward 20C coolant or ambient if cold-soaked)
    Q_joule_pack = (p.N_s * p.N_p) * ((I_chg ** 2) * R0_cell + abs(I_chg * v_rc_next))
    T_sink_C = min(25.0, T_bat_C + 2.0)
    T_next_C = T_bat_C + (dt / p.C_th_pack) * (Q_joule_pack - p.hA_cool * (T_bat_C - T_sink_C))

    # --- Anode Potential phi_an vs. Li/Li+ during regenerative charging (I_chg > 0) ---
    # Anode polarization = SEI film drop + Butler-Volmer charge-transfer + solid-diffusion concentration overpotential
    arr_an = float(np.exp((34000.0 / p.R_gas) * (1.0 / T_K - 1.0 / p.T_ref_K)))
    R_an_eff = 0.00058 * arr_an * (1.0 + 0.85 * max(0.0, soc - 0.65) / 0.35)
    if I_chg > 0.0:
        c_rate = I_chg / p.Q_cell_Ah
        # Tafel/arcsinh charge-transfer overpotential + ohmic SEI film drop
        eta_an_pol = I_chg * R_an_eff + 0.026 * arr_an ** 0.35 * np.arcsinh(0.85 * c_rate)
    else:
        c_rate = abs(I_chg) / p.Q_cell_Ah
        eta_an_pol = I_chg * 0.0004 * arr_an

    phi_an_V = u_an_eq - eta_an_pol  # < 0.0 V vs Li/Li+ => Thermodynamic Li plating condition!
    eta_plating_V = max(0.0, -phi_an_V)

    # --- 1. SEI Capacity Fade Rate [Ah] (Wang et al. 2011 / Keil & Jossen 2016 calibrated) ---
    ah_step = abs(I_chg) * dt / 3600.0
    arr_sei = float(np.exp((-22400.0 / p.R_gas) * (1.0 / T_K - 1.0 / p.T_ref_K)))
    soc_sei_mult = 1.0 + 0.65 * max(0.0, soc - 0.50)
    crate_sei_mult = 1.0 + 0.22 * (c_rate ** 1.35)
    # ~0.015 Ah per 1000 Ah throughput at 25C, 1C -> realistic ~20% fade over 250,000 km
    dQ_sei_Ah = 1.45e-5 * arr_sei * soc_sei_mult * crate_sei_mult * ah_step

    # --- 2. Irreversible Lithium-Plating Capacity Loss [Ah] (Yang et al. 2017 Butler-Volmer) ---
    if eta_plating_V > 0.0 and I_chg > 0.0:
        # Butler-Volmer cathodic plating side reaction accelerated sharply by overpotential magnitude
        bv_term = np.sinh(min((0.5 * p.F_const / (p.R_gas * T_K)) * eta_plating_V, 8.0))
        # Irreversible dead-Li fraction (~32% of plated Li fails to strip and forms secondary SEI)
        dQ_plate_Ah = 2.8e-3 * (eta_plating_V / 0.020 + 0.35) * bv_term * (dt / 3600.0) * p.Q_cell_Ah * 0.08
    else:
        dQ_plate_Ah = 0.0

    return {
        "I_chg_cell_A": I_chg,
        "I_pack_chg_A": I_chg * p.N_p,
        "c_rate": I_chg / p.Q_cell_Ah,
        "V_pack_V": v_term_cell * p.N_s,
        "soc_next": soc_next,
        "v_rc_next": float(v_rc_next),
        "T_next_C": float(T_next_C),
        "phi_an_mV": float(phi_an_V * 1000.0),
        "eta_plating_mV": float(eta_plating_V * 1000.0),
        "dQ_sei_Ah": float(dQ_sei_Ah),
        "dQ_plate_Ah": float(dQ_plate_Ah),
        "dQ_total_Ah": float(dQ_sei_Ah + dQ_plate_Ah),
    }


def max_plating_safe_pack_power(
    soc: float,
    T_bat_C: float,
    v_rc: float,
    p: EVBrakingParams,
    phi_margin_V: float = 0.015,
) -> float:
    """
    Analytical/bisection BMS upper bound on regenerative DC charging power `P_pack_safe_W`
    such that anode potential `phi_an(I_chg, soc, T_bat) >= phi_margin_V` (+15 mV vs Li/Li+).
    """
    lo, hi = 0.0, 220e3
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        st = battery_electro_aging_step(mid, soc, T_bat_C, v_rc, 0.05, p)
        if st["phi_an_mV"] >= phi_margin_V * 1000.0 and st["V_pack_V"] <= p.N_s * 4.22:
            lo = mid
        else:
            hi = mid
    return float(lo)


def build_wltp_and_udds_profiles(dt: float = 0.05) -> dict[str, dict[str, np.ndarray]]:
    """
    Synthesize smooth, physically realistic WLTP-Class-3-like (mixed urban/suburban/extra-urban/highway,
    23.25 km equivalent dynamics condensed into a 600 s multi-regime benchmark) and UDDS urban stop-and-go
    (450 s) speed trajectories `v_ref(t)` [m/s] with realistic deceleration distributions (-0.4 to -3.6 m/s^2).
    """
    profiles = {}

    # 1. WLTP Multi-Phase Representative Cycle (600 s, Low/Medium/High/Extra-High up to 36.5 m/s = 131 km/h)
    t_w = np.arange(0.0, 600.0 + 1e-9, dt)
    wp_t = np.array([
        0, 12, 26, 38, 48, 62, 78, 92, 105, 122, 138, 150,          # Urban Low (0-56 km/h)
        165, 185, 202, 215, 235, 255, 272, 286, 305, 322, 336,       # Suburban Medium (0-76 km/h)
        355, 382, 405, 420, 445, 468, 485,                           # Extra-Urban High (0-97 km/h)
        508, 538, 558, 572, 588, 600                                 # Highway Extra-High (up to 131 km/h + hard decels)
    ], dtype=float)
    wp_v = np.array([
        0.0, 11.5, 14.8, 3.2, 0.0, 15.6, 13.0, 0.0, 12.4, 15.2, 4.0, 0.0,
        14.0, 21.2, 11.5, 20.4, 21.8, 6.5, 0.0, 18.5, 21.5, 8.0, 0.0,
        19.5, 26.8, 15.0, 25.4, 27.1, 9.2, 0.0,
        24.0, 36.4, 21.0, 34.8, 14.5, 0.0
    ], dtype=float)
    v_raw = np.interp(t_w, wp_t, wp_v)
    # Smooth with 2.2 s Gaussian kernel so accelerations/jerks match real vehicle chassis capabilities
    win = int(round(2.2 / dt))
    kern = np.exp(-0.5 * (np.linspace(-2.5, 2.5, 2 * win + 1) ** 2))
    kern /= np.sum(kern)
    v_w = np.convolve(np.pad(v_raw, win, mode="edge"), kern, mode="valid")
    v_w = np.maximum(v_w, 0.0)
    a_w = np.gradient(v_w, dt)
    profiles["WLTP"] = {"t": t_w, "v_ref": v_w, "a_ref": a_w}

    # 2. UDDS Stop-and-Go Urban Cycle (450 s, frequent city braking stops from 12-25 m/s)
    t_u = np.arange(0.0, 450.0 + 1e-9, dt)
    u_t = np.array([
        0, 14, 28, 39, 46, 62, 78, 90, 98, 115, 135, 152, 162,
        180, 202, 218, 228, 246, 264, 278, 288, 308, 326, 340, 350,
        368, 390, 406, 418, 434, 450
    ], dtype=float)
    u_v = np.array([
        0.0, 13.8, 15.2, 2.0, 0.0, 16.5, 14.2, 0.0, 0.0, 24.5, 25.1, 5.0, 0.0,
        15.8, 17.4, 3.5, 0.0, 16.9, 15.0, 0.0, 0.0, 19.2, 16.8, 2.2, 0.0,
        14.6, 18.2, 6.0, 15.4, 7.5, 0.0
    ], dtype=float)
    vu_raw = np.interp(t_u, u_t, u_v)
    v_u = np.convolve(np.pad(vu_raw, win, mode="edge"), kern, mode="valid")
    v_u = np.maximum(v_u, 0.0)
    a_u = np.gradient(v_u, dt)
    profiles["UDDS"] = {"t": t_u, "v_ref": v_u, "a_ref": a_u}

    return profiles

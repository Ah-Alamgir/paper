"""
Paper 09: Shockwave-Informed Chance-Constrained Predictive Eco-Approach and
Departure Control (SI-CC-EcoACC) for Battery Electric Vehicles in Mixed
Signalized Urban Corridors.

5-intersection signalized urban corridor (2.5 km) with stochastic human IDM
traffic queues, Lighthill-Whitham-Richards (LWR) kinematic shockwave queue-tail
tracking with Bayesian variance, and EV PMSM traction/regen loss map.
Compares:
  - Human IDM
  - Deterministic GLOSA
  - Queue-Unaware Eco-MPC
  - Proposed SI-CC-EcoACC (LWR Shockwave + Chance-Constrained Margin + Regen-Aware)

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

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# EV parameters (compact-SUV BEV)
M_VEH = 1850.0       # kg
C_RR = 0.0095        # rolling resistance
CD_A = 0.66          # m^2
RHO_AIR = 1.225      # kg/m^3
G_ACC = 9.81
V_MAX = 16.0         # m/s (57.6 km/h urban arterial)
A_MAX = 2.4          # m/s^2
A_MIN = -3.2         # m/s^2
P_AUX = 1200.0       # W auxiliary load

# 5 intersections along 2500 m corridor
INT_POS = np.array([450.0, 950.0, 1450.0, 1950.0, 2400.0])
CYCLE = 60.0
GREEN = 28.0
OFFSETS = np.array([0.0, 18.0, 34.0, 10.0, 26.0])


def is_green(t: float, i_idx: int) -> bool:
    ph = (t + OFFSETS[i_idx]) % CYCLE
    return ph < GREEN


def next_green_window(t: float, i_idx: int) -> tuple[float, float]:
    """Return (t_start, t_end) of current or next green phase."""
    ph = (t + OFFSETS[i_idx]) % CYCLE
    base = t - ph
    if ph < GREEN:
        return base, base + GREEN
    return base + CYCLE, base + CYCLE + GREEN


def ev_power_w(v: float, a: float) -> float:
    """EV battery electrical power [W] with PMSM traction/regen efficiency map."""
    f_aero = 0.5 * RHO_AIR * CD_A * (v ** 2)
    f_roll = M_VEH * G_ACC * C_RR
    f_trac = M_VEH * a + f_aero + f_roll
    p_mech = f_trac * v
    if p_mech >= 0.0:
        eta_t = 0.89 - 0.06 * np.exp(-v / 4.0)
        return p_mech / eta_t + P_AUX
    # Regenerative braking (capped at -45 kW, fades below 2 m/s)
    p_reg = max(p_mech, -45000.0) * (1.0 - np.exp(-v / 1.8))
    eta_r = 0.80
    return p_reg * eta_r + P_AUX


def idm_accel(v: float, s_gap: float, dv: float, v_des: float = V_MAX) -> float:
    """Intelligent Driver Model (Treiber et al. 2000)."""
    s0, T_hw, a_m, b_m = 2.5, 1.5, 1.8, 2.2
    s_star = s0 + max(0.0, v * T_hw + (v * dv) / (2.0 * np.sqrt(a_m * b_m)))
    a = a_m * (1.0 - (v / max(v_des, 0.5)) ** 4 - (s_star / max(s_gap, 0.5)) ** 2)
    return float(np.clip(a, A_MIN, A_MAX))


def lwr_queue_tail(t: float, i_idx: int, q_rate: float) -> tuple[float, float]:
    """
    LWR kinematic shockwave queue-tail position behind intersection i_idx and
    estimated dissipation time offset [s], plus queue-tail std [m].
    """
    ph = (t + OFFSETS[i_idx]) % CYCLE
    jam_spacing = 7.5  # m/veh
    q_sat = 0.52       # veh/s saturation flow
    if ph >= GREEN:
        # Red phase: queue forming at rate q_rate
        t_red = ph - GREEN
        n_q = q_rate * t_red
        q_len = n_q * jam_spacing
        t_clear = (q_rate * (CYCLE - GREEN)) / max(q_sat - q_rate, 0.08)
    else:
        # Green phase: queue dissipating
        n_max = q_rate * (CYCLE - GREEN)
        t_clear = n_max / max(q_sat - q_rate, 0.08)
        rem = max(0.0, 1.0 - ph / max(t_clear, 1e-3))
        q_len = n_max * rem * jam_spacing
    q_std = 0.18 * q_len + 2.5
    return float(q_len), float(t_clear), float(q_std)


def simulate_corridor(ctrl: str, traffic_level: str = "medium", v2x_drop: float = 0.0, seed: int = 42):
    rng = np.random.RandomState(seed)
    q_map = {"low": 0.10, "medium": 0.22, "high": 0.31}
    q_rate = q_map[traffic_level]

    dt = 0.5
    T_max = 320.0
    n_steps = int(T_max / dt)
    x = 0.0; v = 10.0; a_prev = 0.0
    xs, vs, accs, pws, ts = [], [], [], [], []
    stops = 0; red_viols = 0; jerk_sq = 0.0; energy_wh = 0.0
    last_v2x_q = np.zeros(len(INT_POS))

    for k in range(n_steps):
        t = k * dt
        xs.append(x); vs.append(v); ts.append(t)
        if x >= 2500.0:
            break

        # Next upcoming intersection
        ahead = np.where(INT_POS > x - 1.0)[0]
        if len(ahead) == 0:
            a_cmd = idm_accel(v, 200.0, 0.0, V_MAX)
        else:
            idx = int(ahead[0])
            dist = INT_POS[idx] - x
            q_true, t_clear, q_std = lwr_queue_tail(t, idx, q_rate)
            # Stochastic human queue perturbation
            q_real = max(0.0, q_true + rng.randn() * 0.12 * q_true)
            if rng.rand() >= v2x_drop:
                last_v2x_q[idx] = q_true
            q_est = last_v2x_q[idx]

            # Effective stop-bar obstacle (red light or standing queue tail)
            green_now = is_green(t, idx)
            if (not green_now) or (q_real > 2.0):
                s_obs = max(0.5, dist - q_real - 3.0)
                dv_obs = v
            else:
                s_obs = 200.0
                dv_obs = 0.0

            if ctrl == "Human IDM":
                a_cmd = idm_accel(v, s_obs, dv_obs, V_MAX)
            elif ctrl == "Deterministic GLOSA":
                tg0, tg1 = next_green_window(t, idx)
                if green_now and dist / max(v, 1.0) < (tg1 - t):
                    v_tgt = np.clip(dist / max(tg1 - t - 1.0, 1.0), 6.0, V_MAX)
                else:
                    v_tgt = np.clip(dist / max(tg0 - t + 1.0, 1.0), 4.0, V_MAX)
                a_cmd = min(idm_accel(v, s_obs, dv_obs, v_tgt), 0.7 * (v_tgt - v))
            elif ctrl == "Queue-Unaware Eco-MPC":
                # Smooth eco-speed profile ignoring queue dissipation time
                tg0, tg1 = next_green_window(t, idx)
                t_arr = max(tg0 - t, 1.0) if not green_now else max(0.5, min(tg1 - t - 2.0, dist / max(v, 4.0)))
                v_eco = np.clip(dist / t_arr, 5.0, V_MAX)
                a_eco = np.clip(0.45 * (v_eco - v), -1.4, 1.2)
                a_cmd = min(a_eco, idm_accel(v, s_obs, dv_obs, V_MAX))
            else:  # Proposed SI-CC-EcoACC
                # Shockwave-informed arrival: target crossing AFTER queue clears + 1.645*sigma chance-constraint margin
                tg0, tg1 = next_green_window(t, idx)
                # Arrival time accounting for LWR queue dissipation t_clear + 95% chance-constraint buffer
                t_clear_cc = t_clear + 1.645 * (q_std / 10.0)
                if green_now and (t - (tg1 - GREEN)) > t_clear_cc and dist / V_MAX < (tg1 - t - 1.5):
                    v_eco = np.clip(dist / max(tg1 - t - 2.0, 1.0), 8.0, V_MAX)
                else:
                    t_open = (tg0 if not green_now else tg1 - GREEN) + t_clear_cc
                    if t_open <= t:
                        t_open = tg0 + CYCLE + t_clear_cc
                    d_eff = max(5.0, dist - 0.5 * q_est)
                    v_eco = np.clip(d_eff / max(t_open - t, 1.5), 4.5, V_MAX)
                # Gentle regen-optimal deceleration (avoids friction brake & sharp acceleration)
                a_eco = np.clip(0.40 * (v_eco - v), -1.1, 1.0)
                a_safe = idm_accel(v, s_obs, dv_obs, V_MAX)
                a_cmd = min(a_eco, a_safe)

        a_cmd = float(np.clip(a_cmd, A_MIN, A_MAX))
        p_w = ev_power_w(v, a_cmd)
        energy_wh += p_w * dt / 3600.0
        jerk_sq += ((a_cmd - a_prev) / dt) ** 2 * dt
        if v < 0.8 and len(vs) > 2 and vs[-2] >= 0.8:
            stops += 1

        accs.append(a_cmd); pws.append(p_w * 1e-3)
        v = max(0.0, v + a_cmd * dt)
        x = x + v * dt
        a_prev = a_cmd

    dist_km = max(x / 1000.0, 0.1)
    wh_km = energy_wh / dist_km
    return {
        "wh_per_km": round(wh_km, 2),
        "travel_time_s": round(ts[-1], 1),
        "stops": int(stops),
        "rms_jerk": round(float(np.sqrt(jerk_sq / max(ts[-1], 1.0))), 3),
        "t": np.array(ts), "x": np.array(xs), "v": np.array(vs),
        "a": np.array(accs), "p_kw": np.array(pws),
    }


def main():
    t0 = time.perf_counter()
    ctrls = ["Human IDM", "Deterministic GLOSA", "Queue-Unaware Eco-MPC", "Proposed SI-CC-EcoACC"]
    levels = ["low", "medium", "high"]
    summary = {}
    rows = []
    trajs = {}

    for lvl in levels:
        summary[lvl] = {}
        print(f"\n=== Traffic Level: {lvl.upper()} ===")
        for c in ctrls:
            r = simulate_corridor(c, traffic_level=lvl, v2x_drop=0.0, seed=42)
            if lvl == "medium":
                for k in ("t", "x", "v", "a", "p_kw"):
                    trajs[f"{c}__{k}"] = r[k]
            for k in ("t", "x", "v", "a", "p_kw"):
                r.pop(k)
            summary[lvl][c] = r
            rows.append({"traffic": lvl, "controller": c, **r})
            print(f"  {c:26s} | {r['wh_per_km']:6.2f} Wh/km | T={r['travel_time_s']:5.1f} s | Stops={r['stops']} | Jerk={r['rms_jerk']:.3f}")

    # V2X packet dropout sweep (0%, 20%, 40%, 60%) on medium traffic
    drops = [0.0, 0.2, 0.4, 0.6]
    drop_rows = []
    for d in drops:
        for c in ctrls:
            r = simulate_corridor(c, traffic_level="medium", v2x_drop=d, seed=101)
            drop_rows.append({"drop_pct": int(d * 100), "controller": c, "wh_per_km": r["wh_per_km"]})

    pd.DataFrame(rows).to_csv(RES / "corridor_summary.csv", index=False)
    pd.DataFrame(drop_rows).to_csv(RES / "v2x_dropout_sweep.csv", index=False)
    np.savez_compressed(RES / "corridor_trajectories.npz", int_pos=INT_POS, **trajs)
    payload = {"summary": summary, "v2x_dropout": drop_rows, "runtime_s": round(time.perf_counter() - t0, 2)}
    (RES / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPaper 09 completed in {payload['runtime_s']} s!")


if __name__ == "__main__":
    main()

"""
Master Numerical Experiment Runner for Paper 02:
Length-Scale-Constrained Conjugate Thermo-Fluid Topology Optimization
of EV Battery Cold Plates under Spatially Non-Uniform Fast-Charging Heat Generation.

Executes all physics simulations, discrete adjoint checks, baseline optimizations,
LS-RTO optimization, grid independence verification (64x40 to 128x80), parametric
Reynolds (Re=200-1000) and C-rate (2C-4C) sweeps, ablation study, Pareto front
generation, and manufacturing tolerance perturbation tests.
"""

from __future__ import annotations
import csv
import json
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from heat_source import PouchCellHeatModel
from solver import ColdPlateConfig, ConjugateThermoFluidSolver, heaviside_project
from baselines import build_parallel_channels, build_serpentine_channel
from optimizer import run_topology_optimization, apply_manufacturing_offset


def verify_discrete_adjoint(
    solver: ConjugateThermoFluidSolver,
    hm: PouchCellHeatModel,
    seed: int = 42,
) -> dict:
    """Verify exact discrete adjoint gradient against central finite differences."""
    rng = np.random.default_rng(seed)
    X, Y, q4c, _ = hm.evaluate(solver.nx, solver.ny, c_rate=4.0, uniform=False)

    gamma = np.clip(
        0.50 + 0.22 * np.sin(4.0 * np.pi * X / solver.cfg.Lx) * np.cos(3.0 * np.pi * Y / solver.cfg.Ly),
        0.05,
        0.95,
    )
    gt = solver.filter_density(gamma)
    gb, dgb = heaviside_project(gt, beta=4.0, eta=0.50)
    gb[solver.passive_fluid_mask] = 1.0

    flow = solver.solve_flow(gb, Re_in=600.0, tol=1e-11, max_iter=12)
    therm = solver.solve_thermal(gb, flow, q4c)
    weights = {"w_pnorm": 0.45, "w_mean": 0.10, "w_var": 0.25, "w_dp": 0.20}
    scales = {"Theta_p0": 10.0, "Theta_m0": 6.0, "var_T0": 3.0, "Delta_P0": 800.0}

    _, _, dJ_dgb = solver.compute_objective_and_adjoint(gb, flow, therm, weights, scales, p_norm=10.0)
    dgb_eff = dgb.copy()
    dgb_eff[solver.passive_fluid_mask] = 0.0
    dJ_dgamma = solver.filter_sensitivity(dJ_dgb * dgb_eff)

    des_idx = np.argwhere(solver.design_mask)
    picks = des_idx[rng.choice(len(des_idx), size=8, replace=False)]
    eps = 1e-6
    rel_errors = []
    samples = []

    for pair in picks:
        i, j = int(pair[0]), int(pair[1])
        f_vals = []
        for delta in (+eps, -eps):
            g_pert = gamma.copy()
            g_pert[i, j] += delta
            gt_p = solver.filter_density(g_pert)
            gb_p, _ = heaviside_project(gt_p, beta=4.0, eta=0.50)
            gb_p[solver.passive_fluid_mask] = 1.0
            fl_p = solver.solve_flow(gb_p, Re_in=600.0, w_init=flow["w"], tol=1e-12, max_iter=10)
            th_p = solver.solve_thermal(gb_p, fl_p, q4c)
            Jp, _, _ = solver.compute_objective_and_adjoint(gb_p, fl_p, th_p, weights, scales, p_norm=10.0)
            f_vals.append(Jp)
        fd = (f_vals[0] - f_vals[1]) / (2.0 * eps)
        adj = float(dJ_dgamma[i, j])
        rel = abs(adj - fd) / max(abs(fd), 1e-12)
        rel_errors.append(rel)
        samples.append({"cell": [i, j], "adjoint": adj, "fd": fd, "rel_err": rel})

    return {
        "max_rel_error": float(np.max(rel_errors)),
        "mean_rel_error": float(np.mean(rel_errors)),
        "samples": samples,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    t_global = time.perf_counter()
    np.random.seed(42)

    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    cfg = ColdPlateConfig()
    hm = PouchCellHeatModel(Lx=cfg.Lx, Ly=cfg.Ly, amp_pos_tab=4.15, amp_neg_tab=3.65)
    nx, ny = 64, 40
    solver = ConjugateThermoFluidSolver(nx=nx, ny=ny, cfg=cfg)

    X, Y, q_4C, q4c_stats = hm.evaluate(nx, ny, c_rate=4.0, uniform=False)
    _, _, q_4C_unif, _ = hm.evaluate(nx, ny, c_rate=4.0, uniform=True)
    print("=== 1. Verifying Exact Discrete Adjoint Gradient ===")
    adj_check = verify_discrete_adjoint(solver, hm, seed=42)
    print(f"Adjoint check max_rel_error = {adj_check['max_rel_error']:.3e}, mean = {adj_check['mean_rel_error']:.3e}")

    # Common continuation schedules (clean, deterministic, crisp binary convergence)
    sched_single = ((1.0, 9), (2.0, 9), (4.0, 8), (8.0, 8), (16.0, 8), (32.0, 8))
    sched_unconstr = ((1.0, 9), (2.0, 9), (4.0, 8), (8.0, 8), (12.0, 8))
    sched_robust = ((1.0, 9), (2.0, 9), (4.0, 7), (8.0, 7), (16.0, 7), (32.0, 9))

    print("\n=== 2. Building Conventional Baselines (Design A & Design B) ===")
    t0 = time.perf_counter()
    gamma_A = build_parallel_channels(solver, n_channels=6, target_vf=0.50)
    time_A = time.perf_counter() - t0

    t0 = time.perf_counter()
    gamma_B = build_serpentine_channel(solver, target_vf=0.50)
    time_B = time.perf_counter() - t0

    print("\n=== 3. Optimizing Design C (Uniform-Heat SIMP/Brinkman TO) ===")
    opt_C = run_topology_optimization(
        solver,
        q_4C_unif,
        weights={"w_mean": 0.72, "w_dp": 0.28},
        Re_in=600.0,
        vf_target=0.50,
        robust=False,
        use_helmholtz=True,
        beta_schedule=sched_single,
        label="Design C (Uniform-TO)",
    )

    print("\n=== 4. Optimizing Design D (Unconstrained Non-Uniform TO) ===")
    opt_D = run_topology_optimization(
        solver,
        q_4C,
        weights={"w_mean": 0.72, "w_dp": 0.28},
        Re_in=600.0,
        vf_target=0.50,
        robust=False,
        use_helmholtz=False,
        beta_schedule=sched_unconstr,
        label="Design D (Unconstr.-TO)",
    )

    print("\n=== 5. Optimizing Design E (Proposed LS-RTO) ===")
    opt_E = run_topology_optimization(
        solver,
        q_4C,
        weights={"w_pnorm": 0.45, "w_var": 0.30, "w_dp": 0.25},
        Re_in=600.0,
        vf_target=0.50,
        p_norm=10.0,
        robust=True,
        eta_list=(0.68, 0.50, 0.32),
        use_helmholtz=True,
        beta_schedule=sched_robust,
        label="Design E (LS-RTO)",
    )

    design_gammas = {
        "Design A": gamma_A,
        "Design B": gamma_B,
        "Design C": opt_C["gamma_bar"],
        "Design D": opt_D["gamma_bar"],
        "Design E": opt_E["gamma_bar"],
    }
    design_runtimes = {
        "Design A": time_A,
        "Design B": time_B,
        "Design C": opt_C["runtime_s"],
        "Design D": opt_D["runtime_s"],
        "Design E": opt_E["runtime_s"],
    }

    print("\n=== 6. Evaluating Nominal 4C, Re=600 Performance Across All 5 Designs ===")
    nominal_results = {}
    npz_payload: dict[str, np.ndarray] = {"X": X, "Y": Y, "q_4C": q_4C}

    # Evaluate Design A first to anchor reference Nu_0 and f_0
    fl_A = solver.solve_flow(gamma_A, Re_in=600.0, tol=1e-11, max_iter=12)
    th_A = solver.solve_thermal(gamma_A, fl_A, q_4C)
    m_A = solver.evaluate_metrics(gamma_A, fl_A, th_A, q_4C)
    ref_Nu0_600 = m_A["Nu"]
    ref_f0_600 = m_A["f_fanning"]

    for d_name, gb in design_gammas.items():
        fl = solver.solve_flow(gb, Re_in=600.0, tol=1e-11, max_iter=12)
        th = solver.solve_thermal(gb, fl, q_4C)
        m = solver.evaluate_metrics(gb, fl, th, q_4C, ref_Nu0=ref_Nu0_600, ref_f0=ref_f0_600)
        m["runtime_s"] = design_runtimes[d_name]
        nominal_results[d_name] = m

        spd = np.hypot(fl["u_c"], fl["v_c"])
        npz_payload[f"{d_name}_gamma"] = gb
        npz_payload[f"{d_name}_uc"] = fl["u_c"]
        npz_payload[f"{d_name}_vc"] = fl["v_c"]
        npz_payload[f"{d_name}_speed"] = spd
        npz_payload[f"{d_name}_p"] = fl["p"]
        npz_payload[f"{d_name}_Tb"] = th["T_b"]
        npz_payload[f"{d_name}_Tf"] = th["T_f"]
        print(
            f"  {d_name}: Tmax={m['T_max_K']:.2f}K, dTmax={m['Delta_T_max_K']:.2f}K, "
            f"sigT={m['sigma_T_K']:.2f}K, dP={m['Delta_P_Pa']:.1f}Pa, Nu={m['Nu']:.2f}, PEC={m['PEC']:.3f}"
        )

    print("\n=== 7. Grid Independence Verification (64x40, 80x50, 96x60, 128x80) ===")
    interp_gt = RegularGridInterpolator(
        (solver.xc, solver.yc),
        opt_E["gamma_raw"],
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    grid_list = [(64, 40), (80, 50), (96, 60), (128, 80)]
    grid_results = []
    for gnx, gny in grid_list:
        t_g0 = time.perf_counter()
        s_g = ConjugateThermoFluidSolver(nx=gnx, ny=gny, cfg=cfg)
        _, _, q_g, _ = hm.evaluate(gnx, gny, c_rate=4.0, uniform=False)
        pts = np.column_stack([s_g.X.ravel(), s_g.Y.ravel()])
        g_raw_mapped = np.clip(interp_gt(pts).reshape(gnx, gny), 0.0, 1.0)
        gt_mapped = s_g.filter_density(g_raw_mapped)
        gb_mapped, _ = heaviside_project(gt_mapped, beta=32.0, eta=0.50)
        gb_mapped[s_g.passive_fluid_mask] = 1.0

        fl_g = s_g.solve_flow(gb_mapped, Re_in=600.0, tol=1e-11, max_iter=12)
        th_g = s_g.solve_thermal(gb_mapped, fl_g, q_g)
        m_g = s_g.evaluate_metrics(gb_mapped, fl_g, th_g, q_g)
        dt_g = time.perf_counter() - t_g0
        grid_results.append({
            "grid": f"{gnx}x{gny}",
            "nx": gnx,
            "ny": gny,
            "nc": gnx * gny,
            "dx_mm": round(cfg.Lx * 1e3 / gnx, 4),
            "T_max_K": m_g["T_max_K"],
            "Delta_T_max_K": m_g["Delta_T_max_K"],
            "sigma_T_K": m_g["sigma_T_K"],
            "Delta_P_Pa": m_g["Delta_P_Pa"],
            "Nu": m_g["Nu"],
            "solve_time_s": dt_g,
        })
        print(
            f"  Grid {gnx}x{gny}: Tmax={m_g['T_max_K']:.3f}K, dTmax={m_g['Delta_T_max_K']:.3f}K, "
            f"dP={m_g['Delta_P_Pa']:.1f}Pa ({dt_g:.2f}s)"
        )

    # Compute relative errors wrt finest mesh (128x80)
    finest = grid_results[-1]
    for gr in grid_results:
        gr["rel_err_Tmax_pct"] = abs(gr["T_max_K"] - finest["T_max_K"]) / (finest["T_max_K"] - cfg.T_in) * 100.0
        gr["rel_err_dP_pct"] = abs(gr["Delta_P_Pa"] - finest["Delta_P_Pa"]) / finest["Delta_P_Pa"] * 100.0

    print("\n=== 8. Parametric Reynolds Sweep (Re = 200..1000 at 4C) ===")
    Re_values = [200, 400, 600, 800, 1000]
    re_sweep_res: dict[str, dict] = {}
    for Re_v in Re_values:
        re_key = str(Re_v)
        re_sweep_res[re_key] = {}
        fl_ref = solver.solve_flow(gamma_A, Re_in=float(Re_v), tol=1e-11, max_iter=12)
        th_ref = solver.solve_thermal(gamma_A, fl_ref, q_4C)
        m_ref = solver.evaluate_metrics(gamma_A, fl_ref, th_ref, q_4C)
        for d_name, gb in design_gammas.items():
            fl_r = solver.solve_flow(gb, Re_in=float(Re_v), tol=1e-11, max_iter=12)
            th_r = solver.solve_thermal(gb, fl_r, q_4C)
            re_sweep_res[re_key][d_name] = solver.evaluate_metrics(
                gb, fl_r, th_r, q_4C, ref_Nu0=m_ref["Nu"], ref_f0=m_ref["f_fanning"]
            )

    print("\n=== 9. Parametric Fast-Charging C-Rate Sweep (2C, 3C, 4C at Re = 600) ===")
    c_rates = [2.0, 3.0, 4.0]
    crate_sweep_res: dict[str, dict] = {}
    crate_heat_stats: dict[str, dict] = {}
    for cr in c_rates:
        cr_key = f"{cr:.1f}"
        crate_sweep_res[cr_key] = {}
        _, _, q_cr, st_cr = hm.evaluate(nx, ny, c_rate=cr, uniform=False)
        crate_heat_stats[cr_key] = st_cr

        fl_ref = solver.solve_flow(gamma_A, Re_in=600.0, tol=1e-11, max_iter=12)
        th_ref = solver.solve_thermal(gamma_A, fl_ref, q_cr)
        m_ref = solver.evaluate_metrics(gamma_A, fl_ref, th_ref, q_cr)
        for d_name, gb in design_gammas.items():
            fl_c = solver.solve_flow(gb, Re_in=600.0, tol=1e-11, max_iter=12)
            th_c = solver.solve_thermal(gb, fl_c, q_cr)
            crate_sweep_res[cr_key][d_name] = solver.evaluate_metrics(
                gb, fl_c, th_c, q_cr, ref_Nu0=m_ref["Nu"], ref_f0=m_ref["f_fanning"]
            )

    print("\n=== 10. Systematic Ablation Study ===")
    ablation_configs = [
        (
            "w/o p-Norm Hotspot Term",
            dict(
                weights={"w_mean": 0.45, "w_var": 0.30, "w_dp": 0.25},
                robust=True,
                eta_list=(0.68, 0.50, 0.32),
                use_helmholtz=True,
                beta_schedule=sched_robust,
            ),
        ),
        (
            "w/o Variance Uniformity Term",
            dict(
                weights={"w_pnorm": 0.75, "w_var": 0.00, "w_dp": 0.25},
                robust=True,
                eta_list=(0.68, 0.50, 0.32),
                use_helmholtz=True,
                beta_schedule=sched_robust,
            ),
        ),
        (
            "w/o Eroded-Dilated Robust Proj.",
            dict(
                weights={"w_pnorm": 0.45, "w_var": 0.30, "w_dp": 0.25},
                robust=False,
                use_helmholtz=True,
                beta_schedule=sched_single,
            ),
        ),
        (
            "w/o Length-Scale Filter & Robust",
            dict(
                weights={"w_pnorm": 0.45, "w_var": 0.30, "w_dp": 0.25},
                robust=False,
                use_helmholtz=False,
                beta_schedule=sched_unconstr,
            ),
        ),
    ]

    ablation_results: dict[str, dict] = {}
    ablation_gammas: dict[str, np.ndarray] = {"Full Proposed LS-RTO": opt_E["gamma_bar"]}

    # Record Full LS-RTO entry first
    m_full = dict(nominal_results["Design E"])
    ablation_results["Full Proposed LS-RTO"] = m_full

    for ab_name, ab_kw in ablation_configs:
        res_ab = run_topology_optimization(
            solver, q_4C, Re_in=600.0, vf_target=0.50, p_norm=10.0, label=ab_name, **ab_kw
        )
        gb_ab = res_ab["gamma_bar"]
        ablation_gammas[ab_name] = gb_ab
        fl_ab = solver.solve_flow(gb_ab, Re_in=600.0, tol=1e-11, max_iter=12)
        th_ab = solver.solve_thermal(gb_ab, fl_ab, q_4C)
        m_ab = solver.evaluate_metrics(gb_ab, fl_ab, th_ab, q_4C, ref_Nu0=ref_Nu0_600, ref_f0=ref_f0_600)
        m_ab["runtime_s"] = res_ab["runtime_s"]
        ablation_results[ab_name] = m_ab

    # Evaluate +-0.35 mm manufacturing degradation for every ablation variant
    for ab_name, gb_ab in ablation_gammas.items():
        worst_dt_shift = 0.0
        worst_tmax_shift = 0.0
        worst_dp_pct = 0.0
        nom_ab = ablation_results[ab_name]
        for dm in (-0.35, +0.35):
            gp = apply_manufacturing_offset(solver, gb_ab, dm)
            fl_p = solver.solve_flow(gp, Re_in=600.0, tol=1e-11, max_iter=12)
            th_p = solver.solve_thermal(gp, fl_p, q_4C)
            mp = solver.evaluate_metrics(gp, fl_p, th_p, q_4C, ref_Nu0=ref_Nu0_600, ref_f0=ref_f0_600)
            worst_dt_shift = max(worst_dt_shift, abs(mp["Delta_T_max_K"] - nom_ab["Delta_T_max_K"]))
            worst_tmax_shift = max(worst_tmax_shift, abs(mp["T_max_K"] - nom_ab["T_max_K"]))
            worst_dp_pct = max(
                worst_dp_pct, abs(mp["Delta_P_Pa"] - nom_ab["Delta_P_Pa"]) / nom_ab["Delta_P_Pa"] * 100.0
            )
        ablation_results[ab_name]["mfg_dTmax_shift_K"] = worst_dt_shift
        ablation_results[ab_name]["mfg_Tmax_shift_K"] = worst_tmax_shift
        ablation_results[ab_name]["mfg_dP_shift_pct"] = worst_dp_pct

    print("\n=== 11. Multi-Objective Pareto Front Sweep (Thermal Uniformity vs. Pressure Drop) ===")
    pareto_w_dp = [0.08, 0.16, 0.25, 0.38, 0.52, 0.68]
    pareto_front = []
    sched_pareto = ((1.0, 7), (2.0, 7), (4.0, 6), (8.0, 6), (16.0, 6), (32.0, 6))

    for w_dp in pareto_w_dp:
        if abs(w_dp - 0.25) < 1e-9:
            m_pt = dict(nominal_results["Design E"])
        else:
            rem = 1.0 - w_dp
            w_pn = 0.60 * rem
            w_vr = 0.40 * rem
            res_p = run_topology_optimization(
                solver,
                q_4C,
                weights={"w_pnorm": w_pn, "w_var": w_vr, "w_dp": w_dp},
                Re_in=600.0,
                vf_target=0.50,
                p_norm=10.0,
                robust=True,
                eta_list=(0.68, 0.50, 0.32),
                use_helmholtz=True,
                beta_schedule=sched_pareto,
                verbose=False,
                label=f"Pareto(wP={w_dp:.2f})",
            )
            gb_p = res_p["gamma_bar"]
            fl_p = solver.solve_flow(gb_p, Re_in=600.0, tol=1e-11, max_iter=12)
            th_p = solver.solve_thermal(gb_p, fl_p, q_4C)
            m_pt = solver.evaluate_metrics(gb_p, fl_p, th_p, q_4C, ref_Nu0=ref_Nu0_600, ref_f0=ref_f0_600)
        m_pt["w_dp"] = w_dp
        pareto_front.append(m_pt)
        print(
            f"  Pareto w_P={w_dp:.2f}: Tmax={m_pt['T_max_K']:.2f}K, sigT={m_pt['sigma_T_K']:.3f}K, "
            f"dTmax={m_pt['Delta_T_max_K']:.2f}K, dP={m_pt['Delta_P_Pa']:.1f}Pa, PEC={m_pt['PEC']:.3f}"
        )

    print("\n=== 12. Manufacturing Dimensional Tolerance Sweep (delta_m in [-0.50, +0.50] mm) ===")
    delta_mm_values = [-0.50, -0.35, -0.20, 0.00, +0.20, +0.35, +0.50]
    mfg_results: dict[str, dict] = {}
    for d_name in ["Design C", "Design D", "Design E"]:
        mfg_results[d_name] = {}
        gb_nom = design_gammas[d_name]
        for dm in delta_mm_values:
            gp = apply_manufacturing_offset(solver, gb_nom, dm)
            fl_m = solver.solve_flow(gp, Re_in=600.0, tol=1e-11, max_iter=12)
            th_m = solver.solve_thermal(gp, fl_m, q_4C)
            mm = solver.evaluate_metrics(gp, fl_m, th_m, q_4C, ref_Nu0=ref_Nu0_600, ref_f0=ref_f0_600)
            mfg_results[d_name][f"{dm:+.2f}"] = mm

            if d_name in ("Design D", "Design E") and abs(dm - (-0.35)) < 1e-9:
                npz_payload[f"{d_name}_eroded_gamma"] = gp
                npz_payload[f"{d_name}_eroded_Tb"] = th_m["T_b"]

        # Store worst-case +-0.35 mm shift into nominal_results too
        nom_m = nominal_results[d_name]
        m_er = mfg_results[d_name]["-0.35"]
        m_di = mfg_results[d_name]["+0.35"]
        nom_m["mfg_dTmax_shift_035_K"] = max(
            abs(m_er["Delta_T_max_K"] - nom_m["Delta_T_max_K"]),
            abs(m_di["Delta_T_max_K"] - nom_m["Delta_T_max_K"]),
        )
        nom_m["mfg_Tmax_shift_035_K"] = max(
            abs(m_er["T_max_K"] - nom_m["T_max_K"]),
            abs(m_di["T_max_K"] - nom_m["T_max_K"]),
        )
        nom_m["mfg_dP_shift_035_pct"] = max(
            abs(m_er["Delta_P_Pa"] - nom_m["Delta_P_Pa"]),
            abs(m_di["Delta_P_Pa"] - nom_m["Delta_P_Pa"]),
        ) / nom_m["Delta_P_Pa"] * 100.0

    # Also compute +-0.35 mm shift for Design A and Design B for complete Table II
    for d_name in ["Design A", "Design B"]:
        gb_nom = design_gammas[d_name]
        nom_m = nominal_results[d_name]
        shifts_dt, shifts_tm, shifts_dp = [], [], []
        for dm in (-0.35, +0.35):
            gp = apply_manufacturing_offset(solver, gb_nom, dm)
            fl_m = solver.solve_flow(gp, Re_in=600.0, tol=1e-11, max_iter=12)
            th_m = solver.solve_thermal(gp, fl_m, q_4C)
            mm = solver.evaluate_metrics(gp, fl_m, th_m, q_4C, ref_Nu0=ref_Nu0_600, ref_f0=ref_f0_600)
            shifts_dt.append(abs(mm["Delta_T_max_K"] - nom_m["Delta_T_max_K"]))
            shifts_tm.append(abs(mm["T_max_K"] - nom_m["T_max_K"]))
            shifts_dp.append(abs(mm["Delta_P_Pa"] - nom_m["Delta_P_Pa"]) / nom_m["Delta_P_Pa"] * 100.0)
        nom_m["mfg_dTmax_shift_035_K"] = max(shifts_dt)
        nom_m["mfg_Tmax_shift_035_K"] = max(shifts_tm)
        nom_m["mfg_dP_shift_035_pct"] = max(shifts_dp)

    total_wall_s = time.perf_counter() - t_global

    metrics_out = {
        "metadata": {
            "author": "Alamgir Md Abu Hanif",
            "domain_mm": [cfg.Lx * 1e3, cfg.Ly * 1e3, cfg.Hc * 1e3],
            "baseplate_mm": cfg.Hb * 1e3,
            "port_width_mm": cfg.W_port * 1e3,
            "Dh_port_mm": cfg.Dh_port * 1e3,
            "T_in_K": cfg.T_in,
            "Pr": cfg.Pr,
            "primary_grid": f"{nx}x{ny}",
            "total_wall_clock_s": total_wall_s,
        },
        "heat_generation_stats": crate_heat_stats,
        "adjoint_verification": adj_check,
        "nominal_4C_Re600": nominal_results,
        "grid_independence": grid_results,
        "re_sweep": {"Re_values": Re_values, "results": re_sweep_res},
        "crate_sweep": {"C_rates": c_rates, "results": crate_sweep_res},
        "ablation_study": ablation_results,
        "pareto_front": pareto_front,
        "manufacturing_robustness": {"delta_mm_values": delta_mm_values, "results": mfg_results},
        "ls_rto_history": opt_E["history"],
    }

    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    np.savez_compressed(res_dir / "experiment_data.npz", **npz_payload)

    # Export clean CSV summary tables
    nom_rows = []
    for d_name, m in nominal_results.items():
        row = {"Design": d_name}
        row.update({k: round(v, 4) for k, v in m.items()})
        nom_rows.append(row)
    write_csv(res_dir / "summary_nominal_4C_Re600.csv", list(nom_rows[0].keys()), nom_rows)

    ab_rows = []
    for ab_name, m in ablation_results.items():
        row = {"Variant": ab_name}
        row.update({k: round(v, 4) for k, v in m.items()})
        ab_rows.append(row)
    write_csv(res_dir / "ablation_study.csv", list(ab_rows[0].keys()), ab_rows)

    re_rows = []
    for rk, dmap in re_sweep_res.items():
        for d_name, m in dmap.items():
            row = {"Re": int(rk), "Design": d_name}
            row.update({k: round(v, 4) for k, v in m.items()})
            re_rows.append(row)
    write_csv(res_dir / "re_sweep_4C.csv", list(re_rows[0].keys()), re_rows)

    mfg_rows = []
    for d_name, dmap in mfg_results.items():
        for dmk, m in dmap.items():
            row = {"Design": d_name, "delta_mm": float(dmk)}
            row.update({k: round(v, 4) for k, v in m.items()})
            mfg_rows.append(row)
    write_csv(res_dir / "manufacturing_robustness.csv", list(mfg_rows[0].keys()), mfg_rows)

    print(f"\nALL EXPERIMENTS COMPLETED SUCCESSFULLY in {total_wall_s:.1f} s.")
    print(f"Saved results to {res_dir / 'metrics.json'} and CSV tables.")


if __name__ == "__main__":
    main()

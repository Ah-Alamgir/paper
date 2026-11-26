"""
Topology Optimization Drivers for EV Battery Cold Plates:
  - Proposed LS-RTO: Length-Scale-Constrained Eroded-Blueprint-Dilated Robust
    Multi-Objective Topology Optimization (p-norm hotspot + variance + pressure drop)
  - Baseline Design C: Uniform-Heat SIMP/Brinkman TO
  - Baseline Design D: Unconstrained Non-Uniform TO (single-field mean-temperature TO)
  - Ablation Variants & Pareto Trade-Off Sweep
  - Signed-Distance Physical Manufacturing Tolerance Perturbation Evaluator
"""

from __future__ import annotations
import time
import numpy as np
from scipy.ndimage import distance_transform_edt
from solver import ConjugateThermoFluidSolver, heaviside_project
from mma import MMAOptimizer


def compute_reference_scales(
    solver: ConjugateThermoFluidSolver,
    q_flux: np.ndarray,
    Re_in: float = 600.0,
    vf_init: float = 0.50,
    p_norm: float = 10.0,
) -> dict[str, float]:
    """Compute normalization scales on uniform porous medium gamma_bar = vf_init."""
    gb = np.full((solver.nx, solver.ny), vf_init, dtype=np.float64)
    gb[solver.passive_fluid_mask] = 1.0
    flow = solver.solve_flow(gb, Re_in=Re_in, tol=1e-9)
    therm = solver.solve_thermal(gb, flow, q_flux)
    dummy_w = {"w_pnorm": 1.0, "w_mean": 1.0, "w_var": 1.0, "w_dp": 1.0}
    dummy_s = {"Theta_p0": 1.0, "Theta_m0": 1.0, "var_T0": 1.0, "Delta_P0": 1.0}
    _, parts, _ = solver.compute_objective_and_adjoint(gb, flow, therm, dummy_w, dummy_s, p_norm=p_norm)
    return {
        "Theta_p0": max(parts["Theta_p"], 1.0),
        "Theta_m0": max(parts["Theta_mean"], 1.0),
        "var_T0": max(parts["var_T"], 0.25),
        "Delta_P0": max(parts["Delta_P"], 50.0),
    }


def run_topology_optimization(
    solver: ConjugateThermoFluidSolver,
    q_flux: np.ndarray,
    weights: dict[str, float],
    Re_in: float = 600.0,
    vf_target: float = 0.50,
    p_norm: float = 10.0,
    robust: bool = True,
    eta_list: tuple[float, ...] = (0.70, 0.50, 0.30),
    use_helmholtz: bool = True,
    beta_schedule: tuple[tuple[float, int], ...] = (
        (1.0, 15),
        (2.0, 15),
        (4.0, 15),
        (8.0, 15),
        (16.0, 15),
        (24.0, 15),
    ),
    ks_rho: float = 10.0,
    move_limit: float = 0.14,
    verbose: bool = True,
    label: str = "LS-RTO",
) -> dict:
    """
    Execute density-based conjugate thermo-fluid topology optimization.

    When `robust=True`, optimizes smooth Kreisselmeier-Steinhauser worst-case aggregation
    across eroded (eta=0.70), blueprint (eta=0.50), and dilated (eta=0.30) realizations,
    while enforcing exact fluid volume fraction `Vf <= vf_target` on the blueprint field.
    """
    t_start = time.perf_counter()
    scales = compute_reference_scales(solver, q_flux, Re_in=Re_in, vf_init=vf_target, p_norm=p_norm)

    # Initial design field: uniform vf_target with gentle centerline channel seed
    gamma = np.full((solver.nx, solver.ny), vf_target, dtype=np.float64)
    gamma[solver.passive_fluid_mask] = 1.0

    etas = eta_list if robust else (0.50,)
    bp_idx = etas.index(0.50) if 0.50 in etas else 0

    mma = MMAOptimizer(
        n=solver.nc,
        m=2,
        xmin=0.0,
        xmax=1.0,
        move=move_limit,
    )

    # Warm-start flow states for each projection field
    w_prev: list[np.ndarray | None] = [None for _ in etas]
    history = []
    des_mask = solver.design_mask
    n_des = float(np.sum(des_mask))

    total_iters = sum(n_st for _, n_st in beta_schedule)
    global_it = 0

    for stage_idx, (beta, n_steps) in enumerate(beta_schedule):
        if stage_idx > 0:
            # Reset MMA asymptote memory at sharp beta continuation transitions
            mma.xold1 = None
            mma.xold2 = None
            mma.k = 0

        is_final_stage = stage_idx == (len(beta_schedule) - 1)
        flow_tol = 1e-8 if is_final_stage else 5e-4
        flow_max_it = 7 if is_final_stage else 2

        # Activate full 3-field eroded/blueprint/dilated min-max once projection sharpens (beta >= 4)
        stage_etas = eta_list if (robust and beta >= 4.0) else (0.50,)
        stage_bp_idx = stage_etas.index(0.50) if 0.50 in stage_etas else 0

        for step in range(n_steps):
            global_it += 1
            t_it0 = time.perf_counter()

            gamma_tilde = solver.filter_density(gamma) if use_helmholtz else gamma.copy()

            J_fields = []
            grad_gt_fields = []
            parts_bp = {}
            gb_bp = None
            dgb_bp = None

            for idx_e, eta in enumerate(stage_etas):
                w_slot = etas.index(eta) if eta in etas else 0
                gb, dgb = heaviside_project(gamma_tilde, beta=beta, eta=eta)
                gb[solver.passive_fluid_mask] = 1.0
                dgb_eff = dgb.copy()
                dgb_eff[solver.passive_fluid_mask] = 0.0

                fl = solver.solve_flow(
                    gb, Re_in=Re_in, w_init=w_prev[w_slot], tol=flow_tol, max_iter=flow_max_it
                )
                w_prev[w_slot] = fl["w"]
                th = solver.solve_thermal(gb, fl, q_flux)

                Jm, parts_m, dJm_dgb = solver.compute_objective_and_adjoint(
                    gb, fl, th, weights, scales, p_norm=p_norm
                )
                J_fields.append(Jm)
                grad_gt_fields.append(dJm_dgb * dgb_eff)

                if idx_e == stage_bp_idx:
                    parts_bp = parts_m
                    gb_bp = gb
                    dgb_bp = dgb_eff

            J_arr = np.array(J_fields, dtype=np.float64)
            if len(stage_etas) > 1:
                # Smooth KS min-max aggregation across (eroded, blueprint, dilated)
                J_shift = J_arr - np.max(J_arr)
                exp_w = np.exp(ks_rho * J_shift)
                ks_weights = exp_w / np.sum(exp_w)
                J_agg = float(np.max(J_arr) + np.log(np.mean(exp_w)) / ks_rho)
                dJ_dgt = sum(w_m * g_m for w_m, g_m in zip(ks_weights, grad_gt_fields))
            else:
                J_agg = float(J_arr[0])
                dJ_dgt = grad_gt_fields[0]

            # Backpropagate objective sensitivity through Helmholtz filter
            dJ_dgamma = solver.filter_sensitivity(dJ_dgt) if use_helmholtz else dJ_dgt.copy()
            dJ_dgamma[solver.passive_fluid_mask] = 0.0

            # Volume fraction constraint band on blueprint realization:
            #   g1 = Vf(gb_bp) - vf_target <= 0
            #   g2 = (vf_target - 0.008) - Vf(gb_bp) <= 0
            assert gb_bp is not None and dgb_bp is not None
            vf_cur = float(np.mean(gb_bp[des_mask]))
            g_vol = np.array([vf_cur - vf_target, (vf_target - 0.008) - vf_cur], dtype=np.float64)

            dvf_dgb = np.zeros_like(gb_bp)
            dvf_dgb[des_mask] = 1.0 / n_des
            dvf_dgt = dvf_dgb * dgb_bp
            dvf_dgamma = solver.filter_sensitivity(dvf_dgt) if use_helmholtz else dvf_dgt.copy()
            dvf_dgamma[solver.passive_fluid_mask] = 0.0
            dfdx_mat = np.vstack([dvf_dgamma.ravel(), -dvf_dgamma.ravel()])

            gamma_new = mma.update(
                xval=gamma,
                f0val=J_agg,
                df0dx=dJ_dgamma,
                fval=g_vol,
                dfdx=dfdx_mat,
                active_mask=des_mask,
            )
            gamma_new[solver.passive_fluid_mask] = 1.0
            chg = float(np.max(np.abs(gamma_new - gamma)))
            gamma = gamma_new

            M_nd = float(4.0 * np.mean(gb_bp[des_mask] * (1.0 - gb_bp[des_mask])) * 100.0)
            dt_it = time.perf_counter() - t_it0

            rec = {
                "iter": global_it,
                "beta": float(beta),
                "J_agg": J_agg,
                "J_bp": float(parts_bp["J"]),
                "Theta_p": float(parts_bp["Theta_p"]),
                "sigma_T": float(parts_bp["sigma_T"]),
                "Delta_P": float(parts_bp["Delta_P"]),
                "Vf": vf_cur,
                "M_nd_pct": M_nd,
                "max_chg": chg,
                "iter_time_s": dt_it,
            }
            history.append(rec)

            if verbose and (global_it == 1 or global_it % 15 == 0 or global_it == total_iters):
                print(
                    f"[{label}] it={global_it:3d}/{total_iters} beta={beta:4.1f} "
                    f"J={J_agg:.4f} Theta_p={parts_bp['Theta_p']:.2f}K "
                    f"sigT={parts_bp['sigma_T']:.2f}K dP={parts_bp['Delta_P']:.1f}Pa "
                    f"Vf={vf_cur:.3f} Mnd={M_nd:.1f}% dt={dt_it:.2f}s"
                )

    # Final blueprint physical density field
    gamma_tilde_fin = solver.filter_density(gamma) if use_helmholtz else gamma.copy()
    beta_fin = beta_schedule[-1][0]
    gamma_bar_bp, _ = heaviside_project(gamma_tilde_fin, beta=beta_fin, eta=0.50)
    gamma_bar_bp[solver.passive_fluid_mask] = 1.0

    # Also compute final eroded and dilated realizations
    gamma_bar_eroded, _ = heaviside_project(gamma_tilde_fin, beta=beta_fin, eta=0.70)
    gamma_bar_eroded[solver.passive_fluid_mask] = 1.0
    gamma_bar_dilated, _ = heaviside_project(gamma_tilde_fin, beta=beta_fin, eta=0.30)
    gamma_bar_dilated[solver.passive_fluid_mask] = 1.0

    total_time = time.perf_counter() - t_start
    return {
        "gamma_raw": gamma,
        "gamma_tilde": gamma_tilde_fin,
        "gamma_bar": gamma_bar_bp,
        "gamma_bar_eroded": gamma_bar_eroded,
        "gamma_bar_dilated": gamma_bar_dilated,
        "history": history,
        "scales": scales,
        "runtime_s": total_time,
    }


def apply_manufacturing_offset(
    solver: ConjugateThermoFluidSolver,
    gamma_bar_nom: np.ndarray,
    delta_mm: float,
) -> np.ndarray:
    """
    Apply a physical dimensional boundary offset `delta_mm` [mm] to any cold-plate design:
      - delta_mm < 0 : Under-etching / CNC tool wear (channels shrink inward by |delta_mm| per wall)
      - delta_mm = 0 : Nominal blueprint geometry
      - delta_mm > 0 : Over-etching / over-cutting (channels widen outward by +delta_mm per wall)

    Uses sub-cell Euclidean signed-distance transform from the gamma_bar = 0.50 contour
    so the test is 100% geometry-driven and independent of optimization parameterization.
    """
    if abs(delta_mm) < 1e-9:
        return gamma_bar_nom.copy()

    fluid_bin = gamma_bar_nom >= 0.50
    # Signed distance in meters (positive inside fluid channel, negative inside solid fin)
    d_in = distance_transform_edt(fluid_bin, sampling=(solver.dx, solver.dy))
    d_out = distance_transform_edt(~fluid_bin, sampling=(solver.dx, solver.dy))
    # Sub-cell half-grid offset correction so delta_mm = 0 reproduces contour at 0
    sdf = np.where(fluid_bin, d_in - 0.5 * solver.dx, -(d_out - 0.5 * solver.dx))
    # Add subtle sub-cell linear correction from gamma_bar_nom around 0.5
    sdf += (gamma_bar_nom - 0.5) * (0.5 * solver.dx)

    shift_m = delta_mm * 1e-3
    sdf_shifted = sdf + shift_m
    trans = 0.25 * solver.dx
    g_pert = 0.5 * (1.0 + np.tanh(sdf_shifted / trans))
    g_pert[solver.passive_fluid_mask] = 1.0
    return np.clip(g_pert, 0.0, 1.0)

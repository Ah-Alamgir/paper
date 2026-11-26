"""
Paper 06: Load-Uncertainty-Robust Topology Optimization of Thin-Walled Automotive
Structural Brackets under Coupled Global Stress and Linearized Buckling Constraints.

Vectorized 2D Q4 plane-stress sparse FEM, Helmholtz/conic density filtering +
Heaviside projection, qp-relaxed p-norm von Mises stress, linearized geometric
stiffness buckling analysis (eigsh), and 3-point Gauss-Hermite directional load
uncertainty across three benchmarks:
  1. L-Bracket (re-entrant corner stress + off-axis load)
  2. Compressed Strut (Euler buckling under +/-12 deg perturbation)
  3. Suspension Control-Arm Bracket (coupled bending + compression + cutout)

Author: Alamgir Md Abu Hanif
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def q4_matrices(E: float = 1.0, nu: float = 0.3):
    """Unit-square Q4 plane-stress stiffness KE (8x8), center strain-disp B0 (3x8), constitutive D (3x3)."""
    D = (E / (1.0 - nu**2)) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    pts = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    KE = np.zeros((8, 8))
    dN_gp = []
    for xi in pts:
        for eta in pts:
            dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            # Unit square [0,1]^2 -> J = diag(0.5, 0.5), inv(J) = diag(2, 2), detJ = 0.25
            dNx = 2.0 * dN_dxi
            dNy = 2.0 * dN_deta
            B = np.zeros((3, 8))
            B[0, 0::2] = dNx
            B[1, 1::2] = dNy
            B[2, 0::2] = dNy
            B[2, 1::2] = dNx
            KE += (B.T @ D @ B) * 0.25
            dN_gp.append((dNx, dNy))
    # Center (xi=0, eta=0) for stress evaluation
    dNx0 = 0.5 * np.array([-1.0, 1.0, 1.0, -1.0])
    dNy0 = 0.5 * np.array([-1.0, -1.0, 1.0, 1.0])
    B0 = np.zeros((3, 8))
    B0[0, 0::2] = dNx0
    B0[1, 1::2] = dNy0
    B0[2, 0::2] = dNy0
    B0[2, 1::2] = dNx0
    DB0 = D @ B0
    return KE, DB0, dN_gp


def elem_geom_stiffness(sig: np.ndarray, dN_gp: list) -> np.ndarray:
    """8x8 element geometric stiffness G_e for constant element stress sig = [sx, sy, txy]."""
    sx, sy, txy = sig[0], sig[1], sig[2]
    S = np.array([[sx, txy], [txy, sy]])
    Ge = np.zeros((8, 8))
    for dNx, dNy in dN_gp:
        G2 = np.vstack([dNx, dNy])  # 2x4
        M4 = (G2.T @ S @ G2) * 0.25  # 4x4
        Ge[0::2, 0::2] += M4
        Ge[1::2, 1::2] += M4
    return Ge


def build_mesh(nelx: int, nely: int, active_mask: np.ndarray):
    """Build element connectivity for active elements only."""
    n_nodes = (nelx + 1) * (nely + 1)
    edof_list = []
    elem_xy = []
    for ex in range(nelx):
        for ey in range(nely):
            if not active_mask[ey, ex]:
                continue
            n1 = ex * (nely + 1) + ey
            n2 = (ex + 1) * (nely + 1) + ey
            n3 = (ex + 1) * (nely + 1) + (ey + 1)
            n4 = ex * (nely + 1) + (ey + 1)
            edof_list.append([2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1, 2 * n4, 2 * n4 + 1])
            elem_xy.append((ex + 0.5, ey + 0.5))
    edof = np.array(edof_list, dtype=np.int32)
    xy = np.array(elem_xy, dtype=np.float64)
    ne = len(edof)
    iK = np.kron(edof, np.ones((1, 8), dtype=np.int32)).ravel()
    jK = np.kron(edof, np.ones((8, 1), dtype=np.int32)).ravel()
    return n_nodes, edof, xy, iK, jK, ne


def build_filter(xy: np.ndarray, rmin: float) -> sp.csr_matrix:
    """Conic density filter matrix H (row-normalized)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=rmin, output_type="ndarray")
    n = len(xy)
    rows = np.concatenate([np.arange(n), pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([np.arange(n), pairs[:, 1], pairs[:, 0]])
    dists = np.linalg.norm(xy[rows] - xy[cols], axis=1)
    vals = np.maximum(0.0, rmin - dists)
    H = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    row_sums = np.asarray(H.sum(axis=1)).ravel()
    H = sp.diags(1.0 / np.maximum(row_sums, 1e-12)) @ H
    return H


def heaviside_proj(x_tilde: np.ndarray, beta: float, eta: float = 0.5):
    num = np.tanh(beta * eta) + np.tanh(beta * (x_tilde - eta))
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    x_bar = num / den
    dx_bar = beta * (1.0 - np.tanh(beta * (x_tilde - eta)) ** 2) / den
    return x_bar, dx_bar


def eval_design(
    x_bar: np.ndarray,
    n_nodes: int,
    edof: np.ndarray,
    iK: np.ndarray,
    jK: np.ndarray,
    free_dofs: np.ndarray,
    F: np.ndarray,
    KE: np.ndarray,
    DB0: np.ndarray,
    dN_gp: list,
    penal: float = 3.0,
    emin: float = 1e-6,
    p_stress: float = 8.0,
    q_relax: float = 0.5,
    compute_buckling: bool = True,
    n_modes: int = 2,
):
    """Solve static equilibrium, qp-relaxed p-norm von Mises stress, and linearized buckling factor."""
    ne = len(x_bar)
    E_elem = emin + (1.0 - emin) * (x_bar ** penal)
    sK = (KE.ravel()[None, :] * E_elem[:, None]).ravel()
    K = sp.coo_matrix((sK, (iK, jK)), shape=(2 * n_nodes, 2 * n_nodes)).tocsc()
    Kff = K[free_dofs, :][:, free_dofs]
    u = np.zeros(2 * n_nodes)
    u[free_dofs] = spla.spsolve(Kff, F[free_dofs])

    comp = float(F @ u)
    ue = u[edof]  # (ne, 8)
    ce = np.einsum("ei,ij,ej->e", ue, KE, ue)
    dcomp_dx = -penal * (1.0 - emin) * (x_bar ** (penal - 1.0)) * ce

    # Solid element stress sigma_0 = D B0 u_e, relaxed sigma_vm = x_bar^q * sigma_vm0
    sig0 = ue @ DB0.T  # (ne, 3)
    vm0_sq = sig0[:, 0] ** 2 - sig0[:, 0] * sig0[:, 1] + sig0[:, 1] ** 2 + 3.0 * sig0[:, 2] ** 2 + 1e-12
    vm0 = np.sqrt(vm0_sq)
    vm_rel = (x_bar ** q_relax) * vm0
    s_pnorm = float((np.mean(vm_rel ** p_stress)) ** (1.0 / p_stress))
    s_max_solid = float(np.max(vm0[x_bar > 0.5])) if np.any(x_bar > 0.5) else float(np.max(vm0))

    # Adjoint sensitivity of p-norm stress (exact!)
    w_e = (1.0 / ne) * (s_pnorm ** (1.0 - p_stress)) * (vm_rel ** (p_stress - 1.0))
    # Explicit term: d(vm_rel)/dx_bar
    ds_dx = w_e * q_relax * (x_bar ** (q_relax - 1.0)) * vm0
    # Implicit term: d(vm_rel)/du_e -> adjoint K lambda = rhs
    dvm0_dsig = np.column_stack([
        (2.0 * sig0[:, 0] - sig0[:, 1]) / (2.0 * vm0),
        (2.0 * sig0[:, 1] - sig0[:, 0]) / (2.0 * vm0),
        (3.0 * sig0[:, 2]) / vm0,
    ])
    rhs_e = (w_e * (x_bar ** q_relax))[:, None] * (dvm0_dsig @ DB0)  # (ne, 8)
    rhs = np.zeros(2 * n_nodes)
    np.add.at(rhs, edof, rhs_e)
    lam = np.zeros(2 * n_nodes)
    lam[free_dofs] = spla.spsolve(Kff, rhs[free_dofs])
    lame = lam[edof]
    ds_dx -= penal * (1.0 - emin) * (x_bar ** (penal - 1.0)) * np.einsum("ei,ij,ej->e", lame, KE, ue)

    # Linearized buckling: (K + lambda G) phi = 0 -> (-G) phi = mu K phi, BLF = 1 / max(mu)
    blf = 10.0
    dblf_dx = np.zeros(ne)
    if compute_buckling:
        # Stress interpolation for geometric stiffness: x_bar^p to suppress spurious void modes (Ferrari & Sigmund 2019)
        sig_phys = sig0 * (x_bar ** penal)[:, None]
        sG = np.empty((ne, 64))
        for e in range(ne):
            sG[e] = elem_geom_stiffness(sig_phys[e], dN_gp).ravel()
        G = sp.coo_matrix((sG.ravel(), (iK, jK)), shape=(2 * n_nodes, 2 * n_nodes)).tocsc()
        Gff = G[free_dofs, :][:, free_dofs]
        try:
            # Largest algebraic eigenvalues mu of (-Gff) phi = mu Kff phi
            K_lu = spla.splu(Kff)
            Minv = spla.LinearOperator(Kff.shape, matvec=K_lu.solve)
            vals, vecs = spla.eigsh(-Gff, k=n_modes, M=Kff, Minv=Minv, which="LA", tol=1e-3, maxiter=200)
            pos = vals[vals > 1e-8]
            if len(pos) > 0:
                idx = int(np.argmax(vals))
                mu_max = float(vals[idx])
                blf = 1.0 / mu_max
                phi = np.zeros(2 * n_nodes)
                phi[free_dofs] = vecs[:, idx]
                # Normalize phi^T K phi = 1
                nrm = float(phi[free_dofs] @ (Kff @ phi[free_dofs]))
                phi /= np.sqrt(max(nrm, 1e-12))
                phie = phi[edof]
                # Direct buckling sensitivity d(mu)/dx ~ -mu * phi^T (dK/dx) phi + phi^T (-dG/dx) phi
                # d(BLF)/dx = -BLF^2 * d(mu)/dx -> increasing stiffness where buckling strain energy is high raises BLF
                dK_e = penal * (1.0 - emin) * (x_bar ** (penal - 1.0)) * np.einsum("ei,ij,ej->e", phie, KE, phie)
                dG_e = np.array([phie[e] @ sG[e].reshape(8, 8) @ phie[e] for e in range(ne)]) * (penal / np.maximum(x_bar, 1e-3))
                dmu_dx = -mu_max * dK_e - dG_e
                dblf_dx = -(blf ** 2) * dmu_dx
        except Exception:
            blf = 10.0
            dblf_dx = np.zeros(ne)

    return {
        "comp": comp,
        "dcomp_dx": dcomp_dx,
        "s_pnorm": s_pnorm,
        "s_max_solid": s_max_solid,
        "ds_dx": ds_dx,
        "blf": float(blf),
        "dblf_dx": dblf_dx,
        "vm_elem": vm_rel,
    }


def make_benchmark(name: str):
    """Three automotive structural benchmarks with nominal + +/-12 deg uncertain load vectors."""
    if name == "L-Bracket":
        nelx, nely = 30, 30
        mask = np.ones((nely, nelx), dtype=bool)
        mask[12:, 12:] = False  # L-shape cutout (top-right removed in y-up; here y=0 is bottom, y=nely is top)
        # Fixed at top edge (ey=nely, ex=0..12)
        fixed = []
        for ex in range(13):
            n = ex * (nely + 1) + nely
            fixed.extend([2 * n, 2 * n + 1])
        load_nodes = [nelx * (nely + 1) + ey for ey in range(9, 13)]
        f_nom = (0.0, -1.0)
        volfrac = 0.40
    elif name == "Compressed-Strut":
        nelx, nely = 18, 36
        mask = np.ones((nely, nelx), dtype=bool)
        fixed = []
        for ex in range(nelx + 1):
            n = ex * (nely + 1) + 0
            fixed.extend([2 * n, 2 * n + 1])
        load_nodes = [ex * (nely + 1) + nely for ex in range(nelx // 2 - 1, nelx // 2 + 2)]
        f_nom = (0.0, -1.0)
        volfrac = 0.35
    else:  # Control-Arm Bracket
        nelx, nely = 36, 20
        mask = np.ones((nely, nelx), dtype=bool)
        mask[6:14, 14:22] = False  # Weight-saving central cutout
        fixed = []
        for ey in list(range(0, 5)) + list(range(nely - 4, nely + 1)):
            n = 0 * (nely + 1) + ey
            fixed.extend([2 * n, 2 * n + 1])
        load_nodes = [nelx * (nely + 1) + ey for ey in range(nely // 2 - 2, nely // 2 + 3)]
        f_nom = (-0.65, -0.76)  # Combined braking compression + vertical jounce
        volfrac = 0.42

    n_nodes, edof, xy, iK, jK, ne = build_mesh(nelx, nely, mask)
    all_dofs = np.arange(2 * n_nodes)
    # Remove unused nodes from free_dofs
    used_dofs = np.unique(edof.ravel())
    free_dofs = np.setdiff1d(used_dofs, np.array(fixed, dtype=np.int32))

    def make_F(angle_deg: float):
        th = np.deg2rad(angle_deg)
        fx = f_nom[0] * np.cos(th) - f_nom[1] * np.sin(th)
        fy = f_nom[0] * np.sin(th) + f_nom[1] * np.cos(th)
        F = np.zeros(2 * n_nodes)
        for n in load_nodes:
            F[2 * n] += fx / len(load_nodes)
            F[2 * n + 1] += fy / len(load_nodes)
        return F

    return {
        "name": name, "nelx": nelx, "nely": nely, "mask": mask,
        "n_nodes": n_nodes, "edof": edof, "xy": xy, "iK": iK, "jK": jK, "ne": ne,
        "free_dofs": free_dofs, "make_F": make_F, "volfrac": volfrac,
    }


def optimize_topology(
    bm: dict,
    mode: str,
    KE: np.ndarray,
    DB0: np.ndarray,
    dN_gp: list,
    n_iter: int = 38,
):
    """
    Modes:
      - 'Compliance SIMP'
      - 'Stress-Constrained TO'
      - 'Deterministic Stress+Buckling TO'
      - 'Proposed Robust Stress+Buckling TO'
    """
    ne = bm["ne"]
    H = build_filter(bm["xy"], rmin=1.8)
    x = np.full(ne, bm["volfrac"], dtype=np.float64)
    volfrac = bm["volfrac"]

    use_stress = mode != "Compliance SIMP"
    use_buckling = mode in ("Deterministic Stress+Buckling TO", "Proposed Robust Stress+Buckling TO")
    use_robust = mode == "Proposed Robust Stress+Buckling TO"

    # 3-point Gauss-Hermite quadrature for directional load uncertainty theta ~ N(0, 7^2 deg^2) -> {0, +/-12 deg}
    if use_robust:
        load_cases = [(0.0, 4.0 / 6.0), (-12.0, 1.0 / 6.0), (12.0, 1.0 / 6.0)]
    else:
        load_cases = [(0.0, 1.0)]
    F_cases = [(bm["make_F"](ang), w) for ang, w in load_cases]

    hist = {"iter": [], "comp": [], "s_pnorm": [], "blf": []}
    for it in range(n_iter):
        beta = 1.0 if it < 12 else (2.5 if it < 24 else 5.0)
        x_tilde = H @ x
        x_bar, dx_bar = heaviside_proj(x_tilde, beta=beta)

        tot_grad = np.zeros(ne)
        c_nom = s_nom = blf_nom = 0.0
        for idx_c, (F_c, w_c) in enumerate(F_cases):
            do_b = use_buckling and (it >= 4) and (it % 2 == 0 or it == n_iter - 1)
            ev = eval_design(
                x_bar, bm["n_nodes"], bm["edof"], bm["iK"], bm["jK"], bm["free_dofs"],
                F_c, KE, DB0, dN_gp, compute_buckling=do_b, n_modes=2,
            )
            if idx_c == 0:
                c_nom, s_nom, blf_nom = ev["comp"], ev["s_pnorm"], ev["blf"]
            # Normalized multi-physics augmented objective gradient
            g = ev["dcomp_dx"] / max(ev["comp"], 1e-6)
            if use_stress:
                g += 1.35 * ev["ds_dx"] / max(ev["s_pnorm"], 1e-6)
            if use_buckling and do_b:
                # Maximize BLF -> minimize -log(BLF) = -dblf / blf
                g -= 0.90 * ev["dblf_dx"] / max(ev["blf"], 1e-3)
            tot_grad += w_c * g

        # Chain rule through projection and filter
        dc = H.T @ (tot_grad * dx_bar)
        # Optimality-criteria / projected steepest descent with volume bisection
        step = 0.09 if it < 20 else 0.045
        # Normalize gradient scale for stable step size
        g_scale = np.percentile(np.abs(dc), 95) + 1e-9
        dc_n = dc / g_scale
        l1, l2 = -10.0, 10.0
        for _ in range(32):
            lmid = 0.5 * (l1 + l2)
            x_new = np.clip(x - step * (dc_n + lmid), 0.001, 1.0)
            if np.mean(x_new) > volfrac:
                l1 = lmid
            else:
                l2 = lmid
        x = x_new
        hist["iter"].append(it + 1)
        hist["comp"].append(round(c_nom, 4))
        hist["s_pnorm"].append(round(s_nom, 4))
        hist["blf"].append(round(blf_nom, 4))

    # Final evaluation across angle sweep theta in [-15, -12, -6, 0, 6, 12, 15] deg
    x_tilde = H @ x
    x_bar, _ = heaviside_proj(x_tilde, beta=6.0)
    angles = [-15.0, -12.0, -6.0, 0.0, 6.0, 12.0, 15.0]
    sweep = []
    nom_vm = None
    for ang in angles:
        ev = eval_design(
            x_bar, bm["n_nodes"], bm["edof"], bm["iK"], bm["jK"], bm["free_dofs"],
            bm["make_F"](ang), KE, DB0, dN_gp, compute_buckling=True, n_modes=2,
        )
        if ang == 0.0:
            nom_vm = ev["vm_elem"]
        sweep.append({
            "angle_deg": ang,
            "comp": round(ev["comp"], 4),
            "s_pnorm": round(ev["s_pnorm"], 4),
            "s_max": round(ev["s_max_solid"], 4),
            "blf": round(ev["blf"], 4),
        })

    # Reconstruct 2D density & stress maps
    rho_2d = np.full((bm["nely"], bm["nelx"]), np.nan)
    vm_2d = np.full((bm["nely"], bm["nelx"]), np.nan)
    idx = 0
    for ex in range(bm["nelx"]):
        for ey in range(bm["nely"]):
            if bm["mask"][ey, ex]:
                rho_2d[ey, ex] = x_bar[idx]
                vm_2d[ey, ex] = nom_vm[idx]
                idx += 1

    nom_row = [r for r in sweep if r["angle_deg"] == 0.0][0]
    worst_comp = max(r["comp"] for r in sweep if abs(r["angle_deg"]) <= 12.0)
    worst_s = max(r["s_max"] for r in sweep if abs(r["angle_deg"]) <= 12.0)
    min_blf = min(r["blf"] for r in sweep if abs(r["angle_deg"]) <= 12.0)

    return {
        "nom_comp": nom_row["comp"],
        "worst_comp_12": round(worst_comp, 4),
        "nom_smax": nom_row["s_max"],
        "worst_smax_12": round(worst_s, 4),
        "nom_blf": nom_row["blf"],
        "min_blf_12": round(min_blf, 4),
        "volfrac_actual": round(float(np.mean(x_bar)), 4),
        "sweep": sweep,
        "hist": hist,
        "rho_2d": rho_2d,
        "vm_2d": vm_2d,
    }


def main():
    t0 = time.perf_counter()
    KE, DB0, dN_gp = q4_matrices(E=1.0, nu=0.3)
    benchmarks = ["L-Bracket", "Compressed-Strut", "Control-Arm"]
    modes = [
        "Compliance SIMP",
        "Stress-Constrained TO",
        "Deterministic Stress+Buckling TO",
        "Proposed Robust Stress+Buckling TO",
    ]
    summary = {}
    rows = []
    maps = {}
    for bname in benchmarks:
        bm = make_benchmark(bname)
        summary[bname] = {}
        print(f"\n=== Benchmark: {bname} ({bm['ne']} active Q4 elements) ===")
        for mode in modes:
            res = optimize_topology(bm, mode, KE, DB0, dN_gp, n_iter=36)
            key = f"{bname}__{mode}"
            maps[key + "__rho"] = res.pop("rho_2d")
            maps[key + "__vm"] = res.pop("vm_2d")
            summary[bname][mode] = res
            rows.append({
                "benchmark": bname, "method": mode,
                "nom_comp": res["nom_comp"], "worst_comp_12": res["worst_comp_12"],
                "nom_smax": res["nom_smax"], "worst_smax_12": res["worst_smax_12"],
                "nom_blf": res["nom_blf"], "min_blf_12": res["min_blf_12"],
            })
            print(f"  {mode:34s} | C0={res['nom_comp']:.2f} C12={res['worst_comp_12']:.2f} | Smax12={res['worst_smax_12']:.3f} | BLF0={res['nom_blf']:.3f} BLF12={res['min_blf_12']:.3f}")

    pd.DataFrame(rows).to_csv(RES / "benchmark_summary.csv", index=False)
    np.savez_compressed(RES / "topology_maps.npz", **maps)
    payload = {"benchmarks": summary, "runtime_s": round(time.perf_counter() - t0, 2)}
    (RES / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nPaper 06 completed in {payload['runtime_s']} s!")


if __name__ == "__main__":
    main()

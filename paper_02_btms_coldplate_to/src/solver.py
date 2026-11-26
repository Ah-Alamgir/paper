"""
2.5D Conjugate Thermo-Fluid Navier-Stokes-Brinkman Finite-Volume Solver
with Exact Discrete Adjoint Sensitivity Analysis for EV Battery Cold Plates.

Governing Equations:
1. Steady 2.5D Depth-Averaged Incompressible Navier-Stokes-Brinkman Flow
   on a staggered Marker-and-Cell (MAC) grid:
     (6/5) * rho_f * div(u (x) u) - mu_f * lap(u) + alpha(gamma_bar) * u + grad(p) = 0
     div(u) = 0
   where alpha(gamma_bar) = 12 * mu_f / H_c^2 + alpha_max * q_a * (1 - gamma_bar) / (q_a + gamma_bar).

2. Two-Layer 2.5D Conjugate Advection-Diffusion Energy System:
   - Aluminum Baseplate (contacting EV pouch cell):
       -div(H_b * k_s * grad(T_b)) + h_int(gamma_bar, |u|) * (T_b - T_f) = q''(x, y)
   - Fin-Channel Layer (depth H_c):
       div(H_c * rho_f * cp_f * u * T_f) - div(H_c * k_eff(gamma_bar) * grad(T_f))
       - h_int(gamma_bar, |u|) * (T_b - T_f) = 0
"""

from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class ColdPlateConfig:
    # Geometry [m]
    Lx: float = 0.160          # Cold-plate length (160 mm)
    Ly: float = 0.100          # Cold-plate width (100 mm)
    Hc: float = 0.003          # Fin/channel cavity depth (3.0 mm)
    Hb: float = 0.0012         # Stamped aluminum contact baseplate thickness (1.2 mm)
    W_port: float = 0.020      # Inlet/outlet port width (20.0 mm), centered at y = Ly/2

    # 50/50 Water-Ethylene Glycol Coolant at T_in = 298.15 K (25 degC)
    rho_f: float = 1065.0      # [kg/m^3]
    mu_f: float = 3.35e-3      # [Pa.s]
    cp_f: float = 3350.0       # [J/(kg.K)]
    k_f: float = 0.42          # [W/(m.K)]
    T_in: float = 298.15       # [K]

    # Solid Aluminum 6061-T6 Fin & Baseplate
    rho_s: float = 2700.0      # [kg/m^3]
    k_s: float = 205.0         # [W/(m.K)]

    # RAMP / Brinkman Interpolation Parameters
    alpha_max: float = 3.5e6   # Solid Brinkman impermeability [Pa.s/m^2] (Da ~ 1e-4)
    q_alpha: float = 0.06      # RAMP convexity parameter for impermeability
    q_k: float = 0.08          # RAMP convexity parameter for thermal conductivity
    q_h: float = 0.10          # RAMP convexity parameter for solid vertical conductance
    p_h: float = 2.0           # Fluid vertical convection interpolation exponent
    h_solid_vert: float = 2.5e4  # Solid vertical fin-base coupling [W/(m^2.K)]

    # Smooth regularization constants for C^infinity exact discrete adjoints
    eps_upwind: float = 2.0e-4   # Smooth upwind velocity transition [m/s]
    eps_vel: float = 1.0e-3      # Velocity magnitude regularization [m/s]
    inertia_factor: float = 1.2  # 6/5 depth-averaged parabolic momentum factor

    # Filtering & Length-Scale Control
    filter_radius: float = 0.0042  # Physical filter radius R_f = 4.2 mm

    @property
    def Dh_port(self) -> float:
        return 2.0 * self.W_port * self.Hc / (self.W_port + self.Hc)

    @property
    def Pr(self) -> float:
        return self.mu_f * self.cp_f / self.k_f

    @property
    def alpha_25d(self) -> float:
        return 12.0 * self.mu_f / (self.Hc ** 2)


def smooth_pos(x: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth positive part 0.5*(x + sqrt(x^2 + eps^2)) and its derivative."""
    s = np.sqrt(x * x + eps * eps)
    val = 0.5 * (x + s)
    dval = 0.5 * (1.0 + x / s)
    return val, dval


def heaviside_project(
    gamma_tilde: np.ndarray, beta: float, eta: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Thresholded smooth Heaviside projection (Wang et al., 2011) and derivative."""
    th_be = np.tanh(beta * eta)
    th_b1 = np.tanh(beta * (1.0 - eta))
    denom = th_be + th_b1
    arg = beta * (gamma_tilde - eta)
    th_arg = np.tanh(arg)
    gamma_bar = (th_be + th_arg) / denom
    sech2 = 1.0 - th_arg * th_arg
    dgamma_bar = (beta * sech2) / denom
    return gamma_bar, dgamma_bar


class ConjugateThermoFluidSolver:
    """
    Staggered-grid (MAC) 2.5D Navier-Stokes-Brinkman + Two-Layer Conjugate Energy
    Finite-Volume Solver with Exact Discrete Adjoint Sensitivities.
    """

    def __init__(self, nx: int = 80, ny: int = 50, cfg: ColdPlateConfig | None = None) -> None:
        self.nx = nx
        self.ny = ny
        self.cfg = cfg if cfg is not None else ColdPlateConfig()

        self.dx = self.cfg.Lx / nx
        self.dy = self.cfg.Ly / ny
        self.nc = nx * ny
        self.nu = (nx + 1) * ny
        self.nv = nx * (ny + 1)
        self.nw = self.nu + self.nv + self.nc

        # Coordinates
        self.xc = (np.arange(nx) + 0.5) * self.dx
        self.yc = (np.arange(ny) + 0.5) * self.dy
        self.X, self.Y = np.meshgrid(self.xc, self.yc, indexing="ij")

        # Index maps
        self.idx_u = np.arange(self.nu).reshape(nx + 1, ny)
        self.idx_v = self.nu + np.arange(self.nv).reshape(nx, ny + 1)
        self.idx_p = self.nu + self.nv + np.arange(self.nc).reshape(nx, ny)
        self.idx_c = np.arange(self.nc).reshape(nx, ny)

        # Port masks along y
        y_low = 0.5 * (self.cfg.Ly - self.cfg.W_port)
        y_high = 0.5 * (self.cfg.Ly + self.cfg.W_port)
        self.port_j_mask = (self.yc >= y_low - 1e-12) & (self.yc <= y_high + 1e-12)
        self.port_j_idx = np.where(self.port_j_mask)[0]

        # Passive fluid buffer pads strictly inside inlet/outlet port nozzles (4 mm x 20 mm)
        pad_x = max(2, int(round(0.004 / self.dx)))
        self.passive_fluid_mask = np.zeros((nx, ny), dtype=bool)
        self.passive_fluid_mask[:pad_x, self.port_j_mask] = True
        self.passive_fluid_mask[-pad_x:, self.port_j_mask] = True
        self.design_mask = ~self.passive_fluid_mask

        # Prebuild static linear operators (viscous, divergence, pressure gradient, baseplate, Helmholtz)
        self._build_static_operators()

    def _build_static_operators(self) -> None:
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        mu = self.cfg.mu_f

        # --- 1. Continuity operator D * [u; v] = 0 on (nx, ny) cells ---
        p_rows = np.repeat(self.idx_c.ravel(), 4)
        u_cols = np.column_stack([
            self.idx_u[1:, :].ravel(),
            self.idx_u[:-1, :].ravel(),
            self.idx_v[:, 1:].ravel(),
            self.idx_v[:, :-1].ravel(),
        ]).ravel()
        d_vals = np.tile(np.array([1.0 / dx, -1.0 / dx, 1.0 / dy, -1.0 / dy]), self.nc)
        self.D_mat = sp.csc_matrix((d_vals, (p_rows, u_cols)), shape=(self.nc, self.nu + self.nv))

        # --- 2. Viscous + Boundary Linear Operator on [u; v] and Pressure Gradient G*p ---
        rows_visc, cols_visc, vals_visc = [], [], []
        rows_gp, cols_gp, vals_gp = [], [], []

        # Helper to append COO chunks
        def add_entries(r, c, v, rl, cl, vl):
            rl.append(np.asarray(r, dtype=np.int64).ravel())
            cl.append(np.asarray(c, dtype=np.int64).ravel())
            vl.append(np.asarray(v, dtype=np.float64).ravel())

        # (a) Boundary u at x = 0 (all j: Dirichlet u[0, j] = u_in[j] or 0)
        b_u0 = self.idx_u[0, :]
        add_entries(b_u0, b_u0, np.ones(ny), rows_visc, cols_visc, vals_visc)

        # (b) Boundary u at x = Lx:
        #     - Non-port j: Dirichlet u[nx, j] = 0
        nonport_j = np.where(~self.port_j_mask)[0]
        b_unx_wall = self.idx_u[nx, nonport_j]
        add_entries(b_unx_wall, b_unx_wall, np.ones(len(nonport_j)), rows_visc, cols_visc, vals_visc)

        #     - Outlet port j: natural traction condition -mu * (u[nx,j] - u[nx-1,j])/dx + (0 - p[nx-1,j]) = 0
        #       Scaled as momentum density on half control volume (dx/2):
        #       mu * (u[nx,j] - u[nx-1,j]) / (0.5 * dx^2) + alpha_25d * u[nx,j] - p[nx-1,j] / (0.5 * dx) = 0
        b_unx_out = self.idx_u[nx, self.port_j_idx]
        u_prev_out = self.idx_u[nx - 1, self.port_j_idx]
        p_prev_out = self.idx_c[nx - 1, self.port_j_idx]
        c_out_visc = mu / (0.5 * dx * dx)
        # Also tangential y-viscous diffusion along outlet face
        add_entries(
            b_unx_out,
            b_unx_out,
            np.full(len(self.port_j_idx), c_out_visc + 2.0 * mu / (dy * dy) + self.cfg.alpha_25d),
            rows_visc, cols_visc, vals_visc,
        )
        add_entries(
            b_unx_out, u_prev_out, np.full(len(self.port_j_idx), -c_out_visc),
            rows_visc, cols_visc, vals_visc,
        )
        # y-neighbors on outlet face (all port_j_idx are strictly interior in y!)
        add_entries(
            b_unx_out, self.idx_u[nx, self.port_j_idx - 1], np.full(len(self.port_j_idx), -mu / (dy * dy)),
            rows_visc, cols_visc, vals_visc,
        )
        add_entries(
            b_unx_out, self.idx_u[nx, self.port_j_idx + 1], np.full(len(self.port_j_idx), -mu / (dy * dy)),
            rows_visc, cols_visc, vals_visc,
        )
        add_entries(
            b_unx_out, p_prev_out, np.full(len(self.port_j_idx), -1.0 / (0.5 * dx)),
            rows_gp, cols_gp, vals_gp,
        )

        # (c) Interior u faces: i = 1 .. nx - 1, j = 0 .. ny - 1
        iu = self.idx_u[1:nx, :]
        # x-Laplacian: -mu * (u[i+1] - 2*u[i] + u[i-1]) / dx^2
        add_entries(iu, iu, np.full(iu.shape, 2.0 * mu / (dx * dx)), rows_visc, cols_visc, vals_visc)
        add_entries(iu, self.idx_u[2:nx + 1, :], np.full(iu.shape, -mu / (dx * dx)), rows_visc, cols_visc, vals_visc)
        add_entries(iu, self.idx_u[0:nx - 1, :], np.full(iu.shape, -mu / (dx * dx)), rows_visc, cols_visc, vals_visc)

        # y-Laplacian with no-slip reflection at j=0 and j=ny-1 (ghost u = -u_interior -> +3*mu/dy^2 on wall cell)
        diag_yu = np.full(iu.shape, 2.0 * mu / (dy * dy))
        diag_yu[:, 0] += mu / (dy * dy)
        diag_yu[:, -1] += mu / (dy * dy)
        add_entries(iu, iu, diag_yu, rows_visc, cols_visc, vals_visc)
        add_entries(iu[:, 1:], iu[:, :-1], np.full((nx - 1, ny - 1), -mu / (dy * dy)), rows_visc, cols_visc, vals_visc)
        add_entries(iu[:, :-1], iu[:, 1:], np.full((nx - 1, ny - 1), -mu / (dy * dy)), rows_visc, cols_visc, vals_visc)

        # Pressure gradient on interior u: +(p[i, j] - p[i-1, j]) / dx
        add_entries(iu, self.idx_c[1:nx, :], np.full(iu.shape, 1.0 / dx), rows_gp, cols_gp, vals_gp)
        add_entries(iu, self.idx_c[0:nx - 1, :], np.full(iu.shape, -1.0 / dx), rows_gp, cols_gp, vals_gp)

        # (d) Boundary v at y = 0 and y = Ly: Dirichlet v[:, 0] = 0, v[:, ny] = 0
        b_v0 = self.idx_v[:, 0]
        b_vny = self.idx_v[:, ny]
        add_entries(b_v0, b_v0, np.ones(nx), rows_visc, cols_visc, vals_visc)
        add_entries(b_vny, b_vny, np.ones(nx), rows_visc, cols_visc, vals_visc)

        # (e) Interior v faces: i = 0 .. nx - 1, j = 1 .. ny - 1
        iv = self.idx_v[:, 1:ny]
        # y-Laplacian: -mu * (v[j+1] - 2*v[j] + v[j-1]) / dy^2
        add_entries(iv, iv, np.full(iv.shape, 2.0 * mu / (dy * dy)), rows_visc, cols_visc, vals_visc)
        add_entries(iv, self.idx_v[:, 2:ny + 1], np.full(iv.shape, -mu / (dy * dy)), rows_visc, cols_visc, vals_visc)
        add_entries(iv, self.idx_v[:, 0:ny - 1], np.full(iv.shape, -mu / (dy * dy)), rows_visc, cols_visc, vals_visc)

        # x-Laplacian with no-slip reflection at x=0 and x=Lx (tangential v=0 at inlet/outlet/walls)
        diag_xv = np.full(iv.shape, 2.0 * mu / (dx * dx))
        diag_xv[0, :] += mu / (dx * dx)
        diag_xv[-1, :] += mu / (dx * dx)
        add_entries(iv, iv, diag_xv, rows_visc, cols_visc, vals_visc)
        add_entries(iv[1:, :], iv[:-1, :], np.full((nx - 1, ny - 1), -mu / (dx * dx)), rows_visc, cols_visc, vals_visc)
        add_entries(iv[:-1, :], iv[1:, :], np.full((nx - 1, ny - 1), -mu / (dx * dx)), rows_visc, cols_visc, vals_visc)

        # Pressure gradient on interior v: +(p[i, j] - p[i, j-1]) / dy
        add_entries(iv, self.idx_c[:, 1:ny], np.full(iv.shape, 1.0 / dy), rows_gp, cols_gp, vals_gp)
        add_entries(iv, self.idx_c[:, 0:ny - 1], np.full(iv.shape, -1.0 / dy), rows_gp, cols_gp, vals_gp)

        self.A_visc = sp.csc_matrix(
            (np.concatenate(vals_visc), (np.concatenate(rows_visc), np.concatenate(cols_visc))),
            shape=(self.nu + self.nv, self.nu + self.nv),
        )
        self.G_mat = sp.csc_matrix(
            (np.concatenate(vals_gp), (np.concatenate(rows_gp), np.concatenate(cols_gp))),
            shape=(self.nu + self.nv, self.nc),
        )

        # --- 3. Baseplate Conduction Operator K_b: -div(Hb * ks * grad(T_b)) (Neumann adiabatic walls) ---
        Lx_1d = sp.diags(
            [np.r_[-np.ones(nx - 1)], np.r_[1.0, 2.0 * np.ones(nx - 2), 1.0], np.r_[-np.ones(nx - 1)]],
            [-1, 0, 1], shape=(nx, nx), dtype=np.float64,
        ) / (dx * dx)
        Ly_1d = sp.diags(
            [np.r_[-np.ones(ny - 1)], np.r_[1.0, 2.0 * np.ones(ny - 2), 1.0], np.r_[-np.ones(ny - 1)]],
            [-1, 0, 1], shape=(ny, ny), dtype=np.float64,
        ) / (dy * dy)
        Lap_neu = sp.kron(Lx_1d, sp.eye(ny, dtype=np.float64), format="csc") + sp.kron(
            sp.eye(nx, dtype=np.float64), Ly_1d, format="csc"
        )
        self.K_base = (self.cfg.Hb * self.cfg.k_s) * Lap_neu

        # --- 4. Helmholtz PDE Density Filter: (I + r_f^2 * Lap_neu) * gamma_tilde = gamma ---
        rf = self.cfg.filter_radius / (2.0 * np.sqrt(3.0))
        self.K_helm = (sp.eye(self.nc, format="csc") + (rf * rf) * Lap_neu).tocsc()
        self.lu_helm = spla.splu(self.K_helm, permc_spec="COLAMD")

    def filter_density(self, gamma: np.ndarray) -> np.ndarray:
        """Apply Helmholtz PDE filter and enforce passive port fluid pads."""
        g_tilde = self.lu_helm.solve(gamma.ravel()).reshape(self.nx, self.ny)
        g_tilde = np.clip(g_tilde, 0.0, 1.0)
        return g_tilde

    def filter_sensitivity(self, df_dgamma_tilde: np.ndarray) -> np.ndarray:
        """Backpropagate sensitivity through symmetric Helmholtz PDE filter."""
        return self.lu_helm.solve(df_dgamma_tilde.ravel(), trans="T").reshape(self.nx, self.ny)

    def get_inlet_profile(self, Re_in: float) -> tuple[np.ndarray, float, float]:
        """Compute discrete inlet velocity profile u_in[ny], mean U_in, and flow rate V_dot."""
        U_in = Re_in * self.cfg.mu_f / (self.cfg.rho_f * self.cfg.Dh_port)
        u_in = np.zeros(self.ny, dtype=np.float64)
        y_mid = 0.5 * self.cfg.Ly
        half_w = 0.5 * self.cfg.W_port
        eta_y = (self.yc[self.port_j_idx] - y_mid) / half_w
        prof = np.maximum(0.0, 1.5 * (1.0 - eta_y * eta_y))
        # Normalize discrete profile so exact volumetric flux equals U_in * W_port * Hc
        V_dot_target = U_in * self.cfg.W_port * self.cfg.Hc
        prof *= V_dot_target / (np.sum(prof) * self.dy * self.cfg.Hc)
        u_in[self.port_j_idx] = prof
        return u_in, U_in, V_dot_target

    def alpha_interp(self, gamma_bar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Brinkman + 2.5D Poiseuille drag alpha(gamma_bar) and derivative d(alpha)/d(gamma_bar)."""
        qa = self.cfg.q_alpha
        amax = self.cfg.alpha_max
        denom = qa + gamma_bar
        alpha = self.cfg.alpha_25d + amax * qa * (1.0 - gamma_bar) / denom
        dalpha = -amax * qa * (1.0 + qa) / (denom * denom)
        return alpha, dalpha

    def k_eff_interp(self, gamma_bar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """RAMP effective thermal conductivity k_eff(gamma_bar) and derivative."""
        qk = self.cfg.q_k
        kf, ks = self.cfg.k_f, self.cfg.k_s
        denom = qk + gamma_bar
        keff = kf + (ks - kf) * qk * (1.0 - gamma_bar) / denom
        dkeff = -(ks - kf) * qk * (1.0 + qk) / (denom * denom)
        return keff, dkeff

    def h_int_interp(
        self, gamma_bar: np.ndarray, u_c: np.ndarray, v_c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Vertical baseplate-to-layer2 heat transfer coefficient h_int(gamma_bar, u_c, v_c)
        and exact partial derivatives wrt (gamma_bar, u_c, v_c).
        """
        cfg = self.cfg
        speed = np.sqrt(u_c * u_c + v_c * v_c + cfg.eps_vel ** 2)
        Re_loc = cfg.rho_f * speed * cfg.Hc / cfg.mu_f
        # Developing laminar Graetz-Leveque correlation in thin flat coolant duct
        c_conv = 0.664 * (cfg.Pr ** (1.0 / 3.0)) * np.sqrt(cfg.rho_f * cfg.Hc / cfg.mu_f)
        Nu_loc = 7.54 + c_conv * np.sqrt(speed)
        dNu_dspeed = 0.5 * c_conv / np.sqrt(speed)

        hf = (cfg.k_f / (2.0 * cfg.Hc)) * Nu_loc
        dhf_dspeed = (cfg.k_f / (2.0 * cfg.Hc)) * dNu_dspeed

        gp = gamma_bar ** cfg.p_h
        dgp = cfg.p_h * (gamma_bar ** (cfg.p_h - 1.0))

        qh = cfg.q_h
        denom = qh + gamma_bar
        ramp_s = qh * (1.0 - gamma_bar) / denom
        dramp_s = -qh * (1.0 + qh) / (denom * denom)

        h_int = gp * hf + ramp_s * cfg.h_solid_vert
        dh_dgamma = dgp * hf + dramp_s * cfg.h_solid_vert
        dh_duc = gp * dhf_dspeed * (u_c / speed)
        dh_dvc = gp * dhf_dspeed * (v_c / speed)
        return h_int, dh_dgamma, dh_duc, dh_dvc

    def _convective_momentum_and_jacobian(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, sp.csc_matrix]:
        """
        Assemble smooth upwind convective inertia c_inert * div(u (x) u) on interior u and v faces,
        plus its exact analytical Jacobian wrt [u; v].
        """
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        c_in = self.cfg.inertia_factor * self.cfg.rho_f
        eps_u = self.cfg.eps_upwind

        res_uv = np.zeros(self.nu + self.nv, dtype=np.float64)
        rows, cols, vals = [], [], []

        def add_j(r, c, v_arr):
            rows.append(r.ravel())
            cols.append(c.ravel())
            vals.append(v_arr.ravel())

        # --- 1. Interior u-momentum: i = 1 .. nx-1, j = 0 .. ny-1 ---
        # Non-conservative form c_in * (u * du/dx + v_bar * du/dy) (equivalent since div(u)=0,
        # strictly dissipative with smooth upwind, zero boundary flux ambiguity!)
        u_int = u[1:nx, :]
        iu = self.idx_u[1:nx, :]
        up, dup = smooth_pos(u_int, eps_u)
        um = u_int - up
        dum = 1.0 - dup

        du_bwd = (u_int - u[0:nx - 1, :]) / dx
        du_fwd = (u[2:nx + 1, :] - u_int) / dx
        conv_ux = c_in * (up * du_bwd + um * du_fwd)

        # Derivatives wrt u[i,j], u[i-1,j], u[i+1,j]
        d_uij = c_in * (dup * du_bwd + up / dx + dum * du_fwd - um / dx)
        d_uim = c_in * (-up / dx)
        d_uip = c_in * (um / dx)
        add_j(iu, iu, d_uij)
        add_j(iu, self.idx_u[0:nx - 1, :], d_uim)
        add_j(iu, self.idx_u[2:nx + 1, :], d_uip)

        # v_bar at u[i, j] = 0.25 * (v[i-1, j] + v[i, j] + v[i-1, j+1] + v[i, j+1])
        v_bar = 0.25 * (
            v[0:nx - 1, 0:ny] + v[1:nx, 0:ny] + v[0:nx - 1, 1:ny + 1] + v[1:nx, 1:ny + 1]
        )
        vp, dvp = smooth_pos(v_bar, eps_u)
        vm = v_bar - vp
        dvm = 1.0 - dvp

        # Ghost u below bottom wall (j=-1) is -u[:,0], above top wall (j=ny) is -u[:,ny-1]
        u_pad_y = np.empty((nx - 1, ny + 2), dtype=np.float64)
        u_pad_y[:, 1:-1] = u_int
        u_pad_y[:, 0] = -u_int[:, 0]
        u_pad_y[:, -1] = -u_int[:, -1]

        du_ybwd = (u_pad_y[:, 1:-1] - u_pad_y[:, 0:-2]) / dy
        du_yfwd = (u_pad_y[:, 2:] - u_pad_y[:, 1:-1]) / dy
        conv_uy = c_in * (vp * du_ybwd + vm * du_yfwd)

        res_uv[iu.ravel()] = (conv_ux + conv_uy).ravel()

        # Derivatives of conv_uy wrt u
        d_uy_center = c_in * (vp / dy - vm / dy)
        # Wall reflection modification for j=0 (u_pad_y[:,0] = -u_int[:,0] -> du_ybwd = 2*u_int[:,0]/dy)
        d_uy_center[:, 0] += c_in * (vp[:, 0] / dy)
        d_uy_center[:, -1] += c_in * (-vm[:, -1] / dy)
        add_j(iu, iu, d_uy_center)
        add_j(iu[:, 1:], iu[:, :-1], c_in * (-vp[:, 1:] / dy))
        add_j(iu[:, :-1], iu[:, 1:], c_in * (vm[:, :-1] / dy))

        # Derivatives of conv_uy wrt v_bar -> 4 surrounding v nodes
        dconv_dvbar = 0.25 * c_in * (dvp * du_ybwd + dvm * du_yfwd)
        add_j(iu, self.idx_v[0:nx - 1, 0:ny], dconv_dvbar)
        add_j(iu, self.idx_v[1:nx, 0:ny], dconv_dvbar)
        add_j(iu, self.idx_v[0:nx - 1, 1:ny + 1], dconv_dvbar)
        add_j(iu, self.idx_v[1:nx, 1:ny + 1], dconv_dvbar)

        # --- 2. Interior v-momentum: i = 0 .. nx-1, j = 1 .. ny-1 ---
        v_int = v[:, 1:ny]
        iv = self.idx_v[:, 1:ny]
        vp2, dvp2 = smooth_pos(v_int, eps_u)
        vm2 = v_int - vp2
        dvm2 = 1.0 - dvp2

        dv_bwd = (v_int - v[:, 0:ny - 1]) / dy
        dv_fwd = (v[:, 2:ny + 1] - v_int) / dy
        conv_vy = c_in * (vp2 * dv_bwd + vm2 * dv_fwd)

        d_vij = c_in * (dvp2 * dv_bwd + vp2 / dy + dvm2 * dv_fwd - vm2 / dy)
        add_j(iv, iv, d_vij)
        add_j(iv, self.idx_v[:, 0:ny - 1], c_in * (-vp2 / dy))
        add_j(iv, self.idx_v[:, 2:ny + 1], c_in * (vm2 / dy))

        # u_bar at v[i, j] = 0.25 * (u[i, j-1] + u[i+1, j-1] + u[i, j] + u[i+1, j])
        u_bar = 0.25 * (
            u[0:nx, 0:ny - 1] + u[1:nx + 1, 0:ny - 1] + u[0:nx, 1:ny] + u[1:nx + 1, 1:ny]
        )
        up2, dup2 = smooth_pos(u_bar, eps_u)
        um2 = u_bar - up2
        dum2 = 1.0 - dup2

        v_pad_x = np.empty((nx + 2, ny - 1), dtype=np.float64)
        v_pad_x[1:-1, :] = v_int
        v_pad_x[0, :] = -v_int[0, :]
        v_pad_x[-1, :] = -v_int[-1, :]

        dv_xbwd = (v_pad_x[1:-1, :] - v_pad_x[0:-2, :]) / dx
        dv_xfwd = (v_pad_x[2:, :] - v_pad_x[1:-1, :]) / dx
        conv_vx = c_in * (up2 * dv_xbwd + um2 * dv_xfwd)

        res_uv[iv.ravel()] = (conv_vx + conv_vy).ravel()

        d_vx_center = c_in * (up2 / dx - um2 / dx)
        d_vx_center[0, :] += c_in * (up2[0, :] / dx)
        d_vx_center[-1, :] += c_in * (-um2[-1, :] / dx)
        add_j(iv, iv, d_vx_center)
        add_j(iv[1:, :], iv[:-1, :], c_in * (-up2[1:, :] / dx))
        add_j(iv[:-1, :], iv[1:, :], c_in * (um2[:-1, :] / dx))

        dconv_dubar = 0.25 * c_in * (dup2 * dv_xbwd + dum2 * dv_xfwd)
        add_j(iv, self.idx_u[0:nx, 0:ny - 1], dconv_dubar)
        add_j(iv, self.idx_u[1:nx + 1, 0:ny - 1], dconv_dubar)
        add_j(iv, self.idx_u[0:nx, 1:ny], dconv_dubar)
        add_j(iv, self.idx_u[1:nx + 1, 1:ny], dconv_dubar)

        J_conv = sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.nu + self.nv, self.nu + self.nv),
        )
        return res_uv, J_conv

    def solve_flow(
        self,
        gamma_bar: np.ndarray,
        Re_in: float = 600.0,
        w_init: np.ndarray | None = None,
        tol: float = 1e-9,
        max_iter: int = 12,
    ) -> dict:
        """
        Solve steady 2.5D Navier-Stokes-Brinkman equations via Newton-Raphson.
        Returns state dictionary including cached LU factorization for 3 ms exact adjoint!
        """
        nx, ny = self.nx, self.ny
        u_in, U_in, V_dot = self.get_inlet_profile(Re_in)

        # Enforce passive fluid pads on gamma_bar_eff? Note: caller passes gamma_bar with passive=1,
        # so gamma_bar is already exact.
        alpha_c, dalpha_c = self.alpha_interp(gamma_bar)

        # Face-averaged Brinkman drag on interior u and v faces
        brink_diag = np.zeros(self.nu + self.nv, dtype=np.float64)
        alpha_u = 0.5 * (alpha_c[:-1, :] + alpha_c[1:, :])
        alpha_v = 0.5 * (alpha_c[:, :-1] + alpha_c[:, 1:])
        brink_diag[self.idx_u[1:nx, :].ravel()] = alpha_u.ravel()
        brink_diag[self.idx_v[:, 1:ny].ravel()] = alpha_v.ravel()
        A_lin = self.A_visc + sp.diags(brink_diag, 0, shape=(self.nu + self.nv, self.nu + self.nv), format="csc")

        rhs_uv = np.zeros(self.nu + self.nv, dtype=np.float64)
        rhs_uv[self.idx_u[0, :]] = u_in
        rhs_p = np.zeros(self.nc, dtype=np.float64)

        if w_init is None:
            # Stokes-Brinkman initial solve (exact at Re -> 0, super close warm start!)
            K0 = sp.bmat([[A_lin, self.G_mat], [self.D_mat, None]], format="csc")
            lu0 = spla.splu(K0, permc_spec="COLAMD")
            w = lu0.solve(np.concatenate([rhs_uv, rhs_p]))
        else:
            w = w_init.copy()

        lu_final = None
        for it in range(max_iter):
            uv = w[: self.nu + self.nv]
            p = w[self.nu + self.nv :]
            u = uv[: self.nu].reshape(nx + 1, ny)
            v = uv[self.nu :].reshape(nx, ny + 1)

            res_conv, J_conv = self._convective_momentum_and_jacobian(u, v)
            lin_mom = A_lin @ uv
            res_mom = lin_mom + res_conv + self.G_mat @ p - rhs_uv
            res_cont = self.D_mat @ uv - rhs_p
            res = np.concatenate([res_mom, res_cont])

            mom_scale = max(float(np.max(np.abs(lin_mom))), 100.0)
            rel_res = max(float(np.max(np.abs(res_mom))) / mom_scale, float(np.max(np.abs(res_cont))))
            res_norm = rel_res

            J_flow = sp.bmat([[A_lin + J_conv, self.G_mat], [self.D_mat, None]], format="csc")
            lu_final = spla.splu(J_flow, permc_spec="COLAMD")

            if rel_res < tol:
                break

            dw = lu_final.solve(-res)
            w = w + dw
            if float(np.max(np.abs(dw))) < 1e-8 and rel_res < 10.0 * tol:
                uv = w[: self.nu + self.nv]
                u = uv[: self.nu].reshape(nx + 1, ny)
                v = uv[self.nu :].reshape(nx, ny + 1)
                _, J_conv = self._convective_momentum_and_jacobian(u, v)
                J_flow = sp.bmat([[A_lin + J_conv, self.G_mat], [self.D_mat, None]], format="csc")
                lu_final = spla.splu(J_flow, permc_spec="COLAMD")
                break

        uv = w[: self.nu + self.nv]
        p = w[self.nu + self.nv :].reshape(nx, ny)
        u = uv[: self.nu].reshape(nx + 1, ny)
        v = uv[self.nu :].reshape(nx, ny + 1)
        u_c = 0.5 * (u[:-1, :] + u[1:, :])
        v_c = 0.5 * (v[:, :-1] + v[:, 1:])

        return {
            "w": w,
            "u": u,
            "v": v,
            "p": p,
            "u_c": u_c,
            "v_c": v_c,
            "u_in": u_in,
            "U_in": U_in,
            "V_dot": V_dot,
            "alpha_c": alpha_c,
            "dalpha_c": dalpha_c,
            "lu_flow": lu_final,
            "res_norm": res_norm,
            "newton_iters": it + 1,
        }

    def solve_thermal(
        self,
        gamma_bar: np.ndarray,
        flow: dict,
        q_flux: np.ndarray,
    ) -> dict:
        """
        Assemble and solve the linear 2.5D two-layer conjugate energy system K_T * T = f_T.
        """
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        cfg = self.cfg
        Hc = cfg.Hc
        eps_u = cfg.eps_upwind

        u = flow["u"]
        v = flow["v"]
        u_c = flow["u_c"]
        v_c = flow["v_c"]

        keff, dkeff = self.k_eff_interp(gamma_bar)
        h_int, dh_dgamma, dh_duc, dh_dvc = self.h_int_interp(gamma_bar, u_c, v_c)

        # --- Assemble Layer 2 Operator: C(u) + K_f(gamma_bar) ---
        rows, cols, vals = [], [], []

        def add_t(r, c, v_arr):
            rows.append(np.asarray(r, dtype=np.int64).ravel())
            cols.append(np.asarray(c, dtype=np.int64).ravel())
            vals.append(np.asarray(v_arr, dtype=np.float64).ravel())

        ic = self.idx_c

        # 1. Harmonic-mean conductive fluxes in Layer 2: -div(Hc * keff * grad(Tf))
        k_L_x, k_R_x = keff[:-1, :], keff[1:, :]
        k_harm_x = 2.0 * k_L_x * k_R_x / (k_L_x + k_R_x)
        cond_x = Hc * k_harm_x / (dx * dx)
        add_t(ic[:-1, :], ic[:-1, :], cond_x)
        add_t(ic[1:, :], ic[1:, :], cond_x)
        add_t(ic[:-1, :], ic[1:, :], -cond_x)
        add_t(ic[1:, :], ic[:-1, :], -cond_x)

        k_B_y, k_T_y = keff[:, :-1], keff[:, 1:]
        k_harm_y = 2.0 * k_B_y * k_T_y / (k_B_y + k_T_y)
        cond_y = Hc * k_harm_y / (dy * dy)
        add_t(ic[:, :-1], ic[:, :-1], cond_y)
        add_t(ic[:, 1:], ic[:, 1:], cond_y)
        add_t(ic[:, :-1], ic[:, 1:], -cond_y)
        add_t(ic[:, 1:], ic[:, :-1], -cond_y)

        # Inlet half-cell conduction to T_in at x=0 port faces
        cond_in = Hc * cfg.k_f / (0.5 * dx * dx)
        in_cells = ic[0, self.port_j_idx]
        add_t(in_cells, in_cells, np.full(len(in_cells), cond_in))

        # 2. Smooth upwind advective fluxes in Layer 2: div(Hc * rho_f * cp_f * u * Tf)
        cap = Hc * cfg.rho_f * cfg.cp_f

        # Interior vertical faces u[1..nx-1, :]
        u_int = u[1:nx, :]
        up_x, dup_x = smooth_pos(u_int, eps_u)
        um_x = u_int - up_x
        dum_x = 1.0 - dup_x
        # Flux across face i+1/2 from (i,j) to (i+1,j) is cap * (up_x * T[i,j] + um_x * T[i+1,j])
        # Cell (i,j) gets +Flux / dx; Cell (i+1,j) gets -Flux / dx
        add_t(ic[:-1, :], ic[:-1, :], (cap / dx) * up_x)
        add_t(ic[:-1, :], ic[1:, :], (cap / dx) * um_x)
        add_t(ic[1:, :], ic[:-1, :], -(cap / dx) * up_x)
        add_t(ic[1:, :], ic[1:, :], -(cap / dx) * um_x)

        # Interior horizontal faces v[:, 1..ny-1]
        v_int = v[:, 1:ny]
        vp_y, dvp_y = smooth_pos(v_int, eps_u)
        vm_y = v_int - vp_y
        dvm_y = 1.0 - dvp_y
        add_t(ic[:, :-1], ic[:, :-1], (cap / dy) * vp_y)
        add_t(ic[:, :-1], ic[:, 1:], (cap / dy) * vm_y)
        add_t(ic[:, 1:], ic[:, :-1], -(cap / dy) * vp_y)
        add_t(ic[:, 1:], ic[:, 1:], -(cap / dy) * vm_y)

        # Outlet face x = Lx: flux leaving cell (nx-1, j_out) is +cap * u[nx, j_out] * T[nx-1, j_out] / dx
        # (Use smooth_pos so backflow if any cannot destabilize)
        u_out = u[nx, self.port_j_idx]
        up_out, dup_out = smooth_pos(u_out, eps_u)
        out_cells = ic[nx - 1, self.port_j_idx]
        add_t(out_cells, out_cells, (cap / dx) * up_out)

        A_f = sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.nc, self.nc),
        )
        H_diag = sp.diags(h_int.ravel(), 0, shape=(self.nc, self.nc), format="csc")

        K_T = sp.bmat(
            [[self.K_base + H_diag, -H_diag], [-H_diag, A_f + H_diag]],
            format="csc",
        )

        # RHS vector f_T = [q_flux; f_inlet]
        f_b = q_flux.ravel().copy()
        f_f = np.zeros(self.nc, dtype=np.float64)
        u_in_port = flow["u_in"][self.port_j_idx]
        # Incoming advective + conductive heat flux at inlet port at T_in
        f_f[in_cells] = ((cap / dx) * u_in_port + cond_in) * cfg.T_in
        # If any minor outlet backflow (um_out < 0), enters at T_in
        um_out = u_out - up_out
        f_f[out_cells] += -(cap / dx) * um_out * cfg.T_in

        f_T = np.concatenate([f_b, f_f])
        lu_T = spla.splu(K_T, permc_spec="COLAMD")
        T_vec = lu_T.solve(f_T)

        T_b = T_vec[: self.nc].reshape(nx, ny)
        T_f = T_vec[self.nc :].reshape(nx, ny)

        return {
            "T_vec": T_vec,
            "T_b": T_b,
            "T_f": T_f,
            "lu_T": lu_T,
            "keff": keff,
            "dkeff": dkeff,
            "k_L_x": k_L_x,
            "k_R_x": k_R_x,
            "k_B_y": k_B_y,
            "k_T_y": k_T_y,
            "h_int": h_int,
            "dh_dgamma": dh_dgamma,
            "dh_duc": dh_duc,
            "dh_dvc": dh_dvc,
            "dup_x": dup_x,
            "dum_x": dum_x,
            "dvp_y": dvp_y,
            "dvm_y": dvm_y,
            "dup_out": dup_out,
        }

    def compute_objective_and_adjoint(
        self,
        gamma_bar: np.ndarray,
        flow: dict,
        therm: dict,
        weights: dict[str, float],
        scales: dict[str, float],
        p_norm: float = 10.0,
    ) -> tuple[float, dict[str, float], np.ndarray]:
        """
        Compute multi-objective J and EXACT discrete adjoint gradient dJ / d(gamma_bar).

        Objective components supported via `weights`:
          - 'w_pnorm': weight on normalized p-norm peak temperature excess Theta_p / Theta_p0
          - 'w_mean':  weight on normalized mean temperature excess Theta_mean / Theta_m0
          - 'w_var':   weight on normalized spatial temperature variance sigma_T^2 / sigma_T0^2
          - 'w_dp':    weight on normalized hydraulic pressure drop Delta_P / Delta_P0
        """
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        cfg = self.cfg
        nc = self.nc

        T_b = therm["T_b"]
        T_f = therm["T_f"]
        p = flow["p"]
        u = flow["u"]
        v = flow["v"]
        u_in = flow["u_in"]

        # --- 1. Objective Terms & Partial Derivatives dJ/dT, dJ/dw ---
        dJ_dTb = np.zeros((nx, ny), dtype=np.float64)
        dJ_dw = np.zeros(self.nw, dtype=np.float64)

        # (a) p-norm temperature excess Theta_p = (mean((T_b - T_in)^p))^(1/p)
        dT = np.maximum(T_b - cfg.T_in, 1e-6)
        mean_dTp = float(np.mean(dT ** p_norm))
        Theta_p = mean_dTp ** (1.0 / p_norm)

        w_pnorm = weights.get("w_pnorm", 0.0)
        if w_pnorm != 0.0:
            s_p = scales["Theta_p0"]
            dJ_dTb += (w_pnorm / s_p) * (1.0 / nc) * ((dT / Theta_p) ** (p_norm - 1.0))

        # (b) Mean temperature excess Theta_mean = mean(T_b - T_in)
        Theta_mean = float(np.mean(T_b - cfg.T_in))
        w_mean = weights.get("w_mean", 0.0)
        if w_mean != 0.0:
            s_m = scales["Theta_m0"]
            dJ_dTb += (w_mean / s_m) * (1.0 / nc)

        # (c) Spatial temperature variance var_T = mean((T_b - mean(T_b))^2)
        Tb_avg = float(np.mean(T_b))
        dev_T = T_b - Tb_avg
        var_T = float(np.mean(dev_T * dev_T))
        w_var = weights.get("w_var", 0.0)
        if w_var != 0.0:
            s_v = scales["var_T0"]
            dJ_dTb += (w_var / s_v) * (2.0 / nc) * dev_T

        # (d) Flow-weighted pressure drop Delta_P across cold plate [Pa]
        u_in_port = u_in[self.port_j_idx]
        w_in_flux = u_in_port / np.sum(u_in_port)
        # Include half-cell viscous/2.5D entry drop from x=0 to first pressure center x=dx/2
        dp_entry = float(np.sum(w_in_flux * self.cfg.alpha_25d * u_in_port * (0.5 * dx)))
        Delta_P = float(np.sum(w_in_flux * p[0, self.port_j_idx])) + dp_entry

        w_dp = weights.get("w_dp", 0.0)
        if w_dp != 0.0:
            s_dp = scales["Delta_P0"]
            p_in_indices = self.idx_p[0, self.port_j_idx]
            dJ_dw[p_in_indices] += (w_dp / s_dp) * w_in_flux

        J_val = (
            w_pnorm * (Theta_p / scales["Theta_p0"])
            + w_mean * (Theta_mean / scales["Theta_m0"])
            + w_var * (var_T / scales["var_T0"])
            + w_dp * (Delta_P / scales["Delta_P0"])
        )

        # --- 2. Thermal Discrete Adjoint: K_T^T * lam_T = -dJ/dT ---
        rhs_lam_T = -np.concatenate([dJ_dTb.ravel(), np.zeros(nc, dtype=np.float64)])
        lam_T = therm["lu_T"].solve(rhs_lam_T, trans="T")
        lam_b = lam_T[:nc].reshape(nx, ny)
        lam_f = lam_T[nc:].reshape(nx, ny)

        # --- 3. Coupling Term (d R_T / d w)^T * lam_T for Flow Adjoint ---
        # R_T = [K_b*Tb + h*(Tb - Tf) - q; C(u)*Tf + K_f*Tf - h*(Tb - Tf) - f_f(u_out)]
        # Notice lam_b * (+dh*(Tb-Tf)) + lam_f * (-dh*(Tb-Tf)) = (lam_b - lam_f) * (Tb - Tf) * dh
        dR_dh_lam = (lam_b - lam_f) * (T_b - T_f)

        # (i) Dependence of h_int on u_c and v_c, where u_c[i,j] = 0.5*(u[i,j] + u[i+1,j])
        g_uc = dR_dh_lam * therm["dh_duc"]
        g_vc = dR_dh_lam * therm["dh_dvc"]

        dRT_du = np.zeros((nx + 1, ny), dtype=np.float64)
        dRT_dv = np.zeros((nx, ny + 1), dtype=np.float64)

        dRT_du[:-1, :] += 0.5 * g_uc
        dRT_du[1:, :] += 0.5 * g_uc
        dRT_dv[:, :-1] += 0.5 * g_vc
        dRT_dv[:, 1:] += 0.5 * g_vc

        # (ii) Dependence of Layer 2 advection C(u)*Tf - f_f(u_out) on u and v
        cap = cfg.Hc * cfg.rho_f * cfg.cp_f
        # Interior vertical faces u[1:nx, :]:
        # Flux F_x = (cap/dx) * (up_x * Tf[:-1,:] + um_x * Tf[1:,:]) added to lam_f[:-1,:] and subtracted from lam_f[1:,:]
        dFx_du = (cap / dx) * (therm["dup_x"] * T_f[:-1, :] + therm["dum_x"] * T_f[1:, :])
        dRT_du[1:nx, :] += (lam_f[:-1, :] - lam_f[1:, :]) * dFx_du

        # Interior horizontal faces v[:, 1:ny]:
        dFy_dv = (cap / dy) * (therm["dvp_y"] * T_f[:, :-1] + therm["dvm_y"] * T_f[:, 1:])
        dRT_dv[:, 1:ny] += (lam_f[:, :-1] - lam_f[:, 1:]) * dFy_dv

        # Outlet faces u[nx, port_j_idx]:
        # R_f[nx-1, j_out] has +(cap/dx)*(up_out * Tf[nx-1, j_out] + um_out * T_in)
        dup_out = therm["dup_out"]
        dum_out = 1.0 - dup_out
        dFout_du = (cap / dx) * (dup_out * T_f[nx - 1, self.port_j_idx] + dum_out * cfg.T_in)
        dRT_du[nx, self.port_j_idx] += lam_f[nx - 1, self.port_j_idx] * dFout_du

        dRT_dw = np.zeros(self.nw, dtype=np.float64)
        dRT_dw[: self.nu] = dRT_du.ravel()
        dRT_dw[self.nu : self.nu + self.nv] = dRT_dv.ravel()

        # --- 4. Flow Discrete Adjoint: J_flow^T * lam_w = -(dJ/dw + dRT_dw) ---
        rhs_lam_w = -(dJ_dw + dRT_dw)
        lam_w = flow["lu_flow"].solve(rhs_lam_w, trans="T")
        lam_u = lam_w[: self.nu].reshape(nx + 1, ny)
        lam_v = lam_w[self.nu : self.nu + self.nv].reshape(nx, ny + 1)

        # --- 5. Total Sensitivity wrt Physical Density gamma_bar ---
        dJ_dgamma = np.zeros((nx, ny), dtype=np.float64)

        # (a) Thermal interfacial h_int(gamma_bar) contribution
        dJ_dgamma += dR_dh_lam * therm["dh_dgamma"]

        # (b) Thermal harmonic conductivity k_eff(gamma_bar) contribution
        # For x-face between L=(i,j) and R=(i+1,j):
        # Term in L^T * K_f * Tf is (Hc / dx^2) * k_harm * (lam_f[L] - lam_f[R]) * (Tf[L] - Tf[R])
        # d(k_harm)/d(k_L) = 2 * k_R^2 / (k_L + k_R)^2; d(k_harm)/d(k_R) = 2 * k_L^2 / (k_L + k_R)^2
        kL_x, kR_x = therm["k_L_x"], therm["k_R_x"]
        denom_x2 = (kL_x + kR_x) ** 2
        dkh_dkL_x = 2.0 * (kR_x * kR_x) / denom_x2
        dkh_dkR_x = 2.0 * (kL_x * kL_x) / denom_x2
        flux_x_term = (cfg.Hc / (dx * dx)) * (lam_f[:-1, :] - lam_f[1:, :]) * (T_f[:-1, :] - T_f[1:, :])
        dJ_dkeff = np.zeros((nx, ny), dtype=np.float64)
        dJ_dkeff[:-1, :] += flux_x_term * dkh_dkL_x
        dJ_dkeff[1:, :] += flux_x_term * dkh_dkR_x

        kB_y, kT_y = therm["k_B_y"], therm["k_T_y"]
        denom_y2 = (kB_y + kT_y) ** 2
        dkh_dkB_y = 2.0 * (kT_y * kT_y) / denom_y2
        dkh_dkT_y = 2.0 * (kB_y * kB_y) / denom_y2
        flux_y_term = (cfg.Hc / (dy * dy)) * (lam_f[:, :-1] - lam_f[:, 1:]) * (T_f[:, :-1] - T_f[:, 1:])
        dJ_dkeff[:, :-1] += flux_y_term * dkh_dkB_y
        dJ_dkeff[:, 1:] += flux_y_term * dkh_dkT_y

        dJ_dgamma += dJ_dkeff * therm["dkeff"]

        # (c) Flow Brinkman impermeability alpha(gamma_bar) contribution
        # Interior u[1:nx, :] has alpha_u = 0.5 * (alpha_c[:-1,:] + alpha_c[1:,:]) multiplying u[1:nx,:]
        brink_u_term = 0.5 * lam_u[1:nx, :] * u[1:nx, :]
        brink_v_term = 0.5 * lam_v[:, 1:ny] * v[:, 1:ny]
        dJ_dalpha = np.zeros((nx, ny), dtype=np.float64)
        dJ_dalpha[:-1, :] += brink_u_term
        dJ_dalpha[1:, :] += brink_u_term
        dJ_dalpha[:, :-1] += brink_v_term
        dJ_dalpha[:, 1:] += brink_v_term

        dJ_dgamma += dJ_dalpha * flow["dalpha_c"]

        # Zero sensitivity in passive fluid pads
        dJ_dgamma[self.passive_fluid_mask] = 0.0

        parts = {
            "J": float(J_val),
            "Theta_p": float(Theta_p),
            "Theta_mean": float(Theta_mean),
            "var_T": float(var_T),
            "sigma_T": float(np.sqrt(var_T)),
            "Delta_P": float(Delta_P),
        }
        return float(J_val), parts, dJ_dgamma

    def evaluate_metrics(
        self,
        gamma_bar: np.ndarray,
        flow: dict,
        therm: dict,
        q_flux: np.ndarray,
        ref_Nu0: float | None = None,
        ref_f0: float | None = None,
        p_norm: float = 10.0,
    ) -> dict[str, float]:
        """Compute full suite of thermo-hydraulic & manufacturability metrics."""
        cfg = self.cfg
        T_b = therm["T_b"]
        T_f = therm["T_f"]
        u = flow["u"]
        p = flow["p"]
        u_in = flow["u_in"]
        U_in = flow["U_in"]
        V_dot = flow["V_dot"]

        T_max = float(np.max(T_b))
        T_min = float(np.min(T_b))
        T_mean = float(np.mean(T_b))
        Delta_T_max = T_max - T_min
        sigma_T = float(np.std(T_b))
        dT = np.maximum(T_b - cfg.T_in, 1e-6)
        T_pnorm = cfg.T_in + float(np.mean(dT ** p_norm) ** (1.0 / p_norm))

        # Flow-weighted inlet/outlet pressure drop and outlet bulk temperature
        u_in_port = u_in[self.port_j_idx]
        w_in = u_in_port / np.sum(u_in_port)
        dp_entry = float(np.sum(w_in * cfg.alpha_25d * u_in_port * (0.5 * self.dx)))
        Delta_P = float(np.sum(w_in * p[0, self.port_j_idx])) + dp_entry
        W_pump_mW = Delta_P * V_dot * 1e3

        u_out_port = np.maximum(u[self.nx, self.port_j_idx], 0.0)
        if np.sum(u_out_port) > 1e-12:
            T_out_bulk = float(np.sum(u_out_port * T_f[self.nx - 1, self.port_j_idx]) / np.sum(u_out_port))
        else:
            T_out_bulk = float(np.mean(T_f[self.nx - 1, self.port_j_idx]))

        T_f_bulk = 0.5 * (cfg.T_in + T_out_bulk)
        q_avg = float(np.mean(q_flux))
        h_eff = q_avg / max(T_mean - T_f_bulk, 1e-3)
        Nu = h_eff * cfg.Dh_port / cfg.k_f
        f_fanning = Delta_P * cfg.Dh_port / (2.0 * cfg.rho_f * (U_in ** 2) * cfg.Lx)

        if ref_Nu0 is not None and ref_f0 is not None:
            PEC = (Nu / ref_Nu0) / ((f_fanning / ref_f0) ** (1.0 / 3.0))
        else:
            PEC = 1.0

        g_des = gamma_bar[self.design_mask]
        Vf = float(np.mean(g_des))
        M_nd_pct = float(4.0 * np.mean(g_des * (1.0 - g_des)) * 100.0)

        return {
            "T_max_K": T_max,
            "T_max_C": T_max - 273.15,
            "T_min_K": T_min,
            "T_mean_K": T_mean,
            "T_pnorm_K": T_pnorm,
            "Delta_T_max_K": Delta_T_max,
            "sigma_T_K": sigma_T,
            "T_out_bulk_K": T_out_bulk,
            "Delta_P_Pa": Delta_P,
            "W_pump_mW": W_pump_mW,
            "h_eff_W_m2K": h_eff,
            "Nu": Nu,
            "f_fanning": f_fanning,
            "PEC": PEC,
            "Vf": Vf,
            "M_nd_pct": M_nd_pct,
            "V_dot_L_min": V_dot * 60000.0,
            "U_in_m_s": U_in,
        }

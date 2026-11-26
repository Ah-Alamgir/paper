"""
High-Fidelity 4-DOF Nonlinear Half-Car Active Suspension Truth Plant,
ISO 8608 Stochastic & Deterministic Road Profile Generators, Forward LiDAR
Preview Sensor Model, and ISO 2631-1 Whole-Body Vibration Weighting Filter.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class VehicleParams:
    """Physical parameters of the 4-DOF nonlinear half-car suspension plant."""
    # Fixed chassis IMU / reference point distances to front & rear axles [m]
    lf0: float = 1.25
    lr0: float = 1.45

    # Sprung mass [kg], longitudinal CG shift from IMU [m] (+ forward, - rearward),
    # and pitch moment of inertia about true CG [kg*m^2]
    ms: float = 750.0
    delta_cg: float = 0.0
    Iyy: float = 1220.0

    # Front and rear unsprung masses [kg]
    muf: float = 45.0
    mur: float = 45.0

    # Nonlinear cubic stiffening coil springs: F_s = k1 * dz + k3 * dz^3
    ksf1: float = 22000.0   # [N/m]
    ksf3: float = 1.5e6     # [N/m^3]
    ksr1: float = 24000.0   # [N/m]
    ksr3: float = 1.6e6     # [N/m^3]

    # Asymmetric piecewise-nonlinear hydraulic shock absorbers
    c_comp_f: float = 1050.0  # compression (dz_dot < 0) [N*s/m]
    c_reb_f: float = 2350.0   # rebound (dz_dot >= 0) [N*s/m]
    c_nl_f: float = 180.0     # nonlinear velocity term [N/(m/s)^1.5]

    c_comp_r: float = 1150.0  # compression (dz_dot < 0) [N*s/m]
    c_reb_r: float = 2550.0   # rebound (dz_dot >= 0) [N*s/m]
    c_nl_r: float = 200.0     # nonlinear velocity term [N/(m/s)^1.5]

    # Mean equivalent linear damping for nominal linear control models [N*s/m]
    cf_nom: float = 1700.0
    cr_nom: float = 1850.0

    # Suspension rattle-space stroke limit [m] and elastomeric bump-stop stiffness
    z_max: float = 0.08       # +/- 80 mm
    k_bs: float = 5.0e6       # [N/m^2]

    # Tire vertical stiffness [N/m] and damping [N*s/m]
    ktf: float = 200000.0
    ktr: float = 200000.0
    ctf: float = 150.0
    ctr: float = 150.0

    # Active actuator first-order lag, delay, saturation, and rate limit
    tau_act: float = 0.012    # 12 ms actuator bandwidth lag [s]
    tau_d: float = 0.030      # 30 ms pure transport delay [s]
    u_max: float = 4000.0     # Hard force saturation [N]
    du_max: float = 90000.0   # Slew-rate limit [N/s]
    eta_act: float = 0.80     # Electro-hydraulic/electromagnetic efficiency
    r_loss: float = 1.2e-5    # Static force holding loss coefficient [W/N^2]

    g: float = 9.81

    @property
    def wheelbase(self) -> float:
        return self.lf0 + self.lr0


def get_payload_config(state_name: str) -> tuple[float, float, float]:
    """Return (ms [kg], delta_cg [m], Iyy [kg*m^2]) for standardized payload states."""
    key = state_name.lower()
    if key == "unladen":
        return 580.0, 0.06, 950.0
    if key == "nominal":
        return 750.0, 0.00, 1220.0
    if key == "laden":
        # +28% sprung mass (960 kg) with rear-biased passenger/cargo CG shift (-0.14 m)
        return 960.0, -0.14, 1580.0
    raise ValueError(f"Unknown payload state: {state_name}")


class SpatialRoadProfile:
    """
    Spatially-indexed road elevation profile z_road(x) supporting:
      1) Deterministic rounded dual-axle speed bump (raised cosine)
      2) Stochastic ISO 8608 (Classes B, C, D) filtered spatial white noise
      3) Exact wheelbase coupling z_r(t) = z_road(V*t - L) and noisy LiDAR preview
    """

    def __init__(self, x_grid: np.ndarray, z_grid: np.ndarray, road_sigma: float):
        self.x_grid = x_grid
        self.z_grid = z_grid
        self.dx = float(x_grid[1] - x_grid[0])
        self.dz_dx_grid = np.gradient(z_grid, self.dx)
        self.road_sigma = float(max(road_sigma, 1e-4))

    def eval_at_x(self, x: np.ndarray | float, V: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (z_road(x), dz_dt(x) = V * dz_dx(x)) via fast linear interpolation."""
        x_clamped = np.clip(x, self.x_grid[0], self.x_grid[-1])
        z = np.interp(x_clamped, self.x_grid, self.z_grid)
        dz_dt = V * np.interp(x_clamped, self.x_grid, self.dz_dx_grid)
        return z, dz_dt

    @classmethod
    def speed_bump(
        cls,
        total_length: float = 80.0,
        dx: float = 0.002,
        x_start: float = 8.0,
        bump_length: float = 1.4,
        bump_height: float = 0.07,
        micro_roughness_std: float = 0.0005,
        seed: int = 42,
    ) -> "SpatialRoadProfile":
        """Create a deterministic rounded cosine speed bump (h=0.07 m) with background asphalt texture."""
        rng = np.random.default_rng(seed)
        x = np.arange(-5.0, total_length, dx)
        z = np.zeros_like(x)
        mask = (x >= x_start) & (x <= x_start + bump_length)
        z[mask] = 0.5 * bump_height * (1.0 - np.cos(2.0 * np.pi * (x[mask] - x_start) / bump_length))
        if micro_roughness_std > 0.0:
            # Subtle spatial low-pass micro-texture so estimator has faint background signal
            raw = rng.normal(0.0, micro_roughness_std, size=x.shape)
            b, a = signal.butter(2, 0.05)
            z = z + signal.filtfilt(b, a, raw)
        return cls(x, z, road_sigma=bump_height * 0.35)

    @classmethod
    def iso8608(
        cls,
        iso_class: str = "C",
        total_length: float = 320.0,
        dx: float = 0.005,
        seed: int = 42,
    ) -> "SpatialRoadProfile":
        """
        Generate exact ISO 8608:2016 stochastic road profile in spatial domain x [m].
        One-sided spatial PSD: G_d(n) = G_d(n0) * (n / n0)^(-2), n0 = 0.1 cycles/m,
        over standardized spatial frequency band n in [0.011, 2.83] cycles/m.
        """
        gd_map = {
            "A": 16e-6,
            "B": 64e-6,
            "C": 256e-6,
            "D": 1024e-6,
            "E": 4096e-6,
        }
        gd_n0 = gd_map[iso_class.upper()]
        n0 = 0.1
        n_min = 0.011   # ISO 8608 lower spatial cutoff [cycles/m]
        n_max = 2.83    # ISO 8608 tire-enveloping upper cutoff [cycles/m]

        rng = np.random.default_rng(seed)
        x = np.arange(-10.0, total_length, dx)

        # Spectral filtered spatial white noise across M=500 log-spaced spatial bands
        n_edges = np.geomspace(n_min, n_max, 501)
        n_centers = 0.5 * (n_edges[:-1] + n_edges[1:])
        dn = np.diff(n_edges)
        gd_vals = gd_n0 * ((n_centers / n0) ** (-2.0))
        amps = np.sqrt(2.0 * gd_vals * dn)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=len(n_centers))

        z = np.zeros_like(x)
        # Vectorized chunked cosine summation for low memory & fast setup
        chunk = 100
        for c0 in range(0, len(n_centers), chunk):
            nc = n_centers[c0 : c0 + chunk, None]
            ac = amps[c0 : c0 + chunk, None]
            pc = phases[c0 : c0 + chunk, None]
            z += np.sum(ac * np.cos(2.0 * np.pi * nc * x[None, :] + pc), axis=0)

        # Smooth zero lead-in over [-10, 1.5 m] so vehicle starts from clean static equilibrium
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.clip((x - 0.1) / 1.4, 0.0, 1.0)))
        z = z * ramp
        sigma_road = float(np.std(z[x > 2.0]))
        return cls(x, z, road_sigma=sigma_road)


class ForwardLiDARPreviewSensor:
    """
    Realistic forward automotive LiDAR / stereo-camera elevation preview sensor with:
      - Distance-dependent grazing-angle elevation noise variance:
            sigma_sens(d) = sigma_v0 * (0.65 + 0.14 * d^1.5)
      - Pixel-wise range/speckle noise + timestamp registration jitter delta_t_prev [s]
      - Wheelbase preview geometry for the rear axle
    """

    def __init__(
        self,
        road: SpatialRoadProfile,
        V: float,
        Ts: float,
        Np: int,
        wheelbase: float = 2.70,
        snr_db: float | None = 10.0,
        sigma_v0_override: float | None = None,
        alpha_graz: float = 0.0022,
        jitter_std_s: float = 0.0035,
        seed: int = 1042,
    ):
        self.road = road
        self.V = V
        self.Ts = Ts
        self.Np = Np
        self.wheelbase = wheelbase
        self.rng = np.random.default_rng(seed)

        if sigma_v0_override is not None:
            self.sigma_v0 = float(sigma_v0_override)
        elif snr_db is not None:
            self.sigma_v0 = road.road_sigma / (10.0 ** (snr_db / 20.0))
        else:
            self.sigma_v0 = 0.0

        self.alpha_graz = float(alpha_graz) if self.sigma_v0 > 0.0 else 0.0
        self.jitter_std_s = float(jitter_std_s) if self.sigma_v0 > 0.0 else 0.0

        self.j_idx = np.arange(Np)
        self.d_front = V * self.j_idx * Ts
        # Grazing-angle optical triangulation / beam divergence variance growth with lookahead d_j
        self.sigma_front = np.sqrt(
            (0.85 * self.sigma_v0) ** 2 + (self.alpha_graz * (self.d_front ** 1.4) + 0.38 * self.sigma_v0 * self.d_front) ** 2
        )
        if self.sigma_v0 == 0.0:
            self.sigma_front[:] = 0.0

        d_rear_ahead = np.maximum(0.25, self.d_front - wheelbase)
        self.sigma_rear = np.sqrt(
            (0.45 * self.sigma_v0) ** 2 + (0.7 * self.alpha_graz * (d_rear_ahead ** 1.35) + 0.20 * self.sigma_v0 * d_rear_ahead) ** 2
        )
        if self.sigma_v0 == 0.0:
            self.sigma_rear[:] = 0.0

    def get_preview(self, t_now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return raw noisy road preview vector w_raw [Np, 4] = [z_rf, dz_rf, z_rr, dz_rr]
        and per-horizon sensor variance arrays (var_f [Np], var_r [Np]).
        """
        dt_jit = self.rng.normal(0.0, self.jitter_std_s) if self.jitter_std_s > 0.0 else 0.0
        x_f_hor = self.V * (t_now + dt_jit) + self.d_front
        x_r_hor = (self.V * t_now - self.wheelbase) + self.d_front + 0.5 * self.V * dt_jit

        zf_true, dzf_true = self.road.eval_at_x(x_f_hor, self.V)
        zr_true, dzr_true = self.road.eval_at_x(x_r_hor, self.V)

        if self.sigma_v0 > 0.0:
            noise_f = self.sigma_front * self.rng.normal(0.0, 1.0, size=self.Np)
            noise_r = self.sigma_rear * self.rng.normal(0.0, 1.0, size=self.Np)
        else:
            noise_f = np.zeros(self.Np)
            noise_r = np.zeros(self.Np)

        zf_meas = zf_true + noise_f
        zr_meas = zr_true + noise_r

        if self.Np > 1:
            dzf_raw = np.gradient(zf_meas, self.Ts)
            dzr_raw = np.gradient(zr_meas, self.Ts)
        else:
            dzf_raw = dzf_true
            dzr_raw = dzr_true

        w_raw = np.column_stack([zf_meas, dzf_raw, zr_meas, dzr_raw])
        slope_rms = self.road.road_sigma * 2.5
        jit_var = (self.V * self.jitter_std_s * slope_rms) ** 2
        var_f = self.sigma_front ** 2 + jit_var
        var_r = self.sigma_rear ** 2 + 0.25 * jit_var
        return w_raw, var_f, var_r


def compute_nonlinear_corner_forces(
    x: np.ndarray, params: VehicleParams
) -> tuple[float, float, float, float, float, float]:
    """
    Compute exact nonlinear suspension forces and deflections for state x:
    x = [z_O, dz_O, theta, dtheta, z_uf, dz_uf, z_ur, dz_ur, u_act_f, u_act_r].
    Returns (F_susp_f, F_susp_r, dz_f, ddz_f, dz_r, ddz_r).
    """
    z_o, dz_o, th, dth, zuf, dzuf, zur, dzur, u_af, u_ar = x
    sin_th = np.sin(th)
    cos_th = np.cos(th)

    z_sf = z_o - params.lf0 * sin_th
    dz_sf = dz_o - params.lf0 * cos_th * dth
    z_sr = z_o + params.lr0 * sin_th
    dz_sr = dz_o + params.lr0 * cos_th * dth

    dz_f = z_sf - zuf
    ddz_f = dz_sf - dzuf
    dz_r = z_sr - zur
    ddz_r = dz_sr - dzur

    # Cubic stiffening springs
    f_sf = params.ksf1 * dz_f + params.ksf3 * (dz_f ** 3)
    f_sr = params.ksr1 * dz_r + params.ksr3 * (dz_r ** 3)

    # Asymmetric piecewise-nonlinear hydraulic dampers
    cf = params.c_reb_f if ddz_f >= 0.0 else params.c_comp_f
    cr = params.c_reb_r if ddz_r >= 0.0 else params.c_comp_r
    f_df = cf * ddz_f + params.c_nl_f * ddz_f * np.sqrt(abs(ddz_f))
    f_dr = cr * ddz_r + params.c_nl_r * ddz_r * np.sqrt(abs(ddz_r))

    # Progressive elastomeric bump-stops beyond +/- z_max
    ov_f = max(0.0, abs(dz_f) - params.z_max)
    ov_r = max(0.0, abs(dz_r) - params.z_max)
    f_bsf = params.k_bs * (ov_f ** 2) * np.sign(dz_f)
    f_bsr = params.k_bs * (ov_r ** 2) * np.sign(dz_r)

    # Upward force acting on sprung mass corners
    f_susp_f = -f_sf - f_df - f_bsf + u_af
    f_susp_r = -f_sr - f_dr - f_bsr + u_ar
    return f_susp_f, f_susp_r, dz_f, ddz_f, dz_r, ddz_r


def plant_derivatives(
    x: np.ndarray,
    u_delayed: np.ndarray,
    w_road: np.ndarray,
    params: VehicleParams,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Continuous-time ODE dx/dt of the 10-state 4-DOF nonlinear half-car plant.
    w_road = [z_rf, dz_rf, z_rr, dz_rr].
    """
    z_o, dz_o, th, dth, zuf, dzuf, zur, dzur, u_af, u_ar = x
    z_rf, dz_rf, z_rr, dz_rr = w_road
    sin_th = np.sin(th)
    cos_th = np.cos(th)

    f_susp_f, f_susp_r, dz_f, ddz_f, dz_r, ddz_r = compute_nonlinear_corner_forces(x, params)

    # Exact 2x2 coupled sprung-mass inertia matrix about fixed chassis IMU O_0
    m11 = params.ms
    m12 = -params.ms * params.delta_cg * cos_th
    m22 = params.Iyy + params.ms * (params.delta_cg ** 2) * (cos_th ** 2)
    det_m = m11 * m22 - m12 * m12

    rhs1 = f_susp_f + f_susp_r - params.ms * params.delta_cg * sin_th * (dth ** 2)
    rhs2 = (
        (-params.lf0 * f_susp_f + params.lr0 * f_susp_r) * cos_th
        + params.ms * (params.delta_cg ** 2) * sin_th * cos_th * (dth ** 2)
    )

    ddz_o = (m22 * rhs1 - m12 * rhs2) / det_m
    ddth = (-m12 * rhs1 + m11 * rhs2) / det_m

    # True CG vertical acceleration (comfort metric experienced at passenger/CG location)
    ddz_cg = ddz_o - params.delta_cg * cos_th * ddth + params.delta_cg * sin_th * (dth ** 2)

    # Static normal tire loads & unilateral tire-road contact
    L = params.wheelbase
    f_stat_f = (params.ms * (params.lr0 + params.delta_cg) / L + params.muf) * params.g
    f_stat_r = (params.ms * (params.lf0 - params.delta_cg) / L + params.mur) * params.g

    ft_f_raw = params.ktf * (z_rf - zuf) + params.ctf * (dz_rf - dzuf)
    ft_r_raw = params.ktr * (z_rr - zur) + params.ctr * (dz_rr - dzur)
    ft_f_dyn = max(-f_stat_f, ft_f_raw)
    ft_r_dyn = max(-f_stat_r, ft_r_raw)

    ddzuf = (-f_susp_f + ft_f_dyn) / params.muf
    ddzur = (-f_susp_r + ft_r_dyn) / params.mur

    # First-order actuator lag with hard command saturation & rate limits
    u_cmd_sat = np.clip(u_delayed, -params.u_max, params.u_max)
    du_af = np.clip((u_cmd_sat[0] - u_af) / params.tau_act, -params.du_max, params.du_max)
    du_ar = np.clip((u_cmd_sat[1] - u_ar) / params.tau_act, -params.du_max, params.du_max)

    dx = np.array([dz_o, ddz_o, dth, ddth, dzuf, ddzuf, dzur, ddzur, du_af, du_ar], dtype=float)
    aux = {
        "ddz_o": ddz_o,
        "ddz_cg": ddz_cg,
        "ddth": ddth,
        "dz_f": dz_f,
        "ddz_f": ddz_f,
        "dz_r": dz_r,
        "ddz_r": ddz_r,
        "f_susp_f": f_susp_f,
        "f_susp_r": f_susp_r,
        "ft_f_dyn": ft_f_dyn,
        "ft_r_dyn": ft_r_dyn,
        "f_stat_f": f_stat_f,
        "f_stat_r": f_stat_r,
    }
    return dx, aux


def rk4_step(
    x: np.ndarray,
    dt: float,
    u_del_0: np.ndarray,
    u_del_half: np.ndarray,
    u_del_1: np.ndarray,
    w_0: np.ndarray,
    w_half: np.ndarray,
    w_1: np.ndarray,
    params: VehicleParams,
) -> tuple[np.ndarray, dict[str, float]]:
    """Advance truth plant by one RK4 integration step (dt = 1 ms)."""
    k1, aux = plant_derivatives(x, u_del_0, w_0, params)
    k2, _ = plant_derivatives(x + 0.5 * dt * k1, u_del_half, w_half, params)
    k3, _ = plant_derivatives(x + 0.5 * dt * k2, u_del_half, w_half, params)
    k4, _ = plant_derivatives(x + dt * k3, u_del_1, w_1, params)
    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    x_next[8] = np.clip(x_next[8], -params.u_max, params.u_max)
    x_next[9] = np.clip(x_next[9], -params.u_max, params.u_max)
    return x_next, aux


def iso2631_wk_filter(acc_z: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    """
    Exact ISO 2631-1:1997 vertical whole-body vibration weighting filter W_k(s):
      W_k(s) = H_h(s) * H_l(s) * H_t(s) * H_s(s)
    discretized via bilinear transformation at sampling rate fs [Hz].
    """
    w1 = 2.0 * np.pi * 0.4
    q1 = 1.0 / np.sqrt(2.0)
    w2 = 2.0 * np.pi * 100.0
    q2 = 1.0 / np.sqrt(2.0)
    w3 = 2.0 * np.pi * 12.5
    w4 = 2.0 * np.pi * 12.5
    q4 = 0.63
    w5 = 2.0 * np.pi * 2.37
    q5 = 0.91
    w6 = 2.0 * np.pi * 3.35
    q6 = 0.91

    # Band-limiting high-pass H_h(s) & low-pass H_l(s)
    num_h = np.array([1.0, 0.0, 0.0])
    den_h = np.array([1.0, w1 / q1, w1 ** 2])

    num_l = np.array([w2 ** 2])
    den_l = np.array([1.0, w2 / q2, w2 ** 2])

    # Acceleration-velocity transition H_t(s)
    num_t = np.array([1.0 / w3, 1.0])
    den_t = np.array([1.0 / (w4 ** 2), 1.0 / (q4 * w4), 1.0])

    # Upward step H_s(s)
    gain_s = (w5 / w6) ** 2
    num_s = gain_s * np.array([1.0 / (w5 ** 2), 1.0 / (q5 * w5), 1.0])
    den_s = np.array([1.0 / (w6 ** 2), 1.0 / (q6 * w6), 1.0])

    num_all = np.poly1d(num_h) * np.poly1d(num_l) * np.poly1d(num_t) * np.poly1d(num_s)
    den_all = np.poly1d(den_h) * np.poly1d(den_l) * np.poly1d(den_t) * np.poly1d(den_s)

    z, p, k = signal.tf2zpk(num_all.coeffs, den_all.coeffs)
    zd, pd, kd = signal.bilinear_zpk(z, p, k, fs)
    sos = signal.zpk2sos(zd, pd, kd)
    return signal.sosfilt(sos, acc_z)

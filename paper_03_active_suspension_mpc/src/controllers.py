"""
Controllers and Online Parameter Estimation for the 4-DOF Nonlinear Half-Car
Active Suspension System:
  - Passive Baseline
  - Modal Heave-Pitch Skyhook Controller
  - Optimal Feedback LQR Controller
  - Nominal Road-Preview MPC
  - Proposed Delay-Compensated Adaptive Preview MPC (DC-APMPC) + Ablations
  - Online Dual Forgetting-Factor Recursive Least Squares (DFF-RLS) Estimator

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import time
import numpy as np
from scipy import linalg, signal, sparse
import osqp

from plant_and_roads import VehicleParams


def build_continuous_linear_model(
    params: VehicleParams,
    ms: float,
    delta_cg: float,
    Iyy: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct linearized 8-state continuous-time half-car matrices parameterized
    by (ms, delta_cg, Iyy) about fixed chassis IMU reference O_0:
      dx_m/dt = A_c * x_m + B_c * u_act + E_c * w
      y_perf  = C_perf * x_m + D_perf * u_act + F_perf * w
    where x_m = [z_O, dz_O, theta, dtheta, z_uf, dz_uf, z_ur, dz_ur]^T (8),
          u_act = [u_f, u_r]^T (2),
          w = [z_rf, dz_rf, z_rr, dz_rr]^T (4),
          y_perf = [ddz_cg, ddtheta, dz_f, dz_r, z_uf - z_rf, z_ur - z_rr]^T (6).
    """
    lf0 = params.lf0
    lr0 = params.lr0
    ksf = params.ksf1
    ksr = params.ksr1
    cf = params.cf_nom
    cr = params.cr_nom
    ktf = params.ktf
    ktr = params.ktr
    ctf = params.ctf
    ctr = params.ctr
    muf = params.muf
    mur = params.mur

    Lf = np.array([-ksf, -cf, ksf * lf0, cf * lf0, ksf, cf, 0.0, 0.0])
    Lr = np.array([-ksr, -cr, -ksr * lr0, -cr * lr0, 0.0, 0.0, ksr, cr])
    Bf = np.array([1.0, 0.0])
    Br = np.array([0.0, 1.0])

    # Coupled 2x2 sprung mass matrix M_s = [[ms, -ms*dcg], [-ms*dcg, Iyy + ms*dcg^2]]
    m11 = ms
    m12 = -ms * delta_cg
    m22 = Iyy + ms * (delta_cg ** 2)
    det_m = m11 * m22 - m12 * m12
    Minv = np.array([[m22, -m12], [-m12, m11]]) / det_m

    rhs_x = np.vstack([Lf + Lr, -lf0 * Lf + lr0 * Lr])
    rhs_u = np.vstack([Bf + Br, -lf0 * Bf + lr0 * Br])

    acc_x = Minv @ rhs_x
    acc_u = Minv @ rhs_u

    A_c = np.zeros((8, 8))
    B_c = np.zeros((8, 2))
    E_c = np.zeros((8, 4))

    A_c[0, 1] = 1.0
    A_c[1, :] = acc_x[0, :]
    B_c[1, :] = acc_u[0, :]

    A_c[2, 3] = 1.0
    A_c[3, :] = acc_x[1, :]
    B_c[3, :] = acc_u[1, :]

    A_c[4, 5] = 1.0
    A_c[5, :] = -Lf / muf
    A_c[5, 4] += -ktf / muf
    A_c[5, 5] += -ctf / muf
    B_c[5, :] = -Bf / muf
    E_c[5, 0] = ktf / muf
    E_c[5, 1] = ctf / muf

    A_c[6, 7] = 1.0
    A_c[7, :] = -Lr / mur
    A_c[7, 6] += -ktr / mur
    A_c[7, 7] += -ctr / mur
    B_c[7, :] = -Br / mur
    E_c[7, 2] = ktr / mur
    E_c[7, 3] = ctr / mur

    C_perf = np.zeros((6, 8))
    D_perf = np.zeros((6, 2))
    F_perf = np.zeros((6, 4))

    C_perf[0, :] = acc_x[0, :] - delta_cg * acc_x[1, :]
    D_perf[0, :] = acc_u[0, :] - delta_cg * acc_u[1, :]
    C_perf[1, :] = acc_x[1, :]
    D_perf[1, :] = acc_u[1, :]
    C_perf[2, :] = np.array([1.0, 0.0, -lf0, 0.0, -1.0, 0.0, 0.0, 0.0])
    C_perf[3, :] = np.array([1.0, 0.0, lr0, 0.0, 0.0, 0.0, -1.0, 0.0])
    C_perf[4, 4] = 1.0
    F_perf[4, 0] = -1.0
    C_perf[5, 6] = 1.0
    F_perf[5, 2] = -1.0

    return A_c, B_c, E_c, C_perf, D_perf, F_perf


def discretize_zoh(A_c: np.ndarray, B_all: np.ndarray, Ts: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact Zero-Order Hold (ZOH) discretization via Padé-scaling matrix exponential."""
    n = A_c.shape[0]
    m = B_all.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A_c * Ts
    M[:n, n:] = B_all * Ts
    em = linalg.expm(M)
    return em[:n, :n], em[:n, n:]


class DualForgettingRLS:
    """
    Online Dual Forgetting-Factor Recursive Least Squares (DFF-RLS) estimator
    for coupled sprung mass m_s, longitudinal CG offset delta_cg, and pitch
    inertia I_yy in fixed chassis IMU coordinates:
      theta_vec = [m_s, m_s * delta_cg, I_yy + m_s * delta_cg^2]^T
    with bandpass regressor filtering, persistence-of-excitation gating, and
    innovation-driven directional covariance boosting (anti-windup).
    """

    def __init__(
        self,
        params: VehicleParams,
        Ts: float = 0.010,
        ms_init: float = 750.0,
        dcg_init: float = 0.0,
        Iyy_init: float = 1220.0,
    ):
        self.params = params
        self.Ts = Ts
        self.theta = np.array(
            [ms_init, ms_init * dcg_init, Iyy_init + ms_init * (dcg_init ** 2)],
            dtype=float,
        )
        self.P = np.diag([5.0e4, 9.0e2, 1.0e5])

        # 2nd-order Butterworth bandpass filter [0.5 Hz, 9.0 Hz] at 100 Hz
        # Concentrates regression energy in the sprung-mass rigid-body mode band
        nyq = 0.5 / Ts
        self.sos_bp = signal.butter(2, [0.50 / nyq, 9.0 / nyq], btype="bandpass", output="sos")
        self._zi_signals = np.zeros((self.sos_bp.shape[0], 4, 2))

        self.ms_hat = float(ms_init)
        self.dcg_hat = float(dcg_init)
        self.Iyy_hat = float(Iyy_init)
        self.last_lambda_m = 0.996
        self.last_lambda_th = 0.996

    def update(
        self,
        ddz_o_meas: float,
        ddth_meas: float,
        dz_f_meas: float,
        ddz_f_meas: float,
        dz_r_meas: float,
        ddz_r_meas: float,
        u_act_meas: np.ndarray,
    ) -> tuple[float, float, float]:
        """Update parameter estimate using noisy IMU & suspension deflection measurements."""
        p = self.params
        f_sf = p.ksf1 * dz_f_meas + p.ksf3 * (dz_f_meas ** 3)
        f_sr = p.ksr1 * dz_r_meas + p.ksr3 * (dz_r_meas ** 3)
        cf = p.c_reb_f if ddz_f_meas >= 0.0 else p.c_comp_f
        cr = p.c_reb_r if ddz_r_meas >= 0.0 else p.c_comp_r
        f_df = cf * ddz_f_meas + p.c_nl_f * ddz_f_meas * np.sqrt(abs(ddz_f_meas))
        f_dr = cr * ddz_r_meas + p.c_nl_r * ddz_r_meas * np.sqrt(abs(ddz_r_meas))

        ov_f = max(0.0, abs(dz_f_meas) - p.z_max)
        ov_r = max(0.0, abs(dz_r_meas) - p.z_max)
        f_bsf = p.k_bs * (ov_f ** 2) * np.sign(dz_f_meas)
        f_bsr = p.k_bs * (ov_r ** 2) * np.sign(dz_r_meas)

        F_f = -f_sf - f_df - f_bsf + u_act_meas[0]
        F_r = -f_sr - f_dr - f_bsr + u_act_meas[1]

        raw_vec = np.array([F_f + F_r, -p.lf0 * F_f + p.lr0 * F_r, ddz_o_meas, ddth_meas])
        filt_vec = np.zeros(4)
        for ch in range(4):
            out, self._zi_signals[:, ch, :] = signal.sosfilt(
                self.sos_bp, [raw_vec[ch]], zi=self._zi_signals[:, ch, :]
            )
            filt_vec[ch] = out[0]

        y1, y2, phi_z, phi_th = filt_vec

        # Channel 1: Translational heave regression y1 = [phi_z, -phi_th, 0] * theta
        phi1 = np.array([phi_z, -phi_th, 0.0])
        exc1 = phi_z * phi_z + 0.5 * phi_th * phi_th
        if exc1 > 0.035:
            err1 = y1 - float(phi1 @ self.theta)
            nis1 = (err1 ** 2) / (1800.0 + float(phi1 @ self.P @ phi1))
            lam_m = float(np.clip(0.9985 - 0.048 * np.tanh(nis1 / 5.0), 0.945, 0.9985))
            if nis1 > 3.5 and self.P[0, 0] < 1.8e4:
                self.P[0, 0] += 5500.0
                self.P[1, 1] += 180.0
            denom1 = lam_m + float(phi1 @ self.P @ phi1)
            K1 = (self.P @ phi1) / denom1
            self.theta = self.theta + K1 * err1
            self.P = (self.P - np.outer(K1, phi1 @ self.P)) / lam_m
            self.last_lambda_m = lam_m

        # Channel 2: Rotational pitch torque regression y2 = [0, -phi_z, phi_th] * theta
        phi2 = np.array([0.0, -phi_z, phi_th])
        exc2 = phi_th * phi_th + 0.25 * phi_z * phi_z
        if exc2 > 0.025:
            err2 = y2 - float(phi2 @ self.theta)
            nis2 = (err2 ** 2) / (2800.0 + float(phi2 @ self.P @ phi2))
            lam_th = float(np.clip(0.9985 - 0.042 * np.tanh(nis2 / 5.0), 0.950, 0.9985))
            if nis2 > 3.5 and self.P[2, 2] < 2.5e4:
                self.P[2, 2] += 7000.0
                self.P[1, 1] += 180.0
            denom2 = lam_th + float(phi2 @ self.P @ phi2)
            K2 = (self.P @ phi2) / denom2
            self.theta = self.theta + K2 * err2
            self.P = (self.P - np.outer(K2, phi2 @ self.P)) / lam_th
            self.last_lambda_th = lam_th

        self.P = 0.5 * (self.P + self.P.T)
        for idx, p_max in [(0, 8.0e4), (1, 3.0e3), (2, 1.5e5)]:
            if self.P[idx, idx] > p_max:
                scale = np.sqrt(p_max / self.P[idx, idx])
                self.P[idx, :] *= scale
                self.P[:, idx] *= scale

        ms_raw = float(np.clip(self.theta[0], 480.0, 1120.0))
        dcg_raw = float(np.clip(self.theta[1] / ms_raw, -0.25, 0.25))
        Iyy_raw = float(np.clip(self.theta[2] - ms_raw * (dcg_raw ** 2), 800.0, 1950.0))
        self.theta[0] = ms_raw
        self.theta[1] = ms_raw * dcg_raw
        self.theta[2] = Iyy_raw + ms_raw * (dcg_raw ** 2)

        alpha_s = 0.20
        self.ms_hat = (1.0 - alpha_s) * self.ms_hat + alpha_s * ms_raw
        self.dcg_hat = (1.0 - alpha_s) * self.dcg_hat + alpha_s * dcg_raw
        self.Iyy_hat = (1.0 - alpha_s) * self.Iyy_hat + alpha_s * Iyy_raw
        return self.ms_hat, self.dcg_hat, self.Iyy_hat


class PassiveController:
    """Zero-force passive suspension baseline."""

    def reset(self) -> None:
        pass

    def compute_control(self, *args, **kwargs) -> tuple[np.ndarray, float, tuple[float, float, float]]:
        return np.zeros(2), 0.0, (750.0, 0.0, 1220.0)


class SkyhookController:
    """Active modal heave-pitch Skyhook damping baseline."""

    def __init__(
        self,
        params: VehicleParams,
        c_sky_heave: float = 3100.0,
        c_sky_pitch: float = 3600.0,
    ):
        self.params = params
        self.c_sky_heave = c_sky_heave
        self.c_sky_pitch = c_sky_pitch

    def reset(self) -> None:
        pass

    def compute_control(
        self,
        x_meas: np.ndarray,
        *args,
        **kwargs,
    ) -> tuple[np.ndarray, float, tuple[float, float, float]]:
        t0 = time.perf_counter()
        _, dz_o, _, dth, _, _, _, _, _, _ = x_meas
        lf0 = self.params.lf0
        lr0 = self.params.lr0
        L = lf0 + lr0

        f_heave = -self.c_sky_heave * dz_o
        tau_pitch = -self.c_sky_pitch * dth

        u_f = (lr0 * f_heave - tau_pitch) / L
        u_r = (lf0 * f_heave + tau_pitch) / L
        u_cmd = np.clip([u_f, u_r], -self.params.u_max, self.params.u_max)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return u_cmd, dt_ms, (750.0, 0.0, 1220.0)


class LQRController:
    """Infinite-horizon discrete-time Optimal LQR feedback controller (nominal plant, no preview/delay)."""

    def __init__(self, params: VehicleParams, Ts: float = 0.010):
        self.params = params
        self.Ts = Ts
        A_c, B_c, _, C_p, D_p, _ = build_continuous_linear_model(params, 750.0, 0.0, 1220.0)
        A_d, B_d = discretize_zoh(A_c, B_c, Ts)

        # Ride-oriented optimal state/output LQR avoiding high-frequency wheel-hop gain
        Q = np.diag([4.0e4, 1.35e4, 5.5e4, 1.65e4, 1.2e4, 80.0, 1.2e4, 80.0])
        R = np.diag([2.2e-4, 2.2e-4])
        P = linalg.solve_discrete_are(A_d, B_d, Q, R)
        self.K = linalg.solve(R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)

    def reset(self) -> None:
        pass

    def compute_control(
        self,
        x_meas: np.ndarray,
        *args,
        **kwargs,
    ) -> tuple[np.ndarray, float, tuple[float, float, float]]:
        t0 = time.perf_counter()
        u_cmd = -self.K @ x_meas[:8]
        u_cmd = np.clip(u_cmd, -self.params.u_max, self.params.u_max)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return u_cmd, dt_ms, (750.0, 0.0, 1220.0)


class UnifiedPreviewMPC:
    """
    Unified Constrained Road-Preview Model Predictive Controller supporting:
      1) Proposed `DC-APMPC` (use_delay_comp=True, use_mass_adapt=True, use_cov_preview=True)
      2) `Nominal Preview-MPC` (use_delay_comp=False, use_mass_adapt=False, use_cov_preview=False)
      3) All three systematic single-component ablations:
         - `w/o Delay Augmentation`
         - `w/o Online Mass Adaptation`
         - `w/o Covariance Preview Filtering`
    Decision variables are scaled in kN (1e3 N) and cm (1e-2 m) with exact L1+L2 soft
    rattle-space slack penalty, yielding O(50) Hessian conditioning and sub-millisecond OSQP solves.
    """

    def __init__(
        self,
        params: VehicleParams,
        Ts: float = 0.010,
        Np: int = 20,
        Nc: int = 10,
        tau_d_est: float = 0.030,
        use_delay_comp: bool = True,
        use_mass_adapt: bool = True,
        use_cov_preview: bool = True,
    ):
        self.params = params
        self.Ts = Ts
        self.Np = Np
        self.Nc = Nc
        self.tau_d_est = tau_d_est if use_delay_comp else 0.0
        self.use_delay_comp = use_delay_comp
        self.use_mass_adapt = use_mass_adapt
        self.use_cov_preview = use_cov_preview

        # Unit scaling: u_N = U_SCALE * u_kN, eps_m = EPS_SCALE * eps_cm
        self.u_scale = 1000.0
        self.eps_scale = 0.01

        # Identical physical performance & control weights across all MPC variants
        self.Q_y = np.diag([16.0, 10.5, 1800.0, 1800.0, 15000.0, 15000.0])
        self.R_u = np.diag([1.2e-6, 1.2e-6]) * (self.u_scale ** 2)     # O(1.2) in kN^2
        self.R_du = np.diag([3.2e-6, 3.2e-6]) * (self.u_scale ** 2)    # O(3.2) in kN^2
        self.rho_slack_l2 = 650.0                                      # O(650) in cm^2
        self.rho_slack_l1 = 180.0                                      # Exact L1 slack penalty
        self.z_max_mpc = 0.075 if (use_delay_comp and use_mass_adapt) else params.z_max

        if self.use_delay_comp:
            self.d_int = int(np.floor(self.tau_d_est / Ts + 1e-9))
            self.alpha_d = float(max(0.0, self.tau_d_est / Ts - self.d_int))
            self.buf_len = self.d_int + (1 if self.alpha_d > 1e-6 else 0)
        else:
            self.d_int = 0
            self.alpha_d = 0.0
            self.buf_len = 0

        self.estimator = DualForgettingRLS(params, Ts=Ts)

        self.nu = 2
        self.n_dec = self.nu * self.Nc + 1

        T_du = np.zeros((self.nu * self.Nc, self.nu * self.Nc))
        S_prev = np.zeros((self.nu * self.Nc, self.nu))
        for i in range(self.Nc):
            S_prev[2 * i : 2 * i + 2, :] = np.eye(2)
            for j in range(i + 1):
                T_du[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = np.eye(2)
        self.T_du = T_du
        self.S_prev = S_prev

        M_mb = np.zeros((self.nu * self.Np, self.nu * self.Nc))
        for i in range(self.Np):
            col = min(i, self.Nc - 1)
            M_mb[2 * i : 2 * i + 2, 2 * col : 2 * col + 2] = np.eye(2)
        self.M_mb = M_mb
        self.Phi_du = self.M_mb @ self.T_du
        self.Phi_uprev = self.M_mb @ self.S_prev

        self.Q_bar = np.kron(np.eye(self.Np), self.Q_y)
        self.Ru_bar = np.kron(np.eye(self.Nc), self.R_u)
        self.Rdu_bar = np.kron(np.eye(self.Nc), self.R_du)
        self.H_reg = self.T_du.T @ self.Ru_bar @ self.T_du + self.Rdu_bar

        n_du = 2 * self.Nc
        n_dz = 2 * self.Np
        P_pat = np.zeros((self.n_dec, self.n_dec), dtype=bool)
        P_pat[:n_du, :n_du] = np.triu(np.ones((n_du, n_du), dtype=bool))
        P_pat[-1, -1] = True
        r_p, c_p = np.nonzero(P_pat)
        self._P_csc_template = sparse.csc_matrix(
            (np.ones(len(r_p)), (r_p, c_p)), shape=(self.n_dec, self.n_dec)
        )

        A_pat = np.zeros((self.n_dec + n_du + 2 * n_dz, self.n_dec), dtype=bool)
        A_pat[: self.n_dec, : self.n_dec] = np.eye(self.n_dec, dtype=bool)
        r2 = self.n_dec
        A_pat[r2 : r2 + n_du, :n_du] = self.T_du != 0
        r3 = r2 + n_du
        A_pat[r3 : r3 + 2 * n_dz, :n_du] = True
        A_pat[r3 : r3 + 2 * n_dz, -1] = True
        r_a, c_a = np.nonzero(A_pat)
        self._A_csc_template = sparse.csc_matrix(
            (np.ones(len(r_a)), (r_a, c_a)), shape=A_pat.shape
        )

        self._solver: osqp.OSQP | None = None
        self._cached_params = (0.0, 0.0, 0.0)
        self._warm_x = np.zeros(self.n_dec)
        self.u_prev_kn = np.zeros(2)
        self.u_hist = np.zeros((max(1, self.buf_len), 2))
        self._zf_est = np.zeros(self.Np)
        self._Pf_est = np.ones(self.Np) * 1e-3
        self._zr_est = np.zeros(self.Np)
        self._Pr_est = np.ones(self.Np) * 1e-3
        self._preview_initialized = False
        self._rebuild_prediction_matrices(750.0, 0.0, 1220.0)

    def reset(self) -> None:
        self.estimator = DualForgettingRLS(self.params, Ts=self.Ts)
        self._cached_params = (0.0, 0.0, 0.0)
        self._warm_x = np.zeros(self.n_dec)
        self.u_prev_kn = np.zeros(2)
        self.u_hist = np.zeros((max(1, self.buf_len), 2))
        self._zf_est = np.zeros(self.Np)
        self._Pf_est = np.ones(self.Np) * 1e-3
        self._zr_est = np.zeros(self.Np)
        self._Pr_est = np.ones(self.Np) * 1e-3
        self._preview_initialized = False
        self._rebuild_prediction_matrices(750.0, 0.0, 1220.0)

    def _rebuild_prediction_matrices(self, ms: float, dcg: float, Iyy: float) -> None:
        """Fast block-Toeplitz horizon assembly in normalized (kN, cm) coordinates."""
        p = self.params
        A_c, B_c, E_c, C_p, D_p, F_p = build_continuous_linear_model(p, ms, dcg, Iyy)

        if self.use_delay_comp:
            A_10 = np.zeros((10, 10))
            A_10[:8, :8] = A_c
            A_10[:8, 8:10] = B_c
            A_10[8:10, 8:10] = -np.eye(2) / p.tau_act

            B_10_all = np.zeros((10, 6))
            B_10_all[8:10, :2] = (self.u_scale / p.tau_act) * np.eye(2)
            B_10_all[:8, 2:6] = E_c

            Ad_10, Bd_all = discretize_zoh(A_10, B_10_all, self.Ts)
            Bd_10_kn = Bd_all[:, :2]
            Ed_10 = Bd_all[:, 2:6]
            C_10 = np.hstack([C_p, D_p])

            if self.buf_len == 0:
                A_aug, B_aug_kn, E_aug, C_aug = Ad_10, Bd_10_kn, Ed_10, C_10
                D_aug_kn = np.zeros((6, 2))
            else:
                # Note: historical buffer stores u_hist in kN for consistent O(1) scaling!
                nx = 10 + 2 * self.buf_len
                A_aug = np.zeros((nx, nx))
                B_aug_kn = np.zeros((nx, 2))
                E_aug = np.zeros((nx, 4))

                A_aug[:10, :10] = Ad_10
                E_aug[:10, :] = Ed_10
                if self.alpha_d > 1e-6:
                    A_aug[:10, 10:12] = self.alpha_d * Bd_10_kn
                    if self.buf_len >= 2:
                        A_aug[:10, 12:14] = (1.0 - self.alpha_d) * Bd_10_kn
                    else:
                        B_aug_kn[:10, :] = (1.0 - self.alpha_d) * Bd_10_kn
                else:
                    A_aug[:10, 10:12] = Bd_10_kn

                for b in range(self.buf_len - 1):
                    r0 = 10 + 2 * b
                    A_aug[r0 : r0 + 2, r0 + 2 : r0 + 4] = np.eye(2)
                B_aug_kn[10 + 2 * (self.buf_len - 1) : 10 + 2 * self.buf_len, :] = np.eye(2)

                C_aug = np.zeros((6, nx))
                C_aug[:, :10] = C_10
                D_aug_kn = np.zeros((6, 2))
        else:
            Ad_8, Bd_all = discretize_zoh(A_c, np.hstack([B_c * self.u_scale, E_c]), self.Ts)
            A_aug = Ad_8
            B_aug_kn = Bd_all[:, :2]
            E_aug = Bd_all[:, 2:6]
            C_aug = C_p
            D_aug_kn = D_p * self.u_scale

        nx = A_aug.shape[0]
        ny = 6
        Np = self.Np
        # Scale rattle-space rows into cm (100 * m) so constraint rows are O(1)!
        C_dz_cm = 100.0 * C_aug[2:4, :]

        CA = np.zeros((Np + 1, ny, nx))
        CAB = np.zeros((Np, ny, 2))
        CAE = np.zeros((Np, ny, 4))
        CdzA = np.zeros((Np + 1, 2, nx))
        CdzAB = np.zeros((Np, 2, 2))
        CdzAE = np.zeros((Np, 2, 4))

        Ak = np.eye(nx)
        for k in range(Np + 1):
            CA[k] = C_aug @ Ak
            CdzA[k] = C_dz_cm @ Ak
            if k < Np:
                CAB[k] = CA[k] @ B_aug_kn
                CAE[k] = CA[k] @ E_aug
                CdzAB[k] = CdzA[k] @ B_aug_kn
                CdzAE[k] = CdzA[k] @ E_aug
                Ak = Ak @ A_aug

        S_x = CA[:Np].reshape(ny * Np, nx)
        G_x_dz = CdzA[1 : Np + 1].reshape(2 * Np, nx)

        S_u = np.zeros((ny * Np, 2 * Np))
        S_w = np.zeros((ny * Np, 4 * Np))
        G_u_dz = np.zeros((2 * Np, 2 * Np))
        G_w_dz = np.zeros((2 * Np, 4 * Np))

        for i in range(Np):
            ry = slice(ny * i, ny * (i + 1))
            S_u[ry, 2 * i : 2 * i + 2] = D_aug_kn
            S_w[ry, 4 * i : 4 * i + 4] = F_p
            for j in range(i):
                S_u[ry, 2 * j : 2 * j + 2] = CAB[i - 1 - j]
                S_w[ry, 4 * j : 4 * j + 4] = CAE[i - 1 - j]

            rdz = slice(2 * i, 2 * (i + 1))
            for j in range(i + 1):
                G_u_dz[rdz, 2 * j : 2 * j + 2] = CdzAB[i - j]
                G_w_dz[rdz, 4 * j : 4 * j + 4] = CdzAE[i - j]

        Su_du = S_u @ self.Phi_du
        Gdz_du = G_u_dz @ self.Phi_du

        H_du = Su_du.T @ self.Q_bar @ Su_du + self.H_reg
        H_du = 0.5 * (H_du + H_du.T) + 1e-6 * np.eye(2 * self.Nc)

        P_full = np.zeros((self.n_dec, self.n_dec))
        P_full[:-1, :-1] = H_du
        P_full[-1, -1] = self.rho_slack_l2

        n_du = 2 * self.Nc
        n_dz = 2 * Np
        A_qp = np.zeros((self.n_dec + n_du + 2 * n_dz, self.n_dec))
        A_qp[: self.n_dec, : self.n_dec] = np.eye(self.n_dec)
        r2 = self.n_dec
        A_qp[r2 : r2 + n_du, :n_du] = self.T_du
        r3 = r2 + n_du
        A_qp[r3 : r3 + n_dz, :n_du] = Gdz_du
        A_qp[r3 : r3 + n_dz, -1] = -1.0  # -1 cm per unit eps_cm
        r4 = r3 + n_dz
        A_qp[r4 : r4 + n_dz, :n_du] = -Gdz_du
        A_qp[r4 : r4 + n_dz, -1] = -1.0

        self.S_x = S_x
        self.S_u_uprev = S_u @ self.Phi_uprev
        self.S_w = S_w
        self.Su_du_T_Q = Su_du.T @ self.Q_bar
        self.T_du_T_Ru_Sprev = self.T_du.T @ self.Ru_bar @ self.S_prev

        self.G_x_dz = G_x_dz
        self.G_u_dz_uprev = G_u_dz @ self.Phi_uprev
        self.G_w_dz = G_w_dz

        P_csc = self._P_csc_template.copy()
        P_csc.data[:] = P_full[P_csc.indices, np.repeat(np.arange(self.n_dec), np.diff(P_csc.indptr))]

        A_csc = self._A_csc_template.copy()
        A_csc.data[:] = A_qp[A_csc.indices, np.repeat(np.arange(self.n_dec), np.diff(A_csc.indptr))]

        if self._solver is None:
            n_con = A_qp.shape[0]
            solver = osqp.OSQP()
            solver.setup(
                P=P_csc,
                q=np.zeros(self.n_dec),
                A=A_csc,
                l=-np.inf * np.ones(n_con),
                u=np.inf * np.ones(n_con),
                warm_start=True,
                verbose=False,
                eps_abs=1e-3,
                eps_rel=1e-3,
                max_iter=250,
                polish=False,
            )
            self._solver = solver
        else:
            self._solver.update(Px=P_csc.data, Ax=A_csc.data)

        self._cached_params = (ms, dcg, Iyy)

    def _filter_preview(
        self,
        w_raw: np.ndarray,
        var_f: np.ndarray,
        var_r: np.ndarray,
        road_sigma: float,
    ) -> np.ndarray:
        if not self.use_cov_preview:
            return w_raw.reshape(-1)

        sig_r2 = max(road_sigma ** 2, 1e-6)
        zf_m = w_raw[:, 0]
        zr_m = w_raw[:, 2]

        if np.max(var_f) <= 1e-10:
            self._zf_est[:] = zf_m
            self._zr_est[:] = zr_m
            return w_raw.reshape(-1)

        if not self._preview_initialized:
            self._zf_est[:] = zf_m
            self._Pf_est[:] = var_f
            self._zr_est[:] = zr_m
            self._Pr_est[:] = var_r
            self._preview_initialized = True

        # Adaptive process variance accommodates localized deterministic bumps via innovation gating
        zf_prior = np.empty_like(zf_m)
        Pf_prior = np.empty_like(var_f)
        zf_prior[:-1] = self._zf_est[1:]
        zf_prior[-1] = 0.75 * self._zf_est[-1]
        innov_f2 = np.maximum(0.0, (zf_m - zf_prior) ** 2 - var_f)
        q_proc_f = 0.04 * sig_r2 + 0.35 * innov_f2[:-1]
        Pf_prior[:-1] = self._Pf_est[1:] + q_proc_f
        Pf_prior[-1] = sig_r2 + 0.35 * innov_f2[-1]

        zr_prior = np.empty_like(zr_m)
        Pr_prior = np.empty_like(var_r)
        zr_prior[:-1] = self._zr_est[1:]
        zr_prior[-1] = 0.75 * self._zr_est[-1]
        innov_r2 = np.maximum(0.0, (zr_m - zr_prior) ** 2 - var_r)
        q_proc_r = 0.03 * sig_r2 + 0.35 * innov_r2[:-1]
        Pr_prior[:-1] = self._Pr_est[1:] + q_proc_r
        Pr_prior[-1] = sig_r2 + 0.35 * innov_r2[-1]

        Kf = Pf_prior / (Pf_prior + var_f + 1e-12)
        self._zf_est = zf_prior + Kf * (zf_m - zf_prior)
        self._Pf_est = (1.0 - Kf) * Pf_prior

        Kr = Pr_prior / (Pr_prior + var_r + 1e-12)
        self._zr_est = zr_prior + Kr * (zr_m - zr_prior)
        self._Pr_est = (1.0 - Kr) * Pr_prior

        eff_sig_r2 = np.maximum(sig_r2, 0.5 * (self._zf_est ** 2))
        eff_sig_rr2 = np.maximum(sig_r2, 0.5 * (self._zr_est ** 2))
        gamma_f = 1.0 / (1.0 + self._Pf_est / eff_sig_r2)
        gamma_r = 1.0 / (1.0 + self._Pr_est / eff_sig_rr2)

        zf_hat = gamma_f * self._zf_est
        zr_hat = gamma_r * self._zr_est
        dzf_hat = gamma_f * np.gradient(zf_hat, self.Ts)
        dzr_hat = gamma_r * np.gradient(zr_hat, self.Ts)
        return np.column_stack([zf_hat, dzf_hat, zr_hat, dzr_hat]).reshape(-1)

    def compute_control(
        self,
        x_meas: np.ndarray,
        imu_meas: tuple[float, float, float, float, float, float],
        w_raw: np.ndarray,
        var_f: np.ndarray,
        var_r: np.ndarray,
        road_sigma: float,
    ) -> tuple[np.ndarray, float, tuple[float, float, float]]:
        t0 = time.perf_counter()

        if self.use_mass_adapt:
            ddz_o_m, ddth_m, dzf_m, ddzf_m, dzr_m, ddzr_m = imu_meas
            ms_hat, dcg_hat, Iyy_hat = self.estimator.update(
                ddz_o_m, ddth_m, dzf_m, ddzf_m, dzr_m, ddzr_m, x_meas[8:10]
            )
            ms_c, dcg_c, Iyy_c = self._cached_params
            if (
                abs(ms_hat - ms_c) > 15.0
                or abs(dcg_hat - dcg_c) > 0.022
                or abs(Iyy_hat - Iyy_c) > 28.0
            ):
                self._rebuild_prediction_matrices(ms_hat, dcg_hat, Iyy_hat)
        else:
            ms_hat, dcg_hat, Iyy_hat = 750.0, 0.0, 1220.0

        if self.use_delay_comp:
            xi = np.concatenate([x_meas[:10], self.u_hist.reshape(-1)]) if self.buf_len > 0 else x_meas[:10]
        else:
            xi = x_meas[:8]

        W_vec = self._filter_preview(w_raw, var_f, var_r, road_sigma)

        y_free = self.S_x @ xi + self.S_u_uprev @ self.u_prev_kn + self.S_w @ W_vec
        dz_free_cm = self.G_x_dz @ xi + self.G_u_dz_uprev @ self.u_prev_kn + self.G_w_dz @ W_vec

        q_du = self.Su_du_T_Q @ y_free + self.T_du_T_Ru_Sprev @ self.u_prev_kn
        q_vec = np.append(q_du, self.rho_slack_l1)

        du_lim_kn = (self.params.du_max * self.Ts) / self.u_scale
        u_max_kn = self.params.u_max / self.u_scale
        z_max_cm = 100.0 * self.z_max_mpc
        n_du = 2 * self.Nc
        n_dz = 2 * self.Np

        l_b1 = np.append(-du_lim_kn * np.ones(n_du), 0.0)
        u_b1 = np.append(du_lim_kn * np.ones(n_du), 30.0)

        u_prev_rep = self.S_prev @ self.u_prev_kn
        l_b2 = -u_max_kn * np.ones(n_du) - u_prev_rep
        u_b2 = u_max_kn * np.ones(n_du) - u_prev_rep

        neg_inf_dz = -1e4 * np.ones(n_dz)
        l_qp = np.concatenate([l_b1, l_b2, neg_inf_dz, neg_inf_dz])
        u_qp = np.concatenate([u_b1, u_b2, z_max_cm - dz_free_cm, z_max_cm + dz_free_cm])

        self._solver.update(q=q_vec, l=l_qp, u=u_qp)
        self._solver.warm_start(x=self._warm_x)
        res = self._solver.solve()

        if res.x is not None and res.info.status_val in (1, 2, -2):
            z_opt = res.x
            du_0_kn = np.clip(z_opt[:2], -du_lim_kn, du_lim_kn)
            self._warm_x[:-3] = z_opt[2:-1]
            self._warm_x[-3:-1] = 0.0
            self._warm_x[-1] = max(0.0, z_opt[-1])
        else:
            du_0_kn = np.zeros(2)

        u_cmd_kn = np.clip(self.u_prev_kn + du_0_kn, -u_max_kn, u_max_kn)
        self.u_prev_kn = u_cmd_kn.copy()
        if self.use_delay_comp and self.buf_len > 0:
            if self.buf_len > 1:
                self.u_hist[:-1] = self.u_hist[1:]
            self.u_hist[-1] = u_cmd_kn

        u_cmd = u_cmd_kn * self.u_scale
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return u_cmd, dt_ms, (ms_hat, dcg_hat, Iyy_hat)

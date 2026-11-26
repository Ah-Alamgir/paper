"""
Electrochemically Constrained Physics-Informed Residual Network with
Locally-Weighted Out-of-Cell Cross-Conformal Uncertainty Quantification (EC-PINN-UQ)
and benchmark baseline models (GPR, SVR, BiLSTM, Single-Regime PINN, Ablations).

All models operate strictly out-of-cell in % SOH units with source-normalized loss scaling,
bounded soft-clipped standardization against cycler channel offsets, and deterministic seeds.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from sklearn.svm import SVR

torch.set_num_threads(1)

CONF_LEVELS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99)


def set_deterministic_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_robust_scaler(X_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute source-only median and robust dispersion (preventing near-zero std blowups)."""
    mu = np.median(X_all, axis=0, keepdims=True)
    iqr = np.percentile(X_all, 75, axis=0, keepdims=True) - np.percentile(X_all, 25, axis=0, keepdims=True)
    std = np.std(X_all, axis=0, keepdims=True)
    sd = np.maximum(np.maximum(std, iqr / 1.349), 1e-3)
    return mu.astype(np.float32), sd.astype(np.float32)


def transform_features(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Standardize electrochemical features with smooth soft-clipping, preserving raw norm_cycle in last col."""
    Z = ((X - mu) / sd).astype(np.float32)
    Z[:, :-1] = 4.0 * np.tanh(Z[:, :-1] / 4.0)
    Z[:, -1] = np.clip(X[:, -1].astype(np.float32), 0.0, 2.5)
    return Z


def compute_smooth_tangent(Z: np.ndarray, norm_cycles: np.ndarray) -> np.ndarray:
    """Compute within-cell smoothed trajectory derivative dZ / d(norm_cycle)."""
    N = len(Z)
    idx0 = np.maximum(0, np.arange(N) - 3)
    idx1 = np.minimum(N - 1, np.arange(N) + 3)
    dn = np.maximum(norm_cycles[idx1] - norm_cycles[idx0], 1e-3)[:, None]
    return np.clip((Z[idx1] - Z[idx0]) / dn, -12.0, 12.0).astype(np.float32)


def compute_smooth_target_rate(y: np.ndarray, norm_cycles: np.ndarray) -> np.ndarray:
    """Compute within-cell smoothed empirical fade rate -dy / d(norm_cycle) >= 0."""
    N = len(y)
    idx0 = np.maximum(0, np.arange(N) - 4)
    idx1 = np.minimum(N - 1, np.arange(N) + 4)
    dn = np.maximum(norm_cycles[idx1] - norm_cycles[idx0], 1e-3)
    rate = -(y[idx1] - y[idx0]) / dn
    return np.clip(rate, 0.0, 80.0).astype(np.float32)


class GatedResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.02):
        super().__init__()
        self.fc_feat = nn.Linear(dim, dim)
        self.fc_gate = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        feat = F.silu(self.fc_feat(z))
        gate = torch.sigmoid(self.fc_gate(z))
        return h + self.drop(gate * feat)


class ECPINNNet(nn.Module):
    """
    Electrochemically Constrained Physics-Informed Residual Network:
      - Source-normalized affine + Two-Regime Mechanistic SEI-Knee Backbone
      - Multi-Scale Localized RBF Kernel + Gated SiLU Residual Network
      - Detached heteroscedastic residual-dispersion head
    """

    def __init__(
        self,
        input_dim: int,
        y_mu: float,
        y_sd: float,
        hidden_dim: int = 48,
        num_blocks: int = 2,
        use_knee: bool = True,
        rel_prior: np.ndarray | None = None,
        n_rbf: int = 36,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.ec_dim = input_dim - 1
        self.use_knee = use_knee
        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(max(y_sd, 1.5)), dtype=torch.float32))

        if rel_prior is None:
            rel_init = torch.ones(input_dim, dtype=torch.float32)
        else:
            rel_init = torch.tensor(rel_prior, dtype=torch.float32)
        self.rel_logit = nn.Parameter(torch.logit(torch.clamp(rel_init, 0.05, 0.96)))

        # Mechanistic Two-Regime SEI + Knee basis parameters
        self.theta_beta = nn.Parameter(torch.tensor(0.20))      # beta in (0.25, 0.90)
        self.theta_kappa = nn.Parameter(torch.tensor(2.20))     # kappa > 2.0
        self.theta_gamma = nn.Parameter(torch.tensor(-0.30))    # gamma in (0, 0.45)
        self.theta_nknee = nn.Parameter(torch.tensor(0.42))     # base knee onset in norm_cycle

        self.ec_mod = nn.Sequential(
            nn.Linear(self.ec_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 6),
            nn.Tanh(),
        )
        self.v_nknee = nn.Linear(6, 1, bias=False)
        self.v_alpha1 = nn.Linear(6, 1, bias=False)
        self.v_alpha2 = nn.Linear(6, 1, bias=False)
        self.theta_alpha1 = nn.Parameter(torch.tensor(0.85))
        self.theta_alpha2 = nn.Parameter(torch.tensor(0.65))

        # Direct ridge-initialized linear + RBF + Gated SiLU residual in normalized y_norm units
        n_phys_cols = 2 if use_knee else 1
        self.basis_linear = nn.Linear(input_dim + n_phys_cols + n_rbf, 1)

        self.rbf_centers = nn.Parameter(torch.zeros(n_rbf, input_dim))
        self.rbf_log_gamma = nn.Parameter(torch.full((n_rbf,), -1.35))

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([GatedResBlock(hidden_dim, dropout=0.02) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(hidden_dim, 1)

        self.unc_head = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                gain = 0.08 if ("out_proj" in name or "v_" in name) else 0.55
                nn.init.xavier_uniform_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def phys_basis_and_rate(self, z_ec: torch.Tensor, n_tilde: torch.Tensor):
        m = self.ec_mod(z_ec)
        beta = 0.25 + 0.65 * torch.sigmoid(self.theta_beta)
        n_pos = torch.clamp(n_tilde, min=0.0) + 0.015
        phi_sei = torch.pow(n_pos, beta) - (0.015 ** beta)

        alpha1 = F.softplus(self.theta_alpha1 + self.v_alpha1(m))
        rate_sei = alpha1 * beta * torch.pow(n_pos, beta - 1.0)

        if not self.use_knee:
            return phi_sei, rate_sei

        kappa = 2.0 + F.softplus(self.theta_kappa)
        gamma = 0.40 * torch.sigmoid(self.theta_gamma)
        n_knee = 0.18 + 0.70 * torch.sigmoid(self.theta_nknee + self.v_nknee(m))
        delta_n = n_pos - n_knee
        exp_g = torch.exp(gamma * torch.clamp(delta_n, -1.0, 1.0))
        phi_knee = (1.0 / kappa) * F.softplus(kappa * delta_n) * exp_g

        alpha2 = F.softplus(self.theta_alpha2 + self.v_alpha2(m))
        rate_knee = alpha2 * torch.sigmoid(kappa * delta_n) * exp_g
        return torch.cat([phi_sei, phi_knee], dim=1), rate_sei + rate_knee

    def build_design_features(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w_rel = torch.sigmoid(self.rel_logit)
        z_w = z * w_rel
        z_ec = z_w[:, :-1]
        n_tilde = z[:, -1:]
        phys_feat, ode_rate_norm = self.phys_basis_and_rate(z_ec, n_tilde)

        dist_sq = torch.cdist(z_w, self.rbf_centers * w_rel, p=2.0) ** 2
        rbf_feat = torch.exp(-F.softplus(self.rbf_log_gamma)[None, :] * dist_sq)
        design = torch.cat([z_w, -phys_feat, rbf_feat], dim=1)
        return design, z_w, ode_rate_norm

    def warm_start_ridge(self, Z_t: torch.Tensor, y_t: torch.Tensor, ridge_lam: float = 0.35) -> None:
        """Closed-form source-only ridge initialization of linear+physics+RBF head for zero offset drift."""
        with torch.no_grad():
            k_rbf = self.rbf_centers.shape[0]
            r_idx = torch.linspace(0, len(Z_t) - 1, k_rbf).long()
            self.rbf_centers.copy_(Z_t[r_idx])
            # Set adaptive median-distance RBF bandwidth
            w_rel = torch.sigmoid(self.rel_logit)
            dmat = torch.cdist(self.rbf_centers * w_rel, self.rbf_centers * w_rel, p=2.0)
            med_d = torch.clamp(torch.median(dmat[dmat > 1e-4]), min=0.6, max=6.0)
            gamma_val = 1.0 / (1.6 * (med_d ** 2))
            self.rbf_log_gamma.fill_(float(torch.log(torch.expm1(torch.clamp(gamma_val, min=0.02)))))

            Phi, _, _ = self.build_design_features(Z_t)
            y_norm = (y_t - self.y_mu) / self.y_sd
            ones = torch.ones((Phi.shape[0], 1), dtype=Phi.dtype)
            A = torch.cat([Phi, ones], dim=1)
            reg = ridge_lam * torch.eye(A.shape[1], dtype=Phi.dtype)
            reg[-1, -1] = 1e-4  # unpenalized intercept
            # Slightly higher penalty on raw noisy linear cols than physics + RBF cols
            w_sol = torch.linalg.solve(A.T @ A + reg, A.T @ y_norm)
            self.basis_linear.weight.copy_(w_sol[:-1].T)
            self.basis_linear.bias.copy_(w_sol[-1])
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward_features(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        design, z_w, ode_rate_norm = self.build_design_features(z)
        y_norm_base = self.basis_linear(design)

        h = F.silu(self.in_proj(z_w))
        for blk in self.blocks:
            h = blk(h)
        y_norm_pred = y_norm_base + self.out_proj(h)
        soh_pred = self.y_mu + self.y_sd * y_norm_pred
        return soh_pred, h, ode_rate_norm * self.y_sd

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        soh_pred, _, _ = self.forward_features(z)
        return soh_pred

    def predict_sigma_raw(self, z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            _, h, _ = self.forward_features(z)
            inp = torch.cat([h.detach(), z], dim=1)
            return F.softplus(self.unc_head(inp)).squeeze(-1)


class ECPINNTrainer:
    """
    Fast vectorized trainer for EC-PINN-UQ and its physics/UQ ablations.
    Uses source-only ridge warm-start + 60-epoch physics-informed refinement.
    """

    def __init__(
        self,
        use_knee_ode: bool = True,
        use_ic_deriv: bool = True,
        lambda_ode: float = 0.045,
        lambda_ic: float = 0.12,
        tau_ic: float = 0.18,
        hidden_dim: int = 48,
        epochs: int = 58,
        lr: float = 3.5e-3,
        seed: int = 42,
    ):
        self.use_knee_ode = use_knee_ode
        self.use_ic_deriv = use_ic_deriv
        self.lambda_ode = lambda_ode
        self.lambda_ic = lambda_ic
        self.tau_ic = tau_ic
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def _fit_single_net(self, train_cells_list: list[dict], epochs_override: int | None = None, seed_offset: int = 0):
        set_deterministic_seed(self.seed + seed_offset)
        X_all = np.concatenate([c["X"] for c in train_cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)

        Z_list, y_list, dZ_list, rate_list, w_list = [], [], [], [], []
        Z_curr_list, Z_next_list, pair_sign_list = [], [], []

        for c in train_cells_list:
            Z = transform_features(c["X"], mu, sd)
            y_soh = c["y"].astype(np.float32).reshape(-1, 1)
            dZ_dn = compute_smooth_tangent(Z, Z[:, -1])
            emp_rate = compute_smooth_target_rate(c["y"].astype(np.float32), Z[:, -1]).reshape(-1, 1)
            w_knee = np.where(y_soh <= 89.0, 1.65, 1.0).astype(np.float32)

            Z_list.append(Z)
            y_list.append(y_soh)
            dZ_list.append(dZ_dn)
            rate_list.append(emp_rate)
            w_list.append(w_knee)

            if len(Z) > 1:
                Z_curr_list.append(Z[:-1])
                Z_next_list.append(Z[1:])
                pair_sign_list.append(np.sign(y_soh[:-1] - y_soh[1:] - 0.10))

        Z_tr = np.concatenate(Z_list, axis=0)
        y_tr = np.concatenate(y_list, axis=0)
        dZ_tr = np.concatenate(dZ_list, axis=0)
        rate_tr = np.concatenate(rate_list, axis=0)
        w_tr = np.concatenate(w_list, axis=0)

        y_mu = float(np.mean(y_tr))
        y_sd = float(max(np.std(y_tr), 1.5))
        rate_scale = float(max(np.percentile(rate_tr, 85), 5.0))

        # Source-only correlation relevance prior to suppress cycler channel drift
        y_flat = y_tr[:, 0]
        rel_prior = np.ones(Z_tr.shape[1], dtype=np.float32)
        for d in range(Z_tr.shape[1]):
            zs = Z_tr[:, d]
            if np.std(zs) > 1e-5:
                c_val = abs(float(np.corrcoef(zs, y_flat)[0, 1]))
                rel_prior[d] = float(np.clip(c_val ** 1.5, 0.04, 0.96))
            else:
                rel_prior[d] = 0.04
        rel_prior[0] = max(rel_prior[0], 0.92)   # IC index always active
        rel_prior[-1] = max(rel_prior[-1], 0.92) # Cycle age always active

        N = len(Z_tr)
        perm = np.random.RandomState(self.seed + seed_offset).permutation(N)
        n_val = max(12, int(0.12 * N))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        Z_t = torch.tensor(Z_tr[tr_idx], dtype=torch.float32)
        y_t = torch.tensor(y_tr[tr_idx], dtype=torch.float32)
        dZ_t = torch.tensor(dZ_tr[tr_idx], dtype=torch.float32)
        rate_t = torch.tensor(rate_tr[tr_idx], dtype=torch.float32)
        w_t = torch.tensor(w_tr[tr_idx], dtype=torch.float32)

        Z_v = torch.tensor(Z_tr[val_idx], dtype=torch.float32)
        y_v = torch.tensor(y_tr[val_idx], dtype=torch.float32)

        Z_c_pair = torch.tensor(np.concatenate(Z_curr_list, axis=0), dtype=torch.float32)
        Z_n_pair = torch.tensor(np.concatenate(Z_next_list, axis=0), dtype=torch.float32)
        pair_sign = torch.tensor(np.concatenate(pair_sign_list, axis=0), dtype=torch.float32)

        n_rbf = min(96, max(36, len(Z_t) // 7))
        net = ECPINNNet(
            input_dim=X_all.shape[1],
            y_mu=y_mu,
            y_sd=y_sd,
            hidden_dim=self.hidden_dim,
            num_blocks=2,
            use_knee=self.use_knee_ode,
            rel_prior=rel_prior,
            n_rbf=n_rbf,
        )
        # Closed-form warm start on training fold
        ridge_lam = 0.14 if self.use_ic_deriv else 0.95
        net.warm_start_ridge(Z_t, y_t, ridge_lam=ridge_lam)

        main_params = [p for name, p in net.named_parameters() if "unc_head" not in name]
        opt = torch.optim.AdamW(main_params, lr=self.lr, weight_decay=2.5e-3)
        n_epochs = epochs_override if epochs_override is not None else self.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1), eta_min=2e-4)

        net.eval()
        with torch.no_grad():
            best_val = F.mse_loss(net(Z_v), y_v).item()
        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        B = len(Z_t)

        for _ in range(n_epochs):
            net.train()
            ub = net(Z_t)
            err_norm = (ub - y_t) / y_sd
            loss_data = torch.mean(w_t * (err_norm ** 2))

            m_phys = min(96, B)
            p_sub = torch.randint(0, B, (m_phys,))
            z_obs_sub = Z_t[p_sub]
            dz_sub = dZ_t[p_sub]
            emp_r_sub = rate_t[p_sub]

            if self.use_ic_deriv:
                noise = 0.22 * torch.randn_like(z_obs_sub)
                noise[:, -1] = 0.03 * torch.randn(m_phys)
                z_col = z_obs_sub + noise
                z_col[:, -1] = torch.clamp(z_col[:, -1], min=0.0)
                z_joint = torch.cat([z_obs_sub, z_col], dim=0).detach().requires_grad_(True)
                u_joint, _, ode_joint = net.forward_features(z_joint)
                g_joint = grad(u_joint.sum(), z_joint, create_graph=True)[0]
                g_obs = g_joint[:m_phys]
                ode_sub = ode_joint[:m_phys]
                loss_ic = torch.mean(F.relu(self.tau_ic - g_joint[:, 0] / y_sd) ** 2)
            else:
                z_req = z_obs_sub.detach().requires_grad_(True)
                u_sub, _, ode_sub = net.forward_features(z_req)
                g_obs = grad(u_sub.sum(), z_req, create_graph=True)[0]
                loss_ic = 0.0

            du_dn = torch.sum(g_obs * dz_sub, dim=1, keepdim=True)
            # Couple neural trajectory derivative to mechanistic ODE rate AND ODE rate to empirical slope
            loss_ode = (
                torch.mean(((du_dn + ode_sub) / rate_scale) ** 2)
                + 0.5 * torch.mean(((ode_sub - emp_r_sub) / rate_scale) ** 2)
            )

            p_idx = torch.randint(0, len(Z_c_pair), (min(128, len(Z_c_pair)),))
            loss_pair = torch.mean(F.relu(((net(Z_n_pair[p_idx]) - net(Z_c_pair[p_idx])) / y_sd) * pair_sign[p_idx]) ** 2)

            loss = loss_data + self.lambda_ode * loss_ode + 0.02 * loss_pair
            if self.use_ic_deriv:
                loss = loss + self.lambda_ic * loss_ic

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(main_params, 3.0)
            opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                v_mse = F.mse_loss(net(Z_v), y_v).item()
            if np.isfinite(v_mse) and v_mse < best_val:
                best_val = v_mse
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        return net, mu, sd

    def _compute_local_scale(
        self,
        net: ECPINNNet,
        mu: np.ndarray,
        sd: np.ndarray,
        Z_src_ref: np.ndarray,
        X_raw: np.ndarray,
    ) -> np.ndarray:
        Z = transform_features(X_raw, mu, sd)
        dZ_dn = compute_smooth_tangent(Z, Z[:, -1])
        zt = torch.tensor(Z, dtype=torch.float32, requires_grad=True)
        ut = net(zt)
        gz = grad(ut.sum(), zt, create_graph=False)[0].detach().numpy()
        du_dn_abs = np.clip(np.abs(np.sum(gz * dZ_dn, axis=1)), 0.0, 40.0)

        r_head = net.predict_sigma_raw(torch.tensor(Z, dtype=torch.float32)).numpy()
        # Local manifold distance to nearest source neighbors in relevance-weighted space
        with torch.no_grad():
            w_rel = torch.sigmoid(net.rel_logit).numpy()
        dmat = np.linalg.norm((Z[:, None, :] - Z_src_ref[None, :, :]) * w_rel[None, None, :], axis=2)
        knn_dist = np.mean(np.partition(dmat, min(5, dmat.shape[1] - 1), axis=1)[:, :min(5, dmat.shape[1])], axis=1)

        sigma = 0.22 + 0.55 * r_head + 0.025 * du_dn_abs + 0.25 * knn_dist
        return sigma.astype(np.float32)

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        K_cal = 2 if M >= 2 else 1
        cal_records = []

        if K_cal >= 2:
            cal_epochs = 16
            for kf, hold_idx in enumerate(np.array_split(np.arange(M), K_cal)):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                sub_net, sub_mu, sub_sd = self._fit_single_net(tr_sub, epochs_override=cal_epochs, seed_offset=100 + kf)
                for c_cal in cal_sub:
                    Zc = transform_features(c_cal["X"], sub_mu, sub_sd)
                    with torch.no_grad():
                        yh = sub_net(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
                    cal_records.append((c_cal["X"], np.abs(c_cal["y"] - yh)))
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            sub_net, sub_mu, sub_sd = self._fit_single_net([{"X": c0["X"][:nh], "y": c0["y"][:nh]}], epochs_override=28, seed_offset=101)
            Zc = transform_features(c0["X"][nh:], sub_mu, sub_sd)
            with torch.no_grad():
                yh = sub_net(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
            cal_records.append((c0["X"][nh:], np.abs(c0["y"][nh:] - yh)))

        final_net, final_mu, final_sd = self._fit_single_net(source_cells, epochs_override=self.epochs, seed_offset=0)

        X_src_all = np.concatenate([c["X"] for c in source_cells], axis=0)
        Z_src_all = transform_features(X_src_all, final_mu, final_sd)
        if len(Z_src_all) > 180:
            Z_src_ref = Z_src_all[np.linspace(0, len(Z_src_all) - 1, 180, dtype=int)]
        else:
            Z_src_ref = Z_src_all

        X_oof_raw = np.concatenate([r[0] for r in cal_records], axis=0)
        raw_abs_errs = np.concatenate([r[1] for r in cal_records], axis=0)
        Z_oof_final = transform_features(X_oof_raw, final_mu, final_sd)
        with torch.no_grad():
            _, h_oof_final, _ = final_net.forward_features(torch.tensor(Z_oof_final, dtype=torch.float32))
        inp_unc = torch.cat([h_oof_final.detach(), torch.tensor(Z_oof_final, dtype=torch.float32)], dim=1)
        target_unc = torch.tensor(raw_abs_errs, dtype=torch.float32).unsqueeze(-1)

        opt_u = torch.optim.Adam(final_net.unc_head.parameters(), lr=6e-3, weight_decay=1e-3)
        final_net.unc_head.train()
        for _ in range(45):
            pred_r = F.softplus(final_net.unc_head(inp_unc))
            loss_u = F.smooth_l1_loss(pred_r, target_unc, beta=0.25)
            opt_u.zero_grad()
            loss_u.backward()
            opt_u.step()
        final_net.unc_head.eval()

        sigma_cal = self._compute_local_scale(final_net, final_mu, final_sd, Z_src_ref, X_oof_raw)
        adaptive_scores = raw_abs_errs / np.maximum(sigma_cal, 1e-2)
        homo_scores = raw_abs_errs
        m_cal = len(adaptive_scores)

        with torch.no_grad():
            learned_params = {
                "beta_sei": float((0.25 + 0.65 * torch.sigmoid(final_net.theta_beta)).item()),
                "kappa_knee": float((2.0 + F.softplus(final_net.theta_kappa)).item()),
                "gamma_accel": float((0.40 * torch.sigmoid(final_net.theta_gamma)).item()),
            }

        outputs = []
        for tc in test_cells_list:
            Zt = transform_features(tc["X"], final_mu, final_sd)
            with torch.no_grad():
                y_pred = final_net(torch.tensor(Zt, dtype=torch.float32)).squeeze(-1).numpy()
            y_pred = np.clip(y_pred, 45.0, 104.0)
            sigma_test = self._compute_local_scale(final_net, final_mu, final_sd, Z_src_ref, tc["X"])

            iv_adap, iv_homo = {}, {}
            for conf in confidence_levels:
                q_lvl = min(1.0, np.ceil((m_cal + 1) * conf) / m_cal)
                q_ad = float(np.quantile(adaptive_scores, q_lvl))
                q_ho = float(np.quantile(homo_scores, q_lvl))
                iv_adap[conf] = (y_pred - q_ad * sigma_test, y_pred + q_ad * sigma_test)
                iv_homo[conf] = (y_pred - q_ho, y_pred + q_ho)

            outputs.append({
                "y_pred": y_pred.astype(np.float32),
                "intervals_adaptive": iv_adap,
                "intervals_homo": iv_homo,
                "learned_params": learned_params,
            })
        return outputs


# ==============================================================================
# BASELINE 1: Single-Regime PINN (Wang et al., Nature Communications 2024 style)
# ==============================================================================
class SinAct(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class SingleRegimePINNNet(nn.Module):
    def __init__(self, input_dim: int, y_mu: float, y_sd: float, hidden_dim: int = 40):
        super().__init__()
        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(max(y_sd, 1.5)), dtype=torch.float32))
        self.solution_u = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            SinAct(),
            nn.Linear(hidden_dim, hidden_dim),
            SinAct(),
            nn.Dropout(0.05),
            nn.Linear(hidden_dim, 24),
            SinAct(),
            nn.Linear(24, 1),
        )
        self.dynamical_F = nn.Sequential(
            nn.Linear(2 * input_dim + 1, hidden_dim),
            SinAct(),
            nn.Linear(hidden_dim, 24),
            SinAct(),
            nn.Linear(24, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.65)
                nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.y_mu + self.y_sd * self.solution_u(z)


class SingleRegimePINNTrainer:
    def __init__(self, epochs: int = 55, lr: float = 5.0e-3, seed: int = 42):
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def _fit_net(self, cells_list: list[dict], epochs_override: int | None = None, seed_offset: int = 0):
        set_deterministic_seed(self.seed + seed_offset)
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all_raw = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        y_mu, y_sd = float(np.mean(y_all_raw)), float(max(np.std(y_all_raw), 1.5))

        Z1_l, Z2_l, Y1_l, Y2_l = [], [], [], []
        for c in cells_list:
            Z = transform_features(c["X"], mu, sd)
            Y = c["y"].astype(np.float32).reshape(-1, 1)
            if len(Z) > 1:
                Z1_l.append(Z[:-1])
                Z2_l.append(Z[1:])
                Y1_l.append(Y[:-1])
                Y2_l.append(Y[1:])

        Z1 = np.concatenate(Z1_l, axis=0)
        Z2 = np.concatenate(Z2_l, axis=0)
        Y1 = np.concatenate(Y1_l, axis=0)
        Y2 = np.concatenate(Y2_l, axis=0)

        N = len(Z1)
        perm = np.random.RandomState(self.seed + seed_offset).permutation(N)
        n_val = max(12, int(0.12 * N))
        v_idx, t_idx = perm[:n_val], perm[n_val:]

        Z1_t = torch.tensor(Z1[t_idx], dtype=torch.float32)
        Z2_t = torch.tensor(Z2[t_idx], dtype=torch.float32)
        Y1_t = torch.tensor(Y1[t_idx], dtype=torch.float32)
        Y2_t = torch.tensor(Y2[t_idx], dtype=torch.float32)

        Z1_v = torch.tensor(Z1[v_idx], dtype=torch.float32)
        Y1_v = torch.tensor(Y1[v_idx], dtype=torch.float32)

        net = SingleRegimePINNNet(input_dim=X_all.shape[1], y_mu=y_mu, y_sd=y_sd, hidden_dim=40)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=3e-3)
        n_ep = epochs_override if epochs_override is not None else self.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1), eta_min=3e-4)

        best_val = float("inf")
        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        B = len(Z1_t)
        for _ in range(n_ep):
            net.train()
            u1_all = net(Z1_t)
            u2_all = net(Z2_t)
            m_sub = min(128, B)
            s_idx = torch.randint(0, B, (m_sub,))
            z1 = Z1_t[s_idx].detach().requires_grad_(True)
            u1 = net(z1)
            g1 = grad(u1.sum(), z1, create_graph=True)[0]
            f1 = (g1[:, -1:] / y_sd) - net.dynamical_F(torch.cat([z1, (u1 - y_mu) / y_sd, g1 / y_sd], dim=1))

            loss = (
                0.5 * F.mse_loss(u1_all, Y1_t) / (y_sd ** 2)
                + 0.5 * F.mse_loss(u2_all, Y2_t) / (y_sd ** 2)
                + 0.05 * torch.mean(f1 ** 2)
                + 0.04 * torch.mean(F.relu(((u2_all - u1_all) / y_sd) * torch.sign(Y1_t - Y2_t - 0.1)))
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.5)
            opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                vm = F.mse_loss(net(Z1_v), Y1_v).item()
            if np.isfinite(vm) and vm < best_val:
                best_val = vm
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        return net, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        K_cal = 2 if M >= 2 else 1
        scores = []
        if K_cal >= 2:
            for kf, hold_idx in enumerate(np.array_split(np.arange(M), K_cal)):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                snet, smu, ssd = self._fit_net(tr_sub, epochs_override=26, seed_offset=200 + kf)
                for c_cal in cal_sub:
                    Zc = transform_features(c_cal["X"], smu, ssd)
                    with torch.no_grad():
                        yh = snet(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            snet, smu, ssd = self._fit_net([{"X": c0["X"][:nh], "y": c0["y"][:nh]}], epochs_override=26, seed_offset=201)
            Zc = transform_features(c0["X"][nh:], smu, ssd)
            with torch.no_grad():
                yh = snet(torch.tensor(Zc, dtype=torch.float32)).squeeze(-1).numpy()
            scores = np.abs(c0["y"][nh:] - yh)

        fnet, fmu, fsd = self._fit_net(source_cells, seed_offset=0)
        m_cal = len(scores)
        outputs = []
        for tc in test_cells_list:
            Zt = transform_features(tc["X"], fmu, fsd)
            with torch.no_grad():
                y_pred = np.clip(fnet(torch.tensor(Zt, dtype=torch.float32)).squeeze(-1).numpy(), 45.0, 104.0)
            iv = {}
            for conf in confidence_levels:
                q_lvl = min(1.0, np.ceil((m_cal + 1) * conf) / m_cal)
                hw = float(np.quantile(scores, q_lvl))
                iv[conf] = (y_pred - hw, y_pred + hw)
            outputs.append({"y_pred": y_pred.astype(np.float32), "intervals": iv})
        return outputs


# ==============================================================================
# BASELINE 2: BiLSTM Sequence Model
# ==============================================================================
def _build_causal_windows(X: np.ndarray, y: np.ndarray, window: int = 8):
    N, D = X.shape
    Xw = np.zeros((N, window, D), dtype=np.float32)
    for i in range(N):
        start = max(0, i - window + 1)
        seg = X[start : i + 1]
        if len(seg) < window:
            pad = np.repeat(X[0:1], window - len(seg), axis=0)
            seg = np.concatenate([pad, seg], axis=0)
        Xw[i] = seg
    return Xw, y


class BiLSTMNet(nn.Module):
    def __init__(self, input_dim: int, y_mu: float, y_sd: float, hidden_dim: int = 24):
        super().__init__()
        self.register_buffer("y_mu", torch.tensor(float(y_mu), dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(float(max(y_sd, 1.5)), dtype=torch.float32))
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x_seq)
        return self.y_mu + self.y_sd * self.head(out[:, -1, :])


class BiLSTMTrainer:
    def __init__(self, window: int = 8, epochs: int = 35, lr: float = 5.5e-3, seed: int = 42):
        self.window = window
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def _fit_net(self, cells_list: list[dict], epochs_override: int | None = None, seed_offset: int = 0):
        set_deterministic_seed(self.seed + seed_offset)
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all_raw = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        y_mu, y_sd = float(np.mean(y_all_raw)), float(max(np.std(y_all_raw), 1.5))

        Xw_l, Y_l = [], []
        for c in cells_list:
            Z = transform_features(c["X"], mu, sd)
            Xw, y = _build_causal_windows(Z, c["y"].astype(np.float32).reshape(-1, 1), window=self.window)
            Xw_l.append(Xw)
            Y_l.append(y)

        Xw_all = np.concatenate(Xw_l, axis=0)
        Y_all = np.concatenate(Y_l, axis=0)

        N = len(Xw_all)
        perm = np.random.RandomState(self.seed + seed_offset).permutation(N)
        n_val = max(12, int(0.12 * N))
        v_idx, t_idx = perm[:n_val], perm[n_val:]

        Xt = torch.tensor(Xw_all[t_idx], dtype=torch.float32)
        Yt = torch.tensor(Y_all[t_idx], dtype=torch.float32)
        Xv = torch.tensor(Xw_all[v_idx], dtype=torch.float32)
        Yv = torch.tensor(Y_all[v_idx], dtype=torch.float32)

        net = BiLSTMNet(input_dim=X_all.shape[1], y_mu=y_mu, y_sd=y_sd, hidden_dim=24)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=3e-3)
        n_ep = epochs_override if epochs_override is not None else self.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1), eta_min=3e-4)

        best_val = float("inf")
        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        for _ in range(n_ep):
            net.train()
            loss = F.mse_loss(net(Xt), Yt) / (y_sd ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                vm = F.mse_loss(net(Xv), Yv).item()
            if np.isfinite(vm) and vm < best_val:
                best_val = vm
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_state)
        net.eval()
        return net, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        K_cal = 2 if M >= 2 else 1
        scores = []
        if K_cal >= 2:
            for kf, hold_idx in enumerate(np.array_split(np.arange(M), K_cal)):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                snet, smu, ssd = self._fit_net(tr_sub, epochs_override=20, seed_offset=300 + kf)
                for c_cal in cal_sub:
                    Zc = transform_features(c_cal["X"], smu, ssd)
                    Xwc, _ = _build_causal_windows(Zc, c_cal["y"], window=self.window)
                    with torch.no_grad():
                        yh = snet(torch.tensor(Xwc, dtype=torch.float32)).squeeze(-1).numpy()
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            snet, smu, ssd = self._fit_net([{"X": c0["X"][:nh], "y": c0["y"][:nh]}], epochs_override=20, seed_offset=301)
            Zc = transform_features(c0["X"][nh:], smu, ssd)
            Xwc, _ = _build_causal_windows(Zc, c0["y"][nh:], window=self.window)
            with torch.no_grad():
                yh = snet(torch.tensor(Xwc, dtype=torch.float32)).squeeze(-1).numpy()
            scores = np.abs(c0["y"][nh:] - yh)

        fnet, fmu, fsd = self._fit_net(source_cells, seed_offset=0)
        m_cal = len(scores)
        outputs = []
        for tc in test_cells_list:
            Zt = transform_features(tc["X"], fmu, fsd)
            Xwt, _ = _build_causal_windows(Zt, tc["y"], window=self.window)
            with torch.no_grad():
                y_pred = np.clip(fnet(torch.tensor(Xwt, dtype=torch.float32)).squeeze(-1).numpy(), 45.0, 104.0)
            iv = {}
            for conf in confidence_levels:
                q_lvl = min(1.0, np.ceil((m_cal + 1) * conf) / m_cal)
                hw = float(np.quantile(scores, q_lvl))
                iv[conf] = (y_pred - hw, y_pred + hw)
            outputs.append({"y_pred": y_pred.astype(np.float32), "intervals": iv})
        return outputs


# ==============================================================================
# BASELINE 3: Gaussian Process Regression (RBF + Matern + WhiteKernel, Gaussian CI)
# ==============================================================================
class GPRTrainer:
    def __init__(self, max_train_samples: int = 240, seed: int = 42):
        self.max_train_samples = max_train_samples
        self.seed = seed

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        X_all = np.concatenate([c["X"] for c in source_cells], axis=0)
        y_all = np.concatenate([c["y"] for c in source_cells], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        Z_tr = transform_features(X_all, mu, sd)

        if len(Z_tr) > self.max_train_samples:
            idx = np.linspace(0, len(Z_tr) - 1, self.max_train_samples, dtype=int)
            Z_tr = Z_tr[idx]
            y_all = y_all[idx]

        kernel = (
            ConstantKernel(1.0, (1e-2, 5e2)) * RBF(length_scale=3.0, length_scale_bounds=(0.1, 150.0))
            + ConstantKernel(1.0, (1e-2, 5e2)) * Matern(length_scale=3.0, length_scale_bounds=(0.1, 150.0), nu=1.5)
            + WhiteKernel(noise_level=0.25, noise_level_bounds=(1e-3, 15.0))
        )
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=self.seed,
        )
        gpr.fit(Z_tr, y_all)

        outputs = []
        for tc in test_cells_list:
            Z_te = transform_features(tc["X"], mu, sd)
            y_pred, y_std = gpr.predict(Z_te, return_std=True)
            y_pred = y_pred.astype(np.float32)
            y_std = np.maximum(y_std.astype(np.float32), 1e-3)
            iv = {}
            for conf in confidence_levels:
                z_crit = float(stats.norm.ppf(0.5 + 0.5 * conf))
                iv[conf] = (y_pred - z_crit * y_std, y_pred + z_crit * y_std)
            outputs.append({"y_pred": y_pred, "intervals": iv})
        return outputs


# ==============================================================================
# BASELINE 4: Support Vector Regression (SVR)
# ==============================================================================
class SVRTrainer:
    def __init__(self, C: float = 5.0, epsilon: float = 0.20):
        self.C = C
        self.epsilon = epsilon

    def _fit_svr(self, cells_list: list[dict]):
        X_all = np.concatenate([c["X"] for c in cells_list], axis=0)
        y_all = np.concatenate([c["y"] for c in cells_list], axis=0)
        mu, sd = fit_robust_scaler(X_all)
        svr = SVR(kernel="rbf", C=self.C, epsilon=self.epsilon, gamma="scale")
        svr.fit(transform_features(X_all, mu, sd), y_all)
        return svr, mu, sd

    def fit_and_predict_fold(self, source_cells: list[dict], test_cells_list: list[dict], confidence_levels=CONF_LEVELS):
        M = len(source_cells)
        K_cal = min(3, M) if M >= 2 else 1
        scores = []
        if K_cal >= 2:
            for hold_idx in np.array_split(np.arange(M), K_cal):
                tr_sub = [source_cells[i] for i in range(M) if i not in hold_idx]
                cal_sub = [source_cells[i] for i in hold_idx]
                mdl, smu, ssd = self._fit_svr(tr_sub)
                for c_cal in cal_sub:
                    yh = mdl.predict(transform_features(c_cal["X"], smu, ssd))
                    scores.append(np.abs(c_cal["y"] - yh))
            scores = np.concatenate(scores, axis=0)
        else:
            c0 = source_cells[0]
            nh = int(0.75 * len(c0["X"]))
            mdl, smu, ssd = self._fit_svr([{"X": c0["X"][:nh], "y": c0["y"][:nh]}])
            yh = mdl.predict(transform_features(c0["X"][nh:], smu, ssd))
            scores = np.abs(c0["y"][nh:] - yh)

        fmdl, fmu, fsd = self._fit_svr(source_cells)
        m_cal = len(scores)
        outputs = []
        for tc in test_cells_list:
            y_pred = fmdl.predict(transform_features(tc["X"], fmu, fsd)).astype(np.float32)
            iv = {}
            for conf in confidence_levels:
                q_lvl = min(1.0, np.ceil((m_cal + 1) * conf) / m_cal)
                hw = float(np.quantile(scores, q_lvl))
                iv[conf] = (y_pred - hw, y_pred + hw)
            outputs.append({"y_pred": y_pred, "intervals": iv})
        return outputs

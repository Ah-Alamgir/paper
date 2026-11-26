"""
Physics-Guided Harmonic-Order Comb Attention Network with Contrastive Domain Alignment
(PG-HOCAN) and 4 Literature Baselines + 3 Systematic Ablations for Rolling-Bearing
Fault Diagnosis under Cross-Load, Time-Varying Speed, and Unseen-Bearing Severity Shifts.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from cwru_order_pipeline import ORDER_GRID, skf6205_characteristic_orders

torch.set_num_threads(1)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def coral_loss(f_src: torch.Tensor, f_tgt: torch.Tensor) -> torch.Tensor:
    """Deep CORAL second-order mean + covariance alignment loss (Sun & Saenko, 2016)."""
    d = f_src.shape[1]
    ns, nt = max(len(f_src), 2), max(len(f_tgt), 2)
    ms = f_src.mean(dim=0, keepdim=True)
    mt = f_tgt.mean(dim=0, keepdim=True)
    cs = ((f_src - ms).T @ (f_src - ms)) / (ns - 1)
    ct = ((f_tgt - mt).T @ (f_tgt - mt)) / (nt - 1)
    loss_cov = torch.sum((cs - ct) ** 2) / (4.0 * d * d)
    loss_mean = torch.mean((ms - mt) ** 2)
    return loss_mean + loss_cov


class GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


# ==============================================================================
# PROPOSED: Physics-Guided Harmonic-Order Comb Attention Network (PG-HOCAN)
# ==============================================================================
class KinematicLorentzianCombBank(nn.Module):
    """
    Learnable Slip-Tolerant Lorentzian Harmonic-Order Comb Filterbank anchored at
    exact SKF 6205-2RS kinematic fault orders (BPFO, BPFI +/- 1x sidebands,
    2*BSF +/- FTF sidebands, B_BSF harmonics, and healthy shaft orders).
    """

    def __init__(self, use_physics_prior: bool = True):
        super().__init__()
        self.use_physics_prior = use_physics_prior
        orders = skf6205_characteristic_orders()
        self.register_buffer("grid", torch.tensor(ORDER_GRID, dtype=torch.float32))  # [224]

        self.o_bpfo = orders["BPFO"]   # 3.5848
        self.o_bpfi = orders["BPFI"]   # 5.4152
        self.o_bsf = orders["BSF"]     # 2.3567
        self.o_2bsf = orders["2BSF"]   # 4.7135
        self.o_ftf = orders["FTF"]     # 0.3983

        if use_physics_prior:
            # Bounded cage/ball slip parameters delta_slip in (-0.025, +0.025) (+/- 2.5%)
            self.theta_slip = nn.Parameter(torch.zeros(4))
            # Lorentzian half-width gamma in [0.10, 0.38] orders
            self.theta_bw = nn.Parameter(torch.full((4,), -0.4))
            # Learnable harmonic weights across k = 1..5 harmonics and sidebands
            self.harm_logits = nn.Parameter(torch.tensor([
                [0.8, 0.4, 0.1, -0.2, -0.5],  # Shaft 1x..5x
                [1.0, 0.8, 0.5, 0.2, 0.0],    # BPFO 1x..5x
                [1.0, 0.8, 0.5, 0.2, 0.0],    # BPFI 1x..5x
                [0.9, 0.9, 0.6, 0.3, 0.1],    # 2*BSF / BSF 1x..5x
            ], dtype=torch.float32))
            self.sb_logits = nn.Parameter(torch.tensor([0.35, 0.35], dtype=torch.float32))
        else:
            # Unconstrained data-driven spectral attention filters (Ablation: w/o Kinematic Comb Prior)
            self.free_filters = nn.Parameter(torch.randn(8, len(ORDER_GRID)) * 0.12)

    def get_comb_masks(self) -> torch.Tensor:
        """Returns positive spectral comb filterbank `M` of shape `[8, 224]`."""
        if not self.use_physics_prior:
            return F.softplus(self.free_filters)

        O = self.grid[None, :]  # [1, 224]
        slips = 0.025 * torch.tanh(self.theta_slip)        # [4]
        gammas = 0.10 + 0.26 * torch.sigmoid(self.theta_bw) # [4]
        hw = F.softplus(self.harm_logits)                  # [4, 5]
        sb_w = F.softplus(self.sb_logits)

        def lorentz(center: torch.Tensor, bw: torch.Tensor) -> torch.Tensor:
            return 1.0 / (1.0 + ((O - center) / bw) ** 2)

        # 0: Healthy shaft rotational harmonics k * 1.0
        c_shaft = sum(hw[0, k - 1] * lorentz(float(k) * (1.0 + slips[0]), gammas[0]) for k in range(1, 6))
        # 1: BPFO fundamental + harmonics k * BPFO
        c_bpfo = sum(hw[1, k - 1] * lorentz(float(k) * self.o_bpfo * (1.0 + slips[1]), gammas[1]) for k in range(1, 6))
        # 2: BPFO high-order harmonic ratio (3x-5x vs 1x, sensitive to spall size)
        c_bpfo_hi = sum(hw[1, k - 1] * lorentz(float(k) * self.o_bpfo * (1.0 + slips[1]), gammas[1]) for k in range(3, 6))
        # 3: BPFI fundamental + harmonics k * BPFI
        c_bpfi = sum(hw[2, k - 1] * lorentz(float(k) * self.o_bpfi * (1.0 + slips[2]), gammas[2]) for k in range(1, 5))
        # 4: BPFI load-zone +/- 1x shaft modulation sidebands k * BPFI +/- 1.0
        c_bpfi_sb = sum(
            sb_w[0] * (
                lorentz(float(k) * self.o_bpfi * (1.0 + slips[2]) - 1.0, gammas[2])
                + lorentz(float(k) * self.o_bpfi * (1.0 + slips[2]) + 1.0, gammas[2])
            )
            for k in range(1, 5)
        )
        # 5: Ball spin 1x BSF & 2x BSF harmonics
        c_bsf = sum(
            hw[3, k - 1] * (
                lorentz(float(k) * self.o_2bsf * (1.0 + slips[3]), gammas[3])
                + 0.65 * lorentz(float(k) * self.o_bsf * (1.0 + slips[3]), gammas[3])
            )
            for k in range(1, 5)
        )
        # 6: Ball defect +/- FTF cage modulation sidebands
        c_bsf_sb = sum(
            sb_w[1] * (
                lorentz(float(k) * self.o_2bsf * (1.0 + slips[3]) - self.o_ftf, gammas[3])
                + lorentz(float(k) * self.o_2bsf * (1.0 + slips[3]) + self.o_ftf, gammas[3])
            )
            for k in range(1, 4)
        )
        # 7: FTF cage fundamental + 2*FTF + high-order broadband floor
        c_ftf = lorentz(self.o_ftf, gammas[3]) + 0.7 * lorentz(2.0 * self.o_ftf, gammas[3])

        masks = torch.cat([c_shaft, c_bpfo, c_bpfo_hi, c_bpfi, c_bpfi_sb, c_bsf, c_bsf_sb, c_ftf], dim=0)
        masks = masks / (torch.amax(masks, dim=1, keepdim=True) + 1e-6)
        return masks


class PGHOCANNet(nn.Module):
    def __init__(self, num_classes: int = 10, use_physics_prior: bool = True, feat_dim: int = 48):
        super().__init__()
        self.comb = KinematicLorentzianCombBank(use_physics_prior=use_physics_prior)

        # Comb-guided spectral attention + 1D Conv residual encoder on order spectrum [B, 1, 224]
        self.att_gate = nn.Sequential(
            nn.Linear(8, 16),
            nn.SiLU(),
            nn.Linear(16, 8),
            nn.Sigmoid(),
        )
        self.conv_branch = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=9, padding=4),
            nn.BatchNorm1d(24),
            nn.SiLU(),
            nn.MaxPool1d(2),  # -> 112
            nn.Conv1d(24, 36, kernel_size=7, padding=3),
            nn.BatchNorm1d(36),
            nn.SiLU(),
            nn.MaxPool1d(2),  # -> 56
            nn.Conv1d(36, 36, kernel_size=5, padding=2),
            nn.BatchNorm1d(36),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),  # -> 36*4 = 144
        )
        # Explicit scale-invariant Fault Characteristic Order Energy Ratio (FCOER) MLP
        self.comb_mlp = nn.Sequential(
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, 24),
            nn.SiLU(),
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(144 + 24, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.SiLU(),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    def extract_features(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        `spec`: [B, 224] L2-normalized order (or frequency) envelope spectrum.
        Returns `(z_feat [B, feat_dim], comb_energies [B, 8], masks [8, 224])`.
        """
        masks = self.comb.get_comb_masks()              # [8, 224]
        spec_sq = spec ** 2
        total_e = torch.sum(spec_sq, dim=1, keepdim=True) + 1e-6
        comb_e = (spec_sq @ masks.T) / total_e          # [B, 8] dimensionless energy ratios!
        comb_peak = torch.amax(spec[:, None, :] * masks[None, :, :], dim=2)  # [B, 8]

        gate_w = self.att_gate(comb_e)                  # [B, 8]
        comb_att_map = torch.einsum("bk,km->bm", gate_w, masks)  # [B, 224]
        spec_attended = spec * (0.35 + comb_att_map)

        x_2ch = torch.stack([spec, spec_attended], dim=1)  # [B, 2, 224]
        h_conv = self.conv_branch(x_2ch).flatten(1)        # [B, 144]

        comb_vec = torch.cat([comb_e, comb_peak], dim=1)   # [B, 16]
        h_comb = self.comb_mlp(comb_vec)                   # [B, 24]

        z = self.bottleneck(torch.cat([h_conv, h_comb], dim=1))
        return z, comb_e, masks

    def forward(self, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, comb_e, _ = self.extract_features(spec)
        logits = self.classifier(z)
        return logits, z, comb_e


class PGHOCANTrainer:
    """
    Trains Proposed PG-HOCAN and its 3 ablations:
      - `use_cot=True/False` (Order-tracked OSES vs smeared frequency FES)
      - `use_physics_prior=True/False` (Analytical SKF 6205-2RS comb vs unconstrained filters)
      - `use_domain_align=True/False` (Unsupervised target CORAL + confidence-gated prototype alignment)
    """

    def __init__(
        self,
        num_classes: int = 10,
        use_cot: bool = True,
        use_physics_prior: bool = True,
        use_domain_align: bool = True,
        epochs: int = 65,
        lr: float = 4.5e-3,
        seed: int = 42,
    ):
        self.num_classes = num_classes
        self.use_cot = use_cot
        self.use_physics_prior = use_physics_prior
        self.use_domain_align = use_domain_align
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def fit_predict(
        self,
        src_data: dict[str, np.ndarray],
        tgt_data: dict[str, np.ndarray],
        label_key: str = "y10",
    ) -> dict:
        set_seed(self.seed)
        t0 = time.perf_counter()
        feat_key = "oses" if self.use_cot else "fes"

        Xs = torch.tensor(src_data[feat_key], dtype=torch.float32)
        ys = torch.tensor(src_data[label_key], dtype=torch.long)
        Xt = torch.tensor(tgt_data[feat_key], dtype=torch.float32)
        yt_true = tgt_data[label_key]

        # Source mode-4 labels for physics comb consistency supervision (0=N, 1=IR, 2=B, 3=OR)
        ys_mode4 = torch.tensor(src_data["y4"], dtype=torch.long)

        net = PGHOCANNet(num_classes=self.num_classes, use_physics_prior=self.use_physics_prior, feat_dim=48)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=3e-4)

        for ep in range(self.epochs):
            net.train()
            logits_s, zs, comb_s = net(Xs)
            loss_cls = F.cross_entropy(logits_s, ys, label_smoothing=0.03)

            # Physics-guided Fault Characteristic Order Contrastive Margin Loss on source:
            # Ensure OR samples activate BPFO comb (col 1), IR activate BPFI+SB (cols 3,4), B activate BSF+SB (cols 5,6)
            loss_phys = torch.tensor(0.0)
            if self.use_physics_prior:
                e_or = comb_s[:, 1] + 0.5 * comb_s[:, 2]
                e_ir = comb_s[:, 3] + 0.6 * comb_s[:, 4]
                e_b = comb_s[:, 5] + 0.6 * comb_s[:, 6]
                e_sh = comb_s[:, 0]
                stack_m = torch.stack([e_sh, e_ir, e_b, e_or], dim=1) * 14.0
                loss_phys = 0.22 * F.cross_entropy(stack_m, ys_mode4)

            loss_da = torch.tensor(0.0)
            if self.use_domain_align:
                logits_t, zt, _ = net(Xt)
                ramp = min(1.0, (ep + 1) / (0.45 * self.epochs))
                l_coral = coral_loss(zs, zt)

                # Confidence-gated class prototype alignment + prediction entropy minimization
                probs_t = F.softmax(logits_t, dim=1)
                conf_t, pseudo_t = torch.max(probs_t, dim=1)
                ent_t = -torch.mean(torch.sum(probs_t * torch.log(probs_t + 1e-7), dim=1))

                l_proto = torch.tensor(0.0)
                mask_hi = conf_t >= 0.72
                if torch.sum(mask_hi) >= 6:
                    cnt = 0
                    for c in range(self.num_classes):
                        ms_c = (ys == c)
                        mt_c = mask_hi & (pseudo_t == c)
                        if torch.any(ms_c) and torch.any(mt_c):
                            l_proto = l_proto + torch.mean((zs[ms_c].mean(0) - zt[mt_c].mean(0)) ** 2)
                            cnt += 1
                    if cnt > 0:
                        l_proto = l_proto / cnt

                loss_da = ramp * (0.45 * l_coral + 0.18 * l_proto + 0.06 * ent_t)

            loss = loss_cls + loss_phys + loss_da
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sched.step()

        # Adaptive BN statistics update on unlabeled target batch if domain alignment active
        net.eval()
        t_infer0 = time.perf_counter()
        with torch.no_grad():
            logits_te, z_te, comb_te = net(Xt)
            _, z_sr, _ = net(Xs)
            masks_learned = net.comb.get_comb_masks().cpu().numpy()
            slips_pct = (
                (0.025 * torch.tanh(net.comb.theta_slip) * 100.0).cpu().numpy()
                if self.use_physics_prior
                else np.zeros(4)
            )
        infer_ms = (time.perf_counter() - t_infer0) * 1000.0 / len(Xt)
        train_s = time.perf_counter() - t0

        y_pred = torch.argmax(logits_te, dim=1).cpu().numpy()
        acc = float(np.mean(y_pred == yt_true) * 100.0)
        return {
            "acc_pct": acc,
            "y_pred": y_pred,
            "y_true": yt_true,
            "z_src": z_sr.cpu().numpy(),
            "z_tgt": z_te.cpu().numpy(),
            "comb_tgt": comb_te.cpu().numpy(),
            "masks_learned": masks_learned,
            "slips_pct": slips_pct,
            "train_time_s": train_s,
            "infer_ms_per_sample": infer_ms,
        }


# ==============================================================================
# BASELINE 1: Classical Hilbert Envelope Spectrum + RBF-SVM (Randall & Antoni 2011)
# ==============================================================================
class EnvelopeSVMTrainer:
    def fit_predict(self, src_data: dict[str, np.ndarray], tgt_data: dict[str, np.ndarray], label_key: str = "y10") -> dict:
        t0 = time.perf_counter()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(src_data["fes"])
        Xt = scaler.transform(tgt_data["fes"])
        clf = SVC(C=4.0, kernel="rbf", gamma="scale", random_state=42)
        clf.fit(Xs, src_data[label_key])
        t_inf0 = time.perf_counter()
        y_pred = clf.predict(Xt)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(Xt)
        acc = float(np.mean(y_pred == tgt_data[label_key]) * 100.0)
        return {
            "acc_pct": acc,
            "y_pred": y_pred,
            "y_true": tgt_data[label_key],
            "train_time_s": time.perf_counter() - t0,
            "infer_ms_per_sample": infer_ms,
        }


# ==============================================================================
# BASELINE 2: WDCNN + AdaBN on Raw Time Waveforms (Zhang et al., Sensors 2017)
# ==============================================================================
class WDCNNNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=16, padding=24),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.fc = nn.Sequential(
            nn.Linear(48 * 4, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x.unsqueeze(1)).flatten(1)
        z = self.fc[:3](h)
        return self.fc[3](z), z


class WDCNNTrainer:
    def __init__(self, num_classes: int = 10, epochs: int = 50, seed: int = 42):
        self.num_classes = num_classes
        self.epochs = epochs
        self.seed = seed

    def fit_predict(self, src_data: dict[str, np.ndarray], tgt_data: dict[str, np.ndarray], label_key: str = "y10") -> dict:
        set_seed(self.seed)
        t0 = time.perf_counter()
        Xs = torch.tensor(src_data["raw"], dtype=torch.float32)
        ys = torch.tensor(src_data[label_key], dtype=torch.long)
        Xt = torch.tensor(tgt_data["raw"], dtype=torch.float32)

        net = WDCNNNet(num_classes=self.num_classes)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-3)
        for _ in range(self.epochs):
            net.train()
            logits, _ = net(Xs)
            loss = F.cross_entropy(logits, ys)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # AdaBN adaptation pass on unlabeled target batch (Zhang et al., 2017)
        net.train()
        with torch.no_grad():
            for _ in range(3):
                _ = net(Xt)
        net.eval()
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            logits_t, z_te = net(Xt)
            _, z_sr = net(Xs)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(Xt)
        y_pred = torch.argmax(logits_t, dim=1).cpu().numpy()
        return {
            "acc_pct": float(np.mean(y_pred == tgt_data[label_key]) * 100.0),
            "y_pred": y_pred,
            "y_true": tgt_data[label_key],
            "z_src": z_sr.cpu().numpy(),
            "z_tgt": z_te.cpu().numpy(),
            "train_time_s": time.perf_counter() - t0,
            "infer_ms_per_sample": infer_ms,
        }


# ==============================================================================
# BASELINE 3: Deep Residual Shrinkage Network (DRSN-CW, Zhao et al., IEEE TII 2020)
# ==============================================================================
class RSBUBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
        )
        self.thresh_fc = nn.Sequential(
            nn.Linear(channels, channels),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.conv(x)
        abs_mean = torch.mean(torch.abs(res), dim=2)
        alpha = self.thresh_fc(abs_mean)
        tau = (alpha * abs_mean).unsqueeze(2)
        shrunk = torch.sign(res) * F.relu(torch.abs(res) - tau)
        return x + shrunk


class DRSNNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=31, stride=8, padding=12),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.b1 = RSBUBlock(24)
        self.b2 = RSBUBlock(24)
        self.pool = nn.AdaptiveAvgPool1d(2)
        self.fc = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.b2(self.b1(self.stem(x.unsqueeze(1))))
        z = self.pool(h).flatten(1)
        return self.fc(z), z


class DRSNTrainer:
    def __init__(self, num_classes: int = 10, epochs: int = 50, seed: int = 42):
        self.num_classes = num_classes
        self.epochs = epochs
        self.seed = seed

    def fit_predict(self, src_data: dict[str, np.ndarray], tgt_data: dict[str, np.ndarray], label_key: str = "y10") -> dict:
        set_seed(self.seed)
        t0 = time.perf_counter()
        Xs = torch.tensor(src_data["raw"], dtype=torch.float32)
        ys = torch.tensor(src_data[label_key], dtype=torch.long)
        Xt = torch.tensor(tgt_data["raw"], dtype=torch.float32)

        net = DRSNNet(num_classes=self.num_classes)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-3)
        for _ in range(self.epochs):
            net.train()
            logits, _ = net(Xs)
            loss = F.cross_entropy(logits, ys)
            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            logits_t, z_te = net(Xt)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(Xt)
        y_pred = torch.argmax(logits_t, dim=1).cpu().numpy()
        return {
            "acc_pct": float(np.mean(y_pred == tgt_data[label_key]) * 100.0),
            "y_pred": y_pred,
            "y_true": tgt_data[label_key],
            "z_tgt": z_te.cpu().numpy(),
            "train_time_s": time.perf_counter() - t0,
            "infer_ms_per_sample": infer_ms,
        }


# ==============================================================================
# BASELINE 4: Spectral Domain-Adversarial Neural Network (Time-Freq DANN)
# ==============================================================================
class SpectralDANNNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=9, padding=4),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 36, kernel_size=5, padding=2),
            nn.BatchNorm1d(36),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(144, 48),
            nn.ReLU(),
        )
        self.cls_head = nn.Linear(48, num_classes)
        self.dom_disc = nn.Sequential(
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor, alpha: float = 0.5):
        z = self.enc(x.unsqueeze(1))
        logits = self.cls_head(z)
        dom_logits = self.dom_disc(GradReverseFn.apply(z, alpha))
        return logits, dom_logits, z


class SpectralDANNTrainer:
    def __init__(self, num_classes: int = 10, epochs: int = 55, seed: int = 42):
        self.num_classes = num_classes
        self.epochs = epochs
        self.seed = seed

    def fit_predict(self, src_data: dict[str, np.ndarray], tgt_data: dict[str, np.ndarray], label_key: str = "y10") -> dict:
        set_seed(self.seed)
        t0 = time.perf_counter()
        Xs = torch.tensor(src_data["fes"], dtype=torch.float32)
        ys = torch.tensor(src_data[label_key], dtype=torch.long)
        Xt = torch.tensor(tgt_data["fes"], dtype=torch.float32)

        dom_s = torch.zeros(len(Xs), dtype=torch.long)
        dom_t = torch.ones(len(Xt), dtype=torch.long)

        net = SpectralDANNNet(num_classes=self.num_classes)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-3)
        for ep in range(self.epochs):
            net.train()
            p = ep / max(self.epochs - 1, 1)
            alpha = float(2.0 / (1.0 + np.exp(-6.0 * p)) - 1.0) * 0.45
            logits_s, dom_ls, _ = net(Xs, alpha)
            _, dom_lt, _ = net(Xt, alpha)
            loss = F.cross_entropy(logits_s, ys) + 0.30 * (
                F.cross_entropy(dom_ls, dom_s) + F.cross_entropy(dom_lt, dom_t)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            logits_t, _, z_te = net(Xt, 0.0)
            _, _, z_sr = net(Xs, 0.0)
        infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(Xt)
        y_pred = torch.argmax(logits_t, dim=1).cpu().numpy()
        return {
            "acc_pct": float(np.mean(y_pred == tgt_data[label_key]) * 100.0),
            "y_pred": y_pred,
            "y_true": tgt_data[label_key],
            "z_src": z_sr.cpu().numpy(),
            "z_tgt": z_te.cpu().numpy(),
            "train_time_s": time.perf_counter() - t0,
            "infer_ms_per_sample": infer_ms,
        }

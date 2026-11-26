"""
Electrochemical-Ohmic Spatially Non-Uniform Heat Generation Model
for Large-Format EV Pouch Lithium-Ion Cells under Fast Charging (2C-4C).

Implements a coupled Bernardi reversible/irreversible heat model with
localized positive (Al) and negative (Cu) tab current-crowding peaks.
"""

from __future__ import annotations
import numpy as np


class PouchCellHeatModel:
    """Spatially non-uniform heat flux generator q''(x, y) [W/m^2] for EV pouch module."""

    def __init__(
        self,
        Lx: float = 0.160,
        Ly: float = 0.100,
        q0_irr_4C: float = 6350.0,
        q0_rev_4C: float = 950.0,
        amp_pos_tab: float = 3.95,
        amp_neg_tab: float = 3.25,
    ) -> None:
        self.Lx = Lx
        self.Ly = Ly
        self.q0_irr_4C = q0_irr_4C
        self.q0_rev_4C = q0_rev_4C
        self.amp_pos_tab = amp_pos_tab
        self.amp_neg_tab = amp_neg_tab

        # Tab centers (top-edge current collector tabs: Al cathode left, Cu anode right)
        self.x_pos, self.y_pos = 0.034, 0.080
        self.x_neg, self.y_neg = 0.126, 0.080
        self.sx_tab, self.sy_tab = 0.0155, 0.0125

    def evaluate(
        self,
        nx: int,
        ny: int,
        c_rate: float = 4.0,
        uniform: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """
        Evaluate cell-centered heat flux field q''(x, y) [W/m^2] on an (nx, ny) FVM mesh.

        Returns
        -------
        X, Y : (nx, ny) meshgrid of cell centers [m]
        q_flux : (nx, ny) heat flux [W/m^2]
        stats : summary statistics dictionary
        """
        dx = self.Lx / nx
        dy = self.Ly / ny
        xc = (np.arange(nx) + 0.5) * dx
        yc = (np.arange(ny) + 0.5) * dy
        X, Y = np.meshgrid(xc, yc, indexing="ij")

        scale_irr = (c_rate / 4.0) ** 2
        scale_rev = c_rate / 4.0

        # Active stack core ohmic + polarization heating (higher toward collector edge y -> Ly)
        core_shape = (
            1.0
            + 0.24 * (Y / self.Ly) ** 2
            - 0.08 * ((X - 0.5 * self.Lx) / (0.5 * self.Lx)) ** 2
        )
        q_core_irr = self.q0_irr_4C * scale_irr * core_shape

        # Current-crowding ohmic hotspots near Al (+) and Cu (-) weld zones
        g_pos = np.exp(
            -0.5 * ((X - self.x_pos) / self.sx_tab) ** 2
            - 0.5 * ((Y - self.y_pos) / self.sy_tab) ** 2
        )
        g_neg = np.exp(
            -0.5 * ((X - self.x_neg) / self.sx_tab) ** 2
            - 0.5 * ((Y - self.y_neg) / self.sy_tab) ** 2
        )
        q_tabs = self.q0_irr_4C * scale_irr * (
            self.amp_pos_tab * g_pos + self.amp_neg_tab * g_neg
        )

        # Reversible entropic heat generation
        q_rev = self.q0_rev_4C * scale_rev * np.ones_like(X)

        q_nonuniform = q_core_irr + q_tabs + q_rev
        q_avg = float(np.mean(q_nonuniform))
        q_tot = q_avg * self.Lx * self.Ly

        if uniform:
            q_flux = np.full_like(q_nonuniform, q_avg)
        else:
            q_flux = q_nonuniform

        # Peak ratios at positive and negative tab zones
        pos_mask = (np.abs(X - self.x_pos) < 0.01) & (np.abs(Y - self.y_pos) < 0.01)
        neg_mask = (np.abs(X - self.x_neg) < 0.01) & (np.abs(Y - self.y_neg) < 0.01)
        q_pos_peak = float(np.max(q_nonuniform[pos_mask]))
        q_neg_peak = float(np.max(q_nonuniform[neg_mask]))

        stats = {
            "c_rate": float(c_rate),
            "q_avg_W_m2": q_avg,
            "q_max_W_m2": float(np.max(q_flux)),
            "q_min_W_m2": float(np.min(q_flux)),
            "q_total_W": q_tot,
            "pos_tab_peak_ratio": q_pos_peak / q_avg,
            "neg_tab_peak_ratio": q_neg_peak / q_avg,
        }
        return X, Y, q_flux, stats

"""
Method of Moving Asymptotes (MMA) Nonlinear Programming Optimizer
(Svanberg, 1987, Int. J. Numer. Methods Eng., 24(2), 359-373).

Supports general smooth objective f0(x) and m >= 1 inequality constraints f_i(x) <= 0
with elastic feasibility variables so arbitrary initial designs remain strictly feasible.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


class MMAOptimizer:
    """Self-contained Svanberg MMA optimizer with dual L-BFGS-B subproblem solver."""

    def __init__(
        self,
        n: int,
        m: int = 1,
        xmin: float = 0.0,
        xmax: float = 1.0,
        move: float = 0.15,
        asyinit: float = 0.5,
        asyincr: float = 1.2,
        asydecr: float = 0.7,
        c_pen: float = 1000.0,
    ) -> None:
        self.n = n
        self.m = m
        self.xmin = np.full(n, xmin, dtype=np.float64)
        self.xmax = np.full(n, xmax, dtype=np.float64)
        self.move = move
        self.asyinit = asyinit
        self.asyincr = asyincr
        self.asydecr = asydecr
        self.c_pen = np.full(m, c_pen, dtype=np.float64)
        self.d_pen = np.ones(m, dtype=np.float64)

        self.k = 0
        self.xold1: np.ndarray | None = None
        self.xold2: np.ndarray | None = None
        self.low = np.zeros(n, dtype=np.float64)
        self.upp = np.ones(n, dtype=np.float64)

    def update(
        self,
        xval: np.ndarray,
        f0val: float,
        df0dx: np.ndarray,
        fval: np.ndarray,
        dfdx: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Perform one MMA iteration.

        Parameters
        ----------
        xval : (n,) current design vector in [xmin, xmax]
        f0val : scalar objective value
        df0dx : (n,) objective gradient
        fval : (m,) inequality constraint values (feasible when <= 0)
        dfdx : (m, n) constraint Jacobian
        active_mask : optional boolean mask of active design variables
        """
        self.k += 1
        x = xval.ravel().copy()
        df0 = df0dx.ravel().copy()
        f = np.atleast_1d(fval).astype(np.float64)
        df = np.atleast_2d(dfdx).astype(np.float64)

        if active_mask is not None:
            inactive = ~active_mask.ravel()
            df0[inactive] = 0.0
            df[:, inactive] = 0.0

        dx_span = np.maximum(self.xmax - self.xmin, 1e-6)

        # 1. Update lower and upper moving asymptotes
        if self.k <= 2 or self.xold1 is None or self.xold2 is None:
            self.low = x - self.asyinit * dx_span
            self.upp = x + self.asyinit * dx_span
        else:
            zzz = (x - self.xold1) * (self.xold1 - self.xold2)
            factor = np.ones(self.n, dtype=np.float64)
            factor[zzz > 0.0] = self.asyincr
            factor[zzz < 0.0] = self.asydecr
            self.low = x - factor * (self.xold1 - self.low)
            self.upp = x + factor * (self.upp - self.xold1)

            lowmin = x - 10.0 * dx_span
            lowmax = x - 0.01 * dx_span
            uppmin = x + 0.01 * dx_span
            uppmax = x + 10.0 * dx_span
            self.low = np.clip(self.low, lowmin, lowmax)
            self.upp = np.clip(self.upp, uppmin, uppmax)

        # 2. Safe move bounds [alpha, beta]
        alpha = np.maximum.reduce([
            self.xmin,
            self.low + 0.1 * (x - self.low),
            x - self.move * dx_span,
        ])
        beta = np.minimum.reduce([
            self.xmax,
            self.upp - 0.1 * (self.upp - x),
            x + self.move * dx_span,
        ])

        # 3. Separable rational coefficients p0, q0, P, Q
        ux1 = self.upp - x
        xl1 = x - self.low
        ux2 = ux1 * ux1
        xl2 = xl1 * xl1

        df0p = np.maximum(df0, 0.0)
        df0m = np.maximum(-df0, 0.0)
        p0 = ux2 * (1.001 * df0p + 0.001 * df0m + 1e-5 / dx_span)
        q0 = xl2 * (0.001 * df0p + 1.001 * df0m + 1e-5 / dx_span)

        dfp = np.maximum(df, 0.0)
        dfm = np.maximum(-df, 0.0)
        P = (1.001 * dfp + 0.001 * dfm + (1e-5 / dx_span)[None, :]) * ux2[None, :]
        Q = (0.001 * dfp + 1.001 * dfm + (1e-5 / dx_span)[None, :]) * xl2[None, :]

        # Constant RHS b of linear-in-dual part: b = sum_j (P_ij / ux1_j + Q_ij / xl1_j) - f_i
        b = np.sum(P / ux1[None, :] + Q / xl1[None, :], axis=1) - f

        def primal_from_dual(y: np.ndarray) -> np.ndarray:
            pj = p0 + y @ P
            qj = q0 + y @ Q
            sp_j = np.sqrt(np.maximum(pj, 1e-30))
            sq_j = np.sqrt(np.maximum(qj, 1e-30))
            x_star = (self.low * sp_j + self.upp * sq_j) / (sp_j + sq_j)
            return np.clip(x_star, alpha, beta)

        # Maximize dual W(y) <=> Minimize -W(y) for y >= 0
        # Elastic variables s_i = max(0, (y_i - c_i)/d_i) allow smooth penalty when constraints conflict
        def neg_dual_and_grad(y: np.ndarray) -> tuple[float, np.ndarray]:
            x_y = primal_from_dual(y)
            ux_y = self.upp - x_y
            xl_y = x_y - self.low

            pj = p0 + y @ P
            qj = q0 + y @ Q

            # Elastic relaxation s_i = max(0, (y_i - c_i) / d_i)
            s_el = np.maximum(0.0, (y - self.c_pen) / self.d_pen)
            el_term = np.sum(self.c_pen * s_el + 0.5 * self.d_pen * s_el * s_el - y * s_el)

            W = np.sum(pj / ux_y + qj / xl_y) - float(np.dot(y, b)) + el_term
            # dW / dy_i = sum_j (P_ij / ux_y + Q_ij / xl_y) - b_i - s_el_i
            grad_W = np.sum(P / ux_y[None, :] + Q / xl_y[None, :], axis=1) - b - s_el
            return -float(W), -grad_W

        res = minimize(
            neg_dual_and_grad,
            x0=np.ones(self.m, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 1e8)] * self.m,
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 200},
        )
        x_new = primal_from_dual(res.x)
        if active_mask is not None:
            x_new[~active_mask.ravel()] = x[~active_mask.ravel()]

        self.xold2 = None if self.xold1 is None else self.xold1.copy()
        self.xold1 = x.copy()
        return x_new.reshape(xval.shape)

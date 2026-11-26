"""
Parametric Reference Cold-Plate Geometries (Volume-Matched Vf = 0.50):
  - Design A: Conventional 6-Channel Parallel Straight Mini-Channel Cold Plate
  - Design B: Conventional Multi-Pass Serpentine Cold Plate
"""

from __future__ import annotations
import numpy as np
from solver import ConjugateThermoFluidSolver


def build_parallel_channels(
    solver: ConjugateThermoFluidSolver,
    n_channels: int = 6,
    target_vf: float = 0.50,
) -> np.ndarray:
    """
    Construct Design A: 6-channel parallel straight cold plate with left/right headers,
    calibrated via bisection on channel half-width so design-domain Vf matches `target_vf`.
    """
    X, Y = solver.X, solver.Y
    Lx, Ly = solver.cfg.Lx, solver.cfg.Ly

    # Header x-intervals: [4 mm, 16 mm] on left and [144 mm, 156 mm] on right
    x_hL0, x_hL1 = 0.004, 0.017
    x_hR0, x_hR1 = Lx - 0.017, Lx - 0.004
    y_margin = 0.009
    y_centers = np.linspace(y_margin + 0.005, Ly - y_margin - 0.005, n_channels)

    def make_field(half_w: float) -> np.ndarray:
        # Smooth signed-distance field projected with sharp logistic ramp (crisp CNC walls)
        dist = np.full_like(X, 1.0)
        # Left header
        d_hL = np.maximum.reduce([
            x_hL0 - X,
            X - x_hL1,
            (y_centers[0] - half_w) - Y,
            Y - (y_centers[-1] + half_w),
        ])
        # Right header
        d_hR = np.maximum.reduce([
            x_hR0 - X,
            X - x_hR1,
            (y_centers[0] - half_w) - Y,
            Y - (y_centers[-1] + half_w),
        ])
        dist = np.minimum(dist, np.minimum(d_hL, d_hR))

        # Horizontal parallel channels connecting headers
        for yc in y_centers:
            d_ch = np.maximum.reduce([
                x_hL0 - X,
                X - x_hR1,
                np.abs(Y - yc) - half_w,
            ])
            dist = np.minimum(dist, d_ch)

        # Inlet/outlet stubs connecting port (0..4 mm, 156..160 mm) to headers
        d_in = np.maximum.reduce([-X, X - x_hL1, np.abs(Y - 0.5 * Ly) - 0.5 * solver.cfg.W_port])
        d_out = np.maximum.reduce([x_hR0 - X, X - Lx, np.abs(Y - 0.5 * Ly) - 0.5 * solver.cfg.W_port])
        dist = np.minimum(dist, np.minimum(d_in, d_out))

        # Crisp CNC/stamped wall boundary (transition width 0.08 * dx)
        trans = 0.08 * solver.dx
        g = 0.5 * (1.0 - np.tanh(dist / trans))
        g[solver.passive_fluid_mask] = 1.0
        return np.clip(g, 0.0, 1.0)

    lo, hi = 0.0020, 0.0075
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        g = make_field(mid)
        vf = float(np.mean(g[solver.design_mask]))
        if vf < target_vf:
            lo = mid
        else:
            hi = mid
    return make_field(0.5 * (lo + hi))


def build_serpentine_channel(
    solver: ConjugateThermoFluidSolver,
    target_vf: float = 0.50,
) -> np.ndarray:
    """
    Construct Design B: 4-turn (5-pass) serpentine channel connecting left center inlet
    to right center outlet without any short-circuiting, volume-matched to `target_vf`.
    """
    X, Y = solver.X, solver.Y
    Lx, Ly = solver.cfg.Lx, solver.cfg.Ly

    # Centerline waypoints (x, y) of a continuous serpentine channel from (0, Ly/2) to (Lx, Ly/2)
    # 6 vertical legs (5 U-bends) sweeping uniformly across [0, Lx] x [0, Ly]
    x_legs = np.linspace(0.015, Lx - 0.015, 6)
    y_bot, y_top = 0.014, Ly - 0.014
    waypoints = [
        (0.000, 0.5 * Ly),
        (x_legs[0], 0.5 * Ly),
        (x_legs[0], y_top),
        (x_legs[1], y_top),
        (x_legs[1], y_bot),
        (x_legs[2], y_bot),
        (x_legs[2], y_top),
        (x_legs[3], y_top),
        (x_legs[3], y_bot),
        (x_legs[4], y_bot),
        (x_legs[4], y_top),
        (x_legs[5], y_top),
        (x_legs[5], 0.5 * Ly),
        (Lx, 0.5 * Ly),
    ]

    # Exact Euclidean distance from (X, Y) to polyline segments
    min_dist = np.full_like(X, 1e9)
    for k in range(len(waypoints) - 1):
        x0, y0 = waypoints[k]
        x1, y1 = waypoints[k + 1]
        vx, vy = x1 - x0, y1 - y0
        seg_len2 = vx * vx + vy * vy
        t = np.clip(((X - x0) * vx + (Y - y0) * vy) / seg_len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d = np.hypot(X - px, Y - py)
        min_dist = np.minimum(min_dist, d)

    def make_field(half_w: float) -> np.ndarray:
        dist = min_dist - half_w
        # Ensure full inlet/outlet port nozzles remain open
        d_in = np.maximum.reduce([-X, X - 0.006, np.abs(Y - 0.5 * Ly) - 0.5 * solver.cfg.W_port])
        d_out = np.maximum.reduce([Lx - 0.006 - X, X - Lx, np.abs(Y - 0.5 * Ly) - 0.5 * solver.cfg.W_port])
        dist = np.minimum(dist, np.minimum(d_in, d_out))
        trans = 0.08 * solver.dx
        g = 0.5 * (1.0 - np.tanh(dist / trans))
        g[solver.passive_fluid_mask] = 1.0
        return np.clip(g, 0.0, 1.0)

    # Note: x_legs spacing is (0.160 - 0.030)/5 = 0.026 m = 26 mm!
    # So half_w up to 9.5 mm (channel width 19 mm) still leaves >= 7 mm solid wall between adjacent passes!
    lo, hi = 0.0030, 0.0105
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        g = make_field(mid)
        vf = float(np.mean(g[solver.design_mask]))
        if vf < target_vf:
            lo = mid
        else:
            hi = mid
    return make_field(0.5 * (lo + hi))

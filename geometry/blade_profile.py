"""Parametric NACA-type airfoil with N circular cooling holes.

All lengths are in metres (SI). The profile is a NACA 4-digit section with a
blunt (finite-thickness) trailing edge, so the outline is a closed polygon.
Holes are placed on the camber line at chordwise fractions `hole_x_over_c`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class BladeParams:
    chord: float = 0.050            # m
    max_camber: float = 0.02        # m/c  (NACA "m")
    camber_pos: float = 0.40        # x/c  (NACA "p")
    thickness: float = 0.15         # t/c  (NACA "t")
    hole_x_over_c: list[float] = field(default_factory=lambda: [0.18, 0.38, 0.58, 0.76])
    hole_radius: list[float] = field(default_factory=lambda: [0.0024, 0.0024, 0.0017, 0.0010])  # m
    n_side: int = 60                # outline points per surface
    n_hole: int = 32                # segments per hole circle
    le_frac: float = 0.06           # x/c below which a surface is "leading_edge"
    te_frac: float = 0.92           # x/c above which a surface is "trailing_edge"
    min_wall: float = 0.0008        # m, minimum wall between hole and surface / hole and hole


def _camber(p: BladeParams, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camber line yc/c and its slope dyc/dx for NACA 4-digit."""
    m, pp = p.max_camber, p.camber_pos
    yc = np.where(xc < pp, m / pp**2 * (2 * pp * xc - xc**2),
                  m / (1 - pp) ** 2 * ((1 - 2 * pp) + 2 * pp * xc - xc**2))
    dyc = np.where(xc < pp, 2 * m / pp**2 * (pp - xc), 2 * m / (1 - pp) ** 2 * (pp - xc))
    return yc, dyc


def _half_thickness(p: BladeParams, xc: np.ndarray) -> np.ndarray:
    """NACA half-thickness yt/c with the open-trailing-edge coefficient."""
    t = p.thickness
    return 5 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2
                    + 0.2843 * xc**3 - 0.1015 * xc**4)


def surfaces(p: BladeParams) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower surface points (metres), both ordered leading edge -> trailing edge."""
    beta = np.linspace(0.0, np.pi, p.n_side + 1)
    xc = 0.5 * (1 - np.cos(beta))                       # cosine spacing: dense at LE and TE
    yc, dyc = _camber(p, xc)
    yt = _half_thickness(p, xc)
    th = np.arctan(dyc)
    xu, yu = xc - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = xc + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.column_stack([xu, yu]) * p.chord
    lower = np.column_stack([xl, yl]) * p.chord
    lower[0] = upper[0]                                 # shared leading-edge point
    return upper, lower


def hole_centers(p: BladeParams) -> np.ndarray:
    """Hole centres [N, 2] in metres, on the camber line."""
    xc = np.asarray(p.hole_x_over_c, dtype=float)
    yc, _ = _camber(p, xc)
    return np.column_stack([xc, yc]) * p.chord


def outline_with_tags(p: BladeParams) -> tuple[np.ndarray, list[str]]:
    """Closed outer polygon (CCW-agnostic) and one tag name per segment.

    Point order: trailing-edge upper -> leading edge -> trailing-edge lower.
    Segment i joins point i and point i+1 (last joins back to first).
    """
    upper, lower = surfaces(p)
    pts = np.vstack([upper[::-1], lower[1:]])           # TE_upper ... LE ... TE_lower
    n = len(pts)
    chord = p.chord
    tags: list[str] = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if i == n - 1:
            tags.append("trailing_edge")                # blunt trailing-edge closing segment
            continue
        xc = 0.5 * (a[0] + b[0]) / chord
        on_upper = i < len(upper) - 1
        if xc < p.le_frac:
            tags.append("leading_edge")
        elif xc > p.te_frac:
            tags.append("trailing_edge")
        else:
            tags.append("suction_side" if on_upper else "pressure_side")
    return pts, tags


def validate(p: BladeParams) -> None:
    """Raise ValueError if holes collide with each other or with the surface."""
    if len(p.hole_x_over_c) != len(p.hole_radius):
        raise ValueError("hole_x_over_c and hole_radius must have the same length")
    centers = hole_centers(p)
    radii = np.asarray(p.hole_radius)
    xc = np.asarray(p.hole_x_over_c)
    if np.any(xc <= p.le_frac) or np.any(xc >= p.te_frac):
        raise ValueError("holes must lie between le_frac and te_frac")
    upper, lower = surfaces(p)
    outline = np.vstack([upper, lower])
    for i, (c, r) in enumerate(zip(centers, radii)):
        wall = np.min(np.linalg.norm(outline - c, axis=1)) - r
        if wall < p.min_wall:
            raise ValueError(f"hole_{i}: wall to surface is {wall*1e3:.2f} mm < min_wall")
        for j in range(i + 1, len(radii)):
            gap = np.linalg.norm(c - centers[j]) - r - radii[j]
            if gap < p.min_wall:
                raise ValueError(f"hole_{i} and hole_{j}: gap {gap*1e3:.2f} mm < min_wall")

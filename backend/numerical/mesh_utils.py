"""Triangular mesh generation, boundary labeling, and validation for 2D FEM."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import skfem as sf
from numpy.typing import NDArray

from backend.inference.errors import ValidationError


@dataclass(frozen=True)
class RectangularMeshSpec:
    """Configuration for a structured triangular mesh on [0, Lx] x [0, Ly]."""

    Lx_m: float = 0.02
    Ly_m: float = 0.01
    nx: int = 41
    ny: int = 21

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.Lx_m)) or float(self.Lx_m) <= 0.0:
            raise ValidationError(f"Lx_m must be finite and positive, got {self.Lx_m}")
        if not math.isfinite(float(self.Ly_m)) or float(self.Ly_m) <= 0.0:
            raise ValidationError(f"Ly_m must be finite and positive, got {self.Ly_m}")
        if int(self.nx) < 2 or int(self.ny) < 2:
            raise ValidationError(f"nx and ny must be >= 2, got nx={self.nx}, ny={self.ny}")


@dataclass(frozen=True)
class MeshSummary:
    """Geometry-agnostic summary metadata compatible with rectangular and future blade meshes."""

    n_nodes: int
    n_elements: int
    h_min_m: float
    h_max_m: float
    domain_area_m2: float
    boundary_facet_counts: dict[str, int]
    x_bounds_m: tuple[float, float]
    y_bounds_m: tuple[float, float]
    element_type: str = "TriP1"

    def to_dict(self) -> dict[str, Any]:
        """Convert mesh summary to a JSON-compatible dictionary."""
        return {
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "h_min_m": self.h_min_m,
            "h_max_m": self.h_max_m,
            "domain_area_m2": self.domain_area_m2,
            "boundary_facet_counts": dict(self.boundary_facet_counts),
            "x_bounds_m": list(self.x_bounds_m),
            "y_bounds_m": list(self.y_bounds_m),
            "element_type": self.element_type,
        }


def create_rectangular_mesh(spec: RectangularMeshSpec) -> sf.MeshTri:
    """Generate an independent triangular P1 mesh on Omega = [0, Lx] x [0, Ly]."""
    x_coords = np.linspace(0.0, float(spec.Lx_m), int(spec.nx), dtype=np.float64)
    y_coords = np.linspace(0.0, float(spec.Ly_m), int(spec.ny), dtype=np.float64)
    tol_x = 1e-12 * max(float(spec.Lx_m), 1.0)
    tol_y = 1e-12 * max(float(spec.Ly_m), 1.0)

    mesh = sf.MeshTri.init_tensor(x_coords, y_coords)
    mesh = mesh.with_boundaries(
        {
            "left": lambda x: np.abs(x[0]) <= tol_x,
            "right": lambda x: np.abs(x[0] - float(spec.Lx_m)) <= tol_x,
            "bottom": lambda x: np.abs(x[1]) <= tol_y,
            "top": lambda x: np.abs(x[1] - float(spec.Ly_m)) <= tol_y,
        }
    )
    validate_mesh(mesh)
    return mesh


def _triangle_areas_and_edges(mesh: sf.MeshTri) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    p = mesh.p  # (2, n_nodes)
    t = mesh.t  # (3, n_elements)
    p0 = p[:, t[0]]
    p1 = p[:, t[1]]
    p2 = p[:, t[2]]

    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1
    areas = 0.5 * np.abs(e01[0] * e02[1] - e01[1] * e02[0])
    edge_lengths = np.vstack(
        [
            np.hypot(e01[0], e01[1]),
            np.hypot(e02[0], e02[1]),
            np.hypot(e12[0], e12[1]),
        ]
    )
    return areas, edge_lengths


def validate_mesh(mesh: sf.MeshTri) -> None:
    """Validate triangular mesh topology, coordinates, and non-degenerate triangle areas."""
    if not isinstance(mesh, sf.MeshTri):
        raise ValidationError(f"Expected skfem.MeshTri, got {type(mesh).__name__}")
    if mesh.nvertices < 3 or mesh.nelements < 1:
        raise ValidationError(
            f"Mesh must have >=3 nodes and >=1 element; got {mesh.nvertices}, {mesh.nelements}"
        )
    if not np.all(np.isfinite(mesh.p)):
        raise ValidationError("Mesh node coordinates contain NaN or Inf")
    areas, _ = _triangle_areas_and_edges(mesh)
    if np.any(areas <= 0.0):
        raise ValidationError("Mesh contains zero-area or inverted triangles")
    if not mesh.boundaries:
        raise ValidationError("Mesh must define at least one named boundary facet group")


def summarize_mesh(mesh: sf.MeshTri) -> MeshSummary:
    """Compute geometric summary metadata for any valid skfem.MeshTri."""
    validate_mesh(mesh)
    areas, edges = _triangle_areas_and_edges(mesh)
    boundary_counts = {name: int(len(facets)) for name, facets in mesh.boundaries.items()}
    return MeshSummary(
        n_nodes=int(mesh.nvertices),
        n_elements=int(mesh.nelements),
        h_min_m=float(np.min(edges)),
        h_max_m=float(np.max(edges)),
        domain_area_m2=float(np.sum(areas)),
        boundary_facet_counts=boundary_counts,
        x_bounds_m=(float(np.min(mesh.p[0])), float(np.max(mesh.p[0]))),
        y_bounds_m=(float(np.min(mesh.p[1])), float(np.max(mesh.p[1]))),
    )


def evaluate_nodal_field(
    mesh: sf.MeshTri,
    fn: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | float,
) -> NDArray[np.float64]:
    """Evaluate a scalar spatial function or constant at mesh vertices in float64."""
    validate_mesh(mesh)
    if isinstance(fn, (int, float)):
        val = float(fn)
        if not math.isfinite(val):
            raise ValidationError(f"Constant nodal value must be finite, got {fn!r}")
        return np.full(mesh.nvertices, val, dtype=np.float64)
    x = np.asarray(mesh.p[0], dtype=np.float64)
    y = np.asarray(mesh.p[1], dtype=np.float64)
    out = np.asarray(fn(x, y), dtype=np.float64)
    if out.shape != (mesh.nvertices,):
        raise ValidationError(
            f"Nodal evaluator must return shape ({mesh.nvertices},), got {out.shape}"
        )
    if not np.all(np.isfinite(out)):
        raise ValidationError("Evaluated nodal field contains NaN or Inf")
    return out

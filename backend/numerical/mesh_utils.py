"""Triangular mesh generation, boundary labeling, and validation for 2D FEM."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import skfem as sf
from numpy.typing import NDArray
from scipy.spatial import Delaunay

from backend.inference.errors import SchemaVersionError, ValidationError

BLADE_MESH_SCHEMA_VERSION = "1.0"
OUTER_BOUNDARY_TAGS: frozenset[str] = frozenset(
    {
        "top",
        "outer",
        "outer_surface",
        "pressure_side",
        "suction_side",
        "leading_edge",
        "trailing_edge",
    }
)
COOLING_BOUNDARY_TAGS: frozenset[str] = frozenset({"bottom", "cooling_hole", "cooling_walls"})


def is_outer_boundary_tag(tag_name: str) -> bool:
    """Return True if boundary tag corresponds to the outer gas-exposed blade surface."""
    return tag_name in OUTER_BOUNDARY_TAGS


def is_cooling_boundary_tag(tag_name: str) -> bool:
    """Return True if boundary tag corresponds to an internal cooling-hole wall."""
    return tag_name in COOLING_BOUNDARY_TAGS or tag_name.startswith("hole_")


@dataclass(frozen=True)
class BladeMeshData:
    """Structured representation matching Person 3's blade_v1.npz mesh contract."""

    nodes: NDArray[np.float64]
    triangles: NDArray[np.intp]
    boundary_edges: NDArray[np.intp]
    boundary_tags: NDArray[np.intp]
    tag_names: tuple[str, ...]
    hole_centers: NDArray[np.float64] | None = None
    hole_radii: NDArray[np.float64] | None = None
    schema_version: str = BLADE_MESH_SCHEMA_VERSION
    is_synthetic_fixture: bool = False

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize non-array mesh contract metadata for dataset manifests."""
        return {
            "n_nodes": int(self.nodes.shape[0]),
            "n_triangles": int(self.triangles.shape[0]),
            "n_boundary_edges": int(self.boundary_edges.shape[0]),
            "tag_names": list(self.tag_names),
            "n_holes": int(len(self.hole_radii)) if self.hole_radii is not None else 0,
            "hole_centers_m": self.hole_centers.tolist() if self.hole_centers is not None else [],
            "hole_radii_m": self.hole_radii.tolist() if self.hole_radii is not None else [],
            "schema_version": self.schema_version,
            "is_synthetic_fixture": self.is_synthetic_fixture,
        }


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


def blade_mesh_data_to_skfem(mesh_data: BladeMeshData) -> sf.MeshTri:
    """Convert BladeMeshData to skfem.MeshTri while strictly preserving original node ordering."""
    nodes = np.asarray(mesh_data.nodes, dtype=np.float64)
    tris = np.asarray(mesh_data.triangles, dtype=np.intp)
    edges = np.asarray(mesh_data.boundary_edges, dtype=np.intp)
    tags = np.asarray(mesh_data.boundary_tags, dtype=np.intp)
    tag_names = mesh_data.tag_names

    if nodes.ndim != 2 or nodes.shape[1] != 2 or nodes.shape[0] < 3:
        raise ValidationError(f"nodes must have shape (nn, 2) with nn>=3, got {nodes.shape}")
    if not np.all(np.isfinite(nodes)):
        raise ValidationError("Blade mesh nodes contain NaN or Inf")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValidationError(f"triangles must have shape (nt, 3) with nt>=1, got {tris.shape}")
    if np.any(tris < 0) or np.any(tris >= nodes.shape[0]):
        raise ValidationError("Triangle vertex indices out of node bounds")

    # Verify positive/non-degenerate area on raw triangles
    a, b, c = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    if np.any(np.abs(area2) <= 0.0):
        raise ValidationError("Blade mesh contains zero-area triangles")

    if edges.ndim != 2 or edges.shape[1] != 2 or edges.shape[0] < 3:
        raise ValidationError(f"boundary_edges must have shape (ne, 2), got {edges.shape}")
    if tags.ndim != 1 or tags.shape[0] != edges.shape[0]:
        raise ValidationError(
            f"boundary_tags length {tags.shape} must match boundary_edges {edges.shape[0]}"
        )
    if np.any(edges < 0) or np.any(edges >= nodes.shape[0]):
        raise ValidationError("boundary_edges vertex indices out of node bounds")
    if np.any(tags < 0) or np.any(tags >= len(tag_names)):
        raise ValidationError("boundary_tags indices out of tag_names range")

    # Keep sort_t=True for skfem topology while preserving node order mesh.p == nodes.T
    mesh = sf.MeshTri(nodes.T.copy(), tris.T.copy())
    if not np.array_equal(mesh.p, nodes.T):
        raise RuntimeError("Internal skfem MeshTri reordered input nodes unexpectedly")

    facet_lookup: dict[tuple[int, int], int] = {
        (int(min(u, v)), int(max(u, v))): idx for idx, (u, v) in enumerate(mesh.facets.T)
    }
    true_boundary_facets = set(int(f) for f in mesh.boundary_facets())

    grouped: dict[str, list[int]] = {}
    seen_facets: set[int] = set()
    for (u_raw, v_raw), tag_idx in zip(edges, tags, strict=True):
        key = (int(min(u_raw, v_raw)), int(max(u_raw, v_raw)))
        if key not in facet_lookup:
            raise ValidationError(f"Boundary edge {key} does not exist in triangle mesh")
        f_idx = facet_lookup[key]
        if f_idx not in true_boundary_facets:
            raise ValidationError(f"Tagged edge {key} is an interior edge, not on boundary")
        if f_idx in seen_facets:
            raise ValidationError(f"Duplicate boundary edge {key} in boundary_edges")
        seen_facets.add(f_idx)
        tag_name = str(tag_names[int(tag_idx)])
        if tag_name == "interior":
            raise ValidationError("Boundary edge cannot carry the 'interior' tag")
        grouped.setdefault(tag_name, []).append(f_idx)

    if len(seen_facets) != len(true_boundary_facets):
        missing_count = len(true_boundary_facets) - len(seen_facets)
        raise ValidationError(
            f"Boundary edge coverage mismatch: {missing_count} mesh boundary edges are untagged"
        )

    mesh = mesh.with_boundaries(
        {name: np.asarray(idxs, dtype=np.intp) for name, idxs in grouped.items()}
    )
    validate_mesh(mesh)
    return mesh


def load_blade_mesh_npz(
    path: str | Path,
    *,
    is_synthetic_fixture: bool = False,
) -> tuple[sf.MeshTri, BladeMeshData]:
    """Load Person 3's blade_v1.npz mesh contract into skfem.MeshTri without reordering nodes."""
    npz_path = Path(path)
    if not npz_path.exists():
        raise ValidationError(f"Mesh file not found: {npz_path}")

    required = ("nodes", "triangles", "boundary_edges", "boundary_tags", "tag_names")
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in required if k not in data.files]
        if missing:
            raise ValidationError(f"Mesh file {npz_path} missing required keys: {missing}")

        schema_ver = str(data["schema_version"].item()) if "schema_version" in data.files else "1.0"
        if not schema_ver.startswith("1."):
            raise SchemaVersionError(
                f"Incompatible blade mesh schema_version {schema_ver!r} in {npz_path}"
            )

        hole_centers = (
            np.asarray(data["hole_centers"], dtype=np.float64)
            if "hole_centers" in data.files
            else None
        )
        hole_radii = (
            np.asarray(data["hole_radii"], dtype=np.float64) if "hole_radii" in data.files else None
        )
        mesh_data = BladeMeshData(
            nodes=np.asarray(data["nodes"], dtype=np.float64),
            triangles=np.asarray(data["triangles"], dtype=np.intp),
            boundary_edges=np.asarray(data["boundary_edges"], dtype=np.intp),
            boundary_tags=np.asarray(data["boundary_tags"], dtype=np.intp),
            tag_names=tuple(str(x) for x in data["tag_names"]),
            hole_centers=hole_centers,
            hole_radii=hole_radii,
            schema_version=schema_ver,
            is_synthetic_fixture=is_synthetic_fixture,
        )

    mesh = blade_mesh_data_to_skfem(mesh_data)
    return mesh, mesh_data


def save_blade_mesh_npz(mesh_data: BladeMeshData, path: str | Path) -> Path:
    """Save BladeMeshData using Person 3's canonical .npz layout."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "nodes": np.asarray(mesh_data.nodes, dtype=np.float32),
        "triangles": np.asarray(mesh_data.triangles, dtype=np.int32),
        "boundary_edges": np.asarray(mesh_data.boundary_edges, dtype=np.int32),
        "boundary_tags": np.asarray(mesh_data.boundary_tags, dtype=np.int32),
        "tag_names": np.asarray(mesh_data.tag_names),
        "schema_version": np.asarray(mesh_data.schema_version),
    }
    if mesh_data.hole_centers is not None:
        payload["hole_centers"] = np.asarray(mesh_data.hole_centers, dtype=np.float32)
    if mesh_data.hole_radii is not None:
        payload["hole_radii"] = np.asarray(mesh_data.hole_radii, dtype=np.float32)
    np.savez(out, **payload)
    return out


def create_synthetic_holed_mesh_fixture(
    *,
    Lx_m: float = 0.04,
    Ly_m: float = 0.016,
    h_target_m: float = 0.001,
    holes: tuple[tuple[tuple[float, float], float], ...] = (
        ((0.013, 0.008), 0.0024),
        ((0.027, 0.008), 0.0018),
    ),
) -> tuple[sf.MeshTri, BladeMeshData]:
    """Generate a clearly labeled synthetic multiply-connected test mesh with cooling holes.

    Uses Person 3's exact tag vocabulary (`pressure_side`, `suction_side`, `leading_edge`,
    `trailing_edge`, `hole_0`, `hole_1`, ...) for testing when blade_v1.npz is absent.
    """
    if Lx_m <= 0.0 or Ly_m <= 0.0 or h_target_m <= 0.0:
        raise ValidationError("Lx_m, Ly_m, and h_target_m must be strictly positive")

    nx = max(8, int(round(Lx_m / h_target_m)) + 1)
    ny = max(6, int(round(Ly_m / h_target_m)) + 1)
    xs = np.linspace(0.0, Lx_m, nx, dtype=np.float64)
    ys = np.linspace(0.0, Ly_m, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

    keep = np.ones(grid_pts.shape[0], dtype=bool)
    for (cx, cy), radius in holes:
        if radius <= 0.0:
            raise ValidationError(f"Hole radius must be positive, got {radius}")
        keep &= np.hypot(grid_pts[:, 0] - cx, grid_pts[:, 1] - cy) > (radius + 0.55 * h_target_m)
    pts_list = [grid_pts[keep]]

    for (cx, cy), radius in holes:
        n_ang = max(16, int(round(2.0 * math.pi * radius / h_target_m)))
        ang = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
        pts_list.append(np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)]))

    nodes = np.vstack(pts_list)
    tris = Delaunay(nodes).simplices.astype(np.intp)
    centroids = nodes[tris].mean(axis=1)

    valid_tri = np.ones(tris.shape[0], dtype=bool)
    for (cx, cy), radius in holes:
        valid_tri &= np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) >= radius - 1e-9
    tris = tris[valid_tri]

    # Enforce counter-clockwise triangle orientation
    a, b, c = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    signed_area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (
        b[:, 1] - a[:, 1]
    )
    flip = signed_area2 < 0.0
    tris[flip] = tris[flip][:, [0, 2, 1]]

    # Extract unique boundary edges (edges belonging to exactly one triangle)
    all_edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    sorted_edges = np.sort(all_edges, axis=1)
    unique_edges, counts = np.unique(sorted_edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1].astype(np.intp)

    tag_names = (
        "interior",
        "pressure_side",
        "suction_side",
        "leading_edge",
        "trailing_edge",
        *(f"hole_{i}" for i in range(len(holes))),
    )
    tag_id = {name: i for i, name in enumerate(tag_names)}

    midpoints = 0.5 * (nodes[boundary_edges[:, 0]] + nodes[boundary_edges[:, 1]])
    boundary_tags = np.empty(boundary_edges.shape[0], dtype=np.intp)
    tol = 1e-9 * max(Lx_m, Ly_m, 1.0)

    for idx, (xm, ym) in enumerate(midpoints):
        assigned: int | None = None
        if abs(ym) <= tol:
            assigned = tag_id["pressure_side"]
        elif abs(ym - Ly_m) <= tol:
            assigned = tag_id["suction_side"]
        elif abs(xm) <= tol:
            assigned = tag_id["leading_edge"]
        elif abs(xm - Lx_m) <= tol:
            assigned = tag_id["trailing_edge"]
        else:
            for hole_idx, ((cx, cy), radius) in enumerate(holes):
                dist = math.hypot(xm - cx, ym - cy)
                if abs(dist - radius) <= max(0.2 * radius, 1e-4):
                    assigned = tag_id[f"hole_{hole_idx}"]
                    break
        if assigned is None:
            raise ValidationError(f"Could not classify boundary edge midpoint ({xm}, {ym})")
        boundary_tags[idx] = assigned

    hole_centers = np.array([h[0] for h in holes], dtype=np.float64)
    hole_radii = np.array([h[1] for h in holes], dtype=np.float64)
    mesh_data = BladeMeshData(
        nodes=nodes,
        triangles=tris,
        boundary_edges=boundary_edges,
        boundary_tags=boundary_tags,
        tag_names=tag_names,
        hole_centers=hole_centers,
        hole_radii=hole_radii,
        schema_version=BLADE_MESH_SCHEMA_VERSION,
        is_synthetic_fixture=True,
    )
    mesh = blade_mesh_data_to_skfem(mesh_data)
    return mesh, mesh_data

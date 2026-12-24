"""Uniform, Sobol, and residual-based adaptive collocation sampling for 2D blade meshes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import qmc

from backend.inference.errors import ValidationError
from backend.models.baseline_nn import encode_condition_vector
from backend.models.pinn import (
    BoundaryGeometry2D,
    ThermalPINN2D,
    extract_boundary_geometry,
)
from backend.numerical.mesh_utils import BladeMeshData
from backend.physics.nondim import Nondimensionalizer, diffusivity_ratio, dimensionless_source
from backend.physics.types import MaterialProperties, ThermalConditions


@dataclass(frozen=True)
class CollocationBatch:
    """Interior and boundary collocation points in SI units with outward normals."""

    x_phys_m: NDArray[np.float64]
    y_phys_m: NDArray[np.float64]
    t_phys_s: NDArray[np.float64]
    x_outer_m: NDArray[np.float64]
    y_outer_m: NDArray[np.float64]
    t_outer_s: NDArray[np.float64]
    nx_outer: NDArray[np.float64]
    ny_outer: NDArray[np.float64]
    x_cool_m: NDArray[np.float64]
    y_cool_m: NDArray[np.float64]
    t_cool_s: NDArray[np.float64]
    nx_cool: NDArray[np.float64]
    ny_cool: NDArray[np.float64]


def _precompute_triangle_cdf(
    mesh_data: BladeMeshData,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """Return (nodes, cumulative_area_probs, triangles) for area-weighted mesh sampling."""
    nodes = np.asarray(mesh_data.nodes, dtype=np.float64)
    tris = np.asarray(mesh_data.triangles, dtype=np.intp)
    p0 = nodes[tris[:, 0]]
    p1 = nodes[tris[:, 1]]
    p2 = nodes[tris[:, 2]]
    areas = 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    )
    total_area = float(np.sum(areas))
    if total_area <= 0.0 or not np.isfinite(total_area):
        raise ValidationError("Mesh has non-positive or non-finite total triangle area")
    cdf = np.cumsum(areas / total_area)
    cdf[-1] = 1.0
    return nodes, cdf, tris


def _map_unit_samples_to_mesh(
    u_tri: NDArray[np.float64],
    u_r1: NDArray[np.float64],
    u_r2: NDArray[np.float64],
    u_t: NDArray[np.float64],
    nodes: NDArray[np.float64],
    cdf: NDArray[np.float64],
    tris: NDArray[np.intp],
    t_min_s: float,
    t_max_s: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Map 4D unit-cube samples in [0, 1)^4 to uniform (x_m, y_m, t_s) inside solid triangles."""
    tri_idx = np.searchsorted(cdf, u_tri, side="right")
    tri_idx = np.clip(tri_idx, 0, len(tris) - 1)
    r1 = np.sqrt(u_r1)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - u_r2)
    w2 = r1 * u_r2
    pts = (
        w0[:, None] * nodes[tris[tri_idx, 0]]
        + w1[:, None] * nodes[tris[tri_idx, 1]]
        + w2[:, None] * nodes[tris[tri_idx, 2]]
    )
    t_s = float(t_min_s) + u_t * (float(t_max_s) - float(t_min_s))
    return pts[:, 0], pts[:, 1], t_s


def _sample_boundary_edges(
    bgeom: BoundaryGeometry2D,
    mask: NDArray[np.bool_],
    n_points: int,
    t_min_s: float,
    t_max_s: float,
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Sample points along boundary edges weighted by edge length with outward normals."""
    idx_pool = np.where(mask)[0]
    if len(idx_pool) == 0 or n_points == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty
    lengths = bgeom.edge_lengths_m[idx_pool]
    probs = lengths / np.sum(lengths)
    chosen = rng.choice(idx_pool, size=n_points, replace=True, p=probs)
    xm = bgeom.midpoints_m[chosen, 0]
    ym = bgeom.midpoints_m[chosen, 1]
    ts = rng.uniform(float(t_min_s), float(t_max_s), size=n_points)
    nx = bgeom.outward_normals[chosen, 0]
    ny = bgeom.outward_normals[chosen, 1]
    return xm, ym, ts, nx, ny


def _deduplicate_points(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    t: NDArray[np.float64],
    *,
    tol: float = 1e-10,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Remove near-duplicate (x, y, t) points while preserving order."""
    if len(x) == 0:
        return x, y, t
    coords = np.column_stack([np.round(x / tol), np.round(y / tol), np.round(t / tol)])
    _, unique_idx = np.unique(coords, axis=0, return_index=True)
    unique_idx.sort()
    return x[unique_idx], y[unique_idx], t[unique_idx]


class UniformSampler:
    """Reproducible uniform space-time collocation and boundary sampler on a 2D mesh."""

    def __init__(
        self,
        mesh_data: BladeMeshData,
        *,
        n_interior: int = 1024,
        n_boundary_outer: int = 128,
        n_boundary_cooling: int = 128,
        seed: int = 42,
    ) -> None:
        if n_interior < 1:
            raise ValidationError("n_interior must be >= 1")
        if n_boundary_outer < 0 or n_boundary_cooling < 0:
            raise ValidationError("Boundary sample counts must be non-negative")
        self.mesh_data = mesh_data
        self.n_interior = int(n_interior)
        self.n_boundary_outer = int(n_boundary_outer)
        self.n_boundary_cooling = int(n_boundary_cooling)
        self.seed = int(seed)
        self._nodes, self._cdf, self._tris = _precompute_triangle_cdf(mesh_data)
        self._bgeom = extract_boundary_geometry(mesh_data)
        self._rng = np.random.default_rng(self.seed)

    def sample(self, *, t_min_s: float = 0.0, t_max_s: float = 20.0) -> CollocationBatch:
        """Sample a fresh uniform space-time collocation batch in [t_min_s, t_max_s]."""
        if t_max_s <= t_min_s or t_min_s < 0.0:
            raise ValidationError(f"Invalid time interval [{t_min_s}, {t_max_s}]")
        u = self._rng.random((self.n_interior, 4))
        xp, yp, tp = _map_unit_samples_to_mesh(
            u[:, 0],
            u[:, 1],
            u[:, 2],
            u[:, 3],
            self._nodes,
            self._cdf,
            self._tris,
            t_min_s,
            t_max_s,
        )
        xo, yo, to, nxo, nyo = _sample_boundary_edges(
            self._bgeom, self._bgeom.outer_mask, self.n_boundary_outer, t_min_s, t_max_s, self._rng
        )
        xc, yc, tc, nxc, nyc = _sample_boundary_edges(
            self._bgeom,
            self._bgeom.cooling_mask,
            self.n_boundary_cooling,
            t_min_s,
            t_max_s,
            self._rng,
        )
        return CollocationBatch(
            x_phys_m=xp,
            y_phys_m=yp,
            t_phys_s=tp,
            x_outer_m=xo,
            y_outer_m=yo,
            t_outer_s=to,
            nx_outer=nxo,
            ny_outer=nyo,
            x_cool_m=xc,
            y_cool_m=yc,
            t_cool_s=tc,
            nx_cool=nxc,
            ny_cool=nyc,
        )


class ResidualAdaptiveSampler:
    """Sobol-initialized, PDE-residual-adaptive collocation sampler with fixed budget.

    Algorithm:
      1. Initialize N0 interior points via 4D Sobol low-discrepancy sequence.
      2. Periodically generate a candidate pool of size `pool_multiplier * N0` (~20x).
      3. Evaluate |r_pde| (never FEM error!) on the candidate pool.
      4. Select top-q% highest-residual points, deduplicated, and mix with uniform points
         to prevent spatial/temporal collapse while keeping total budget fixed at N0.
    """

    def __init__(
        self,
        mesh_data: BladeMeshData,
        *,
        n_interior: int = 1024,
        n_boundary_outer: int = 128,
        n_boundary_cooling: int = 128,
        pool_multiplier: int = 20,
        top_fraction: float = 0.5,
        seed: int = 42,
    ) -> None:
        if n_interior < 1:
            raise ValidationError("n_interior must be >= 1")
        if pool_multiplier < 2:
            raise ValidationError("pool_multiplier must be >= 2")
        if not (0.0 < top_fraction < 1.0):
            raise ValidationError("top_fraction must lie strictly in (0, 1)")

        self.mesh_data = mesh_data
        self.n_interior = int(n_interior)
        self.n_boundary_outer = int(n_boundary_outer)
        self.n_boundary_cooling = int(n_boundary_cooling)
        self.pool_multiplier = int(pool_multiplier)
        self.top_fraction = float(top_fraction)
        self.seed = int(seed)

        self._nodes, self._cdf, self._tris = _precompute_triangle_cdf(mesh_data)
        self._bgeom = extract_boundary_geometry(mesh_data)
        self._rng = np.random.default_rng(self.seed)
        self._sobol = qmc.Sobol(d=4, scramble=True, seed=self.seed)

        self._active_x: NDArray[np.float64] | None = None
        self._active_y: NDArray[np.float64] | None = None
        self._active_t: NDArray[np.float64] | None = None

    def initialize(self, *, t_min_s: float = 0.0, t_max_s: float = 20.0) -> CollocationBatch:
        """Initialize active interior points with a 4D Sobol sequence."""
        if t_max_s <= t_min_s or t_min_s < 0.0:
            raise ValidationError(f"Invalid time interval [{t_min_s}, {t_max_s}]")
        u = self._sobol.random(self.n_interior)
        xp, yp, tp = _map_unit_samples_to_mesh(
            u[:, 0],
            u[:, 1],
            u[:, 2],
            u[:, 3],
            self._nodes,
            self._cdf,
            self._tris,
            t_min_s,
            t_max_s,
        )
        self._active_x, self._active_y, self._active_t = xp, yp, tp
        return self._build_batch(t_min_s=t_min_s, t_max_s=t_max_s)

    def _build_batch(self, *, t_min_s: float, t_max_s: float) -> CollocationBatch:
        assert (
            self._active_x is not None and self._active_y is not None and self._active_t is not None
        )
        xo, yo, to, nxo, nyo = _sample_boundary_edges(
            self._bgeom, self._bgeom.outer_mask, self.n_boundary_outer, t_min_s, t_max_s, self._rng
        )
        xc, yc, tc, nxc, nyc = _sample_boundary_edges(
            self._bgeom,
            self._bgeom.cooling_mask,
            self.n_boundary_cooling,
            t_min_s,
            t_max_s,
            self._rng,
        )
        return CollocationBatch(
            x_phys_m=self._active_x.copy(),
            y_phys_m=self._active_y.copy(),
            t_phys_s=self._active_t.copy(),
            x_outer_m=xo,
            y_outer_m=yo,
            t_outer_s=to,
            nx_outer=nxo,
            ny_outer=nyo,
            x_cool_m=xc,
            y_cool_m=yc,
            t_cool_s=tc,
            nx_cool=nxc,
            ny_cool=nyc,
        )

    def update_from_pde_residual(
        self,
        model: ThermalPINN2D,
        material: MaterialProperties,
        conditions: ThermalConditions,
        nondim: Nondimensionalizer,
        *,
        t_min_s: float = 0.0,
        t_max_s: float = 20.0,
        eval_chunk_size: int = 4096,
    ) -> tuple[CollocationBatch, dict[str, float]]:
        """Resample active interior points using |r_pde| on a large candidate pool."""
        if t_max_s <= t_min_s or t_min_s < 0.0:
            raise ValidationError(f"Invalid time interval [{t_min_s}, {t_max_s}]")

        n_pool = self.n_interior * self.pool_multiplier
        u_pool = self._rng.random((n_pool, 4))
        xc_m, yc_m, tc_s = _map_unit_samples_to_mesh(
            u_pool[:, 0],
            u_pool[:, 1],
            u_pool[:, 2],
            u_pool[:, 3],
            self._nodes,
            self._cdf,
            self._tris,
            t_min_s,
            t_max_s,
        )

        dev = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        alpha_star = diffusivity_ratio(material.alpha_m2_per_s, nondim.scales.alpha_ref_m2_per_s)
        Q_star = dimensionless_source(
            float(conditions.nominal_heat_source_W_per_m3),
            nondim.t_c,
            material.rho_kg_per_m3,
            material.cp_J_per_kgK,
            nondim.delta_T,
        )

        was_training = model.training
        model.eval()
        abs_res_chunks: list[NDArray[np.float64]] = []
        for start in range(0, n_pool, eval_chunk_size):
            end = min(start + eval_chunk_size, n_pool)
            xs, ys, ts = nondim.coords_to_dimless(xc_m[start:end], yc_m[start:end], tc_s[start:end])
            xt = torch.tensor(xs[:, None], dtype=dtype, device=dev, requires_grad=True)
            yt = torch.tensor(ys[:, None], dtype=dtype, device=dev, requires_grad=True)
            tt = torch.tensor(ts[:, None], dtype=dtype, device=dev, requires_grad=True)
            cvec = (
                encode_condition_vector(
                    conditions,
                    end - start,
                    dtype=dtype,
                    device=dev,
                    T_ref_K=nondim.T_ref,
                    delta_T_K=nondim.delta_T,
                    t_ref_s=conditions.domain.t_max_s,
                )
                if model.config.use_condition_inputs
                else None
            )
            _, _, _, dth_dt, d2x, d2y = model.forward_with_derivatives(xt, yt, tt, cond_vec=cvec)
            r_pde = dth_dt - alpha_star * (d2x + d2y) - Q_star
            abs_res_chunks.append(
                torch.abs(r_pde).detach().cpu().numpy().ravel().astype(np.float64)
            )
        if was_training:
            model.train()

        abs_res = np.concatenate(abs_res_chunks)
        if not np.all(np.isfinite(abs_res)):
            raise ValidationError("Non-finite PDE residuals encountered during adaptive sampling")

        n_top = max(1, int(round(self.top_fraction * self.n_interior)))
        top_order = np.argsort(abs_res)[::-1]
        # Take extra candidates before deduplication so we can still fill n_top unique points
        cand_idx = top_order[: min(n_pool, n_top * 2)]
        top_x, top_y, top_t = _deduplicate_points(xc_m[cand_idx], yc_m[cand_idx], tc_s[cand_idx])
        top_x, top_y, top_t = top_x[:n_top], top_y[:n_top], top_t[:n_top]

        n_uniform = self.n_interior - len(top_x)
        u_unif = self._rng.random((n_uniform, 4))
        ux, uy, ut = _map_unit_samples_to_mesh(
            u_unif[:, 0],
            u_unif[:, 1],
            u_unif[:, 2],
            u_unif[:, 3],
            self._nodes,
            self._cdf,
            self._tris,
            t_min_s,
            t_max_s,
        )

        self._active_x = np.concatenate([top_x, ux])
        self._active_y = np.concatenate([top_y, uy])
        self._active_t = np.concatenate([top_t, ut])

        stats = {
            "pool_size": float(n_pool),
            "pool_mean_abs_res": float(np.mean(abs_res)),
            "pool_max_abs_res": float(np.max(abs_res)),
            "n_adaptive_selected": float(len(top_x)),
            "n_uniform_mixed": float(n_uniform),
        }
        return self._build_batch(t_min_s=t_min_s, t_max_s=t_max_s), stats

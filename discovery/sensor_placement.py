"""Optimal thermal sensor placement using ensemble variance and covariance reduction.

Implements Module 3 (sensor placement / experimental design) for AeroTwin by
selecting sensor locations greedily from predictive ensemble outputs:

- Computes ensemble temperature variance and low-rank ensemble covariance
  across candidate coordinates or structured 2D/spatiotemporal grids.
- Excludes hole interiors and enforces configurable hole-wall and outer-wall
  clearances (from explicit circular/cylindrical cooling holes, masks, or
  signed-distance fields).
- Maintains a configurable minimum Euclidean spacing between selected sensors
  (and any pre-existing sensors).
- Applies exact ensemble-space covariance reduction (Schur complement /
  square-root Kalman update) after each placed sensor so subsequent sensors
  target remaining unexplained variance across the domain.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from discovery.uncertainty import validate_ensemble_predictions

_EPS = 1e-12


@dataclass(frozen=True)
class CoolingHole:
    """Circular cooling hole in the 2D blade section plane (SI meters)."""

    x_m: float
    y_m: float
    radius_m: float

    def __post_init__(self) -> None:
        x_val = float(self.x_m)
        y_val = float(self.y_m)
        r_val = float(self.radius_m)
        if not (math.isfinite(x_val) and math.isfinite(y_val) and math.isfinite(r_val)):
            raise ValueError("CoolingHole coordinates and radius_m must be finite")
        if r_val <= 0.0:
            raise ValueError(f"CoolingHole radius_m must be strictly positive, got {r_val}")
        object.__setattr__(self, "x_m", x_val)
        object.__setattr__(self, "y_m", y_val)
        object.__setattr__(self, "radius_m", r_val)

    @classmethod
    def from_any(cls, hole: Any) -> CoolingHole:
        """Coerce a CoolingHole, mapping, or (x_m, y_m, radius_m) sequence."""
        if isinstance(hole, cls):
            return hole
        if isinstance(hole, Mapping):
            x_key = next((k for k in ("x_m", "cx_m", "cx", "x") if k in hole), None)
            y_key = next((k for k in ("y_m", "cy_m", "cy", "y") if k in hole), None)
            r_key = next((k for k in ("radius_m", "r_m", "r", "radius") if k in hole), None)
            if x_key is None or y_key is None or r_key is None:
                raise ValueError(
                    "Hole mapping must contain x/cx/x_m, y/cy/y_m, and radius/r/radius_m"
                )
            return cls(
                x_m=float(hole[x_key]),
                y_m=float(hole[y_key]),
                radius_m=float(hole[r_key]),
            )
        if isinstance(hole, Sequence) and not isinstance(hole, (str, bytes)) and len(hole) == 3:
            return cls(x_m=float(hole[0]), y_m=float(hole[1]), radius_m=float(hole[2]))
        raise TypeError(f"Unsupported hole specification: {hole!r}")

    def wall_distance(
        self, x_m: NDArray[np.float64], y_m: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Signed radial distance to the hole wall (negative inside hole, 0 on wall)."""
        return np.hypot(x_m - self.x_m, y_m - self.y_m) - self.radius_m


@dataclass(frozen=True)
class RecommendedSensor:
    """Single greedily recommended sensor placement and diagnostic metrics."""

    rank: int
    candidate_index: int
    x_m: float
    y_m: float
    prior_std_K: float
    prior_variance_K2: float
    posterior_std_before_K: float
    posterior_variance_before_K2: float
    marginal_variance_reduction_K2: float
    min_distance_to_hole_wall_m: float | None = None
    min_distance_to_existing_sensor_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommended sensor metadata to a JSON-compatible dictionary."""
        return {
            "rank": self.rank,
            "candidate_index": self.candidate_index,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "prior_std_K": self.prior_std_K,
            "prior_variance_K2": self.prior_variance_K2,
            "posterior_std_before_K": self.posterior_std_before_K,
            "posterior_variance_before_K2": self.posterior_variance_before_K2,
            "marginal_variance_reduction_K2": self.marginal_variance_reduction_K2,
            "min_distance_to_hole_wall_m": self.min_distance_to_hole_wall_m,
            "min_distance_to_existing_sensor_m": self.min_distance_to_existing_sensor_m,
        }


@dataclass(frozen=True)
class SensorPlacementResult:
    """Output of greedy covariance-reduction thermal sensor placement."""

    sensors: tuple[RecommendedSensor, ...]
    selected_indices: NDArray[np.intp]
    selected_coordinates_m: NDArray[np.float64]
    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    prior_variance_K2: NDArray[np.float64]
    posterior_variance_K2: NDArray[np.float64]
    prior_std_K: NDArray[np.float64]
    posterior_std_K: NDArray[np.float64]
    feasible_mask: NDArray[np.bool_]
    total_prior_variance_K2: float
    total_posterior_variance_K2: float
    variance_reduction_ratio: float
    criterion: str
    min_distance_m: float
    hole_clearance_m: float
    noise_std_K: float
    units: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize sensor placement summary to a JSON-compatible dictionary."""
        return {
            "n_selected": len(self.sensors),
            "criterion": self.criterion,
            "min_distance_m": self.min_distance_m,
            "hole_clearance_m": self.hole_clearance_m,
            "noise_std_K": self.noise_std_K,
            "total_prior_variance_K2": self.total_prior_variance_K2,
            "total_posterior_variance_K2": self.total_posterior_variance_K2,
            "variance_reduction_ratio": self.variance_reduction_ratio,
            "feasible_count": int(np.sum(self.feasible_mask)),
            "selected_indices": self.selected_indices.tolist(),
            "sensors": [s.to_dict() for s in self.sensors],
            "units": dict(self.units),
        }

    def to_observation_coordinates(
        self, t_s: float | Sequence[float] | NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Expand selected (x_m, y_m) locations over time(s) into 1D query vectors."""
        t_arr = np.atleast_1d(np.asarray(t_s, dtype=np.float64)).ravel()
        if t_arr.size == 0 or not np.all(np.isfinite(t_arr)):
            raise ValueError("t_s must be finite and non-empty")
        n_loc = self.x_m.size
        n_time = t_arr.size
        x_out = np.tile(self.x_m, n_time)
        y_out = np.tile(self.y_m, n_time)
        t_out = np.repeat(t_arr, n_loc)
        return x_out, y_out, t_out


def _coerce_predictions_and_coordinates(
    predictions: Any,
    x_m: Any | None,
    y_m: Any | None,
    grid: Any | None,
    *,
    time_index: int | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]:
    """Normalize pointwise/grid ensemble predictions into (K, Nt, N) and flat (x_m, y_m)."""
    raw = validate_ensemble_predictions(predictions)
    n_members = raw.shape[0]

    if grid is not None:
        gx = np.asarray(grid.x_m, dtype=np.float64)
        gy = np.asarray(grid.y_m, dtype=np.float64)
        if gx.ndim != 1 or gy.ndim != 1:
            raise ValueError("grid.x_m and grid.y_m must be 1D coordinate axes")
        spatial_shape = (gy.size, gx.size)
        yy, xx = np.meshgrid(gy, gx, indexing="ij")
        x_flat = xx.ravel()
        y_flat = yy.ravel()

        if raw.ndim == 3:
            if raw.shape[1:] != spatial_shape:
                raise ValueError(
                    f"3D predictions shape {raw.shape} does not match grid "
                    f"(K, {gy.size}, {gx.size})"
                )
            arr_3d = raw.reshape(n_members, 1, x_flat.size)
        elif raw.ndim == 4:
            if raw.shape[2:] != spatial_shape:
                raise ValueError(
                    f"4D predictions shape {raw.shape} does not match grid "
                    f"(K, Nt, {gy.size}, {gx.size})"
                )
            if time_index is not None:
                arr_3d = raw[:, int(time_index), :, :].reshape(n_members, 1, x_flat.size)
            else:
                arr_3d = raw.reshape(n_members, raw.shape[1], x_flat.size)
        else:
            raise ValueError(
                f"With grid provided, predictions must be 3D or 4D, got shape {raw.shape}"
            )
        return arr_3d, x_flat, y_flat, spatial_shape

    if x_m is None or y_m is None:
        raise ValueError("x_m and y_m must be provided when grid is None")

    x_arr = np.asarray(x_m, dtype=np.float64)
    y_arr = np.asarray(y_m, dtype=np.float64)
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("Candidate coordinates x_m and y_m must be finite")

    if raw.ndim == 2:
        if x_arr.shape != y_arr.shape or x_arr.size != raw.shape[1]:
            raise ValueError(
                f"x_m {x_arr.shape} and y_m {y_arr.shape} must match size {raw.shape[1]}"
            )
        spatial_shape = x_arr.shape
        return (
            raw.reshape(n_members, 1, x_arr.size),
            x_arr.ravel(),
            y_arr.ravel(),
            spatial_shape,
        )

    if raw.ndim == 3:
        # Either (K, Ny, Nx) with 1D axes (Nx,), (Ny,) or (K, Nt, N) with 1D vectors (N,)
        if x_arr.ndim == 1 and y_arr.ndim == 1 and raw.shape[1:] == (y_arr.size, x_arr.size):
            spatial_shape = (y_arr.size, x_arr.size)
            yy, xx = np.meshgrid(y_arr, x_arr, indexing="ij")
            return raw.reshape(n_members, 1, xx.size), xx.ravel(), yy.ravel(), spatial_shape
        if x_arr.shape == y_arr.shape and x_arr.size == raw.shape[2]:
            spatial_shape = x_arr.shape
            if time_index is not None:
                arr_3d = raw[:, int(time_index), :].reshape(n_members, 1, x_arr.size)
            else:
                arr_3d = raw
            return arr_3d, x_arr.ravel(), y_arr.ravel(), spatial_shape
        raise ValueError(
            f"3D predictions shape {raw.shape} incompatible with "
            f"x_m {x_arr.shape}, y_m {y_arr.shape}"
        )

    if raw.ndim == 4:
        if x_arr.ndim == 1 and y_arr.ndim == 1 and raw.shape[2:] == (y_arr.size, x_arr.size):
            spatial_shape = (y_arr.size, x_arr.size)
            yy, xx = np.meshgrid(y_arr, x_arr, indexing="ij")
            if time_index is not None:
                arr_3d = raw[:, int(time_index), :, :].reshape(n_members, 1, xx.size)
            else:
                arr_3d = raw.reshape(n_members, raw.shape[1], xx.size)
            return arr_3d, xx.ravel(), yy.ravel(), spatial_shape
        if x_arr.shape == y_arr.shape and x_arr.shape == raw.shape[2:]:
            spatial_shape = x_arr.shape
            if time_index is not None:
                arr_3d = raw[:, int(time_index), :, :].reshape(n_members, 1, x_arr.size)
            else:
                arr_3d = raw.reshape(n_members, raw.shape[1], x_arr.size)
            return arr_3d, x_arr.ravel(), y_arr.ravel(), spatial_shape
        raise ValueError(
            f"4D predictions shape {raw.shape} incompatible with "
            f"x_m {x_arr.shape}, y_m {y_arr.shape}"
        )

    raise ValueError(f"Unsupported predictions ndim={raw.ndim}; expected 2D, 3D, or 4D")


def _compute_feasibility_and_hole_distances(
    x_flat: NDArray[np.float64],
    y_flat: NDArray[np.float64],
    spatial_shape: tuple[int, ...],
    *,
    holes: Sequence[Any] | None,
    hole_clearance_m: float,
    hole_mask: Any | None,
    solid_mask: Any | None,
    signed_distance_m: Any | None,
    domain: Any | None,
    wall_clearance_m: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64] | None]:
    """Build boolean candidate feasibility mask avoiding hole walls and boundaries."""
    n_pts = x_flat.size
    feasible = np.ones(n_pts, dtype=bool)
    min_hole_wall_dist = np.full(n_pts, np.inf, dtype=np.float64)
    has_hole_geometry = False

    if holes is not None and len(holes) > 0:
        has_hole_geometry = True
        parsed_holes = [CoolingHole.from_any(h) for h in holes]
        for hole in parsed_holes:
            d_wall = hole.wall_distance(x_flat, y_flat)
            min_hole_wall_dist = np.minimum(min_hole_wall_dist, d_wall)
            feasible &= d_wall > (hole_clearance_m + _EPS)

    if hole_mask is not None:
        hmask = np.asarray(hole_mask, dtype=bool)
        if hmask.shape not in {(n_pts,), spatial_shape}:
            raise ValueError(
                f"hole_mask shape {hmask.shape} must match {spatial_shape} or ({n_pts},)"
            )
        hmask_flat = hmask.ravel()
        feasible &= ~hmask_flat
        if np.any(hmask_flat):
            has_hole_geometry = True
            coords = np.column_stack((x_flat, y_flat))
            hole_tree = cKDTree(coords[hmask_flat])
            d_to_mask, _ = hole_tree.query(coords, k=1)
            min_hole_wall_dist = np.minimum(min_hole_wall_dist, d_to_mask)
            if hole_clearance_m > 0.0:
                feasible &= d_to_mask > (hole_clearance_m + _EPS)

    if solid_mask is not None:
        smask = np.asarray(solid_mask, dtype=bool)
        if smask.shape not in {(n_pts,), spatial_shape}:
            raise ValueError(
                f"solid_mask shape {smask.shape} must match {spatial_shape} or ({n_pts},)"
            )
        smask_flat = smask.ravel()
        feasible &= smask_flat
        non_solid = ~smask_flat
        if np.any(non_solid):
            has_hole_geometry = True
            coords = np.column_stack((x_flat, y_flat))
            wall_tree = cKDTree(coords[non_solid])
            d_to_non_solid, _ = wall_tree.query(coords, k=1)
            min_hole_wall_dist = np.minimum(min_hole_wall_dist, d_to_non_solid)
            if hole_clearance_m > 0.0:
                feasible &= d_to_non_solid > (hole_clearance_m + _EPS)

    if signed_distance_m is not None:
        sdf = np.asarray(signed_distance_m, dtype=np.float64)
        if sdf.shape not in {(n_pts,), spatial_shape}:
            raise ValueError(
                f"signed_distance_m shape {sdf.shape} must match {spatial_shape} or ({n_pts},)"
            )
        sdf_flat = sdf.ravel()
        if not np.all(np.isfinite(sdf_flat)):
            raise ValueError("signed_distance_m contains NaN or Inf values")
        has_hole_geometry = True
        min_hole_wall_dist = np.minimum(min_hole_wall_dist, sdf_flat)
        feasible &= sdf_flat > (hole_clearance_m + _EPS)

    if wall_clearance_m > 0.0:
        if domain is not None:
            x_min, x_max = 0.0, float(domain.Lx_m)
            y_min, y_max = 0.0, float(domain.Ly_m)
        else:
            x_min, x_max = float(np.min(x_flat)), float(np.max(x_flat))
            y_min, y_max = float(np.min(y_flat)), float(np.max(y_flat))
        d_outer = np.minimum.reduce(
            [x_flat - x_min, x_max - x_flat, y_flat - y_min, y_max - y_flat]
        )
        feasible &= d_outer >= (wall_clearance_m - _EPS)

    return feasible, (min_hole_wall_dist if has_hole_geometry else None)


def _schur_update_factor(
    factor: NDArray[np.float64],
    selected_idx: int,
    noise_var_K2: float,
) -> None:
    """Apply exact rank-1 Potter / Whitaker-Hamill covariance reduction in-place.

    Given ``factor`` L of shape ``(K, N)`` where ``P = L^T L``, updates ``L`` in
    place so ``P_new = P - P[:, idx] @ P[idx, :] / (P[idx, idx] + noise_var_K2)``.
    Works uniformly for both ``noise_var_K2 == 0`` and ``noise_var_K2 > 0``.
    """
    col = factor[:, selected_idx].copy()
    prior_var = float(np.dot(col, col))
    denom = prior_var + noise_var_K2
    if prior_var <= 1e-30 or denom <= 1e-30:
        return
    beta = 1.0 / (denom + math.sqrt(max(noise_var_K2 * denom, 0.0)))
    proj = col @ factor  # shape (N,)
    factor -= beta * np.outer(col, proj)


def _apply_existing_sensor_spacing(
    feasible: NDArray[np.bool_],
    coords: NDArray[np.float64],
    existing_sensors_m: Any | None,
    min_distance_m: float,
) -> NDArray[np.float64] | None:
    """Enforce min_distance_m around existing sensors and return their coordinates."""
    if existing_sensors_m is None:
        return None
    existing = np.asarray(existing_sensors_m, dtype=np.float64)
    if existing.size == 0:
        return None
    if existing.ndim != 2 or existing.shape[1] != 2 or not np.all(np.isfinite(existing)):
        raise ValueError("existing_sensors_m must have finite shape (M0, 2)")
    if min_distance_m > 0.0:
        tree = cKDTree(existing)
        d_existing, _ = tree.query(coords, k=1)
        feasible &= d_existing >= (min_distance_m - _EPS)
    return existing


def _score_candidates(
    factors: NDArray[np.float64],
    feasible: NDArray[np.bool_],
    noise_var_K2: float,
    criterion: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-candidate posterior variance and selection score across time slices."""
    # factors shape: (Nt, K, N)
    n_time, _, n_pts = factors.shape
    per_t_var = np.sum(factors * factors, axis=1)  # (Nt, N)
    posterior_var = np.mean(per_t_var, axis=0)  # (N,)

    if criterion == "variance":
        scores = posterior_var.copy()
    elif criterion == "mutual_information":
        if noise_var_K2 <= 0.0:
            scores = posterior_var.copy()
        else:
            scores = 0.5 * np.mean(np.log1p(per_t_var / noise_var_K2), axis=0)
    elif criterion == "trace_reduction":
        scores = np.zeros(n_pts, dtype=np.float64)
        feasible_idx = np.flatnonzero(feasible)
        if feasible_idx.size > 0:
            for t_idx in range(n_time):
                f_t = factors[t_idx]  # (K, N)
                cand_cols = f_t[:, feasible_idx]  # (K, M)
                # P[:, idx]^T P[:, idx] = ||f_t^T cand_cols||_2^2 per candidate
                gram = f_t.T @ cand_cols  # (N, M)
                col_norm_sq = np.sum(gram * gram, axis=0)  # (M,)
                denom = per_t_var[t_idx, feasible_idx] + noise_var_K2
                valid = denom > 1e-30
                delta_t = np.zeros(feasible_idx.size, dtype=np.float64)
                delta_t[valid] = col_norm_sq[valid] / denom[valid]
                scores[feasible_idx] += delta_t / float(n_time)
    else:
        raise ValueError(
            f"Unsupported criterion {criterion!r}; expected 'variance', 'trace_reduction', "
            "or 'mutual_information'"
        )
    return posterior_var, scores


def recommend_sensors(
    predictions: Any,
    x_m: Any | None = None,
    y_m: Any | None = None,
    *,
    n_sensors: int = 5,
    grid: Any | None = None,
    holes: Sequence[Any] | None = None,
    hole_clearance_m: float = 0.0,
    hole_mask: Any | None = None,
    solid_mask: Any | None = None,
    signed_distance_m: Any | None = None,
    domain: Any | None = None,
    wall_clearance_m: float = 0.0,
    min_distance_m: float = 0.0,
    noise_std_K: float = 1e-3,
    criterion: str = "variance",
    time_index: int | None = None,
    existing_sensors_m: Any | None = None,
    ddof: int = 1,
    allow_partial: bool = False,
) -> SensorPlacementResult:
    """Recommend sensor locations greedily from ensemble variance & covariance reduction.

    At each step, picks the feasible candidate location maximizing the posterior
    ensemble temperature variance (or trace reduction / mutual information),
    avoiding hole interiors/walls and maintaining ``min_distance_m`` spacing,
    then updates the ensemble covariance factor via exact Schur complement
    reduction.
    """
    if criterion not in {"variance", "trace_reduction", "mutual_information"}:
        raise ValueError(
            f"Unsupported criterion {criterion!r}; expected 'variance', 'trace_reduction', "
            "or 'mutual_information'"
        )
    arr_3d, x_flat, y_flat, spatial_shape = _coerce_predictions_and_coordinates(
        predictions, x_m, y_m, grid, time_index=time_index
    )
    return _run_greedy_selection_loop(
        arr_3d,
        x_flat,
        y_flat,
        spatial_shape,
        n_sensors=n_sensors,
        holes=holes,
        hole_clearance_m=hole_clearance_m,
        hole_mask=hole_mask,
        solid_mask=solid_mask,
        signed_distance_m=signed_distance_m,
        domain=domain,
        wall_clearance_m=wall_clearance_m,
        min_distance_m=min_distance_m,
        noise_std_K=noise_std_K,
        strategy=criterion,
        existing_sensors_m=existing_sensors_m,
        ddof=ddof,
        allow_partial=allow_partial,
        seed=0,
    )


def _kalman_scalar_update(
    mean_vec: NDArray[np.float64],
    factor: NDArray[np.float64],
    selected_idx: int,
    observed_val: float,
    noise_var_K2: float,
) -> None:
    """Apply exact rank-1 sequential Kalman mean and square-root covariance update."""
    col = factor[:, selected_idx].copy()
    prior_var = float(np.dot(col, col))
    denom = prior_var + noise_var_K2
    if prior_var <= 1e-30 or denom <= 1e-30:
        return
    innovation = float(observed_val) - float(mean_vec[selected_idx])
    cross_cov = col @ factor  # P[idx, :] = L^T col, shape (N,)
    mean_vec += (innovation / denom) * cross_cov
    beta = 1.0 / (denom + math.sqrt(max(noise_var_K2 * denom, 0.0)))
    factor -= beta * np.outer(col, cross_cov)


def _min_distance_to_coords(
    point_xy: NDArray[np.float64],
    reference_list: list[NDArray[np.float64]],
    existing_coords: NDArray[np.float64] | None,
) -> float | None:
    dists: list[float] = []
    if reference_list:
        prev = np.vstack(reference_list)
        dists.append(float(np.min(np.hypot(prev[:, 0] - point_xy[0], prev[:, 1] - point_xy[1]))))
    if existing_coords is not None and existing_coords.size > 0:
        dists.append(
            float(
                np.min(
                    np.hypot(
                        existing_coords[:, 0] - point_xy[0],
                        existing_coords[:, 1] - point_xy[1],
                    )
                )
            )
        )
    return min(dists) if dists else None


def _run_greedy_selection_loop(
    arr_3d: NDArray[np.float64],
    x_flat: NDArray[np.float64],
    y_flat: NDArray[np.float64],
    spatial_shape: tuple[int, ...],
    *,
    n_sensors: int,
    holes: Sequence[Any] | None,
    hole_clearance_m: float,
    hole_mask: Any | None,
    solid_mask: Any | None,
    signed_distance_m: Any | None,
    domain: Any | None,
    wall_clearance_m: float,
    min_distance_m: float,
    noise_std_K: float,
    strategy: str,
    existing_sensors_m: Any | None,
    ddof: int,
    allow_partial: bool,
    seed: int,
) -> SensorPlacementResult:
    """Shared greedy placement engine for variance-CR, baselines, and random placement."""
    n_target = int(n_sensors)
    if n_target <= 0:
        raise ValueError(f"n_sensors must be a positive integer, got {n_sensors}")

    hole_clr = float(hole_clearance_m)
    wall_clr = float(wall_clearance_m)
    min_dist = float(min_distance_m)
    obs_noise = float(noise_std_K)
    if not math.isfinite(hole_clr) or hole_clr < 0.0:
        raise ValueError(
            f"hole_clearance_m must be finite and non-negative, got {hole_clearance_m}"
        )
    if not math.isfinite(wall_clr) or wall_clr < 0.0:
        raise ValueError(
            f"wall_clearance_m must be finite and non-negative, got {wall_clearance_m}"
        )
    if not math.isfinite(min_dist) or min_dist < 0.0:
        raise ValueError(f"min_distance_m must be finite and non-negative, got {min_distance_m}")
    if not math.isfinite(obs_noise) or obs_noise < 0.0:
        raise ValueError(f"noise_std_K must be finite and non-negative, got {noise_std_K}")

    n_members, n_time, n_pts = arr_3d.shape
    if int(ddof) < 0 or int(ddof) >= n_members:
        raise ValueError(f"ddof must satisfy 0 <= ddof < n_members ({n_members}), got {ddof}")

    valid_strategies = {
        "variance",
        "trace_reduction",
        "mutual_information",
        "top_variance",
        "maximin",
        "uniform_grid",
        "random",
    }
    if strategy not in valid_strategies:
        raise ValueError(
            f"Unsupported strategy {strategy!r}; expected one of {sorted(valid_strategies)}"
        )

    feasible, min_hole_wall_dist = _compute_feasibility_and_hole_distances(
        x_flat,
        y_flat,
        spatial_shape,
        holes=holes,
        hole_clearance_m=hole_clr,
        hole_mask=hole_mask,
        solid_mask=solid_mask,
        signed_distance_m=signed_distance_m,
        domain=domain,
        wall_clearance_m=wall_clr,
    )
    initial_feasible = feasible.copy()
    coords = np.column_stack((x_flat, y_flat))
    existing_coords = _apply_existing_sensor_spacing(feasible, coords, existing_sensors_m, min_dist)

    if int(np.sum(feasible)) == 0:
        raise ValueError("No feasible candidate sensor locations remain after constraints")
    if not allow_partial and int(np.sum(feasible)) < n_target:
        raise ValueError(
            f"Only {int(np.sum(feasible))} feasible candidate locations remain, "
            f"cannot select n_sensors={n_target}"
        )

    centered = arr_3d - np.mean(arr_3d, axis=0, keepdims=True)
    scale = 1.0 / math.sqrt(float(n_members - int(ddof)))
    factors = np.transpose(centered * scale, (1, 0, 2)).copy()  # (Nt, K, N)
    prior_var_flat = np.mean(np.sum(factors * factors, axis=1), axis=0)
    noise_var_K2 = obs_noise**2

    if existing_coords is not None:
        cand_tree = cKDTree(coords)
        dists, nearest_idx = cand_tree.query(existing_coords, k=1)
        for dist_val, c_idx in zip(dists, nearest_idx, strict=True):
            if dist_val <= _EPS:
                for t_idx in range(n_time):
                    _schur_update_factor(factors[t_idx], int(c_idx), noise_var_K2)

    rng = np.random.default_rng(int(seed))
    grid_targets: list[NDArray[np.float64]] = []
    if strategy == "uniform_grid":
        feas_coords = coords[feasible]
        x_lo, y_lo = np.min(feas_coords, axis=0)
        x_hi, y_hi = np.max(feas_coords, axis=0)
        span_x = max(float(x_hi - x_lo), 1e-6)
        span_y = max(float(y_hi - y_lo), 1e-6)
        nx_lat = max(1, min(n_target, round(math.sqrt(n_target * span_x / span_y))))
        ny_lat = max(1, math.ceil(n_target / nx_lat))
        gx_lat = np.linspace(x_lo, x_hi, nx_lat) if nx_lat > 1 else np.array([(x_lo + x_hi) * 0.5])
        gy_lat = np.linspace(y_lo, y_hi, ny_lat) if ny_lat > 1 else np.array([(y_lo + y_hi) * 0.5])
        yy_l, xx_l = np.meshgrid(gy_lat, gx_lat, indexing="ij")
        grid_targets = [
            np.array([float(px), float(py)])
            for px, py in zip(xx_l.ravel(), yy_l.ravel(), strict=True)
        ]

    selected_indices_list: list[int] = []
    selected_point_list: list[NDArray[np.float64]] = []
    selected_sensors: list[RecommendedSensor] = []

    for step in range(n_target):
        feasible_idx = np.flatnonzero(feasible)
        if feasible_idx.size == 0:
            if allow_partial:
                break
            raise ValueError(
                f"Feasible candidates exhausted at step {step + 1}/{n_target} "
                f"(min_distance_m={min_dist})"
            )

        current_var = np.mean(np.sum(factors * factors, axis=1), axis=0)
        if strategy in {"variance", "trace_reduction", "mutual_information"}:
            current_var, scores = _score_candidates(factors, feasible, noise_var_K2, strategy)
            best_idx = int(feasible_idx[int(np.argmax(scores[feasible_idx]))])
        elif strategy == "top_variance":
            best_idx = int(feasible_idx[int(np.argmax(prior_var_flat[feasible_idx]))])
        elif strategy == "random":
            best_idx = int(rng.choice(feasible_idx))
        elif strategy == "maximin":
            ref_pts = list(selected_point_list)
            if existing_coords is not None:
                ref_pts.extend(existing_coords)
            if not ref_pts:
                centroid = np.mean(coords[feasible_idx], axis=0)
                d_cent = np.hypot(
                    coords[feasible_idx, 0] - centroid[0],
                    coords[feasible_idx, 1] - centroid[1],
                )
                best_idx = int(feasible_idx[int(np.argmin(d_cent))])
            else:
                ref_arr = np.vstack(ref_pts)
                tree = cKDTree(ref_arr)
                d_nearest, _ = tree.query(coords[feasible_idx], k=1)
                best_idx = int(feasible_idx[int(np.argmax(d_nearest))])
        else:  # uniform_grid
            target = (
                grid_targets[step]
                if step < len(grid_targets)
                else np.mean(coords[feasible_idx], axis=0)
            )
            d_target = np.hypot(
                coords[feasible_idx, 0] - target[0],
                coords[feasible_idx, 1] - target[1],
            )
            best_idx = int(feasible_idx[int(np.argmin(d_target))])

        total_before = float(np.sum(current_var))
        post_var_before = float(current_var[best_idx])
        prior_var_val = float(prior_var_flat[best_idx])
        dist_to_existing = _min_distance_to_coords(
            coords[best_idx], selected_point_list, existing_coords
        )

        for t_idx in range(n_time):
            _schur_update_factor(factors[t_idx], best_idx, noise_var_K2)

        after_var = np.mean(np.sum(factors * factors, axis=1), axis=0)
        total_after = float(np.sum(after_var))
        marginal_reduction = max(total_before - total_after, 0.0)

        hole_dist_val = None if min_hole_wall_dist is None else float(min_hole_wall_dist[best_idx])
        selected_sensors.append(
            RecommendedSensor(
                rank=step + 1,
                candidate_index=best_idx,
                x_m=float(x_flat[best_idx]),
                y_m=float(y_flat[best_idx]),
                prior_std_K=math.sqrt(max(prior_var_val, 0.0)),
                prior_variance_K2=prior_var_val,
                posterior_std_before_K=math.sqrt(max(post_var_before, 0.0)),
                posterior_variance_before_K2=post_var_before,
                marginal_variance_reduction_K2=marginal_reduction,
                min_distance_to_hole_wall_m=hole_dist_val,
                min_distance_to_existing_sensor_m=dist_to_existing,
            )
        )
        selected_indices_list.append(best_idx)
        selected_point_list.append(coords[best_idx])

        feasible[best_idx] = False
        if min_dist > 0.0:
            d_from_selected = np.hypot(x_flat - x_flat[best_idx], y_flat - y_flat[best_idx])
            feasible &= d_from_selected >= (min_dist - _EPS)

    final_var_flat = np.mean(np.sum(factors * factors, axis=1), axis=0)
    total_prior = float(np.sum(prior_var_flat))
    total_posterior = float(np.sum(final_var_flat))
    reduction_ratio = 0.0 if total_prior <= 1e-30 else max(0.0, 1.0 - total_posterior / total_prior)

    selected_idx_arr = np.asarray(selected_indices_list, dtype=np.intp)
    selected_coords_arr = (
        coords[selected_idx_arr]
        if selected_idx_arr.size > 0
        else np.empty((0, 2), dtype=np.float64)
    )
    prior_var_shaped = prior_var_flat.reshape(spatial_shape)
    post_var_shaped = final_var_flat.reshape(spatial_shape)

    return SensorPlacementResult(
        sensors=tuple(selected_sensors),
        selected_indices=selected_idx_arr,
        selected_coordinates_m=selected_coords_arr,
        x_m=selected_coords_arr[:, 0].copy(),
        y_m=selected_coords_arr[:, 1].copy(),
        prior_variance_K2=prior_var_shaped,
        posterior_variance_K2=post_var_shaped,
        prior_std_K=np.sqrt(np.maximum(prior_var_shaped, 0.0)),
        posterior_std_K=np.sqrt(np.maximum(post_var_shaped, 0.0)),
        feasible_mask=initial_feasible.reshape(spatial_shape),
        total_prior_variance_K2=total_prior,
        total_posterior_variance_K2=total_posterior,
        variance_reduction_ratio=reduction_ratio,
        criterion=strategy,
        min_distance_m=min_dist,
        hole_clearance_m=hole_clr,
        noise_std_K=obs_noise,
        units={"coordinates": "m", "std": "K", "variance": "K^2"},
    )


class EnsembleSensorPlacer:
    """Configurable greedy ensemble sensor placement recommender for AeroTwin."""

    def __init__(
        self,
        *,
        holes: Sequence[Any] | None = None,
        hole_clearance_m: float = 0.0,
        wall_clearance_m: float = 0.0,
        min_distance_m: float = 0.0,
        noise_std_K: float = 1e-3,
        criterion: str = "variance",
        ddof: int = 1,
    ) -> None:
        self.holes = None if holes is None else tuple(CoolingHole.from_any(h) for h in holes)
        self.hole_clearance_m = float(hole_clearance_m)
        self.wall_clearance_m = float(wall_clearance_m)
        self.min_distance_m = float(min_distance_m)
        self.noise_std_K = float(noise_std_K)
        self.criterion = str(criterion)
        self.ddof = int(ddof)

    def recommend(
        self,
        predictions: Any,
        x_m: Any | None = None,
        y_m: Any | None = None,
        *,
        n_sensors: int = 5,
        grid: Any | None = None,
        hole_mask: Any | None = None,
        solid_mask: Any | None = None,
        signed_distance_m: Any | None = None,
        domain: Any | None = None,
        time_index: int | None = None,
        existing_sensors_m: Any | None = None,
        allow_partial: bool = False,
    ) -> SensorPlacementResult:
        """Recommend sensor coordinates from synthetic or evaluated ensemble predictions."""
        return recommend_sensors(
            predictions,
            x_m,
            y_m,
            n_sensors=n_sensors,
            grid=grid,
            holes=self.holes,
            hole_clearance_m=self.hole_clearance_m,
            hole_mask=hole_mask,
            solid_mask=solid_mask,
            signed_distance_m=signed_distance_m,
            domain=domain,
            wall_clearance_m=self.wall_clearance_m,
            min_distance_m=self.min_distance_m,
            noise_std_K=self.noise_std_K,
            criterion=self.criterion,
            time_index=time_index,
            existing_sensors_m=existing_sensors_m,
            ddof=self.ddof,
            allow_partial=allow_partial,
        )

    def recommend_from_field_models(
        self,
        models: Sequence[Any],
        grid: Any,
        conditions: Any,
        material: Any,
        *,
        n_sensors: int = 5,
        hole_mask: Any | None = None,
        solid_mask: Any | None = None,
        signed_distance_m: Any | None = None,
        time_index: int | None = None,
        existing_sensors_m: Any | None = None,
        allow_partial: bool = False,
    ) -> SensorPlacementResult:
        """Evaluate AeroTwin ensemble models over a FieldGridSpec and recommend sensors."""
        model_tuple = tuple(models)
        if len(model_tuple) < 2:
            raise ValueError(
                f"EnsembleSensorPlacer requires at least 2 models, got {len(model_tuple)}"
            )
        fields = [
            model.predict_field(
                grid,
                conditions,
                material,
                return_gradients=False,
                return_spread=False,
            )
            for model in model_tuple
        ]
        domain = getattr(grid, "domain", getattr(conditions, "domain", None))
        return self.recommend(
            fields,
            grid=grid,
            n_sensors=n_sensors,
            hole_mask=hole_mask,
            solid_mask=solid_mask,
            signed_distance_m=signed_distance_m,
            domain=domain,
            time_index=time_index,
            existing_sensors_m=existing_sensors_m,
            allow_partial=allow_partial,
        )


@dataclass(frozen=True)
class AssimilationResult:
    """Posterior mean and spread after closed-loop assimilation of sensor readings."""

    prior_mean_K: NDArray[np.float64]
    posterior_mean_K: NDArray[np.float64]
    prior_std_K: NDArray[np.float64]
    posterior_std_K: NDArray[np.float64]
    prior_variance_K2: NDArray[np.float64]
    posterior_variance_K2: NDArray[np.float64]
    sensor_indices: NDArray[np.intp]
    noise_std_K: float


@dataclass(frozen=True)
class ClosedLoopStepMetrics:
    """Prediction error & uncertainty metrics at one step (m active sensors) of E5."""

    n_sensors_active: int
    selected_index: int | None
    x_m: float | None
    y_m: float | None
    rmse_K: float
    mae_K: float
    max_error_K: float
    mean_std_K: float
    rms_std_K: float
    variance_reduction_ratio: float
    coverage_90: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize step metrics to a JSON-compatible dictionary."""
        return {
            "n_sensors_active": self.n_sensors_active,
            "selected_index": self.selected_index,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "rmse_K": self.rmse_K,
            "mae_K": self.mae_K,
            "max_error_K": self.max_error_K,
            "mean_std_K": self.mean_std_K,
            "rms_std_K": self.rms_std_K,
            "variance_reduction_ratio": self.variance_reduction_ratio,
            "coverage_90": self.coverage_90,
        }


@dataclass(frozen=True)
class ClosedLoopTrialResult:
    """Full trajectory and before/after comparison for one closed-loop trial."""

    strategy: str
    trial_seed: int
    placement: SensorPlacementResult
    prior_mean_K: NDArray[np.float64]
    posterior_mean_K: NDArray[np.float64]
    posterior_std_K: NDArray[np.float64]
    steps: tuple[ClosedLoopStepMetrics, ...]
    rmse_before_K: float
    rmse_after_K: float
    rmse_reduction_K: float
    rmse_reduction_pct: float
    mae_before_K: float
    mae_after_K: float
    max_error_before_K: float
    max_error_after_K: float
    rms_std_before_K: float
    rms_std_after_K: float
    coverage_90_before: float
    coverage_90_after: float
    min_hole_wall_clearance_m: float | None
    min_inter_sensor_distance_m: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize trial summary to a JSON-compatible dictionary."""
        return {
            "strategy": self.strategy,
            "trial_seed": self.trial_seed,
            "rmse_before_K": self.rmse_before_K,
            "rmse_after_K": self.rmse_after_K,
            "rmse_reduction_K": self.rmse_reduction_K,
            "rmse_reduction_pct": self.rmse_reduction_pct,
            "mae_before_K": self.mae_before_K,
            "mae_after_K": self.mae_after_K,
            "max_error_before_K": self.max_error_before_K,
            "max_error_after_K": self.max_error_after_K,
            "rms_std_before_K": self.rms_std_before_K,
            "rms_std_after_K": self.rms_std_after_K,
            "variance_reduction_ratio": self.placement.variance_reduction_ratio,
            "coverage_90_before": self.coverage_90_before,
            "coverage_90_after": self.coverage_90_after,
            "min_hole_wall_clearance_m": self.min_hole_wall_clearance_m,
            "min_inter_sensor_distance_m": self.min_inter_sensor_distance_m,
            "selected_indices": self.placement.selected_indices.tolist(),
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class StrategyComparisonSummary:
    """Aggregated statistics across trials for one placement strategy in Experiment E5."""

    strategy: str
    n_trials: int
    n_sensors: int
    rmse_before_mean_K: float
    rmse_after_mean_K: float
    rmse_after_std_K: float
    rmse_reduction_pct_mean: float
    mae_before_mean_K: float
    mae_after_mean_K: float
    max_error_before_mean_K: float
    max_error_after_mean_K: float
    rms_std_before_mean_K: float
    rms_std_after_mean_K: float
    variance_reduction_pct_mean: float
    coverage_90_before_mean: float
    coverage_90_after_mean: float
    min_hole_wall_clearance_m: float | None
    min_inter_sensor_distance_m: float | None
    mean_rmse_trajectory_K: tuple[float, ...]
    std_rmse_trajectory_K: tuple[float, ...]
    mean_max_error_trajectory_K: tuple[float, ...]
    mean_rms_std_trajectory_K: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregated strategy comparison metrics."""
        return {
            "strategy": self.strategy,
            "n_trials": self.n_trials,
            "n_sensors": self.n_sensors,
            "rmse_before_mean_K": self.rmse_before_mean_K,
            "rmse_after_mean_K": self.rmse_after_mean_K,
            "rmse_after_std_K": self.rmse_after_std_K,
            "rmse_reduction_pct_mean": self.rmse_reduction_pct_mean,
            "mae_before_mean_K": self.mae_before_mean_K,
            "mae_after_mean_K": self.mae_after_mean_K,
            "max_error_before_mean_K": self.max_error_before_mean_K,
            "max_error_after_mean_K": self.max_error_after_mean_K,
            "rms_std_before_mean_K": self.rms_std_before_mean_K,
            "rms_std_after_mean_K": self.rms_std_after_mean_K,
            "variance_reduction_pct_mean": self.variance_reduction_pct_mean,
            "coverage_90_before_mean": self.coverage_90_before_mean,
            "coverage_90_after_mean": self.coverage_90_after_mean,
            "min_hole_wall_clearance_m": self.min_hole_wall_clearance_m,
            "min_inter_sensor_distance_m": self.min_inter_sensor_distance_m,
            "mean_rmse_trajectory_K": list(self.mean_rmse_trajectory_K),
            "std_rmse_trajectory_K": list(self.std_rmse_trajectory_K),
            "mean_max_error_trajectory_K": list(self.mean_max_error_trajectory_K),
            "mean_rms_std_trajectory_K": list(self.mean_rms_std_trajectory_K),
        }


@dataclass(frozen=True)
class ExperimentE5Result:
    """Complete Experiment E5 closed-loop sensor placement comparison result."""

    strategies: tuple[str, ...]
    n_sensors: int
    n_trials: int
    noise_std_K: float
    min_distance_m: float
    hole_clearance_m: float
    summaries: dict[str, StrategyComparisonSummary]
    trials: tuple[ClosedLoopTrialResult, ...]
    units: dict[str, str]

    def to_comparison_rows(self) -> list[dict[str, Any]]:
        """Return tabular per-strategy summary rows for CSV / Markdown tables."""
        rows: list[dict[str, Any]] = []
        for name in self.strategies:
            s = self.summaries[name]
            rows.append(
                {
                    "strategy": s.strategy,
                    "n_trials": s.n_trials,
                    "n_sensors": s.n_sensors,
                    "rmse_before_K": s.rmse_before_mean_K,
                    "rmse_after_K": s.rmse_after_mean_K,
                    "rmse_after_std_K": s.rmse_after_std_K,
                    "rmse_reduction_pct": s.rmse_reduction_pct_mean,
                    "mae_before_K": s.mae_before_mean_K,
                    "mae_after_K": s.mae_after_mean_K,
                    "max_error_before_K": s.max_error_before_mean_K,
                    "max_error_after_K": s.max_error_after_mean_K,
                    "rms_std_before_K": s.rms_std_before_mean_K,
                    "rms_std_after_K": s.rms_std_after_mean_K,
                    "variance_reduction_pct": s.variance_reduction_pct_mean,
                    "coverage_90_before": s.coverage_90_before_mean,
                    "coverage_90_after": s.coverage_90_after_mean,
                    "min_hole_wall_clearance_m": s.min_hole_wall_clearance_m,
                    "min_inter_sensor_distance_m": s.min_inter_sensor_distance_m,
                }
            )
        return rows

    def to_trajectory_rows(self) -> list[dict[str, Any]]:
        """Return step-by-step (m = 0..B) error trajectory rows across strategies."""
        rows: list[dict[str, Any]] = []
        for name in self.strategies:
            s = self.summaries[name]
            for step_idx in range(len(s.mean_rmse_trajectory_K)):
                rows.append(
                    {
                        "strategy": s.strategy,
                        "n_sensors_active": step_idx,
                        "rmse_mean_K": s.mean_rmse_trajectory_K[step_idx],
                        "rmse_std_K": s.std_rmse_trajectory_K[step_idx],
                        "max_error_mean_K": s.mean_max_error_trajectory_K[step_idx],
                        "rms_std_mean_K": s.mean_rms_std_trajectory_K[step_idx],
                    }
                )
        return rows

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete Experiment E5 outputs to JSON-compatible dict."""
        return {
            "strategies": list(self.strategies),
            "n_sensors": self.n_sensors,
            "n_trials": self.n_trials,
            "noise_std_K": self.noise_std_K,
            "min_distance_m": self.min_distance_m,
            "hole_clearance_m": self.hole_clearance_m,
            "comparison_table": self.to_comparison_rows(),
            "trajectory_table": self.to_trajectory_rows(),
            "summaries": {k: v.to_dict() for k, v in self.summaries.items()},
            "units": dict(self.units),
        }


def select_baseline_sensors(
    predictions: Any,
    x_m: Any | None = None,
    y_m: Any | None = None,
    *,
    strategy: str = "random",
    n_sensors: int = 5,
    grid: Any | None = None,
    holes: Sequence[Any] | None = None,
    hole_clearance_m: float = 0.0,
    hole_mask: Any | None = None,
    solid_mask: Any | None = None,
    signed_distance_m: Any | None = None,
    domain: Any | None = None,
    wall_clearance_m: float = 0.0,
    min_distance_m: float = 0.0,
    noise_std_K: float = 1e-3,
    time_index: int | None = None,
    existing_sensors_m: Any | None = None,
    ddof: int = 1,
    allow_partial: bool = False,
    seed: int = 0,
) -> SensorPlacementResult:
    """Select sensor locations under 'random', 'maximin', 'uniform_grid', or 'top_variance'."""
    if strategy not in {"random", "maximin", "uniform_grid", "top_variance"}:
        raise ValueError(
            f"Unsupported baseline strategy {strategy!r}; expected 'random', 'maximin', "
            "'uniform_grid', or 'top_variance'"
        )
    arr_3d, x_flat, y_flat, spatial_shape = _coerce_predictions_and_coordinates(
        predictions, x_m, y_m, grid, time_index=time_index
    )
    return _run_greedy_selection_loop(
        arr_3d,
        x_flat,
        y_flat,
        spatial_shape,
        n_sensors=n_sensors,
        holes=holes,
        hole_clearance_m=hole_clearance_m,
        hole_mask=hole_mask,
        solid_mask=solid_mask,
        signed_distance_m=signed_distance_m,
        domain=domain,
        wall_clearance_m=wall_clearance_m,
        min_distance_m=min_distance_m,
        noise_std_K=noise_std_K,
        strategy=strategy,
        existing_sensors_m=existing_sensors_m,
        ddof=ddof,
        allow_partial=allow_partial,
        seed=seed,
    )


def _compute_field_metrics(
    pred_mean: NDArray[np.float64],
    pred_std: NDArray[np.float64],
    truth_arr: NDArray[np.float64],
    eval_mask_flat: NDArray[np.bool_],
    total_prior_var: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute RMSE, MAE, MaxError, mean/rms spread, variance reduction, and 90% coverage."""
    diff = pred_mean[:, eval_mask_flat] - truth_arr[:, eval_mask_flat]
    abs_err = np.abs(diff)
    rmse_K = float(np.sqrt(np.mean(diff * diff)))
    mae_K = float(np.mean(abs_err))
    max_error_K = float(np.max(abs_err))

    masked_std = pred_std[:, eval_mask_flat]
    mean_std_K = float(np.mean(masked_std))
    rms_std_K = float(np.sqrt(np.mean(masked_std * masked_std)))
    total_curr_var = float(np.sum(np.mean(pred_std * pred_std, axis=0)))
    var_red = 0.0 if total_prior_var <= 1e-30 else max(0.0, 1.0 - total_curr_var / total_prior_var)

    # 90% two-sided Gaussian prediction interval coverage (z_0.95 = 1.6448536269514722)
    half_width = 1.6448536269514722 * np.maximum(masked_std, 1e-12)
    coverage_90 = float(np.mean(abs_err <= half_width))
    return rmse_K, mae_K, max_error_K, mean_std_K, rms_std_K, var_red, coverage_90


def _build_eval_mask(
    x_flat: NDArray[np.float64],
    y_flat: NDArray[np.float64],
    spatial_shape: tuple[int, ...],
    *,
    holes: Sequence[Any] | None,
    hole_mask: Any | None,
    solid_mask: Any | None,
    signed_distance_m: Any | None,
    eval_mask: Any | None,
) -> NDArray[np.bool_]:
    """Determine valid solid domain nodes for prediction error evaluation."""
    n_pts = x_flat.size
    if eval_mask is not None:
        mask = np.asarray(eval_mask, dtype=bool)
        if mask.shape not in {(n_pts,), spatial_shape}:
            raise ValueError(f"eval_mask shape {mask.shape} must match {spatial_shape}")
        flat = mask.ravel().copy()
        if not np.any(flat):
            raise ValueError("eval_mask must contain at least one True point")
        return flat

    valid = np.ones(n_pts, dtype=bool)
    if holes is not None:
        for h in holes:
            hole = CoolingHole.from_any(h)
            valid &= hole.wall_distance(x_flat, y_flat) >= -_EPS
    if hole_mask is not None:
        valid &= ~np.asarray(hole_mask, dtype=bool).ravel()
    if solid_mask is not None:
        valid &= np.asarray(solid_mask, dtype=bool).ravel()
    if signed_distance_m is not None:
        valid &= np.asarray(signed_distance_m, dtype=np.float64).ravel() >= -_EPS
    if not np.any(valid):
        raise ValueError("No valid evaluation points remain outside holes")
    return valid


def assimilate_sensor_observations(
    predictions: Any,
    sensor_indices: Sequence[int] | NDArray[np.intp],
    observations_K: Any,
    *,
    noise_std_K: float = 0.5,
    ddof: int = 1,
    time_index: int | None = None,
) -> AssimilationResult:
    """Assimilate sparse sensor readings into an ensemble temperature field."""
    obs_noise = float(noise_std_K)
    if not math.isfinite(obs_noise) or obs_noise < 0.0:
        raise ValueError(f"noise_std_K must be finite and non-negative, got {noise_std_K}")
    raw = validate_ensemble_predictions(predictions)
    n_members = raw.shape[0]
    if int(ddof) < 0 or int(ddof) >= n_members:
        raise ValueError(f"ddof must satisfy 0 <= ddof < n_members ({n_members}), got {ddof}")

    if raw.ndim == 2:
        arr_3d = raw.reshape(n_members, 1, raw.shape[1])
        spatial_shape: tuple[int, ...] = (raw.shape[1],)
    elif raw.ndim == 3:
        arr_3d = raw.reshape(n_members, 1, raw.shape[1] * raw.shape[2])
        spatial_shape = raw.shape[1:]
    elif raw.ndim == 4:
        spatial_shape = raw.shape[2:]
        if time_index is not None:
            n_grid = raw.shape[2] * raw.shape[3]
            arr_3d = raw[:, int(time_index), :, :].reshape(n_members, 1, n_grid)
        else:
            arr_3d = raw.reshape(n_members, raw.shape[1], raw.shape[2] * raw.shape[3])
    else:
        raise ValueError(f"Unsupported predictions ndim={raw.ndim}")

    n_time, n_pts = arr_3d.shape[1], arr_3d.shape[2]
    idx_arr = np.asarray(sensor_indices, dtype=np.intp).ravel()
    if idx_arr.size > 0 and (np.any(idx_arr < 0) or np.any(idx_arr >= n_pts)):
        raise ValueError(f"sensor_indices out of bounds [0, {n_pts})")

    obs_arr = np.asarray(observations_K, dtype=np.float64)
    if obs_arr.ndim == 1:
        if obs_arr.size != idx_arr.size:
            raise ValueError(
                f"observations_K length {obs_arr.size} must match sensor count {idx_arr.size}"
            )
        if n_time != 1:
            raise ValueError(f"Expected 2D (Nt={n_time}, M) observations_K, got 1D")
        obs_2d = obs_arr.reshape(1, idx_arr.size)
    elif obs_arr.ndim == 2:
        if obs_arr.shape != (n_time, idx_arr.size):
            raise ValueError(
                f"observations_K shape {obs_arr.shape} must match ({n_time}, {idx_arr.size})"
            )
        obs_2d = obs_arr
    else:
        raise ValueError(f"observations_K must be 1D or 2D, got ndim={obs_arr.ndim}")
    if not np.all(np.isfinite(obs_2d)):
        raise ValueError("observations_K contains NaN or Inf values")

    prior_mean_2d = np.mean(arr_3d, axis=0)
    post_mean_2d = prior_mean_2d.copy()
    centered = arr_3d - prior_mean_2d[None, :, :]
    scale = 1.0 / math.sqrt(float(n_members - int(ddof)))
    factors = np.transpose(centered * scale, (1, 0, 2)).copy()
    prior_var_flat = np.mean(np.sum(factors * factors, axis=1), axis=0)

    noise_var_K2 = obs_noise**2
    for m_pos, s_idx in enumerate(idx_arr.tolist()):
        for t_idx in range(n_time):
            _kalman_scalar_update(
                post_mean_2d[t_idx],
                factors[t_idx],
                s_idx,
                float(obs_2d[t_idx, m_pos]),
                noise_var_K2,
            )

    post_var_flat = np.mean(np.sum(factors * factors, axis=1), axis=0)
    out_shape = spatial_shape if n_time == 1 else (n_time, *spatial_shape)
    return AssimilationResult(
        prior_mean_K=prior_mean_2d.reshape(out_shape),
        posterior_mean_K=post_mean_2d.reshape(out_shape),
        prior_std_K=np.sqrt(np.maximum(prior_var_flat, 0.0)).reshape(spatial_shape),
        posterior_std_K=np.sqrt(np.maximum(post_var_flat, 0.0)).reshape(spatial_shape),
        prior_variance_K2=prior_var_flat.reshape(spatial_shape),
        posterior_variance_K2=post_var_flat.reshape(spatial_shape),
        sensor_indices=idx_arr,
        noise_std_K=obs_noise,
    )


def evaluate_closed_loop_placement(
    predictions: Any,
    truth_K: Any,
    x_m: Any | None = None,
    y_m: Any | None = None,
    *,
    strategy: str = "variance",
    n_sensors: int = 8,
    grid: Any | None = None,
    holes: Sequence[Any] | None = None,
    hole_clearance_m: float = 0.0,
    hole_mask: Any | None = None,
    solid_mask: Any | None = None,
    signed_distance_m: Any | None = None,
    domain: Any | None = None,
    wall_clearance_m: float = 0.0,
    min_distance_m: float = 0.0,
    noise_std_K: float = 0.5,
    time_index: int | None = None,
    eval_mask: Any | None = None,
    ddof: int = 1,
    seed: int = 0,
    observation_noise: NDArray[np.float64] | None = None,
) -> ClosedLoopTrialResult:
    """Evaluate closed-loop placement and sequential Kalman temperature field updates."""
    arr_3d, x_flat, y_flat, spatial_shape = _coerce_predictions_and_coordinates(
        predictions, x_m, y_m, grid, time_index=time_index
    )
    n_members, n_time, n_pts = arr_3d.shape
    truth_arr = np.asarray(truth_K, dtype=np.float64)
    if (truth_arr.shape == spatial_shape or truth_arr.shape == (n_pts,)) and n_time == 1:
        truth_2d = truth_arr.reshape(1, n_pts)
    elif truth_arr.shape == (n_time, *spatial_shape):
        truth_2d = truth_arr.reshape(n_time, n_pts)
    elif truth_arr.shape == (n_time, n_pts):
        truth_2d = truth_arr
    else:
        raise ValueError(
            f"truth_K shape {truth_arr.shape} incompatible with grid={spatial_shape}, Nt={n_time}"
        )
    if not np.all(np.isfinite(truth_2d)):
        raise ValueError("truth_K contains NaN or Inf values")

    eval_mask_flat = _build_eval_mask(
        x_flat,
        y_flat,
        spatial_shape,
        holes=holes,
        hole_mask=hole_mask,
        solid_mask=solid_mask,
        signed_distance_m=signed_distance_m,
        eval_mask=eval_mask,
    )

    # Strategy name mapping: 'recommended' -> 'variance'
    norm_strategy = "variance" if strategy == "recommended" else strategy
    placement = _run_greedy_selection_loop(
        arr_3d,
        x_flat,
        y_flat,
        spatial_shape,
        n_sensors=n_sensors,
        holes=holes,
        hole_clearance_m=hole_clearance_m,
        hole_mask=hole_mask,
        solid_mask=solid_mask,
        signed_distance_m=signed_distance_m,
        domain=domain,
        wall_clearance_m=wall_clearance_m,
        min_distance_m=min_distance_m,
        noise_std_K=noise_std_K,
        strategy=norm_strategy,
        existing_sensors_m=None,
        ddof=ddof,
        allow_partial=False,
        seed=seed,
    )

    prior_mean_2d = np.mean(arr_3d, axis=0)
    mean_2d = prior_mean_2d.copy()
    centered = arr_3d - prior_mean_2d[None, :, :]
    scale = 1.0 / math.sqrt(float(n_members - int(ddof)))
    factors = np.transpose(centered * scale, (1, 0, 2)).copy()
    prior_var_flat = np.mean(np.sum(factors * factors, axis=1), axis=0)
    total_prior_var = float(np.sum(prior_var_flat))
    noise_var_K2 = float(noise_std_K) ** 2

    if observation_noise is not None:
        obs_eps = np.asarray(observation_noise, dtype=np.float64)
        exp_shape = (n_time, len(placement.sensors))
        if obs_eps.shape != exp_shape:
            raise ValueError(f"observation_noise shape {obs_eps.shape} must match {exp_shape}")
    else:
        rng = np.random.default_rng(int(seed) + 1009)
        obs_eps = rng.normal(0.0, float(noise_std_K), size=(n_time, len(placement.sensors)))

    def _step_record(
        step_num: int,
        sensor: RecommendedSensor | None,
    ) -> ClosedLoopStepMetrics:
        curr_std_2d = np.sqrt(np.maximum(np.sum(factors * factors, axis=1), 0.0))
        rmse, mae, max_err, mean_std, rms_std, var_red, cov90 = _compute_field_metrics(
            mean_2d, curr_std_2d, truth_2d, eval_mask_flat, total_prior_var
        )
        return ClosedLoopStepMetrics(
            n_sensors_active=step_num,
            selected_index=None if sensor is None else sensor.candidate_index,
            x_m=None if sensor is None else sensor.x_m,
            y_m=None if sensor is None else sensor.y_m,
            rmse_K=rmse,
            mae_K=mae,
            max_error_K=max_err,
            mean_std_K=mean_std,
            rms_std_K=rms_std,
            variance_reduction_ratio=var_red,
            coverage_90=cov90,
        )

    steps: list[ClosedLoopStepMetrics] = [_step_record(0, None)]
    for step_idx, sensor in enumerate(placement.sensors):
        for t_idx in range(n_time):
            y_obs = float(truth_2d[t_idx, sensor.candidate_index] + obs_eps[t_idx, step_idx])
            _kalman_scalar_update(
                mean_2d[t_idx],
                factors[t_idx],
                sensor.candidate_index,
                y_obs,
                noise_var_K2,
            )
        steps.append(_step_record(step_idx + 1, sensor))

    final_std_flat = np.sqrt(np.maximum(np.mean(np.sum(factors * factors, axis=1), axis=0), 0.0))
    out_shape = spatial_shape if n_time == 1 else (n_time, *spatial_shape)
    before = steps[0]
    after = steps[-1]
    rmse_red = before.rmse_K - after.rmse_K
    rmse_red_pct = 0.0 if before.rmse_K <= 1e-12 else 100.0 * rmse_red / before.rmse_K

    hole_clearances = [
        s.min_distance_to_hole_wall_m
        for s in placement.sensors
        if s.min_distance_to_hole_wall_m is not None
    ]
    min_hole_clr = min(hole_clearances) if hole_clearances else None
    inter_dists = [
        s.min_distance_to_existing_sensor_m
        for s in placement.sensors
        if s.min_distance_to_existing_sensor_m is not None
    ]
    min_inter_dist = min(inter_dists) if inter_dists else None

    return ClosedLoopTrialResult(
        strategy=strategy,
        trial_seed=int(seed),
        placement=placement,
        prior_mean_K=prior_mean_2d.reshape(out_shape),
        posterior_mean_K=mean_2d.reshape(out_shape),
        posterior_std_K=final_std_flat.reshape(spatial_shape),
        steps=tuple(steps),
        rmse_before_K=before.rmse_K,
        rmse_after_K=after.rmse_K,
        rmse_reduction_K=rmse_red,
        rmse_reduction_pct=rmse_red_pct,
        mae_before_K=before.mae_K,
        mae_after_K=after.mae_K,
        max_error_before_K=before.max_error_K,
        max_error_after_K=after.max_error_K,
        rms_std_before_K=before.rms_std_K,
        rms_std_after_K=after.rms_std_K,
        coverage_90_before=before.coverage_90,
        coverage_90_after=after.coverage_90,
        min_hole_wall_clearance_m=min_hole_clr,
        min_inter_sensor_distance_m=min_inter_dist,
    )


def run_closed_loop_sensor_experiment(
    predictions: Any,
    truth_fields_K: Any,
    x_m: Any | None = None,
    y_m: Any | None = None,
    *,
    strategies: Sequence[str] = (
        "recommended",
        "trace_reduction",
        "top_variance",
        "maximin",
        "uniform_grid",
        "random",
    ),
    n_sensors: int = 8,
    grid: Any | None = None,
    holes: Sequence[Any] | None = None,
    hole_clearance_m: float = 0.0,
    hole_mask: Any | None = None,
    solid_mask: Any | None = None,
    signed_distance_m: Any | None = None,
    domain: Any | None = None,
    wall_clearance_m: float = 0.0,
    min_distance_m: float = 0.0,
    noise_std_K: float = 0.5,
    time_index: int | None = None,
    eval_mask: Any | None = None,
    ddof: int = 1,
    base_seed: int = 42,
) -> ExperimentE5Result:
    """Run multi-trial Experiment E5 comparing recommended vs baseline/random placements."""
    truth_seq = np.asarray(truth_fields_K, dtype=np.float64)
    arr_3d, _, _, spatial_shape = _coerce_predictions_and_coordinates(
        predictions, x_m, y_m, grid, time_index=time_index
    )
    n_time, n_pts = arr_3d.shape[1], arr_3d.shape[2]

    # Accept single truth field or sequence of T truth realizations along axis 0
    if truth_seq.shape in {spatial_shape, (n_pts,), (n_time, *spatial_shape), (n_time, n_pts)}:
        truth_list = [truth_seq]
    elif truth_seq.ndim >= 2 and truth_seq.shape[1:] in {
        spatial_shape,
        (n_pts,),
        (n_time, *spatial_shape),
        (n_time, n_pts),
    }:
        truth_list = [truth_seq[i] for i in range(truth_seq.shape[0])]
    else:
        raise ValueError(f"Unsupported truth_fields_K shape {truth_seq.shape}")

    if not strategies:
        raise ValueError("strategies must be non-empty")

    strategy_tuple = tuple(strategies)
    n_trials = len(truth_list)
    all_trials: list[ClosedLoopTrialResult] = []
    summaries: dict[str, StrategyComparisonSummary] = {}

    for strat in strategy_tuple:
        strat_trials: list[ClosedLoopTrialResult] = []
        for t_idx, truth_field in enumerate(truth_list):
            trial_seed = int(base_seed) + t_idx
            rng = np.random.default_rng(trial_seed + 5003)
            # Paired observation noise per trial so strategies face identical measurement noise
            obs_noise = rng.normal(0.0, float(noise_std_K), size=(n_time, int(n_sensors)))
            trial = evaluate_closed_loop_placement(
                predictions,
                truth_field,
                x_m,
                y_m,
                strategy=strat,
                n_sensors=n_sensors,
                grid=grid,
                holes=holes,
                hole_clearance_m=hole_clearance_m,
                hole_mask=hole_mask,
                solid_mask=solid_mask,
                signed_distance_m=signed_distance_m,
                domain=domain,
                wall_clearance_m=wall_clearance_m,
                min_distance_m=min_distance_m,
                noise_std_K=noise_std_K,
                time_index=time_index,
                eval_mask=eval_mask,
                ddof=ddof,
                seed=trial_seed,
                observation_noise=obs_noise,
            )
            strat_trials.append(trial)
            all_trials.append(trial)

        rmse_traj = np.array(
            [[st.rmse_K for st in tr.steps] for tr in strat_trials], dtype=np.float64
        )
        max_traj = np.array(
            [[st.max_error_K for st in tr.steps] for tr in strat_trials], dtype=np.float64
        )
        std_traj = np.array(
            [[st.rms_std_K for st in tr.steps] for tr in strat_trials], dtype=np.float64
        )

        hole_vals = [
            tr.min_hole_wall_clearance_m
            for tr in strat_trials
            if tr.min_hole_wall_clearance_m is not None
        ]
        dist_vals = [
            tr.min_inter_sensor_distance_m
            for tr in strat_trials
            if tr.min_inter_sensor_distance_m is not None
        ]

        summaries[strat] = StrategyComparisonSummary(
            strategy=strat,
            n_trials=n_trials,
            n_sensors=int(n_sensors),
            rmse_before_mean_K=float(np.mean([tr.rmse_before_K for tr in strat_trials])),
            rmse_after_mean_K=float(np.mean([tr.rmse_after_K for tr in strat_trials])),
            rmse_after_std_K=float(np.std([tr.rmse_after_K for tr in strat_trials], ddof=0)),
            rmse_reduction_pct_mean=float(np.mean([tr.rmse_reduction_pct for tr in strat_trials])),
            mae_before_mean_K=float(np.mean([tr.mae_before_K for tr in strat_trials])),
            mae_after_mean_K=float(np.mean([tr.mae_after_K for tr in strat_trials])),
            max_error_before_mean_K=float(np.mean([tr.max_error_before_K for tr in strat_trials])),
            max_error_after_mean_K=float(np.mean([tr.max_error_after_K for tr in strat_trials])),
            rms_std_before_mean_K=float(np.mean([tr.rms_std_before_K for tr in strat_trials])),
            rms_std_after_mean_K=float(np.mean([tr.rms_std_after_K for tr in strat_trials])),
            variance_reduction_pct_mean=float(
                100.0 * np.mean([tr.placement.variance_reduction_ratio for tr in strat_trials])
            ),
            coverage_90_before_mean=float(np.mean([tr.coverage_90_before for tr in strat_trials])),
            coverage_90_after_mean=float(np.mean([tr.coverage_90_after for tr in strat_trials])),
            min_hole_wall_clearance_m=min(hole_vals) if hole_vals else None,
            min_inter_sensor_distance_m=min(dist_vals) if dist_vals else None,
            mean_rmse_trajectory_K=tuple(float(v) for v in np.mean(rmse_traj, axis=0)),
            std_rmse_trajectory_K=tuple(float(v) for v in np.std(rmse_traj, axis=0, ddof=0)),
            mean_max_error_trajectory_K=tuple(float(v) for v in np.mean(max_traj, axis=0)),
            mean_rms_std_trajectory_K=tuple(float(v) for v in np.mean(std_traj, axis=0)),
        )

    return ExperimentE5Result(
        strategies=strategy_tuple,
        n_sensors=int(n_sensors),
        n_trials=n_trials,
        noise_std_K=float(noise_std_K),
        min_distance_m=float(min_distance_m),
        hole_clearance_m=float(hole_clearance_m),
        summaries=summaries,
        trials=tuple(all_trials),
        units={"coordinates": "m", "error": "K", "std": "K", "coverage": "1"},
    )


__all__ = [
    "AssimilationResult",
    "ClosedLoopStepMetrics",
    "ClosedLoopTrialResult",
    "CoolingHole",
    "EnsembleSensorPlacer",
    "ExperimentE5Result",
    "RecommendedSensor",
    "SensorPlacementResult",
    "StrategyComparisonSummary",
    "assimilate_sensor_observations",
    "evaluate_closed_loop_placement",
    "recommend_sensors",
    "run_closed_loop_sensor_experiment",
    "select_baseline_sensors",
]

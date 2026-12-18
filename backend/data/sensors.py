"""Sparse sensor layouts, Gaussian measurement noise, and observation export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.tri as mtri
import numpy as np
from numpy.typing import NDArray

from backend.data.generate_reference import load_reference_dataset
from backend.inference.contracts import ObservationBatch
from backend.inference.errors import ConfigurationError, ValidationError
from backend.physics.types import DomainSpec, MaterialProperties, ThermalConditions


@dataclass(frozen=True)
class SensorLayout:
    """Configuration for sparse spatial sensor placement on a 2D thermal mesh."""

    strategy: str = "interior_uniform"
    n_sensors: int = 16
    x_m: tuple[float, ...] | None = None
    y_m: tuple[float, ...] | None = None
    min_boundary_margin_m: float = 2e-4
    seed: int = 42

    SUPPORTED_STRATEGIES: tuple[str, ...] = (
        "explicit",
        "interior_uniform",
        "random_interior",
        "outer_and_interior",
    )

    def __post_init__(self) -> None:
        if self.strategy not in self.SUPPORTED_STRATEGIES:
            raise ConfigurationError(
                f"Unsupported sensor strategy {self.strategy!r}; "
                f"expected one of {self.SUPPORTED_STRATEGIES}"
            )
        if self.strategy == "explicit":
            if self.x_m is None or self.y_m is None:
                raise ValidationError("strategy='explicit' requires x_m and y_m coordinates")
            if len(self.x_m) == 0 or len(self.x_m) != len(self.y_m):
                raise ValidationError("Explicit x_m and y_m must be non-empty and equal length")
            if not np.all(np.isfinite(self.x_m)) or not np.all(np.isfinite(self.y_m)):
                raise ValidationError("Explicit sensor coordinates contain NaN or Inf")
        else:
            if int(self.n_sensors) < 1:
                raise ValidationError(f"n_sensors must be >= 1, got {self.n_sensors}")
        if float(self.min_boundary_margin_m) < 0.0:
            raise ValidationError("min_boundary_margin_m must be non-negative")


@dataclass(frozen=True)
class SensorObservationDataset:
    """Sparse noisy sensor observations sampled separately from the full FEM field."""

    t_s: NDArray[np.float64]
    sensor_x_m: NDArray[np.float64]
    sensor_y_m: NDArray[np.float64]
    clean_temperature_K: NDArray[np.float64]
    noisy_temperature_K: NDArray[np.float64]
    noise_std_K: float
    empirical_noise_mean_K: float
    empirical_noise_std_K: float
    seed: int
    layout: SensorLayout
    reference_config_hash: str
    conditions: dict[str, Any]
    material: dict[str, Any]

    @property
    def n_times(self) -> int:
        """Number of sampled observation timestamps."""
        return int(self.t_s.size)

    @property
    def n_sensors(self) -> int:
        """Number of spatial sensor locations."""
        return int(self.sensor_x_m.size)

    def to_observation_batch(
        self,
        conditions: ThermalConditions,
        known_material: MaterialProperties | None = None,
        *,
        use_noisy: bool = True,
    ) -> ObservationBatch:
        """Flatten [Nt_obs, Ns] sensor matrix into M1 ObservationBatch for inverse/inference."""
        temp_2d = self.noisy_temperature_K if use_noisy else self.clean_temperature_K
        T_grid, X_grid = np.meshgrid(self.t_s, self.sensor_x_m, indexing="ij")
        _, Y_grid = np.meshgrid(self.t_s, self.sensor_y_m, indexing="ij")
        x_lo = min(conditions.domain.x_min_m, float(np.min(self.sensor_x_m)))
        x_hi = max(conditions.domain.x_max_m, float(np.max(self.sensor_x_m)))
        y_lo = min(conditions.domain.y_min_m, float(np.min(self.sensor_y_m)))
        y_hi = max(conditions.domain.y_max_m, float(np.max(self.sensor_y_m)))
        t_hi = max(conditions.domain.t_max_s, float(np.max(self.t_s)))
        fit_domain = DomainSpec(
            Lx_m=x_hi - x_lo,
            Ly_m=y_hi - y_lo,
            t_max_s=t_hi,
            x_min_m=x_lo,
            y_min_m=y_lo,
        )
        fit_cond = ThermalConditions(
            case_name=conditions.case_name,
            is_thermal_shock=conditions.is_thermal_shock,
            initial_temperature_K=conditions.initial_temperature_K,
            peak_gas_temperature_K=conditions.peak_gas_temperature_K,
            gas_ramp_time_s=conditions.gas_ramp_time_s,
            h_scale=conditions.h_scale,
            nominal_heat_source_W_per_m3=conditions.nominal_heat_source_W_per_m3,
            domain=fit_domain,
            top_outer=conditions.top_outer,
            bottom_cooling=conditions.bottom_cooling,
            left_wall=conditions.left_wall,
            right_wall=conditions.right_wall,
        )
        return ObservationBatch(
            x_m=X_grid.ravel(),
            y_m=Y_grid.ravel(),
            t_s=T_grid.ravel(),
            temperature_K=temp_2d.ravel(),
            conditions=fit_cond,
            known_material=known_material,
            noise_std_K=float(self.noise_std_K),
        )

    def save_npz(self, path: str | Path) -> Path:
        """Persist sparse sensor dataset separately from full reference field."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            t_s=np.asarray(self.t_s, dtype=np.float64),
            sensor_x_m=np.asarray(self.sensor_x_m, dtype=np.float64),
            sensor_y_m=np.asarray(self.sensor_y_m, dtype=np.float64),
            clean_temperature_K=np.asarray(self.clean_temperature_K, dtype=np.float64),
            noisy_temperature_K=np.asarray(self.noisy_temperature_K, dtype=np.float64),
            noise_std_K=np.asarray(self.noise_std_K, dtype=np.float64),
            empirical_noise_mean_K=np.asarray(self.empirical_noise_mean_K, dtype=np.float64),
            empirical_noise_std_K=np.asarray(self.empirical_noise_std_K, dtype=np.float64),
            seed=np.asarray(self.seed, dtype=np.int64),
            layout_json=np.asarray(json.dumps(asdict(self.layout), sort_keys=True)),
            reference_config_hash=np.asarray(self.reference_config_hash),
            conditions_json=np.asarray(json.dumps(self.conditions, sort_keys=True)),
            material_json=np.asarray(json.dumps(self.material, sort_keys=True)),
            is_synthetic_sensor_observations=np.asarray(True),
        )
        return out


def _interior_candidate_points(
    nodes: NDArray[np.float64],
    triangles: NDArray[np.int32],
    boundary_edges: NDArray[np.int32],
    margin_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], mtri.Triangulation]:
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    tf = tri.get_trifinder()

    x_min, x_max = float(np.min(nodes[:, 0])), float(np.max(nodes[:, 0]))
    y_min, y_max = float(np.min(nodes[:, 1])), float(np.max(nodes[:, 1]))
    xs = np.linspace(x_min + margin_m, x_max - margin_m, 81, dtype=np.float64)
    ys = np.linspace(y_min + margin_m, y_max - margin_m, 41, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    cand_x = gx.ravel()
    cand_y = gy.ravel()

    inside = tf(cand_x, cand_y) >= 0
    cand_x = cand_x[inside]
    cand_y = cand_y[inside]
    if cand_x.size == 0:
        raise ValidationError("No valid interior candidate sensor locations inside mesh")

    if margin_m > 0.0:
        b_nodes = np.unique(boundary_edges)
        b_pts = nodes[b_nodes]
        dists = np.min(
            np.hypot(cand_x[:, None] - b_pts[None, :, 0], cand_y[:, None] - b_pts[None, :, 1]),
            axis=1,
        )
        mask = dists >= margin_m
        if np.any(mask):
            cand_x = cand_x[mask]
            cand_y = cand_y[mask]

    return cand_x, cand_y, tri


def resolve_sensor_coordinates(
    reference_data: dict[str, Any],
    layout: SensorLayout,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Select and validate sparse sensor (x_m, y_m) locations inside the reference mesh."""
    nodes = np.asarray(reference_data["nodes"], dtype=np.float64)
    triangles = np.asarray(reference_data["triangles"], dtype=np.int32)
    boundary_edges = np.asarray(reference_data["boundary_edges"], dtype=np.int32)
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    tf = tri.get_trifinder()

    if layout.strategy == "explicit":
        assert layout.x_m is not None and layout.y_m is not None
        sx = np.asarray(layout.x_m, dtype=np.float64)
        sy = np.asarray(layout.y_m, dtype=np.float64)
        if np.any(tf(sx, sy) < 0):
            raise ValidationError("One or more explicit sensor coordinates lie outside the mesh")
        return sx, sy

    cand_x, cand_y, _ = _interior_candidate_points(
        nodes, triangles, boundary_edges, layout.min_boundary_margin_m
    )
    n_target = int(layout.n_sensors)

    if layout.strategy == "interior_uniform":
        if n_target > cand_x.size:
            raise ValidationError(
                f"Requested n_sensors={n_target} exceeds valid interior candidates ({cand_x.size})"
            )
        pick = np.linspace(0, cand_x.size - 1, n_target, dtype=int)
        return cand_x[pick], cand_y[pick]

    rng = np.random.default_rng(layout.seed)
    if layout.strategy == "random_interior":
        if n_target > cand_x.size:
            raise ValidationError(
                f"Requested n_sensors={n_target} exceeds valid interior candidates ({cand_x.size})"
            )
        pick = np.sort(rng.choice(cand_x.size, size=n_target, replace=False))
        return cand_x[pick], cand_y[pick]

    # outer_and_interior: half near outer/boundary nodes, half interior
    b_nodes = np.unique(boundary_edges)
    n_bnd = min(max(1, n_target // 2), b_nodes.size)
    n_int = n_target - n_bnd
    if n_int > cand_x.size:
        raise ValidationError("Insufficient interior points for outer_and_interior layout")
    bnd_pick = b_nodes[np.linspace(0, b_nodes.size - 1, n_bnd, dtype=int)]
    int_pick = np.linspace(0, cand_x.size - 1, n_int, dtype=int) if n_int > 0 else np.empty(0, int)
    sx = np.concatenate([nodes[bnd_pick, 0], cand_x[int_pick]])
    sy = np.concatenate([nodes[bnd_pick, 1], cand_y[int_pick]])
    return sx, sy


def sample_sensor_observations(
    reference_or_path: dict[str, Any] | str | Path,
    layout: SensorLayout,
    *,
    noise_std_K: float = 0.0,
    time_stride: int = 1,
    seed: int = 42,
) -> SensorObservationDataset:
    """Sample sparse noisy sensor measurements from a full Reference Dataset v1 field."""
    if noise_std_K < 0.0 or not np.isfinite(noise_std_K):
        raise ValidationError(f"noise_std_K must be finite and non-negative, got {noise_std_K}")
    if int(time_stride) < 1:
        raise ValidationError(f"time_stride must be >= 1, got {time_stride}")

    ref = (
        load_reference_dataset(reference_or_path)
        if isinstance(reference_or_path, (str, Path))
        else reference_or_path
    )
    t_full = np.asarray(ref["t_s"], dtype=np.float64)
    T_full = np.asarray(ref["temperature_K"], dtype=np.float64)
    nodes = np.asarray(ref["nodes"], dtype=np.float64)
    triangles = np.asarray(ref["triangles"], dtype=np.int32)

    sx, sy = resolve_sensor_coordinates(ref, layout)
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)

    t_idx = np.arange(0, t_full.size, int(time_stride), dtype=int)
    t_sampled = t_full[t_idx]
    clean = np.empty((t_sampled.size, sx.size), dtype=np.float64)
    for row_i, full_i in enumerate(t_idx):
        interp = mtri.LinearTriInterpolator(tri, T_full[full_i])
        vals = np.asarray(interp(sx, sy), dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValidationError("Sensor interpolation produced non-finite values")
        clean[row_i] = vals

    rng = np.random.default_rng(int(seed))
    if noise_std_K > 0.0:
        noise = rng.normal(loc=0.0, scale=float(noise_std_K), size=clean.shape)
    else:
        noise = np.zeros_like(clean)
    noisy = clean + noise
    if not np.all(np.isfinite(noisy)) or np.any(noisy <= 0.0):
        raise ValidationError("Noisy sensor temperatures contain non-finite or <=0 K values")

    return SensorObservationDataset(
        t_s=t_sampled,
        sensor_x_m=sx,
        sensor_y_m=sy,
        clean_temperature_K=clean,
        noisy_temperature_K=noisy,
        noise_std_K=float(noise_std_K),
        empirical_noise_mean_K=float(np.mean(noise)),
        empirical_noise_std_K=float(np.std(noise)),
        seed=int(seed),
        layout=layout,
        reference_config_hash=str(ref["config_hash"]),
        conditions=dict(ref["conditions"]),
        material=dict(ref["material"]),
    )


def load_sensor_observations(path: str | Path) -> dict[str, Any]:
    """Load sparse sensor observation archive saved by SensorObservationDataset.save_npz."""
    npz_path = Path(path)
    if not npz_path.exists():
        raise ValidationError(f"Sensor archive not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as d:
        return {
            "t_s": np.asarray(d["t_s"], dtype=np.float64),
            "sensor_x_m": np.asarray(d["sensor_x_m"], dtype=np.float64),
            "sensor_y_m": np.asarray(d["sensor_y_m"], dtype=np.float64),
            "clean_temperature_K": np.asarray(d["clean_temperature_K"], dtype=np.float64),
            "noisy_temperature_K": np.asarray(d["noisy_temperature_K"], dtype=np.float64),
            "noise_std_K": float(d["noise_std_K"].item()),
            "empirical_noise_mean_K": float(d["empirical_noise_mean_K"].item()),
            "empirical_noise_std_K": float(d["empirical_noise_std_K"].item()),
            "seed": int(d["seed"].item()),
            "layout": json.loads(str(d["layout_json"].item())),
            "reference_config_hash": str(d["reference_config_hash"].item()),
            "conditions": json.loads(str(d["conditions_json"].item())),
            "material": json.loads(str(d["material_json"].item())),
            "is_synthetic_sensor_observations": bool(d["is_synthetic_sensor_observations"].item()),
        }

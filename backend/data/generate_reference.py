"""Reference Dataset v1 generation pipeline backed by the verified P1 FEM solver."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.inference.errors import ConfigurationError, ValidationError
from backend.numerical.fem_solver import FEMHeatSolver, FEMRunConfig
from backend.numerical.mesh_utils import (
    BladeMeshData,
    RectangularMeshSpec,
    create_rectangular_mesh,
    create_synthetic_holed_mesh_fixture,
    load_blade_mesh_npz,
)
from backend.physics.types import (
    BoundaryConditionType,
    BoundarySpec,
    MaterialProperties,
    ThermalConditions,
)

REFERENCE_DATASET_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class ReferenceDatasetConfig:
    """Configuration for generating a reproducible numerical Reference Dataset v1."""

    case_name: str = "blade_fixture_nominal"
    geometry_kind: str = "synthetic_holed"
    mesh_npz_path: str | None = None
    h_target_m: float = 0.0008
    rect_nx: int = 41
    rect_ny: int = 21
    dt_s: float = 0.1
    t_max_s: float = 20.0
    seed: int = 42
    material: MaterialProperties = MaterialProperties()
    conditions: ThermalConditions = ThermalConditions()

    def __post_init__(self) -> None:
        if not self.case_name or any(ch in self.case_name for ch in ("/", "\\", " ")):
            raise ValidationError(f"Invalid case_name for filename: {self.case_name!r}")
        if self.geometry_kind not in {"blade_npz", "synthetic_holed", "rectangular"}:
            raise ConfigurationError(f"Unsupported geometry_kind: {self.geometry_kind!r}")
        if self.geometry_kind == "blade_npz" and not self.mesh_npz_path:
            raise ConfigurationError("geometry_kind='blade_npz' requires mesh_npz_path")
        if self.dt_s <= 0.0 or self.t_max_s <= 0.0:
            raise ValidationError("dt_s and t_max_s must be strictly positive")

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return deterministic dictionary used for SHA-256 config hashing."""
        return {
            "schema_version": REFERENCE_DATASET_SCHEMA_VERSION,
            "case_name": self.case_name,
            "geometry_kind": self.geometry_kind,
            "mesh_npz_path": self.mesh_npz_path,
            "h_target_m": float(self.h_target_m),
            "rect_nx": int(self.rect_nx),
            "rect_ny": int(self.rect_ny),
            "dt_s": float(self.dt_s),
            "t_max_s": float(self.t_max_s),
            "seed": int(self.seed),
            "material": self.material.to_dict(),
            "conditions": self.conditions.to_dict(),
        }


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest of canonical configuration payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReferenceDatasetResult:
    """Paths and summary metadata for a generated Reference Dataset v1 artifact."""

    npz_path: Path
    manifest_path: Path
    config_hash: str
    n_frames: int
    n_nodes: int
    temperature_shape: tuple[int, int]
    is_synthetic_fixture: bool
    manifest: dict[str, Any]


def _rectangular_to_blade_mesh_data(mesh: Any) -> BladeMeshData:
    """Extract canonical edge/tag arrays from a rectangular skfem.MeshTri."""
    nodes = np.asarray(mesh.p.T, dtype=np.float64)
    tris = np.asarray(mesh.t.T, dtype=np.intp)
    tag_names = ("interior", *sorted(mesh.boundaries.keys()))
    tag_id = {name: i for i, name in enumerate(tag_names)}
    edges_list: list[NDArray[np.intp]] = []
    tags_list: list[NDArray[np.intp]] = []
    for name in sorted(mesh.boundaries.keys()):
        f_idx = mesh.boundaries[name]
        edges_list.append(mesh.facets[:, f_idx].T)
        tags_list.append(np.full(len(f_idx), tag_id[name], dtype=np.intp))
    return BladeMeshData(
        nodes=nodes,
        triangles=tris,
        boundary_edges=np.vstack(edges_list).astype(np.intp),
        boundary_tags=np.concatenate(tags_list).astype(np.intp),
        tag_names=tag_names,
        is_synthetic_fixture=True,
    )


def generate_reference_dataset(
    config: ReferenceDatasetConfig,
    *,
    output_dir: str | Path = "reference",
) -> ReferenceDatasetResult:
    """Generate Reference Dataset v1 (.npz + manifest.json) using the verified FEM solver."""
    random.seed(config.seed)
    np.random.seed(config.seed)

    if config.geometry_kind == "blade_npz":
        assert config.mesh_npz_path is not None
        mesh, mesh_data = load_blade_mesh_npz(config.mesh_npz_path, is_synthetic_fixture=False)
    elif config.geometry_kind == "synthetic_holed":
        mesh, mesh_data = create_synthetic_holed_mesh_fixture(h_target_m=config.h_target_m)
    else:
        rect_spec = RectangularMeshSpec(
            Lx_m=config.conditions.domain.Lx_m,
            Ly_m=config.conditions.domain.Ly_m,
            nx=config.rect_nx,
            ny=config.rect_ny,
        )
        mesh = create_rectangular_mesh(rect_spec)
        mesh_data = _rectangular_to_blade_mesh_data(mesh)

    sol = FEMHeatSolver().solve(
        mesh,
        config.material,
        config.conditions,
        run_config=FEMRunConfig(
            dt_s=config.dt_s, t_max_s=config.t_max_s, compute_energy_balance=True
        ),
    )

    if not np.array_equal(sol.mesh.p, mesh_data.nodes.T):
        raise RuntimeError("Mesh node ordering changed during FEM solve")

    canonical_cfg = config.to_canonical_dict()
    canonical_cfg["mesh_metadata"] = mesh_data.to_metadata_dict()
    cfg_hash = compute_config_hash(canonical_cfg)

    solver_meta = dict(sol.solver_metadata)
    if sol.energy_balance is not None:
        solver_meta["energy_balance_relative_residual"] = sol.energy_balance.relative_residual
        solver_meta["energy_balance_max_abs_residual_J_per_m"] = (
            sol.energy_balance.max_abs_residual_J_per_m
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"reference_{config.case_name}_v1"
    npz_path = out_dir / f"{stem}.npz"
    manifest_path = out_dir / f"{stem}_manifest.json"

    material_json = json.dumps(config.material.to_dict(), sort_keys=True)
    conditions_json = json.dumps(config.conditions.to_dict(), sort_keys=True)
    mesh_meta_json = json.dumps(mesh_data.to_metadata_dict(), sort_keys=True)
    solver_meta_json = json.dumps(solver_meta, sort_keys=True)

    np.savez(
        npz_path,
        t_s=np.asarray(sol.t_s, dtype=np.float64),
        temperature_K=np.asarray(sol.temperature_K, dtype=np.float64),
        nodes=np.asarray(mesh_data.nodes, dtype=np.float64),
        triangles=np.asarray(mesh_data.triangles, dtype=np.int32),
        boundary_edges=np.asarray(mesh_data.boundary_edges, dtype=np.int32),
        boundary_tags=np.asarray(mesh_data.boundary_tags, dtype=np.int32),
        tag_names=np.asarray(mesh_data.tag_names),
        material_json=np.asarray(material_json),
        conditions_json=np.asarray(conditions_json),
        mesh_metadata_json=np.asarray(mesh_meta_json),
        solver_metadata_json=np.asarray(solver_meta_json),
        config_hash=np.asarray(cfg_hash),
        seed=np.asarray(config.seed, dtype=np.int64),
        is_numerical_reference=np.asarray(True),
        schema_version=np.asarray(REFERENCE_DATASET_SCHEMA_VERSION),
    )

    nt, nn = sol.temperature_K.shape
    manifest: dict[str, Any] = {
        "schema_version": REFERENCE_DATASET_SCHEMA_VERSION,
        "case_name": config.case_name,
        "config_hash": cfg_hash,
        "seed": int(config.seed),
        "is_numerical_reference": True,
        "is_experimental_turbine_data": False,
        "provenance_note": (
            "Numerical FEM output generated by AeroTwin P1 Galerkin FEM solver; "
            "NOT experimental turbine measurements."
        ),
        "is_synthetic_fixture": mesh_data.is_synthetic_fixture,
        "npz_file": npz_path.name,
        "shapes": {
            "t_s": [int(nt)],
            "temperature_K": [int(nt), int(nn)],
            "nodes": [int(nn), 2],
            "triangles": [int(mesh_data.triangles.shape[0]), 3],
        },
        "units": {"t_s": "s", "temperature_K": "K", "nodes": "m"},
        "temperature_stats_K": {
            "min": float(np.min(sol.temperature_K)),
            "max": float(np.max(sol.temperature_K)),
            "final_mean": float(np.mean(sol.temperature_K[-1])),
        },
        "material": config.material.to_dict(),
        "conditions": config.conditions.to_dict(),
        "mesh_metadata": mesh_data.to_metadata_dict(),
        "solver_metadata": solver_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return ReferenceDatasetResult(
        npz_path=npz_path,
        manifest_path=manifest_path,
        config_hash=cfg_hash,
        n_frames=int(nt),
        n_nodes=int(nn),
        temperature_shape=(int(nt), int(nn)),
        is_synthetic_fixture=mesh_data.is_synthetic_fixture,
        manifest=manifest,
    )


def load_reference_dataset(path: str | Path) -> dict[str, Any]:
    """Load and validate a Reference Dataset v1 .npz archive."""
    npz_path = Path(path)
    if not npz_path.exists():
        raise ValidationError(f"Reference dataset not found: {npz_path}")

    required = (
        "t_s",
        "temperature_K",
        "nodes",
        "triangles",
        "boundary_edges",
        "boundary_tags",
        "tag_names",
        "material_json",
        "conditions_json",
        "mesh_metadata_json",
        "solver_metadata_json",
        "config_hash",
        "seed",
        "is_numerical_reference",
        "schema_version",
    )
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in required if k not in data.files]
        if missing:
            raise ValidationError(f"Reference dataset missing keys: {missing}")

        t_s = np.asarray(data["t_s"], dtype=np.float64)
        temp = np.asarray(data["temperature_K"], dtype=np.float64)
        nodes = np.asarray(data["nodes"], dtype=np.float64)
        if temp.shape != (t_s.shape[0], nodes.shape[0]):
            raise ValidationError(
                f"temperature_K shape {temp.shape} != ({t_s.shape[0]}, {nodes.shape[0]})"
            )
        if not np.all(np.isfinite(temp)) or not np.all(np.isfinite(t_s)):
            raise ValidationError("Reference dataset contains NaN or Inf")

        return {
            "t_s": t_s,
            "temperature_K": temp,
            "nodes": nodes,
            "triangles": np.asarray(data["triangles"], dtype=np.int32),
            "boundary_edges": np.asarray(data["boundary_edges"], dtype=np.int32),
            "boundary_tags": np.asarray(data["boundary_tags"], dtype=np.int32),
            "tag_names": tuple(str(x) for x in data["tag_names"]),
            "material": json.loads(str(data["material_json"].item())),
            "conditions": json.loads(str(data["conditions_json"].item())),
            "mesh_metadata": json.loads(str(data["mesh_metadata_json"].item())),
            "solver_metadata": json.loads(str(data["solver_metadata_json"].item())),
            "config_hash": str(data["config_hash"].item()),
            "seed": int(data["seed"].item()),
            "is_numerical_reference": bool(data["is_numerical_reference"].item()),
            "schema_version": str(data["schema_version"].item()),
        }


def build_default_reference_suite(
    base_conditions: ThermalConditions,
    base_material: MaterialProperties,
    *,
    geometry_kind: str = "synthetic_holed",
    mesh_npz_path: str | None = None,
    h_target_m: float = 0.0006,
    dt_s: float = 0.1,
    t_max_s: float = 20.0,
    seed: int = 42,
) -> list[ReferenceDatasetConfig]:
    """Construct multi-condition Reference Dataset v1 configurations (nominal + ID/OOD)."""

    def _with_cond(
        *,
        case_name: str,
        h_scale: float | None = None,
        T_gas_peak_K: float | None = None,
    ) -> ThermalConditions:
        peak = (
            float(T_gas_peak_K)
            if T_gas_peak_K is not None
            else base_conditions.peak_gas_temperature_K
        )
        top_bc = BoundarySpec(
            bc_type=BoundaryConditionType.ROBIN,
            h_W_per_m2K=base_conditions.top_outer.h_W_per_m2K,
            T_inf_K=base_conditions.top_outer.T_inf_K,
            T_inf_peak_K=peak,
            ramp_time_s=base_conditions.gas_ramp_time_s,
            ramp_profile=base_conditions.top_outer.ramp_profile,
        )
        return ThermalConditions(
            case_name=case_name,
            is_thermal_shock=base_conditions.is_thermal_shock,
            initial_temperature_K=base_conditions.initial_temperature_K,
            peak_gas_temperature_K=peak,
            gas_ramp_time_s=base_conditions.gas_ramp_time_s,
            h_scale=float(h_scale) if h_scale is not None else base_conditions.h_scale,
            nominal_heat_source_W_per_m3=base_conditions.nominal_heat_source_W_per_m3,
            domain=base_conditions.domain,
            top_outer=top_bc,
            bottom_cooling=base_conditions.bottom_cooling,
            left_wall=base_conditions.left_wall,
            right_wall=base_conditions.right_wall,
        )

    scenarios: list[tuple[str, ThermalConditions, MaterialProperties, str]] = [
        (
            "blade_fixture_nominal",
            _with_cond(case_name="blade_fixture_nominal"),
            base_material,
            "train_nominal",
        ),
        (
            "blade_fixture_high_conv",
            _with_cond(case_name="blade_fixture_high_conv", h_scale=1.5),
            base_material,
            "parametric_in_range",
        ),
        (
            "blade_fixture_low_conv",
            _with_cond(case_name="blade_fixture_low_conv", h_scale=0.6),
            base_material,
            "parametric_in_range",
        ),
        (
            "blade_fixture_hot_gas_ood",
            _with_cond(case_name="blade_fixture_hot_gas_ood", T_gas_peak_K=1600.0),
            base_material,
            "parametric_out_of_range",
        ),
        (
            "blade_fixture_low_k",
            _with_cond(case_name="blade_fixture_low_k"),
            MaterialProperties(
                k_W_per_mK=15.0,
                rho_kg_per_m3=base_material.rho_kg_per_m3,
                cp_J_per_kgK=base_material.cp_J_per_kgK,
            ),
            "parametric_material_variation",
        ),
    ]
    return [
        ReferenceDatasetConfig(
            case_name=name,
            geometry_kind=geometry_kind,
            mesh_npz_path=mesh_npz_path,
            h_target_m=h_target_m,
            dt_s=dt_s,
            t_max_s=t_max_s,
            seed=seed,
            material=mat,
            conditions=cond,
        )
        for name, cond, mat, _ in scenarios
    ]


def generate_reference_suite(
    configs: list[ReferenceDatasetConfig],
    *,
    output_dir: str | Path = "reference",
    suite_name: str = "reference_suite_v1",
) -> tuple[list[ReferenceDatasetResult], Path]:
    """Generate multiple Reference Dataset v1 archives and write a suite index manifest."""
    if not configs:
        raise ValidationError("configs list for generate_reference_suite must be non-empty")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [generate_reference_dataset(cfg, output_dir=out_dir) for cfg in configs]
    suite_manifest = {
        "schema_version": REFERENCE_DATASET_SCHEMA_VERSION,
        "suite_name": suite_name,
        "n_cases": len(results),
        "is_numerical_reference": True,
        "is_experimental_turbine_data": False,
        "cases": [
            {
                "case_name": r.manifest["case_name"],
                "npz_file": r.npz_path.name,
                "manifest_file": r.manifest_path.name,
                "config_hash": r.config_hash,
                "n_frames": r.n_frames,
                "n_nodes": r.n_nodes,
                "h_scale": r.manifest["conditions"]["h_scale"],
                "peak_gas_temperature_K": r.manifest["conditions"]["peak_gas_temperature_K"],
                "k_W_per_mK": r.manifest["material"]["k_W_per_mK"],
                "temperature_stats_K": r.manifest["temperature_stats_K"],
                "energy_balance_relative_residual": r.manifest["solver_metadata"].get(
                    "energy_balance_relative_residual"
                ),
            }
            for r in results
        ],
    }
    suite_path = out_dir / f"{suite_name}_manifest.json"
    suite_path.write_text(json.dumps(suite_manifest, indent=2), encoding="utf-8")
    return results, suite_path

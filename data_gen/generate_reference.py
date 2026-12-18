"""CLI entrypoint for generating Reference Dataset v1 (.npz + manifest.json)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.data.generate_reference import (
    ReferenceDatasetConfig,
    build_default_reference_suite,
    generate_reference_dataset,
    generate_reference_suite,
    load_reference_dataset,
)
from backend.physics.types import MaterialProperties, ThermalConditions

__all__ = [
    "ReferenceDatasetConfig",
    "build_default_reference_suite",
    "generate_reference_dataset",
    "generate_reference_suite",
    "load_reference_dataset",
    "main",
]


def main() -> None:
    """Parse CLI arguments and generate Reference Dataset v1."""
    parser = argparse.ArgumentParser(
        description="Generate numerical Reference Dataset v1 for AeroTwin"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/configurations/default_thermal.yaml"),
        help="Path to thermal YAML configuration",
    )
    parser.add_argument(
        "--case-name",
        type=str,
        default="blade_fixture_nominal",
        help="Case identifier used in output filenames",
    )
    parser.add_argument(
        "--geometry",
        choices=("synthetic_holed", "blade_npz", "rectangular"),
        default="synthetic_holed",
        help="Mesh source geometry",
    )
    parser.add_argument(
        "--mesh-npz",
        type=str,
        default=None,
        help="Path to Person 3 blade_v1.npz when --geometry=blade_npz",
    )
    parser.add_argument("--h-target", type=float, default=0.0008, help="Fixture mesh size (m)")
    parser.add_argument("--dt", type=float, default=0.1, help="Backward Euler step (s)")
    parser.add_argument("--t-max", type=float, default=20.0, help="Simulation duration (s)")
    parser.add_argument("--h-scale", type=float, default=None, help="Override outer h_scale")
    parser.add_argument("--k", type=float, default=None, help="Override conductivity W/(m*K)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    parser.add_argument("--out-dir", type=Path, default=Path("reference"), help="Output directory")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Generate multi-condition Reference Dataset v1 suite instead of single case",
    )
    args = parser.parse_args()

    conditions, base_material, _ = ThermalConditions.from_yaml(args.config)
    if args.h_scale is not None:
        conditions = ThermalConditions(
            case_name=conditions.case_name,
            is_thermal_shock=conditions.is_thermal_shock,
            initial_temperature_K=conditions.initial_temperature_K,
            peak_gas_temperature_K=conditions.peak_gas_temperature_K,
            gas_ramp_time_s=conditions.gas_ramp_time_s,
            h_scale=float(args.h_scale),
            nominal_heat_source_W_per_m3=conditions.nominal_heat_source_W_per_m3,
            domain=conditions.domain,
            top_outer=conditions.top_outer,
            bottom_cooling=conditions.bottom_cooling,
            left_wall=conditions.left_wall,
            right_wall=conditions.right_wall,
        )
    material = (
        MaterialProperties(
            k_W_per_mK=float(args.k),
            rho_kg_per_m3=base_material.rho_kg_per_m3,
            cp_J_per_kgK=base_material.cp_J_per_kgK,
        )
        if args.k is not None
        else base_material
    )

    if args.suite:
        configs = build_default_reference_suite(
            conditions,
            material,
            geometry_kind=args.geometry,
            mesh_npz_path=args.mesh_npz,
            h_target_m=args.h_target,
            dt_s=args.dt,
            t_max_s=args.t_max,
            seed=args.seed,
        )
        results, suite_path = generate_reference_suite(configs, output_dir=args.out_dir)
        print(
            json.dumps(
                {
                    "suite_manifest": str(suite_path),
                    "n_cases": len(results),
                    "cases": [r.manifest["case_name"] for r in results],
                },
                indent=2,
            )
        )
        return

    cfg = ReferenceDatasetConfig(
        case_name=args.case_name,
        geometry_kind=args.geometry,
        mesh_npz_path=args.mesh_npz,
        h_target_m=args.h_target,
        dt_s=args.dt,
        t_max_s=args.t_max,
        seed=args.seed,
        material=material,
        conditions=conditions,
    )
    res = generate_reference_dataset(cfg, output_dir=args.out_dir)
    print(
        json.dumps(
            {
                "npz_path": str(res.npz_path),
                "manifest_path": str(res.manifest_path),
                "config_hash": res.config_hash,
                "temperature_shape": list(res.temperature_shape),
                "is_synthetic_fixture": res.is_synthetic_fixture,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

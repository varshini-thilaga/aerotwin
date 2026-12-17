"""Reproducible Day 6 script: blade-fixture FEM convergence, plots, and Reference Dataset v1."""

from __future__ import annotations

import json
from pathlib import Path

from backend.data import ReferenceDatasetConfig, generate_reference_dataset
from backend.numerical import (
    generate_day6_blade_plots,
    run_blade_mesh_convergence,
    run_blade_timestep_convergence,
)
from backend.physics import ThermalConditions

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "experiments" / "configurations" / "default_thermal.yaml"
FIGURES_DIR = REPO_ROOT / "experiments" / "figures" / "day6_blade"
RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "day6_blade_validation.json"
REFERENCE_DIR = REPO_ROOT / "reference"


def main() -> None:
    """Run Day 6 blade-fixture convergence studies, plots, and Reference Dataset v1."""
    conditions, material, _ = ThermalConditions.from_yaml(CONFIG_PATH)

    mesh_rows, solutions = run_blade_mesh_convergence(
        conditions=conditions,
        material=material,
        h_targets_m=(0.0016, 0.0010, 0.0006, 0.0004),
        labels=("coarse", "medium", "fine", "reference"),
        dt_s=0.25,
        t_max_s=20.0,
    )
    # Fine mesh solution & data for visualization
    fine_sol, fine_mesh_data = solutions[2]
    dt_rows = run_blade_timestep_convergence(
        mesh=fine_sol.mesh,
        conditions=conditions,
        material=material,
        dts_s=(1.0, 0.5, 0.25, 0.125, 0.05),
        t_max_s=20.0,
    )
    plots = generate_day6_blade_plots(
        sol=fine_sol,
        mesh_data=fine_mesh_data,
        mesh_conv_rows=mesh_rows,
        dt_conv_rows=dt_rows,
        output_dir=FIGURES_DIR,
    )

    ref_cfg = ReferenceDatasetConfig(
        case_name="blade_fixture_nominal",
        geometry_kind="synthetic_holed",
        h_target_m=0.0006,
        dt_s=0.1,
        t_max_s=20.0,
        seed=42,
        material=material,
        conditions=conditions,
    )
    ref_res = generate_reference_dataset(ref_cfg, output_dir=REFERENCE_DIR)

    payload = {
        "note": (
            "Executed on clearly labeled synthetic multiply-connected holed fixture because "
            "Person 3's blade_v1.npz is on remote branch origin/Pasupuleti-Lakshmi-Sowmya-sri "
            "and not merged into varshini-C-R."
        ),
        "mesh_convergence": mesh_rows,
        "timestep_convergence": dt_rows,
        "reference_dataset": {
            "npz_path": str(ref_res.npz_path),
            "manifest_path": str(ref_res.manifest_path),
            "config_hash": ref_res.config_hash,
            "n_frames": ref_res.n_frames,
            "n_nodes": ref_res.n_nodes,
            "temperature_shape": list(ref_res.temperature_shape),
            "is_synthetic_fixture": ref_res.is_synthetic_fixture,
            "temperature_stats_K": ref_res.manifest["temperature_stats_K"],
            "energy_balance_relative_residual": ref_res.manifest["solver_metadata"][
                "energy_balance_relative_residual"
            ],
        },
        "generated_plots": [str(p) for p in plots],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

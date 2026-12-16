"""Reproducible Day 5 verification script: 2D MMS, mesh/dt convergence, and energy balance."""

from __future__ import annotations

import json
from pathlib import Path

from backend.numerical import (
    FEMRunConfig,
    RectangularMeshSpec,
    generate_day5_convergence_plots,
    run_1d_robin_mesh_convergence,
    run_1d_robin_timestep_convergence,
    run_1d_robin_validation,
    run_2d_mms_spatial_convergence,
    run_default_ramped_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "experiments" / "configurations" / "default_thermal.yaml"
FIGURES_DIR = REPO_ROOT / "experiments" / "figures" / "day5_fem"
RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "day5_fem_convergence.json"


def main() -> None:
    """Execute Day 5 verification suite and save plots and JSON results."""
    primary_1d = run_1d_robin_validation(
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=41, ny=41),
        run_config=FEMRunConfig(dt_s=0.05, t_max_s=20.0, compute_energy_balance=True),
        figures_dir=FIGURES_DIR,
    )
    mms_rows = run_2d_mms_spatial_convergence(
        resolutions=((11, 6), (21, 11), (41, 21), (81, 41)),
        dt_s=0.1,
        t_max_s=2.0,
    )
    mesh_1d_rows = run_1d_robin_mesh_convergence(
        resolutions=((11, 11), (21, 21), (41, 41), (81, 81)),
        dt_s=0.02,
        t_max_s=20.0,
    )
    dt_rows = run_1d_robin_timestep_convergence(
        dts_s=(0.8, 0.4, 0.2, 0.1, 0.05),
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=11, ny=81),
        t_max_s=10.0,
    )
    default_sol, default_summary = run_default_ramped_benchmark(
        config_path=CONFIG_PATH,
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=41, ny=41),
        run_config=FEMRunConfig(dt_s=0.05, t_max_s=20.0, compute_energy_balance=True),
    )
    conv_plots = generate_day5_convergence_plots(
        mms_rows=mms_rows,
        dt_rows=dt_rows,
        default_sol=default_sol,
        output_dir=FIGURES_DIR,
    )

    payload = {
        "primary_1d_robin_validation": primary_1d,
        "mms_2d_spatial_convergence": mms_rows,
        "benchmark_1d_mesh_convergence": mesh_1d_rows,
        "benchmark_1d_timestep_convergence": dt_rows,
        "default_ramped_benchmark": default_summary,
        "day5_convergence_plots": [str(p) for p in conv_plots],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

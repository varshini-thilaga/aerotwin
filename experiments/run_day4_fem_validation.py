"""Reproducible Day 4 script: 2D rectangular P1 FEM vs 1D analytical validation and plots."""

from __future__ import annotations

import json
import math
from pathlib import Path

from backend.numerical import FEMRunConfig, RectangularMeshSpec, run_1d_robin_validation

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "experiments" / "figures" / "day4_fem"
RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "day4_fem_validation.json"


def main() -> None:
    """Run primary 1D Robin validation, dt-refinement check, and save plots and metrics."""
    primary = run_1d_robin_validation(
        mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=41, ny=41),
        run_config=FEMRunConfig(dt_s=0.05, t_max_s=20.0, compute_energy_balance=True),
        figures_dir=FIGURES_DIR,
        results_json_path=None,
    )

    dt_study = []
    for dt in (0.4, 0.2, 0.1, 0.05):
        res = run_1d_robin_validation(
            mesh_spec=RectangularMeshSpec(Lx_m=0.02, Ly_m=0.01, nx=11, ny=61),
            run_config=FEMRunConfig(dt_s=dt, t_max_s=10.0, compute_energy_balance=False),
        )
        dt_study.append(
            {
                "dt_s": dt,
                "final_rmse_K": res["final_time_metrics"]["rmse_K"],
                "final_max_abs_error_K": res["final_time_metrics"]["max_abs_error_K"],
                "overall_scaled_rel_l2": res["overall_metrics"]["scaled_relative_l2_error"],
            }
        )

    for idx in range(1, len(dt_study)):
        prev_err = dt_study[idx - 1]["final_rmse_K"]
        curr_err = dt_study[idx]["final_rmse_K"]
        dt_study[idx]["observed_temporal_order"] = math.log2(prev_err / curr_err)

    primary["dt_refinement_study"] = dt_study
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(primary, indent=2), encoding="utf-8")
    print(json.dumps(primary, indent=2))


if __name__ == "__main__":
    main()

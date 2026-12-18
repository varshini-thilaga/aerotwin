"""Reproducible Day 7 script: blade FEM validation, Reference Dataset v1 suite, and sensors."""

from __future__ import annotations

import json
from pathlib import Path

from backend.data import (
    SensorLayout,
    build_default_reference_suite,
    create_spatiotemporal_splits,
    generate_reference_suite,
    load_reference_dataset,
    sample_sensor_observations,
)
from backend.numerical import (
    generate_day6_blade_plots,
    plot_sensor_observations,
    run_blade_mesh_convergence,
    run_blade_timestep_convergence,
)
from backend.physics import ThermalConditions

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "experiments" / "configurations" / "default_thermal.yaml"
FIGURES_DIR = REPO_ROOT / "experiments" / "figures" / "day7_blade"
RESULTS_PATH = REPO_ROOT / "experiments" / "results" / "day7_blade_and_dataset.json"
REFERENCE_DIR = REPO_ROOT / "reference"


def main() -> None:
    """Execute Day 7 validation, multi-condition Reference Dataset v1, and sensor sampling."""
    conditions, material, _ = ThermalConditions.from_yaml(CONFIG_PATH)

    # 1. Mesh & time-step convergence + energy balance on fine mesh
    mesh_rows, solutions = run_blade_mesh_convergence(
        conditions=conditions,
        material=material,
        h_targets_m=(0.0016, 0.0010, 0.0006, 0.0004),
        labels=("coarse", "medium", "fine", "reference"),
        dt_s=0.25,
        t_max_s=20.0,
    )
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

    # 2. Multi-condition Reference Dataset v1 suite (5 scenarios)
    suite_cfgs = build_default_reference_suite(
        conditions,
        material,
        geometry_kind="synthetic_holed",
        h_target_m=0.0006,
        dt_s=0.1,
        t_max_s=20.0,
        seed=42,
    )
    suite_results, suite_manifest_path = generate_reference_suite(
        suite_cfgs, output_dir=REFERENCE_DIR, suite_name="reference_suite_v1"
    )
    nominal_res = suite_results[0]
    nominal_ref = load_reference_dataset(nominal_res.npz_path)

    # 3. Deterministic spatiotemporal split & training-only normalization stats
    split = create_spatiotemporal_splits(
        nominal_ref["nodes"],
        nominal_ref["t_s"],
        nominal_ref["temperature_K"],
        t_interp_max_s=15.0,
        seed=42,
    )
    split_path = split.save_json(REFERENCE_DIR / "splits_nominal_v1.json")

    # 4. Sparse noisy sensor sampling (multiple densities & noise levels)
    sensor_summaries: list[dict[str, object]] = []
    primary_obs = None
    for n_sens, noise_std in ((8, 2.0), (16, 2.0), (16, 5.0), (32, 2.0)):
        layout = SensorLayout(strategy="interior_uniform", n_sensors=n_sens, seed=42)
        obs = sample_sensor_observations(
            nominal_ref,
            layout,
            noise_std_K=noise_std,
            time_stride=2,
            seed=42,
        )
        out_sensor = REFERENCE_DIR / f"sensors_nominal_n{n_sens}_std{int(noise_std)}_v1.npz"
        obs.save_npz(out_sensor)
        if n_sens == 16 and noise_std == 2.0:
            primary_obs = obs
        sensor_summaries.append(
            {
                "n_sensors": obs.n_sensors,
                "n_times": obs.n_times,
                "noise_std_K": obs.noise_std_K,
                "empirical_noise_mean_K": obs.empirical_noise_mean_K,
                "empirical_noise_std_K": obs.empirical_noise_std_K,
                "npz_file": out_sensor.name,
            }
        )

    assert primary_obs is not None
    sensor_plot = plot_sensor_observations(
        nodes=nominal_ref["nodes"],
        triangles=nominal_ref["triangles"],
        final_temperature_K=nominal_ref["temperature_K"][-1],
        sensor_x_m=primary_obs.sensor_x_m,
        sensor_y_m=primary_obs.sensor_y_m,
        t_s=primary_obs.t_s,
        clean_sensor_K=primary_obs.clean_temperature_K,
        noisy_sensor_K=primary_obs.noisy_temperature_K,
        noise_std_K=primary_obs.noise_std_K,
        output_path=FIGURES_DIR / "blade_sensor_observations.png",
    )
    all_plots = [*plots, sensor_plot]

    payload = {
        "mesh_convergence": mesh_rows,
        "timestep_convergence": dt_rows,
        "reference_suite_manifest": str(suite_manifest_path),
        "reference_cases": [
            {
                "case_name": r.manifest["case_name"],
                "npz_path": str(r.npz_path),
                "npz_size_bytes": r.npz_path.stat().st_size,
                "n_frames": r.n_frames,
                "n_nodes": r.n_nodes,
                "config_hash": r.config_hash,
                "temperature_stats_K": r.manifest["temperature_stats_K"],
                "energy_balance_relative_residual": r.manifest["solver_metadata"][
                    "energy_balance_relative_residual"
                ],
            }
            for r in suite_results
        ],
        "split_manifest": str(split_path),
        "split_summary": split.to_manifest_dict(),
        "sensor_datasets": sensor_summaries,
        "generated_plots": [str(p) for p in all_plots],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

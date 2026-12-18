"""Sparse sensor sampling CLI and re-exports for AeroTwin Day 7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.data.sensors import (
    SensorLayout,
    SensorObservationDataset,
    load_sensor_observations,
    resolve_sensor_coordinates,
    sample_sensor_observations,
)

__all__ = [
    "SensorLayout",
    "SensorObservationDataset",
    "load_sensor_observations",
    "main",
    "resolve_sensor_coordinates",
    "sample_sensor_observations",
]


def main() -> None:
    """Sample sparse noisy sensor observations from a Reference Dataset v1 .npz file."""
    parser = argparse.ArgumentParser(
        description="Generate reproducible sparse noisy sensor observations from FEM reference"
    )
    parser.add_argument("--reference", type=Path, required=True, help="Reference .npz path")
    parser.add_argument(
        "--strategy",
        choices=SensorLayout.SUPPORTED_STRATEGIES,
        default="interior_uniform",
    )
    parser.add_argument("--n-sensors", type=int, default=16)
    parser.add_argument("--noise-std", type=float, default=2.0, help="Gaussian noise std (K)")
    parser.add_argument("--time-stride", type=int, default=2, help="Temporal subsampling stride")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True, help="Output sensor .npz path")
    args = parser.parse_args()

    layout = SensorLayout(strategy=args.strategy, n_sensors=args.n_sensors, seed=args.seed)
    obs = sample_sensor_observations(
        args.reference,
        layout,
        noise_std_K=args.noise_std,
        time_stride=args.time_stride,
        seed=args.seed,
    )
    out_path = obs.save_npz(args.out)
    print(
        json.dumps(
            {
                "sensor_npz": str(out_path),
                "n_times": obs.n_times,
                "n_sensors": obs.n_sensors,
                "noise_std_K": obs.noise_std_K,
                "empirical_noise_mean_K": obs.empirical_noise_mean_K,
                "empirical_noise_std_K": obs.empirical_noise_std_K,
                "reference_config_hash": obs.reference_config_hash,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

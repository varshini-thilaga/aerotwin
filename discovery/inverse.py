"""Inverse parameter estimation of thermal conductivity (k) and convection (h).

This module builds directly on :mod:`discovery.identifiability` without duplicating
sensitivity, Fisher Information Matrix, or optimization primitives. It provides:

- Sensor-data adapters for ``ObservationData``, M1 ``ObservationBatch``, and Person 1's
  ``SensorObservationDataset`` / ``.npz`` archives.
- Configurable multi-start log-space estimation of ``k_W_per_mK``, ``h_top_W_per_m2K``,
  ``h_cool_W_per_m2K``, and ``alpha_m2_per_s`` via ``InverseThermalEstimator`` and
  ``estimate_k_and_h``.
- Weighted residual diagnostics and Module 2 recovery evaluation metrics
  (``evaluate_inverse_recovery``).
- Direct compatibility with AeroTwin's ``ParameterEstimateResult`` contract,
  ``ScientificEngine``, and Person 1's ``FEMHeatSolver``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from discovery.identifiability import (
    DEFAULT_PARAM_BOUNDS,
    PARAM_UNITS,
    ForwardModelFn,
    ObservationData,
    ParameterEstimationOutput,
    ThermalProblemSpec,
    analytical_robin_slab_temperature,
    estimate_parameters_nls,
    make_fem_solver_forward,
    make_scientific_engine_forward,
)

DEFAULT_ESTIMATOR_BOUNDS: dict[str, tuple[float, float]] = {
    **DEFAULT_PARAM_BOUNDS,
    "k_W_per_mK": (1.0, 120.0),
    "h_top_W_per_m2K": (10.0, 10_000.0),
    "h_cool_W_per_m2K": (10.0, 10_000.0),
}


@dataclass(frozen=True)
class InverseEstimationConfig:
    """Configuration for inverse estimation of thermal conductivity and convection."""

    param_names: tuple[str, ...] = ("k_W_per_mK", "h_top_W_per_m2K")
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_ESTIMATOR_BOUNDS)
    )
    max_nfev: int = 200
    condition_threshold: float = 1e4
    confidence_level: float = 0.95
    n_restarts: int = 1
    restart_spread_log: float = 0.35
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.param_names:
            raise ValueError("param_names must be non-empty")
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError(f"param_names must not contain duplicates: {self.param_names}")
        for name in self.param_names:
            if name not in PARAM_UNITS:
                raise ValueError(f"Unsupported parameter {name!r}")
            if name not in self.bounds:
                raise ValueError(f"Missing bounds for parameter {name!r}")
            lo, hi = self.bounds[name]
            if lo <= 0.0 or hi <= lo:
                raise ValueError(f"Invalid positive bounds for {name!r}: {(lo, hi)}")
        if int(self.max_nfev) < 1:
            raise ValueError("max_nfev must be >= 1")
        if float(self.condition_threshold) <= 1.0:
            raise ValueError("condition_threshold must be > 1.0")
        if not (0.0 < float(self.confidence_level) < 1.0):
            raise ValueError(
                f"confidence_level must lie strictly in (0, 1), got {self.confidence_level}"
            )
        if int(self.n_restarts) < 1:
            raise ValueError("n_restarts must be >= 1")
        if float(self.restart_spread_log) <= 0.0:
            raise ValueError("restart_spread_log must be > 0.0")

    @classmethod
    def from_flags(
        cls,
        *,
        estimate_k: bool = True,
        estimate_h_top: bool = True,
        estimate_h_cool: bool = False,
        estimate_alpha: bool = False,
        **kwargs: Any,
    ) -> InverseEstimationConfig:
        """Construct config from boolean parameter selection flags."""
        if estimate_k and estimate_alpha:
            raise ValueError(
                "Cannot jointly estimate k_W_per_mK and alpha_m2_per_s with fixed rho*cp"
            )
        selected: list[str] = []
        if estimate_k:
            selected.append("k_W_per_mK")
        if estimate_alpha:
            selected.append("alpha_m2_per_s")
        if estimate_h_top:
            selected.append("h_top_W_per_m2K")
        if estimate_h_cool:
            selected.append("h_cool_W_per_m2K")
        if not selected:
            raise ValueError("At least one parameter must be selected for estimation")
        return cls(param_names=tuple(selected), **kwargs)


@dataclass(frozen=True)
class MultiStartEstimationResult:
    """Best inverse estimate paired with confidence intervals, spread, and convergence."""

    best: ParameterEstimationOutput
    confidence_level: float
    confidence_intervals: dict[str, tuple[float, float]]
    wrms_obs: float
    restart_estimates: tuple[dict[str, float], ...]
    restart_rms_K: tuple[float, ...]
    restart_converged: tuple[bool, ...]
    parameter_spread_std: dict[str, float]

    @property
    def estimates(self) -> dict[str, float]:
        """Point estimates of target parameters in SI units."""
        return self.best.estimates

    @property
    def uncertainties(self) -> dict[str, float]:
        """CRLB 1-sigma standard errors in SI units."""
        return self.best.uncertainties

    @property
    def converged(self) -> bool:
        """Whether the selected nonlinear least-squares run converged."""
        return self.best.converged

    def to_parameter_estimate_result(self, metadata: Any) -> Any:
        """Convert to ``backend.inference.contracts.ParameterEstimateResult``."""
        res = self.best.to_parameter_estimate_result(metadata)
        res.sensitivity["confidence_level"] = self.confidence_level
        res.sensitivity["confidence_intervals"] = {
            k: list(v) for k, v in self.confidence_intervals.items()
        }
        res.sensitivity["wrms_obs"] = self.wrms_obs
        res.sensitivity["residual_rms_K"] = self.best.residual_rms_K
        res.sensitivity["n_restarts"] = len(self.restart_estimates)
        res.sensitivity["restart_parameter_spread_std"] = dict(self.parameter_spread_std)
        return res


@dataclass(frozen=True)
class InverseRecoveryMetrics:
    """Module 2 multi-seed accuracy, efficiency, and calibration metrics."""

    param_names: tuple[str, ...]
    n_runs: int
    mean_estimate: dict[str, float]
    bias: dict[str, float]
    rmse: dict[str, float]
    relative_error: dict[str, float]
    crlb_efficiency_ratio: dict[str, float]
    coverage_95: dict[str, float]
    mean_residual_rms_K: float
    mean_wrms_obs: float
    convergence_rate: float
    mean_n_fev: float


def problem_spec_from_dicts(
    conditions_dict: Mapping[str, Any],
    material_dict: Mapping[str, Any],
) -> ThermalProblemSpec:
    """Build ``ThermalProblemSpec`` from serialized AeroTwin condition and material dicts."""
    domain = conditions_dict["domain"]
    top = conditions_dict["top_outer"]
    bottom = conditions_dict["bottom_cooling"]
    h_scale = float(conditions_dict.get("h_scale", 1.0))
    raw_h_top = top.get("h_W_per_m2K")
    raw_h_cool = bottom.get("h_W_per_m2K")
    t_cool = bottom.get("T_inf_K")
    return ThermalProblemSpec(
        Lx_m=float(domain["Lx_m"]),
        Ly_m=float(domain["Ly_m"]),
        t_max_s=float(domain["t_max_s"]),
        x_min_m=float(domain.get("x_min_m", 0.0)),
        y_min_m=float(domain.get("y_min_m", 0.0)),
        k_W_per_mK=float(material_dict["k_W_per_mK"]),
        rho_kg_per_m3=float(material_dict["rho_kg_per_m3"]),
        cp_J_per_kgK=float(material_dict["cp_J_per_kgK"]),
        h_top_W_per_m2K=0.0 if raw_h_top is None else h_scale * float(raw_h_top),
        h_cool_W_per_m2K=0.0 if raw_h_cool is None else float(raw_h_cool),
        T0_K=float(conditions_dict["initial_temperature_K"]),
        T_gas_K=float(conditions_dict["peak_gas_temperature_K"]),
        T_cool_K=float(conditions_dict["initial_temperature_K"] if t_cool is None else t_cool),
        Q_W_per_m3=float(conditions_dict.get("nominal_heat_source_W_per_m3", 0.0)),
    )


def observations_from_sensor_dataset(
    dataset: Any,
    *,
    use_noisy: bool = True,
    t_min_s: float | None = None,
    t_max_s: float | None = None,
    noise_std_override_K: float | None = None,
) -> tuple[ObservationData, ThermalProblemSpec]:
    """Convert Person 1's ``SensorObservationDataset`` into ``ObservationData`` + spec."""
    t_s = np.asarray(dataset.t_s, dtype=np.float64)
    sx = np.asarray(dataset.sensor_x_m, dtype=np.float64)
    sy = np.asarray(dataset.sensor_y_m, dtype=np.float64)
    temp_2d = np.asarray(
        dataset.noisy_temperature_K if use_noisy else dataset.clean_temperature_K,
        dtype=np.float64,
    )
    if temp_2d.shape != (t_s.size, sx.size) or sy.shape != sx.shape:
        raise ValueError(
            f"Sensor dataset shape mismatch: temp={temp_2d.shape}, t={t_s.shape}, sx={sx.shape}"
        )

    time_mask = np.ones(t_s.size, dtype=bool)
    if t_min_s is not None:
        time_mask &= t_s >= float(t_min_s)
    if t_max_s is not None:
        time_mask &= t_s <= float(t_max_s)
    if not np.any(time_mask):
        raise ValueError("No sensor timestamps remain after applying [t_min_s, t_max_s] filter")

    t_sel = t_s[time_mask]
    temp_sel = temp_2d[time_mask]
    t_grid, x_grid = np.meshgrid(t_sel, sx, indexing="ij")
    _, y_grid = np.meshgrid(t_sel, sy, indexing="ij")

    raw_noise = float(dataset.noise_std_K)
    if noise_std_override_K is not None:
        noise = float(noise_std_override_K)
    elif raw_noise > 0.0:
        noise = raw_noise
    else:
        noise = 1.0  # Clean observations need positive weight for NLS/FIM.

    obs = ObservationData(
        x_m=x_grid.ravel(),
        y_m=y_grid.ravel(),
        t_s=t_grid.ravel(),
        temperature_K=temp_sel.ravel(),
        noise_std_K=noise,
    )
    spec = problem_spec_from_dicts(dataset.conditions, dataset.material)
    return obs, spec


def load_observations_from_sensor_archive(
    path: str | Path,
    *,
    use_noisy: bool = True,
    t_min_s: float | None = None,
    t_max_s: float | None = None,
    noise_std_override_K: float | None = None,
) -> tuple[ObservationData, ThermalProblemSpec]:
    """Load sparse observations from an archive saved by ``SensorObservationDataset.save_npz``."""
    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Sensor archive not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as d:

        class _LoadedDataset:
            t_s = np.asarray(d["t_s"], dtype=np.float64)
            sensor_x_m = np.asarray(d["sensor_x_m"], dtype=np.float64)
            sensor_y_m = np.asarray(d["sensor_y_m"], dtype=np.float64)
            clean_temperature_K = np.asarray(d["clean_temperature_K"], dtype=np.float64)
            noisy_temperature_K = np.asarray(d["noisy_temperature_K"], dtype=np.float64)
            noise_std_K = float(d["noise_std_K"].item())
            conditions = json.loads(str(d["conditions_json"].item()))
            material = json.loads(str(d["material_json"].item()))

    return observations_from_sensor_dataset(
        _LoadedDataset,
        use_noisy=use_noisy,
        t_min_s=t_min_s,
        t_max_s=t_max_s,
        noise_std_override_K=noise_std_override_K,
    )


def _coerce_observations_and_spec(
    observations: ObservationData | Any,
    initial_spec: ThermalProblemSpec | None,
) -> tuple[ObservationData, ThermalProblemSpec]:
    """Normalize ``ObservationData`` or AeroTwin ``ObservationBatch`` with base spec."""
    if isinstance(observations, ObservationData):
        spec = initial_spec if initial_spec is not None else ThermalProblemSpec()
        return observations, spec

    # Duck-typed Person 1 SensorObservationDataset (t_s, sensor_x_m, sensor_y_m, ...)
    if hasattr(observations, "sensor_x_m") and hasattr(observations, "sensor_y_m"):
        obs, parsed_spec = observations_from_sensor_dataset(observations)
        return obs, (initial_spec if initial_spec is not None else parsed_spec)

    # Duck-typed AeroTwin ObservationBatch (x_m, y_m, t_s, temperature_K, conditions, ...)
    if hasattr(observations, "conditions") and hasattr(observations, "temperature_K"):
        obs = ObservationData.from_observation_batch(observations)
        if initial_spec is not None:
            spec = initial_spec
        else:
            known_mat = getattr(observations, "known_material", None)
            if known_mat is None:
                from types import SimpleNamespace

                known_mat = SimpleNamespace(
                    k_W_per_mK=20.0, rho_kg_per_m3=8200.0, cp_J_per_kgK=500.0
                )
            spec = ThermalProblemSpec.from_aerotwin_types(observations.conditions, known_mat)
        return obs, spec

    raise TypeError(
        "observations must be ObservationData, SensorObservationDataset, or ObservationBatch, "
        f"got {type(observations).__name__}"
    )


def _compute_confidence_intervals(
    estimates: Mapping[str, float],
    uncertainties: Mapping[str, float],
    confidence_level: float,
) -> dict[str, tuple[float, float]]:
    """Compute symmetric Wald confidence intervals from CRLB standard errors."""
    z_crit = float(norm.ppf(0.5 + 0.5 * confidence_level))
    intervals: dict[str, tuple[float, float]] = {}
    for name, est in estimates.items():
        std = float(uncertainties[name])
        if not math.isfinite(std):
            intervals[name] = (float("-inf"), float("inf"))
        else:
            half_width = z_crit * std
            intervals[name] = (float(est - half_width), float(est + half_width))
    return intervals


def _compute_wrms(
    forward_fn: ForwardModelFn,
    obs: ObservationData,
    spec: ThermalProblemSpec,
) -> float:
    pred = np.asarray(forward_fn(obs.x_m, obs.y_m, obs.t_s, spec), dtype=np.float64)
    noise = obs.noise_vector()
    return float(np.sqrt(np.mean(((pred - obs.temperature_K) / noise) ** 2)))


def _generate_restart_specs(
    base_spec: ThermalProblemSpec,
    config: InverseEstimationConfig,
    initial_guesses: Sequence[Mapping[str, float]] | None,
) -> list[ThermalProblemSpec]:
    if initial_guesses is not None:
        if not initial_guesses:
            raise ValueError("initial_guesses must be non-empty when provided")
        return [base_spec.with_parameters(guess) for guess in initial_guesses]

    specs = [base_spec]
    if config.n_restarts == 1:
        return specs

    rng = np.random.default_rng(config.seed)
    for _ in range(config.n_restarts - 1):
        updates: dict[str, float] = {}
        for name in config.param_names:
            val = base_spec.get_parameter(name)
            if val <= 0.0:
                lo, hi = config.bounds[name]
                val = math.sqrt(lo * hi)
            lo, hi = config.bounds[name]
            step_log = float(
                rng.uniform(-config.restart_spread_log, config.restart_spread_log)
            )
            pert = val * math.exp(step_log)
            updates[name] = float(np.clip(pert, lo * 1.001, hi * 0.999))
        specs.append(base_spec.with_parameters(updates))
    return specs


class InverseThermalEstimator:
    """Estimate thermal conductivity ``k`` and convection ``h`` from sparse sensor data."""

    def __init__(
        self,
        forward_fn: ForwardModelFn | None = None,
        *,
        config: InverseEstimationConfig | None = None,
    ) -> None:
        self.forward_fn: ForwardModelFn = forward_fn or analytical_robin_slab_temperature
        self.config: InverseEstimationConfig = config or InverseEstimationConfig()

    @classmethod
    def from_fem_solver(
        cls,
        solver: Any,
        mesh: Any,
        base_conditions: Any,
        *,
        run_config: Any = None,
        config: InverseEstimationConfig | None = None,
    ) -> InverseThermalEstimator:
        """Create estimator backed by Person 1's ``FEMHeatSolver``."""
        fwd = make_fem_solver_forward(solver, mesh, base_conditions, run_config=run_config)
        return cls(forward_fn=fwd, config=config)

    @classmethod
    def from_model(
        cls,
        model: Any,
        base_conditions: Any,
        *,
        config: InverseEstimationConfig | None = None,
    ) -> InverseThermalEstimator:
        """Create estimator backed by Person 1's ``AeroTwinModel`` or ``ScientificEngine``."""
        fwd = make_scientific_engine_forward(model, base_conditions)
        return cls(forward_fn=fwd, config=config)

    def estimate(
        self,
        observations: ObservationData | Any,
        initial_spec: ThermalProblemSpec | None = None,
        *,
        config: InverseEstimationConfig | None = None,
        initial_guesses: Sequence[Mapping[str, float]] | None = None,
    ) -> MultiStartEstimationResult:
        """Estimate target parameters with log-space NLS and FIM/CRLB diagnostics."""
        cfg = config or self.config
        obs, base_spec = _coerce_observations_and_spec(observations, initial_spec)
        candidates = _generate_restart_specs(base_spec, cfg, initial_guesses)

        outputs: list[ParameterEstimationOutput] = []
        wrms_scores: list[float] = []
        for cand_spec in candidates:
            out = estimate_parameters_nls(
                self.forward_fn,
                obs,
                cand_spec,
                param_names=cfg.param_names,
                bounds=cfg.bounds,
                max_nfev=cfg.max_nfev,
                condition_threshold=cfg.condition_threshold,
            )
            est_spec = cand_spec.with_parameters(out.estimates)
            wrms_scores.append(_compute_wrms(self.forward_fn, obs, est_spec))
            outputs.append(out)

        # Prefer converged runs, breaking ties by lowest weighted residual RMS.
        best_idx = min(
            range(len(outputs)),
            key=lambda i: (0 if outputs[i].converged else 1, wrms_scores[i]),
        )
        best_out = outputs[best_idx]
        best_wrms = wrms_scores[best_idx]

        spread = {
            name: float(np.std([o.estimates[name] for o in outputs], ddof=0))
            for name in cfg.param_names
        }
        ci = _compute_confidence_intervals(
            best_out.estimates,
            best_out.uncertainties,
            cfg.confidence_level,
        )
        return MultiStartEstimationResult(
            best=best_out,
            confidence_level=cfg.confidence_level,
            confidence_intervals=ci,
            wrms_obs=best_wrms,
            restart_estimates=tuple(dict(o.estimates) for o in outputs),
            restart_rms_K=tuple(float(o.residual_rms_K) for o in outputs),
            restart_converged=tuple(bool(o.converged) for o in outputs),
            parameter_spread_std=spread,
        )

    def estimate_parameters(
        self,
        observations: Any,
        *,
        estimate_alpha: bool = True,
        estimate_h: bool = False,
        estimate_k: bool = False,
        estimate_h_cool: bool = False,
        metadata: Any | None = None,
    ) -> Any:
        """Estimate parameters from an M1 ``ObservationBatch`` -> ``ParameterEstimateResult``.

        Supports both ``ScientificEngine.estimate_parameters(observations, estimate_alpha=...,
        estimate_h=...)`` and conductivity mode (``estimate_k=True``).
        """
        if estimate_k and estimate_alpha:
            raise ValueError("Specify either estimate_k=True or estimate_alpha=True, not both")
        if not estimate_alpha and not estimate_h and not estimate_k and not estimate_h_cool:
            raise ValueError(
                "At least one of estimate_alpha, estimate_h, estimate_k, "
                "or estimate_h_cool must be True"
            )
        obs, base_spec = _coerce_observations_and_spec(observations, None)
        run_cfg = InverseEstimationConfig.from_flags(
            estimate_k=estimate_k,
            estimate_alpha=estimate_alpha,
            estimate_h_top=estimate_h,
            estimate_h_cool=estimate_h_cool,
            bounds=self.config.bounds,
            max_nfev=self.config.max_nfev,
            condition_threshold=self.config.condition_threshold,
            confidence_level=self.config.confidence_level,
            n_restarts=self.config.n_restarts,
            restart_spread_log=self.config.restart_spread_log,
            seed=self.config.seed,
        )
        result = self.estimate(obs, base_spec, config=run_cfg)
        if metadata is None:
            from backend.inference.contracts import INTERFACE_SCHEMA_VERSION, ModelMetadata

            metadata = ModelMetadata(
                model_name="aerotwin_inverse_nls_fim",
                model_version="0.1.0",
                model_type="nonlinear_least_squares_fim",
                is_dummy=False,
                schema_version=INTERFACE_SCHEMA_VERSION,
                device="cpu",
                dtype="float64",
                seed=run_cfg.seed,
                notes="Person 2 inverse parameter estimator backed by FIM/CRLB diagnostics.",
            )
        return result.to_parameter_estimate_result(metadata)


def estimate_k_and_h(
    forward_fn: ForwardModelFn,
    observations: ObservationData | Any,
    initial_spec: ThermalProblemSpec | None = None,
    *,
    param_names: Sequence[str] = ("k_W_per_mK", "h_top_W_per_m2K"),
    bounds: Mapping[str, tuple[float, float]] | None = None,
    max_nfev: int = 200,
    condition_threshold: float = 1e4,
    confidence_level: float = 0.95,
    n_restarts: int = 1,
    seed: int = 42,
) -> MultiStartEstimationResult:
    """Convenience entrypoint to estimate ``k`` and ``h`` from sparse observations."""
    bound_map = dict(DEFAULT_ESTIMATOR_BOUNDS)
    if bounds is not None:
        bound_map.update(bounds)
    cfg = InverseEstimationConfig(
        param_names=tuple(param_names),
        bounds=bound_map,
        max_nfev=max_nfev,
        condition_threshold=condition_threshold,
        confidence_level=confidence_level,
        n_restarts=n_restarts,
        seed=seed,
    )
    estimator = InverseThermalEstimator(forward_fn=forward_fn, config=cfg)
    return estimator.estimate(observations, initial_spec)


def evaluate_inverse_recovery(
    results: Sequence[MultiStartEstimationResult | ParameterEstimationOutput],
    true_spec: ThermalProblemSpec,
    *,
    z_95: float = 1.959963984540054,
) -> InverseRecoveryMetrics:
    """Compute Module 2 accuracy, CRLB efficiency, and 95% coverage across runs."""
    if not results:
        raise ValueError("results must be non-empty")

    outputs: list[ParameterEstimationOutput] = []
    wrms_vals: list[float] = []
    for item in results:
        if isinstance(item, MultiStartEstimationResult):
            outputs.append(item.best)
            wrms_vals.append(item.wrms_obs)
        else:
            outputs.append(item)
            wrms_vals.append(float("nan"))

    param_names = outputs[0].identifiability.param_names
    for out in outputs[1:]:
        if out.identifiability.param_names != param_names:
            raise ValueError("All results must share identical param_names")

    mean_est: dict[str, float] = {}
    bias: dict[str, float] = {}
    rmse: dict[str, float] = {}
    rel_err: dict[str, float] = {}
    crlb_eff: dict[str, float] = {}
    cov_95: dict[str, float] = {}

    for name in param_names:
        truth = true_spec.get_parameter(name)
        ests = np.array([o.estimates[name] for o in outputs], dtype=np.float64)
        stds = np.array([o.uncertainties[name] for o in outputs], dtype=np.float64)
        diffs = ests - truth
        mean_est[name] = float(np.mean(ests))
        bias[name] = float(np.mean(diffs))
        rmse_val = float(np.sqrt(np.mean(diffs**2)))
        rmse[name] = rmse_val
        rel_err[name] = float(np.mean(np.abs(diffs)) / truth) if truth > 0.0 else float("inf")
        mean_crlb = float(np.mean(stds))
        crlb_eff[name] = (
            rmse_val / mean_crlb if math.isfinite(mean_crlb) and mean_crlb > 0.0 else float("inf")
        )
        cov_95[name] = float(np.mean(np.abs(diffs) <= z_95 * stds))

    conv_rate = float(np.mean([1.0 if o.converged else 0.0 for o in outputs]))
    mean_rms = float(np.mean([o.residual_rms_K for o in outputs]))
    mean_nfev = float(np.mean([o.n_fev for o in outputs]))
    finite_wrms = [w for w in wrms_vals if math.isfinite(w)]
    mean_wrms = float(np.mean(finite_wrms)) if finite_wrms else float("nan")

    return InverseRecoveryMetrics(
        param_names=param_names,
        n_runs=len(outputs),
        mean_estimate=mean_est,
        bias=bias,
        rmse=rmse,
        relative_error=rel_err,
        crlb_efficiency_ratio=crlb_eff,
        coverage_95=cov_95,
        mean_residual_rms_K=mean_rms,
        mean_wrms_obs=mean_wrms,
        convergence_rate=conv_rate,
        mean_n_fev=mean_nfev,
    )

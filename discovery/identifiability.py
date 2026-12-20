"""Fisher Information Matrix (FIM) identifiability analysis for thermal parameters.

This module quantifies when thermal conductivity ``k`` and convection coefficients
``h`` (and related quantities ``alpha``, ``rho * cp``) can be uniquely identified
from sparse, noisy temperature observations.

It is solver-agnostic: any forward temperature evaluator implementing
``ForwardModelFn`` (including Person 1's M2 numerical reference solver or a
trained PINN via ``make_scientific_engine_forward``) can be plugged in directly.
An exact analytical transient Robin-slab solution is also provided for
verification and pre-M2 identifiability experiments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

PARAM_UNITS: dict[str, str] = {
    "k_W_per_mK": "W/(m*K)",
    "h_top_W_per_m2K": "W/(m^2*K)",
    "h_cool_W_per_m2K": "W/(m^2*K)",
    "alpha_m2_per_s": "m^2/s",
    "rho_cp_J_per_m3K": "J/(m^3*K)",
}

DEFAULT_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "k_W_per_mK": (0.5, 200.0),
    "h_top_W_per_m2K": (1.0, 20_000.0),
    "h_cool_W_per_m2K": (1.0, 20_000.0),
    "alpha_m2_per_s": (1e-8, 1e-3),
    "rho_cp_J_per_m3K": (1e4, 1e8),
}


def _require_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _require_positive(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val}")
    return val


def _require_non_negative(value: float, name: str) -> float:
    val = _require_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}")
    return val


def _validate_1d_array(values: Any, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D with shape (N,), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


@dataclass(frozen=True)
class ThermalProblemSpec:
    """SI physical parameters for 2D/1D transient Robin heat-conduction scenarios."""

    Lx_m: float = 0.02
    Ly_m: float = 0.01
    t_max_s: float = 20.0
    x_min_m: float = 0.0
    y_min_m: float = 0.0
    k_W_per_mK: float = 20.0
    rho_kg_per_m3: float = 8200.0
    cp_J_per_kgK: float = 500.0
    h_top_W_per_m2K: float = 1000.0
    h_cool_W_per_m2K: float = 500.0
    T0_K: float = 300.0
    T_gas_K: float = 1400.0
    T_cool_K: float = 300.0
    Q_W_per_m3: float = 0.0

    def __post_init__(self) -> None:
        _require_positive(self.Lx_m, "Lx_m")
        _require_positive(self.Ly_m, "Ly_m")
        _require_positive(self.t_max_s, "t_max_s")
        _require_finite(self.x_min_m, "x_min_m")
        _require_finite(self.y_min_m, "y_min_m")
        _require_positive(self.k_W_per_mK, "k_W_per_mK")
        _require_positive(self.rho_kg_per_m3, "rho_kg_per_m3")
        _require_positive(self.cp_J_per_kgK, "cp_J_per_kgK")
        _require_non_negative(self.h_top_W_per_m2K, "h_top_W_per_m2K")
        _require_non_negative(self.h_cool_W_per_m2K, "h_cool_W_per_m2K")
        _require_positive(self.T0_K, "T0_K")
        _require_positive(self.T_gas_K, "T_gas_K")
        _require_positive(self.T_cool_K, "T_cool_K")
        _require_finite(self.Q_W_per_m3, "Q_W_per_m3")

    @property
    def x_max_m(self) -> float:
        """Upper spatial x bound in meters."""
        return float(self.x_min_m + self.Lx_m)

    @property
    def y_max_m(self) -> float:
        """Upper spatial y bound in meters."""
        return float(self.y_min_m + self.Ly_m)

    @property
    def alpha_m2_per_s(self) -> float:
        """Thermal diffusivity alpha = k / (rho * cp) in m^2/s."""
        return self.k_W_per_mK / (self.rho_kg_per_m3 * self.cp_J_per_kgK)

    @property
    def rho_cp_J_per_m3K(self) -> float:
        """Volumetric heat capacity rho * cp in J/(m^3 * K)."""
        return self.rho_kg_per_m3 * self.cp_J_per_kgK

    def get_parameter(self, name: str) -> float:
        """Read a supported identifiable parameter value in SI units."""
        if name not in PARAM_UNITS:
            raise ValueError(f"Unsupported parameter {name!r}; expected one of {list(PARAM_UNITS)}")
        return float(getattr(self, name))

    def with_parameter(self, name: str, value: float) -> ThermalProblemSpec:
        """Return a new ThermalProblemSpec with one identifiable parameter updated.

        Note: Updating ``alpha_m2_per_s`` adjusts ``k_W_per_mK`` while holding
        ``rho_kg_per_m3 * cp_J_per_kgK`` fixed. Updating ``rho_cp_J_per_m3K``
        scales ``rho_kg_per_m3`` while holding ``cp_J_per_kgK`` and ``k_W_per_mK`` fixed.
        """
        val = _require_positive(value, name)
        if name in {"k_W_per_mK", "h_top_W_per_m2K", "h_cool_W_per_m2K"}:
            return replace(self, **{name: val})
        if name == "alpha_m2_per_s":
            new_k = val * self.rho_kg_per_m3 * self.cp_J_per_kgK
            return replace(self, k_W_per_mK=new_k)
        if name == "rho_cp_J_per_m3K":
            new_rho = val / self.cp_J_per_kgK
            return replace(self, rho_kg_per_m3=new_rho)
        raise ValueError(f"Unsupported parameter {name!r}; expected one of {list(PARAM_UNITS)}")

    def with_parameters(self, updates: Mapping[str, float]) -> ThermalProblemSpec:
        """Return a copy with multiple identifiable parameters updated in order."""
        spec = self
        for key, val in updates.items():
            spec = spec.with_parameter(key, val)
        return spec

    @classmethod
    def from_aerotwin_types(
        cls,
        conditions: Any,
        material: Any,
    ) -> ThermalProblemSpec:
        """Construct from AeroTwin ``ThermalConditions`` and ``MaterialProperties`` objects."""
        h_top = conditions.effective_h_top_W_per_m2K
        h_cool = conditions.bottom_cooling.h_W_per_m2K
        t_cool = conditions.bottom_cooling.T_inf_K
        return cls(
            Lx_m=float(conditions.domain.Lx_m),
            Ly_m=float(conditions.domain.Ly_m),
            t_max_s=float(conditions.domain.t_max_s),
            x_min_m=float(getattr(conditions.domain, "x_min_m", 0.0)),
            y_min_m=float(getattr(conditions.domain, "y_min_m", 0.0)),
            k_W_per_mK=float(material.k_W_per_mK),
            rho_kg_per_m3=float(material.rho_kg_per_m3),
            cp_J_per_kgK=float(material.cp_J_per_kgK),
            h_top_W_per_m2K=0.0 if h_top is None else float(h_top),
            h_cool_W_per_m2K=0.0 if h_cool is None else float(h_cool),
            T0_K=float(conditions.initial_temperature_K),
            T_gas_K=float(conditions.peak_gas_temperature_K),
            T_cool_K=float(conditions.initial_temperature_K if t_cool is None else t_cool),
            Q_W_per_m3=float(conditions.nominal_heat_source_W_per_m3),
        )


@dataclass(frozen=True)
class ObservationData:
    """Validated sparse sensor observations in SI units."""

    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    t_s: NDArray[np.float64]
    temperature_K: NDArray[np.float64]
    noise_std_K: float | NDArray[np.float64] = 1.0

    def __post_init__(self) -> None:
        x = _validate_1d_array(self.x_m, "x_m")
        y = _validate_1d_array(self.y_m, "y_m")
        t = _validate_1d_array(self.t_s, "t_s")
        temp = _validate_1d_array(self.temperature_K, "temperature_K")
        if not (x.shape == y.shape == t.shape == temp.shape):
            raise ValueError(
                f"Observation array shapes must match: x={x.shape}, y={y.shape}, "
                f"t={t.shape}, temperature_K={temp.shape}"
            )
        if np.any(temp <= 0.0):
            raise ValueError("temperature_K observations must be strictly positive in Kelvin")
        noise = self.noise_vector()
        if np.any(noise <= 0.0):
            raise ValueError("noise_std_K must be strictly positive")
        object.__setattr__(self, "x_m", x)
        object.__setattr__(self, "y_m", y)
        object.__setattr__(self, "t_s", t)
        object.__setattr__(self, "temperature_K", temp)

    def noise_vector(self) -> NDArray[np.float64]:
        """Return per-observation noise standard deviation vector of shape (N,)."""
        return _normalize_noise_std(self.noise_std_K, self.x_m.size)

    @classmethod
    def from_observation_batch(cls, batch: Any) -> ObservationData:
        """Create ObservationData from an M1 ``ObservationBatch`` instance."""
        noise = 1.0 if batch.noise_std_K is None else batch.noise_std_K
        return cls(
            x_m=batch.x_m,
            y_m=batch.y_m,
            t_s=batch.t_s,
            temperature_K=batch.temperature_K,
            noise_std_K=noise,
        )


@runtime_checkable
class ForwardModelFn(Protocol):
    """Protocol for solver-agnostic pointwise temperature evaluation."""

    def __call__(
        self,
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        spec: ThermalProblemSpec,
    ) -> NDArray[np.float64]:
        """Evaluate predicted temperature (K) at coordinates (x_m, y_m, t_s)."""


@dataclass(frozen=True)
class SensitivityResult:
    """Pointwise parameter sensitivity matrix and dimensionless log-sensitivities."""

    param_names: tuple[str, ...]
    param_values: NDArray[np.float64]
    units: dict[str, str]
    jacobian: NDArray[np.float64]
    normalized_jacobian: NDArray[np.float64]
    nominal_temperature_K: NDArray[np.float64]
    Q_W_per_m3: float = 0.0


@dataclass(frozen=True)
class FisherIdentifiabilityResult:
    """Fisher Information Matrix, Cramér–Rao bounds, and identifiability diagnostics."""

    param_names: tuple[str, ...]
    param_values: NDArray[np.float64]
    units: dict[str, str]
    observation_count: int
    fim: NDArray[np.float64]
    normalized_fim: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64]
    raw_eigenvalues: NDArray[np.float64]
    raw_eigenvectors: NDArray[np.float64]
    condition_number: float
    effective_rank: int
    crlb_covariance: NDArray[np.float64] | None
    crlb_std: dict[str, float]
    crlb_relative_pct: dict[str, float]
    correlation_matrix: NDArray[np.float64] | None
    pairwise_correlations: dict[str, float]
    is_identifiable: bool
    warnings: tuple[str, ...]

    @property
    def min_eigenvalue(self) -> float:
        """Smallest normalized FIM eigenvalue (E-optimality)."""
        return float(self.eigenvalues[0])

    @property
    def max_eigenvalue(self) -> float:
        """Largest normalized FIM eigenvalue."""
        return float(self.eigenvalues[-1])

    def correlation_between(self, param_a: str, param_b: str) -> float | None:
        """Return Cramér–Rao correlation between two parameters, or None if singular."""
        if self.correlation_matrix is None:
            return None
        if param_a not in self.param_names or param_b not in self.param_names:
            raise ValueError(
                f"Parameters ({param_a!r}, {param_b!r}) must be in {self.param_names}"
            )
        idx_a = self.param_names.index(param_a)
        idx_b = self.param_names.index(param_b)
        return float(self.correlation_matrix[idx_a, idx_b])

    def to_sensitivity_dict(self) -> dict[str, Any]:
        """Serialize diagnostics in the format expected by ``ParameterEstimateResult``."""
        return {
            "observation_count": self.observation_count,
            "param_names": list(self.param_names),
            "fisher_condition_number": self.condition_number,
            "effective_rank": self.effective_rank,
            "normalized_eigenvalues": self.eigenvalues.tolist(),
            "raw_eigenvalues": self.raw_eigenvalues.tolist(),
            "crlb_std": dict(self.crlb_std),
            "crlb_relative_pct": dict(self.crlb_relative_pct),
            "correlation_matrix": (
                None if self.correlation_matrix is None else self.correlation_matrix.tolist()
            ),
            "pairwise_correlations": dict(self.pairwise_correlations),
            "is_identifiable": self.is_identifiable,
        }


@dataclass(frozen=True)
class ParameterEstimationOutput:
    """Nonlinear least-squares parameter estimate paired with FIM/CRLB diagnostics."""

    estimates: dict[str, float]
    uncertainties: dict[str, float]
    units: dict[str, str]
    identifiability: FisherIdentifiabilityResult
    residual_rms_K: float
    converged: bool
    n_fev: int
    warnings: tuple[str, ...]

    def to_parameter_estimate_result(self, metadata: Any) -> Any:
        """Convert to ``backend.inference.contracts.ParameterEstimateResult``."""
        from backend.inference.contracts import ParameterEstimateResult

        return ParameterEstimateResult(
            estimates=dict(self.estimates),
            uncertainties=dict(self.uncertainties),
            units=dict(self.units),
            sensitivity=self.identifiability.to_sensitivity_dict(),
            identifiability_warnings=list(self.warnings),
            converged=self.converged,
            metadata=metadata,
        )


def _normalize_noise_std(
    noise_std_K: float | NDArray[np.float64], n_obs: int
) -> NDArray[np.float64]:
    arr = np.asarray(noise_std_K, dtype=np.float64)
    if arr.ndim == 0:
        val = _require_positive(float(arr), "noise_std_K")
        return np.full(n_obs, val, dtype=np.float64)
    if arr.ndim != 1 or arr.size != n_obs:
        raise ValueError(f"noise_std_K must be scalar or shape ({n_obs},), got {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("noise_std_K must be finite and strictly positive")
    return arr


def _validate_param_names(param_names: Sequence[str]) -> tuple[str, ...]:
    names = tuple(param_names)
    if not names:
        raise ValueError("param_names must be non-empty")
    if len(set(names)) != len(names):
        raise ValueError(f"param_names must not contain duplicates: {names}")
    for name in names:
        if name not in PARAM_UNITS:
            raise ValueError(
                f"Unsupported parameter {name!r}; expected a subset of {list(PARAM_UNITS)}"
            )
    return names


def _validate_coords_in_domain(
    x_m: Any,
    y_m: Any,
    t_s: Any,
    spec: ThermalProblemSpec,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    x = _validate_1d_array(x_m, "x_m")
    y = _validate_1d_array(y_m, "y_m")
    t = _validate_1d_array(t_s, "t_s")
    if not (x.shape == y.shape == t.shape):
        raise ValueError(f"Coordinate shapes must match: x={x.shape}, y={y.shape}, t={t.shape}")
    if np.any((x < spec.x_min_m) | (x > spec.x_max_m)):
        raise ValueError(f"x_m must lie within [{spec.x_min_m}, {spec.x_max_m}] m")
    if np.any((y < spec.y_min_m) | (y > spec.y_max_m)):
        raise ValueError(f"y_m must lie within [{spec.y_min_m}, {spec.y_max_m}] m")
    if np.any((t < 0.0) | (t > spec.t_max_s)):
        raise ValueError(f"t_s must lie within [0, {spec.t_max_s}] s")
    return x, y, t


def _eval_forward(
    forward_fn: ForwardModelFn,
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    spec: ThermalProblemSpec,
) -> NDArray[np.float64]:
    """Evaluate forward_fn and enforce matching 1D shape and finiteness."""
    T = np.asarray(forward_fn(x_m, y_m, t_s, spec), dtype=np.float64)
    if T.shape != x_m.shape or not np.all(np.isfinite(T)):
        raise ValueError("forward_fn must return a finite 1D array matching coordinate shape")
    return T


def compute_sensitivity_matrix(
    forward_fn: ForwardModelFn,
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    base_spec: ThermalProblemSpec,
    param_names: Sequence[str] = ("k_W_per_mK", "h_top_W_per_m2K"),
    *,
    rel_step: float = 1e-5,
    abs_step: float = 1e-6,
) -> SensitivityResult:
    """Compute pointwise temperature Jacobian dT/dtheta via central finite differences."""
    names = _validate_param_names(param_names)
    _require_positive(rel_step, "rel_step")
    _require_positive(abs_step, "abs_step")
    x, y, t = _validate_coords_in_domain(x_m, y_m, t_s, base_spec)

    T_nom = _eval_forward(forward_fn, x, y, t, base_spec)

    n_obs = x.size
    n_params = len(names)
    param_values = np.array([base_spec.get_parameter(name) for name in names], dtype=np.float64)
    jacobian = np.zeros((n_obs, n_params), dtype=np.float64)
    norm_jacobian = np.zeros((n_obs, n_params), dtype=np.float64)

    for j, name in enumerate(names):
        theta_j = param_values[j]
        step = max(rel_step * abs(theta_j), 1e-15) if theta_j > 0.0 else abs_step
        if theta_j - step <= 0.0:
            # One-sided forward difference if central step would cross zero.
            spec_hi = base_spec.with_parameter(name, theta_j + step)
            T_hi = _eval_forward(forward_fn, x, y, t, spec_hi)
            deriv = (T_hi - T_nom) / step
        else:
            spec_hi = base_spec.with_parameter(name, theta_j + step)
            spec_lo = base_spec.with_parameter(name, theta_j - step)
            T_hi = _eval_forward(forward_fn, x, y, t, spec_hi)
            T_lo = _eval_forward(forward_fn, x, y, t, spec_lo)
            deriv = (T_hi - T_lo) / (2.0 * step)
        jacobian[:, j] = deriv
        norm_jacobian[:, j] = theta_j * deriv

    return SensitivityResult(
        param_names=names,
        param_values=param_values,
        units={name: PARAM_UNITS[name] for name in names},
        jacobian=jacobian,
        normalized_jacobian=norm_jacobian,
        nominal_temperature_K=T_nom,
        Q_W_per_m3=base_spec.Q_W_per_m3,
    )


def _diagnose_identifiability(
    param_names: tuple[str, ...],
    q_source: float,
    effective_rank: int,
    condition_number: float,
    corr_matrix: NDArray[np.float64] | None,
    condition_threshold: float,
    correlation_threshold: float,
) -> list[str]:
    """Generate physics- and statistics-grounded identifiability warnings."""
    warnings: list[str] = []
    n_params = len(param_names)
    if effective_rank < n_params:
        warnings.append(
            f"Rank-deficient normalized FIM (rank {effective_rank}/{n_params}); "
            "parameters are structurally or locally unidentifiable from these observations."
        )
    if not math.isfinite(condition_number) or condition_number > condition_threshold:
        warnings.append(
            f"Ill-conditioned normalized FIM (cond={condition_number:.3e} > "
            f"{condition_threshold:.1e}); parameter estimates are sensitive to noise."
        )
    if "k_W_per_mK" in param_names and "rho_cp_J_per_m3K" in param_names and q_source == 0.0:
        warnings.append(
            "With Q=0, interior conduction depends only on alpha = k/(rho*cp); "
            "temperature observations without flux/Robin separation cannot uniquely separate k "
            "from rho*cp."
        )
    if corr_matrix is not None and n_params > 1:
        for i in range(n_params):
            for j in range(i + 1, n_params):
                rho_ij = float(corr_matrix[i, j])
                if abs(rho_ij) >= correlation_threshold:
                    warnings.append(
                        f"High Cramér–Rao correlation between {param_names[i]} and "
                        f"{param_names[j]} (r={rho_ij:+.4f}); only a coupled combination "
                        "(e.g., h/k or alpha) is strongly constrained."
                    )
    return warnings


def compute_fisher_information(
    sensitivity: SensitivityResult,
    noise_std_K: float | NDArray[np.float64] = 1.0,
    *,
    condition_threshold: float = 1e4,
    correlation_threshold: float = 0.95,
    rank_tol: float = 1e-10,
) -> FisherIdentifiabilityResult:
    """Compute raw and normalized FIMs, CRLB uncertainties, and identifiability flags."""
    n_obs, n_params = sensitivity.jacobian.shape
    noise = _normalize_noise_std(noise_std_K, n_obs)
    inv_var = 1.0 / (noise**2)

    S = sensitivity.jacobian
    S_norm = sensitivity.normalized_jacobian
    fim = S.T @ (inv_var[:, None] * S)
    fim = 0.5 * (fim + fim.T)
    norm_fim = S_norm.T @ (inv_var[:, None] * S_norm)
    norm_fim = 0.5 * (norm_fim + norm_fim.T)

    raw_eigvals, raw_eigvecs = np.linalg.eigh(fim)
    raw_eigvals = np.maximum(raw_eigvals, 0.0)

    eigvals, eigvecs = np.linalg.eigh(norm_fim)
    eigvals = np.maximum(eigvals, 0.0)
    max_eig = float(np.max(eigvals))
    min_eig = float(np.min(eigvals))
    # Scale rank tolerance with max_eig so uniform noise scaling leaves effective rank invariant.
    tol = max(rank_tol * max_eig, 1e-30)
    effective_rank = int(np.sum(eigvals > tol))

    if max_eig <= 1e-30 or min_eig <= 0.0:
        cond = float("inf")
    else:
        cond = max_eig / min_eig

    crlb_cov: NDArray[np.float64] | None = None
    corr_matrix: NDArray[np.float64] | None = None
    pairwise_corrs: dict[str, float] = {}
    if effective_rank == n_params and np.all(eigvals > 0.0):
        try:
            # Invert via normalized FIM eigendecomposition for stability across SI scales.
            norm_cov = (eigvecs * (1.0 / eigvals)[None, :]) @ eigvecs.T
            norm_cov = 0.5 * (norm_cov + norm_cov.T)
            scales = sensitivity.param_values
            crlb_cov = np.outer(scales, scales) * norm_cov
            stds = np.sqrt(np.maximum(np.diag(crlb_cov), 0.0))
            denom = np.outer(stds, stds)
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = np.where(denom > 0.0, crlb_cov / denom, 0.0)
            corr = np.clip(corr, -1.0, 1.0)
            np.fill_diagonal(corr, 1.0)
            corr_matrix = corr
            for i in range(n_params):
                for j in range(i + 1, n_params):
                    key = f"{sensitivity.param_names[i]}__{sensitivity.param_names[j]}"
                    pairwise_corrs[key] = float(corr[i, j])
            crlb_std = {
                name: float(stds[idx]) for idx, name in enumerate(sensitivity.param_names)
            }
            crlb_rel_pct = {
                name: float(100.0 * stds[idx] / sensitivity.param_values[idx])
                if sensitivity.param_values[idx] > 0.0
                else float("inf")
                for idx, name in enumerate(sensitivity.param_names)
            }
        except np.linalg.LinAlgError:
            crlb_cov = None
            corr_matrix = None
            pairwise_corrs = {}
            crlb_std = {name: float("inf") for name in sensitivity.param_names}
            crlb_rel_pct = {name: float("inf") for name in sensitivity.param_names}
    else:
        crlb_std = {name: float("inf") for name in sensitivity.param_names}
        crlb_rel_pct = {name: float("inf") for name in sensitivity.param_names}

    warnings = _diagnose_identifiability(
        sensitivity.param_names,
        sensitivity.Q_W_per_m3,
        effective_rank,
        cond,
        corr_matrix,
        condition_threshold,
        correlation_threshold,
    )
    is_identifiable = (
        effective_rank == n_params
        and math.isfinite(cond)
        and cond <= condition_threshold
        and crlb_cov is not None
    )

    return FisherIdentifiabilityResult(
        param_names=sensitivity.param_names,
        param_values=sensitivity.param_values,
        units=sensitivity.units,
        observation_count=n_obs,
        fim=fim,
        normalized_fim=norm_fim,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        raw_eigenvalues=raw_eigvals,
        raw_eigenvectors=raw_eigvecs,
        condition_number=float(cond),
        effective_rank=effective_rank,
        crlb_covariance=crlb_cov,
        crlb_std=crlb_std,
        crlb_relative_pct=crlb_rel_pct,
        correlation_matrix=corr_matrix,
        pairwise_correlations=pairwise_corrs,
        is_identifiable=is_identifiable,
        warnings=tuple(warnings),
    )


def analyze_identifiability(
    forward_fn: ForwardModelFn,
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    base_spec: ThermalProblemSpec,
    param_names: Sequence[str] = ("k_W_per_mK", "h_top_W_per_m2K"),
    noise_std_K: float | NDArray[np.float64] = 1.0,
    *,
    rel_step: float = 1e-5,
    abs_step: float = 1e-6,
    condition_threshold: float = 1e4,
    correlation_threshold: float = 0.95,
) -> FisherIdentifiabilityResult:
    """Compute sensitivities and Fisher identifiability diagnostics in one step."""
    sens = compute_sensitivity_matrix(
        forward_fn,
        x_m,
        y_m,
        t_s,
        base_spec,
        param_names,
        rel_step=rel_step,
        abs_step=abs_step,
    )
    return compute_fisher_information(
        sens,
        noise_std_K=noise_std_K,
        condition_threshold=condition_threshold,
        correlation_threshold=correlation_threshold,
    )


def estimate_parameters_nls(
    forward_fn: ForwardModelFn,
    observations: ObservationData,
    initial_spec: ThermalProblemSpec,
    param_names: Sequence[str] = ("k_W_per_mK", "h_top_W_per_m2K"),
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    max_nfev: int = 200,
    condition_threshold: float = 1e4,
) -> ParameterEstimationOutput:
    """Estimate positive physical parameters via weighted nonlinear least squares + FIM.

    Optimization is performed in log-parameter space ``u = log(theta)`` so parameters
    remain strictly positive and span orders of magnitude without gradient scaling issues.
    """
    names = _validate_param_names(param_names)
    x, y, t = _validate_coords_in_domain(
        observations.x_m, observations.y_m, observations.t_s, initial_spec
    )
    noise = observations.noise_vector()
    bound_map = dict(DEFAULT_PARAM_BOUNDS)
    if bounds is not None:
        bound_map.update(bounds)

    init_vals: list[float] = []
    for name in names:
        val = initial_spec.get_parameter(name)
        if val <= 0.0:
            raise ValueError(
                f"Initial parameter {name!r} must be strictly positive for log optimization, "
                f"got {val}"
            )
        init_vals.append(math.log(val))
    u0 = np.array(init_vals, dtype=np.float64)
    lo = np.empty(len(names), dtype=np.float64)
    hi = np.empty(len(names), dtype=np.float64)
    for idx, name in enumerate(names):
        b_lo, b_hi = bound_map[name]
        if b_lo <= 0.0 or b_hi <= b_lo:
            raise ValueError(f"Invalid positive bounds for {name}: {(b_lo, b_hi)}")
        lo[idx] = math.log(b_lo)
        hi[idx] = math.log(b_hi)
    u0 = np.clip(u0, lo + 1e-12, hi - 1e-12)

    def _residuals(u: NDArray[np.float64]) -> NDArray[np.float64]:
        updates = {name: math.exp(float(u[i])) for i, name in enumerate(names)}
        cand_spec = initial_spec.with_parameters(updates)
        pred = _eval_forward(forward_fn, x, y, t, cand_spec)
        return (pred - observations.temperature_K) / noise

    opt = optimize.least_squares(
        _residuals,
        u0,
        bounds=(lo, hi),
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    est_updates = {name: math.exp(float(opt.x[i])) for i, name in enumerate(names)}
    est_spec = initial_spec.with_parameters(est_updates)
    pred_final = _eval_forward(forward_fn, x, y, t, est_spec)
    rms_K = float(np.sqrt(np.mean((pred_final - observations.temperature_K) ** 2)))

    ident = analyze_identifiability(
        forward_fn,
        x,
        y,
        t,
        est_spec,
        names,
        noise_std_K=noise,
        condition_threshold=condition_threshold,
    )
    warnings = list(ident.warnings)
    if not opt.success:
        warnings.append(f"Nonlinear least-squares did not fully converge: {opt.message}")

    return ParameterEstimationOutput(
        estimates=est_updates,
        uncertainties=dict(ident.crlb_std),
        units={name: PARAM_UNITS[name] for name in names},
        identifiability=ident,
        residual_rms_K=rms_K,
        converged=bool(opt.success),
        n_fev=int(opt.nfev),
        warnings=tuple(warnings),
    )


def _solve_robin_eigenvalues(bi_cool: float, bi_gas: float, n_modes: int) -> NDArray[np.float64]:
    """Solve (lam^2 - bi_c * bi_g) * sin(lam) = (bi_c + bi_g) * lam * cos(lam)."""
    if bi_cool == 0.0 and bi_gas == 0.0:
        return np.array([n * math.pi for n in range(1, n_modes + 1)], dtype=np.float64)

    roots = np.empty(n_modes, dtype=np.float64)
    eps = 1e-11
    for n in range(1, n_modes + 1):
        a = (n - 1) * math.pi + eps
        b = n * math.pi - eps

        def _f(lam: float) -> float:
            return (lam * lam - bi_cool * bi_gas) * math.sin(lam) - (
                bi_cool + bi_gas
            ) * lam * math.cos(lam)

        fa = _f(a)
        fb = _f(b)
        if fa * fb <= 0.0:
            roots[n - 1] = float(optimize.brentq(_f, a, b, xtol=1e-13, rtol=1e-13))
        else:
            # Handle the edge case where a root lies extremely close to a boundary.
            grid = np.linspace(a, b, 32)
            vals = np.array([_f(float(g)) for g in grid])
            roots[n - 1] = float(grid[int(np.argmin(np.abs(vals)))])
    return roots


def _integrate_eigen_inner_products(
    lam: NDArray[np.float64], bi_cool: float, a_ss: float, b_ss: float, t0: float
) -> NDArray[np.float64]:
    """Compute modal coefficients c_n for u(eta, 0) = (T0 - A) - B * Ly * eta."""
    sin_l = np.sin(lam)
    cos_l = np.cos(lam)
    sin_2l = np.sin(2.0 * lam)
    cos_2l = np.cos(2.0 * lam)

    # Basis phi_n(eta) = lam * cos(lam * eta) + bi_cool * sin(lam * eta)
    int_cos = sin_l / lam
    int_sin = (1.0 - cos_l) / lam
    int_eta_cos = (cos_l + lam * sin_l - 1.0) / (lam**2)
    int_eta_sin = (sin_l - lam * cos_l) / (lam**2)

    u0 = t0 - a_ss
    u1 = -b_ss  # Coefficient multiplying eta in [0, 1]
    numer = u0 * (lam * int_cos + bi_cool * int_sin) + u1 * (
        lam * int_eta_cos + bi_cool * int_eta_sin
    )

    int_cos2 = 0.5 + sin_2l / (4.0 * lam)
    int_sin2 = 0.5 - sin_2l / (4.0 * lam)
    int_sin_cos = (1.0 - cos_2l) / (4.0 * lam)
    denom = (lam**2) * int_cos2 + (bi_cool**2) * int_sin2 + 2.0 * lam * bi_cool * int_sin_cos
    return numer / denom


def analytical_robin_slab_temperature(
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    t_s: NDArray[np.float64],
    spec: ThermalProblemSpec,
    *,
    n_modes: int = 80,
) -> NDArray[np.float64]:
    """Exact 1D through-thickness transient conduction solution on 2D adiabatic-side domain.

    Solves dT/dt = alpha * d^2T/dy^2 on y in [0, Ly] with adiabatic side walls (x=0, Lx),
    initial temperature T0, constant bottom cooling Robin BC (h_cool, T_cool), and
    constant top gas-side Robin BC (h_top, T_gas) for Q = 0.
    """
    if spec.Q_W_per_m3 != 0.0:
        raise ValueError("analytical_robin_slab_temperature supports Q_W_per_m3 == 0.0 only")
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")
    _, y, t = _validate_coords_in_domain(x_m, y_m, t_s, spec)

    if spec.h_top_W_per_m2K == 0.0 and spec.h_cool_W_per_m2K == 0.0:
        return np.full_like(y, spec.T0_K, dtype=np.float64)

    Ly = spec.Ly_m
    k = spec.k_W_per_mK
    h_top = spec.h_top_W_per_m2K
    h_cool = spec.h_cool_W_per_m2K
    alpha = spec.alpha_m2_per_s

    denom_ss = k * (h_top + h_cool) + h_top * h_cool * Ly
    slope_si = h_top * h_cool * (spec.T_gas_K - spec.T_cool_K) / denom_ss
    a_ss = (
        k * (h_cool * spec.T_cool_K + h_top * spec.T_gas_K) + h_top * h_cool * Ly * spec.T_cool_K
    ) / denom_ss
    b_ss_eta = slope_si * Ly

    eta = (y - spec.y_min_m) / Ly
    T_ss = a_ss + b_ss_eta * eta

    bi_cool = h_cool * Ly / k
    bi_gas = h_top * Ly / k
    lam = _solve_robin_eigenvalues(bi_cool, bi_gas, n_modes)
    coeffs = _integrate_eigen_inner_products(lam, bi_cool, a_ss, b_ss_eta, spec.T0_K)

    # Evaluate modal sum at positive times; t == 0 equals T0 exactly.
    T_out = np.full_like(y, spec.T0_K, dtype=np.float64)
    pos_mask = t > 0.0
    if np.any(pos_mask):
        eta_pos = eta[pos_mask][:, None]
        fo_pos = (alpha * t[pos_mask] / (Ly**2))[:, None]
        lam_row = lam[None, :]
        phi = lam_row * np.cos(lam_row * eta_pos) + bi_cool * np.sin(lam_row * eta_pos)
        decay = np.exp(-(lam_row**2) * fo_pos)
        T_out[pos_mask] = T_ss[pos_mask] + np.sum(coeffs[None, :] * phi * decay, axis=1)
    return T_out


def _build_aerotwin_material_and_conditions(
    base_conditions: Any,
    spec: ThermalProblemSpec,
) -> tuple[Any, Any]:
    """Construct AeroTwin MaterialProperties and ThermalConditions for a candidate spec."""
    from backend.physics.types import BoundaryConditionType, MaterialProperties

    material = MaterialProperties(
        k_W_per_mK=spec.k_W_per_mK,
        rho_kg_per_m3=spec.rho_kg_per_m3,
        cp_J_per_kgK=spec.cp_J_per_kgK,
    )
    top_outer = base_conditions.top_outer
    if top_outer.bc_type == BoundaryConditionType.ROBIN:
        top_outer = replace(top_outer, h_W_per_m2K=spec.h_top_W_per_m2K)
    bottom_cooling = base_conditions.bottom_cooling
    if bottom_cooling.bc_type == BoundaryConditionType.ROBIN:
        bottom_cooling = replace(bottom_cooling, h_W_per_m2K=spec.h_cool_W_per_m2K)

    conditions = replace(
        base_conditions,
        h_scale=1.0,
        nominal_heat_source_W_per_m3=spec.Q_W_per_m3,
        top_outer=top_outer,
        bottom_cooling=bottom_cooling,
    )
    return material, conditions


def make_scientific_engine_forward(engine: Any, base_conditions: Any) -> ForwardModelFn:
    """Wrap a ``ScientificEngine`` (e.g., M1/M12 engine) as a ``ForwardModelFn``."""

    def _forward(
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        spec: ThermalProblemSpec,
    ) -> NDArray[np.float64]:
        material, conditions = _build_aerotwin_material_and_conditions(base_conditions, spec)
        pred = engine.predict(
            x_m,
            y_m,
            t_s,
            conditions,
            material,
            return_gradients=False,
            return_spread=False,
        )
        return np.asarray(pred.temperature_K, dtype=np.float64)

    return _forward


def make_fem_solver_forward(
    solver: Any,
    mesh: Any,
    base_conditions: Any,
    *,
    run_config: Any = None,
) -> ForwardModelFn:
    """Wrap Person 1's ``FEMHeatSolver`` (``backend.numerical``) as a ``ForwardModelFn``.

    Uses ``solver.solve(mesh, material, conditions, run_config=run_config)`` and
    interpolates ``FEMSolution.evaluate_at_points(x_m, y_m, time_index=...)`` linearly
    across ``solution.t_s`` for arbitrary observation times.
    """

    def _forward(
        x_m: NDArray[np.float64],
        y_m: NDArray[np.float64],
        t_s: NDArray[np.float64],
        spec: ThermalProblemSpec,
    ) -> NDArray[np.float64]:
        material, conditions = _build_aerotwin_material_and_conditions(base_conditions, spec)
        sol = solver.solve(mesh, material, conditions, run_config=run_config)
        t_grid = np.asarray(sol.t_s, dtype=np.float64)
        if t_grid.size == 0:
            raise ValueError("FEMSolution.t_s must be non-empty")
        if np.any((t_s < t_grid[0] - 1e-12) | (t_s > t_grid[-1] + 1e-12)):
            raise ValueError(
                f"Observation t_s must lie within FEMSolution.t_s [{t_grid[0]}, {t_grid[-1]}] s"
            )
        if t_grid.size == 1:
            return np.asarray(sol.evaluate_at_points(x_m, y_m, time_index=0), dtype=np.float64)
        out = np.empty_like(t_s, dtype=np.float64)

        idx_hi = np.searchsorted(t_grid, t_s, side="right")
        idx_hi = np.clip(idx_hi, 1, t_grid.size - 1)
        idx_lo = idx_hi - 1

        # Group points by bracketing time interval to avoid redundant spatial interpolations.
        for lo in np.unique(idx_lo):
            mask = idx_lo == lo
            hi = int(lo + 1)
            t_lo = float(t_grid[lo])
            t_hi = float(t_grid[hi])
            w = np.clip((t_s[mask] - t_lo) / max(t_hi - t_lo, 1e-15), 0.0, 1.0)
            if np.all(w == 0.0):
                out[mask] = np.asarray(
                    sol.evaluate_at_points(x_m[mask], y_m[mask], time_index=int(lo)),
                    dtype=np.float64,
                )
            elif np.all(w == 1.0):
                out[mask] = np.asarray(
                    sol.evaluate_at_points(x_m[mask], y_m[mask], time_index=hi),
                    dtype=np.float64,
                )
            else:
                T_lo = np.asarray(
                    sol.evaluate_at_points(x_m[mask], y_m[mask], time_index=int(lo)),
                    dtype=np.float64,
                )
                T_hi = np.asarray(
                    sol.evaluate_at_points(x_m[mask], y_m[mask], time_index=hi),
                    dtype=np.float64,
                )
                out[mask] = (1.0 - w) * T_lo + w * T_hi
        return out

    return _forward


def analyze_observation_batch(
    forward_fn: ForwardModelFn,
    batch: Any,
    param_names: Sequence[str] = ("k_W_per_mK", "h_top_W_per_m2K"),
    *,
    default_noise_std_K: float = 1.0,
    rel_step: float = 1e-5,
    condition_threshold: float = 1e4,
    correlation_threshold: float = 0.95,
) -> FisherIdentifiabilityResult:
    """Run FIM identifiability analysis directly on an AeroTwin ``ObservationBatch``."""
    from backend.physics.types import MaterialProperties

    material = batch.known_material if batch.known_material is not None else MaterialProperties()
    spec = ThermalProblemSpec.from_aerotwin_types(batch.conditions, material)
    noise = default_noise_std_K if batch.noise_std_K is None else batch.noise_std_K
    return analyze_identifiability(
        forward_fn,
        batch.x_m,
        batch.y_m,
        batch.t_s,
        spec,
        param_names=param_names,
        noise_std_K=noise,
        rel_step=rel_step,
        condition_threshold=condition_threshold,
        correlation_threshold=correlation_threshold,
    )

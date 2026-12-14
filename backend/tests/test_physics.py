"""Unit and numerical verification tests for AeroTwin Day 2 physics modules."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.inference.errors import ConfigurationError, ValidationError
from backend.physics import (
    GaussianHeatSourceSpec,
    HeatTransferEquations,
    MaterialProperties,
    Nondimensionalizer,
    ParameterStatus,
    PhysicalParameterSpec,
    ReferenceScales,
    ThermalParameterRegistry,
    biot_number,
    diffusivity_ratio,
    evaluate_heat_source,
    fourier_number,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "experiments" / "configurations" / "default_thermal.yaml"


def _make_grid_points(
    *,
    Lx: float = 0.02,
    Ly: float = 0.01,
    t_max: float = 20.0,
    n: int = 16,
    dtype: torch.dtype = torch.float64,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.rand((n, 1), generator=gen, dtype=dtype) * Lx).requires_grad_(True)
    y = (torch.rand((n, 1), generator=gen, dtype=dtype) * Ly).requires_grad_(True)
    t = (torch.rand((n, 1), generator=gen, dtype=dtype) * t_max).requires_grad_(True)
    return x, y, t


def test_parameter_registry_and_thermal_diffusivity() -> None:
    """Verify parameter registry metadata, YAML loading, and alpha = k / (rho * cp)."""
    reg = ThermalParameterRegistry.from_yaml(DEFAULT_CONFIG_PATH)
    mat = reg.to_material_properties()
    cond = reg.to_thermal_conditions()

    expected_alpha = 20.0 / (8200.0 * 500.0)
    assert mat.alpha_m2_per_s == pytest.approx(expected_alpha, rel=1e-12)
    assert reg.value("alpha") == pytest.approx(expected_alpha, rel=1e-12)
    assert cond.initial_temperature_K == pytest.approx(300.0)
    assert cond.peak_gas_temperature_K == pytest.approx(1400.0)
    assert cond.gas_ramp_time_s == pytest.approx(20.0)
    assert cond.h_scale == pytest.approx(1.0)
    assert cond.nominal_heat_source_W_per_m3 == pytest.approx(0.0)

    table = reg.as_table()
    keys = {row["key"] for row in table}
    assert {
        "rho",
        "cp",
        "k",
        "alpha",
        "T0",
        "T_gas_peak",
        "T_cool",
        "h_g",
        "h_c",
        "h_scale",
        "Q_nominal",
        "L_ref",
        "t_c",
    }.issubset(keys)
    assert reg.value("t_c") == pytest.approx(
        reg.value("L_ref") ** 2 / reg.reference_scales.alpha_ref_m2_per_s, rel=1e-12
    )
    for row in table:
        assert row["status"] in {ParameterStatus.ILLUSTRATIVE.value, ParameterStatus.DERIVED.value}
        assert row["unit"] and row["symbol"] and row["meaning"] and row["source"]


def test_heat_equation_residual_analytical_and_variable_k() -> None:
    """Verify autograd PDE residual vanishes on analytical decay mode and variable-k MMS."""
    reg = ThermalParameterRegistry.default()
    mat = reg.to_material_properties()
    cond = reg.to_thermal_conditions()
    Lx, Ly = cond.domain.Lx_m, cond.domain.Ly_m

    x, y, t = _make_grid_points(Lx=Lx, Ly=Ly, t_max=cond.domain.t_max_s, n=24, dtype=torch.float64)
    decay = mat.alpha_m2_per_s * (math.pi**2) * (1.0 / (Lx**2) + 1.0 / (Ly**2))
    T_exact = 300.0 + 150.0 * torch.sin(math.pi * x / Lx) * torch.sin(math.pi * y / Ly) * torch.exp(
        -decay * t
    )

    res_dim = HeatTransferEquations.dimensional_pde_residual(T_exact, x, y, t, mat, cond)
    assert res_dim.shape == (24, 1)
    assert torch.max(torch.abs(res_dim)).item() < 1e-11

    # 1D analytical conduction mode across thickness y (x-independent):
    # T(x, y, t) = 300 + 250 * cos(pi*y/(2*Ly)) * exp(-alpha * (pi/(2*Ly))^2 * t)
    ky_1d = 0.5 * math.pi / Ly
    T_1d = 300.0 + 250.0 * torch.cos(ky_1d * y) * torch.exp(-mat.alpha_m2_per_s * (ky_1d**2) * t)
    res_1d = HeatTransferEquations.dimensional_pde_residual(T_1d, x, y, t, mat, cond)
    assert torch.max(torch.abs(res_1d)).item() < 1e-11

    # Spatially varying conductivity k(x, y) = k0 * (1 + 0.5 * x / Lx)
    # T(x, y, t) = 300 + 80 * sin(pi * x / Lx):
    # div(k grad T) = dk/dx * dT/dx + k * d2T/dx2
    def k_fn(x_in: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        return mat.k_W_per_mK * (1.0 + 0.5 * (x_in / Lx) + 0.0 * y_in)

    T_var = 300.0 + 80.0 * torch.sin(math.pi * x / Lx)
    kx = math.pi / Lx
    expected_div = mat.k_W_per_mK * (0.5 / Lx) * (
        80.0 * kx * torch.cos(kx * x)
    ) - mat.k_W_per_mK * (1.0 + 0.5 * (x / Lx)) * (80.0 * (kx**2) * torch.sin(kx * x))
    energy_res = HeatTransferEquations.energy_form_pde_residual(
        T_var, x, y, t, mat, cond, k_fn=k_fn
    )
    torch.testing.assert_close(energy_res, -expected_div, rtol=1e-10, atol=1e-8)


def test_constant_temperature_solution_and_initial_condition() -> None:
    """Verify constant T = T0 satisfies PDE, IC, adiabatic Neumann, and T=T_inf Robin."""
    reg = ThermalParameterRegistry.default()
    mat = reg.to_material_properties()
    cond = reg.to_thermal_conditions()

    x, y, t = _make_grid_points(n=12, dtype=torch.float64)
    t_zero = torch.zeros_like(t, requires_grad=True)
    T_const = torch.full_like(x, cond.initial_temperature_K)

    res_pde = HeatTransferEquations.dimensional_pde_residual(T_const, x, y, t, mat, cond)
    torch.testing.assert_close(res_pde, torch.zeros_like(res_pde), atol=1e-13, rtol=0.0)

    res_ic = HeatTransferEquations.initial_condition_residual(T_const, cond)
    torch.testing.assert_close(res_ic, torch.zeros_like(res_ic), atol=1e-13, rtol=0.0)

    res_ic_perturbed = HeatTransferEquations.initial_condition_residual(T_const + 12.5, cond)
    torch.testing.assert_close(res_ic_perturbed, torch.full_like(T_const, 12.5))

    nx_left = torch.full_like(x, -1.0)
    ny_zero = torch.zeros_like(x)
    res_neu = HeatTransferEquations.neumann_boundary_residual(
        T_const, x, y, nx_left, ny_zero, mat.k_W_per_mK, q_out_W_per_m2=0.0
    )
    torch.testing.assert_close(res_neu, torch.zeros_like(res_neu), atol=1e-13, rtol=0.0)

    # At t = 0, T_gas(0) == T0 == 300 K and T_cool == 300 K, so constant T=300 K has 0 Robin flux.
    nx_zero = torch.zeros_like(x)
    ny_top = torch.full_like(x, 1.0)
    ny_bot = torch.full_like(x, -1.0)
    res_top_t0 = HeatTransferEquations.outer_robin_boundary_residual(
        T_const, x, y, t_zero, nx_zero, ny_top, mat, cond
    )
    res_bot = HeatTransferEquations.cooling_robin_boundary_residual(
        T_const, x, y, nx_zero, ny_bot, mat, cond
    )
    torch.testing.assert_close(res_top_t0, torch.zeros_like(res_top_t0), atol=1e-13, rtol=0.0)
    torch.testing.assert_close(res_bot, torch.zeros_like(res_bot), atol=1e-13, rtol=0.0)


def test_outer_robin_and_cooling_robin_sign_conventions() -> None:
    """Verify outward normal sign conventions on outer gas and cooling-hole Robin boundaries."""
    reg = ThermalParameterRegistry.default()
    mat = reg.to_material_properties()
    cond = reg.to_thermal_conditions()
    k = mat.k_W_per_mK
    Ly = cond.domain.Ly_m

    # Cooling wall at y = 0 has outward normal n = (0, -1), so dT/dn = -dT/dy.
    # For T(y) = T_wall + slope * y, exact Robin -k dT/dn = h_c*(T - T_cool) holds when
    # k * slope = h_c * (T_wall - T_cool).
    x = (
        torch.linspace(0.0, cond.domain.Lx_m, 8, dtype=torch.float64)
        .unsqueeze(1)
        .requires_grad_(True)
    )
    y_bot = torch.zeros_like(x, requires_grad=True)
    h_c = cond.bottom_cooling.h_W_per_m2K
    T_cool = cond.bottom_cooling.T_inf_K
    assert h_c is not None and T_cool is not None
    T_wall = 420.0
    slope_bot = (h_c / k) * (T_wall - T_cool)
    T_lin_bot = T_wall + slope_bot * y_bot + 0.0 * x
    res_cool = HeatTransferEquations.cooling_robin_boundary_residual(
        T_lin_bot, x, y_bot, torch.zeros_like(x), torch.full_like(x, -1.0), mat, cond
    )
    torch.testing.assert_close(res_cool, torch.zeros_like(res_cool), atol=1e-10, rtol=1e-10)

    # Outer surface at y = Ly has outward normal n = (0, +1), so dT/dn = +dT/dy.
    # With spatially varying h_g(s) = 1000 * (1 + 0.2 * s / Lx) and t = 20 s (T_gas = 1400 K):
    # -k * dT/dy = h_g(s) * h_scale * (T_surf - T_gas) => dT/dy = -(h_eff / k) * (T_surf - T_gas).
    y_top = torch.full_like(x, Ly, requires_grad=True)
    t_peak = torch.full_like(x, cond.domain.t_max_s, requires_grad=True)

    def h_profile(s: torch.Tensor) -> torch.Tensor:
        return 1000.0 * (1.0 + 0.2 * s / cond.domain.Lx_m)

    T_surf = 900.0
    h_eff = h_profile(x.detach()) * cond.h_scale
    slope_top = -(h_eff / k) * (T_surf - cond.peak_gas_temperature_K)
    T_lin_top = T_surf + slope_top * (y_top - Ly)
    res_outer = HeatTransferEquations.outer_robin_boundary_residual(
        T_lin_top,
        x,
        y_top,
        t_peak,
        torch.zeros_like(x),
        torch.full_like(x, 1.0),
        mat,
        cond,
        h_g_profile=h_profile,
    )
    torch.testing.assert_close(res_outer, torch.zeros_like(res_outer), atol=1e-9, rtol=1e-9)


def test_dimensional_and_nondimensional_consistency() -> None:
    """Verify Fo, Bi, chain-rule conversions, and dimensional vs dimensionless residuals."""
    reg = ThermalParameterRegistry.default()
    mat = reg.to_material_properties()
    cond = reg.to_thermal_conditions()
    nondim = Nondimensionalizer(reg.reference_scales)
    gauss = GaussianHeatSourceSpec(enabled=True, peak_Q_W_per_m3=5e6)

    groups = nondim.compute_groups(mat, cond)
    L = reg.reference_scales.L_ref_m
    assert groups.fourier_number_at_t_max == pytest.approx(
        fourier_number(mat.alpha_m2_per_s, cond.domain.t_max_s, L)
    )
    assert groups.biot_gas == pytest.approx(biot_number(1000.0, L, mat.k_W_per_mK))
    assert groups.biot_cooling == pytest.approx(biot_number(500.0, L, mat.k_W_per_mK))
    assert groups.diffusivity_ratio == pytest.approx(
        diffusivity_ratio(mat.alpha_m2_per_s, reg.reference_scales.alpha_ref_m2_per_s)
    )

    # Coordinate and temperature round-trips (NumPy + PyTorch)
    x_np = np.array([0.002, 0.015], dtype=np.float64)
    y_np = np.array([0.001, 0.009], dtype=np.float64)
    t_np = np.array([2.0, 15.0], dtype=np.float64)
    xs_np, ys_np, ts_np = nondim.coords_to_dimless(x_np, y_np, t_np)
    x_rt, y_rt, t_rt = nondim.coords_to_si(xs_np, ys_np, ts_np)
    np.testing.assert_allclose(x_rt, x_np)
    np.testing.assert_allclose(y_rt, y_np)
    np.testing.assert_allclose(t_rt, t_np)

    # Compare dimensional and scaled residuals for an arbitrary smooth field with Gaussian source
    x_star = torch.linspace(0.2, 1.8, 10, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    y_star = torch.linspace(0.1, 0.9, 10, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    t_star = torch.linspace(0.1, 0.9, 10, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    theta = 0.3 * torch.sin(x_star) * torch.cos(y_star) + 0.4 * t_star

    r_pde_star = HeatTransferEquations.dimensionless_pde_residual(
        theta, x_star, y_star, t_star, mat, cond, nondim, gaussian_source=gauss
    )

    x_m, y_m, t_s = nondim.coords_to_si(x_star.detach(), y_star.detach(), t_star.detach())
    x_m.requires_grad_(True)
    y_m.requires_grad_(True)
    t_s.requires_grad_(True)
    xs2, ys2, ts2 = nondim.coords_to_dimless(x_m, y_m, t_s)
    theta2 = 0.3 * torch.sin(xs2) * torch.cos(ys2) + 0.4 * ts2
    T_K = nondim.temp_to_si(theta2)

    r_pde_dim = HeatTransferEquations.dimensional_pde_residual(
        T_K, x_m, y_m, t_s, mat, cond, gaussian_source=gauss
    )
    torch.testing.assert_close(
        r_pde_dim, nondim.pde_residual_to_si(r_pde_star), rtol=1e-11, atol=1e-11
    )

    # Outer and cooling Robin scaling equivalence
    nx_zero = torch.zeros_like(x_star)
    ny_top = torch.ones_like(x_star)
    ny_bot = -torch.ones_like(x_star)
    r_outer_star = HeatTransferEquations.dimensionless_outer_robin_residual(
        theta, x_star, y_star, t_star, nx_zero, ny_top, mat, cond, nondim
    )
    r_outer_dim = HeatTransferEquations.outer_robin_boundary_residual(
        T_K, x_m, y_m, t_s, nx_zero, ny_top, mat, cond
    )
    torch.testing.assert_close(
        r_outer_dim,
        nondim.robin_residual_to_si(r_outer_star, mat.k_W_per_mK),
        rtol=1e-10,
        atol=1e-8,
    )

    r_cool_star = HeatTransferEquations.dimensionless_cooling_robin_residual(
        theta, x_star, y_star, nx_zero, ny_bot, mat, cond, nondim
    )
    r_cool_dim = HeatTransferEquations.cooling_robin_boundary_residual(
        T_K, x_m, y_m, nx_zero, ny_bot, mat, cond
    )
    torch.testing.assert_close(
        r_cool_dim, nondim.robin_residual_to_si(r_cool_star, mat.k_W_per_mK), rtol=1e-10, atol=1e-8
    )

    # IC residual scaling
    r_ic_star = HeatTransferEquations.dimensionless_initial_condition_residual(theta, cond, nondim)
    r_ic_dim = HeatTransferEquations.initial_condition_residual(T_K, cond)
    torch.testing.assert_close(r_ic_dim, r_ic_star * nondim.delta_T, rtol=1e-12, atol=1e-10)


def test_gaussian_heat_source_and_dtype_reproducibility() -> None:
    """Verify localized Gaussian source and float32/float64 reproducibility."""
    reg = ThermalParameterRegistry.default()
    cond = reg.to_thermal_conditions()
    gauss = GaussianHeatSourceSpec(
        enabled=True,
        peak_Q_W_per_m3=1.0e7,
        center_x_m=0.01,
        center_y_m=0.005,
        sigma_x_m=0.002,
        sigma_y_m=0.001,
        turn_on_time_s=2.0,
    )
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([[0.01], [0.02]], dtype=dtype)
        y = torch.tensor([[0.005], [0.005]], dtype=dtype)
        t = torch.tensor([[20.0], [20.0]], dtype=dtype)
        Q = evaluate_heat_source(x, y, t, cond, gaussian_source=gauss)
        assert Q.dtype == dtype
        assert Q.shape == (2, 1)
        assert Q[0, 0].item() > Q[1, 0].item() > 0.0


def test_invalid_parameters_shapes_dtypes_and_nans() -> None:
    """Verify strict error handling on invalid physical parameters, shapes, dtypes, and NaNs."""
    reg = ThermalParameterRegistry.default()
    mat = reg.to_material_properties()
    cond = reg.to_thermal_conditions()

    with pytest.raises(ValidationError):
        ThermalParameterRegistry.from_values(k=-5.0)

    with pytest.raises(ValidationError):
        MaterialProperties(k_W_per_mK=20.0, rho_kg_per_m3=0.0, cp_J_per_kgK=500.0)

    with pytest.raises(ValidationError):
        ReferenceScales(L_ref_m=0.01, T_ref_K=300.0, delta_T_K=-10.0)

    with pytest.raises(ValidationError):
        GaussianHeatSourceSpec(enabled=True, sigma_x_m=0.0)

    with pytest.raises(ValidationError):
        PhysicalParameterSpec(
            key="k",
            name="Conductivity",
            symbol="k",
            value=float("nan"),
            unit="W/(m*K)",
            meaning="test",
            source="test",
            status=ParameterStatus.ILLUSTRATIVE,
        )

    with pytest.raises(ConfigurationError):
        ThermalParameterRegistry.from_yaml(REPO_ROOT / "nonexistent.yaml")

    # Tensor validation: wrong rank, int dtype, NaN, mismatched rows, non-unit normal
    x_good, y_good, t_good = _make_grid_points(n=4, dtype=torch.float64)
    T_good = torch.full_like(x_good, 300.0)

    with pytest.raises(ValidationError):
        HeatTransferEquations.initial_condition_residual(torch.ones(4, dtype=torch.float64), cond)

    with pytest.raises(ValidationError):
        HeatTransferEquations.initial_condition_residual(
            torch.ones((4, 1), dtype=torch.int64), cond
        )

    T_nan = T_good.clone()
    T_nan[0, 0] = float("nan")
    with pytest.raises(ValidationError):
        HeatTransferEquations.initial_condition_residual(T_nan, cond)

    with pytest.raises(ValidationError):
        HeatTransferEquations.dimensional_pde_residual(
            torch.ones((5, 1), dtype=torch.float64), x_good, y_good, t_good, mat, cond
        )

    with pytest.raises(ValidationError):
        HeatTransferEquations.cooling_robin_boundary_residual(
            T_good,
            x_good,
            y_good,
            torch.full_like(x_good, 2.0),
            torch.zeros_like(x_good),
            mat,
            cond,
        )

    with pytest.raises(ValidationError):
        HeatTransferEquations.energy_form_pde_residual(
            T_good,
            x_good,
            y_good,
            t_good,
            mat,
            cond,
            k_fn=lambda a, b: torch.full_like(a, -1.0),
        )

# AeroTwin Phase 1: Physical Parameter Specification

- **Configuration Source:** [`default_thermal.yaml`](../experiments/configurations/default_thermal.yaml)
- **Code Registry:** [`ThermalParameterRegistry`](../backend/physics/parameters.py)
- **Important Disclaimer:** None of the default numbers below are experimentally measured gas-turbine engine operating parameters or certified aerospace safety limits. All baseline constants are **illustrative synthetic benchmark values** (or analytically derived from them).

---

## 1. Core Physical Parameter Table

| Parameter | Symbol | Default Value | SI Unit | Physical Meaning | Status | Source / Justification | Configurability | Validity Constraints |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| Density | $\rho$ | `8200.0` | `kg/m^3` | Solid blade alloy mass per unit volume | `illustrative` | Order-of-magnitude representative superalloy value | YAML `material.rho_kg_per_m3`; `from_values(rho=...)` | Finite, $\rho > 0$; benchmark range `[4000, 10000]` |
| Specific heat | $c_p$ | `500.0` | `J/(kg*K)` | Thermal energy stored per kg and Kelvin | `illustrative` | Representative metallic solid specific heat | YAML `material.cp_J_per_kgK`; `from_values(cp=...)` | Finite, $c_p > 0$; benchmark range `[300, 900]` |
| Conductivity | $k$ | `20.0` | `W/(m*K)` | Conductive heat flux coefficient in Fourier's law | `illustrative` | Representative alloy thermal conductivity | YAML `material.k_W_per_mK`; `from_values(k=...)` | Finite, $k > 0$; benchmark range `[5, 60]` |
| Diffusivity | $\alpha$ | `4.87804878e-6` | `m^2/s` | Diffusion rate vs storage capacity $k/(\rho c_p)$ | `derived` | Computed analytically from $k, \rho, c_p$ | Read-only derived property `alpha_m2_per_s` | Strictly equals $k/(\rho c_p) > 0$; `[1e-7, 1e-4]` |
| Initial temperature | $T_0$ | `300.0` | `K` | Uniform solid temperature at $t = 0\text{ s}$ | `illustrative` | Approved Phase 1 synthetic benchmark baseline | YAML `conditions.initial_temperature_K` | Finite, $T_0 > 0$; `[200, 2200]` |
| Gas temperature (peak) | $T_{\text{gas,peak}}$ | `1400.0` | `K` | Peak ambient gas temperature on outer surface | `illustrative` | Approved Phase 1 synthetic benchmark baseline | YAML `conditions.peak_gas_temperature_K` | Finite, $> 0$; `[200, 2200]` |
| Coolant temperature | $T_{\text{cool}}$ | `300.0` | `K` | Ambient coolant temperature at cooling walls | `illustrative` | Approved Phase 1 internal cooling baseline | YAML `conditions.boundaries.bottom_cooling_wall.T_inf_K` | Finite, $> 0$; `[200, 2200]` |
| Gas convection coeff. | $h_g$ | `1000.0` | `W/(m^2*K)` | Base outer-surface convective transfer coeff. | `illustrative` | Synthetic convective heat-transfer benchmark | YAML `top_outer_surface.h_base_W_per_m2K` | Finite, $h_g \ge 0$; `[0, 10000]` |
| Cooling convection coeff. | $h_c$ | `500.0` | `W/(m^2*K)` | Internal cooling-wall convective transfer coeff. | `illustrative` | Synthetic internal-cooling benchmark | YAML `bottom_cooling_wall.h_W_per_m2K` | Finite, $h_c \ge 0$; `[0, 10000]` |
| Heat generation | $Q$ | `0.0` | `W/m^3` | Nominal internal volumetric heat generation | `illustrative` | Approved nominal operating condition ($Q = 0$) | YAML `conditions.nominal_heat_source_W_per_m3` | Finite; `[-1e9, 1e9]` |
| Characteristic length | $L$ | `0.01` | `m` | Reference spatial length for nondimensionalization | `illustrative` | Section thickness $L_y$ of 2D benchmark | YAML `reference_scales.L_ref_m` | Finite, $L > 0$; `[1e-4, 1.0]` |
| Characteristic time | $t_c$ | `20.5` | `s` | Reference thermal diffusion timescale $L^2 / \alpha_{\text{ref}}$ | `derived` | Computed analytically from fixed $L$ and $\alpha_{\text{ref}}$ | Derived property `ReferenceScales.t_ref_s` | Strictly equals $L^2 / \alpha_{\text{ref}} > 0$; `[1e-3, 1e5]` |

---

## 2. Operating, Domain, and Scaling Parameters

| Parameter | Symbol | Default Value | SI Unit | Physical Meaning | Status | Configurability | Validity Constraints |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| Convection scaling | $h_{\text{scale}}$ | `1.0` | `1` | Operating multiplier on outer convection $h_g$ | `illustrative` | YAML `conditions.h_scale` | Finite, $> 0$; `[0.1, 5.0]` |
| Gas ramp time | $\tau_{\text{ramp}}$ | `20.0` | `s` | Duration for $T_{\text{gas}}(t)$ ramp from $T_0$ to $T_{\text{gas,peak}}$ | `illustrative` | YAML `conditions.gas_ramp_time_s` | Finite, $> 0$; `[0.01, 120.0]` |
| Domain width | $L_x$ | `0.02` | `m` | Cross-section horizontal extent | `illustrative` | YAML `domain.Lx_m` | Finite, $L_x > 0$ |
| Domain thickness | $L_y$ | `0.01` | `m` | Cross-section thickness between walls | `illustrative` | YAML `domain.Ly_m` | Finite, $L_y > 0$ |
| Time horizon | $t_{\max}$ | `20.0` | `s` | Simulation end time | `illustrative` | YAML `domain.t_max_s` | Finite, $t_{\max} > 0$ |
| Reference temperature | $T_{\text{ref}}$ | `300.0` | `K` | Offset subtracted before scaling $\theta$ | `illustrative` | YAML `reference_scales.T_ref_K` | Finite, $T_{\text{ref}} > 0$ |
| Temperature span | $\Delta T$ | `1100.0` | `K` | Temperature scale $T_{\text{gas,peak}} - T_0$ | `illustrative` | YAML `reference_scales.delta_T_K` | Finite, $\Delta T > 0$ |
| Fixed ref. diffusivity | $\alpha_{\text{ref}}$ | `4.87804878e-6` | `m^2/s` | Fixed reference diffusivity keeping $t_c$ invariant | `illustrative` | YAML `reference_scales.alpha_ref_m2_per_s` | Finite, $\alpha_{\text{ref}} > 0$ |

---

## 3. Optional Anomaly Heat-Source Parameters (Disabled by Default)

Configured under `conditions.gaussian_heat_source` in [`default_thermal.yaml`](../experiments/configurations/default_thermal.yaml) and [`GaussianHeatSourceSpec`](../backend/physics/parameters.py):

- `enabled`: `false` (nominal benchmark has $Q = 0$)
- `peak_Q_W_per_m3`: `0.0` ($\text{W/m}^3$, finite)
- `center_x_m`, `center_y_m`: `0.01`, `0.005` ($\text{m}$, finite)
- `sigma_x_m`, `sigma_y_m`: `0.0015`, `0.0015` ($\text{m}$, strictly $> 0$)
- `turn_on_time_s`: `1.0` ($\text{s}$, strictly $> 0$)

---

## 4. Runtime Validation Rules

- Any `NaN`, `Inf`, negative/zero diffusivity factor ($k, \rho, c_p, L, \Delta T, \alpha_{\text{ref}}$), negative convection coefficient ($h_g, h_c$), or invalid range raises `ValidationError` at construction time.
- Any discrepancy between `alpha` and `k/(rho*cp)` or between `t_c` and `L^2/alpha_ref` raises `ValidationError`.
- Missing or malformed YAML keys raise `ConfigurationError`.

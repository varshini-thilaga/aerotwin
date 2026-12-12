# AeroTwin Phase 1: Scientific Specification

- **Status:** M0 Specification (Experiments `PENDING`)
- **Scope:** Person 1 — Scientific Core (Mathematics, Reference Solver, Synthetic Data, Models, Experiments, Validation, Interfaces)

---

## 1. Problem Definition and Research Question

AeroTwin Phase 1 investigates whether an adaptive Physics-Informed Neural Network (PINN) can reconstruct transient two-dimensional (2D) temperature fields from sparse, noisy sensor observations while remaining physically consistent, identifying poorly learned spatial/temporal regions, and estimating unknown thermal properties.

We answer this research question through controlled, reproducible experiments comparing data-only baselines, standard PINNs, adaptive collocation/loss-balanced PINNs, deep ensembles, and inverse parameter estimators against an independent numerical reference solver. A negative result (e.g., where adaptive sampling or inverse estimation fails under high noise or unidentifiable boundary configurations) is treated as a valid scientific finding.

**Scope boundaries (Phase 1):**
- Included: 2D transient heat conduction with constant isotropic properties, Dirichlet/Neumann/Robin boundaries, volumetric heat sources, sparse noisy synthetic observations, inverse estimation of diffusivity $\alpha$ and heat transfer coefficient $h$, ensemble disagreement analysis, thermal gradient/hotspot analysis, and typed Python interfaces.
- Excluded: 3D blade geometry, temperature-dependent or anisotropic material properties, fluid flow (Navier–Stokes / conjugate heat transfer), thermoelasticity, film cooling, thermal radiation, frontend UI, and FastAPI deployment.

---

## 2. Governing Equations (Dimensional SI Form)

Let the spatial domain be a 2D rectangle $\Omega = [0, L_x] \times [0, L_y]$ (units: $\text{m}$) and the time domain be $t \in [0, t_{\max}]$ (units: $\text{s}$). Temperature is $T(x, y, t)$ in Kelvin ($\text{K}$).

For constant isotropic thermal conductivity $k$ ($\text{W/(m}\cdot\text{K)}$), density $\rho$ ($\text{kg/m}^3$), and specific heat capacity $c_p$ ($\text{J/(kg}\cdot\text{K)}$), the transient heat conduction equation is:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{Q(x, y, t)}{\rho c_p}, \qquad \alpha = \frac{k}{\rho c_p}$$

where:
- $\alpha$ is thermal diffusivity ($\text{m}^2/\text{s}$),
- $Q(x, y, t)$ is the volumetric heat source ($\text{W/m}^3$).

### 2.1 Boundary Conditions

Let $\mathbf{n}$ denote the unit **outward** normal on $\partial\Omega$:
- Left ($x = 0$): $\mathbf{n} = (-1, 0)$, so $\frac{\partial T}{\partial n} = -\frac{\partial T}{\partial x}$.
- Right ($x = L_x$): $\mathbf{n} = (+1, 0)$, so $\frac{\partial T}{\partial n} = +\frac{\partial T}{\partial x}$.
- Bottom ($y = 0$): $\mathbf{n} = (0, -1)$, so $\frac{\partial T}{\partial n} = -\frac{\partial T}{\partial y}$.
- Top ($y = L_y$): $\mathbf{n} = (0, +1)$, so $\frac{\partial T}{\partial n} = +\frac{\partial T}{\partial y}$.

Supported boundary condition types on each boundary segment $\Gamma \subseteq \partial\Omega$:
1. **Dirichlet:**
   $$T = T_b(x, y, t)$$
2. **Neumann (prescribed outward heat flux $q_{\text{out}}$ in $\text{W/m}^2$):**
   $$-k \frac{\partial T}{\partial n} = q_{\text{out}}(x, y, t)$$
   With $q_{\text{out}} > 0$ representing heat leaving the solid domain, and $q_{\text{out}} = 0$ representing an adiabatic (insulated) wall.
3. **Robin (convective heat transfer with $h \ge 0$ in $\text{W/(m}^2\cdot\text{K)}$ and ambient temperature $T_\infty$ in $\text{K}$):**
   $$-k \frac{\partial T}{\partial n} = h \left(T - T_\infty(x, y, t)\right)$$

### 2.2 Initial Condition

$$T(x, y, 0) = T_0(x, y), \qquad (x, y) \in \Omega$$

---

## 3. Illustrative Default Case (Not Real Engine Data)

> **Disclaimer:** All parameters below define an **illustrative, synthetic benchmark** representing a simplified rectangular metallic section. They are **not** real gas-turbine engine operating measurements or safety limits.

| Parameter | Symbol | Default Value | Units |
| :--- | :---: | :--- | :--- |
| Domain width | $L_x$ | $0.02$ | $\text{m}$ |
| Domain thickness | $L_y$ | $0.01$ | $\text{m}$ |
| Time horizon | $t_{\max}$ | $20.0$ | $\text{s}$ |
| Thermal conductivity | $k$ | $20.0$ | $\text{W/(m}\cdot\text{K)}$ |
| Density | $\rho$ | $8200.0$ | $\text{kg/m}^3$ |
| Specific heat capacity | $c_p$ | $500.0$ | $\text{J/(kg}\cdot\text{K)}$ |
| Thermal diffusivity | $\alpha = k/(\rho c_p)$ | $4.87804878 \times 10^{-6}$ | $\text{m}^2/\text{s}$ |
| Gas-side heat transfer coeff. (base) | $h_{\text{gas,base}}$ | $1000.0$ | $\text{W/(m}^2\cdot\text{K)}$ |
| Gas-side convection scaling | $h_{\text{scale}}$ | $1.0$ | dimensionless |
| Cooling-wall heat transfer coeff. | $h_{\text{cool}}$ | $500.0$ | $\text{W/(m}^2\cdot\text{K)}$ |
| Initial temperature | $T_0$ | $300.0$ | $\text{K}$ |
| Peak gas temperature | $T_{\text{gas,peak}}$ | $1400.0$ | $\text{K}$ |
| Gas temperature ramp time | $\tau_{\text{ramp}}$ | $20.0$ | $\text{s}$ |
| Coolant temperature | $T_{\text{cool}}$ | $300.0$ | $\text{K}$ |
| Nominal volumetric heat source | $Q$ | $0.0$ | $\text{W/m}^3$ |

Notice the characteristic through-thickness diffusion time is $L_y^2 / \alpha \approx 20.5\text{ s}$, so $t \in [0, 20\text{ s}]$ captures the primary transient heat-up and gradient formation across the $y$-direction.

### 3.1 Boundary and Initial Compatibility

To keep initial and boundary conditions mathematically compatible at $t = 0$ and at all four corners:
- **Initial condition:** Uniform $T(x, y, 0) = T_0 = 300\text{ K}$, so $\nabla T(x, y, 0) = \mathbf{0}$.
- **Left ($x = 0$) and Right ($x = L_x$):** Adiabatic Neumann ($q_{\text{out}} = 0$), giving $\frac{\partial T}{\partial x} = 0$, consistent with $T_0$ at $t = 0$ and with the top/bottom Robin conditions at all four corners.
- **Top ($y = L_y$, outer gas-exposed surface):** Robin with $h_{\text{top}} = h_{\text{scale}} \cdot h_{\text{gas,base}} = 1000\text{ W/(m}^2\cdot\text{K)}$ and a smooth ramp from $T_0$ to $T_{\text{gas,peak}}$ over $\tau_{\text{ramp}} = 20.0\text{ s}$:
  $$T_{\infty,\text{top}}(t) = T_0 + (T_{\text{gas,peak}} - T_0)\,\sin^2\!\left(\frac{\pi}{2}\,\min\!\left(\frac{t}{\tau_{\text{ramp}}}, 1.0\right)\right)$$
  At $t = 0$, $T_{\infty,\text{top}}(0) = T_0 = 300\text{ K}$ with $\frac{d T_{\infty,\text{top}}}{dt}(0) = 0$, so the initial boundary flux $-k \frac{\partial T}{\partial y} = h_{\text{top}}(T_0 - T_0) = 0$ matches $\nabla T(x, y, 0) = \mathbf{0}$, and $T_{\infty,\text{top}}(20\text{ s}) = 1400\text{ K}$.
- **Bottom ($y = 0$, cooling-hole wall boundary):** Separate Robin convective boundary with $h_{\text{bot}} = h_{\text{cool}} = 500\text{ W/(m}^2\cdot\text{K)}$ and coolant temperature $T_{\infty,\text{bot}}(t) = T_{\text{cool}} = 300\text{ K}$.
  At $t = 0$, $T_{\infty,\text{bot}}(0) = T_0 = 300\text{ K}$, matching the zero initial flux.

**Separate hard cases (explicitly labeled when used):**
1. **Thermal shock case:** Discontinuous step in boundary temperature or ambient temperature at $t = 0^+$ (e.g., constant $T_{\infty,\text{top}} = 1400\text{ K}$ or Dirichlet $T(x, L_y, t) = 1400\text{ K}$ for $t > 0$ with $T(x, y, 0) = 300\text{ K}$). Used specifically to stress-test Crank–Nicolson oscillation warnings and adaptive PINN sampling.
2. **Sharp-gradient localized source case:** Smooth Gaussian volumetric heat source $Q(x, y, t) = Q_0 \left(1 - e^{-t/\tau_Q}\right) \exp\left(-\frac{(x - x_c)^2}{2\sigma_x^2} - \frac{(y - y_c)^2}{2\sigma_y^2}\right)$ (e.g., $Q_0 = 2 \times 10^7\text{ W/m}^3$, $\sigma_x = \sigma_y = 0.0015\text{ m}$), creating steep local gradients where uniform collocation under-resolves the hotspot.

---

## 4. Nondimensionalization and Chain-Rule Derivation

Neural networks train poorly on raw SI coordinates ($x \sim 10^{-2}\text{ m}$, $t \sim 10^1\text{ s}$, $T \sim 10^3\text{ K}$) due to ill-conditioned gradients and large constant Kelvin offsets. All PINNs and scaled metrics operate on dimensionless variables while **all public interfaces accept and return SI units**.

### 4.1 Fixed Reference Scales

Choose fixed reference scales independent of unknown or varying parameters:
- Reference length: $L_{\text{ref}} = L_y = 0.01\text{ m}$ (or configurable $L_{\text{ref}} > 0$).
- Reference diffusivity: $\alpha_{\text{ref}} = \frac{k_{\text{ref}}}{\rho_{\text{ref}} c_{p,\text{ref}}} = \frac{20.0}{8200.0 \times 500.0} = 4.87804878 \times 10^{-6}\text{ m}^2/\text{s}$. **Crucial:** $\alpha_{\text{ref}}$ stays fixed even when $\alpha$ varies across conditions or is estimated in inverse problems.
- Reference time: $t_{\text{ref}} = \frac{L_{\text{ref}}^2}{\alpha_{\text{ref}}} \approx 20.5\text{ s}$.
- Reference temperature offset and span: $T_{\text{ref}} = 300.0\text{ K}$, $\Delta T = 1100.0\text{ K}$ (representing $T_{\text{gas,peak}} - T_0$).

Define dimensionless variables:

$$\hat{x} = \frac{x}{L_{\text{ref}}}, \qquad \hat{y} = \frac{y}{L_{\text{ref}}}, \qquad \hat{t} = \frac{t}{t_{\text{ref}}}, \qquad \theta(\hat{x}, \hat{y}, \hat{t}) = \frac{T(x, y, t) - T_{\text{ref}}}{\Delta T}$$

For the default case ($L_x = 0.02\text{ m}$, $L_y = 0.01\text{ m}$, $t_{\max} = 20\text{ s}$), the scaled coordinates lie in $\hat{x} \in [0, 2]$, $\hat{y} \in [0, 1]$, $\hat{t} \in [0, 0.9756]$, and $\theta \in [0.0, 1.0]$ (for $Q = 0$).

### 4.2 Chain-Rule Transformation of Derivatives

By the chain rule:

$$\frac{\partial T}{\partial t} = \frac{\Delta T}{t_{\text{ref}}} \frac{\partial \theta}{\partial \hat{t}} = \frac{\alpha_{\text{ref}} \Delta T}{L_{\text{ref}}^2} \frac{\partial \theta}{\partial \hat{t}}$$

$$\frac{\partial T}{\partial x} = \frac{\Delta T}{L_{\text{ref}}} \frac{\partial \theta}{\partial \hat{x}}, \qquad \frac{\partial^2 T}{\partial x^2} = \frac{\Delta T}{L_{\text{ref}}^2} \frac{\partial^2 \theta}{\partial \hat{x}^2}$$

$$\frac{\partial T}{\partial y} = \frac{\Delta T}{L_{\text{ref}}} \frac{\partial \theta}{\partial \hat{y}}, \qquad \frac{\partial^2 T}{\partial y^2} = \frac{\Delta T}{L_{\text{ref}}^2} \frac{\partial^2 \theta}{\partial \hat{y}^2}$$

### 4.3 Scaled PDE

Substituting the chain-rule expressions into the dimensional PDE gives:

$$\frac{\alpha_{\text{ref}} \Delta T}{L_{\text{ref}}^2} \frac{\partial \theta}{\partial \hat{t}} = \alpha \frac{\Delta T}{L_{\text{ref}}^2} \left(\frac{\partial^2 \theta}{\partial \hat{x}^2} + \frac{\partial^2 \theta}{\partial \hat{y}^2}\right) + \frac{Q}{\rho c_p}$$

Dividing both sides by $\frac{\alpha_{\text{ref}} \Delta T}{L_{\text{ref}}^2} = \frac{\Delta T}{t_{\text{ref}}}$ yields the **dimensionless PDE**:

$$\frac{\partial \theta}{\partial \hat{t}} = \hat{\alpha} \left(\frac{\partial^2 \theta}{\partial \hat{x}^2} + \frac{\partial^2 \theta}{\partial \hat{y}^2}\right) + \hat{Q}(\hat{x}, \hat{y}, \hat{t})$$

with dimensionless diffusivity ratio and dimensionless heat source:

$$\hat{\alpha} = \frac{\alpha}{\alpha_{\text{ref}}}, \qquad \hat{Q} = \frac{Q \, t_{\text{ref}}}{\rho c_p \, \Delta T} = \frac{Q \, L_{\text{ref}}^2}{\alpha_{\text{ref}} \, \rho c_p \, \Delta T}$$

The dimensional residual $r_{\text{dim}}$ and scaled residual $r_{\text{scaled}}$ are related exactly by:

$$r_{\text{dim}} := \frac{\partial T}{\partial t} - \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) - \frac{Q}{\rho c_p} = \frac{\Delta T}{t_{\text{ref}}} \, r_{\text{scaled}}$$

This identity is verified directly by automated tests in M2 and M5.

### 4.4 Scaled Boundary and Initial Conditions

Using $\frac{\partial T}{\partial n} = \frac{\Delta T}{L_{\text{ref}}} \frac{\partial \theta}{\partial \hat{n}}$ (where $\hat{n}$ is the outward normal in $(\hat{x}, \hat{y})$ coordinates):

- **Dirichlet:** $\theta - \theta_b = 0$, where $\theta_b = \frac{T_b - T_{\text{ref}}}{\Delta T}$.
- **Neumann:** $-k \frac{\Delta T}{L_{\text{ref}}} \frac{\partial \theta}{\partial \hat{n}} = q_{\text{out}} \implies \frac{\partial \theta}{\partial \hat{n}} + \hat{q}_{\text{out}} = 0$, where $\hat{q}_{\text{out}} = \frac{q_{\text{out}} L_{\text{ref}}}{k \Delta T}$.
- **Robin:** $-k \frac{\Delta T}{L_{\text{ref}}} \frac{\partial \theta}{\partial \hat{n}} = h \Delta T (\theta - \theta_\infty) \implies \frac{\partial \theta}{\partial \hat{n}} + \text{Bi}(\theta - \theta_\infty) = 0$, where $\text{Bi} = \frac{h L_{\text{ref}}}{k}$ is the Biot number and $\theta_\infty = \frac{T_\infty - T_{\text{ref}}}{\Delta T}$.
- **Initial:** $\theta(\hat{x}, \hat{y}, 0) - \theta_0(\hat{x}, \hat{y}) = 0$, where $\theta_0 = \frac{T_0 - T_{\text{ref}}}{\Delta T}$.

---

## 5. Documentation Roadmap (Section 7 Coverage)

Every topic required in Section 7 maps to verified documentation updated at each milestone:

| Topic | Document | Target Milestone | Status |
| :--- | :--- | :---: | :--- |
| Problem definition, equations, nondimensionalization, limits | `docs/scientific_spec.md` | M0 | Complete |
| Milestone roadmap & architecture | `docs/plan.md` | M0 | Complete |
| Interface contract, units, shapes, export schema | `docs/interfaces.md` | M1 | `PENDING` |
| Solver design, ghost nodes, corner treatment, convergence | `docs/solver_verification.md` | M2 | `PENDING` |
| Synthetic datasets, splits, noise & discretization budget | `docs/data_methodology.md` | M3 | `PENDING` |
| Baseline & PINN design, loss balancing, adaptive sampling | `docs/pinn_methodology.md` | M4–M6 | `PENDING` |
| Inverse parameter estimation & identifiability analysis | `docs/inverse_estimation.md` | M7 | `PENDING` |
| Ensemble reliability & error decomposition | `docs/reliability.md` | M8 | `PENDING` |
| Thermal gradient & hotspot severity methodology | `docs/thermal_analysis.md` | M9 | `PENDING` |
| Multi-condition PINN & cost/failure analysis | `docs/multi_condition.md` | M10 | `PENDING` |
| Experiment protocol, benchmark tables, contribution summary | `docs/benchmarks.md`, `docs/contribution.md` | M11 | `PENDING` |
| Teammate integration guide (Persons 2–4) & model card | `docs/integration_guide.md`, `docs/model_card.md` | M12 | `PENDING` |

---

## 6. Explicit Engineering & Modeling Limitations

1. **Simplified geometry:** Rectangular 2D cross-section $[0, L_x] \times [0, L_y]$, not a curved airfoil/turbine blade with internal serpentine cooling passages.
2. **Constant isotropic material:** $k$, $\rho$, and $c_p$ are spatially uniform and temperature-independent.
3. **Omitted physics:** No conjugate fluid flow, no film cooling, no thermal radiation, and no thermoelastic stress/strain coupling.
4. **Synthetic observations:** All sensor measurements are generated from the 2D numerical reference solver with controlled Gaussian noise; real engine telemetry is outside Phase 1 scope.
5. **Illustrative thresholds:** Any thermal severity thresholds in gradient/hotspot analysis are configurable illustrative values for software testing, never certified aerospace structural or safety limits.
6. **Solver terminology:** Finite-difference Crank–Nicolson outputs are referred to as **numerical reference data**, not exact physical ground truth.

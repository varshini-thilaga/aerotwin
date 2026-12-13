# AeroTwin Phase 1: Mathematical Model

- **Status:** Day 2 Physics & Nondimensionalization Implemented (`backend/physics/`)
- **Scope:** 2D transient heat conduction in a rectangular turbine-blade section approximation (no fluid flow, film cooling, radiation, or thermoelasticity).
- **Data Disclaimer:** Default parameters define an **illustrative synthetic benchmark**, not experimentally validated turbine operating data.

---

## 1. Domain and Governing Heat Conduction Equations

Let $\Omega = [0, L_x] \times [0, L_y] \subset \mathbb{R}^2$ represent a simplified 2D solid cross-section in SI meters ($\text{m}$), and let $t \in [0, t_{\max}]$ denote time in seconds ($\text{s}$). Temperature $T(x, y, t)$ is measured in Kelvin ($\text{K}$).

### 1.1 General Isotropic Form (Spatially Varying Conductivity Support)

From conservation of thermal energy and Fourier's law $\mathbf{q} = -k \nabla T$:

$$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot \left(k(x, y) \nabla T\right) + Q(x, y, t)$$

where $\rho > 0$ is solid density ($\text{kg/m}^3$), $c_p > 0$ is specific heat capacity ($\text{J/(kg}\cdot\text{K)}$), $k(x, y) > 0$ is isotropic thermal conductivity ($\text{W/(m}\cdot\text{K)}$), and $Q(x, y, t)$ is volumetric internal heat generation ($\text{W/m}^3$).

### 1.2 Constant-Property MVP Form

For constant, spatially uniform isotropic properties ($k, \rho, c_p$ constant), dividing by $\rho c_p$ yields:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{Q(x, y, t)}{\rho c_p}, \qquad \alpha = \frac{k}{\rho c_p}$$

where $\alpha$ is thermal diffusivity ($\text{m}^2/\text{s}$). Both formulations are implemented in pure PyTorch autograd in [`equations.py`](../backend/physics/equations.py).

---

## 2. Initial, Boundary, and Heat-Source Conditions

### 2.1 Outward Normal Vector and Sign Convention

Let $\mathbf{n} = (n_x, n_y)$ denote the unit **outward** normal on $\partial\Omega$:

- Left wall ($x = 0$): $\mathbf{n} = (-1, 0)$, so $\frac{\partial T}{\partial n} = -\frac{\partial T}{\partial x}$.
- Right wall ($x = L_x$): $\mathbf{n} = (+1, 0)$, so $\frac{\partial T}{\partial n} = +\frac{\partial T}{\partial x}$.
- Cooling-hole wall proxy ($y = 0$): $\mathbf{n} = (0, -1)$, so $\frac{\partial T}{\partial n} = -\frac{\partial T}{\partial y}$.
- Outer gas-exposed surface ($y = L_y$): $\mathbf{n} = (0, +1)$, so $\frac{\partial T}{\partial n} = +\frac{\partial T}{\partial y}$.

Under Fourier's law, the conductive heat flux **leaving** the solid across $\partial\Omega$ is $q_{\text{cond,out}} = -k \frac{\partial T}{\partial n}$. For convective cooling/heating into an ambient temperature $T_\infty$:

$$-k \frac{\partial T}{\partial n} = h (T - T_\infty)$$

Physical consistency check: when $T_\infty > T$ (hot gas heating the wall), $T - T_\infty < 0$, so $-k \frac{\partial T}{\partial n} < 0$, meaning $\frac{\partial T}{\partial n} > 0$ (temperature increases toward the hot outer wall and heat enters the solid). When $T > T_{\text{cool}}$ (wall cooled by coolant), $-k \frac{\partial T}{\partial n} > 0$, meaning heat leaves the solid into the cooling channel.

### 2.2 Condition Definitions

1. **Initial condition ($t = 0$):**
   $$T(x, y, 0) = T_0 = 300.0\text{ K}$$
2. **Outer blade surface ($y = L_y$, convective Robin):**
   $$-k \frac{\partial T}{\partial n} = h_g(s)\, h_{\text{scale}}\, \left(T - T_{\text{gas}}(t)\right)$$
   with smooth compatible ramp from $T_0$ to $T_{\text{gas,peak}}$ over $\tau_{\text{ramp}} = 20.0\text{ s}$:
   $$T_{\text{gas}}(t) = T_0 + (T_{\text{gas,peak}} - T_0)\,\sin^2\!\left(\frac{\pi}{2}\min\!\left(\frac{t}{\tau_{\text{ramp}}}, 1.0\right)\right)$$
3. **Cooling-hole walls ($y = 0$ proxy, separate convective Robin):**
   $$-k \frac{\partial T}{\partial n} = h_c \left(T - T_{\text{cool}}\right)$$
4. **Side symmetry boundaries ($x = 0$ and $x = L_x$, adiabatic Neumann):**
   $$-k \frac{\partial T}{\partial n} = 0$$
5. **Internal heat generation $Q(x, y, t)$:**
   - Nominal operating condition: $Q = 0\text{ W/m}^3$.
   - Optional localized Gaussian heat source (for anomaly experiments):
     $$Q(x, y, t) = Q_{\text{nom}} + Q_{\text{peak}}\left(1 - e^{-t/\tau_Q}\right)\exp\!\left(-\frac{(x - x_c)^2}{2\sigma_x^2} - \frac{(y - y_c)^2}{2\sigma_y^2}\right)$$

---

## 3. Physical Parameters (Centralized Configuration)

Defined in [`default_thermal.yaml`](../experiments/configurations/default_thermal.yaml) and [`parameters.py`](../backend/physics/parameters.py):

| Name | Symbol | Default Value | SI Unit | Physical Meaning | Source / Justification | Status |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| Density | $\rho$ | $8200.0$ | $\text{kg/m}^3$ | Solid alloy mass per unit volume | Superalloy order-of-magnitude default | `illustrative` |
| Specific heat capacity | $c_p$ | $500.0$ | $\text{J/(kg}\cdot\text{K)}$ | Thermal energy stored per kg and K | Metallic alloy synthetic default | `illustrative` |
| Thermal conductivity | $k$ | $20.0$ | $\text{W/(m}\cdot\text{K)}$ | Fourier conduction proportionality | Turbine-section synthetic default | `illustrative` |
| Thermal diffusivity | $\alpha$ | $4.87804878 \times 10^{-6}$ | $\text{m}^2/\text{s}$ | Diffusion vs storage rate $k/(\rho c_p)$ | Derived analytically from $k, \rho, c_p$ | `derived` |
| Initial temperature | $T_0$ | $300.0$ | $\text{K}$ | Uniform solid temperature at $t=0$ | Approved Phase 1 benchmark baseline | `illustrative` |
| Peak gas temperature | $T_{\text{gas,peak}}$ | $1400.0$ | $\text{K}$ | Peak outer convective gas temperature | Approved Phase 1 benchmark baseline | `illustrative` |
| Coolant temperature | $T_{\text{cool}}$ | $300.0$ | $\text{K}$ | Cooling-wall ambient temperature | Approved Phase 1 benchmark baseline | `illustrative` |
| Gas-side convection coeff. | $h_g$ | $1000.0$ | $\text{W/(m}^2\cdot\text{K)}$ | Base outer convective transfer coeff. | Phase 1 convective benchmark | `illustrative` |
| Cooling-side convection coeff. | $h_c$ | $500.0$ | $\text{W/(m}^2\cdot\text{K)}$ | Cooling-wall convective transfer coeff. | Phase 1 internal cooling benchmark | `illustrative` |
| Operating scaling | $h_{\text{scale}}$ | $1.0$ | $1$ (dimensionless) | Multiplier on outer convection $h_g$ | Approved Phase 1 operating parameter | `illustrative` |
| Nominal heat source | $Q$ | $0.0$ | $\text{W/m}^3$ | Internal volumetric heat generation | Approved nominal condition ($Q=0$) | `illustrative` |
| Gas ramp time | $\tau_{\text{ramp}}$ | $20.0$ | $\text{s}$ | Ramp duration from $T_0$ to $T_{\text{gas,peak}}$ | Approved Phase 1 benchmark baseline | `illustrative` |

Domain scales: $L_x = 0.02\text{ m}$, $L_y = 0.01\text{ m}$, $t_{\max} = 20.0\text{ s}$.

---

## 4. Step-by-Step Nondimensionalization

### 4.1 Characteristic Scales and Dimensionless Variables

Choose fixed characteristic scales (kept constant when material or operating parameters vary):

$$L = L_{\text{ref}} = 0.01\text{ m}, \qquad \alpha_{\text{ref}} = 4.878048780487805 \times 10^{-6}\text{ m}^2/\text{s}$$

$$t_c = \frac{L^2}{\alpha_{\text{ref}}} = 20.5\text{ s}, \qquad T_{\text{ref}} = 300.0\text{ K}, \qquad \Delta T = 1100.0\text{ K}$$

Define dimensionless coordinates and temperature:

$$x^* = \frac{x}{L}, \qquad y^* = \frac{y}{L}, \qquad t^* = \frac{t}{t_c}, \qquad \theta(x^*, y^*, t^*) = \frac{T(x, y, t) - T_{\text{ref}}}{\Delta T}$$

### 4.2 Chain-Rule Transformation and Dimensionless PDE

Applying the chain rule gives:

$$\frac{\partial T}{\partial t} = \frac{\Delta T}{t_c} \frac{\partial \theta}{\partial t^*}, \qquad \frac{\partial T}{\partial x} = \frac{\Delta T}{L} \frac{\partial \theta}{\partial x^*}, \qquad \frac{\partial^2 T}{\partial x^2} = \frac{\Delta T}{L^2} \frac{\partial^2 \theta}{\partial x^{*2}}, \qquad \frac{\partial^2 T}{\partial y^2} = \frac{\Delta T}{L^2} \frac{\partial^2 \theta}{\partial y^{*2}}$$

Substituting into $\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{Q}{\rho c_p}$ and dividing by $\frac{\Delta T}{t_c} = \frac{\alpha_{\text{ref}} \Delta T}{L^2}$ yields:

$$\frac{\partial \theta}{\partial t^*} = \alpha^* \left(\frac{\partial^2 \theta}{\partial x^{*2}} + \frac{\partial^2 \theta}{\partial y^{*2}}\right) + Q^*$$

where:

$$\alpha^* = \frac{\alpha}{\alpha_{\text{ref}}}, \qquad Q^* = \frac{Q \, t_c}{\rho c_p \, \Delta T} = \frac{Q \, L^2}{\alpha_{\text{ref}} \, \rho c_p \, \Delta T}$$

For spatially varying $k(x, y)$, $\alpha^*(x^*, y^*) = \frac{k(L x^*, L y^*)}{\rho c_p \alpha_{\text{ref}}}$ enters inside the divergence $\nabla^* \cdot (\alpha^* \nabla^* \theta)$.

### 4.3 Dimensionless Boundary and Initial Conditions

Using $\frac{\partial T}{\partial n} = \frac{\Delta T}{L} \frac{\partial \theta}{\partial n^*}$:

- **Initial condition:** $\theta(x^*, y^*, 0) = \theta_0 = \frac{T_0 - T_{\text{ref}}}{\Delta T}$ (with default $T_{\text{ref}} = T_0$, $\theta_0 = 0$).
- **Outer Robin ($y^* = L_y / L$):**
  $$\frac{\partial \theta}{\partial n^*} + \text{Bi}_g(s) \left(\theta - \theta_{\text{gas}}(t^*)\right) = 0, \qquad \text{Bi}_g(s) = \frac{h_g(s)\, h_{\text{scale}}\, L}{k}$$
- **Cooling-hole Robin ($y^* = 0$):**
  $$\frac{\partial \theta}{\partial n^*} + \text{Bi}_c \left(\theta - \theta_{\text{cool}}\right) = 0, \qquad \text{Bi}_c = \frac{h_c \, L}{k}$$
- **Adiabatic walls ($x^* = 0$ and $x^* = L_x / L$):** $\frac{\partial \theta}{\partial n^*} = 0$.

### 4.4 Dimensionless Groups on Default Benchmark

Evaluated directly via [`Nondimensionalizer.compute_groups`](../backend/physics/nondim.py):

| Group | Definition | Default Value ($t = 20\text{ s}$) | Physical Interpretation |
| :--- | :--- | :---: | :--- |
| Fourier number ($\text{Fo}$) | $\frac{\alpha t}{L^2} = \alpha^* t^*$ | $0.9756$ | Dimensionless thermal diffusion time across thickness $L$ |
| Outer Biot number ($\text{Bi}_g$) | $\frac{h_g h_{\text{scale}} L}{k}$ | $0.50$ | Ratio of internal conductive resistance to outer convective resistance |
| Cooling Biot number ($\text{Bi}_c$) | $\frac{h_c L}{k}$ | $0.25$ | Ratio of internal conductive resistance to cooling-wall convective resistance |
| Diffusivity ratio ($\alpha^*$) | $\frac{\alpha}{\alpha_{\text{ref}}}$ | $1.00$ | Scaled diffusivity when material properties match reference |

---

## 5. Model Limitations

1. Idealized 2D rectangular domain; not full 3D turbine blade geometry.
2. Constant isotropic $\rho$, $c_p$, and nominal $k$ (spatially varying $k(x, y)$ supported in equations only; temperature-dependent properties excluded).
3. No Navier–Stokes fluid flow, conjugate heat transfer, film cooling, thermal radiation, or thermoelastic stress.
4. No real engine experimental validation; all reference fields are synthetic numerical outputs.

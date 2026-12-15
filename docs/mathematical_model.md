# AeroTwin Phase 1: Mathematical Model

- **Status:** Day 3 Finalized Mathematical Formulation (`backend/physics/` verified; FEM & PINN training `PENDING`)
- **Scope:** 2D transient heat conduction in a turbine-blade cross-section approximation (no fluid flow, film cooling, radiation, or thermoelasticity).
- **Data Disclaimer:** Default parameters define an **illustrative synthetic benchmark**, not experimentally validated turbine operating data.

---

## 1. Governing Physics and Conservation of Thermal Energy

Let $\Omega \subset \mathbb{R}^2$ be a bounded Lipschitz 2D solid cross-section with coordinates $(x, y)$ in meters ($\text{m}$), boundary $\partial\Omega$, and time interval $t \in [0, t_{\max}]$ in seconds ($\text{s}$). In Phase 1, the baseline computational domain is the rectangular section $\Omega = [0, L_x] \times [0, L_y]$.

### 1.1 Integral Energy Balance and Differential Form

For any fixed control sub-volume $V \subseteq \Omega$ with outward unit normal $\mathbf{n}$, conservation of thermal energy states that the rate of change of stored internal thermal energy equals the net conductive heat entering across $\partial V$ plus internal volumetric heat generation:

$$\frac{d}{dt} \int_V \rho c_p T \, dV = -\int_{\partial V} \mathbf{q} \cdot \mathbf{n} \, dS + \int_V Q \, dV$$

Substituting Fourier's law of isotropic heat conduction $\mathbf{q} = -k \nabla T$ and applying the divergence theorem gives:

$$\int_V \left[\rho c_p \frac{\partial T}{\partial t} - \nabla \cdot (k \nabla T) - Q\right] dV = 0$$

Since $V \subseteq \Omega$ is arbitrary and fields are assumed sufficiently smooth (in the weak sense for $H^1(\Omega)$):

$$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot \left(k(x, y) \nabla T\right) + Q(x, y, t)$$

**Term-by-term physical meaning and dimensional check:**

| Term | Expression | Physical Meaning | SI Units |
| :--- | :--- | :--- | :--- |
| Thermal inertia | $\rho c_p \frac{\partial T}{\partial t}$ | Rate of internal energy storage per unit volume | $\frac{\text{kg}}{\text{m}^3}\cdot\frac{\text{J}}{\text{kg}\cdot\text{K}}\cdot\frac{\text{K}}{\text{s}} = \frac{\text{W}}{\text{m}^3}$ |
| Conductive flux divergence | $\nabla \cdot (k \nabla T)$ | Net conductive heat inflow per unit volume | $\nabla \cdot \left(\frac{\text{W}}{\text{m}\cdot\text{K}}\cdot\frac{\text{K}}{\text{m}}\right) = \frac{\text{W}}{\text{m}^3}$ |
| Volumetric source | $Q(x, y, t)$ | Internal thermal energy generation per unit volume | $\frac{\text{W}}{\text{m}^3}$ |

### 1.2 Constant vs. Spatially Varying Conductivity

Expanding the divergence for spatially varying isotropic conductivity $k(x, y) > 0$:

$$\nabla \cdot (k \nabla T) = k(x, y) \nabla^2 T + \nabla k(x, y) \cdot \nabla T$$

When the blade section is modeled as a **homogeneous isotropic solid** with moderate temperature variation (such that $k(T)$ and $(\rho c_p)(T)$ variations are neglected in the Phase 1 MVP), $k$, $\rho$, and $c_p$ are constant ($\nabla k = \mathbf{0}$), and dividing by $\rho c_p > 0$ gives the constant-diffusivity heat equation:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{Q(x, y, t)}{\rho c_p}, \qquad \alpha = \frac{k}{\rho c_p}$$

where $\alpha$ ($\text{m}^2/\text{s}$) is thermal diffusivity. Both the general energy form (`energy_form_pde_residual`) and constant-property temperature-rate form (`dimensional_pde_residual`) are implemented in [`equations.py`](../backend/physics/equations.py).

---

## 2. Initial, Boundary, and Heat-Source Conditions

### 2.1 Outward Normal and Sign Convention

Let $\mathbf{n} = (n_x, n_y)$ denote the unit **outward** normal on $\partial\Omega$. On the rectangular cross-section:

- Left ($x = 0$): $\mathbf{n} = (-1, 0)$, $\frac{\partial T}{\partial n} = -\frac{\partial T}{\partial x}$.
- Right ($x = L_x$): $\mathbf{n} = (+1, 0)$, $\frac{\partial T}{\partial n} = +\frac{\partial T}{\partial x}$.
- Cooling-hole wall proxy ($y = 0$): $\mathbf{n} = (0, -1)$, $\frac{\partial T}{\partial n} = -\frac{\partial T}{\partial y}$.
- Outer blade surface ($y = L_y$): $\mathbf{n} = (0, +1)$, $\frac{\partial T}{\partial n} = +\frac{\partial T}{\partial y}$.

The conductive heat flux leaving the solid is $q_{\text{out}} = \mathbf{q}\cdot\mathbf{n} = -k \frac{\partial T}{\partial n}$ ($\text{W/m}^2$). Under Newton's law of cooling with convective coefficient $h \ge 0$ ($\text{W/(m}^2\cdot\text{K)}$) and ambient temperature $T_\infty$:

$$-k \frac{\partial T}{\partial n} = h (T - T_\infty)$$

Both sides have units $\text{W/m}^2$. When $T_{\text{gas}} > T$, the right-hand side is negative, so $\frac{\partial T}{\partial n} > 0$ (heat flows inward across $\partial\Omega$); when $T > T_{\text{cool}}$, the right-hand side is positive (heat leaves the solid into the coolant).

### 2.2 Condition Specification

1. **Initial condition ($t = 0$):**
   $$T(x, y, 0) = T_0 = 300.0\text{ K}, \qquad (x, y) \in \Omega$$
2. **Outer blade surface ($\Gamma_{\text{outer}}$, Robin convection):**
   $$-k \frac{\partial T}{\partial n} = h_g(s)\, h_{\text{scale}}\, \left(T - T_{\text{gas}}(t)\right)$$
   with smooth ramp over $\tau_{\text{ramp}} = 20.0\text{ s}$ from $T_0 = 300.0\text{ K}$ to $T_{\text{gas,peak}} = 1400.0\text{ K}$:
   $$T_{\text{gas}}(t) = T_0 + (T_{\text{gas,peak}} - T_0)\,\sin^2\!\left(\frac{\pi}{2}\min\!\left(\frac{t}{\tau_{\text{ramp}}}, 1.0\right)\right)$$
3. **Cooling-hole walls ($\Gamma_{\text{cool}}$, separate Robin convection):**
   $$-k \frac{\partial T}{\partial n} = h_c \left(T - T_{\text{cool}}\right)$$
4. **Side symmetry boundaries ($x = 0$ and $x = L_x$, adiabatic Neumann):**
   $$-k \frac{\partial T}{\partial n} = 0$$
5. **Internal heat generation $Q(x, y, t)$:**
   - Nominal operating condition: $Q = 0\text{ W/m}^3$.
   - Optional localized Gaussian anomaly source:
     $$Q(x, y, t) = Q_{\text{nom}} + Q_{\text{peak}}\left(1 - e^{-t/\tau_Q}\right)\exp\!\left(-\frac{(x - x_c)^2}{2\sigma_x^2} - \frac{(y - y_c)^2}{2\sigma_y^2}\right)$$

### 2.3 Compatibility and Well-Posedness

- **Initial-boundary compatibility:** At $t = 0$, $\nabla T_0 = \mathbf{0}$, $T_{\text{gas}}(0) = T_0 = 300\text{ K}$, $T_{\text{gas}}'(0) = 0$, and $T_{\text{cool}} = 300\text{ K}$. Hence $-k \frac{\partial T}{\partial n}\big|_{t=0} = 0$ on all four boundaries, matching $\nabla T_0 = \mathbf{0}$ everywhere including corners. (Discontinuous thermal-shock jumps are isolated as a separate hard test case.)
- **Sufficiency and well-posedness:** On a bounded Lipschitz domain $\Omega$ with $\rho c_p > 0$, $k > 0$, $h_g, h_{\text{scale}}, h_c \ge 0$, $T_0 \in L^2(\Omega)$, and smooth $T_{\text{gas}}(t)$ and $Q$, the coercive bilinear form $a(u, v) = \int_\Omega k \nabla u \cdot \nabla v\,d\Omega + \int_{\Gamma_{\text{Robin}}} h u v\,d\Gamma$ on $H^1(\Omega)$ guarantees existence and uniqueness of a weak solution $T \in L^2(0, t_{\max}; H^1(\Omega))$ with $\partial_t T \in L^2(0, t_{\max}; H^1(\Omega)^*)$ (and classical smoothness for $t > 0$ away from corner singularities).

---

## 3. Nondimensional Mathematical Formulation

### 3.1 Characteristic Scales and Dimensionless Variables

Fixed reference scales (kept constant when physical parameters vary across conditions or inverse estimation):

$$L = 0.01\text{ m}, \qquad \alpha_{\text{ref}} = \frac{20.0}{8200.0 \times 500.0} = 4.878048780487805 \times 10^{-6}\text{ m}^2/\text{s}$$

$$t_c = \frac{L^2}{\alpha_{\text{ref}}} = 20.5\text{ s}, \qquad T_{\text{ref}} = 300.0\text{ K}, \qquad \Delta T = T_{\text{gas,peak}} - T_0 = 1100.0\text{ K}$$

Dimensionless variables:

$$x^* = \frac{x}{L}, \qquad y^* = \frac{y}{L}, \qquad t^* = \frac{t}{t_c}, \qquad \theta(x^*, y^*, t^*) = \frac{T(x, y, t) - T_{\text{ref}}}{\Delta T}$$

### 3.2 Chain-Rule Derivation of Dimensionless PDE

$$\frac{\partial T}{\partial t} = \frac{\Delta T}{t_c}\frac{\partial \theta}{\partial t^*} = \frac{\alpha_{\text{ref}} \Delta T}{L^2}\frac{\partial \theta}{\partial t^*}, \qquad \frac{\partial T}{\partial x} = \frac{\Delta T}{L}\frac{\partial \theta}{\partial x^*}, \qquad \nabla^2 T = \frac{\Delta T}{L^2}\nabla^{*2}\theta$$

Substituting into $\frac{\partial T}{\partial t} = \alpha \nabla^2 T + \frac{Q}{\rho c_p}$ and dividing by $\frac{\Delta T}{t_c}$ yields:

$$\frac{\partial \theta}{\partial t^*} = \alpha^* \left(\frac{\partial^2 \theta}{\partial x^{*2}} + \frac{\partial^2 \theta}{\partial y^{*2}}\right) + Q^*, \qquad \alpha^* = \frac{\alpha}{\alpha_{\text{ref}}}, \qquad Q^* = \frac{Q\, t_c}{\rho c_p\, \Delta T}$$

### 3.3 Dimensionless Boundary Conditions and Dimensionless Groups

Using $\frac{\partial T}{\partial n} = \frac{\Delta T}{L}\frac{\partial \theta}{\partial n^*}$:

1. **Outer blade surface ($\Gamma_{\text{outer}}$):**
   $$-k \frac{\Delta T}{L}\frac{\partial \theta}{\partial n^*} = h_g(s)\, h_{\text{scale}}\, \Delta T \left(\theta - \theta_{\text{gas}}(t^*)\right) \iff \frac{\partial \theta}{\partial n^*} + \text{Bi}_g(s)\left(\theta - \theta_{\text{gas}}(t^*)\right) = 0$$
2. **Cooling-hole walls ($\Gamma_{\text{cool}}$):**
   $$\frac{\partial \theta}{\partial n^*} + \text{Bi}_c\left(\theta - \theta_{\text{cool}}\right) = 0$$
3. **Initial condition:** $\theta(x^*, y^*, 0) = \theta_0 = \frac{T_0 - T_{\text{ref}}}{\Delta T} = 0$.

**Dimensionless groups:**
- **Fourier number:** $\text{Fo}(t) = \frac{\alpha t}{L^2} = \alpha^* t^*$ (dimensionless thermal diffusion time; at $t = 20\text{ s}$ on default benchmark, $\text{Fo} \approx 0.9756$).
- **Gas-side Biot number:** $\text{Bi}_g(s) = \frac{h_g(s)\, h_{\text{scale}}\, L}{k}$ (default $= 0.50$).
- **Cooling-side Biot number:** $\text{Bi}_c = \frac{h_c\, L}{k}$ (default $= 0.25$).
- **Exact residual equivalence:** $r_{\text{PDE,dim}} = \frac{\Delta T}{t_c}\, r_{\text{PDE}}^*$ and $r_{\text{Robin,dim}} = -\frac{k\,\Delta T}{L}\, r_{\text{Robin}}^*$.

Full parameter specifications live in [`parameter_specification.md`](parameter_specification.md).

---

## 4. PINN Mathematical Formulation (Scheduled Milestones M5–M10)

### 4.1 Network Mapping and Nondimensionalization Rationale

Let $c \in \mathbb{R}^{d_c}$ denote optional operating-condition inputs (e.g., $k, Q_{\text{peak}}, T_{\text{gas,peak}}, h_{\text{scale}}, T_0$; omitted for single-condition forward PINNs). A neural network $\mathcal{N}_w$ operates strictly on scaled inputs and outputs:

$$\hat{\theta}_w(x^*, y^*, t^*, c^*) = \mathcal{N}_w(x^*, y^*, t^*, c^*), \qquad \hat{T}_w(x, y, t, c) = T_{\text{ref}} + \Delta T \, \hat{\theta}_w\!\left(\frac{x}{L}, \frac{y}{L}, \frac{t}{t_c}, c^*\right)$$

**Why nondimensionalization is essential for PINN training:**
1. Raw SI coordinates span three orders of magnitude ($x \sim 10^{-2}\text{ m}$, $t \sim 20\text{ s}$, $T \sim 300\text{--}1400\text{ K}$), causing poorly scaled first-layer gradients and `tanh` saturation.
2. Dividing out the Kelvin offset $T_{\text{ref}} = 300\text{ K}$ keeps $\theta \in [0, 1]$, ensuring relative $L_2$ errors and MSE residuals reflect thermal changes rather than baseline Kelvin magnitude.
3. Scaling $t$ by $t_c = L^2 / \alpha_{\text{ref}}$ balances $\partial_{t^*}\theta$ and $\alpha^* \nabla^{*2}\theta$ to $O(1)$, preventing stiff gradient imbalances between temporal and spatial derivatives.

### 4.2 Automatic Differentiation Operators

Using PyTorch reverse-mode AD (`create_graph=True`), for predicted $\hat{\theta}_w(x^*, y^*, t^*)$:
- First derivatives $\frac{\partial \hat{\theta}_w}{\partial t^*}, \frac{\partial \hat{\theta}_w}{\partial x^*}, \frac{\partial \hat{\theta}_w}{\partial y^*}$ are evaluated in one vector-Jacobian pass (`torch.autograd.grad`).
- Second derivatives $\frac{\partial^2 \hat{\theta}_w}{\partial x^{*2}}, \frac{\partial^2 \hat{\theta}_w}{\partial y^{*2}}$ apply a second AD pass to the first spatial derivatives.
- Dimensional derivatives follow via the exact chain rule ($\frac{\partial \hat{T}_w}{\partial t} = \frac{\Delta T}{t_c}\frac{\partial \hat{\theta}_w}{\partial t^*}$, etc.).

### 4.3 Physics-Informed Loss Function

All residual terms are computed on dimensionless $\hat{\theta}_w$ so every loss term is $O(1)$:

1. **Data loss** on $N_d$ sensor measurements $\{(x_i, y_i, t_i, T_i^{\text{obs}})\}_{i=1}^{N_d}$:
   $$\mathcal{L}_{\text{data}}(w) = \frac{1}{N_d} \sum_{i=1}^{N_d} \left(\hat{\theta}_w(x_i^*, y_i^*, t_i^*, c^*) - \theta_i^{\text{obs}}\right)^2$$
2. **PDE residual loss** on $N_p$ interior collocation points:
   $$\mathcal{L}_{\text{phys}}(w) = \frac{1}{N_p} \sum_{j=1}^{N_p} \left(\frac{\partial \hat{\theta}_w}{\partial t^*} - \alpha^* \nabla^{*2} \hat{\theta}_w - Q^*\right)_{j}^{2}$$
3. **Boundary condition loss** across $\Gamma_{\text{outer}}$, $\Gamma_{\text{cool}}$, and adiabatic side walls ($N_b$ points):
   $$\mathcal{L}_{\text{bc}}(w) = \frac{1}{N_{\text{outer}}}\sum_{m} \left(\frac{\partial \hat{\theta}_w}{\partial n^*} + \text{Bi}_g(\hat{\theta}_w - \theta_{\text{gas}})\right)_m^2 + \frac{1}{N_{\text{cool}}}\sum_{m} \left(\frac{\partial \hat{\theta}_w}{\partial n^*} + \text{Bi}_c(\hat{\theta}_w - \theta_{\text{cool}})\right)_m^2 + \frac{1}{N_{\text{adiab}}}\sum_{m} \left(\frac{\partial \hat{\theta}_w}{\partial n^*}\right)_m^2$$
4. **Initial condition treatment ($t^* = 0$):** Either as an explicit soft penalty $\mathcal{L}_{\text{ic}}(w) = \frac{1}{N_0}\sum_{r} (\hat{\theta}_w(x_r^*, y_r^*, 0, c^*) - \theta_0)^2$ included in $\mathcal{L}_{\text{bc}}$ (or weighted separately with $\lambda_i$), or via hard-constraint ansatz $\hat{\theta}_w = \theta_0 + t^* \mathcal{N}_w$ (evaluated in M5/M6).

**Combined objective:**

$$\mathcal{L}(w) = \lambda_d \mathcal{L}_{\text{data}}(w) + \lambda_p \mathcal{L}_{\text{phys}}(w) + \lambda_b \mathcal{L}_{\text{bc}}(w)$$

*(with $\lambda_i \mathcal{L}_{\text{ic}}$ split out explicitly when IC is weighted independently of spatial boundaries).* No accuracy claims are made prior to controlled benchmarking in M5–M11.

---

## 5. Independent FEM Reference Solver Specification (Scheduled Days 4–5)

To generate independent reference fields on 2D turbine cross-sections with outer Robin surfaces and internal cooling-hole walls, the planned FEM solver uses $P_1$ (linear triangular) Galerkin finite elements with Backward Euler time integration.

### 5.1 Weak Formulation

Multiply $\rho c_p \frac{\partial T}{\partial t} - \nabla \cdot (k \nabla T) = Q$ by a test function $v \in V = H^1(\Omega)$ and integrate over $\Omega$:

$$\int_\Omega \rho c_p \frac{\partial T}{\partial t} v \, d\Omega - \int_\Omega \nabla \cdot (k \nabla T) v \, d\Omega = \int_\Omega Q v \, d\Omega$$

Applying Green's first identity:

$$\int_\Omega \rho c_p \frac{\partial T}{\partial t} v \, d\Omega + \int_\Omega k \nabla T \cdot \nabla v \, d\Omega - \int_{\partial\Omega} k \frac{\partial T}{\partial n} v \, d\Gamma = \int_\Omega Q v \, d\Omega$$

Substitute the Robin boundary conditions $-k \frac{\partial T}{\partial n} = h_g(s) h_{\text{scale}}(T - T_{\text{gas}}(t))$ on $\Gamma_{\text{outer}}$, $-k \frac{\partial T}{\partial n} = h_c(T - T_{\text{cool}})$ on $\Gamma_{\text{cool}}$, and $-k \frac{\partial T}{\partial n} = 0$ on $\Gamma_{\text{adiab}}$:

$$\int_\Omega \rho c_p \frac{\partial T}{\partial t} v \, d\Omega + \int_\Omega k \nabla T \cdot \nabla v \, d\Omega + \int_{\Gamma_{\text{outer}}} h_g(s) h_{\text{scale}} T v \, d\Gamma + \int_{\Gamma_{\text{cool}}} h_c T v \, d\Gamma = \int_\Omega Q v \, d\Omega + \int_{\Gamma_{\text{outer}}} h_g(s) h_{\text{scale}} T_{\text{gas}}(t) v \, d\Gamma + \int_{\Gamma_{\text{cool}}} h_c T_{\text{cool}} v \, d\Gamma$$

### 5.2 Semidiscrete Matrices and Source Vector

Expanding $T_h(x, y, t) = \sum_{j=1}^{N_{\text{nodes}}} T_j(t)\phi_j(x, y)$ in nodal $P_1$ basis functions $\{\phi_j\}$ gives the linear ODE system $M \dot{\mathbf{T}}(t) + (K + H)\mathbf{T}(t) = \mathbf{F}(t)$:

- **Mass matrix:** $M_{ij} = \int_\Omega \rho c_p \phi_i \phi_j \, d\Omega$
- **Conductivity (stiffness) matrix:** $K_{ij} = \int_\Omega k \nabla\phi_i \cdot \nabla\phi_j \, d\Omega$
- **Boundary convection matrix:** $H_{ij} = \int_{\Gamma_{\text{outer}}} h_g(s) h_{\text{scale}} \phi_i \phi_j \, d\Gamma + \int_{\Gamma_{\text{cool}}} h_c \phi_i \phi_j \, d\Gamma$
- **Source & boundary load vector:**
  $$F_i(t) = \int_\Omega Q(x, y, t) \phi_i \, d\Omega + \int_{\Gamma_{\text{outer}}} h_g(s) h_{\text{scale}} T_{\text{gas}}(t) \phi_i \, d\Gamma + \int_{\Gamma_{\text{cool}}} h_c T_{\text{cool}} \phi_i \, d\Gamma$$

### 5.3 Backward Euler Time Discretization and Initial Condition

Approximating $\dot{\mathbf{T}}(t^{n+1}) \approx \frac{\mathbf{T}^{n+1} - \mathbf{T}^n}{\Delta t}$ yields the unconditionally stable implicit linear system at each step $n = 0, \dots, N_t - 1$:

$$\left(M + \Delta t (K + H)\right) \mathbf{T}^{n+1} = M \mathbf{T}^n + \Delta t \, \mathbf{F}(t^{n+1})$$

- **System properties:** $M$, $K$, and $H$ are sparse symmetric positive semi-definite ($M + \Delta t(K+H)$ is symmetric positive definite), solved in `float64` via sparse factorization.
- **Initial condition:** Applied directly at $t = 0$ via nodal evaluation $T_j^0 = T_0(x_j, y_j)$ (or $L^2$ projection $M \mathbf{T}^0 = \int_\Omega T_0 \boldsymbol{\phi}\, d\Omega$, which coincides with $T_0$ for uniform initial temperature).
- **Note on Phase 1 rectangular vs. blade-section meshes:** Rectangular P1 Galerkin FEM with Backward Euler is implemented and verified against a 1D analytical Fourier-series Robin benchmark in [`fem_solver.md`](fem_solver.md) (`backend/numerical/`); cooling-hole blade geometries are scheduled for Days 6–7.

---

## 6. Related Documentation

- Assumptions and validity limits: [`physics_assumptions.md`](physics_assumptions.md)
- Complete parameter table & constraints: [`parameter_specification.md`](parameter_specification.md)
- Verification strategy & benchmarks: [`verification_plan.md`](verification_plan.md)
- Interface contracts (Persons 2–4): [`interfaces.md`](interfaces.md)

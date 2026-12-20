"""Day 9 reproducible experiment: 1D PINN validation + 2D Baseline NN vs PINN prototype."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402

from backend.data.generate_reference import load_reference_dataset  # noqa: E402
from backend.data.sensors import load_sensor_observations  # noqa: E402
from backend.models.baseline_nn import (  # noqa: E402
    BaselineMLPConfig,
    BaselineThermalMLP,
    encode_condition_vector,
    get_git_hash,
    resolve_device,
    set_global_seed,
)
from backend.models.losses import LossWeights  # noqa: E402
from backend.models.pinn import (  # noqa: E402
    PINN1DConfig,
    PINN2DConfig,
    ThermalPINN1D,
    ThermalPINN2D,
)
from backend.models.trainer import (  # noqa: E402
    train_1d_pinn,
    train_2d_pinn,
    train_baseline_mlp,
)
from backend.numerical.mesh_utils import BladeMeshData  # noqa: E402
from backend.numerical.verification import (  # noqa: E402
    analytical_1d_robin_slab,
    compute_error_metrics,
)
from backend.physics.nondim import Nondimensionalizer, biot_number  # noqa: E402
from backend.physics.types import (  # noqa: E402
    BoundaryConditionType,
    BoundarySpec,
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)


def _conditions_from_dict(d: dict[str, Any]) -> ThermalConditions:
    def _b(bd: dict[str, Any]) -> BoundarySpec:
        return BoundarySpec(
            bc_type=BoundaryConditionType(bd["bc_type"]),
            temperature_K=bd.get("temperature_K"),
            q_out_W_per_m2=bd.get("q_out_W_per_m2"),
            h_W_per_m2K=bd.get("h_W_per_m2K"),
            T_inf_K=bd.get("T_inf_K"),
            T_inf_peak_K=bd.get("T_inf_peak_K"),
            ramp_time_s=bd.get("ramp_time_s"),
            ramp_profile=bd.get("ramp_profile", "smooth_sin2"),
        )

    return ThermalConditions(
        case_name=str(d["case_name"]),
        is_thermal_shock=bool(d.get("is_thermal_shock", False)),
        initial_temperature_K=float(d["initial_temperature_K"]),
        peak_gas_temperature_K=float(d["peak_gas_temperature_K"]),
        gas_ramp_time_s=float(d["gas_ramp_time_s"]),
        h_scale=float(d["h_scale"]),
        nominal_heat_source_W_per_m3=float(d.get("nominal_heat_source_W_per_m3", 0.0)),
        domain=DomainSpec.from_dict(d["domain"]),
        top_outer=_b(d["top_outer"]),
        bottom_cooling=_b(d["bottom_cooling"]),
        left_wall=_b(d["left_wall"]),
        right_wall=_b(d["right_wall"]),
    )


def run_1d_experiment(
    cfg: dict[str, Any],
    fig_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Train and validate 1D PINN against analytical 1D Robin slab solution."""
    seed = int(cfg["seed"])
    set_global_seed(seed)

    mat = MaterialProperties()
    L = 0.01
    t_max = 20.0
    T0 = 300.0
    T_inf = 1400.0
    h = 1000.0
    scales = ReferenceScales(
        L_ref_m=L,
        T_ref_K=T0,
        delta_T_K=T_inf - T0,
        alpha_ref_m2_per_s=mat.alpha_m2_per_s,
    )
    nondim = Nondimensionalizer(scales)
    bi = biot_number(h, L, mat.k_W_per_mK)

    # Analytical reference grid
    x_grid = np.linspace(0.0, L, 51, dtype=np.float64)
    t_grid = np.linspace(0.0, t_max, 101, dtype=np.float64)
    T_exact = analytical_1d_robin_slab(
        x_grid,
        t_grid,
        Ly_m=L,
        alpha_m2_per_s=mat.alpha_m2_per_s,
        k_W_per_mK=mat.k_W_per_mK,
        h_W_per_m2K=h,
        T_init_K=T0,
        T_inf_K=T_inf,
    )  # shape (101, 51)

    p1d_cfg = cfg["pinn_1d"]
    model = ThermalPINN1D(
        PINN1DConfig(
            hidden_layers=int(p1d_cfg["hidden_layers"]),
            hidden_width=int(p1d_cfg["hidden_width"]),
            activation=str(p1d_cfg["activation"]),
            hard_ic=bool(p1d_cfg["hard_ic"]),
            theta_0=0.0,
            seed=seed,
        )
    )

    # Validation subset (interior points, no test leakage)
    TT, XX = np.meshgrid(t_grid, x_grid, indexing="ij")
    val_x = torch.tensor((XX[::5, ::5] / nondim.L).reshape(-1, 1), dtype=torch.float32)
    val_t = torch.tensor((TT[::5, ::5] / nondim.t_c).reshape(-1, 1), dtype=torch.float32)
    val_theta = torch.tensor(
        nondim.temp_to_dimless(T_exact[::5, ::5]).reshape(-1, 1), dtype=torch.float32
    )

    lw = p1d_cfg["loss_weights"]
    res = train_1d_pinn(
        model,
        L_star=L / nondim.L,
        t_max_star=t_max / nondim.t_c,
        biot_right=bi,
        theta_inf_right=float(nondim.temp_to_dimless(np.array([T_inf]))[0]),
        alpha_star=1.0,
        Q_star=0.0,
        theta_0=0.0,
        n_collocation=int(p1d_cfg["n_collocation"]),
        n_boundary=int(p1d_cfg["n_boundary"]),
        adam_epochs=int(p1d_cfg["adam_epochs"]),
        learning_rate=float(p1d_cfg["learning_rate"]),
        lbfgs_steps=int(p1d_cfg["lbfgs_steps"]),
        weights=LossWeights(**lw),
        x_val_star=val_x,
        t_val_star=val_t,
        theta_val=val_theta,
        scales=scales,
        checkpoint_path=ckpt_dir / "pinn_1d.pt",
        seed=seed,
        device=cfg["device"],
    )

    # Evaluate on full analytical grid
    dev = resolve_device(cfg["device"])
    model.eval()
    t0_inf = time.perf_counter()
    with torch.no_grad():
        xq = torch.tensor((XX / nondim.L).reshape(-1, 1), dtype=torch.float32, device=dev)
        tq = torch.tensor((TT / nondim.t_c).reshape(-1, 1), dtype=torch.float32, device=dev)
        theta_pred = model(xq, tq).cpu().numpy().reshape(T_exact.shape)
    inf_time = time.perf_counter() - t0_inf
    T_pred = nondim.temp_to_si(theta_pred)
    metrics = compute_error_metrics(T_pred, T_exact, T_offset_K=T0)

    # Plot 1: 1D PINN vs Analytical profiles
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for tidx in (10, 25, 50, 100):
        axes[0].plot(x_grid * 1e3, T_exact[tidx], "-", label=f"Exact t={t_grid[tidx]:.0f}s")
        axes[0].plot(x_grid * 1e3, T_pred[tidx], "--", label=f"PINN t={t_grid[tidx]:.0f}s")
    axes[0].set_xlabel("x [mm]")
    axes[0].set_ylabel("Temperature [K]")
    axes[0].set_title("1D Robin Slab: PINN vs Analytical")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3)

    im = axes[1].imshow(
        np.abs(T_pred - T_exact),
        aspect="auto",
        origin="lower",
        extent=[0.0, L * 1e3, 0.0, t_max],
        cmap="inferno",
    )
    axes[1].set_xlabel("x [mm]")
    axes[1].set_ylabel("t [s]")
    axes[1].set_title("Absolute Error |T_PINN - T_exact| [K]")
    fig.colorbar(im, ax=axes[1], label="Error [K]")
    fig.tight_layout()
    fig.savefig(fig_dir / "1d_pinn_vs_analytical.png", dpi=150)
    plt.close(fig)

    # Plot 2: 1D PINN Loss curves
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(res.history["total_loss"], label="Total")
    ax.semilogy(res.history["phys_loss"], label="PDE Residual")
    ax.semilogy(res.history["bc_loss"], label="Boundary Residual")
    ax.semilogy(res.history["val_loss"], "--", label="Validation MSE")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("1D PINN Training & Validation Losses")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "1d_pinn_loss_curves.png", dpi=150)
    plt.close(fig)

    return {
        "metrics": metrics.to_dict(),
        "train_time_s": res.train_time_s,
        "inference_time_s": inf_time,
        "final_total_loss": res.history["total_loss"][-1],
        "final_phys_loss": res.history["phys_loss"][-1],
        "final_bc_loss": res.history["bc_loss"][-1],
        "checkpoint": str(res.checkpoint_path),
    }


def run_2d_experiment(
    cfg: dict[str, Any],
    fig_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Train 2D Baseline MLP and 2D PINN prototype on nominal blade-fixture reference."""
    seed = int(cfg["seed"])
    set_global_seed(seed)

    ref_data = load_reference_dataset(cfg["reference_paths"]["nominal_reference"])
    sensor_data = load_sensor_observations(cfg["reference_paths"]["nominal_sensors"])
    splits = json.loads(Path(cfg["reference_paths"]["nominal_splits"]).read_text(encoding="utf-8"))

    material = MaterialProperties.from_dict(ref_data["material"])
    conditions = _conditions_from_dict(ref_data["conditions"])

    scales = ReferenceScales(
        L_ref_m=0.01,
        T_ref_K=conditions.initial_temperature_K,
        delta_T_K=conditions.peak_gas_temperature_K - conditions.initial_temperature_K,
        alpha_ref_m2_per_s=material.alpha_m2_per_s,
    )
    nondim = Nondimensionalizer(scales)

    mesh_data = BladeMeshData(
        nodes=ref_data["nodes"],
        triangles=ref_data["triangles"],
        boundary_edges=ref_data["boundary_edges"],
        boundary_tags=ref_data["boundary_tags"],
        tag_names=tuple(str(x) for x in ref_data["tag_names"]),
        is_synthetic_fixture=True,
    )

    # Disjoint temporal splits mapped onto sensor timestamps
    t_ref = ref_data["t_s"]
    T_ref = ref_data["temperature_K"]  # (201, 1838)
    train_times_set = set(t_ref[splits["indices"]["train_times"]].tolist())
    val_times_set = set(t_ref[splits["indices"]["val_time_interp"]].tolist())

    s_t = sensor_data["t_s"]
    s_train_mask = np.array([float(t) in train_times_set for t in s_t], dtype=bool)
    s_val_mask = np.array([float(t) in val_times_set for t in s_t], dtype=bool)

    def _flatten_sensors(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tt, xx = np.meshgrid(sensor_data["t_s"][mask], sensor_data["sensor_x_m"], indexing="ij")
        _, yy = np.meshgrid(sensor_data["t_s"][mask], sensor_data["sensor_y_m"], indexing="ij")
        vals = sensor_data["noisy_temperature_K"][mask]
        return xx.ravel(), yy.ravel(), tt.ravel(), vals.ravel()

    x_tr, y_tr, t_tr, T_tr = _flatten_sensors(s_train_mask)
    x_va, y_va, t_va, T_va = _flatten_sensors(s_val_mask)

    # Build tensors for Baseline MLP (6 inputs: x*, y*, t*, c*)
    def _to_baseline_tensors(
        xm: np.ndarray, ym: np.ndarray, tm: np.ndarray, TK: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys, ts = nondim.coords_to_dimless(xm, ym, tm)
        th = nondim.temp_to_dimless(TK)
        cvec = encode_condition_vector(
            conditions,
            len(xs),
            dtype=torch.float32,
            T_ref_K=nondim.T_ref,
            delta_T_K=nondim.delta_T,
            t_ref_s=conditions.domain.t_max_s,
        )
        feats = torch.cat(
            [
                torch.tensor(xs[:, None], dtype=torch.float32),
                torch.tensor(ys[:, None], dtype=torch.float32),
                torch.tensor(ts[:, None], dtype=torch.float32),
                cvec,
            ],
            dim=1,
        )
        targets = torch.tensor(th[:, None], dtype=torch.float32)
        return feats, targets

    b_x_tr, b_y_tr = _to_baseline_tensors(x_tr, y_tr, t_tr, T_tr)
    b_x_va, b_y_va = _to_baseline_tensors(x_va, y_va, t_va, T_va)

    b_cfg = cfg["baseline_2d"]
    baseline_cfg = BaselineMLPConfig(
        in_dim=int(b_cfg["in_dim"]),
        hidden_layers=int(b_cfg["hidden_layers"]),
        hidden_width=int(b_cfg["hidden_width"]),
        activation=str(b_cfg["activation"]),
        seed=seed,
        learning_rate=float(b_cfg["learning_rate"]),
        epochs=int(b_cfg["epochs"]),
        batch_size=int(b_cfg["batch_size"]),
        use_condition_inputs=bool(b_cfg["use_condition_inputs"]),
    )
    baseline_model = BaselineThermalMLP(baseline_cfg)
    baseline_res = train_baseline_mlp(
        baseline_model,
        b_x_tr,
        b_y_tr,
        b_x_va,
        b_y_va,
        config=baseline_cfg,
        scales=scales,
        checkpoint_path=ckpt_dir / "baseline_2d.pt",
        device=cfg["device"],
    )

    # 2D PINN (6x96 SiLU, hard IC, outer + cooling-hole Robin BCs)
    p2_cfg = cfg["pinn_2d"]
    pinn2d_cfg = PINN2DConfig(
        hidden_layers=int(p2_cfg["hidden_layers"]),
        hidden_width=int(p2_cfg["hidden_width"]),
        activation=str(p2_cfg["activation"]),
        use_condition_inputs=bool(p2_cfg["use_condition_inputs"]),
        hard_ic=bool(p2_cfg["hard_ic"]),
        theta_0=0.0,
        use_fourier_features=bool(p2_cfg["use_fourier_features"]),
        seed=seed,
    )
    pinn2d_model = ThermalPINN2D(pinn2d_cfg)
    pinn2d_res = train_2d_pinn(
        pinn2d_model,
        mesh_data,
        material,
        conditions,
        nondim,
        n_collocation=int(p2_cfg["n_collocation"]),
        n_boundary=int(p2_cfg["n_boundary"]),
        epochs=int(p2_cfg["epochs"]),
        learning_rate=float(p2_cfg["learning_rate"]),
        weights=LossWeights(**p2_cfg["loss_weights"]),
        x_data_m=x_tr,
        y_data_m=y_tr,
        t_data_s=t_tr,
        T_data_K=T_tr,
        x_val_m=x_va,
        y_val_m=y_va,
        t_val_s=t_va,
        T_val_K=T_va,
        checkpoint_path=ckpt_dir / "pinn_2d.pt",
        seed=seed,
        device=cfg["device"],
    )

    # Evaluate both models on held-out FEM reference splits
    dev = resolve_device(cfg["device"])
    nodes = ref_data["nodes"]
    val_idx = np.array(splits["indices"]["val_time_interp"], dtype=int)
    test_interp_idx = np.array(splits["indices"]["test_time_interp"], dtype=int)
    test_extrap_idx = np.array(splits["indices"]["test_time_extrap"], dtype=int)
    holdout_nodes = np.array(splits["indices"]["spatial_holdout_nodes"], dtype=int)

    def _eval_split(
        t_indices: np.ndarray,
        node_indices: np.ndarray | None = None,
    ) -> dict[str, dict[str, float]]:
        n_idx = np.arange(len(nodes)) if node_indices is None else node_indices
        tt, xx = np.meshgrid(t_ref[t_indices], nodes[n_idx, 0], indexing="ij")
        _, yy = np.meshgrid(t_ref[t_indices], nodes[n_idx, 1], indexing="ij")
        ref_slice = T_ref[np.ix_(t_indices, n_idx)]

        xs, ys, ts = nondim.coords_to_dimless(xx.ravel(), yy.ravel(), tt.ravel())
        cvec = encode_condition_vector(
            conditions,
            len(xs),
            dtype=torch.float32,
            device=dev,
            T_ref_K=nondim.T_ref,
            delta_T_K=nondim.delta_T,
            t_ref_s=conditions.domain.t_max_s,
        )
        xt = torch.tensor(xs[:, None], dtype=torch.float32, device=dev)
        yt = torch.tensor(ys[:, None], dtype=torch.float32, device=dev)
        t_t = torch.tensor(ts[:, None], dtype=torch.float32, device=dev)
        feats = torch.cat([xt, yt, t_t, cvec], dim=1)

        baseline_model.eval()
        pinn2d_model.eval()
        with torch.no_grad():
            b_pred = nondim.temp_to_si(baseline_model(feats).cpu().numpy()).reshape(ref_slice.shape)
            p_pred = nondim.temp_to_si(
                pinn2d_model(xt, yt, t_t, cond_vec=cvec).cpu().numpy()
            ).reshape(ref_slice.shape)

        return {
            "baseline_nn": compute_error_metrics(
                b_pred, ref_slice, T_offset_K=conditions.initial_temperature_K
            ).to_dict(),
            "pinn_2d": compute_error_metrics(
                p_pred, ref_slice, T_offset_K=conditions.initial_temperature_K
            ).to_dict(),
        }

    eval_results = {
        "val_interp": _eval_split(val_idx),
        "test_interp": _eval_split(test_interp_idx),
        "test_extrap": _eval_split(test_extrap_idx),
        "spatial_holdout": _eval_split(test_interp_idx, holdout_nodes),
    }

    # Plot 3: 2D training loss curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(baseline_res.history["train_loss"], label="Train MSE")
    axes[0].semilogy(baseline_res.history["val_loss"], "--", label="Val MSE")
    axes[0].set_title("2D Baseline MLP Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (dimless)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(pinn2d_res.history["total_loss"], label="Total")
    axes[1].semilogy(pinn2d_res.history["data_loss"], label="Data")
    axes[1].semilogy(pinn2d_res.history["phys_loss"], label="PDE")
    axes[1].semilogy(pinn2d_res.history["bc_loss"], label="Robin BC")
    axes[1].semilogy(pinn2d_res.history["val_loss"], "--", label="Val MSE")
    axes[1].set_title("2D PINN Prototype Losses")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "2d_training_loss_curves.png", dpi=150)
    plt.close(fig)

    # Plot 4: 2D field comparison at final time t = 20 s
    t_final = float(t_ref[-1])
    T_fem_final = T_ref[-1]
    xs, ys, ts = nondim.coords_to_dimless(nodes[:, 0], nodes[:, 1], np.full(len(nodes), t_final))
    cvec = encode_condition_vector(
        conditions,
        len(nodes),
        dtype=torch.float32,
        device=dev,
        T_ref_K=nondim.T_ref,
        delta_T_K=nondim.delta_T,
        t_ref_s=conditions.domain.t_max_s,
    )
    xt = torch.tensor(xs[:, None], dtype=torch.float32, device=dev)
    yt = torch.tensor(ys[:, None], dtype=torch.float32, device=dev)
    t_t = torch.tensor(ts[:, None], dtype=torch.float32, device=dev)
    with torch.no_grad():
        T_base_final = nondim.temp_to_si(
            baseline_model(torch.cat([xt, yt, t_t, cvec], dim=1)).cpu().numpy().ravel()
        )
        T_pinn_final = nondim.temp_to_si(
            pinn2d_model(xt, yt, t_t, cond_vec=cvec).cpu().numpy().ravel()
        )

    triang = mtri.Triangulation(nodes[:, 0] * 1e3, nodes[:, 1] * 1e3, ref_data["triangles"])
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.5))
    panels = [
        (axes[0, 0], T_fem_final, "FEM Reference (t=20s)", "coolwarm"),
        (axes[0, 1], T_base_final, "Baseline MLP (t=20s)", "coolwarm"),
        (axes[0, 2], T_pinn_final, "2D PINN Prototype (t=20s)", "coolwarm"),
        (axes[1, 0], np.zeros_like(T_fem_final), "Reference Zero Error", "inferno"),
        (axes[1, 1], np.abs(T_base_final - T_fem_final), "|Baseline - FEM| [K]", "inferno"),
        (axes[1, 2], np.abs(T_pinn_final - T_fem_final), "|2D PINN - FEM| [K]", "inferno"),
    ]
    for ax, vals, title, cmap in panels:
        tc = ax.tripcolor(triang, vals, shading="gouraud", cmap=cmap)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_aspect("equal")
        fig.colorbar(tc, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "2d_fem_vs_baseline_vs_pinn.png", dpi=150)
    plt.close(fig)

    return {
        "n_train_sensor_points": int(len(x_tr)),
        "n_val_sensor_points": int(len(x_va)),
        "baseline_params": baseline_model.count_parameters(),
        "pinn_2d_params": pinn2d_model.count_parameters(),
        "baseline_train_time_s": baseline_res.train_time_s,
        "pinn_2d_train_time_s": pinn2d_res.train_time_s,
        "baseline_checkpoint": str(baseline_res.checkpoint_path),
        "pinn_2d_checkpoint": str(pinn2d_res.checkpoint_path),
        "splits": eval_results,
    }


def main() -> None:
    """Run Day 9 experiments and write JSON metrics + figures."""
    cfg_path = Path("experiments/configurations/day9_models.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    fig_dir = Path("experiments/figures/day9_models")
    ckpt_dir = Path("experiments/checkpoints/day9")
    res_path = Path("experiments/results/day9_models_validation.json")
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_path.parent.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(cfg["device"])
    res_1d = run_1d_experiment(cfg, fig_dir, ckpt_dir)
    res_2d = run_2d_experiment(cfg, fig_dir, ckpt_dir)

    summary = {
        "device": str(dev),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "git_hash": get_git_hash(),
        "seed": int(cfg["seed"]),
        "geometry_note": (
            "2D uses synthetic_holed blade fixture (reference_blade_fixture_nominal_v1.npz); "
            "Person 3 blade_v1.npz not yet merged."
        ),
        "experiment_1d_pinn": res_1d,
        "experiment_2d_models": res_2d,
    }
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

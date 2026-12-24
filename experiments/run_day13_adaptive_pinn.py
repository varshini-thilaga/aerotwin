"""Day 13 fair experiment: Uniform PINN vs Adaptive PINN (Sobol+RAR, GradNorm, Curriculum)."""

from __future__ import annotations

import json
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
    encode_condition_vector,
    get_git_hash,
    resolve_device,
    set_global_seed,
)
from backend.models.losses import GradNormBalancer, LossWeights  # noqa: E402
from backend.models.pinn import PINN2DConfig, ThermalPINN2D, extract_boundary_geometry  # noqa: E402
from backend.models.sampling import ResidualAdaptiveSampler, UniformSampler  # noqa: E402
from backend.models.trainer import TimeCurriculumStage, train_2d_pinn_adaptive  # noqa: E402
from backend.numerical.mesh_utils import BladeMeshData  # noqa: E402
from backend.numerical.verification import compute_error_metrics  # noqa: E402
from backend.physics.equations import HeatTransferEquations  # noqa: E402
from backend.physics.nondim import Nondimensionalizer  # noqa: E402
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


def _evaluate_model_on_splits(
    model: ThermalPINN2D,
    ref_data: dict[str, Any],
    splits: dict[str, Any],
    mesh_data: BladeMeshData,
    material: MaterialProperties,
    conditions: ThermalConditions,
    nondim: Nondimensionalizer,
    dev: torch.device,
) -> dict[str, Any]:
    t_ref = ref_data["t_s"]
    T_ref = ref_data["temperature_K"]
    nodes = ref_data["nodes"]
    model.eval()

    def _eval_slice(t_idx: np.ndarray, n_idx: np.ndarray | None = None) -> dict[str, float]:
        sel_n = np.arange(len(nodes)) if n_idx is None else n_idx
        tt, xx = np.meshgrid(t_ref[t_idx], nodes[sel_n, 0], indexing="ij")
        _, yy = np.meshgrid(t_ref[t_idx], nodes[sel_n, 1], indexing="ij")
        ref_slice = T_ref[np.ix_(t_idx, sel_n)]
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
        with torch.no_grad():
            pred_K = nondim.temp_to_si(
                model(
                    torch.tensor(xs[:, None], dtype=torch.float32, device=dev),
                    torch.tensor(ys[:, None], dtype=torch.float32, device=dev),
                    torch.tensor(ts[:, None], dtype=torch.float32, device=dev),
                    cond_vec=cvec,
                )
                .cpu()
                .numpy()
            ).reshape(ref_slice.shape)
        return compute_error_metrics(
            pred_K, ref_slice, T_offset_K=conditions.initial_temperature_K
        ).to_dict()

    # Evaluate PDE & Robin boundary residuals on a deterministic probe grid
    rng = np.random.default_rng(999)
    probe_idx = rng.choice(len(nodes), size=256, replace=False)
    xs_p, ys_p, ts_p = nondim.coords_to_dimless(
        nodes[probe_idx, 0], nodes[probe_idx, 1], rng.uniform(0.5, 20.0, size=256)
    )
    xp = torch.tensor(xs_p[:, None], dtype=torch.float32, device=dev, requires_grad=True)
    yp = torch.tensor(ys_p[:, None], dtype=torch.float32, device=dev, requires_grad=True)
    tp = torch.tensor(ts_p[:, None], dtype=torch.float32, device=dev, requires_grad=True)
    c_p = encode_condition_vector(
        conditions,
        256,
        dtype=torch.float32,
        device=dev,
        T_ref_K=nondim.T_ref,
        delta_T_K=nondim.delta_T,
        t_ref_s=conditions.domain.t_max_s,
    )
    th_p = model(xp, yp, tp, cond_vec=c_p)
    r_pde = (
        HeatTransferEquations.dimensionless_pde_residual(
            th_p, xp, yp, tp, material, conditions, nondim
        )
        .detach()
        .cpu()
        .numpy()
    )

    bgeom = extract_boundary_geometry(mesh_data)
    out_idx = np.where(bgeom.outer_mask)[0][:64]
    xs_o, ys_o, ts_o = nondim.coords_to_dimless(
        bgeom.midpoints_m[out_idx, 0], bgeom.midpoints_m[out_idx, 1], np.full(len(out_idx), 10.0)
    )
    xo = torch.tensor(xs_o[:, None], dtype=torch.float32, device=dev, requires_grad=True)
    yo = torch.tensor(ys_o[:, None], dtype=torch.float32, device=dev, requires_grad=True)
    to = torch.tensor(ts_o[:, None], dtype=torch.float32, device=dev, requires_grad=True)
    nxo = torch.tensor(bgeom.outward_normals[out_idx, 0:1], dtype=torch.float32, device=dev)
    nyo = torch.tensor(bgeom.outward_normals[out_idx, 1:2], dtype=torch.float32, device=dev)
    co = encode_condition_vector(
        conditions,
        len(out_idx),
        dtype=torch.float32,
        device=dev,
        T_ref_K=nondim.T_ref,
        delta_T_K=nondim.delta_T,
        t_ref_s=conditions.domain.t_max_s,
    )
    r_bc = (
        HeatTransferEquations.dimensionless_outer_robin_residual(
            model(xo, yo, to, cond_vec=co), xo, yo, to, nxo, nyo, material, conditions, nondim
        )
        .detach()
        .cpu()
        .numpy()
    )

    idx = splits["indices"]
    return {
        "val_interp": _eval_slice(np.array(idx["val_time_interp"], dtype=int)),
        "test_interp": _eval_slice(np.array(idx["test_time_interp"], dtype=int)),
        "test_extrap": _eval_slice(np.array(idx["test_time_extrap"], dtype=int)),
        "spatial_holdout": _eval_slice(
            np.array(idx["test_time_interp"], dtype=int),
            np.array(idx["spatial_holdout_nodes"], dtype=int),
        ),
        "pde_residual_rms_scaled": float(np.sqrt(np.mean(r_pde**2))),
        "pde_residual_max_scaled": float(np.max(np.abs(r_pde))),
        "outer_robin_rms_scaled": float(np.sqrt(np.mean(r_bc**2))),
    }


def main() -> None:
    """Run fair Uniform vs Adaptive PINN comparison and save metrics + figures."""
    cfg = yaml.safe_load(
        Path("experiments/configurations/day13_adaptive.yaml").read_text(encoding="utf-8")
    )
    seed = int(cfg["seed"])
    dev = resolve_device(cfg["device"])

    fig_dir = Path("experiments/figures/day13_adaptive")
    ckpt_dir = Path("experiments/checkpoints/day13")
    res_path = Path("experiments/results/day13_adaptive_comparison.json")
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_path.parent.mkdir(parents=True, exist_ok=True)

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

    # Training and validation sensor slices (strictly t <= 15s, no test leakage)
    t_ref = ref_data["t_s"]
    train_set = set(t_ref[splits["indices"]["train_times"]].tolist())
    val_set = set(t_ref[splits["indices"]["val_time_interp"]].tolist())
    s_t = sensor_data["t_s"]
    tr_mask = np.array([float(t) in train_set for t in s_t], dtype=bool)
    va_mask = np.array([float(t) in val_set for t in s_t], dtype=bool)

    def _flat(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        tt, xx = np.meshgrid(sensor_data["t_s"][mask], sensor_data["sensor_x_m"], indexing="ij")
        _, yy = np.meshgrid(sensor_data["t_s"][mask], sensor_data["sensor_y_m"], indexing="ij")
        vals = sensor_data["noisy_temperature_K"][mask]
        return xx.ravel(), yy.ravel(), tt.ravel(), vals.ravel()

    x_tr, y_tr, t_tr, T_tr = _flat(tr_mask)
    x_va, y_va, t_va, T_va = _flat(va_mask)

    m_cfg = cfg["model"]
    b_cfg = cfg["budget"]
    a_cfg = cfg["adaptive"]
    pinn_cfg = PINN2DConfig(
        hidden_layers=int(m_cfg["hidden_layers"]),
        hidden_width=int(m_cfg["hidden_width"]),
        activation=str(m_cfg["activation"]),
        use_condition_inputs=bool(m_cfg["use_condition_inputs"]),
        hard_ic=bool(m_cfg["hard_ic"]),
        theta_0=0.0,
        seed=seed,
    )

    # Experiment A: Standard Uniform PINN (fixed weights, full time domain)
    set_global_seed(seed)
    model_unif = ThermalPINN2D(pinn_cfg)
    unif_sampler = UniformSampler(
        mesh_data,
        n_interior=int(b_cfg["n_interior"]),
        n_boundary_outer=int(b_cfg["n_boundary_outer"]),
        n_boundary_cooling=int(b_cfg["n_boundary_cooling"]),
        seed=seed,
    )
    res_unif = train_2d_pinn_adaptive(
        model_unif,
        unif_sampler,
        material,
        conditions,
        nondim,
        total_epochs=int(b_cfg["total_epochs"]),
        resample_interval=int(a_cfg["resample_interval"]),
        learning_rate=float(b_cfg["learning_rate"]),
        fixed_weights=LossWeights(lambda_data=1.0, lambda_phys=1.0, lambda_bc=1.0, lambda_ic=0.0),
        x_data_m=x_tr,
        y_data_m=y_tr,
        t_data_s=t_tr,
        T_data_K=T_tr,
        x_val_m=x_va,
        y_val_m=y_va,
        t_val_s=t_va,
        T_val_K=T_va,
        checkpoint_path=ckpt_dir / "pinn_uniform.pt",
        seed=seed,
        device=dev,
    )

    # Experiment B: Adaptive PINN (Sobol + RAR, GradNorm, 3-stage Time Curriculum)
    set_global_seed(seed)
    model_adap = ThermalPINN2D(pinn_cfg)
    adap_sampler = ResidualAdaptiveSampler(
        mesh_data,
        n_interior=int(b_cfg["n_interior"]),
        n_boundary_outer=int(b_cfg["n_boundary_outer"]),
        n_boundary_cooling=int(b_cfg["n_boundary_cooling"]),
        pool_multiplier=int(a_cfg["pool_multiplier"]),
        top_fraction=float(a_cfg["top_fraction"]),
        seed=seed,
    )
    balancer = GradNormBalancer(ema_decay=float(a_cfg["gradnorm_ema_decay"]))
    curriculum = tuple(
        TimeCurriculumStage(t_max_fraction=float(s["t_max_fraction"]), epochs=int(s["epochs"]))
        for s in a_cfg["curriculum"]
    )
    res_adap = train_2d_pinn_adaptive(
        model_adap,
        adap_sampler,
        material,
        conditions,
        nondim,
        curriculum=curriculum,
        resample_interval=int(a_cfg["resample_interval"]),
        learning_rate=float(b_cfg["learning_rate"]),
        gradnorm_balancer=balancer,
        gradnorm_interval=int(a_cfg["gradnorm_interval"]),
        x_data_m=x_tr,
        y_data_m=y_tr,
        t_data_s=t_tr,
        T_data_K=T_tr,
        x_val_m=x_va,
        y_val_m=y_va,
        t_val_s=t_va,
        T_val_K=T_va,
        checkpoint_path=ckpt_dir / "pinn_adaptive.pt",
        seed=seed,
        device=dev,
    )

    eval_unif = _evaluate_model_on_splits(
        model_unif, ref_data, splits, mesh_data, material, conditions, nondim, dev
    )
    eval_adap = _evaluate_model_on_splits(
        model_adap, ref_data, splits, mesh_data, material, conditions, nondim, dev
    )

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(res_unif.history["phys_loss"], label="Uniform PDE")
    axes[0].semilogy(res_adap.history["phys_loss"], label="Adaptive PDE")
    axes[0].semilogy(res_unif.history["bc_loss"], "--", label="Uniform BC")
    axes[0].semilogy(res_adap.history["bc_loss"], "--", label="Adaptive BC")
    axes[0].set_title("PDE & Robin BC Residuals")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(res_unif.history["val_loss"], label="Uniform Val MSE")
    axes[1].semilogy(res_adap.history["val_loss"], label="Adaptive Val MSE")
    axes[1].set_title("Validation MSE Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val MSE (dimless)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "uniform_vs_adaptive_losses.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(res_adap.history["w_data"], label="w_data")
    ax.plot(res_adap.history["w_phys"], label="w_phys")
    ax.plot(res_adap.history["w_bc"], label="w_bc")
    ax.set_title("GradNorm Adaptive Loss Weights")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized Weight")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "gradnorm_weights_evolution.png", dpi=150)
    plt.close(fig)

    # Collocation point distribution plot
    assert adap_sampler._active_x is not None and adap_sampler._active_y is not None
    n_top = int(round(float(a_cfg["top_fraction"]) * int(b_cfg["n_interior"])))
    triang = mtri.Triangulation(
        ref_data["nodes"][:, 0] * 1e3, ref_data["nodes"][:, 1] * 1e3, ref_data["triangles"]
    )
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.triplot(triang, color="lightgray", linewidth=0.4)
    ax.scatter(
        adap_sampler._active_x[n_top:] * 1e3,
        adap_sampler._active_y[n_top:] * 1e3,
        s=8,
        alpha=0.5,
        label="Uniform Mix",
    )
    ax.scatter(
        adap_sampler._active_x[:n_top] * 1e3,
        adap_sampler._active_y[:n_top] * 1e3,
        s=10,
        alpha=0.75,
        color="crimson",
        label="Top Residual",
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("Final Residual-Adaptive Collocation Points")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "adaptive_collocation_points.png", dpi=150)
    plt.close(fig)

    summary = {
        "device": str(dev),
        "seed": seed,
        "git_hash": get_git_hash(),
        "budget": b_cfg,
        "uniform_pinn": {
            "train_time_s": res_unif.train_time_s,
            "best_val_loss": res_unif.best_val_loss,
            "eval": eval_unif,
        },
        "adaptive_pinn": {
            "train_time_s": res_adap.train_time_s,
            "best_val_loss": res_adap.best_val_loss,
            "final_weights": {
                "data": res_adap.history["w_data"][-1],
                "phys": res_adap.history["w_phys"][-1],
                "bc": res_adap.history["w_bc"][-1],
            },
            "eval": eval_adap,
        },
    }
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

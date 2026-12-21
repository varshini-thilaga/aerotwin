"""Day 10 comparison: 1D Baseline NN vs 1D PINN + AeroTwinModel 2D checkpoint verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from backend.data.generate_reference import load_reference_dataset  # noqa: E402
from backend.models.baseline_nn import (  # noqa: E402
    BaselineMLPConfig,
    BaselineThermalMLP,
    resolve_device,
    set_global_seed,
)
from backend.models.interface import AeroTwinModel  # noqa: E402
from backend.models.losses import LossWeights  # noqa: E402
from backend.models.pinn import PINN1DConfig, ThermalPINN1D  # noqa: E402
from backend.models.trainer import train_1d_pinn, train_baseline_mlp  # noqa: E402
from backend.numerical.verification import (  # noqa: E402
    analytical_1d_robin_slab,
    compute_error_metrics,
)
from backend.physics.nondim import Nondimensionalizer, biot_number  # noqa: E402
from backend.physics.types import (  # noqa: E402
    DomainSpec,
    MaterialProperties,
    ReferenceScales,
    ThermalConditions,
)


def run_1d_baseline_vs_pinn(fig_dir: Path, ckpt_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Compare 1D Baseline MLP (sparse noisy sensors, t<=15s) vs 1D PINN (4x64 tanh)."""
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
    )
    TT, XX = np.meshgrid(t_grid, x_grid, indexing="ij")

    # Sparse noisy 1D sensors in t <= 15s (6 sensors x 16 timestamps = 96 obs, std=2 K)
    rng = np.random.default_rng(seed)
    s_t_idx = np.linspace(0, 75, 16, dtype=int)
    s_x_idx = np.linspace(5, 45, 6, dtype=int)
    st_grid, sx_grid = np.meshgrid(t_grid[s_t_idx], x_grid[s_x_idx], indexing="ij")
    T_clean = T_exact[np.ix_(s_t_idx, s_x_idx)]
    T_noisy = T_clean + rng.normal(0.0, 2.0, size=T_clean.shape)

    xs_tr = torch.tensor((sx_grid / nondim.L).reshape(-1, 1), dtype=torch.float32)
    ts_tr = torch.tensor((st_grid / nondim.t_c).reshape(-1, 1), dtype=torch.float32)
    th_tr = torch.tensor(nondim.temp_to_dimless(T_noisy).reshape(-1, 1), dtype=torch.float32)

    # Validation subset in t <= 15s
    val_x = torch.tensor((XX[:76:10, ::10] / nondim.L).reshape(-1, 1), dtype=torch.float32)
    val_t = torch.tensor((TT[:76:10, ::10] / nondim.t_c).reshape(-1, 1), dtype=torch.float32)
    val_th = torch.tensor(
        nondim.temp_to_dimless(T_exact[:76:10, ::10]).reshape(-1, 1), dtype=torch.float32
    )

    # 1D Baseline MLP (4x64 tanh, matching 1D PINN capacity)
    base_cfg = BaselineMLPConfig(
        in_dim=2,
        hidden_layers=4,
        hidden_width=64,
        activation="tanh",
        seed=seed,
        learning_rate=1e-3,
        epochs=600,
        batch_size=32,
    )
    base_model = BaselineThermalMLP(base_cfg)
    base_res = train_baseline_mlp(
        base_model,
        torch.cat([xs_tr, ts_tr], dim=1),
        th_tr,
        torch.cat([val_x, val_t], dim=1),
        val_th,
        config=base_cfg,
        scales=scales,
        checkpoint_path=ckpt_dir / "baseline_1d.pt",
    )

    # 1D PINN (4x64 tanh, hard IC, pure physics + Robin BC)
    pinn_model = ThermalPINN1D(
        PINN1DConfig(hidden_layers=4, hidden_width=64, activation="tanh", hard_ic=True, seed=seed)
    )
    pinn_res = train_1d_pinn(
        pinn_model,
        L_star=L / nondim.L,
        t_max_star=t_max / nondim.t_c,
        biot_right=bi,
        theta_inf_right=float(nondim.temp_to_dimless(np.array([T_inf]))[0]),
        alpha_star=1.0,
        Q_star=0.0,
        theta_0=0.0,
        n_collocation=1024,
        n_boundary=128,
        adam_epochs=800,
        learning_rate=1e-3,
        lbfgs_steps=100,
        weights=LossWeights(lambda_data=0.0, lambda_phys=1.0, lambda_bc=1.0, lambda_ic=0.0),
        x_val_star=val_x,
        t_val_star=val_t,
        theta_val=val_th,
        scales=scales,
        checkpoint_path=ckpt_dir / "pinn_1d.pt",
        seed=seed,
    )

    dev = resolve_device("auto")
    xq = torch.tensor((XX / nondim.L).reshape(-1, 1), dtype=torch.float32, device=dev)
    tq = torch.tensor((TT / nondim.t_c).reshape(-1, 1), dtype=torch.float32, device=dev)
    base_model.eval()
    pinn_model.eval()
    with torch.no_grad():
        t0_b = time.perf_counter()
        T_base = nondim.temp_to_si(
            base_model(torch.cat([xq, tq], dim=1)).cpu().numpy().reshape(T_exact.shape)
        )
        inf_b = time.perf_counter() - t0_b

        t0_p = time.perf_counter()
        T_pinn = nondim.temp_to_si(pinn_model(xq, tq).cpu().numpy().reshape(T_exact.shape))
        inf_p = time.perf_counter() - t0_p

    # Metrics on full domain and extrapolation regime (t > 15s)
    m_base_full = compute_error_metrics(T_base, T_exact, T_offset_K=T0)
    m_pinn_full = compute_error_metrics(T_pinn, T_exact, T_offset_K=T0)
    m_base_extrap = compute_error_metrics(T_base[76:], T_exact[76:], T_offset_K=T0)
    m_pinn_extrap = compute_error_metrics(T_pinn[76:], T_exact[76:], T_offset_K=T0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for tidx in (25, 75, 100):
        axes[0].plot(x_grid * 1e3, T_exact[tidx], "-", label=f"Exact t={t_grid[tidx]:.0f}s")
        axes[0].plot(x_grid * 1e3, T_base[tidx], ":", label=f"Base t={t_grid[tidx]:.0f}s")
        axes[0].plot(x_grid * 1e3, T_pinn[tidx], "--", label=f"PINN t={t_grid[tidx]:.0f}s")
    axes[0].set_xlabel("x [mm]")
    axes[0].set_ylabel("Temperature [K]")
    axes[0].set_title("1D Slab: Analytical vs Baseline NN vs PINN")
    axes[0].legend(fontsize=6.5, ncol=3)
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(base_res.history["val_loss"], label="1D Baseline Val MSE")
    axes[1].semilogy(pinn_res.history["val_loss"], label="1D PINN Val MSE")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Validation MSE (dimless)")
    axes[1].set_title("1D Validation Loss Comparison")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "1d_baseline_vs_pinn.png", dpi=150)
    plt.close(fig)

    return {
        "baseline_1d": {
            "full_domain": m_base_full.to_dict(),
            "extrap_t_gt_15s": m_base_extrap.to_dict(),
            "train_time_s": base_res.train_time_s,
            "inference_time_s": inf_b,
        },
        "pinn_1d": {
            "full_domain": m_pinn_full.to_dict(),
            "extrap_t_gt_15s": m_pinn_extrap.to_dict(),
            "train_time_s": pinn_res.train_time_s,
            "inference_time_s": inf_p,
        },
    }


def verify_aerotwin_model_2d() -> dict[str, Any]:
    """Verify AeroTwinModel.from_checkpoint on Day 9 2D checkpoints."""
    ref = load_reference_dataset("reference/reference_blade_fixture_nominal_v1.npz")
    nodes = ref["nodes"]
    t_s = np.full(len(nodes), float(ref["t_s"][-1]), dtype=np.float64)
    mat = MaterialProperties.from_dict(ref["material"])
    cond_raw = ref["conditions"]
    cond = ThermalConditions(
        initial_temperature_K=float(cond_raw["initial_temperature_K"]),
        peak_gas_temperature_K=float(cond_raw["peak_gas_temperature_K"]),
        gas_ramp_time_s=float(cond_raw["gas_ramp_time_s"]),
        h_scale=float(cond_raw["h_scale"]),
        domain=DomainSpec.from_dict(cond_raw["domain"]),
    )

    pinn_wrapper = AeroTwinModel.from_checkpoint("experiments/checkpoints/day9/pinn_2d.pt")
    base_wrapper = AeroTwinModel.from_checkpoint("experiments/checkpoints/day9/baseline_2d.pt")

    pred_pinn = pinn_wrapper.predict(
        nodes[:, 0], nodes[:, 1], t_s, cond, mat, return_gradients=True, allow_out_of_domain=True
    )
    pred_base = base_wrapper.predict(
        nodes[:, 0], nodes[:, 1], t_s, cond, mat, return_gradients=False, allow_out_of_domain=True
    )
    pde_res = pinn_wrapper.compute_pde_residual(
        nodes[:50, 0], nodes[:50, 1], t_s[:50], cond, mat, allow_out_of_domain=True
    )

    return {
        "pinn_2d_final_mae_K": float(
            np.mean(np.abs(pred_pinn.temperature_K - ref["temperature_K"][-1]))
        ),
        "baseline_2d_final_mae_K": float(
            np.mean(np.abs(pred_base.temperature_K - ref["temperature_K"][-1]))
        ),
        "pinn_2d_pde_l2_scaled": pde_res.l2_norm_scaled,
        "pinn_2d_metadata_is_dummy": pred_pinn.metadata.is_dummy,
    }


def main() -> None:
    """Run Day 10 1D comparison and AeroTwinModel verification."""
    fig_dir = Path("experiments/figures/day10_comparison")
    ckpt_dir = Path("experiments/checkpoints/day10")
    res_path = Path("experiments/results/day10_comparison.json")
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_path.parent.mkdir(parents=True, exist_ok=True)

    res_1d = run_1d_baseline_vs_pinn(fig_dir, ckpt_dir, seed=42)
    res_2d_iface = verify_aerotwin_model_2d()
    out = {"day10_1d_comparison": res_1d, "day10_2d_aerotwin_interface": res_2d_iface}
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

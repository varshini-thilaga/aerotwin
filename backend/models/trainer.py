"""Reproducible training loops for Baseline MLP, 1D PINN, and 2D Turbine-Blade PINN."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, TensorDataset

from backend.inference.errors import ValidationError
from backend.models.baseline_nn import (
    BaselineMLPConfig,
    BaselineThermalMLP,
    encode_condition_vector,
    resolve_device,
    set_global_seed,
)
from backend.models.losses import LossWeights, compute_1d_pinn_loss, compute_2d_pinn_loss
from backend.models.pinn import (
    ThermalPINN1D,
    ThermalPINN2D,
    extract_boundary_geometry,
)
from backend.numerical.mesh_utils import BladeMeshData
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import MaterialProperties, ReferenceScales, ThermalConditions


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training run."""

    history: dict[str, list[float]]
    best_val_loss: float
    best_epoch: int
    train_time_s: float
    checkpoint_path: Path | None
    device: str


def sample_interior_points_on_mesh(
    mesh_data: BladeMeshData,
    n_points: int,
    t_max_s: float,
    *,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample interior (x_m, y_m, t_s) points uniformly inside triangles via area weighting."""
    if n_points < 1:
        raise ValidationError("n_points must be >= 1")
    nodes = np.asarray(mesh_data.nodes, dtype=np.float64)
    tris = np.asarray(mesh_data.triangles, dtype=np.intp)
    p0 = nodes[tris[:, 0]]
    p1 = nodes[tris[:, 1]]
    p2 = nodes[tris[:, 2]]
    areas = 0.5 * np.abs(
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    )
    probs = areas / np.sum(areas)

    rng = np.random.default_rng(seed)
    tri_idx = rng.choice(len(tris), size=n_points, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_points))
    r2 = rng.random(n_points)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    pts = (
        w0[:, None] * nodes[tris[tri_idx, 0]]
        + w1[:, None] * nodes[tris[tri_idx, 1]]
        + w2[:, None] * nodes[tris[tri_idx, 2]]
    )
    t_s = rng.uniform(0.0, float(t_max_s), size=n_points)
    return pts[:, 0], pts[:, 1], t_s


def train_baseline_mlp(
    model: BaselineThermalMLP,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    config: BaselineMLPConfig | None = None,
    scales: ReferenceScales | None = None,
    checkpoint_path: str | Path | None = None,
    device: str | torch.device | None = None,
) -> TrainingResult:
    """Train BaselineThermalMLP with Adam on supervised temperature observations only."""
    cfg = config or model.config
    set_global_seed(cfg.seed)
    dev = resolve_device(device)
    model = model.to(dev)

    x_tr = x_train.to(dev)
    y_tr = y_train.to(dev)
    x_va = x_val.to(dev)
    y_va = y_val.to(dev)

    gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed))
    loader = DataLoader(
        TensorDataset(x_tr, y_tr),
        batch_size=min(cfg.batch_size, len(x_tr)),
        shuffle=True,
        generator=gen,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = torch.nn.MSELoss()

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None

    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batch_losses: list[float] = []
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va), y_va).item())
        tr_loss = float(np.mean(batch_losses))
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = model.save_checkpoint(
            checkpoint_path,
            scales=scales,
            history=history,
            metadata={
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "train_time_s": train_time,
            },
        )

    return TrainingResult(
        history=history,
        best_val_loss=best_val,
        best_epoch=best_epoch,
        train_time_s=train_time,
        checkpoint_path=saved_path,
        device=str(dev),
    )


def train_1d_pinn(
    model: ThermalPINN1D,
    *,
    L_star: float,
    t_max_star: float,
    biot_right: float,
    theta_inf_right: float,
    alpha_star: float = 1.0,
    Q_star: float = 0.0,
    theta_0: float = 0.0,
    n_collocation: int = 1024,
    n_boundary: int = 128,
    adam_epochs: int = 800,
    learning_rate: float = 1e-3,
    lbfgs_steps: int = 100,
    weights: LossWeights | None = None,
    x_data_star: torch.Tensor | None = None,
    t_data_star: torch.Tensor | None = None,
    theta_data: torch.Tensor | None = None,
    x_val_star: torch.Tensor | None = None,
    t_val_star: torch.Tensor | None = None,
    theta_val: torch.Tensor | None = None,
    scales: ReferenceScales | None = None,
    checkpoint_path: str | Path | None = None,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> TrainingResult:
    """Train ThermalPINN1D with Adam + optional L-BFGS fine-tuning."""
    w = weights or LossWeights()
    set_global_seed(seed)
    dev = resolve_device(device)
    model = model.to(dev)
    dtype = next(model.parameters()).dtype

    rng = np.random.default_rng(seed)
    x_p = torch.tensor(
        rng.uniform(0.0, L_star, size=(n_collocation, 1)),
        dtype=dtype,
        device=dev,
        requires_grad=True,
    )
    t_p = torch.tensor(
        rng.uniform(0.0, t_max_star, size=(n_collocation, 1)),
        dtype=dtype,
        device=dev,
        requires_grad=True,
    )
    t_b = rng.uniform(0.0, t_max_star, size=(n_boundary, 1))
    x_bl = torch.zeros((n_boundary, 1), dtype=dtype, device=dev, requires_grad=True)
    t_bl = torch.tensor(t_b, dtype=dtype, device=dev, requires_grad=True)
    x_br = torch.full((n_boundary, 1), float(L_star), dtype=dtype, device=dev, requires_grad=True)
    t_br = torch.tensor(t_b, dtype=dtype, device=dev, requires_grad=True)
    x_ic = torch.tensor(
        rng.uniform(0.0, L_star, size=(n_boundary, 1)),
        dtype=dtype,
        device=dev,
    )

    xd = x_data_star.to(dev, dtype=dtype) if x_data_star is not None else None
    td = t_data_star.to(dev, dtype=dtype) if t_data_star is not None else None
    yd = theta_data.to(dev, dtype=dtype) if theta_data is not None else None
    xv = x_val_star.to(dev, dtype=dtype) if x_val_star is not None else None
    tv = t_val_star.to(dev, dtype=dtype) if t_val_star is not None else None
    yv = theta_val.to(dev, dtype=dtype) if theta_val is not None else None

    history: dict[str, list[float]] = {
        "total_loss": [],
        "data_loss": [],
        "phys_loss": [],
        "bc_loss": [],
        "val_loss": [],
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None

    def _loss_step() -> tuple[torch.Tensor, Any]:
        return compute_1d_pinn_loss(
            model,
            x_phys_star=x_p,
            t_phys_star=t_p,
            x_bc_left_star=x_bl,
            t_bc_left_star=t_bl,
            x_bc_right_star=x_br,
            t_bc_right_star=t_br,
            biot_right=biot_right,
            theta_inf_right=theta_inf_right,
            alpha_star=alpha_star,
            Q_star=Q_star,
            x_data_star=xd,
            t_data_star=td,
            theta_data=yd,
            x_ic_star=x_ic,
            theta_0=theta_0,
            weights=w,
        )

    t0 = time.perf_counter()
    for epoch in range(1, adam_epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss, brk = _loss_step()
        loss.backward()
        optimizer.step()

        val_loss = brk.total_loss
        if xv is not None and tv is not None and yv is not None:
            model.eval()
            with torch.no_grad():
                val_loss = float(torch.mean((model(xv, tv) - yv) ** 2).item())

        history["total_loss"].append(brk.total_loss)
        history["data_loss"].append(brk.data_loss)
        history["phys_loss"].append(brk.phys_loss)
        history["bc_loss"].append(brk.bc_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=lbfgs_steps,
            history_size=25,
            line_search_fn="strong_wolfe",
        )
        model.train()

        def _closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_val, _ = _loss_step()
            loss_val.backward()
            return loss_val

        lbfgs.step(_closure)
        _, brk_post = _loss_step()
        val_post = brk_post.total_loss
        if xv is not None and tv is not None and yv is not None:
            model.eval()
            with torch.no_grad():
                val_post = float(torch.mean((model(xv, tv) - yv) ** 2).item())
        history["total_loss"].append(brk_post.total_loss)
        history["data_loss"].append(brk_post.data_loss)
        history["phys_loss"].append(brk_post.phys_loss)
        history["bc_loss"].append(brk_post.bc_loss)
        history["val_loss"].append(val_post)
        if val_post < best_val:
            best_val = val_post
            best_epoch = adam_epochs + 1
            best_state = copy.deepcopy(model.state_dict())

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = model.save_checkpoint(
            checkpoint_path,
            scales=scales,
            history=history,
            metadata={
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "train_time_s": train_time,
            },
        )

    return TrainingResult(
        history=history,
        best_val_loss=best_val,
        best_epoch=best_epoch,
        train_time_s=train_time,
        checkpoint_path=saved_path,
        device=str(dev),
    )


def train_2d_pinn(
    model: ThermalPINN2D,
    mesh_data: BladeMeshData,
    material: MaterialProperties,
    conditions: ThermalConditions,
    nondim: Nondimensionalizer,
    *,
    n_collocation: int = 1024,
    n_boundary: int = 256,
    epochs: int = 300,
    learning_rate: float = 1e-3,
    weights: LossWeights | None = None,
    x_data_m: NDArray[np.float64] | None = None,
    y_data_m: NDArray[np.float64] | None = None,
    t_data_s: NDArray[np.float64] | None = None,
    T_data_K: NDArray[np.float64] | None = None,
    x_val_m: NDArray[np.float64] | None = None,
    y_val_m: NDArray[np.float64] | None = None,
    t_val_s: NDArray[np.float64] | None = None,
    T_val_K: NDArray[np.float64] | None = None,
    checkpoint_path: str | Path | None = None,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> TrainingResult:
    """Train ThermalPINN2D on a 2D multiply-connected blade mesh with outer & cooling Robin BCs."""
    w = weights or LossWeights()
    set_global_seed(seed)
    dev = resolve_device(device)
    model = model.to(dev)
    dtype = next(model.parameters()).dtype

    # Sample interior collocation points inside solid triangles
    xp_m, yp_m, tp_s = sample_interior_points_on_mesh(
        mesh_data, n_collocation, conditions.domain.t_max_s, seed=seed
    )
    xp_star, yp_star, tp_star = nondim.coords_to_dimless(xp_m, yp_m, tp_s)
    x_p = torch.tensor(xp_star[:, None], dtype=dtype, device=dev, requires_grad=True)
    y_p = torch.tensor(yp_star[:, None], dtype=dtype, device=dev, requires_grad=True)
    t_p = torch.tensor(tp_star[:, None], dtype=dtype, device=dev, requires_grad=True)

    # Extract outer and cooling-hole boundary midpoints & outward unit normals
    bgeom = extract_boundary_geometry(mesh_data)
    rng = np.random.default_rng(seed + 1)

    def _sample_bc(mask: NDArray[np.bool_], count: int) -> tuple[torch.Tensor, ...] | None:
        idx_pool = np.where(mask)[0]
        if len(idx_pool) == 0:
            return None
        chosen = rng.choice(idx_pool, size=count, replace=True)
        xm = bgeom.midpoints_m[chosen, 0]
        ym = bgeom.midpoints_m[chosen, 1]
        ts = rng.uniform(0.0, conditions.domain.t_max_s, size=count)
        xs, ys, t_st = nondim.coords_to_dimless(xm, ym, ts)
        nx = bgeom.outward_normals[chosen, 0:1]
        ny = bgeom.outward_normals[chosen, 1:2]
        return (
            torch.tensor(xs[:, None], dtype=dtype, device=dev, requires_grad=True),
            torch.tensor(ys[:, None], dtype=dtype, device=dev, requires_grad=True),
            torch.tensor(t_st[:, None], dtype=dtype, device=dev, requires_grad=True),
            torch.tensor(nx, dtype=dtype, device=dev),
            torch.tensor(ny, dtype=dtype, device=dev),
        )

    outer_bc = _sample_bc(bgeom.outer_mask, n_boundary)
    cool_bc = _sample_bc(bgeom.cooling_mask, n_boundary)

    def _cond(n_rows: int) -> torch.Tensor | None:
        if not model.config.use_condition_inputs:
            return None
        return encode_condition_vector(
            conditions,
            n_rows,
            dtype=dtype,
            device=dev,
            T_ref_K=nondim.T_ref,
            delta_T_K=nondim.delta_T,
            t_ref_s=conditions.domain.t_max_s,
        )

    c_phys = _cond(n_collocation)
    c_outer = _cond(n_boundary) if outer_bc is not None else None
    c_cool = _cond(n_boundary) if cool_bc is not None else None

    xd = yd = td = thd = cd = None
    if (
        x_data_m is not None
        and y_data_m is not None
        and t_data_s is not None
        and T_data_K is not None
    ):
        xs, ys, ts = nondim.coords_to_dimless(x_data_m, y_data_m, t_data_s)
        ths = nondim.temp_to_dimless(T_data_K)
        xd = torch.tensor(xs[:, None], dtype=dtype, device=dev)
        yd = torch.tensor(ys[:, None], dtype=dtype, device=dev)
        td = torch.tensor(ts[:, None], dtype=dtype, device=dev)
        thd = torch.tensor(ths[:, None], dtype=dtype, device=dev)
        cd = _cond(len(xs))

    xv = yv = tv = thv = cv = None
    if x_val_m is not None and y_val_m is not None and t_val_s is not None and T_val_K is not None:
        xs, ys, ts = nondim.coords_to_dimless(x_val_m, y_val_m, t_val_s)
        ths = nondim.temp_to_dimless(T_val_K)
        xv = torch.tensor(xs[:, None], dtype=dtype, device=dev)
        yv = torch.tensor(ys[:, None], dtype=dtype, device=dev)
        tv = torch.tensor(ts[:, None], dtype=dtype, device=dev)
        thv = torch.tensor(ths[:, None], dtype=dtype, device=dev)
        cv = _cond(len(xs))

    history: dict[str, list[float]] = {
        "total_loss": [],
        "data_loss": [],
        "phys_loss": [],
        "bc_loss": [],
        "bc_outer_loss": [],
        "bc_cooling_loss": [],
        "val_loss": [],
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss, brk = compute_2d_pinn_loss(
            model,
            material=material,
            conditions=conditions,
            nondim=nondim,
            x_phys_star=x_p,
            y_phys_star=y_p,
            t_phys_star=t_p,
            cond_phys=c_phys,
            x_outer_star=outer_bc[0] if outer_bc else None,
            y_outer_star=outer_bc[1] if outer_bc else None,
            t_outer_star=outer_bc[2] if outer_bc else None,
            nx_outer=outer_bc[3] if outer_bc else None,
            ny_outer=outer_bc[4] if outer_bc else None,
            cond_outer=c_outer,
            x_cool_star=cool_bc[0] if cool_bc else None,
            y_cool_star=cool_bc[1] if cool_bc else None,
            t_cool_star=cool_bc[2] if cool_bc else None,
            nx_cool=cool_bc[3] if cool_bc else None,
            ny_cool=cool_bc[4] if cool_bc else None,
            cond_cool=c_cool,
            x_data_star=xd,
            y_data_star=yd,
            t_data_star=td,
            theta_data=thd,
            cond_data=cd,
            weights=w,
        )
        loss.backward()
        optimizer.step()

        val_loss = brk.total_loss
        if xv is not None and yv is not None and tv is not None and thv is not None:
            model.eval()
            with torch.no_grad():
                val_loss = float(torch.mean((model(xv, yv, tv, cond_vec=cv) - thv) ** 2).item())

        history["total_loss"].append(brk.total_loss)
        history["data_loss"].append(brk.data_loss)
        history["phys_loss"].append(brk.phys_loss)
        history["bc_loss"].append(brk.bc_loss)
        history["bc_outer_loss"].append(brk.bc_outer_loss)
        history["bc_cooling_loss"].append(brk.bc_cooling_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = model.save_checkpoint(
            checkpoint_path,
            scales=nondim.scales,
            history=history,
            metadata={
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "train_time_s": train_time,
            },
        )

    return TrainingResult(
        history=history,
        best_val_loss=best_val,
        best_epoch=best_epoch,
        train_time_s=train_time,
        checkpoint_path=saved_path,
        device=str(dev),
    )

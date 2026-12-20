"""1D and 2D Physics-Informed Neural Networks (PINNs) for transient heat conduction."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from backend.inference.contracts import CHECKPOINT_FORMAT_VERSION, check_schema_compatibility
from backend.inference.errors import ConfigurationError, ValidationError
from backend.models.baseline_nn import build_mlp, get_git_hash, resolve_device
from backend.numerical.mesh_utils import (
    BladeMeshData,
    is_cooling_boundary_tag,
    is_outer_boundary_tag,
)
from backend.physics.equations import (
    autograd_grad,
    compute_first_and_second_derivatives,
    validate_column_tensor,
)
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import ReferenceScales


class FourierFeatureEncoding(nn.Module):
    """Optional random Fourier feature mapping gamma(v) = [cos(2*pi*B*v), sin(2*pi*B*v)]."""

    def __init__(self, in_dim: int, num_features: int = 32, scale: float = 2.0) -> None:
        super().__init__()
        if num_features < 1 or scale <= 0.0:
            raise ValidationError("num_features must be >= 1 and scale > 0")
        B = torch.randn(in_dim, num_features) * float(scale)
        self.register_buffer("B", B)
        self.out_dim = 2 * num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (N, in_dim) -> (N, 2 * num_features)."""
        proj = 2.0 * math.pi * (x @ self.B.to(dtype=x.dtype, device=x.device))
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


@dataclass(frozen=True)
class PINN1DConfig:
    """Configuration for 1D transient heat conduction PINN (x*, t*) -> theta."""

    hidden_layers: int = 4
    hidden_width: int = 64
    activation: str = "tanh"
    hard_ic: bool = True
    theta_0: float = 0.0
    seed: int = 42
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.hidden_layers < 1 or self.hidden_width < 1:
            raise ValidationError("hidden_layers and hidden_width must be >= 1")
        if self.dtype not in {"float32", "float64"}:
            raise ConfigurationError(f"Unsupported dtype {self.dtype!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


class ThermalPINN1D(nn.Module):
    """1D transient heat conduction PINN mapping (x*, t*) -> dimensionless theta."""

    def __init__(self, config: PINN1DConfig | None = None) -> None:
        super().__init__()
        self.config = config or PINN1DConfig()
        torch_dtype = torch.float64 if self.config.dtype == "float64" else torch.float32
        self.net = build_mlp(
            in_dim=2,
            out_dim=1,
            hidden_layers=self.config.hidden_layers,
            hidden_width=self.config.hidden_width,
            activation=self.config.activation,
        ).to(dtype=torch_dtype)

    def forward(self, x_star: torch.Tensor, t_star: torch.Tensor) -> torch.Tensor:
        """Predict dimensionless temperature theta(x*, t*) with optional hard IC."""
        validate_column_tensor(x_star, "x_star")
        validate_column_tensor(t_star, "t_star", expected_rows=int(x_star.shape[0]))
        raw = self.net(torch.cat([x_star, t_star], dim=1))
        theta = float(self.config.theta_0) + t_star * raw if self.config.hard_ic else raw
        if not torch.all(torch.isfinite(theta)):
            raise ValidationError("ThermalPINN1D produced non-finite predictions")
        return theta

    def forward_with_derivatives(
        self,
        x_star: torch.Tensor,
        t_star: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (theta, dtheta/dx*, dtheta/dt*, d2theta/dx*2) via autograd."""
        theta = self.forward(x_star, t_star)
        dtheta_dx = autograd_grad(theta, x_star)
        dtheta_dt = autograd_grad(theta, t_star)
        d2theta_dx2 = autograd_grad(dtheta_dx, x_star)
        return theta, dtheta_dx, dtheta_dt, d2theta_dx2

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        scales: ReferenceScales | None = None,
        history: dict[str, list[float]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save 1D PINN weights and configuration."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_FORMAT_VERSION,
            "model_type": "pinn_1d",
            "config": self.config.to_dict(),
            "scales": asdict(scales) if scales is not None else None,
            "state_dict": self.state_dict(),
            "history": history or {},
            "metadata": {
                "seed": int(self.config.seed),
                "git_hash": get_git_hash(),
                "torch_version": torch.__version__,
                **(metadata or {}),
            },
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device | None = None,
    ) -> tuple[ThermalPINN1D, dict[str, Any]]:
        """Load 1D PINN checkpoint."""
        target_device = resolve_device(device)
        payload = torch.load(Path(path), map_location=target_device, weights_only=False)
        check_schema_compatibility(
            str(payload.get("schema_version", "")),
            CHECKPOINT_FORMAT_VERSION,
            kind="checkpoint",
        )
        cfg = PINN1DConfig(**payload["config"])
        model = cls(cfg).to(device=target_device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload


@dataclass(frozen=True)
class PINN2DConfig:
    """Configuration for 2D turbine-blade PINN (6x96 SiLU, hard IC, optional c)."""

    hidden_layers: int = 6
    hidden_width: int = 96
    activation: str = "silu"
    use_condition_inputs: bool = True
    condition_dim: int = 3
    hard_ic: bool = True
    theta_0: float = 0.0
    use_fourier_features: bool = False
    num_fourier_features: int = 32
    fourier_scale: float = 2.0
    seed: int = 42
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.hidden_layers < 1 or self.hidden_width < 1:
            raise ValidationError("hidden_layers and hidden_width must be >= 1")
        if self.condition_dim < 0:
            raise ValidationError("condition_dim must be non-negative")
        if self.dtype not in {"float32", "float64"}:
            raise ConfigurationError(f"Unsupported dtype {self.dtype!r}")

    @property
    def input_dim(self) -> int:
        """Total scalar input dimension: (x*, y*, t*) + optional c*."""
        return 3 + (self.condition_dim if self.use_condition_inputs else 0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


class ThermalPINN2D(nn.Module):
    """2D transient heat conduction PINN mapping (x*, y*, t*, c*) -> theta."""

    def __init__(self, config: PINN2DConfig | None = None) -> None:
        super().__init__()
        self.config = config or PINN2DConfig()
        torch_dtype = torch.float64 if self.config.dtype == "float64" else torch.float32

        if self.config.use_fourier_features:
            self.fourier = FourierFeatureEncoding(
                in_dim=self.config.input_dim,
                num_features=self.config.num_fourier_features,
                scale=self.config.fourier_scale,
            ).to(dtype=torch_dtype)
            mlp_in_dim = self.fourier.out_dim
        else:
            self.fourier = None
            mlp_in_dim = self.config.input_dim

        self.net = build_mlp(
            in_dim=mlp_in_dim,
            out_dim=1,
            hidden_layers=self.config.hidden_layers,
            hidden_width=self.config.hidden_width,
            activation=self.config.activation,
        ).to(dtype=torch_dtype)

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x_star: torch.Tensor,
        y_star: torch.Tensor,
        t_star: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict dimensionless temperature theta(x*, y*, t*, c*) with hard IC."""
        validate_column_tensor(x_star, "x_star")
        n = int(x_star.shape[0])
        validate_column_tensor(y_star, "y_star", expected_rows=n)
        validate_column_tensor(t_star, "t_star", expected_rows=n)

        parts = [x_star, y_star, t_star]
        if self.config.use_condition_inputs:
            if cond_vec is None:
                raise ValidationError("cond_vec is required when use_condition_inputs=True")
            if cond_vec.ndim != 2 or cond_vec.shape != (n, self.config.condition_dim):
                raise ValidationError(
                    f"cond_vec must have shape ({n}, {self.config.condition_dim}), "
                    f"got {tuple(cond_vec.shape)}"
                )
            parts.append(cond_vec)

        features = torch.cat(parts, dim=1)
        if self.fourier is not None:
            features = self.fourier(features)
        raw = self.net(features)
        theta = float(self.config.theta_0) + t_star * raw if self.config.hard_ic else raw
        if not torch.all(torch.isfinite(theta)):
            raise ValidationError("ThermalPINN2D produced non-finite predictions")
        return theta

    def forward_with_derivatives(
        self,
        x_star: torch.Tensor,
        y_star: torch.Tensor,
        t_star: torch.Tensor,
        cond_vec: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return (theta, dtheta/dx*, dtheta/dy*, dtheta/dt*, d2theta/dx*2, d2theta/dy*2)."""
        theta = self.forward(x_star, y_star, t_star, cond_vec=cond_vec)
        dtheta_dx, dtheta_dy, dtheta_dt, d2theta_dx2, d2theta_dy2 = (
            compute_first_and_second_derivatives(theta, x_star, y_star, t_star)
        )
        return theta, dtheta_dx, dtheta_dy, dtheta_dt, d2theta_dx2, d2theta_dy2

    def predict_temperature_K(
        self,
        x_m: torch.Tensor,
        y_m: torch.Tensor,
        t_s: torch.Tensor,
        nondim: Nondimensionalizer,
        cond_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict SI temperature T [K] from SI coordinates (x_m, y_m, t_s)."""
        x_star, y_star, t_star = nondim.coords_to_dimless(x_m, y_m, t_s)
        theta = self.forward(x_star, y_star, t_star, cond_vec=cond_vec)
        return nondim.temp_to_si(theta)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        scales: ReferenceScales | None = None,
        history: dict[str, list[float]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save 2D PINN weights and configuration."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_FORMAT_VERSION,
            "model_type": "pinn_2d",
            "config": self.config.to_dict(),
            "scales": asdict(scales) if scales is not None else None,
            "state_dict": self.state_dict(),
            "history": history or {},
            "metadata": {
                "seed": int(self.config.seed),
                "git_hash": get_git_hash(),
                "torch_version": torch.__version__,
                **(metadata or {}),
            },
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device | None = None,
    ) -> tuple[ThermalPINN2D, dict[str, Any]]:
        """Load 2D PINN checkpoint."""
        target_device = resolve_device(device)
        payload = torch.load(Path(path), map_location=target_device, weights_only=False)
        check_schema_compatibility(
            str(payload.get("schema_version", "")),
            CHECKPOINT_FORMAT_VERSION,
            kind="checkpoint",
        )
        cfg = PINN2DConfig(**payload["config"])
        model = cls(cfg).to(device=target_device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload


@dataclass(frozen=True)
class BoundaryGeometry2D:
    """Midpoints, outward unit normals, lengths, and kind masks for 2D mesh boundaries."""

    midpoints_m: NDArray[np.float64]
    outward_normals: NDArray[np.float64]
    edge_lengths_m: NDArray[np.float64]
    outer_mask: NDArray[np.bool_]
    cooling_mask: NDArray[np.bool_]
    tag_names_per_edge: tuple[str, ...]


def extract_boundary_geometry(mesh_data: BladeMeshData) -> BoundaryGeometry2D:
    """Compute edge midpoints and strict outward unit normals from a 2D triangular mesh."""
    nodes = np.asarray(mesh_data.nodes, dtype=np.float64)
    tris = np.asarray(mesh_data.triangles, dtype=np.intp)
    edges = np.asarray(mesh_data.boundary_edges, dtype=np.intp)
    tags = np.asarray(mesh_data.boundary_tags, dtype=np.intp)

    # Map undirected edge (min_v, max_v) -> list of adjacent triangles
    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    for tri_idx, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            edge_to_tris.setdefault(key, []).append(tri_idx)

    n_edges = int(edges.shape[0])
    midpoints = np.empty((n_edges, 2), dtype=np.float64)
    normals = np.empty((n_edges, 2), dtype=np.float64)
    lengths = np.empty(n_edges, dtype=np.float64)
    outer_mask = np.zeros(n_edges, dtype=bool)
    cooling_mask = np.zeros(n_edges, dtype=bool)
    edge_tag_names: list[str] = []

    for i, (u, v) in enumerate(edges):
        key = (int(u), int(v)) if u < v else (int(v), int(u))
        adj = edge_to_tris.get(key, [])
        if len(adj) != 1:
            raise ValidationError(
                f"Boundary edge {key} has {len(adj)} adjacent triangles; expected exactly 1"
            )
        tri = tris[adj[0]]
        opp_vertices = [int(w) for w in tri if w not in (int(u), int(v))]
        if len(opp_vertices) != 1:
            raise ValidationError(f"Degenerate triangle {tri} on boundary edge {key}")
        opp = opp_vertices[0]

        p0 = nodes[u]
        p1 = nodes[v]
        mid = 0.5 * (p0 + p1)
        tangent = p1 - p0
        length = float(np.hypot(tangent[0], tangent[1]))
        if length <= 0.0:
            raise ValidationError(f"Zero-length boundary edge {key}")

        # Candidate unit normal, oriented away from opposite interior vertex
        n_cand = np.array([tangent[1] / length, -tangent[0] / length], dtype=np.float64)
        to_interior = nodes[opp] - mid
        if float(np.dot(n_cand, to_interior)) > 0.0:
            n_cand = -n_cand

        midpoints[i] = mid
        normals[i] = n_cand
        lengths[i] = length

        tag_idx = int(tags[i])
        tag_name = mesh_data.tag_names[tag_idx]
        edge_tag_names.append(tag_name)
        if is_outer_boundary_tag(tag_name):
            outer_mask[i] = True
        elif is_cooling_boundary_tag(tag_name):
            cooling_mask[i] = True

    return BoundaryGeometry2D(
        midpoints_m=midpoints,
        outward_normals=normals,
        edge_lengths_m=lengths,
        outer_mask=outer_mask,
        cooling_mask=cooling_mask,
        tag_names_per_edge=tuple(edge_tag_names),
    )

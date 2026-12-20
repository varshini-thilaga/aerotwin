"""Conventional data-driven MLP baseline for 1D/2D transient thermal prediction."""

from __future__ import annotations

import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from backend.inference.contracts import CHECKPOINT_FORMAT_VERSION, check_schema_compatibility
from backend.inference.errors import ConfigurationError, ValidationError
from backend.physics.nondim import Nondimensionalizer
from backend.physics.types import ReferenceScales, ThermalConditions

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve 'auto'/None to CUDA when available, otherwise CPU."""
    if isinstance(device, torch.device):
        return device
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


def get_git_hash() -> str | None:
    """Return short current git commit hash if available."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def make_activation(name: str) -> nn.Module:
    """Instantiate a supported PyTorch activation module."""
    key = name.strip().lower()
    if key not in _ACTIVATIONS:
        raise ConfigurationError(
            f"Unsupported activation {name!r}; expected one of {sorted(_ACTIVATIONS)}"
        )
    return _ACTIVATIONS[key]()


def build_mlp(
    in_dim: int,
    out_dim: int,
    hidden_layers: int,
    hidden_width: int,
    activation: str = "silu",
) -> nn.Sequential:
    """Construct a fully connected MLP with Xavier uniform initialization."""
    if in_dim < 1 or out_dim < 1:
        raise ValidationError("in_dim and out_dim must be >= 1")
    if hidden_layers < 1 or hidden_width < 1:
        raise ValidationError("hidden_layers and hidden_width must be >= 1")

    layers: list[nn.Module] = []
    prev_dim = in_dim
    for _ in range(hidden_layers):
        linear = nn.Linear(prev_dim, hidden_width)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        layers.append(make_activation(activation))
        prev_dim = hidden_width

    head = nn.Linear(prev_dim, out_dim)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def encode_condition_vector(
    conditions: ThermalConditions,
    n_samples: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    T_ref_K: float = 300.0,
    delta_T_K: float = 1100.0,
    t_ref_s: float = 20.0,
) -> torch.Tensor:
    """Encode scaled operating-condition vector c* = (T_gas_peak*, h_scale, ramp_time*)."""
    if n_samples < 1:
        raise ValidationError("n_samples must be >= 1")
    t_peak_star = (float(conditions.peak_gas_temperature_K) - T_ref_K) / delta_T_K
    h_scale = float(conditions.h_scale)
    ramp_star = float(conditions.gas_ramp_time_s) / max(float(t_ref_s), 1e-12)
    vec = torch.tensor(
        [t_peak_star, h_scale, ramp_star],
        dtype=dtype,
        device=device,
    )
    return vec.unsqueeze(0).expand(n_samples, 3).contiguous()


@dataclass(frozen=True)
class BaselineMLPConfig:
    """Configuration for the data-driven baseline MLP (no PDE physics loss)."""

    in_dim: int = 3
    hidden_layers: int = 6
    hidden_width: int = 96
    activation: str = "silu"
    seed: int = 42
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 500
    batch_size: int = 256
    use_condition_inputs: bool = False
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.in_dim < 1:
            raise ValidationError("in_dim must be >= 1")
        if self.hidden_layers < 1 or self.hidden_width < 1:
            raise ValidationError("hidden_layers and hidden_width must be >= 1")
        if self.learning_rate <= 0.0:
            raise ValidationError("learning_rate must be positive")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValidationError("epochs and batch_size must be >= 1")
        if self.dtype not in {"float32", "float64"}:
            raise ConfigurationError(f"Unsupported dtype {self.dtype!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)


class BaselineThermalMLP(nn.Module):
    """Conventional data-driven MLP mapping dimensionless coordinates -> theta."""

    def __init__(self, config: BaselineMLPConfig | None = None) -> None:
        super().__init__()
        self.config = config or BaselineMLPConfig()
        torch_dtype = torch.float64 if self.config.dtype == "float64" else torch.float32
        self.net = build_mlp(
            in_dim=self.config.in_dim,
            out_dim=1,
            hidden_layers=self.config.hidden_layers,
            hidden_width=self.config.hidden_width,
            activation=self.config.activation,
        ).to(dtype=torch_dtype)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict dimensionless temperature theta with shape (N, 1)."""
        if features.ndim != 2 or features.shape[1] != self.config.in_dim:
            raise ValidationError(
                f"Expected features shape (N, {self.config.in_dim}), got {tuple(features.shape)}"
            )
        if not torch.all(torch.isfinite(features)):
            raise ValidationError("Input features contain NaN or Inf values")
        out = self.net(features)
        if not torch.all(torch.isfinite(out)):
            raise ValidationError("BaselineThermalMLP produced non-finite predictions")
        return out

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        scales: ReferenceScales | None = None,
        history: dict[str, list[float]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Save model weights, architecture config, scales, and training history."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_FORMAT_VERSION,
            "model_type": "baseline_mlp",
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
    ) -> tuple[BaselineThermalMLP, dict[str, Any]]:
        """Load BaselineThermalMLP checkpoint with schema version validation."""
        target_device = resolve_device(device)
        payload = torch.load(Path(path), map_location=target_device, weights_only=False)
        check_schema_compatibility(
            str(payload.get("schema_version", "")),
            CHECKPOINT_FORMAT_VERSION,
            kind="checkpoint",
        )
        cfg = BaselineMLPConfig(**payload["config"])
        model = cls(cfg).to(device=target_device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model, payload


def evaluate_si_predictions(
    model: nn.Module,
    x_m: torch.Tensor,
    y_m: torch.Tensor,
    t_s: torch.Tensor,
    nondim: Nondimensionalizer,
    *,
    cond_vec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate a dimensionless model at SI coordinates and return Kelvin predictions."""
    x_star, y_star, t_star = nondim.coords_to_dimless(x_m, y_m, t_s)
    feats = torch.cat([x_star, y_star, t_star], dim=1)
    if cond_vec is not None:
        feats = torch.cat([feats, cond_vec], dim=1)
    with torch.no_grad():
        theta = model(feats)
    return nondim.temp_to_si(theta)

"""Deterministic dataset splits (spatial, temporal, parametric) and training-only scaling."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.inference.errors import ValidationError


@dataclass(frozen=True)
class SpatialBlockHoldout:
    """Axis-aligned spatial holdout rectangle [x_min, x_max] x [y_min, y_max] in meters."""

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float

    def __post_init__(self) -> None:
        if self.x_min_m >= self.x_max_m or self.y_min_m >= self.y_max_m:
            raise ValidationError("Spatial holdout bounds must satisfy min < max")

    def contains(self, x_m: NDArray[np.float64], y_m: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return boolean mask of points lying inside the held-out spatial block."""
        return (
            (x_m >= self.x_min_m)
            & (x_m <= self.x_max_m)
            & (y_m >= self.y_min_m)
            & (y_m <= self.y_max_m)
        )


@dataclass(frozen=True)
class NormalizationStats:
    """Normalization statistics computed strictly from training split samples only."""

    x_mean_m: float
    x_std_m: float
    y_mean_m: float
    y_std_m: float
    t_mean_s: float
    t_std_s: float
    T_mean_K: float
    T_std_K: float
    n_train_samples: int

    @classmethod
    def from_training_data(
        cls,
        x_train_m: NDArray[np.float64],
        y_train_m: NDArray[np.float64],
        t_train_s: NDArray[np.float64],
        T_train_K: NDArray[np.float64],
    ) -> NormalizationStats:
        """Compute feature and target mean/std exclusively on training data."""
        if T_train_K.size == 0:
            raise ValidationError("Cannot compute normalization stats on empty training split")

        def _safe_std(arr: NDArray[np.float64]) -> float:
            s = float(np.std(arr))
            return s if s > 1e-12 else 1.0

        return cls(
            x_mean_m=float(np.mean(x_train_m)),
            x_std_m=_safe_std(x_train_m),
            y_mean_m=float(np.mean(y_train_m)),
            y_std_m=_safe_std(y_train_m),
            t_mean_s=float(np.mean(t_train_s)),
            t_std_s=_safe_std(t_train_s),
            T_mean_K=float(np.mean(T_train_K)),
            T_std_K=_safe_std(T_train_K),
            n_train_samples=int(T_train_K.size),
        )


@dataclass(frozen=True)
class SplitSpec:
    """Non-overlapping split indices across space, temporal interp/extrap, and validation."""

    train_node_mask: NDArray[np.bool_]
    spatial_holdout_node_mask: NDArray[np.bool_]
    train_time_mask: NDArray[np.bool_]
    val_time_interp_mask: NDArray[np.bool_]
    test_time_interp_mask: NDArray[np.bool_]
    test_time_extrap_mask: NDArray[np.bool_]
    holdout_block: SpatialBlockHoldout
    t_interp_max_s: float
    seed: int
    normalization: NormalizationStats

    def validate_no_overlap(self) -> None:
        """Assert spatial and temporal partitions are mutually disjoint."""
        if np.any(self.train_node_mask & self.spatial_holdout_node_mask):
            raise ValidationError("Spatial train and holdout masks overlap")
        time_masks = (
            self.train_time_mask,
            self.val_time_interp_mask,
            self.test_time_interp_mask,
            self.test_time_extrap_mask,
        )
        total = np.zeros_like(self.train_time_mask, dtype=int)
        for m in time_masks:
            total += m.astype(int)
        if np.any(total > 1):
            raise ValidationError("Temporal split masks overlap")

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize split metadata and training-only normalization stats to JSON dict."""
        self.validate_no_overlap()
        return {
            "seed": int(self.seed),
            "t_interp_max_s": float(self.t_interp_max_s),
            "holdout_block": asdict(self.holdout_block),
            "counts": {
                "train_nodes": int(np.sum(self.train_node_mask)),
                "spatial_holdout_nodes": int(np.sum(self.spatial_holdout_node_mask)),
                "train_times": int(np.sum(self.train_time_mask)),
                "val_time_interp": int(np.sum(self.val_time_interp_mask)),
                "test_time_interp": int(np.sum(self.test_time_interp_mask)),
                "test_time_extrap": int(np.sum(self.test_time_extrap_mask)),
            },
            "training_only_normalization": asdict(self.normalization),
        }

    def save_json(self, path: str | Path) -> Path:
        """Persist split specification and masks cleanly as JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_manifest_dict()
        payload["indices"] = {
            "train_nodes": np.where(self.train_node_mask)[0].tolist(),
            "spatial_holdout_nodes": np.where(self.spatial_holdout_node_mask)[0].tolist(),
            "train_times": np.where(self.train_time_mask)[0].tolist(),
            "val_time_interp": np.where(self.val_time_interp_mask)[0].tolist(),
            "test_time_interp": np.where(self.test_time_interp_mask)[0].tolist(),
            "test_time_extrap": np.where(self.test_time_extrap_mask)[0].tolist(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out


def create_spatiotemporal_splits(
    nodes: NDArray[np.float64],
    t_s: NDArray[np.float64],
    temperature_K: NDArray[np.float64],
    *,
    holdout_block: SpatialBlockHoldout | None = None,
    t_interp_max_s: float = 15.0,
    val_fraction: float = 0.15,
    test_interp_fraction: float = 0.15,
    seed: int = 42,
) -> SplitSpec:
    """Create disjoint spatial-block, temporal-interpolation, and temporal-extrapolation splits."""
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValidationError(f"nodes must have shape (nn, 2), got {nodes.shape}")
    if t_s.ndim != 1 or temperature_K.shape != (t_s.size, nodes.shape[0]):
        raise ValidationError("temperature_K must have shape (nt, nn)")

    if holdout_block is None:
        x_lo, x_hi = float(np.min(nodes[:, 0])), float(np.max(nodes[:, 0]))
        y_lo, y_hi = float(np.min(nodes[:, 1])), float(np.max(nodes[:, 1]))
        dx, dy = x_hi - x_lo, y_hi - y_lo
        holdout_block = SpatialBlockHoldout(
            x_min_m=x_lo + 0.55 * dx,
            x_max_m=x_lo + 0.78 * dx,
            y_min_m=y_lo + 0.15 * dy,
            y_max_m=y_lo + 0.45 * dy,
        )

    spatial_holdout = holdout_block.contains(nodes[:, 0], nodes[:, 1])
    train_nodes = ~spatial_holdout
    if not np.any(train_nodes) or not np.any(spatial_holdout):
        raise ValidationError(
            "Spatial holdout block must leave both train and holdout nodes non-empty"
        )

    extrap_mask = t_s > float(t_interp_max_s)
    interp_indices = np.where(~extrap_mask)[0]
    if interp_indices.size < 4:
        raise ValidationError(
            "Need at least 4 timestamps <= t_interp_max_s for train/val/test splits"
        )

    # Keep t=0 always in train; partition interior timestamps reproducibly
    interior_idx = interp_indices[interp_indices > 0]
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(interior_idx)
    n_val = max(1, int(round(val_fraction * interior_idx.size)))
    n_test = max(1, int(round(test_interp_fraction * interior_idx.size)))
    if n_val + n_test >= interior_idx.size:
        raise ValidationError("Validation + test interpolation fractions leave zero training times")

    val_idx = perm[:n_val]
    test_idx = perm[n_val : n_val + n_test]
    train_idx = np.concatenate([[0], perm[n_val + n_test :]])

    train_t = np.zeros(t_s.size, dtype=bool)
    val_t = np.zeros(t_s.size, dtype=bool)
    test_interp_t = np.zeros(t_s.size, dtype=bool)
    train_t[train_idx] = True
    val_t[val_idx] = True
    test_interp_t[test_idx] = True

    # Compute normalization statistics strictly from training nodes x training times
    tr_t_grid, tr_x_grid = np.meshgrid(t_s[train_t], nodes[train_nodes, 0], indexing="ij")
    _, tr_y_grid = np.meshgrid(t_s[train_t], nodes[train_nodes, 1], indexing="ij")
    tr_T = temperature_K[np.ix_(train_t, train_nodes)]

    norm = NormalizationStats.from_training_data(
        tr_x_grid.ravel(),
        tr_y_grid.ravel(),
        tr_t_grid.ravel(),
        tr_T.ravel(),
    )
    spec = SplitSpec(
        train_node_mask=train_nodes,
        spatial_holdout_node_mask=spatial_holdout,
        train_time_mask=train_t,
        val_time_interp_mask=val_t,
        test_time_interp_mask=test_interp_t,
        test_time_extrap_mask=extrap_mask,
        holdout_block=holdout_block,
        t_interp_max_s=float(t_interp_max_s),
        seed=int(seed),
        normalization=norm,
    )
    spec.validate_no_overlap()
    return spec

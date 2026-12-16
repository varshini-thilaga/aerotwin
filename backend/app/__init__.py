"""FastAPI application package for AeroTwin backend integration."""

from __future__ import annotations

from typing import Any

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> Any:
    """Lazily expose FastAPI app symbols so non-web submodules avoid importing FastAPI."""
    if name in {"app", "create_app"}:
        from backend.app import main

        return getattr(main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

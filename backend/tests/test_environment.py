"""Environment smoke tests for AeroTwin Phase 1."""

from __future__ import annotations

import importlib
import sys


def test_python_version() -> None:
    """Verify Python 3.11+ is active."""
    assert sys.version_info >= (3, 11)


def test_required_scientific_packages_importable() -> None:
    """Verify core scientific ML dependencies can be imported."""
    required_modules = (
        "torch",
        "numpy",
        "scipy",
        "matplotlib",
        "yaml",
        "pytest",
    )
    for module_name in required_modules:
        module = importlib.import_module(module_name)
        assert module is not None

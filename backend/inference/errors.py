"""Typed error hierarchy for AeroTwin scientific interfaces."""

from __future__ import annotations


class AeroTwinError(Exception):
    """Base exception for all AeroTwin scientific engine errors."""


class ValidationError(AeroTwinError, ValueError):
    """Raised when inputs fail shape, dtype, range, or physical domain validation."""


class SchemaVersionError(AeroTwinError, ValueError):
    """Raised when an exported payload or checkpoint has an incompatible schema version."""


class ConfigurationError(AeroTwinError, ValueError):
    """Raised when a YAML or dictionary configuration is malformed or incomplete."""

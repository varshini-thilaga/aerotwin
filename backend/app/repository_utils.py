"""Shared validation helpers for SQLAlchemy persistence repositories."""

from __future__ import annotations

from backend.inference import ValidationError

MAX_LABEL_LENGTH = 128


def normalize_label(label: str | None) -> str | None:
    """Validate, trim, and normalize an optional repository record label."""
    if label is None:
        return None
    if not isinstance(label, str):
        raise ValidationError("label must be a string or None")
    cleaned = label.strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_LABEL_LENGTH:
        raise ValidationError(f"label must not exceed {MAX_LABEL_LENGTH} characters")
    return cleaned


def validate_pagination(limit: int, offset: int) -> None:
    """Ensure SQL query pagination arguments are valid positive/non-negative bounds."""
    if limit <= 0:
        raise ValidationError("limit must be positive")
    if offset < 0:
        raise ValidationError("offset must be non-negative")

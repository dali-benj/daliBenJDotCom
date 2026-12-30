"""Defensive readers for upstream JSON (REQ-SW-001): a missing or mistyped field becomes None, never an exception."""

from __future__ import annotations

import math
import re
from typing import Any

_YEAR = re.compile(r"\d{4}")


def text(value: Any) -> str | None:
    """A non-empty string, stripped. Anything else is None."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def dicts(value: Any) -> list[dict[str, Any]]:
    """The dict items of a list. Anything else is an empty list."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def integer(value: Any) -> int | None:
    """An int, or a string of digits. Booleans and everything else are None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def year(value: Any) -> int | None:
    """The leading four-digit year of "2024", 2024 or "2024-01-01"."""
    match = _YEAR.match(str(value)) if value is not None else None
    return int(match.group()) if match else None


def number_or_label(value: Any) -> tuple[float | None, str | None]:
    """Split an observation value into (number, None) or, for categorical data, (None, label).

    Only numbers and strings count as values: None, booleans and containers give (None, None).
    """
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None, None
    try:
        number = float(value)
    except ValueError:
        return None, text(value)
    return (number, None) if math.isfinite(number) else (None, text(str(value)))

"""Capacity-factor range filter for stored cell capacities.

``technology.resource_specs.<tech>.CF_low`` / ``CF_high`` define the valid
capacity-factor range (config/README.md). Historically (GWA ``filter_GWA_cells``)
cells outside the range were dropped. Here they are kept but their capacity is set
to zero, so the unfiltered capacity stays available:

* ``potential_capacity_<tech>_unfiltered``: capacity before the filter
* ``CF_in_range_<tech>``: bool, CF within [CF_low, CF_high]
* ``potential_capacity_<tech>``: capacity after the filter (0 outside the range)

The filter is opt-in (``apply_CF_filter: true``) so configs that only carried the
keys as documentation (CAN, WB6) keep their results.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd


def cf_filter_settings(
    spec: Mapping[str, Any], resource_type: str
) -> tuple[float, float, str] | None:
    """Return ``(CF_low, CF_high, CF column)`` if the filter is enabled, else ``None``.

    Raises:
        ValueError: enabled without CF_low, or with a range outside 0..1 / low > high.
    """
    if not spec.get("apply_CF_filter", False):
        return None
    if "CF_low" not in spec:
        raise ValueError(f"apply_CF_filter is true for {resource_type} but CF_low is missing")
    low = float(spec["CF_low"])
    high = float(spec.get("CF_high", 1.0))
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError(f"{resource_type}: need 0 <= CF_low <= CF_high <= 1, got {low}, {high}")
    column = str(spec.get("CF_filter_column", f"{resource_type}_CF_mean"))
    return low, high, column


def apply_cf_range_filter(
    cells: pd.DataFrame, resource_type: str, cf_low: float, cf_high: float, cf_column: str
) -> pd.DataFrame:
    """Zero capacity of cells whose ``cf_column`` lies outside [cf_low, cf_high].

    Idempotent: re-running starts from the ``_unfiltered`` column if present.

    Raises:
        KeyError: the CF or capacity column is missing.
    """
    cap = f"potential_capacity_{resource_type}"
    raw = f"{cap}_unfiltered"
    flag = f"CF_in_range_{resource_type}"
    for col in (cf_column, cap):
        if col not in cells.columns:
            raise KeyError(f"CF filter needs column {col!r}")
    out = cells.copy()
    if raw not in out.columns:
        out[raw] = out[cap]
    in_range = out[cf_column].between(cf_low, cf_high) & out[cf_column].notna()
    out[flag] = in_range
    out[cap] = out[raw].where(in_range, 0.0)
    return out

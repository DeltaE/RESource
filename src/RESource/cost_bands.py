"""Cost bands: steps of a capacity-weighted supply curve with a minimum viable size.

A cost band groups resource units (for example whole ERA5 cells) into one step of a
supply curve for a capacity-expansion model. Units are ranked by levelised cost and the
cumulative capacity is cut into steps of near-equal size. Each step must reach a
minimum capacity, which stands for the smallest block that is worth offering to the
model as a separate investment option; the value of that minimum is an analyst's
assumption and must be reported with the results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def capacity_bands(
    lcoe: pd.Series,
    capacity: pd.Series,
    *,
    min_capacity: float,
    max_bands: int,
    units: pd.Series | None = None,
) -> pd.Series:
    """Cost band of each row on the supply curve: 1 = cheapest, ``<NA>`` = no viable band.

    Rows that share a ``units`` key (e.g. pieces of one ERA5 cell cut by municipality
    borders, which share one weather profile) are combined first: capacity is summed,
    LCOE is capacity-weighted, and every row of a unit gets the same band. Without
    ``units`` each row is its own unit.

    Units are sorted by LCOE (ties: larger capacity first, then unit key) and the
    cumulative capacity is cut into ``k = min(max_bands, floor(total / min_capacity))``
    bands of near-equal capacity. A unit is never split: it joins the band that holds
    the midpoint of its capacity on the cumulative curve, and bands left empty are
    dropped. While any band is below ``min_capacity``, the smallest such band (the
    cheaper one on a tie) is merged into the adjacent band whose capacity-weighted LCOE
    is closer to its own (the cheaper neighbour on a tie). Every band returned therefore
    holds at least ``min_capacity``. Bands are numbered 1, 2, ... from the cheapest.

    If the total capacity is below ``min_capacity``, no band is viable and every row is
    ``<NA>``.

    Example: units of 300, 50 and 300 MW at 10, 20 and 30 USD/MWh with
    ``min_capacity=100`` and ``max_bands=5`` give bands 1, 1, 2: the 50 MW step is
    below 100 MW and is equally close in cost to both neighbours, so it joins the
    cheaper one.

    Args:
        lcoe: Levelised cost per row (e.g. USD/MWh); finite.
        capacity: Capacity per row (e.g. MW); finite and non-negative, same index as
            ``lcoe``.
        min_capacity: Smallest capacity of a viable band, in the unit of ``capacity``;
            must be positive.
        max_bands: Largest number of bands; at least 1.
        units: Optional unit key per row, same index as ``lcoe``; keys must be hashable
            and sortable (e.g. ``(x, y)`` tuples).

    Returns:
        Band number per row, dtype ``Int64``, named ``band``, with the index of ``lcoe``.

    Raises:
        ValueError: On mismatched indexes, non-finite values, negative capacity, a
            non-positive ``min_capacity`` or ``max_bands`` below 1.
    """
    if not min_capacity > 0:
        raise ValueError(f"min_capacity must be positive, got {min_capacity!r}")
    if int(max_bands) != max_bands or max_bands < 1:
        raise ValueError(f"max_bands must be an integer >= 1, got {max_bands!r}")
    if not lcoe.index.equals(capacity.index) or (
        units is not None and not lcoe.index.equals(units.index)
    ):
        raise ValueError("lcoe, capacity and units must share one index")
    lc = lcoe.to_numpy(dtype=float)
    cap = capacity.to_numpy(dtype=float)
    if not (np.isfinite(lc).all() and np.isfinite(cap).all()):
        raise ValueError("lcoe and capacity must be finite")
    if (cap < 0).any():
        raise ValueError("capacity must be non-negative")

    out = pd.Series(pd.NA, index=lcoe.index, dtype="Int64", name="band")
    if len(lc) == 0:
        return out
    # Integer unit codes in sorted key order (keys may be tuples such as (x, y)).
    unit = (
        pd.factorize(units.to_numpy(dtype=object), sort=True)[0]
        if units is not None
        else np.arange(len(lc))
    )
    rows = pd.DataFrame({"unit": unit, "cap": cap, "lc": lc * cap, "lcoe_row": lc})
    per = rows.groupby("unit", sort=True).agg(
        cap=("cap", "sum"), lc=("lc", "sum"), lcoe_row=("lcoe_row", "mean")
    )
    # Capacity-weighted LCOE; a unit with no capacity keeps the plain mean of its rows.
    safe_cap = per["cap"].where(per["cap"] > 0, 1.0)
    per["lcoe"] = (per["lc"] / safe_cap).where(per["cap"] > 0, per["lcoe_row"])
    total = float(per["cap"].sum())
    if total < min_capacity:
        return out

    per = (
        per.reset_index()
        .sort_values(["lcoe", "cap", "unit"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    k = int(min(max_bands, total // min_capacity))
    midpoint = per["cap"].cumsum() - per["cap"] / 2
    start_band = np.minimum(np.floor(midpoint / total * k).astype(int), k - 1)
    bands = [list(per.index[start_band == b]) for b in range(k) if (start_band == b).any()]

    def band_capacity(members: list[int]) -> float:
        return float(per.loc[members, "cap"].sum())

    def band_lcoe(members: list[int]) -> float:
        c = band_capacity(members)
        return (
            float(per.loc[members, "lc"].sum()) / c
            if c > 0
            else float(per.loc[members, "lcoe"].mean())
        )

    while len(bands) > 1:
        caps = [band_capacity(b) for b in bands]
        small = [i for i, c in enumerate(caps) if c < min_capacity]
        if not small:
            break
        i = min(small, key=lambda j: (caps[j], j))
        costs = [band_lcoe(b) for b in bands]
        neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(bands)]
        j = min(neighbours, key=lambda n: (abs(costs[n] - costs[i]), costs[n]))
        lo, hi = sorted((i, j))
        bands[lo] = bands[lo] + bands[hi]
        del bands[hi]

    band_of_unit = {
        int(per.at[member, "unit"]): number
        for number, members in enumerate(bands, start=1)
        for member in members
    }
    out[:] = [band_of_unit[int(u)] for u in unit]
    return out

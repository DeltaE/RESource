"""Grid capacity evidence: path transfer limits (TTC/ATC) and node headroom.

Two different quantities, kept apart on purpose:

* **Path transfer capability** (TTC, ATC) is posted per *transfer path* (e.g. an
  intertie such as BC-Alberta or BC-US) by the transmission provider. It tells whether
  energy can leave or enter a region, not whether a given substation can take a new
  plant. BC Hydro publishes historical hourly path TTC and non-firm ATC series
  (bchydro.com, "Historical Transmission Data"); its ATC method is in OATT Attachment C.
* **Node headroom** (MW a substation can accept without upgrades) comes from
  interconnection studies, hosting-capacity maps or queue data. It is what spur-line
  routing needs, and it is passed to :func:`RESource.grid_routing.run`.

Both are read through adapters with explicit column mappings; no file layout is
assumed. Canonical columns:

transfer paths: ``path, direction, timestamp (UTC), ttc_mw, atc_mw, atc_type, source``
node headroom:  ``node, headroom_mw, voltage_kv, as_of, source``

Adapters: ``table`` (CSV/XLSX, any provider), ``coders`` (CODERS API table; the table
name and field mapping come from config because the transfer-capability tables have not
been checked yet). Register more with :func:`register_transfer` /
:func:`register_headroom`.

Config sketch::

    grid_capacity:
      transfer_paths:
        - adapter: table
          path: data/validation_data/BC/bchydro_ttc_2024.xlsx
          sheet: 0
          timezone: Etc/GMT+8          # timezone of the timestamps in the file
          columns: {timestamp: ..., path: ..., ttc_mw: ..., atc_mw: ...}
          fixed: {direction: export, atc_type: non-firm}
          source: BC Hydro historical transmission data
      node_headroom:
        - adapter: table
          path: data/validation_data/BC/node_headroom.csv
          columns: {node: substation, headroom_mw: available_mw}
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

TRANSFER_COLUMNS = ("path", "direction", "timestamp", "ttc_mw", "atc_mw", "atc_type", "source")
HEADROOM_COLUMNS = ("node", "headroom_mw", "voltage_kv", "as_of", "source")
_NUMERIC = {"ttc_mw", "atc_mw", "headroom_mw", "voltage_kv"}


class GridCapacityError(ValueError):
    pass


def _read_table(spec: Mapping[str, Any]) -> pd.DataFrame:
    path = Path(spec["path"])
    if not path.is_file():
        raise GridCapacityError(f"File not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=spec.get("sheet", 0))
    return pd.read_csv(path)


def _canonical(df: pd.DataFrame, spec: Mapping[str, Any], columns: tuple[str, ...]) -> pd.DataFrame:
    mapping = dict(spec.get("columns") or {})
    fixed = dict(spec.get("fixed") or {})
    out = pd.DataFrame(index=df.index)
    for name in columns:
        if name in mapping:
            if mapping[name] not in df:
                raise GridCapacityError(
                    f"{spec.get('path')}: column '{mapping[name]}' (for {name}) not in {list(df)}"
                )
            out[name] = df[mapping[name]]
        elif name in fixed:
            out[name] = fixed[name]
        elif name == "source":
            out[name] = spec.get("source", spec.get("adapter"))
        else:
            out[name] = pd.NA
    for c in _NUMERIC & set(columns):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if "timestamp" in columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        if ts.dt.tz is None:
            tz = spec.get("timezone")
            if tz is None:
                raise GridCapacityError(
                    f"{spec.get('path')}: timestamps carry no timezone; set 'timezone'"
                )
            ts = ts.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        out["timestamp"] = ts.dt.tz_convert("UTC")
    return out


def _coders(spec: Mapping[str, Any]) -> pd.DataFrame:
    """Fetch a CODERS table named in config, then map its columns."""
    import requests

    from RESource.coders import load_api_key

    if "table" not in spec:
        raise GridCapacityError("coders adapter: give the CODERS 'table' name")
    key, _ = load_api_key(spec.get("credentials_path", "credentials/coders_api.yaml"))
    if key is None:
        raise GridCapacityError("No CODERS API key found")
    url = f"{spec.get('url', 'http://api.sesit.ca').rstrip('/')}/{spec['table']}?key={key}"
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return pd.DataFrame(r.json())


def hour_ending_to_utc(dates: pd.Series, timezone: str) -> pd.Series:
    """UTC start of each hour for hourly rows given as local date + hour-ending label.

    Labels are not trusted across daylight-saving changes (BC Hydro files skip HE 2 on
    the spring day and repeat it in autumn). The k-th row of a local day (file order)
    is taken to end k hours after that day's local midnight, which is unambiguous.
    Raises when the result is not a continuous hourly series.
    """
    day = pd.to_datetime(dates, format="%m/%d/%Y", errors="raise")
    midnight = day.dt.tz_localize(timezone).dt.tz_convert("UTC")
    k = day.groupby(day).cumcount()  # 0-based position within the local day
    start = midnight + pd.to_timedelta(k, unit="h")
    steps = start.diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise GridCapacityError("hour-ending rows do not form a continuous hourly series")
    return start


def _bchydro_ttc(spec: Mapping[str, Any]) -> pd.DataFrame:
    """BC Hydro "Historical transmission data" TTC workbook (one path per file).

    Columns as published for 2025: Date (MM/DD/YYYY), HE (hour ending 1-24), Path, TTC,
    TRMu, Limit Code. Day lengths of 23 and 25 rows on the DST dates show local prevailing
    time; give it as ``timezone`` (America/Vancouver). The workbook states no unit; MW is
    assumed from the path ratings (record that). No ATC is published: ``atc_mw`` stays NaN.
    TTC minus TRMu is kept as ``ttc_less_trm_mw``, an upper bound on ATC, not ATC.
    """
    tz = spec.get("timezone")
    if tz is None:
        raise GridCapacityError("bchydro_ttc: set 'timezone' (local prevailing time)")
    raw = _read_table(spec)
    trm = next((c for c in raw.columns if str(c).startswith("TRM")), None)
    out = pd.DataFrame(
        {
            "timestamp": hour_ending_to_utc(raw["Date"], tz),
            "path": raw["Path"].astype(str),
            "ttc_mw": pd.to_numeric(raw["TTC"], errors="coerce"),
            "limit_code": raw.get("Limit Code"),
        }
    )
    if trm is not None:
        out["trm_mw"] = pd.to_numeric(raw[trm], errors="coerce")
        out["ttc_less_trm_mw"] = out["ttc_mw"] - out["trm_mw"]
    return out


TableReader = Callable[[Mapping[str, Any]], pd.DataFrame]
_TRANSFER: dict[str, TableReader] = {
    "table": _read_table,
    "coders": _coders,
    "bchydro_ttc": _bchydro_ttc,
}
_HEADROOM: dict[str, TableReader] = {"table": _read_table, "coders": _coders}


def register_transfer(name: str, reader: TableReader) -> None:
    _TRANSFER[name] = reader


def register_headroom(name: str, reader: TableReader) -> None:
    _HEADROOM[name] = reader


def load_transfer(spec: Mapping[str, Any]) -> pd.DataFrame:
    reader = _TRANSFER.get(spec.get("adapter", "table"))
    if reader is None:
        raise GridCapacityError(f"Unknown transfer adapter {spec.get('adapter')}")
    return _canonical(reader(spec), spec, TRANSFER_COLUMNS).dropna(subset=["timestamp"])


def load_headroom(spec: Mapping[str, Any]) -> pd.DataFrame:
    reader = _HEADROOM.get(spec.get("adapter", "table"))
    if reader is None:
        raise GridCapacityError(f"Unknown headroom adapter {spec.get('adapter')}")
    return _canonical(reader(spec), spec, HEADROOM_COLUMNS)


def path_summary(
    transfer: pd.DataFrame, by: tuple[str, ...] = ("path", "direction")
) -> pd.DataFrame:
    """Per path and direction: hours, TTC and ATC percentiles, share of hours with ATC <= 0."""

    def q(s: pd.Series, p: float) -> float:
        return float(s.quantile(p)) if s.notna().any() else np.nan

    rows = []
    for key, g in transfer.groupby(list(by), dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "n_hours": int(len(g)),
                "start_utc": g["timestamp"].min(),
                "end_utc": g["timestamp"].max(),
                "ttc_p05_mw": q(g["ttc_mw"], 0.05),
                "ttc_p50_mw": q(g["ttc_mw"], 0.5),
                "ttc_p95_mw": q(g["ttc_mw"], 0.95),
                "atc_p05_mw": q(g["atc_mw"], 0.05),
                "atc_p50_mw": q(g["atc_mw"], 0.5),
                "share_hours_atc_le_0": float((g["atc_mw"] <= 0).mean())
                if g["atc_mw"].notna().any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def coincident_atc(
    transfer: pd.DataFrame, profile: pd.Series, path: str, direction: str
) -> pd.DataFrame:
    """Hourly ATC on one path beside a generation profile (MW), both on UTC hours.

    Use it to ask: in the hours this resource produces, how much could leave the region?
    The profile index must be tz-aware.
    """
    if profile.index.tz is None:
        raise GridCapacityError("profile index must be tz-aware")
    t = transfer[(transfer["path"] == path) & (transfer["direction"] == direction)]
    atc = t.set_index("timestamp")["atc_mw"].sort_index()
    atc = atc[~atc.index.duplicated()]
    p = profile.tz_convert("UTC")
    df = pd.DataFrame({"generation_mw": p, "atc_mw": atc.reindex(p.index)})
    df["exportable_mw"] = np.fmin(df["generation_mw"], df["atc_mw"].clip(lower=0))
    return df


def attach_headroom(
    targets: gpd.GeoDataFrame,
    headroom: pd.DataFrame,
    target_key: str = "name",
    normalise: Callable[[str], str] = lambda s: str(s).strip().upper(),
) -> gpd.GeoDataFrame:
    """Add ``headroom_mw`` (NaN = unknown) to routing targets by node name.

    Unmatched nodes stay NaN: unknown headroom is not zero headroom.
    """
    out = targets.copy()
    if target_key not in out:
        out["headroom_mw"] = np.nan
        return out
    h = headroom.dropna(subset=["node"]).copy()
    h["_k"] = h["node"].map(normalise)
    h = h.groupby("_k")["headroom_mw"].min()  # several studies: keep the tightest
    out["headroom_mw"] = out[target_key].map(normalise).map(h)
    return out


def filter_by_headroom(
    targets: gpd.GeoDataFrame, required_mw: float, keep_unknown: bool = True
) -> gpd.GeoDataFrame:
    """Drop targets whose known headroom is below ``required_mw``.

    Lines rarely have a nodal headroom; with ``keep_unknown`` they (and unmatched
    substations) stay eligible, and the run metadata records how many were unknown.
    """
    hr = targets.get("headroom_mw", pd.Series(np.nan, index=targets.index))
    ok = hr >= required_mw
    if keep_unknown:
        ok |= hr.isna()
    return targets[ok]

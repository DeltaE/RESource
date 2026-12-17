"""Adapters that read datasets of built wind and solar plants into one schema.

Every adapter returns a GeoDataFrame in EPSG:4326 with these columns (missing values stay
empty; nothing is filled in):

==============  ======================================================================
column          meaning
==============  ======================================================================
source          adapter label, e.g. ``grw``
source_id       the record's id in its source (text), or the row number if none
technology      ``wind`` or ``solar``
capacity_mw     nameplate capacity in MW, if the source gives one
area_m2         footprint area in m², if the source gives one (or it is a polygon)
first_seen      first date the source records the plant (text, ISO date), if given
status          source status label, if given
geometry        point (turbine, plant centroid) or polygon (solar footprint)
==============  ======================================================================

Field names are **never assumed**. Each adapter takes a ``columns`` mapping from the
canonical name to the source's column name. Presets list only what has been checked:

* ``grw`` (Microsoft Global Renewables Watch v1.0, MIT licence; solar polygons, wind
  points): fields checked against the release files on 2026-12-16 (see the adapter).
* ``tz_sam`` (TransitionZero Solar Asset Mapper, Zenodo 10.5281/zenodo.11368204): no
  field name has been checked yet; give the full mapping.
* ``existing_plants``: the project's own CSV format (:mod:`RESource.existing_plants`).

Register a new source with :func:`register`. A config entry looks like::

    validation:
      installations:
        - adapter: grw
          path: data/validation_data/GRW/solar.gpkg      # local file; never downloaded here
          technology: solar
          # columns: {...}                               # extra mappings, if any
          licence: MIT
          retrieved: 2026-12-16
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

CRS = "EPSG:4326"
CANONICAL = (
    "source",
    "source_id",
    "technology",
    "capacity_mw",
    "area_m2",
    "first_seen",
    "status",
)
TECHNOLOGIES = ("wind", "solar")
_TECH_WORDS = {
    "wind": "wind",
    "onshore wind": "wind",
    "wind turbine": "wind",
    "wind_ons": "wind",  # CODERS / BC_generators gen_type
    "solar_pv": "solar",
    "solar": "solar",
    "pv": "solar",
    "solar pv": "solar",
    "photovoltaic": "solar",
}


class InstallationSourceError(ValueError):
    """An installation dataset is missing, unreadable or lacks a mapped column."""


@dataclass
class SourceSpec:
    """One installation dataset as written in the config."""

    adapter: str
    path: str
    technology: str | None = None  # fixed technology for single-technology files
    columns: dict[str, str] = field(default_factory=dict)  # canonical -> source column
    layer: str | None = None  # GeoPackage layer, if the file has several
    label: str | None = None  # overrides the adapter name in the ``source`` column
    meta: dict[str, Any] = field(default_factory=dict)  # licence, url, retrieved, ...

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> SourceSpec:
        known = {"adapter", "path", "technology", "columns", "layer", "label"}
        return cls(
            adapter=str(m["adapter"]),
            path=str(m["path"]),
            technology=m.get("technology"),
            columns=dict(m.get("columns") or {}),
            layer=m.get("layer"),
            label=m.get("label"),
            meta={k: v for k, v in m.items() if k not in known},
        )


def normalise_technology(value: object) -> str | None:
    """Map a source technology label to ``wind``/``solar``; unknown labels give None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return _TECH_WORDS.get(str(value).strip().lower())


def _read_any(path: Path, layer: str | None) -> gpd.GeoDataFrame:
    if not path.is_file():
        raise InstallationSourceError(f"Installation dataset not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str)
        cols = {c.lower(): c for c in df.columns}
        lat = next((cols[c] for c in ("latitude", "lat") if c in cols), None)
        lon = next((cols[c] for c in ("longitude", "lon", "lng") if c in cols), None)
        if lat is None or lon is None:
            raise InstallationSourceError(f"{path}: a CSV needs latitude and longitude columns")
        return gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(pd.to_numeric(df[lon]), pd.to_numeric(df[lat])),
            crs=CRS,
        )
    gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    if gdf.crs is None:
        raise InstallationSourceError(f"{path}: no CRS recorded; refusing to guess one")
    return gdf.to_crs(CRS)


def _column(gdf: pd.DataFrame, spec: SourceSpec, name: str) -> pd.Series:
    src = spec.columns.get(name)
    if src is None:
        return pd.Series(pd.NA, index=gdf.index, dtype=object)
    if src not in gdf.columns:
        raise InstallationSourceError(
            f"{spec.path}: column '{src}' (mapped to {name}) not in {list(gdf.columns)}"
        )
    return gdf[src]


def _as_text(s: pd.Series) -> pd.Series:
    """Text column; whole-number floats (years read as 2020.0) lose the '.0'."""
    num = pd.to_numeric(s, errors="coerce")
    if s.notna().any() and num.notna().sum() == s.notna().sum() and (num.dropna() % 1 == 0).all():
        return num.astype("Int64").astype("string")
    return s.astype("string")


def table_adapter(spec: SourceSpec) -> gpd.GeoDataFrame:
    """Generic adapter: any vector file or CSV plus an explicit column mapping."""
    gdf = _read_any(Path(spec.path), spec.layer)
    if spec.technology is not None:
        tech = normalise_technology(spec.technology)
        if tech is None:
            raise InstallationSourceError(f"Unknown technology '{spec.technology}'")
        technology = pd.Series(tech, index=gdf.index)
    elif "technology" in spec.columns:
        technology = _column(gdf, spec, "technology").map(normalise_technology)
    else:
        raise InstallationSourceError(
            f"{spec.path}: give 'technology' for the file or map a technology column"
        )
    ids = _column(gdf, spec, "source_id")
    if "source_id" not in spec.columns:
        ids = pd.Series(gdf.index.astype(str), index=gdf.index)
    area = pd.to_numeric(_column(gdf, spec, "area_m2"), errors="coerce")
    if "area_m2" not in spec.columns:  # polygon footprint: measure it on an equal-area CRS
        is_poly = gdf.geom_type.isin(["Polygon", "MultiPolygon"])
        if is_poly.any():
            area = area.astype(float)
            area[is_poly] = gdf[is_poly].to_crs("EPSG:6933").area  # World Cylindrical Eq. Area
    out = gpd.GeoDataFrame(
        {
            "source": spec.label or spec.adapter,
            "source_id": ids.astype(str),
            "technology": technology,
            "capacity_mw": pd.to_numeric(_column(gdf, spec, "capacity_mw"), errors="coerce"),
            "area_m2": area,
            "first_seen": _as_text(_column(gdf, spec, "first_seen")),
            "status": _column(gdf, spec, "status").astype("string"),
        },
        geometry=gdf.geometry.to_numpy(),
        crs=CRS,
    )
    dropped = out["technology"].isna().sum()
    out = out[out["technology"].notna() & out.geometry.notna()].reset_index(drop=True)
    out.attrs.update({"path": spec.path, "n_dropped_unknown_technology": int(dropped), **spec.meta})
    return out


def grw_adapter(spec: SourceSpec) -> gpd.GeoDataFrame:
    """Global Renewables Watch v1.0 release file (one technology per file).

    Checked against ``{solar,wind}_all_2024q2_v1.gpkg`` (release v1.0, 2025-10-01) on
    2026-12-16: EPSG:3857; no capacity or id field; ``construction_year`` is mapped to
    ``first_seen``. A first year of 2017 means "seen in 2017Q4, the first quarter
    covered", so the plant may be older. The solar ``area`` field is true m²: for the
    25 BC polygons its sum (0.907 km²) equals the EPSG:6933 area, while the planar
    EPSG:3857 area is 2.24 km².
    """
    if spec.technology is None:
        raise InstallationSourceError("GRW files hold one technology: set technology")
    cols = {"first_seen": "construction_year"}
    if normalise_technology(spec.technology) == "solar":
        cols["area_m2"] = "area"
    return table_adapter(SourceSpec(**{**spec.__dict__, "columns": {**cols, **spec.columns}}))


def existing_plants_adapter(spec: SourceSpec) -> gpd.GeoDataFrame:
    """The project's own plant CSV (see :mod:`RESource.existing_plants`)."""
    from RESource.existing_plants import read_plants

    p = read_plants(spec.path)
    gdf = p.rename(columns={"capacity_MW": "capacity"})
    cols = {"technology": "technology", "capacity_mw": "capacity", "status": "status"}
    if "name" in gdf:
        cols["source_id"] = "name"
    spec2 = SourceSpec(**{**spec.__dict__, "columns": {**cols, **spec.columns}})
    out = _from_frame(gdf, spec2)
    out.attrs.update({"path": spec.path, **spec.meta})
    return out


def _from_frame(gdf: gpd.GeoDataFrame, spec: SourceSpec) -> gpd.GeoDataFrame:
    technology = _column(gdf, spec, "technology").map(normalise_technology)
    return (
        gpd.GeoDataFrame(
            {
                "source": spec.label or spec.adapter,
                "source_id": _column(gdf, spec, "source_id")
                .astype("string")
                .fillna(pd.Series(gdf.index.astype(str), index=gdf.index)),
                "technology": technology,
                "capacity_mw": pd.to_numeric(_column(gdf, spec, "capacity_mw"), errors="coerce"),
                "area_m2": pd.to_numeric(_column(gdf, spec, "area_m2"), errors="coerce"),
                "first_seen": _column(gdf, spec, "first_seen").astype("string"),
                "status": _column(gdf, spec, "status").astype("string"),
            },
            geometry=gdf.to_crs(CRS).geometry.to_numpy(),
            crs=CRS,
        )
        .loc[lambda d: d["technology"].notna()]
        .reset_index(drop=True)
    )


Adapter = Callable[[SourceSpec], gpd.GeoDataFrame]
_REGISTRY: dict[str, Adapter] = {
    "table": table_adapter,
    "grw": grw_adapter,
    "tz_sam": table_adapter,  # solar only; mapping must be given in full
    "existing_plants": existing_plants_adapter,
}


def register(name: str, adapter: Adapter) -> None:
    """Add an adapter for a new dataset (e.g. a national register)."""
    _REGISTRY[name] = adapter


def adapters() -> list[str]:
    return sorted(_REGISTRY)


def load(spec: SourceSpec | Mapping[str, Any]) -> gpd.GeoDataFrame:
    """Read one dataset through its adapter."""
    if not isinstance(spec, SourceSpec):
        spec = SourceSpec.from_mapping(spec)
    if spec.adapter not in _REGISTRY:
        raise InstallationSourceError(f"Unknown adapter '{spec.adapter}'; known: {adapters()}")
    return _REGISTRY[spec.adapter](spec)


def load_all(specs: list[SourceSpec | Mapping[str, Any]]) -> gpd.GeoDataFrame:
    """Read several datasets and stack them; each keeps its ``source`` label."""
    frames = [load(s) for s in specs]
    if not frames:
        return gpd.GeoDataFrame(columns=[*CANONICAL, "geometry"], geometry="geometry", crs=CRS)
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=CRS)

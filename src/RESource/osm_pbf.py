"""Read tagged OpenStreetMap features from a local extract (``.osm.pbf`` or ``.osm``).

This is the offline alternative to the Overpass API used by :mod:`RESource.osm`.
It uses the GDAL OSM driver through ``pyogrio`` (already a dependency), so no new
package is needed.

Output contract (matches what ``osmnx.features_from_place`` gives after a GeoJSON
round trip, which downstream code relies on):

* ``element``: ``"node"``, ``"way"`` or ``"relation"``
* ``id``: OSM id (int)
* ``<tag key>``: the matched tag value (e.g. ``power="line"``)
* ``name``: OSM name (may be null)
* ``geometry`` in EPSG:4326

Features are kept when they intersect the boundary (they are not clipped), which is
the same rule Overpass/osmnx apply for ``features_from_place``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio

OSM_SOURCES: tuple[str, ...] = ("overpass", "pbf")
DEFAULT_OSM_SOURCE = "overpass"

# GDAL OSM driver layers and the OSM element type of their ``osm_id``.
_LAYERS: tuple[str, ...] = ("points", "lines", "multilinestrings", "multipolygons")
_HSTORE_PAIR = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')

TagValues = Sequence[str] | bool


class OSMSourceError(RuntimeError):
    """Raised when OSM features cannot be read from the configured source."""


def validate_osm_config(osm_cfg: Mapping[str, Any]) -> str:
    """Validate ``infrastructure.OSM`` source keys and return the source name.

    Raises:
        ValueError: unknown ``source`` or missing ``pbf_path`` when ``source: pbf``.
    """
    source = osm_cfg.get("source", DEFAULT_OSM_SOURCE)
    if source not in OSM_SOURCES:
        raise ValueError(f"infrastructure.OSM.source must be one of {OSM_SOURCES}, got {source!r}")
    if source == "pbf" and not osm_cfg.get("pbf_path"):
        raise ValueError(
            "infrastructure.OSM.source is 'pbf' but infrastructure.OSM.pbf_path is not set"
        )
    return source


@lru_cache(maxsize=8)
def snapshot_id(pbf_path: Path) -> str:
    """Return ``<stem>_<sha256[:12]>`` identifying one extract file (memoised)."""
    digest = hashlib.sha256()
    with Path(pbf_path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    stem = Path(pbf_path).name.split(".")[0]
    return f"{stem}_{digest.hexdigest()[:12]}"


def parse_other_tags(value: object) -> dict[str, str]:
    """Parse the GDAL ``other_tags`` hstore string into a dict (null/NaN -> {})."""
    if not isinstance(value, str) or not value:
        return {}
    return {k.replace('\\"', '"'): v.replace('\\"', '"') for k, v in _HSTORE_PAIR.findall(value)}


def _sql_str(text: str) -> str:
    return text.replace("'", "''")


def build_where(layer_fields: Sequence[str], key: str, values: TagValues) -> str:
    """Build an OGR SQL attribute filter selecting features with ``key`` in ``values``.

    The key is matched on its own column when the layer has one, otherwise inside
    ``other_tags`` (``"key"=>"value"``). ``values=True`` matches any value.
    """
    clauses: list[str] = []
    in_column = key in layer_fields
    if values is True:
        if in_column:
            clauses.append(f'"{key}" IS NOT NULL')
        if "other_tags" in layer_fields:
            clauses.append(f"other_tags LIKE '%\"{_sql_str(key)}\"=>%'")
    else:
        vals = [str(v) for v in values]
        if not vals:
            raise ValueError(f"No tag values given for OSM key {key!r}")
        if in_column:
            quoted = ", ".join(f"'{_sql_str(v)}'" for v in vals)
            clauses.append(f'"{key}" IN ({quoted})')
        if "other_tags" in layer_fields:
            clauses.extend(
                f'other_tags LIKE \'%"{_sql_str(key)}"=>"{_sql_str(v)}"%\'' for v in vals
            )
    return " OR ".join(clauses)


def _element_and_id(layer: str, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    if layer == "points":
        return pd.Series("node", index=df.index), df["osm_id"]
    if layer == "lines":
        return pd.Series("way", index=df.index), df["osm_id"]
    if layer == "multilinestrings":
        return pd.Series("relation", index=df.index), df["osm_id"]
    way_id = df["osm_way_id"] if "osm_way_id" in df else pd.Series(None, index=df.index)
    is_way = way_id.notna()
    element = pd.Series("relation", index=df.index).where(~is_way, "way")
    return element, way_id.where(is_way, df["osm_id"])


def read_pbf_features(
    pbf_path: str | Path,
    key: str,
    values: TagValues,
    boundary: gpd.GeoDataFrame | gpd.GeoSeries,
) -> gpd.GeoDataFrame:
    """Return features tagged ``key in values`` that intersect ``boundary``.

    Args:
        pbf_path: local ``.osm.pbf`` (or ``.osm`` XML) extract.
        key: OSM tag key, e.g. ``"aeroway"``.
        values: accepted tag values, or ``True`` for any value.
        boundary: region polygon(s); any CRS.

    Returns:
        GeoDataFrame in EPSG:4326 with columns ``element, id, <key>, name, geometry``.
        It may be empty; the caller decides whether that is acceptable.

    Raises:
        OSMSourceError: the extract is missing or cannot be read.
    """
    path = Path(pbf_path)
    if not path.is_file():
        raise OSMSourceError(
            f"OSM extract not found: {path}. Download it (see infrastructure.OSM.pbf_path) "
            "or set infrastructure.OSM.source: overpass."
        )
    region = boundary.to_crs(4326).union_all()
    bbox = tuple(region.bounds)

    frames: list[gpd.GeoDataFrame] = []
    try:
        for layer in _LAYERS:
            fields = list(pyogrio.read_info(path, layer=layer)["fields"])
            where = build_where(fields, key, values)
            if not where:
                continue
            gdf = pyogrio.read_dataframe(path, layer=layer, where=where, bbox=bbox)
            if gdf.empty:
                continue
            tags = gdf["other_tags"].map(parse_other_tags) if "other_tags" in gdf else None
            tag_val = gdf[key] if key in gdf else pd.Series(None, index=gdf.index, dtype=object)
            if tags is not None:
                tag_val = tag_val.fillna(tags.map(lambda t: t.get(key)))
            element, osm_id = _element_and_id(layer, gdf)
            frames.append(
                gpd.GeoDataFrame(
                    {
                        "element": element,
                        "id": pd.to_numeric(osm_id).astype("int64"),
                        key: tag_val,
                        "name": gdf["name"] if "name" in gdf else None,
                    },
                    geometry=gdf.geometry,
                    crs=gdf.crs or 4326,
                )
            )
    except pyogrio.errors.DataSourceError as exc:  # unreadable/corrupt file
        raise OSMSourceError(f"Cannot read OSM extract {path}: {exc}") from exc

    columns = ["element", "id", key, "name", "geometry"]
    if not frames:
        return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=4326)
    out = pd.concat(frames, ignore_index=True).to_crs(4326)
    if values is not True:  # exact post-filter: LIKE is only a prefilter
        out = out[out[key].isin([str(v) for v in values])]
    out = out[out.intersects(region)]
    return gpd.GeoDataFrame(out[columns].reset_index(drop=True), geometry="geometry", crs=4326)

"""Crown land tenures (BC TANTALIS) and their overlap with RESource cells and clusters.

Source: DataBC WFS layer ``WHSE_TANTALIS.TA_CROWN_TENURES_SVW`` ("TANTALIS - Crown
Tenures"), Open Government Licence - British Columbia. It holds *current* Land Act
tenures and accepted applications only. Expired, cancelled or withdrawn investigative
licences are not in it, so it cannot show where developers looked in the past.

Field names and values were checked against the live service on 2026-12-16:

* ``TENURE_SUBTYPE == "INVESTIGATIVE LICENCE"``: the investigative use licence (IUL),
  formerly the "investigative use permit" (IUP).
* ``TENURE_PURPOSE``: ``WINDPOWER``, ``SOLAR POWER``, ``WATERPOWER``, ``OCEAN ENERGY``.
* ``TENURE_STAGE``: ``TENURE`` (issued) or ``APPLICATION``; ``TENURE_STATUS`` gives
  e.g. ``DISPOSITION IN GOOD STANDING``, ``ACCEPTED``, ``OFFERED``.
* ``TENURE_SUBPURPOSE``: ``INVESTIGATIVE PHASE``, ``INVESTIGATIVE AND MONITORING PHASE``.

Geometry is requested in BC Albers (EPSG:3005), where areas are computed.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Iterable

import geopandas as gpd
import pandas as pd

WFS_URL = "https://openmaps.gov.bc.ca/geo/pub/wfs"
LAYER = "pub:WHSE_TANTALIS.TA_CROWN_TENURES_SVW"
CRS = "EPSG:3005"
IUL_SUBTYPE = "INVESTIGATIVE LICENCE"
FIELDS = (
    "CROWN_LANDS_FILE",
    "TENURE_STAGE",
    "TENURE_STATUS",
    "TENURE_TYPE",
    "TENURE_SUBTYPE",
    "TENURE_PURPOSE",
    "TENURE_SUBPURPOSE",
    "TENURE_EXPIRY",
    "TENURE_LOCATION",
    "TENURE_AREA_IN_HECTARES",
    "RESPONSIBLE_BUSINESS_UNIT",
)


def iul_filter(purposes: Iterable[str] = ("WINDPOWER",)) -> str:
    """CQL filter for investigative licences with the given purposes."""
    quoted = ",".join(f"'{p}'" for p in purposes)
    return f"TENURE_SUBTYPE = '{IUL_SUBTYPE}' AND TENURE_PURPOSE IN ({quoted})"


def fetch(cql: str, page: int = 1000, timeout: int = 120) -> gpd.GeoDataFrame:
    """Download tenures matching ``cql`` from the DataBC WFS, in EPSG:3005.

    Pages through the service with ``startIndex`` sorted by ``OBJECTID``.
    """
    frames, start = [], 0
    while True:
        query = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeName": LAYER,
            "outputFormat": "json",
            "srsName": CRS,
            "propertyName": ",".join((*FIELDS, "SHAPE")),
            "CQL_FILTER": cql,
            "sortBy": "OBJECTID",
            "count": str(page),
            "startIndex": str(start),
        }
        url = f"{WFS_URL}?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (fixed https host)
            data = json.load(r)
        feats = data.get("features", [])
        if feats:
            frames.append(gpd.GeoDataFrame.from_features(feats, crs=CRS))
        if len(feats) < page:
            break
        start += page
    if not frames:
        return gpd.GeoDataFrame(columns=[*FIELDS, "geometry"], geometry="geometry", crs=CRS)
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=CRS)


def overlap(
    zones: gpd.GeoDataFrame,
    tenures: gpd.GeoDataFrame,
    crs: str = CRS,
    file_col: str = "CROWN_LANDS_FILE",
) -> pd.DataFrame:
    """Overlap of each zone (cell or cluster) with a set of tenures.

    Overlapping tenures are dissolved first, so shared ground is counted once.

    Returns one row per zone (same index as ``zones``) with ``zone_km2``,
    ``tenure_km2`` (area of the zone under any tenure), ``share`` (0-1),
    ``n_tenures`` and ``files`` (sorted, ``;``-joined).
    """
    z = zones.to_crs(crs)
    t = tenures.to_crs(crs)
    out = pd.DataFrame(index=z.index)
    out["zone_km2"] = z.geometry.area / 1e6
    out["tenure_km2"] = 0.0
    out["share"] = 0.0
    out["n_tenures"] = 0
    out["files"] = ""
    if t.empty:
        return out
    zz = z[["geometry"]].rename_axis("_zone").reset_index()
    hits = gpd.sjoin(zz, t[[file_col, "geometry"]], predicate="intersects", how="inner")
    t_union = t.geometry
    for zid, grp in hits.groupby("_zone"):
        geom = z.geometry.loc[zid]
        idx = grp["index_right"].unique()
        covered = t_union.loc[idx].union_all().intersection(geom)
        files = sorted({str(f) for f in t.loc[idx, file_col]})
        out.loc[zid, "tenure_km2"] = covered.area / 1e6
        out.loc[zid, "n_tenures"] = len(idx)
        out.loc[zid, "files"] = ";".join(files)
    out["share"] = (out["tenure_km2"] / out["zone_km2"]).where(out["zone_km2"] > 0, 0.0)
    return out

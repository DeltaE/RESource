"""Access-road distance for every store cell: how far is a site from a usable road?

Road networks come from adapters that all return a GeoDataFrame in EPSG:4326 with the
columns ``source, road_class, geometry``:

* ``osm_pbf``: a local, dated ``.osm.pbf`` extract (global default; reproducible).
* ``osm_overpass``: live Overpass query via osmnx (convenient, not reproducible: record
  the retrieval date).
* ``table``: any local vector file (e.g. a national road network) with a
  ``class_column`` mapped to road classes.

Which classes count as usable for construction traffic is an **analyst assumption**
(:data:`ANALYST_OSM_USABLE`); tracks and paths are left out by default because their
condition is unknown. Override it per study.

Two distances are produced per cell, both from the cell centroid:

* ``road_straight_km``: straight line to the nearest usable road;
* ``road_routed_km`` / ``road_cost_equiv_km`` (optional): least-cost path over the
  :mod:`RESource.grid_routing` friction surface, so the same land-cover and slope terms
  apply to roads as to spur lines.

``road_cost_musd`` is added only when ``cost_musd_per_km`` is given; there is no default
cost.

Usage::

    uv run python -m RESource.access_roads STORE.h5 --adapter osm_pbf \
        --path data/downloaded_data/OSM/british-columbia-latest.osm.pbf \
        --crs EPSG:3005 --out DIR [--landcover LC.tif]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

CRS = "EPSG:4326"

# OSM highway=* values treated as usable for construction access. ANALYST ASSUMPTION.
ANALYST_OSM_USABLE: tuple[str, ...] = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
)


@dataclass
class RoadSpec:
    adapter: str  # osm_pbf | osm_overpass | table
    path: str | None = None
    usable_classes: tuple[str, ...] = ANALYST_OSM_USABLE
    class_column: str | None = None  # table adapter: column holding the road class
    layer: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> RoadSpec:
        known = {"adapter", "path", "usable_classes", "class_column", "layer"}
        return cls(
            adapter=m["adapter"],
            path=m.get("path"),
            usable_classes=tuple(m.get("usable_classes") or ANALYST_OSM_USABLE),
            class_column=m.get("class_column"),
            layer=m.get("layer"),
            meta={k: v for k, v in m.items() if k not in known},
        )


def _osm_pbf(spec: RoadSpec, boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    from RESource.osm_pbf import read_pbf_features

    g = read_pbf_features(spec.path, "highway", list(spec.usable_classes), boundary)
    return gpd.GeoDataFrame(
        {"source": "osm_pbf", "road_class": g["highway"]}, geometry=g.geometry, crs=CRS
    )


def _osm_overpass(spec: RoadSpec, boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    import osmnx as ox

    poly = boundary.to_crs(CRS).union_all()
    g = ox.features_from_polygon(poly, tags={"highway": list(spec.usable_classes)})
    g = g[g.geom_type.isin(["LineString", "MultiLineString"])]
    return gpd.GeoDataFrame(
        {"source": "osm_overpass", "road_class": g["highway"].astype(str).to_numpy()},
        geometry=g.geometry.to_numpy(),
        crs=CRS,
    )


def _table(spec: RoadSpec, boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not spec.path or not Path(spec.path).is_file():
        raise FileNotFoundError(f"Road file not found: {spec.path}")
    g = gpd.read_file(spec.path, layer=spec.layer) if spec.layer else gpd.read_file(spec.path)
    if g.crs is None:
        raise ValueError(f"{spec.path}: no CRS recorded; refusing to guess one")
    g = g.to_crs(CRS)
    g = g[g.intersects(boundary.to_crs(CRS).union_all())]
    if spec.class_column:
        if spec.class_column not in g:
            raise KeyError(f"{spec.path}: no column '{spec.class_column}'")
        cls = g[spec.class_column].astype(str)
        g = g[cls.isin(spec.usable_classes)]
        cls = cls[g.index]
    else:  # no class information: every road counts; recorded in the output
        cls = pd.Series("unclassified_source", index=g.index)
    return gpd.GeoDataFrame(
        {"source": spec.meta.get("label", "table"), "road_class": cls.to_numpy()},
        geometry=g.geometry.to_numpy(),
        crs=CRS,
    )


RoadAdapter = Callable[[RoadSpec, gpd.GeoDataFrame], gpd.GeoDataFrame]
_REGISTRY: dict[str, RoadAdapter] = {
    "osm_pbf": _osm_pbf,
    "osm_overpass": _osm_overpass,
    "table": _table,
}


def register(name: str, adapter: RoadAdapter) -> None:
    _REGISTRY[name] = adapter


def load_roads(spec: RoadSpec | Mapping[str, Any], boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not isinstance(spec, RoadSpec):
        spec = RoadSpec.from_mapping(spec)
    if spec.adapter not in _REGISTRY:
        raise KeyError(f"Unknown road adapter '{spec.adapter}'; known: {sorted(_REGISTRY)}")
    return _REGISTRY[spec.adapter](spec, boundary)


def _centroids(cells: pd.DataFrame) -> gpd.GeoSeries:
    return gpd.GeoSeries(
        [Point(x, y) for x, y in zip(cells["x"], cells["y"], strict=True)],
        index=cells.index,
        crs=CRS,
    )


def straight_distance(cells: pd.DataFrame, roads: gpd.GeoDataFrame, crs: str) -> pd.DataFrame:
    """Nearest usable road per cell centroid (km) and its class, measured in ``crs``."""
    if roads.empty:
        return pd.DataFrame({"road_straight_km": np.nan, "road_class": pd.NA}, index=cells.index)
    pts = gpd.GeoDataFrame(geometry=_centroids(cells)).to_crs(crs)
    j = gpd.sjoin_nearest(pts, roads.to_crs(crs)[["road_class", "geometry"]], distance_col="d_m")
    j = j[~j.index.duplicated()]
    return pd.DataFrame(
        {"road_straight_km": j["d_m"] / 1000, "road_class": j["road_class"]}, index=cells.index
    )


def routed_distance(
    cells: pd.DataFrame, roads: gpd.GeoDataFrame, surface, res: float
) -> pd.DataFrame:
    """Least-cost path from each centroid to the road network on a friction surface."""
    from rasterio import features

    from RESource.grid_routing import _snap, route_field, trace

    r = roads.to_crs(surface.crs)
    seeds = features.rasterize(
        ((g, 1) for g in r.geometry if g is not None),
        out_shape=surface.shape,
        transform=surface.transform,
        fill=0,
        all_touched=True,
        dtype="int32",
    )
    f = route_field(surface, seeds, res)
    pts = _centroids(cells).to_crs(surface.crs)
    inv = ~surface.transform
    cr = np.array([inv * (p.x, p.y) for p in pts])
    sr, sc, snap_px = _snap(surface, np.floor(cr[:, 1]).astype(int), np.floor(cr[:, 0]).astype(int))
    w = surface.shape[1]
    start = sr * w + sc
    length = []
    for s, sp in zip(start, snap_px, strict=True):
        if not np.isfinite(f.cost_m[s]):
            length.append(np.nan)
            continue
        pr, pc = np.divmod(np.array(trace(f.predecessors, int(s))), w)
        length.append((np.hypot(np.diff(pr), np.diff(pc)).sum() + sp) * res / 1000)
    return pd.DataFrame(
        {
            "road_routed_km": length,
            "road_cost_equiv_km": f.cost_m[start] / 1000 + snap_px * res / 1000,
        },
        index=cells.index,
    )


def access_table(
    cells: pd.DataFrame,
    roads: gpd.GeoDataFrame,
    crs: str,
    surface=None,
    res: float | None = None,
    cost_musd_per_km: float | None = None,
) -> pd.DataFrame:
    out = straight_distance(cells, roads, crs)
    if surface is not None and not roads.empty:
        out = out.join(routed_distance(cells, roads, surface, res))
        out["road_routed_km"] = np.fmax(out["road_routed_km"], out["road_straight_km"])
    if cost_musd_per_km is not None:
        basis = (
            out["road_cost_equiv_km"] if "road_cost_equiv_km" in out else out["road_straight_km"]
        )
        out["road_cost_musd"] = basis * cost_musd_per_km
    return out


def run(
    store: Path,
    spec: RoadSpec,
    crs: str,
    out_dir: Path,
    landcover: Path | None = None,
    routing_cfg=None,
    cost_musd_per_km: float | None = None,
) -> dict[str, Path]:
    from RESource.grid_routing import RoutingConfig, build_friction, read_store

    cells, _ = read_store(store)
    with pd.HDFStore(store, "r") as s:
        boundary = s["boundary"] if "/boundary" in s.keys() else None
    if boundary is not None:
        from RESource.grid_routing import _to_gdf

        boundary = _to_gdf(boundary)
    else:
        boundary = gpd.GeoDataFrame(geometry=[cells.union_all()], crs=CRS)
    roads = load_roads(spec, boundary)
    surface, res = None, None
    if landcover is not None:
        routing_cfg = routing_cfg or RoutingConfig()
        surface, res = build_friction(landcover, routing_cfg), routing_cfg.resolution_m
    table = access_table(cells, roads, crs, surface, res, cost_musd_per_km)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "table": out_dir / "access_roads_cells.csv",
        "roads": out_dir / "access_roads.gpkg",
        "meta": out_dir / "access_roads_meta.json",
    }
    table.to_csv(paths["table"])
    roads.to_file(paths["roads"], driver="GPKG")
    paths["meta"].write_text(
        json.dumps(
            {
                "store": str(store),
                "spec": asdict(spec),
                "distance_crs": crs,
                "landcover": str(landcover) if landcover else None,
                "n_roads": int(len(roads)),
                "road_classes": roads["road_class"].value_counts().to_dict(),
                "cost_musd_per_km": cost_musd_per_km,
                "assumptions": "Usable road classes are an analyst assumption.",
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--adapter", default="osm_pbf", choices=sorted(_REGISTRY))
    ap.add_argument("--path")
    ap.add_argument("--class-column")
    ap.add_argument("--crs", required=True, help="projected CRS for distances, e.g. EPSG:3005")
    ap.add_argument("--landcover", type=Path, help="land-cover raster for routed distance")
    ap.add_argument("--cost-musd-per-km", type=float)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    spec = RoadSpec(adapter=a.adapter, path=a.path, class_column=a.class_column)
    for k, p in run(a.store, spec, a.crs, a.out, a.landcover, None, a.cost_musd_per_km).items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()

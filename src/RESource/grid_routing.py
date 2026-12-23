"""Least-cost grid-connection routing on top of a finished RESource store.

The core workflow measures grid distance as a straight line from each ERA5 cell centroid
to the nearest point on the OSM transmission network (``nearest_station_distance_km``).
Real spur lines follow corridors: they avoid settlements, water and wetlands, and cost
more per km through forest. This add-on replaces the straight line with a least-cost
path over a friction surface and then recomputes, per cell,

* the grid feature the cheapest route reaches (which may differ from the nearest one),
* the routed line length (km) and the friction-weighted "cost-equivalent" length (km),
* the detour factor (routed length / straight-line length),
* the screening LCOE with the cost-equivalent length in place of the straight distance.

Method (state of practice for screening-level studies)
------------------------------------------------------
Accumulated-cost-surface routing on a raster graph: each pixel is a node linked to its
8 neighbours; an edge costs ``step length x mean friction of both pixels``. One
multi-source Dijkstra run, seeded at every pixel touched by an eligible grid feature,
gives every pixel its cheapest cost to the grid and the seed it reached. This is the
same accumulated-cost approach used by GIS "cost distance" tools and by renewable-zone
and transmission-siting screening studies. Friction values here come from CORINE
Land Cover classes and are **analyst assumptions**, registered in
``DEFAULT_CLC_FRICTION`` and in the study's assumption register; they are not sourced.

Limitations (recorded, not solved): no terrain slope term (no DEM in the WB6 data set);
routes cannot leave the country raster (cross-border connections are not considered);
the grid is OSM as stored in the run (no capacity or voltage-headroom check); the cell
is represented by its centroid, snapped to the nearest valid pixel when it falls on
nodata. Lengths are measured in EPSG:3035 (LAEA Europe), whose scale error is
small at WB6 latitudes.

Usage::

    uv run python -m RESource.grid_routing STORE.h5 --corine CLC_clipped.tif \
        --out notebooks/studies_WB6/outputs/grid_routing/MK

The store is read only. ``--write-store`` adds a ``routing/cells`` table and never
touches existing keys.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely import wkt
from shapely.geometry import LineString, Point

# CRS of CORINE, the default land cover. A run works in the CRS of its land-cover raster
# unless RoutingConfig.analysis_crs names another one (the pipeline passes CRS_meters).
ANALYSIS_CRS = "EPSG:3035"

# CORINE Land Cover 2018 raster grid codes (1-44, CLC nomenclature level 3) -> friction
# multiplier on the per-km line cost. ANALYST ASSUMPTIONS, chosen to express the usual
# routing preferences (open land cheapest, forest clearing dearer, settlements, wetlands
# and water strongly avoided). Replace with sourced values when available.
ANALYST_CLC_FRICTION: dict[int, float] = {
    1: 10.0,  # continuous urban fabric
    2: 3.0,  # discontinuous urban fabric
    3: 1.5,  # industrial or commercial units
    4: 1.0,  # road and rail networks (corridor)
    5: 3.0,  # port areas
    6: 10.0,  # airports
    7: 2.0,  # mineral extraction sites
    8: 2.0,  # dump sites
    9: 2.0,  # construction sites
    10: 3.0,  # green urban areas
    11: 3.0,  # sport and leisure facilities
    **{c: 1.0 for c in range(12, 23)},  # agricultural areas
    23: 1.5,  # broad-leaved forest
    24: 1.5,  # coniferous forest
    25: 1.5,  # mixed forest
    26: 1.0,  # natural grassland
    27: 1.2,  # moors and heathland
    28: 1.2,  # sclerophyllous vegetation
    29: 1.2,  # transitional woodland-shrub
    30: 2.0,  # beaches, dunes, sands
    31: 2.5,  # bare rocks
    32: 1.5,  # sparsely vegetated areas
    33: 1.2,  # burnt areas
    34: 10.0,  # glaciers and perpetual snow
    35: 4.0,  # inland marshes
    36: 4.0,  # peat bogs
    37: 4.0,  # salt marshes
    38: 4.0,  # salines
    39: 4.0,  # intertidal flats
    40: 5.0,  # water courses
    41: 5.0,  # water bodies
    42: 5.0,  # coastal lagoons
    43: 5.0,  # estuaries
    44: 20.0,  # sea and ocean
}


# Canada Land Cover 2020 (NRCan, 30 m, NALCMS classes) -> friction multiplier.
# ANALYST ASSUMPTIONS, mapped from ANALYST_CLC_FRICTION by class meaning. The single
# urban class (17) cannot separate dense from sparse built-up land, so it takes 3.
ANALYST_CAN_LC_FRICTION: dict[int, float] = {
    1: 1.5,  # temperate or sub-polar needleleaf forest
    2: 1.5,  # sub-polar taiga needleleaf forest
    5: 1.5,  # temperate or sub-polar broadleaf deciduous forest
    6: 1.5,  # mixed forest
    8: 1.2,  # temperate or sub-polar shrubland
    10: 1.0,  # temperate or sub-polar grassland
    11: 1.2,  # sub-polar or polar shrubland-lichen-moss
    12: 1.0,  # sub-polar or polar grassland-lichen-moss
    13: 1.5,  # sub-polar or polar barren-lichen-moss
    14: 4.0,  # wetland
    15: 1.0,  # cropland
    16: 2.5,  # barren land
    17: 3.0,  # urban and built-up
    18: 5.0,  # water
    19: 10.0,  # snow and ice
}


# ── Black & Veatch (2014) terrain cost multipliers ───────────────────────────
# Source: Black & Veatch, "Capital Costs for Transmission and Substations: Updated
# Recommendations for WECC Transmission Expansion Planning", B&V project 181374, 2014,
# Table 2-5 (WECC column; unchanged from the 2012 report):
#   desert 1.05, scrub/flat 1.00, farmland 1.00, forested 2.25, rolling hill (2-8 %
#   slope) 1.40, mountain (>8 % slope) 1.75, wetland 1.20, suburban 1.27, urban 1.59.
# Copy read: Missouri PSC filing of 4 April 2017 (efis.psc.mo.gov DocId 936076825).
# B&V has no class for open water, sea, glaciers/snow or airports; those keep the
# analyst values (marked "not B&V"). Slope classes need a DEM and are not applied.
BV_TERRAIN: dict[str, float] = {
    "desert": 1.05,
    "scrub_flat": 1.00,
    "farmland": 1.00,
    "forested": 2.25,
    "rolling_hill": 1.40,
    "mountain": 1.75,
    "wetland": 1.20,
    "suburban": 1.27,
    "urban": 1.59,
}
_B = BV_TERRAIN

# Open water: NREL reVX least-cost transmission, reVX/least_cost_xmission/config/constants.py,
# WATER_MULT = 10.0 for NLCD class 11 (github.com/NatLabRockies/reVX, commit c920d2a, read
# 22 Dec 2026). Applied to Canada Land Cover only; CORINE and WorldCover keep the analyst 5.
REVX_WATER_MULT = 10.0

# CORINE 2018 grid code -> B&V terrain type (mapping by class meaning: analyst choice)
BV_CLC_FRICTION: dict[int, float] = {
    1: _B["urban"],  # continuous urban fabric
    **{c: _B["suburban"] for c in (2, 3, 5, 7, 8, 9, 10, 11)},  # other built-up land
    4: _B["scrub_flat"],  # road and rail networks (corridor)
    6: ANALYST_CLC_FRICTION[6],  # airports: not B&V (avoided)
    **{c: _B["farmland"] for c in range(12, 23)},  # agricultural areas
    **{c: _B["forested"] for c in (23, 24, 25)},  # forests
    **{c: _B["scrub_flat"] for c in (26, 27, 28, 29, 33)},  # grass, heath, shrub, burnt
    **{c: _B["desert"] for c in (30, 31, 32)},  # sand, bare rock, sparse vegetation
    34: ANALYST_CLC_FRICTION[34],  # glaciers: not B&V
    **{c: _B["wetland"] for c in range(35, 40)},  # wetlands
    **{c: ANALYST_CLC_FRICTION[c] for c in range(40, 45)},  # water, sea: not B&V
}

# Canada Land Cover 2020 class -> B&V terrain type (analyst mapping). The single urban
# class 17 takes the B&V urban value.
BV_CAN_LC_FRICTION: dict[int, float] = {
    **{c: _B["forested"] for c in (1, 2, 5, 6)},
    **{c: _B["scrub_flat"] for c in (8, 10, 11, 12, 13)},
    14: _B["wetland"],
    15: _B["farmland"],
    16: _B["desert"],  # barren land
    17: _B["urban"],
    18: REVX_WATER_MULT,  # water: not B&V; NREL reVX value
    19: ANALYST_CAN_LC_FRICTION[19],  # snow and ice: not B&V
}

# ESA WorldCover 2021 v200 class -> B&V terrain type (analyst mapping, used where neither
# CORINE nor a national land cover exists, e.g. Bangladesh). WorldCover tree cover (10)
# includes village homestead trees, so "forested" overstates friction there; record this
# as a limitation. Mangroves (95) take the forested value, the larger of forest/wetland.
BV_WORLDCOVER_FRICTION: dict[int, float] = {
    10: _B["forested"],  # tree cover
    20: _B["scrub_flat"],  # shrubland
    30: _B["scrub_flat"],  # grassland
    40: _B["farmland"],  # cropland
    50: _B["urban"],  # built-up
    60: _B["desert"],  # bare / sparse vegetation
    70: ANALYST_CLC_FRICTION[34],  # snow and ice: not B&V
    80: ANALYST_CLC_FRICTION[41],  # permanent water bodies: not B&V
    90: _B["wetland"],  # herbaceous wetland
    95: _B["forested"],  # mangroves
    100: _B["scrub_flat"],  # moss and lichen
}

DEFAULT_CLC_FRICTION = BV_CLC_FRICTION
DEFAULT_CAN_LC_FRICTION = BV_CAN_LC_FRICTION

# Tap (switching station) cost derived from the same report, 2014 USD: a new 230 kV
# substation base cost (Table 4-6: 1,706,174 $) plus three line positions on a ring bus
# (two for the cut-in line, one for the spur; 1,492,903 $ each, ring bus multiplier 1).
# The three-position ring bus is an analyst design assumption.
BV_TAP_COST_230KV_MUSD = (1_706_174 + 3 * 1_492_903) / 1e6  # = 6.18 M$


@dataclass
class RoutingConfig:
    """Parameters of one routing run; every value is written to the run's metadata."""

    # Projected CRS (metres) of the analysis grid; None = the land-cover raster's own CRS.
    analysis_crs: str | None = None
    # Cells whose routed length is above this are flagged, never removed. None = no flag.
    max_connection_km: float | None = None
    resolution_m: float = 500.0  # analysis pixel size (CORINE resampled by mode)
    min_line_voltage_v: float = 110_000.0  # lines below this are not connection targets
    include_substations: bool = True
    # A substation on a pixel without land cover or inside a barrier connects at the nearest
    # passable pixel up to this far away; the extra leg is priced as open land. Farther ones
    # are left out and listed in the metadata. ANALYST ASSUMPTION.
    max_target_shift_km: float = 5.0
    unknown_friction: float = 1.5  # CLC code missing from the table (assumption)
    # land-cover class code -> friction multiplier (CORINE by default; see
    # DEFAULT_CAN_LC_FRICTION for the Canada land cover)
    clc_friction: dict[int, float] = field(default_factory=lambda: dict(DEFAULT_CLC_FRICTION))
    # LCOE inputs that the store does not carry per cell (from the run config)
    discount_rate: float = 0.07
    reference_capacity_mw: float = 100.0  # typical build used by the store's lcoe_<tech>
    scaling_exponent: float = 0.8
    # Fixed cost (M$) of tapping an existing line mid-span: a new switching station plus
    # line cut-in. ANALYST ASSUMPTION, default 0 (= the earlier behaviour). Substations
    # carry no tap cost. Routing converts it to km with tap_line_cost_musd_per_km, so a
    # route weighs a nearby tap against a farther substation.
    tap_cost_musd: float = 0.0
    tap_line_cost_musd_per_km: float = 2.6  # grid_connection_cost_per_km in the run configs
    # Optional slope term from a DEM (GeoTIFF or VRT). Slope (%) is computed on a
    # slope_resolution_m grid aligned with the analysis grid and mapped to the B&V slope
    # multipliers. Each analysis pixel takes the mean multiplier of its sub-pixels, and
    # the pixel friction is max(land-cover multiplier, slope multiplier).
    dem_path: str | None = None
    slope_resolution_m: float = 100.0
    # (upper slope bound in %, multiplier); B&V 2014 Table 2-5: < 2 % flat 1.00,
    # 2-8 % rolling hill 1.40, > 8 % mountain 1.75
    slope_classes: tuple[tuple[float, float], ...] = (
        (2.0, 1.00),
        (8.0, BV_TERRAIN["rolling_hill"]),
        (float("inf"), BV_TERRAIN["mountain"]),
    )
    # Hard barriers (reVX-style): vector files (protected areas, exclusion zones) whose
    # pixels become impassable. Paths only; the files are the analyst's evidence.
    barrier_paths: tuple[str, ...] = ()
    # Friction overlays: (vector file, multiplier). Inside the shapes the pixel friction
    # is multiplied, e.g. 0.8 along an existing right-of-way or 3.0 in a sensitive zone.
    # Where overlays overlap, the highest multiplier applies.
    # Multipliers are ANALYST ASSUMPTIONS and are written to the run metadata.
    friction_overlays: tuple[tuple[str, float], ...] = ()
    # Node headroom (see RESource.grid_capacity): targets whose known headroom is below
    # this MW are dropped. None = no capacity check (the earlier behaviour).
    required_headroom_mw: float | None = None
    keep_unknown_headroom: bool = True


# ── store I/O ────────────────────────────────────────────────────────────────


def _to_gdf(df: pd.DataFrame, crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    geom = df["geometry"]
    if len(geom) and isinstance(geom.iloc[0], str):
        geom = geom.map(wkt.loads)
    return gpd.GeoDataFrame(df.drop(columns="geometry"), geometry=list(geom), crs=crs)


def read_store(store: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (cells, grid features) from a RESource store, without modifying it."""
    with pd.HDFStore(store, "r") as s:
        cells = s["cells"]
        if "/lines" in s.keys():  # OSM grid (e.g. WB6)
            grid = s["lines"]
            if "voltage" not in grid:  # stores that kept no voltage tag (e.g. Bangladesh):
                grid = grid.assign(voltage=np.nan)  # lines drop out, substations stay
        else:  # node list only (e.g. CODERS substations in Canadian runs)
            grid = s["substations"].assign(power="substation", voltage=np.nan)
    return _to_gdf(cells), _to_gdf(grid)


def _max_voltage(v) -> float:
    """OSM voltage tag -> highest voltage; multi-circuit tags look like '230000;138000'."""
    try:
        return max(float(x) for x in str(v).replace(",", ";").split(";") if x.strip())
    except ValueError:
        return 0.0


def load_osm_lines(path: Path) -> gpd.GeoDataFrame:
    """OSM ``power=line|cable`` features from a RESource OSM power GeoJSON."""
    import pyogrio

    g = pyogrio.read_dataframe(
        path, columns=["power", "voltage"], where="power IN ('line','cable')"
    )
    return g[g.geom_type.isin(["LineString", "MultiLineString"])].to_crs("EPSG:4326")


def select_targets(lines: gpd.GeoDataFrame, cfg: RoutingConfig) -> gpd.GeoDataFrame:
    """Grid features a new spur line may connect to.

    Lines (``power == 'line'`` or ``'cable'``) at or above ``min_line_voltage_v``; the
    OSM voltage tag is in volts and some rows carry kV, so values < 1000 are read as kV.
    Substations are kept regardless of the voltage tag, which OSM often leaves empty.
    """
    volt = lines["voltage"].map(_max_voltage)
    volt = volt.where(volt >= 1000, volt * 1000)
    is_line = lines["power"].isin(["line", "cable"]) & (volt >= cfg.min_line_voltage_v)
    is_sub = lines["power"].eq("substation") & cfg.include_substations
    out = lines[is_line | is_sub].copy()
    out["voltage_v"] = volt[is_line | is_sub]
    out["target_id"] = np.arange(len(out))
    return out


# ── friction surface ─────────────────────────────────────────────────────────


@dataclass
class Surface:
    friction: np.ndarray  # float, nan = impassable / outside
    transform: rasterio.Affine
    crs: str

    @property
    def shape(self) -> tuple[int, int]:
        return self.friction.shape


def build_friction(corine_path: Path, cfg: RoutingConfig) -> Surface:
    """Resample CORINE to ``cfg.resolution_m`` (mode) and map classes to friction."""
    with rasterio.open(corine_path) as src:
        target = rasterio.crs.CRS.from_user_input(cfg.analysis_crs or src.crs)
        if not target.is_projected:
            raise ValueError(f"{corine_path}: routing needs a projected CRS, got {target}")
        if target == src.crs:
            h = int(np.ceil(src.height * src.res[1] / cfg.resolution_m))
            w = int(np.ceil(src.width * src.res[0] / cfg.resolution_m))
            transform = src.transform * rasterio.Affine.scale(src.width / w, src.height / h)
            # GDAL resamples while reading, so a large raster is never held at full size
            clc = src.read(1, out_shape=(h, w), resampling=Resampling.mode).astype(np.int16)
        else:
            transform, w, h = calculate_default_transform(
                src.crs, target, src.width, src.height, *src.bounds, resolution=cfg.resolution_m
            )
            with WarpedVRT(
                src, crs=target, transform=transform, width=w, height=h, resampling=Resampling.mode
            ) as vrt:
                clc = vrt.read(1).astype(np.int16)
        nodata = src.nodata
        crs = target.to_string()
    lut = np.full(256, np.nan)
    for code in range(1, 256):
        lut[code] = cfg.clc_friction.get(code, cfg.unknown_friction)
    valid = (clc > 0) & (clc < 256)
    if nodata is not None:
        valid &= clc != nodata
    friction = np.where(valid, lut[np.clip(clc, 0, 255)], np.nan)
    if cfg.dem_path:
        slope_mult = slope_multiplier(Path(cfg.dem_path), transform, crs, friction.shape, cfg)
        friction = np.where(valid, np.fmax(friction, slope_mult), np.nan)
    return Surface(friction=friction, transform=transform, crs=crs)


@dataclass
class VectorRule:
    """A barrier (``multiplier`` None) or a friction overlay given as loaded features."""

    name: str
    features: gpd.GeoDataFrame
    multiplier: float | None = None
    buffer_m: float = 0.0
    where: str | None = None  # filter already applied to ``features``; kept for the metadata
    reason: str | None = None


def _rasterize_vector(path: str, surface: Surface) -> np.ndarray:
    g = gpd.read_file(path)
    if g.crs is None:
        raise ValueError(f"{path}: no CRS recorded; refusing to guess one")
    return _rasterize_features(g, surface)


def _rasterize_features(g: gpd.GeoDataFrame, surface: Surface, buffer_m: float = 0.0) -> np.ndarray:
    geoms = g.geometry.to_crs(surface.crs)
    if buffer_m:
        geoms = geoms.buffer(buffer_m)
    geoms = [geom for geom in geoms if geom is not None and not geom.is_empty]
    if not geoms:
        return np.zeros(surface.shape, dtype=bool)
    return features.rasterize(
        ((geom, 1) for geom in geoms),
        out_shape=surface.shape,
        transform=surface.transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)


def apply_vector_layers(
    surface: Surface, cfg: RoutingConfig, rules: Sequence[VectorRule] = ()
) -> tuple[Surface, dict]:
    """Apply ``cfg.friction_overlays`` then ``cfg.barrier_paths`` to a friction surface.

    ``rules`` adds loaded layers to both groups; barriers always win over overlays.

    Overlays multiply friction inside their shapes; where several overlap, only the highest
    multiplier counts, so a shared border is not charged twice. Barriers set it to
    nan (impassable), the same convention as nodata. Returns the new surface and pixel
    counts for the run metadata.
    """
    fr = surface.friction.copy()
    factor = np.full(fr.shape, np.nan)  # highest overlay multiplier; nan = no overlay
    report: dict = {"overlays": [], "barriers": []}
    for path, mult in cfg.friction_overlays:
        m = _rasterize_vector(path, surface) & np.isfinite(fr)
        factor[m] = np.fmax(factor[m], float(mult))
        report["overlays"].append({"path": path, "multiplier": float(mult), "pixels": int(m.sum())})
    for rule in sorted(rules, key=lambda r: r.multiplier is None):  # overlays first
        m = _rasterize_features(rule.features, surface, rule.buffer_m) & np.isfinite(fr)
        if rule.multiplier is None:
            fr[m] = np.nan
        else:
            factor[m] = np.fmax(factor[m], float(rule.multiplier))
        entry = {k: v for k, v in vars(rule).items() if k != "features"}
        kind = "barriers" if rule.multiplier is None else "overlays"
        report[kind].append({**entry, "n_features": len(rule.features), "pixels": int(m.sum())})
    for path in cfg.barrier_paths:
        m = _rasterize_vector(path, surface) & np.isfinite(fr)
        fr[m] = np.nan
        report["barriers"].append({"path": path, "pixels": int(m.sum())})
    fr *= np.where(np.isnan(factor), 1.0, factor)
    return Surface(friction=fr, transform=surface.transform, crs=surface.crs), report


# ── slope term (DEM) ─────────────────────────────────────────────────────────

COP_DEM_90_URL = (
    "https://copernicus-dem-90m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
    "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
)


def cop_dem_tiles(bounds_ll: tuple[float, float, float, float]) -> list[str]:
    """URLs of the Copernicus GLO-90 1x1 degree tiles covering (W, S, E, N) degrees."""
    w, so, e, n = bounds_ll
    urls = []
    for lat in range(int(np.floor(so)), int(np.ceil(n))):
        for lon in range(int(np.floor(w)), int(np.ceil(e))):
            urls.append(
                COP_DEM_90_URL.format(
                    ns="N" if lat >= 0 else "S",
                    lat=abs(lat),
                    ew="E" if lon >= 0 else "W",
                    lon=abs(lon),
                )
            )
    return urls


def download_cop_dem(
    bounds_ll: tuple[float, float, float, float], out_dir: Path, workers: int = 8
) -> dict:
    """Download Copernicus GLO-90 tiles for a bounding box and build a VRT.

    Tiles that do not exist (open ocean) are skipped. Existing files are kept. Returns a
    record with the tile list, the missing tiles and the VRT path, for a data manifest.
    """
    import subprocess
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)

    def get(url: str):
        dst = out_dir / url.rsplit("/", 1)[1]
        if dst.exists() and dst.stat().st_size > 0:
            return dst, True
        try:
            with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https host)
                data = r.read()
        except urllib.error.HTTPError as err:
            if err.code in (403, 404):
                return dst, False
            raise
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dst)
        return dst, True

    urls = cop_dem_tiles(bounds_ll)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(get, urls))
    have = sorted(str(p) for p, ok in res if ok)
    vrt = out_dir / "cop_dem_90.vrt"
    subprocess.run(["gdalbuildvrt", "-q", "-overwrite", str(vrt), *have], check=True)
    return {
        "provider": "Copernicus DEM GLO-90 (ESA / Airbus), AWS Open Data bucket copernicus-dem-90m",
        "url_pattern": COP_DEM_90_URL,
        "bounds_ll": list(bounds_ll),
        "n_requested": len(urls),
        "n_downloaded": len(have),
        "missing": [u.rsplit("/", 1)[1] for u, (_, ok) in zip(urls, res, strict=True) if not ok],
        "vrt": str(vrt),
        "vertical_datum": "EGM2008",
    }


def slope_multiplier(
    dem: Path, transform: rasterio.Affine, crs: str, shape: tuple[int, int], cfg: RoutingConfig
) -> np.ndarray:
    """Mean B&V slope multiplier per analysis pixel.

    The DEM is resampled (bilinear) to ``cfg.slope_resolution_m`` on a grid nested in the
    analysis grid, slope (%) is taken by central differences, classed into
    ``cfg.slope_classes`` and averaged back to the analysis pixel. Strips of rows keep
    memory small. DEM nodata (sea, missing tiles) counts as flat.
    """
    from rasterio.warp import reproject

    h, w = shape
    f = max(1, int(round(abs(transform.a) / cfg.slope_resolution_m)))
    res = abs(transform.a) / f
    out = np.ones(shape, dtype=float)
    bounds = np.array([b for b, _ in cfg.slope_classes])
    mults = np.array([m for _, m in cfg.slope_classes])
    strip = max(1, 4000 // f)  # analysis rows per strip
    with rasterio.open(dem) as src:
        for r0 in range(0, h, strip):
            r1 = min(h, r0 + strip)
            # fine grid for rows r0..r1 plus one fine row of halo on each side
            fh, fw = (r1 - r0) * f + 2, w * f
            ft = transform * rasterio.Affine.translation(0, r0) * rasterio.Affine.scale(1 / f)
            ft = ft * rasterio.Affine.translation(0, -1)
            z = np.full((fh, fw), np.nan, dtype="float32")
            reproject(
                rasterio.band(src, 1),
                z,
                dst_transform=ft,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            gy, gx = np.gradient(z, res)
            slope = 100 * np.hypot(gx, gy)[1:-1]
            m = mults[np.searchsorted(bounds, np.nan_to_num(slope, nan=0.0))]
            out[r0:r1] = m.reshape(r1 - r0, f, w, f).mean(axis=(1, 3))
    return out


# ── graph and routing ────────────────────────────────────────────────────────

_NEIGHBOURS = [(0, 1), (1, 0), (1, 1), (1, -1)]  # undirected 8-connectivity


def _graph(surface: Surface, weight: np.ndarray, res: float):
    """Sparse symmetric graph whose edge cost = step length x mean(weight) of both ends."""
    h, w = surface.shape
    idx = np.arange(h * w).reshape(h, w)
    ok = np.isfinite(weight)
    rows, cols, vals = [], [], []
    for dr, dc in _NEIGHBOURS:
        r0 = slice(0, h - dr)
        r1 = slice(dr, h)
        c0 = slice(max(0, -dc), w - max(0, dc))
        c1 = slice(max(0, dc), w - max(0, -dc))
        both = ok[r0, c0] & ok[r1, c1]
        step = res * (np.sqrt(2.0) if dr and dc else 1.0)
        cost = step * 0.5 * (weight[r0, c0] + weight[r1, c1])
        a, b, v = idx[r0, c0][both], idx[r1, c1][both], cost[both]
        rows += [a, b]
        cols += [b, a]
        vals += [v, v]
    n = h * w
    return coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()


def rasterize_targets(targets: gpd.GeoDataFrame, surface: Surface) -> np.ndarray:
    """Pixel grid holding target_id + 1 where a grid feature lies, else 0."""
    t = targets.to_crs(surface.crs)
    # later shapes overwrite earlier ones: draw substations last so a pixel holding both
    # a substation and a line connects at the substation (no tap cost)
    t = t.iloc[np.argsort(t["power"].eq("substation").to_numpy(), kind="stable")]
    shapes = (
        (g, int(i) + 1) for g, i in zip(t.geometry, t["target_id"], strict=True) if g is not None
    )
    return features.rasterize(
        shapes,
        out_shape=surface.shape,
        transform=surface.transform,
        fill=0,
        all_touched=True,
        dtype="int32",
    )


def place_targets(
    targets: gpd.GeoDataFrame, surface: Surface, max_shift_km: float
) -> gpd.GeoDataFrame:
    """Targets in the surface CRS, with unusable substations moved to a passable pixel.

    Adds ``shift_km``: 0 for a target that stays, the distance moved, or nan for a
    substation left out because no passable pixel lies within ``max_shift_km``. Moved rows
    come first, so ``rasterize_targets`` lets a substation that really stands there win.
    """
    t = targets.to_crs(surface.crs).assign(shift_km=0.0)
    passable = np.isfinite(surface.friction)
    if not passable.any():
        return t
    seen = np.unique(rasterize_targets(t, surface)[passable]) - 1
    at = t[t["power"].eq("substation") & ~t["target_id"].isin(seen) & t.geometry.notna()]
    if at.empty:
        return t
    x, y = at.geometry.centroid.x.to_numpy(), at.geometry.centroid.y.to_numpy()
    cols, rows = ~surface.transform * (x, y)
    rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
    r, c, moved_px = _snap(surface, rows, cols)
    px, py = surface.transform * (c + 0.5, r + 0.5)
    # not moved: another target on the same passable pixel hides it, which is harmless
    km = np.where(moved_px > 0, np.hypot(px - x, py - y) / 1000, 0.0)
    near = (km > 0) & (km <= max_shift_km)
    t.loc[at.index, "shift_km"] = np.where(km <= max_shift_km, km, np.nan)
    t.loc[at.index[near], t.geometry.name] = gpd.points_from_xy(px[near], py[near])
    return t.iloc[np.argsort(~(t["shift_km"] > 0).to_numpy(), kind="stable")]


@dataclass
class RouteField:
    cost_m: np.ndarray  # friction-weighted accumulated cost to grid (m-equivalent)
    predecessors: np.ndarray


def route_field(
    surface: Surface, seeds: np.ndarray, res: float, seed_cost_m: np.ndarray | None = None
) -> RouteField:
    """Dijkstra from all seed pixels at once over the friction graph.

    ``seed_cost_m`` (same shape as ``seeds``) is a fixed entry cost at each seed pixel,
    e.g. a line tap cost in metre-equivalents. A virtual source node links to every seed
    with that cost, so ``cost_m`` includes it. Returned ``cost_m``/``predecessors`` cover
    the pixels only; a predecessor of -9999 marks the seed pixel that ends a path.
    """
    g = _graph(surface, surface.friction, res)
    n = g.shape[0]
    seed_idx = np.flatnonzero((seeds > 0) & np.isfinite(surface.friction))
    if seed_idx.size == 0:
        raise ValueError("No grid feature falls on a valid pixel of the friction surface.")
    entry = np.zeros(seed_idx.size) if seed_cost_m is None else seed_cost_m.flat[seed_idx]
    # sparse matrices drop explicit zeros, so a zero entry cost becomes 1e-6 m
    entry = np.maximum(entry, 1e-6)
    g = g.tocoo()
    big = coo_matrix(
        (
            np.concatenate([g.data, entry]),
            (np.concatenate([g.row, np.full(seed_idx.size, n)]), np.concatenate([g.col, seed_idx])),
        ),
        shape=(n + 1, n + 1),
    ).tocsr()
    dist, pred = dijkstra(big, directed=True, indices=n, return_predecessors=True)
    pred = np.where(pred == n, -9999, pred)[:n]
    return RouteField(cost_m=dist[:n], predecessors=pred)


def trace(pred: np.ndarray, start: int) -> list[int]:
    path = [start]
    while pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    return path


# ── per-cell results ─────────────────────────────────────────────────────────


def _snap(surface: Surface, rows: np.ndarray, cols: np.ndarray):
    """Move points that fall on nodata/outside to the nearest valid pixel."""
    h, w = surface.shape
    invalid = ~np.isfinite(surface.friction)
    _, (ir, ic) = ndimage.distance_transform_edt(invalid, return_indices=True)
    rr = np.clip(rows, 0, h - 1)
    cc = np.clip(cols, 0, w - 1)
    sr, sc = ir[rr, cc], ic[rr, cc]
    snap_px = np.hypot(sr - rows, sc - cols)
    return sr, sc, snap_px


def crf(r: float, n: float) -> float:
    if n <= 0:
        return 0.0
    if r == 0:
        return 1.0 / n
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def _annuity(cells: pd.DataFrame, tech: str, cfg: RoutingConfig) -> np.ndarray:
    return np.array([crf(cfg.discount_rate, n) for n in cells[f"Operational_life_{tech}"]])


def screening_lcoe(
    cells: pd.DataFrame,
    tech: str,
    distance_km: pd.Series,
    cfg: RoutingConfig,
    extra_musd: pd.Series | float = 0.0,
):
    """Screening LCOE ($/MWh) as stored in ``lcoe_<tech>`` (``calculate_score_normalized``).

    A typical 100 MW build: per-MW capex = capex + (d x gcc + rebuild) / 100 MW, then a
    1 MW project with that capex. ``extra_musd`` adds a fixed connection cost (a line
    tap) to the build. Returns (lcoe, grid cost of the 100 MW build in M$).
    """
    ref = cfg.reference_capacity_mw
    grid = (
        distance_km * cells[f"grid_connection_cost_per_km_{tech}"]
        + cells[f"tx_line_rebuild_cost_{tech}"]
        + extra_musd
    )
    capex_mw = cells[f"capex_{tech}"] + grid / ref
    energy = 8760 * cells[f"{tech}_CF_mean"]
    annual = (
        capex_mw * _annuity(cells, tech, cfg) + cells[f"fom_{tech}"] + cells[f"vom_{tech}"] * energy
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        lcoe = np.where(energy > 0, annual / energy * 1e6, np.nan)
    return pd.Series(lcoe, index=cells.index), grid


def actual_capacity_lcoe(
    cells: pd.DataFrame, tech: str, distance_km: pd.Series, cfg: RoutingConfig
):
    """LCOE ($/MWh) at the cell's own capacity, as stored in ``lcoe_actualCap_<tech>``.

    grid = (d x gcc + rebuild) x max(1, (cap/ref)^exp); capex_total = capex x cap + grid.
    """
    cap = cells[f"potential_capacity_{tech}"]
    energy = 8760 * cells[f"{tech}_CF_mean"] * cap
    scale = np.where(
        cap > cfg.reference_capacity_mw,
        (cap / cfg.reference_capacity_mw) ** cfg.scaling_exponent,
        1.0,
    )
    grid = (
        distance_km * cells[f"grid_connection_cost_per_km_{tech}"]
        + cells[f"tx_line_rebuild_cost_{tech}"]
    ) * scale
    total = cells[f"capex_{tech}"] * cap + grid
    annual = (
        total * _annuity(cells, tech, cfg)
        + cells[f"fom_{tech}"] * cap
        + cells[f"vom_{tech}"] * energy
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        lcoe = np.where(energy > 0, annual / energy * 1e6, np.nan)
    return pd.Series(lcoe, index=cells.index)


def route_cells(
    cells: gpd.GeoDataFrame,
    targets: gpd.GeoDataFrame,
    surface: Surface,
    cfg: RoutingConfig,
    techs: tuple[str, ...] = ("wind", "solar"),
    keep_paths: bool = True,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Route every cell centroid to the grid; return (table, route lines)."""
    res = cfg.resolution_m
    placed = place_targets(targets, surface, cfg.max_target_shift_km)
    seeds = rasterize_targets(placed, surface)
    shift_km = placed.set_index("target_id")["shift_km"]
    seed_power = targets.set_index("target_id")["power"]
    tap_m = cfg.tap_cost_musd / cfg.tap_line_cost_musd_per_km * 1000
    is_line_px = np.isin(seeds - 1, seed_power.index[seed_power.isin(["line", "cable"])])
    seed_cost = np.where((seeds > 0) & is_line_px, tap_m, 0.0)
    for tid, km in shift_km[shift_km > 0].items():
        seed_cost[seeds == tid + 1] = km * 1000
    field_ = route_field(surface, seeds, res, seed_cost)

    pts = gpd.GeoSeries(
        [Point(x, y) for x, y in zip(cells["x"], cells["y"], strict=True)], crs="EPSG:4326"
    ).to_crs(surface.crs)
    inv = ~surface.transform
    cr = np.array([inv * (p.x, p.y) for p in pts])
    cols, rows = np.floor(cr[:, 0]).astype(int), np.floor(cr[:, 1]).astype(int)
    sr, sc, snap_px = _snap(surface, rows, cols)
    h, w = surface.shape
    start = sr * w + sc

    out = pd.DataFrame(index=cells.index)
    out["snap_km"] = snap_px * res / 1000
    # cost_m includes the tap entry cost; keep it apart from the friction-weighted path
    out["routed_cost_equiv_km"] = field_.cost_m[start] / 1000 + out["snap_km"]
    lengths, target_ids, paths, ends = [], [], [], []
    for i, s in enumerate(start):
        if not np.isfinite(field_.cost_m[s]):
            lengths.append(np.nan)
            target_ids.append(-1)
            paths.append(None)
            ends.append(None)
            continue
        p = trace(field_.predecessors, int(s))
        pr, pc = np.divmod(np.array(p), w)
        dr, dc = np.diff(pr), np.diff(pc)
        steps = np.hypot(dr, dc).sum() * res
        lengths.append(steps / 1000 + out["snap_km"].iat[i])
        target_ids.append(int(seeds.flat[p[-1]]) - 1)
        ends.append(Point(surface.transform * (pc[-1] + 0.5, pr[-1] + 0.5)))
        if keep_paths:
            xy = [surface.transform * (c + 0.5, r + 0.5) for r, c in zip(pr, pc, strict=True)]
            paths.append(LineString(xy) if len(xy) > 1 else None)
        else:
            paths.append(None)
    out["routed_target_id"] = target_ids
    out["target_shift_km"] = out["routed_target_id"].map(shift_km).fillna(0.0)
    out["routed_length_km"] = np.array(lengths) + out["target_shift_km"]
    tmeta = targets.set_index("target_id")
    out["routed_target_power"] = out["routed_target_id"].map(tmeta["power"])
    out["routed_target_voltage_v"] = out["routed_target_id"].map(tmeta["voltage_v"])
    tapped = out["routed_target_power"].isin(["line", "cable"])
    out["tap_cost_musd"] = np.where(tapped, cfg.tap_cost_musd, 0.0)
    out["routed_cost_equiv_km"] -= np.where(tapped, tap_m / 1000, 0.0)
    out["store_straight_km"] = cells["nearest_station_distance_km"]
    # fair baseline: straight line from the same centroid to the same target set
    tgt = targets.to_crs(surface.crs)
    nearest = gpd.sjoin_nearest(
        gpd.GeoDataFrame(geometry=list(pts), crs=surface.crs, index=cells.index),
        tgt[["target_id", "geometry"]],
        distance_col="d_m",
    )
    nearest = nearest[~nearest.index.duplicated()]
    out["straight_km"] = nearest["d_m"] / 1000
    out["straight_target_id"] = nearest["target_id"]
    tgeom = tgt.set_index("target_id").geometry
    for i in np.flatnonzero(out["target_shift_km"] > 0):  # the line ends at the substation itself
        ends[i] = tgeom[target_ids[i]].centroid
    near_pt = [
        shapely.shortest_line(pt, tgeom[tid]).coords[-1]
        for pt, tid in zip(pts, nearest["target_id"], strict=True)
    ]
    out["straight_conn_x"], out["straight_conn_y"] = zip(*near_pt, strict=True)
    out["routed_conn_x"] = [e.x if e is not None else np.nan for e in ends]
    out["routed_conn_y"] = [e.y if e is not None else np.nan for e in ends]
    out["connection_shift_km"] = (
        np.hypot(
            out["routed_conn_x"] - out["straight_conn_x"],
            out["routed_conn_y"] - out["straight_conn_y"],
        )
        / 1000
    )
    # a different connection point, beyond raster tolerance (2 pixels); analysis-CRS x/y
    out["node_changed"] = out["connection_shift_km"] > 2 * res / 1000
    # Raster discretisation (half a pixel diagonal) can make a route shorter than the
    # straight line; no route can be, so floor both lengths at the straight distance.
    short = out["routed_length_km"] < out["straight_km"]
    out["floor_applied"] = short
    ff = (out["routed_cost_equiv_km"] / out["routed_length_km"]).where(
        lambda v: np.isfinite(v), 1.0
    )
    out.loc[short, "routed_length_km"] = out.loc[short, "straight_km"]
    out["routed_cost_equiv_km"] = np.maximum(
        out["routed_cost_equiv_km"], out["routed_length_km"] * ff
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        out["detour_factor"] = out["routed_length_km"] / out["straight_km"]
        out["friction_factor"] = out["routed_cost_equiv_km"] / out["routed_length_km"]
    if cfg.max_connection_km is not None:  # cells with no route at all count as beyond
        out["beyond_max_connection"] = ~(out["routed_length_km"] <= cfg.max_connection_km)

    straight_tap = np.where(
        out["straight_target_id"].map(tmeta["power"]).isin(["line", "cable"]),
        cfg.tap_cost_musd,
        0.0,
    )
    for tech in techs:
        if f"potential_capacity_{tech}" not in cells:
            continue
        store, _ = screening_lcoe(cells, tech, cells["nearest_station_distance_km"], cfg)
        base, gbase = screening_lcoe(cells, tech, out["straight_km"], cfg, straight_tap)
        new, gnew = screening_lcoe(
            cells, tech, out["routed_cost_equiv_km"], cfg, out["tap_cost_musd"]
        )
        out[f"lcoe_store_recomputed_{tech}"] = store
        out[f"lcoe_actualcap_routed_{tech}"] = actual_capacity_lcoe(
            cells, tech, out["routed_cost_equiv_km"], cfg
        )
        out[f"lcoe_straight_{tech}"] = base
        out[f"lcoe_routed_{tech}"] = new
        out[f"lcoe_delta_{tech}"] = new - base
        out[f"grid_cost_straight_musd_{tech}"] = gbase
        out[f"grid_cost_routed_musd_{tech}"] = gnew
        if f"lcoe_{tech}" in cells:
            out[f"lcoe_store_{tech}"] = cells[f"lcoe_{tech}"]

    routes = gpd.GeoDataFrame(
        {"cell": cells.index, "target_id": target_ids},
        geometry=paths,
        crs=surface.crs,
    )
    return out, routes[routes.geometry.notna()]


# ── run ──────────────────────────────────────────────────────────────────────


def run(
    store: Path,
    corine: Path,
    out_dir: Path,
    cfg: RoutingConfig | None = None,
    write_store: bool = False,
    extra_lines: gpd.GeoDataFrame | None = None,
    headroom: pd.DataFrame | None = None,
    headroom_key: str = "name",
    rules: Sequence[VectorRule] = (),
    techs: tuple[str, ...] = ("wind", "solar"),
    extra_meta: dict | None = None,
) -> dict[str, Path]:
    """Route every cell in ``store`` and write the table, routes and metadata.

    ``extra_lines`` (columns power, voltage) are added to the store's grid features,
    e.g. OSM transmission lines for a store that holds only substations. ``headroom``
    (from :func:`RESource.grid_capacity.load_headroom`) is matched to targets on
    ``headroom_key``; with ``cfg.required_headroom_mw`` set, full nodes are dropped.
    ``rules`` are barriers and overlays given as loaded features; ``extra_meta`` is added
    to the metadata file.
    """
    from RESource.grid_capacity import attach_headroom, filter_by_headroom

    cfg = cfg or RoutingConfig()
    cells, lines = read_store(store)
    if extra_lines is not None:
        lines = pd.concat([lines, extra_lines.to_crs(lines.crs)], ignore_index=True)
    targets = select_targets(lines, cfg)
    headroom_report = None
    if headroom is not None:
        targets = attach_headroom(targets, headroom, headroom_key)
        n0 = len(targets)
        if cfg.required_headroom_mw is not None:
            targets = filter_by_headroom(
                targets, cfg.required_headroom_mw, cfg.keep_unknown_headroom
            ).copy()
            targets["target_id"] = np.arange(len(targets))
        headroom_report = {
            "n_targets_before": n0,
            "n_targets_after": int(len(targets)),
            "n_unknown_headroom": int(targets["headroom_mw"].isna().sum()),
            "required_headroom_mw": cfg.required_headroom_mw,
        }
    surface = build_friction(corine, cfg)
    surface, layer_report = apply_vector_layers(surface, cfg, rules)
    if targets.empty:
        raise ValueError(
            f"{store}: no grid feature to connect to (lines >= {cfg.min_line_voltage_v / 1000:g} kV"
            f"{' or substations' if cfg.include_substations else ''})"
        )
    table, routes = route_cells(cells, targets, surface, cfg, techs)
    shift = place_targets(targets, surface, cfg.max_target_shift_km).set_index("target_id")[
        "shift_km"
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "table": out_dir / "routing_cells.csv",
        "routes": out_dir / "routing_paths.gpkg",
        "targets": out_dir / "routing_targets.gpkg",
        "meta": out_dir / "routing_meta.json",
    }
    table.to_csv(paths["table"])
    routes.to_file(paths["routes"], driver="GPKG")
    targets.to_crs(surface.crs).to_file(paths["targets"], driver="GPKG")
    meta = {
        "store": str(store),
        "corine": str(corine),
        "analysis_crs": surface.crs,
        "config": {**asdict(cfg), "clc_friction": {str(k): v for k, v in cfg.clc_friction.items()}},
        "n_cells": int(len(table)),
        "n_targets": int(len(targets)),
        "targets_by_type": targets["power"].value_counts().to_dict(),
        "targets_moved_km": {int(i): round(km, 3) for i, km in shift[shift > 0].items()},
        "targets_left_out": [int(i) for i in shift.index[shift.isna()]],
        "extra_lines": int(0 if extra_lines is None else len(extra_lines)),
        "n_unrouted": int(table["routed_length_km"].isna().sum()),
        "n_beyond_max_connection": (
            int(table["beyond_max_connection"].sum()) if "beyond_max_connection" in table else None
        ),
        "vector_layers": layer_report,
        "headroom": headroom_report,
        "assumptions": "CLC friction multipliers, unknown_friction and overlay multipliers "
        "are analyst assumptions.",
        **(extra_meta or {}),
    }
    paths["meta"].write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    if write_store:
        with pd.HDFStore(store, "a") as s:
            # fixed format, like every other store table: the dash's h5py reader
            # (RESource.dash.store_reader) cannot rebuild PyTables "table" frames
            s.put("routing/cells", table, format="fixed")
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--corine", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resolution-m", type=float, default=500.0)
    ap.add_argument("--min-voltage-kv", type=float, default=110.0)
    ap.add_argument("--discount-rate", type=float, default=0.07)
    ap.add_argument("--write-store", action="store_true")
    ap.add_argument("--dem", help="DEM (GeoTIFF/VRT) for the slope term")
    ap.add_argument("--barrier", action="append", default=[], help="vector file; repeatable")
    ap.add_argument("--overlay", action="append", default=[], help="PATH=MULTIPLIER; repeatable")
    ap.add_argument("--headroom-csv", type=Path, help="node headroom table (node, headroom_mw)")
    ap.add_argument("--required-headroom-mw", type=float)
    a = ap.parse_args(argv)
    overlays = tuple((p.rsplit("=", 1)[0], float(p.rsplit("=", 1)[1])) for p in a.overlay)
    cfg = RoutingConfig(
        resolution_m=a.resolution_m,
        min_line_voltage_v=a.min_voltage_kv * 1000,
        discount_rate=a.discount_rate,
        dem_path=a.dem,
        barrier_paths=tuple(a.barrier),
        friction_overlays=overlays,
        required_headroom_mw=a.required_headroom_mw,
    )
    headroom = None
    if a.headroom_csv:
        from RESource.grid_capacity import load_headroom

        headroom = load_headroom(
            {"path": str(a.headroom_csv), "columns": {"node": "node", "headroom_mw": "headroom_mw"}}
        )
    for k, p in run(a.store, a.corine, a.out, cfg, a.write_store, headroom=headroom).items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()


# ── friction sensitivity ─────────────────────────────────────────────────────

CLC_GROUPS: dict[str, range] = {
    "urban": range(1, 12),
    "forest": range(23, 26),
    "natural_other": range(26, 35),
    "wetland": range(35, 40),
    "water": range(40, 45),
}


def scale_friction(table: dict[int, float], k: float, codes=None) -> dict[int, float]:
    """Scale the excess over open land, f -> 1 + k (f - 1), for ``codes`` (default all)."""
    codes = set(table) if codes is None else set(codes)
    return {c: (1 + k * (f - 1)) if c in codes else f for c, f in table.items()}


CAN_LC_GROUPS: dict[str, list[int]] = {
    "urban": [17],
    "forest": [1, 2, 5, 6],
    "natural_other": [8, 11, 13, 16],
    "wetland": [14],
    "water": [18, 19],
}


def friction_scenarios(
    base: dict[int, float] | None = None, groups: dict[str, range | list[int]] | None = None
) -> dict[str, dict[int, float]]:
    """Global excess scaling k = 0 (pure geometry), 0.5, 1, 2, 3, then each CLC group's
    excess doubled and halved one at a time (all other classes at base)."""
    base = dict(base or DEFAULT_CLC_FRICTION)
    out = {f"all_k{k:g}": scale_friction(base, k) for k in (0, 0.5, 1, 2, 3)}
    for g, codes in (groups or CLC_GROUPS).items():
        out[f"{g}_x2"] = scale_friction(base, 2, codes)
        out[f"{g}_x0.5"] = scale_friction(base, 0.5, codes)
    return out


def sweep(
    store: Path,
    corine: Path,
    scenarios: dict[str, dict[int, float]] | None = None,
    cfg: RoutingConfig | None = None,
    techs: tuple[str, ...] = ("wind", "solar"),
    groups: dict[str, range | list[int]] | None = None,
) -> pd.DataFrame:
    """Route one store under every friction scenario; return long per-cell results."""
    from dataclasses import replace

    cfg = cfg or RoutingConfig()
    scenarios = scenarios or friction_scenarios(cfg.clc_friction, groups)
    cells, lines = read_store(store)
    targets = select_targets(lines, cfg)
    frames = []
    for name, table in scenarios.items():
        c = replace(cfg, clc_friction=table)
        t, _ = route_cells(cells, targets, build_friction(corine, c), c, techs, keep_paths=False)
        keep = ["routed_length_km", "routed_cost_equiv_km", "detour_factor", "node_changed"]
        keep += [f"lcoe_{k}_{x}" for x in techs for k in ("straight", "routed", "delta")]
        frames.append(t[[k for k in keep if k in t]].assign(scenario=name))
    return pd.concat(frames).rename_axis("cell").reset_index()


# ── transmission building-cost layer ─────────────────────────────────────────


def build_cost_layer(
    corine_path: Path, cfg: RoutingConfig, line_cost_musd_per_km: float
) -> Surface:
    """Transmission building-cost surface in M$/km per pixel.

    cost = base line cost (the store's ``grid_connection_cost_per_km_<tech>``) x CORINE
    land-cover multiplier (``cfg.clc_friction``, analyst assumption). Routing over this
    surface accumulates M$ directly: the routed spur-line cost of a cell.
    """
    s = build_friction(corine_path, cfg)
    return Surface(friction=s.friction * line_cost_musd_per_km, transform=s.transform, crs=s.crs)


def write_cost_layer(surface: Surface, path: Path) -> Path:
    """Write the cost layer as a float32 GeoTIFF (nodata = nan)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = surface.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs=surface.crs,
        transform=surface.transform,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(surface.friction.astype("float32"), 1)
        dst.update_tags(1, units="MUSD/km", description="transmission building cost per km")
    return path


def route_on_cost_layer(
    cells: gpd.GeoDataFrame,
    targets: gpd.GeoDataFrame,
    cost: Surface,
    cfg: RoutingConfig,
) -> pd.DataFrame:
    """Least-cost spur line per cell over a M$/km layer: cost (M$), target, length."""
    res = cfg.resolution_m
    seeds = rasterize_targets(targets, cost)
    f = route_field(cost, seeds, res)
    pts = gpd.GeoSeries(
        [Point(x, y) for x, y in zip(cells["x"], cells["y"], strict=True)], crs="EPSG:4326"
    ).to_crs(cost.crs)
    inv = ~cost.transform
    cr = np.array([inv * (p.x, p.y) for p in pts])
    sr, sc, snap_px = _snap(cost, np.floor(cr[:, 1]).astype(int), np.floor(cr[:, 0]).astype(int))
    w = cost.shape[1]
    start = sr * w + sc
    snap_km = snap_px * res / 1000
    base = np.nanmedian(cost.friction)  # snap leg priced at the median layer cost
    out = pd.DataFrame(index=cells.index)
    out["spur_cost_musd"] = f.cost_m[start] / 1000 + snap_km * base
    lengths, tids = [], []
    for s in start:
        if not np.isfinite(f.cost_m[s]):
            lengths.append(np.nan)
            tids.append(-1)
            continue
        p = np.array(trace(f.predecessors, int(s)))
        pr, pc = np.divmod(p, w)
        lengths.append(np.hypot(np.diff(pr), np.diff(pc)).sum() * res / 1000)
        tids.append(int(seeds.flat[p[-1]]) - 1)
    out["spur_length_km"] = np.array(lengths) + snap_km
    out["spur_target_id"] = tids
    out["spur_cost_per_km_musd"] = out["spur_cost_musd"] / out["spur_length_km"]
    return out


# ── shared transmission (collector network) ──────────────────────────────────


def shared_network(
    cells: gpd.GeoDataFrame,
    targets: gpd.GeoDataFrame,
    cost: Surface,
    cfg: RoutingConfig,
    capacity_col: str = "potential_capacity_wind",
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Merge least-cost routes into a shared collector network.

    All routes come from one shortest-path tree, so routes that meet then follow the
    same pixels to the grid: those pixels form shared trunks. Each edge's cost is
    allocated to the cells using it in proportion to their capacity (MW).
    Screening approximation: the trunk is not resized for the combined MW (no
    conductor or voltage step-up) and routes are not re-optimised jointly (Steiner
    tree); both are recorded limitations.

    Returns (per-cell table, network edges with ``n_sites`` and ``mw``).
    """
    # municipality pieces of one ERA5 cell share its centroid: they are one site
    cells = pd.DataFrame(cells).groupby(["x", "y"], as_index=False)[capacity_col].sum()
    cells.index = pd.Index(
        [f"{x}_{y}" for x, y in zip(cells["x"], cells["y"], strict=True)], name="site"
    )
    res = cfg.resolution_m
    seeds = rasterize_targets(targets, cost)
    f = route_field(cost, seeds, res)
    pts = gpd.GeoSeries(
        [Point(x, y) for x, y in zip(cells["x"], cells["y"], strict=True)], crs="EPSG:4326"
    ).to_crs(cost.crs)
    inv = ~cost.transform
    cr = np.array([inv * (p.x, p.y) for p in pts])
    sr, sc, _ = _snap(cost, np.floor(cr[:, 1]).astype(int), np.floor(cr[:, 0]).astype(int))
    w = cost.shape[1]
    mw = cells[capacity_col].fillna(0).to_numpy()
    users: dict[tuple[int, int], list[int]] = {}
    for i, s in enumerate(sr * w + sc):
        if not np.isfinite(f.cost_m[s]):
            continue
        p = trace(f.predecessors, int(s))
        for a, b in zip(p[:-1], p[1:], strict=True):
            users.setdefault((a, b), []).append(i)
    alone = np.zeros(len(cells))
    shared = np.zeros(len(cells))
    rows = []
    for (a, b), us in users.items():
        c = (f.cost_m[a] - f.cost_m[b]) / 1000  # M$ of this edge
        alone[us] += c
        wts = mw[us] if mw[us].sum() > 0 else np.ones(len(us))
        shared[us] += c * wts / wts.sum()
        ra, ca = divmod(a, w)
        rb, cb = divmod(b, w)
        rows.append(
            dict(
                n_sites=len(us),
                mw=float(mw[us].sum()),
                cost_musd=c,
                geometry=LineString(
                    [cost.transform * (ca + 0.5, ra + 0.5), cost.transform * (cb + 0.5, rb + 0.5)]
                ),
            )
        )
    table = pd.DataFrame(
        {"spur_cost_alone_musd": alone, "spur_cost_shared_musd": shared}, index=cells.index
    )
    table["sharing_saving_pct"] = 100 * (1 - shared / np.where(alone > 0, alone, np.nan))
    return table, gpd.GeoDataFrame(rows, crs=cost.crs)

"""Figure 2 of manuscript v2: land availability for PV and wind at the land-layer resolution.

Run from the repository root:
    uv run python studies/2026-BGD/scripts/make_v2_landmap.py

The run stores keep only per-cell tables and PNG snapshots under /LandAnalytics, so the
availability mask is rebuilt here with the same inputs and rules as the run
(config/BGD/base.yaml, lands.GAEZ.raster_types and filters.<tech>.vector_buffers):

- data/processed_data/GAEZ/<region>/exclusion_2017.tif  classes 2-7 excluded (protected / high biodiversity)
- data/processed_data/GAEZ/<region>/slpmed05.tif        classes 7-9 excluded (median slope)
- data/processed_data/GAEZ/<region>/faocmb_2010.tif     only classes 2,3,5,6,8,9 included (land cover)
- data/downloaded_data/OSM/<region>_aeroway.geojson     buffered per aeroway type (PV / wind buffers)
- division boundaries: results/Bangladesh/<region>/<BGD_RUN>/resources_*.h5, key /boundary

The GAEZ v4 rasters are 5 arc-minute (about 9.2 km); atlite's ExclusionContainer
(EPSG:32646, 100 m grid, as in RESource.lands) rasterises them together with the buffered
aeroway polygons. Exclusion reasons are assigned in the order protected > slope > land cover
> aeroway for pixels excluded by more than one layer.

Outputs (version folder):
- <stem>_Figure2_Land_Availability.png/.pdf
- <stem>_Table_LandAvailability_Check.csv  (rebuilt eligible km2 vs Table_Regional eligible_area_km2)
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from atlite.gis import ExclusionContainer
from matplotlib.patches import Patch
from shapely import wkt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
RUN = os.environ.get("BGD_RUN", "baseline_2024_20261205")
VER = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2"
STEM = "BD_RESource_E360_2026-12-05_v2"
CFG = yaml.safe_load((ROOT / "config/BGD/base.yaml").read_text())
REGIONS = [f"BD-0{i}" for i in range(1, 9)]
CRS_M = "EPSG:32646"
RES = 100  # m, atlite ExclusionContainer default, as used by RESource.lands
TOL_PCT = 5.0
MM = 1 / 25.4
INK = "#222222"

# Category codes and colours (Okabe-Ito based; checked for CVD and greyscale ordering).
CATS = [
    (1, "Eligible for PV and wind", "#009E73"),
    (2, "Eligible for PV only\n(wider wind aeroway buffer)", "#56B4E9"),
    (3, "Excluded: GAEZ exclusion\nlayer, classes 2–7", "#CC79A7"),
    (4, "Excluded: GAEZ slope\nclasses 7–9", "#E69F00"),
    (5, "Excluded: GAEZ land cover\nnot in inclusion list", "#E8E8E8"),
    (6, "Excluded: aeroway buffer (OSM)", "#000000"),
]

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def h5(region: str) -> Path:
    return ROOT / f"results/Bangladesh/{region}/{RUN}/resources_Bangladesh_{region}_{RUN}.h5"


def boundary(region: str) -> gpd.GeoDataFrame:
    d = pd.read_hdf(h5(region), "boundary")
    d["geometry"] = d["geometry"].map(wkt.loads)
    return gpd.GeoDataFrame(d, geometry="geometry", crs="EPSG:4326")


def raster_layers() -> dict[str, tuple[str, list[int], bool]]:
    out = {}
    for r in CFG["lands"]["GAEZ"]["raster_types"]:
        if r.get("class_inclusion"):
            out[r["name"]] = (r["raster"], r["class_inclusion"]["solar"], True)
        else:
            out[r["name"]] = (r["raster"], r["class_exclusion"]["solar"], False)
    # PV and wind use identical GAEZ classes in the config; assert it.
    for r in CFG["lands"]["GAEZ"]["raster_types"]:
        key = "class_inclusion" if r.get("class_inclusion") else "class_exclusion"
        assert r[key]["solar"] == r[key]["wind"], r["name"]
    return out


def aeroway(region: str, tech: str):
    f = ROOT / f"data/downloaded_data/OSM/{region}_aeroway.geojson"
    if not f.exists():
        return None
    g = gpd.read_file(f).to_crs(CRS_M)
    vb = CFG["filters"][tech]["vector_buffers"][0]["aeroway"]
    buf = g[vb["buffer_mapping_key"]].map(pd.Series(vb["buffer_mapping_key_buffers"])).fillna(0)
    g["geometry"] = g.geometry.buffer(buf)
    g = g[~g.geometry.is_empty]
    return g.geometry if len(g) else None


def avail(shape, rasters=(), geom=None) -> tuple[np.ndarray, object]:
    ex = ExclusionContainer(crs=CRS_M, res=RES)
    for path, codes, invert in rasters:
        ex.add_raster(str(path), codes=codes, invert=invert)
    if geom is not None:
        ex.add_geometry(geom)
    m, t = ex.compute_shape_availability(shape)
    return np.asarray(m, dtype=bool), t


def division(region: str):
    b = boundary(region)
    shape = b.to_crs(CRS_M).geometry
    layers = raster_layers()
    rp = {k: (ROOT / f"data/processed_data/GAEZ/{region}/{v[0]}", v[1], v[2]) for k, v in layers.items()}
    inside, t = avail(shape)
    ok = {k: avail(shape, [v])[0] for k, v in rp.items()}
    aero = {tech: aeroway(region, tech) for tech in ("solar", "wind")}
    ok_aero = {tech: (avail(shape, geom=g)[0] if g is not None else inside) for tech, g in aero.items()}
    full = {tech: avail(shape, list(rp.values()), aero[tech])[0] for tech in ("solar", "wind")}
    cat = np.zeros(inside.shape, dtype=np.uint8)
    cat[inside & ~ok_aero["solar"]] = 6
    cat[inside & ~ok["land_cover"]] = 5
    cat[inside & ~ok["terrain_resources"]] = 4
    cat[inside & ~ok["exclusion_areas"]] = 3
    cat[full["solar"] & ~full["wind"]] = 2
    cat[full["wind"]] = 1
    cat[inside & (cat == 0) & ~ok_aero["wind"]] = 2
    km2 = RES**2 / 1e6
    stats = {f"rebuilt_{tech}_km2": full[tech].sum() * km2 for tech in ("solar", "wind")}
    stats["division_km2_raster"] = inside.sum() * km2
    return b, cat, t, stats


def main() -> None:
    reg = pd.read_csv(VER / f"{STEM}_Table_Regional.csv")
    rows, tiles, bnds = [], [], []
    for r in REGIONS:
        b, cat, t, st = division(r)
        bnds.append(b)
        tiles.append((cat, t))
        div = b.Division.iloc[0]
        for tech in ("solar", "wind"):
            tab = float(reg.query("region == @r and tech == @tech").eligible_area_km2.iloc[0])
            reb = st[f"rebuilt_{tech}_km2"]
            rows.append(dict(region=r, division=div, tech=tech, table_eligible_area_km2=round(tab, 2),
                             rebuilt_eligible_area_km2=round(reb, 2),
                             diff_km2=round(reb - tab, 2),
                             diff_pct=round(100 * (reb - tab) / tab, 2) if tab else np.nan,
                             within_5pct=bool(abs(reb - tab) <= TOL_PCT / 100 * tab),
                             division_area_km2_100m_grid=round(st["division_km2_raster"], 1)))
        print(rows[-2], rows[-1], sep="\n")
    chk = pd.DataFrame(rows)
    tot = chk.groupby("tech")[["table_eligible_area_km2", "rebuilt_eligible_area_km2"]].sum().reset_index()
    tot["region"], tot["division"] = "BD", "Bangladesh (total)"
    tot["diff_km2"] = tot.rebuilt_eligible_area_km2 - tot.table_eligible_area_km2
    tot["diff_pct"] = 100 * tot.diff_km2 / tot.table_eligible_area_km2
    tot["within_5pct"] = tot.diff_pct.abs() <= TOL_PCT
    chk = pd.concat([chk, tot], ignore_index=True).round(2)
    chk.to_csv(VER / f"{STEM}_Table_LandAvailability_Check.csv", index=False)

    # ----------------------------------------------------------- map (EPSG:32646)
    bnd = pd.concat(bnds).to_crs(CRS_M)
    cmap = mpl.colors.ListedColormap([c for _, _, c in CATS])
    fig = plt.figure(figsize=(140 * MM, 150 * MM))
    ax = fig.add_axes([0.0, 0.0, 0.66, 1.0])
    for cat, t in tiles:
        h, w = cat.shape
        ext = (t.c, t.c + w * t.a, t.f + h * t.e, t.f)
        ax.imshow(np.ma.masked_equal(cat, 0), cmap=cmap, vmin=0.5, vmax=6.5, extent=ext,
                  interpolation="nearest", origin="upper")
    bnd.boundary.plot(ax=ax, color=INK, lw=0.5)
    for _, b in bnd.iterrows():
        p = b.geometry.representative_point()
        ax.text(p.x, p.y, b.Division, ha="center", va="center", fontsize=6.5, color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.6))
    x0, x1, y0, y1 = bnd.total_bounds[[0, 2, 1, 3]]
    ax.set_xlim(x0 - 10e3, x1 + 10e3)
    ax.set_ylim(y0 - 10e3, y1 + 10e3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    # scale bar (100 km) and north arrow (grid north, EPSG:32646)
    sx, sy = x0 + 5e3, y0 + 5e3
    ax.plot([sx, sx + 100e3], [sy, sy], color=INK, lw=1.4)
    ax.text(sx + 50e3, sy + 6e3, "100 km", ha="center", va="bottom", fontsize=6.5)
    ax.annotate("N", xy=(x1 - 5e3, y1 - 5e3), xytext=(x1 - 5e3, y1 - 55e3), ha="center",
                fontsize=7.5, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK))
    lax = fig.add_axes([0.67, 0.25, 0.33, 0.5])
    lax.axis("off")
    pv = chk.query("region == 'BD' and tech == 'solar'").rebuilt_eligible_area_km2.iloc[0]
    wd = chk.query("region == 'BD' and tech == 'wind'").rebuilt_eligible_area_km2.iloc[0]
    lax.legend(handles=[Patch(fc=c, ec="#888888", lw=0.4, label=l) for _, l, c in CATS],
               loc="center left", frameon=False, title="Land class (100 m grid)",
               alignment="left", handlelength=1.4, labelspacing=0.8)
    lax.text(0.0, 0.08, f"Eligible area, rebuilt:\nPV {pv:,.0f} km²\nwind {wd:,.0f} km²\n\n"
             "UTM 46N (EPSG:32646)", transform=lax.transAxes, fontsize=6.5, va="top")
    for ext in ("png", "pdf"):
        fig.savefig(VER / f"{STEM}_Figure2_Land_Availability.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(chk.to_string())


if __name__ == "__main__":
    main()

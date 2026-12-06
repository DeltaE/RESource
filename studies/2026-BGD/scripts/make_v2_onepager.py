"""One-page A4 research summary of the Bangladesh v2 study (preliminary, confidential).

Run from the repository root:
    uv run --with cairosvg --with pypdf python studies/2026-BGD/scripts/make_v2_onepager.py
(cairosvg rasterises the repo logo; pypdf adds the logo link. Neither is a project dependency.)

Inputs (all read-only)
- studies/2026-BGD/manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2_Table_{Regional,National,
  WeatherYear_Sensitivity,Policy_Cost}.csv: every modelled or policy number in the text.
- results/Bangladesh/BD-0{1..8}/baseline_2024_20261205/resources_*.h5:
  /boundary (division outlines), /lines (OSM power=line, Geofabrik snapshot, deduplicated),
  /cells (ERA5 cells: LandAvailability_ERA5_solar, solar_CF_mean, wind_CF_mean, potential_capacity_*,
  nearest_station_distance_km, and x/y for the wind-triangle positions). All EPSG:4326 in the store.
- data/downloaded_data/OSM/geofabrik/bangladesh-latest.osm.pbf (GDAL OSM driver via pyogrio): existing
  solar/wind plants. Kept: power=plant with plant:source in {solar, wind}; power=generator with
  generator:source=wind (turbines) or ground-mounted solar (not roof, not single panels). Polygons ->
  centroids, deduplicated by osm id, clipped to the 8 divisions; MW only where tagged with a W unit.
  Written to <stem>_Table_Existing_Plants_OSM.csv.
Derived and written by this script
- <stem>_Table_Grid_Proximity.csv: capacity-weighted distance from potential capacity to the nearest
  mapped OSM connection point (/cells nearest_station_distance_km), and the share of capacity within
  10 and 25 km. Proximity only: OSM lines carry no voltage or capacity in the store.
Map: UTM 46N (EPSG:32646); no basemap tiles. Wind triangles sit at the capacity-weighted centroid of each
division's CF >= 15 % cells; only their labels are offset.
Icons are drawn with matplotlib primitives (no external icon set). Font: Lato (SIL OFL), system copy.
Outputs: <stem>_OnePager.pdf and .png (300 dpi) in the version folder.
Note: the CSVs hold no modelled LCOE, so no cost comparison is made.
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
from matplotlib import font_manager
from matplotlib.patches import Circle, Polygon as MPoly, Rectangle
from pyproj import Transformer
from shapely import affinity, wkt

ROOT = Path(__file__).resolve().parents[3]
RUN = "baseline_2024_20261205"
VER = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2"
STEM = "BD_RESource_E360_2026-12-05_v2"
PBF = ROOT / "data/downloaded_data/OSM/geofabrik/bangladesh-latest.osm.pbf"
REGIONS = [f"BD-0{i}" for i in range(1, 9)]
CRS = "EPSG:32646"
SOLAR, WIND = "#E69F00", "#0072B2"           # fixed tech colours (marks), as in make_v2_figures.py
SOLAR_TXT = "#9A6200"                        # darker amber for text on white: 5.1:1 (WCAG AA)
NAVY = "#1B2A4A"
Y2020, Y2015 = "#4A5568", "#B4BCC8"
GRID = "#1F2A44"
EXIST = "#3A3A3A"
LAND, OCEAN = "#EEEAE4", "#BFD7EA"
INK, BODY, MUTED, RULE = "#1A1A1A", "#333333", "#6B7280", "#C9CED6"
URL_RES = "https://deltae.github.io/RESource/"
LOGO_SVG = ROOT / "src/RESource/assets/logo/logo_dash_min.svg"   # read-only; mark + "RESource" wordmark
LOGO_MM = 22
AMBER_DK, RED_MUTED = "#8A5A00", "#B23A3A"   # pill fills, 5.9:1 against white text
L, R = 0.07, 0.93                            # page margins (figure fraction)

for fp in Path("/usr/share/fonts/truetype/lato").glob("Lato-*.ttf"):
    font_manager.fontManager.addfont(str(fp))
mpl.rcParams.update({"font.family": "Lato", "font.size": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": BODY,
                     "xtick.major.width": 0.5})
# type scale: 20 (title) / 12 (subtitle, headline) / 9 (body) / 7 (labels, notes); card numbers 24


def logo_png():
    """Rasterise the repo logo (600 px) in memory with cairosvg."""
    import io
    import cairosvg
    return plt.imread(io.BytesIO(cairosvg.svg2png(url=str(LOGO_SVG), output_width=600)), format="png")


def h5(r):
    return ROOT / f"results/Bangladesh/{r}/{RUN}/resources_Bangladesh_{r}_{RUN}.h5"


def read_cells():
    fr = []
    for r in REGIONS:
        d = pd.read_hdf(h5(r), "cells").reset_index(drop=True)
        d["region"] = r; d["geometry"] = d["geometry"].map(wkt.loads); fr.append(d)
    return gpd.GeoDataFrame(pd.concat(fr, ignore_index=True), geometry="geometry", crs="EPSG:4326")


def icon(kind, x, y, size, color):
    """Single-colour line icon in its own square axes (size = figure-height fraction)."""
    a = fig.add_axes([x, y, size * 11.69 / 8.27, size]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_axis_off(); a.patch.set_visible(False)
    kw = dict(color=color, lw=1.3, solid_capstyle="round")
    if kind == "sun":
        a.add_patch(Circle((0.5, 0.5), 0.18, fill=False, ec=color, lw=1.3))
        for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            a.plot([0.5 + 0.28 * np.cos(t), 0.5 + 0.42 * np.cos(t)], [0.5 + 0.28 * np.sin(t), 0.5 + 0.42 * np.sin(t)], **kw)
    elif kind == "turbine":
        a.plot([0.5, 0.46, 0.54, 0.5], [0.6, 0.05, 0.05, 0.6], **kw)
        for t in (90, 210, 330):
            r_ = np.radians(t); a.plot([0.5, 0.5 + 0.38 * np.cos(r_)], [0.6, 0.6 + 0.38 * np.sin(r_)], **kw)
        a.add_patch(Circle((0.5, 0.6), 0.04, color=color))
    elif kind == "cloud":
        for (cx_, cy_, rr) in ((0.32, 0.45, 0.15), (0.52, 0.55, 0.2), (0.7, 0.44, 0.14)):
            a.add_patch(Circle((cx_, cy_), rr, fill=False, ec=color, lw=1.3))
        a.add_patch(Rectangle((0.18, 0.3), 0.66, 0.15, color="white", zorder=3))
        a.plot([0.17, 0.84], [0.3, 0.3], zorder=4, **kw)
        for xx in (0.35, 0.52, 0.69):
            a.plot([xx, xx - 0.05], [0.2, 0.08], **kw)
    elif kind == "target":
        for rr in (0.42, 0.27, 0.12):
            a.add_patch(Circle((0.5, 0.5), rr, fill=False, ec=color, lw=1.3))
        a.add_patch(Circle((0.5, 0.5), 0.04, color=color))
    elif kind == "bulb":
        a.add_patch(mpl.patches.Arc((0.5, 0.6), 0.5, 0.5, theta1=-35, theta2=215, ec=color, lw=1.3))
        a.plot([0.3, 0.38, 0.38], [0.45, 0.3, 0.2], **kw); a.plot([0.7, 0.62, 0.62], [0.45, 0.3, 0.2], **kw)
        a.plot([0.38, 0.62], [0.2, 0.2], **kw); a.plot([0.41, 0.59], [0.1, 0.1], **kw)
        for t in (90, 30, 150):
            r_ = np.radians(t); a.plot([0.5 + 0.34 * np.cos(r_), 0.5 + 0.44 * np.cos(r_)],
                                       [0.6 + 0.34 * np.sin(r_), 0.6 + 0.44 * np.sin(r_)], **kw)
    elif kind == "pylon":
        a.plot([0.3, 0.5, 0.7], [0.02, 0.95, 0.02], **kw)
        a.plot([0.18, 0.82], [0.72, 0.72], **kw); a.plot([0.26, 0.74], [0.5, 0.5], **kw)
        a.plot([0.36, 0.62, 0.41, 0.59], [0.25, 0.5, 0.5, 0.25], color=color, lw=0.8)
    return a


def tbl(name):
    return pd.read_csv(VER / f"{STEM}_Table_{name}.csv")


def boundaries():
    fr = []
    for r in REGIONS:
        d = pd.read_hdf(ROOT / f"results/Bangladesh/{r}/{RUN}/resources_Bangladesh_{r}_{RUN}.h5", "boundary")
        d = d.copy(); d["region"] = r; d["geometry"] = d["geometry"].map(wkt.loads); fr.append(d)
    return gpd.GeoDataFrame(pd.concat(fr, ignore_index=True), geometry="geometry", crs="EPSG:4326")


def tag(s, key):
    m = re.search(rf'"{re.escape(key)}"=>"([^"]*)"', s or "")
    return m.group(1) if m else None


def to_mw(v):
    m = re.fullmatch(r"\s*([\d.]+)\s*(kW|MW|GW|W)\s*", v or "")
    return None if not m else float(m.group(1)) * {"W": 1e-6, "kW": 1e-3, "MW": 1, "GW": 1e3}[m.group(2)]


def existing_plants(bnd):
    w = "other_tags LIKE '%\"power\"=>\"plant\"%' OR other_tags LIKE '%\"power\"=>\"generator\"%'"
    rows = []
    for lyr in ("points", "multipolygons"):
        d = pyogrio.read_dataframe(PBF, layer=lyr, where=w).to_crs(3857)
        for _, x in d.iterrows():
            t, power = x.other_tags, tag(x.other_tags, "power")
            src = tag(t, f"{power}:source")
            if src not in ("solar", "wind"):
                continue
            roof = tag(t, "location") == "roof" or tag(t, "building") == "roof"
            panel = tag(t, "generator:type") == "solar_photovoltaic_panel"
            if power == "generator" and src == "solar" and (roof or panel):
                continue                       # rooftop / single-panel micro generation, not utility
            if lyr == "points":
                oid = f"node/{x.osm_id}"
            else:
                oid = f"way/{x.osm_way_id}" if pd.notna(x.osm_way_id) else f"relation/{x.osm_id}"
            c = x.geometry.centroid
            rows.append(dict(osm_id=oid, power=power, source=src, name=tag(t, "name:en") or x["name"],
                             MW=to_mw(tag(t, f"{power}:output:electricity")), x=c.x, y=c.y))
    g = gpd.GeoDataFrame(rows, geometry=gpd.points_from_xy([r["x"] for r in rows], [r["y"] for r in rows]),
                         crs=3857).drop_duplicates("osm_id")
    g = g[g.within(bnd.to_crs(3857).make_valid().union_all())].to_crs(4326)
    g["lon"], g["lat"] = g.geometry.x.round(6), g.geometry.y.round(6)
    out = g[["osm_id", "power", "source", "name", "MW", "lon", "lat"]].sort_values(["source", "osm_id"])
    out.to_csv(VER / f"{STEM}_Table_Existing_Plants_OSM.csv", index=False)
    return out


reg, nat, wy, pol = tbl("Regional"), tbl("National"), tbl("WeatherYear_Sensitivity"), tbl("Policy_Cost")
ns, nw = nat.set_index("tech").loc["solar"], nat.set_index("tech").loc["wind"]
pv_gw = ns.capacity_MW / 1e3
top2 = ns.share_capacity_top2_divisions_pct
top2_names = ns.top2_divisions.replace(";", " and ")
wind_share = nw.filtered_share_of_unfiltered_pct
wind_gw, wind_unf_gw = nw.capacity_MW / 1e3, nw.capacity_unfiltered_MW / 1e3
w = wy[wy.region == "BGD"].set_index(["year", "tech", "basis"])
chg = {y: {"PV energy": w.loc[(y, "solar", "stored"), "annual_energy_GWh_pct_vs_2024"],
           "Wind capacity\n(CF ≥ 15 %)": w.loc[(y, "wind", "stored"), "capacity_MW_pct_vs_2024"],
           "Wind energy\n(CF ≥ 15 %)": w.loc[(y, "wind", "stored"), "annual_energy_GWh_pct_vs_2024"]}
       for y in (2020, 2015)}
p = pol.set_index("quantity")["value"].astype(float)
re_now = p["Renewable share of demand at policy launch"]
re_mw = p["Renewable capacity at policy launch"]
ndc = p["NDC 3.0 renewable share of power mix target (by 2035)"]


fig = plt.figure(figsize=(8.27, 11.69))
# ---- header band
fig.add_artist(plt.Line2D([L, R], [0.972, 0.972], color=NAVY, lw=1.2))
hdr = fig.text(L, 0.962, "RESEARCH SUMMARY  ·  BANGLADESH  ·  DEC 2026", fontsize=7, color=NAVY, va="top",
               weight="semibold")
fig.canvas.draw()
px = hdr.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.014
for word, fill in (("PRELIMINARY", AMBER_DK), ("CONFIDENTIAL", RED_MUTED)):
    t = fig.text(px, 0.9575, " ".join(word), fontsize=6, color="white", va="center", weight="semibold",
                 bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=fill, ec="none"))
    fig.canvas.draw()
    px = t.get_window_extent().transformed(fig.transFigure.inverted()).x1 + 0.016
lax = fig.add_axes([R - LOGO_MM / 210, 0.968 - LOGO_MM / 297, LOGO_MM / 210, LOGO_MM / 297])
lax.imshow(logo_png(), interpolation="lanczos"); lax.set_axis_off()
fig.text(L, 0.944, "Wind and solar in Bangladesh: where the\nresource is, and how much the weather moves it",
         fontsize=20, weight="semibold", color=INK, va="top", linespacing=1.15)
fig.text(L, 0.878, "Division-level PV and wind potential from ERA5 2024, tested against weather years 2020 and 2015",
         fontsize=12, color=MUTED, va="top", weight="light")

# ---- data for map and layer stack
TR = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
P = lambda x, y: TR.transform(x, y)
HALO = [pe.withStroke(linewidth=1.6, foreground="white", alpha=0.85)]
bnd = boundaries()
b3 = bnd.to_crs(CRS)
b3["geometry"] = b3.geometry.make_valid().simplify(1500)              # 1.5 km: calms the delta islands
land = b3.union_all().buffer(0)
cells = read_cells().to_crs(CRS)
ln = []
for r in REGIONS:
    ln.append(pd.read_hdf(h5(r), "lines").reset_index().rename(columns={"index": "osm_idx"}))
ln = pd.concat(ln, ignore_index=True).drop_duplicates(subset=["osm_idx", "geometry"])
ln = gpd.GeoDataFrame(ln, geometry=ln["geometry"].map(wkt.loads), crs="EPSG:4326").to_crs(CRS)
ln = ln[ln.power == "line"]
s = reg[reg.tech == "solar"].set_index("region")
wd = reg[(reg.tech == "wind") & (reg.capacity_cf_ge_0p15_MW > 0)].set_index("region")

# ---- grid proximity (derived from /cells; written to CSV)
gp = []
for t in ("solar", "wind"):
    c, d = cells[f"potential_capacity_{t}"], cells.nearest_station_distance_km
    gp += [dict(tech=t, metric="capacity_weighted_distance_km", value=(c * d).sum() / c.sum()),
           dict(tech=t, metric="share_capacity_within_10km_pct", value=100 * c[d <= 10].sum() / c.sum()),
           dict(tech=t, metric="share_capacity_within_25km_pct", value=100 * c[d <= 25].sum() / c.sum()),
           dict(tech=t, metric="capacity_MW", value=c.sum())]
gp = pd.DataFrame(gp).assign(source="/cells nearest_station_distance_km x potential_capacity_<tech>, run " + RUN,
                             note="Distance to nearest mapped OSM connection point; no voltage or capacity data")
gp.to_csv(VER / f"{STEM}_Table_Grid_Proximity.csv", index=False)
gpv = gp.set_index(["tech", "metric"]).value
rs = reg[reg.tech == "solar"].set_index("division").mean_grid_distance_km_capweighted
kh_wind = reg[(reg.tech == "wind") & (reg.division == "Khulna")].mean_grid_distance_km_capweighted.iloc[0]

# ---- map: frameless, soft ocean, shadowed landmass
ax = fig.add_axes([0.035, 0.53, 0.55, 0.33])
minx, miny, maxx, maxy = land.bounds
m = 20e3
ax.set_xlim(minx - m, maxx + m); ax.set_ylim(miny - m, maxy + m)
yy_, xx_ = np.mgrid[0:1:200j, 0:1:200j]
y_top = (P(90, 23.2)[1] - (miny - m)) / (maxy - miny + 2 * m)          # ocean fades out by ~23.2 N
alpha = np.clip((y_top - yy_) / y_top, 0, 1) ** 0.8 * np.clip(np.minimum(xx_, 1 - xx_) / 0.2, 0, 1) ** 1.5 \
    * np.clip(yy_ / 0.15, 0, 1) ** 1.5 * 0.75
rgba = np.zeros((200, 200, 4)); rgba[..., :3] = mpl.colors.to_rgb(OCEAN); rgba[..., 3] = alpha
ax.imshow(rgba, extent=(minx - m, maxx + m, miny - m, maxy + m), origin="lower", zorder=0, interpolation="bilinear")
for i in range(6, 0, -1):                                               # stepped drop shadow
    gpd.GeoSeries([affinity.translate(land, 1.2e3 * i, -1.8e3 * i)]).plot(ax=ax, color="#5A5550", alpha=0.045,
                                                                         lw=0, zorder=1)
gpd.GeoSeries([land]).plot(ax=ax, color=LAND, ec="#A8A29A", lw=0.4, zorder=1.5)
b3.boundary.plot(ax=ax, color="white", lw=0.7, zorder=2)
ln.plot(ax=ax, color=GRID, lw=0.35, alpha=0.4, zorder=2.5)
ex = existing_plants(bnd)
for src, mk in (("solar", "o"), ("wind", "^")):
    e = ex[ex.source == src]
    if len(e):
        ax.scatter(*zip(*[P(a, b) for a, b in zip(e.lon, e.lat)]), marker=mk, s=9, facecolor="none",
                   edgecolor=EXIST, lw=0.6, zorder=2.8)
print(f"lines {len(ln)}; plants {len(ex)} ({ex.source.value_counts().to_dict()}), with MW {ex.MW.notna().sum()}")
pts = bnd.set_index("region").geometry.representative_point()
offs = {"BD-02": (0.05, 0.35)}
for r, pt in pts.items():
    gw = s.loc[r, "capacity_MW"] / 1e3
    x, y = P(pt.x + offs.get(r, (0, 0))[0], pt.y + offs.get(r, (0, 0))[1])
    ax.scatter(x, y, s=max(gw, 0.04) * 55, color=SOLAR, edgecolor="white", lw=0.8, zorder=3)
    lab = f"{s.loc[r, 'division']} {gw:.1f} GW" if gw >= 0.1 else f"{s.loc[r, 'division']} {gw*1e3:.0f} MW"
    if r == "BD-01":
        xt, ha, va = (5, 0), "left", "center"
    else:
        xt, ha, va = (0, -(max(gw, 0.04) * 55) ** 0.5 / 2 - 3), "center", "top"
    ax.annotate(lab, (x, y), xytext=xt, textcoords="offset points", ha=ha, va=va, fontsize=7, color=INK,
                zorder=4, path_effects=HALO)
for r in wd.index:                       # true location: capacity-weighted centroid of CF>=15 % cells
    c = cells[(cells.region == r) & (cells.potential_capacity_wind > 0)]; wt = c.potential_capacity_wind
    x, y = P((c.x * wt).sum() / wt.sum(), (c.y * wt).sum() / wt.sum())
    ax.scatter(x, y, marker="^", s=70, color=WIND, edgecolor="white", lw=0.8, zorder=6)
    xt, ha, va = {"BD-04": ((-5, 0), "right", "center"), "BD-01": ((0, -6), "center", "top"),
                  "BD-02": ((5, -4), "left", "top")}[r]
    ax.annotate(f"{wd.loc[r, 'capacity_cf_ge_0p15_MW']:.0f} MW", (x, y), xytext=xt, textcoords="offset points",
                ha=ha, va=va, fontsize=7, color=WIND, weight="semibold", zorder=6, path_effects=HALO)
ax.set_axis_off()
sx, sy = P(88.2, 20.95)
ax.plot([sx, sx + 100e3], [sy, sy], color=INK, lw=0.8, solid_capstyle="butt", zorder=7)
ax.text(sx + 50e3, sy + 7e3, "100 km", ha="center", va="bottom", fontsize=7, color=BODY, zorder=7)
nx, ny = P(88.35, 25.95)
ax.annotate("N", xy=(nx, ny + 45e3), xytext=(nx, ny), ha="center", va="top", fontsize=7, zorder=7,
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7))
# legend strip below the map (no frame)
lg = fig.add_axes([L, 0.482, 0.56, 0.04]); lg.set_axis_off(); lg.set_xlim(0, 1); lg.set_ylim(0, 1)
lg.text(0.0, 0.68, "PV potential", fontsize=7, color=INK, va="center", weight="semibold")
for g, xg in ((1, 0.13), (5, 0.225), (20, 0.36)):
    lg.scatter(xg, 0.68, s=g * 55 * 0.5, color=SOLAR, edgecolor="white", lw=0.6, clip_on=False)
    lg.text(xg + {1: 0.015, 5: 0.025, 20: 0.045}[g], 0.68, f"{g} GW", fontsize=7, color=BODY, va="center")
lg.text(0.13, 0.08, "key at half map scale", fontsize=6.5, color=MUTED, va="center")
lg.scatter(0.495, 0.68, marker="^", s=55, color=WIND, edgecolor="white", lw=0.8)
lg.text(0.515, 0.68, "Wind potential, CF ≥ 15 %", fontsize=7, color=BODY, va="center")
lg.scatter(0.50, 0.08, marker="o", s=9, facecolor="none", edgecolor=EXIST, lw=0.6, clip_on=False)
lg.scatter(0.522, 0.08, marker="^", s=9, facecolor="none", edgecolor=EXIST, lw=0.6, clip_on=False)
lg.text(0.54, 0.08, "Existing solar / wind plants (OSM, incomplete)", fontsize=6.5, color=MUTED, va="center")
lg.plot([0.80, 0.83], [0.68, 0.68], color=GRID, lw=0.6, alpha=0.6)
lg.text(0.84, 0.68, "Transmission (OSM)", fontsize=6.5, color=MUTED, va="center")
fig.text(L, 0.463, "ERA5 2024; RESource division outlines; UTM 46N (EPSG:32646).  "
         "Grid and plants: © OpenStreetMap contributors (ODbL).", fontsize=6.5, color=MUTED)

# ---- weather-year panel (compact)
hx = 0.66
fig.text(hx, 0.85, "WEATHER-YEAR SENSITIVITY", fontsize=7, color=NAVY, weight="semibold", va="top")
fig.text(hx, 0.835, "Same sites, other weather years", fontsize=9, color=INK, va="top")
fig.text(hx, 0.821, "National totals, change vs 2024", fontsize=7, color=MUTED, va="top")
for i, (yr, col) in enumerate(((2020, Y2020), (2015, Y2015))):
    fig.patches.append(Rectangle((0.84 + i * 0.055, 0.8135), 0.009, 0.006, color=col,
                                 transform=fig.transFigure, figure=fig))
    fig.text(0.853 + i * 0.055, 0.8165, str(yr), fontsize=7, color=BODY, va="center")
bx = fig.add_axes([0.765, 0.69, 0.185, 0.11])
cats = list(chg[2020])
bx.grid(axis="x", color="#E5E7EB", lw=0.5); bx.set_axisbelow(True)
for kk, (yr, col) in enumerate(((2020, Y2020), (2015, Y2015))):
    vals = [chg[yr][c] for c in cats]
    yy = [i + (kk - 0.5) * 0.36 for i in range(3)]
    bx.barh(yy, vals, height=0.32, color=col)
    for v, yv in zip(vals, yy):
        bx.text(v + 1 if v >= 0 else v - 1, yv, f"{v:+.0f} %" if abs(v) >= 5 else f"{v:+.1f} %",
                va="center", ha="left" if v >= 0 else "right", fontsize=6.5, color=MUTED)
bx.axvline(0, color=INK, lw=0.6)
bx.set_yticks(range(3)); bx.set_yticklabels(cats, fontsize=7, color=BODY)
bx.invert_yaxis(); bx.set_xlim(-38, 22); bx.spines["left"].set_visible(False)
bx.spines["bottom"].set_color(RULE)
bx.tick_params(axis="y", length=0); bx.tick_params(axis="x", labelsize=6.5, length=0)
bx.set_xlabel("Change vs 2024 (%)", fontsize=7, color=BODY, labelpad=2)

# ---- layer stack (exploded, sheared planes; real layers from the 2024 run)
fig.text(hx, 0.652, "MODEL LAYERS", fontsize=7, color=NAVY, weight="semibold", va="top")
sk = fig.add_axes([hx, 0.475, R - hx + 0.02, 0.165]); sk.set_axis_off()
H = maxy - miny
SH, SQ, DZ = 0.55, 0.32, 0.26                     # shear, vertical squash, plane spacing


def plane(geom, k):
    g = affinity.translate(geom, -minx, -miny)
    g = affinity.scale(g, 1 / H, 1 / H, origin=(0, 0))
    return affinity.affine_transform(g, [1, SH * SQ, 0, SQ, 0, k * DZ])


W_ = (maxx - minx) / H
layers = [("Division boundaries", None), ("Land eligibility (PV)", ("LandAvailability_ERA5_solar", "Greens")),
          ("Solar CF", ("solar_CF_mean", "YlOrBr")), ("Wind CF", ("wind_CF_mean", "Blues")),
          ("Transmission (OSM)", "lines")]
land_n = None
for k, (name, spec) in enumerate(layers):
    corners = np.array([[0, 0], [W_, 0], [W_, 1], [0, 1]])
    cc = np.c_[corners[:, 0] + SH * SQ * corners[:, 1], SQ * corners[:, 1] + k * DZ]
    sk.add_patch(MPoly(cc, closed=True, fc="white", ec="#C9CED6", lw=0.5, alpha=0.95, zorder=10 * k))
    lg_ = gpd.GeoSeries([plane(land, k)])
    if spec is None:
        lg_.plot(ax=sk, color=LAND, ec="#A8A29A", lw=0.3, zorder=10 * k + 1)
        gpd.GeoSeries([plane(g, k) for g in b3.geometry]).boundary.plot(ax=sk, color="#8A847C", lw=0.3,
                                                                         zorder=10 * k + 2)
    elif spec == "lines":
        lg_.plot(ax=sk, color=LAND, lw=0, zorder=10 * k + 1)
        gpd.GeoSeries([plane(g, k) for g in ln.geometry]).plot(ax=sk, color=GRID, lw=0.25, alpha=0.7,
                                                               zorder=10 * k + 2)
    else:
        col, cmap = spec
        v = cells[col].astype(float)
        gpd.GeoDataFrame({"v": v}, geometry=[plane(g, k) for g in cells.geometry]).plot(
            ax=sk, column="v", cmap=cmap, lw=0, zorder=10 * k + 1, vmin=v.quantile(0.02), vmax=v.quantile(0.98))
    sk.text(W_ + SH * SQ + 0.08, k * DZ + SQ * 0.5, name, fontsize=6.5, color=BODY, va="center", zorder=100)
    if k:
        for (x0_, y0_) in ((0, 0), (W_, 0)):
            sk.plot([x0_, x0_], [y0_ + (k - 1) * DZ, y0_ + k * DZ], color=MUTED, lw=0.4, ls=(0, (2, 2)),
                    zorder=10 * k - 1)
sk.set_xlim(-0.02, W_ + SH * SQ + 0.75); sk.set_ylim(-0.02, (len(layers) - 1) * DZ + SQ + 0.02)
sk.set_aspect("equal")

# ---- bottom: key findings
fig.add_artist(plt.Line2D([L, R], [0.452, 0.452], color=RULE, lw=0.5))
fig.text(L, 0.443, "KEY FINDINGS", fontsize=7, color=NAVY, weight="semibold", va="top")
fig.text(L, 0.425, "PV potential is large but concentrated; good wind is scarce and swings with the weather.",
         fontsize=12, color=INK, va="top")
cards = [
    ("sun", SOLAR_TXT, SOLAR, f"{pv_gw:.1f} GW", "of ground-mounted PV potential",
     f"fits on eligible land, and {top2:.0f} % of it sits in two divisions,\n{top2_names}."),
    ("turbine", WIND, WIND, f"{wind_share:.1f} %", "of land-based wind potential clears CF 15 %",
     f"{wind_gw:.1f} GW out of {wind_unf_gw:.1f} GW, almost all in Chittagong\nand Khulna, with a small amount in Barisal."),
    ("cloud", NAVY, NAVY, f"{chg[2020][cats[1]]:+.0f} %", "wind capacity above the CF floor in 2020",
     f"while 2015 adds {chg[2015][cats[2]]:+.0f} % wind energy. PV energy moves only\n"
     f"{chg[2020][cats[0]]:+.1f} % and {chg[2015][cats[0]]:+.1f} % in the same years."),
    ("target", NAVY, NAVY, f"{re_now:.0f} % → {ndc:.0f} %", "renewable share, 2025 to the 2035 target",
     f"From about {re_now:.0f} % of demand ({re_mw:.0f} MW) at the 2025\npolicy launch to the NDC 3.0 target of {ndc:.0f} % of the power mix."),
    ("pylon", Y2020, Y2020, f"{gpv['solar', 'capacity_weighted_distance_km']:.0f} km",
     "Grid proximity (OSM, no voltage data)",
     f"capacity-weighted distance from PV potential to mapped lines;\n"
     f"{gpv['solar', 'share_capacity_within_25km_pct']:.0f} % within 25 km. By division {rs.min():.0f}–{rs.max():.0f} km; "
     f"Khulna wind {kh_wind:.0f} km."),
]
for i, (ic, tcol, bar, big, lead, body) in enumerate(cards):
    cx_, cy = (L, 0.52)[i % 2], 0.39 - (i // 2) * 0.097
    fig.add_artist(plt.Line2D([cx_, cx_], [cy - 0.08, cy + 0.004], color=bar, lw=1.5))
    icon(ic, cx_ + 0.013, cy - 0.027, 0.027, tcol)
    fig.text(cx_ + 0.065, cy, big, fontsize=24, weight="regular", color=tcol, va="top")
    fig.text(cx_ + 0.015, cy - 0.037, lead, fontsize=9, color=INK, va="top", weight="semibold")
    fig.text(cx_ + 0.015, cy - 0.054, body, fontsize=8.5, color=BODY, va="top", linespacing=1.3)
# emphasis panel: solid navy, white text, lightbulb icon; aligned to the grid card row
wx, wy_ = 0.52, 0.39 - 2 * 0.097
fig.add_artist(mpl.patches.FancyBboxPatch((wx, wy_ - 0.1), R - wx, 0.104, boxstyle="round,pad=0,rounding_size=0.006",
                                              fc=NAVY, ec="none", transform=fig.transFigure, zorder=-5))
icon("bulb", wx + 0.016, wy_ - 0.052, 0.034, "white")
fig.text(wx + 0.075, wy_ - 0.012, "WHY IT MATTERS", fontsize=7.5, color="white", weight="bold", va="top")
fig.text(wx + 0.075, wy_ - 0.028, "Plans that rest on a single weather year can\nmisjudge wind by a quarter. Division-level,\n"
         "multi-year resource maps give planners and\nfunders a firmer base for the 2035 target.",
         fontsize=9, color="white", va="top", linespacing=1.3, weight="semibold")

# ---- footer
fig.add_artist(plt.Line2D([L, R], [0.07, 0.07], color=NAVY, lw=0.8))
fs = dict(fontsize=6.5, color=MUTED, va="top")
t1 = fig.text(L, 0.058, "Preliminary stage of study  ·  Confidential, not for distribution  ·  Built with ", **fs)
fig.canvas.draw()


def after(t, txt, url=None, color=MUTED):
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    return fig.text(bb.x1, 0.058, txt, url=url, **{**fs, "color": color})


t2 = after(t1, "RESource", URL_RES, NAVY)
t3 = after(t2, "  ·  Lead author: ")
after(t3, "Md Eliasinul Islam", "https://eliasinul.com", NAVY)
fig.text(L, 0.045, "Data: ERA5, GWA, GAEZ, OSM (ODbL)  ·  Policy: NDC 3.0", **fs)

out = VER / f"{STEM}_OnePager"
fig.savefig(f"{out}.pdf"); fig.savefig(f"{out}.png", dpi=300)
# matplotlib does not emit links for images: add the header-logo link with pypdf
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
pw_, ph_ = 8.27 * 72, 11.69 * 72
x0, y0 = (R - LOGO_MM / 210) * pw_, (0.968 - LOGO_MM / 297) * ph_
wr = PdfWriter(clone_from=PdfReader(f"{out}.pdf"))
wr.add_annotation(page_number=0, annotation=Link(rect=(x0, y0, x0 + LOGO_MM / 210 * pw_, y0 + LOGO_MM / 297 * ph_),
                                                 url=URL_RES))
wr.write(f"{out}.pdf")
print(out)

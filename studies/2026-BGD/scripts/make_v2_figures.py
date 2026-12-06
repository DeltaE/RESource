"""Make Figures 1 and 3-6 of manuscript v2 (Energy 360) from the v2 tables and run stores.

Run from the repository root:
    uv run python studies/2026-BGD/scripts/make_v2_figures.py

Inputs (read-only)
- studies/2026-BGD/manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2_Table_*.csv
- results/Bangladesh/BD-0{1..8}/<BGD_RUN>/resources_*.h5 (keys /boundary, /cells; default run
  baseline_2024_20261205)
  for division outlines and clipped ERA5 cell polygons (EPSG:4326; areas from /cells geom_area_km2,
  computed by RESource in EPSG:32646).
- studies/2026-BGD/weather_year/ranking_1995_2024.csv (Figure 6)

Outputs: <stem>_FigureN_<Slug>.png (300 dpi) and .pdf in the version folder.
A division without outputs (none in the 20261205 run) is drawn hatched grey, never as zero.
Wind bars and supply curves show the unfiltered land-based capacity (light) and the part at or
above the configured 15 % CF floor (dark), which is the stored headline capacity.
Figure 2 (land availability) is produced by make_v2_landmap.py and Figure 7 by
era5_hourly_weather_years.py; neither is touched here.
"""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from shapely import wkt

ROOT = Path(__file__).resolve().parents[3]
RUN = os.environ.get("BGD_RUN", "baseline_2024_20261205")
VER = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2"
STEM = "BD_RESource_E360_2026-12-05_v2"
WY = ROOT / "studies/2026-BGD/weather_year/ranking_1995_2024.csv"
REGIONS = [f"BD-0{i}" for i in range(1, 9)]
MM = 1 / 25.4
SINGLE, DOUBLE = 90 * MM, 190 * MM

# Fixed colours across all figures. Techs: Okabe-Ito; divisions: Paul Tol "muted".
TECH = {"solar": "#E69F00", "wind": "#0072B2"}
TECH_LABEL = {"solar": "PV", "wind": "Wind"}
DIV = {
    "Barisal": "#332288", "Chittagong": "#999933", "Dhaka": "#CC6677", "Khulna": "#117733", "Mymensingh": "#882255",
    "Rajshahi": "#DDCC77", "Rangpur": "#88CCEE", "Sylhet": "#44AA99",
}
NA_FACE, NA_HATCH = "#DDDDDD", "////"
INK, MUTED = "#222222", "#666666"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.edgecolor": INK,
    "pdf.fonttype": 42, "savefig.dpi": 300, "hatch.linewidth": 0.5, "hatch.color": "#888888",
})


def tbl(name: str) -> pd.DataFrame:
    return pd.read_csv(VER / f"{STEM}_Table_{name}.csv")


def h5(region: str) -> Path:
    return ROOT / f"results/Bangladesh/{region}/{RUN}/resources_Bangladesh_{region}_{RUN}.h5"


def read_geo(key: str) -> gpd.GeoDataFrame:
    frames = []
    for r in REGIONS:
        d = pd.read_hdf(h5(r), key)
        d = d.reset_index() if key == "cells" else d
        d["region"] = r
        d["geometry"] = d["geometry"].map(wkt.loads)
        frames.append(d)
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")


def save(fig, n: int, slug: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(VER / f"{STEM}_Figure{n}_{slug}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def panel(ax, letter: str) -> None:
    ax.set_title(f"({letter})", loc="left", fontweight="bold", pad=3)


def map_axes(ax) -> None:
    ax.set_aspect(1 / np.cos(np.deg2rad(23.7)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(87.9, 92.8)
    ax.set_ylim(20.5, 26.75)


def scale_bar(ax, x0=88.1, y0=20.85, km=100) -> None:
    dlon = km / (111.32 * np.cos(np.deg2rad(y0)))
    ax.plot([x0, x0 + dlon], [y0, y0], color=INK, lw=1.2)
    ax.text(x0 + dlon / 2, y0 + 0.1, f"{km} km", ha="center", va="bottom", fontsize=6)
    ax.annotate("N", xy=(92.55, 26.55), xytext=(92.55, 26.05), ha="center", fontsize=7,
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK))


# ---------------------------------------------------------------- Figure 1
def figure1(bnd, cells) -> None:
    cov = tbl("Coverage")
    fig = plt.figure(figsize=(DOUBLE, 92 * MM))
    ax = fig.add_axes([0.0, 0.08, 0.40, 0.86])
    na = set(cov.loc[~cov.solar_outputs, "division"])
    cells.boundary.plot(ax=ax, color="#BBBBBB", lw=0.3)
    for _, b in bnd.iterrows():
        miss = b.Division in na
        gpd.GeoSeries([b.geometry]).plot(ax=ax, facecolor=NA_FACE if miss else "none",
                                         hatch=NA_HATCH if miss else None, edgecolor=INK, lw=0.7,
                                         alpha=0.85 if miss else 1)
        p = b.geometry.representative_point()
        n = int(cov.loc[cov.division == b.Division, "n_cells"].iloc[0])
        label = f"{b.Division}\n{n} cells" + ("\nnot assessed" if miss else "")
        ax.text(p.x, p.y, label, ha="center", va="center", fontsize=6, color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    map_axes(ax)
    scale_bar(ax)
    panel(ax, "a")
    ax.legend(handles=([Patch(fc=NA_FACE, hatch=NA_HATCH, ec=INK, lw=0.5, label="Not assessed (no outputs)")] if na else [])
              + [Patch(fc="none", ec="#BBBBBB", lw=0.6, label="ERA5 0.25° cell")],
              loc="upper left", bbox_to_anchor=(0.0, -0.1), frameon=False, ncol=2)

    # (b) schematic
    sx = fig.add_axes([0.45, 0.02, 0.55, 0.92])
    sx.set_xlim(-0.1, 10.1)
    sx.set_ylim(-0.4, 10.1)
    sx.axis("off")
    sx.set_title("(b)", loc="left", fontweight="bold", pad=3)

    def box(x, y, w, h, txt, fc="#F2F2F2"):
        sx.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc=fc, ec=INK, lw=0.6))
        sx.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.3)

    def arrow(*pts):
        """Orthogonal connector through the given points; arrow head on the last segment."""
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            sx.plot(xs, ys, color=INK, lw=0.7, solid_capstyle="butt")
        sx.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                     color=INK, shrinkA=0, shrinkB=1))

    w, h = 2.9, 1.25
    sx.text(1.75, 9.6, "Weather", ha="center", fontsize=7, fontweight="bold", color=TECH["wind"])
    sx.text(8.05, 9.6, "Land", ha="center", fontsize=7, fontweight="bold", color=MUTED)
    box(0.3, 7.9, w, h, "ERA5 hourly, 2024\n0.25° (wind, irradiance)")
    box(0.3, 5.9, w, h, "Global Wind Atlas\nwind-speed scaling")
    box(0.3, 3.9, w, h, "atlite conversion\nhourly CF per cell")
    box(6.6, 7.9, w, h, "Division boundaries\n+ ERA5 cell grid")
    box(6.6, 5.9, w, h, "GAEZ land cover, OSM\nexclusions")
    box(6.6, 3.9, w, h, "Eligible area (km²)\n× capacity density")
    box(3.45, 1.9, w, h, "Capacity (MW)\nper cell", fc="#FFFFFF")
    box(3.45, 0.0, w, h, "Energy (MWh), supply\ncurves, CF statistics", fc="#FFFFFF")
    arrow((1.75, 7.85), (1.75, 7.2))
    arrow((1.75, 5.85), (1.75, 5.2))
    arrow((8.05, 7.85), (8.05, 7.2))
    arrow((8.05, 5.85), (8.05, 5.2))
    # Land -> capacity: down the land column, then left into the capacity box.
    arrow((8.05, 3.85), (8.05, 2.525), (6.42, 2.525))
    # Weather CF -> energy: down the weather column, then right into the energy box.
    arrow((1.75, 3.85), (1.75, 0.625), (3.38, 0.625))
    arrow((4.9, 1.85), (4.9, 1.3))
    save(fig, 1, "StudyArea_Workflow")


# ---------------------------------------------------------------- Figure 3
def figure2(bnd, cells) -> None:
    reg = tbl("Regional")
    c = tbl("Cells").query("tech == 'solar'")
    g = cells.merge(c[["cell", "eligible_area_km2"]], on="cell", how="left")
    g["share"] = 100 * g.eligible_area_km2 / g.geom_area_km2
    na_divs = set(reg.loc[~reg.has_outputs, "division"])

    fig = plt.figure(figsize=(DOUBLE, 95 * MM))
    ax = fig.add_axes([0.0, 0.06, 0.42, 0.88])
    have = g[g.share.notna()]
    cmap = plt.get_cmap("viridis_r")
    norm = mpl.colors.Normalize(0, float(np.ceil(have.share.max() / 10) * 10))
    have.plot(ax=ax, column="share", cmap=cmap, norm=norm, edgecolor="white", lw=0.15)
    if na_divs:
        g[g.Division.isin(na_divs)].plot(ax=ax, facecolor=NA_FACE, hatch=NA_HATCH, edgecolor="white", lw=0.15)
    bnd.boundary.plot(ax=ax, color=INK, lw=0.5)
    map_axes(ax)
    scale_bar(ax)
    panel(ax, "a")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Eligible share of cell area (%)")
    cb.outline.set_linewidth(0.4)
    if na_divs:
        ax.legend(handles=[Patch(fc=NA_FACE, hatch=NA_HATCH, ec="#888888", lw=0.4, label="Not assessed")],
                  loc="upper left", bbox_to_anchor=(0.0, -0.1), frameon=False)

    order = (reg.query("tech == 'solar' and has_outputs").sort_values("capacity_MW").division.tolist()
             + sorted(na_divs))
    ypos = np.arange(len(order))
    for k, tech in enumerate(("solar", "wind")):
        bx = fig.add_axes([0.55 + k * 0.235, 0.12, 0.19, 0.80])
        d = reg[reg.tech == tech].set_index("division").reindex(order)
        gw = (d.capacity_unfiltered_MW if tech == "wind" else d.capacity_MW) / 1000
        bx.barh(ypos, gw.fillna(0), color=TECH[tech], height=0.7,
                alpha=0.35 if tech == "wind" else 1)
        if tech == "wind":
            bx.barh(ypos, (d.capacity_MW / 1000).fillna(0), color=TECH[tech], height=0.7)
        xmax = gw.max() * 1.32
        for y, div in enumerate(order):
            if div in na_divs:
                bx.barh(y, xmax, color=NA_FACE, hatch=NA_HATCH, height=0.7, ec="none")
                bx.text(xmax * 0.5, y, "not assessed", ha="center", va="center", fontsize=6,
                        bbox=dict(fc="white", ec="none", pad=0.5))
            else:
                bx.text(gw[div] + xmax * 0.02, y, f"{gw[div]:.2f}" if gw[div] < 0.1 else f"{gw[div]:.1f}", va="center", fontsize=6)
        bx.set_xlim(0, xmax)
        bx.set_yticks(ypos, order if k == 0 else [""] * len(order))
        bx.tick_params(axis="y", length=0)
        bx.set_xlabel(f"{TECH_LABEL[tech]} capacity (GW)")
        panel(bx, "bc"[k])
        if tech == "wind":
            bx.legend(handles=[Patch(fc=TECH["wind"], label="Cells with CF ≥ 15%"),
                               Patch(fc=TECH["wind"], alpha=0.35, label="Cells with CF < 15%")],
                      loc="lower left", frameon=False, bbox_to_anchor=(0.0, 1.04), ncol=1)
    save(fig, 3, "Eligibility_Capacity")


# ---------------------------------------------------------------- Figure 3
def figure3() -> None:
    sc = tbl("SupplyCurve_CF")
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 70 * MM), sharey=True)
    for ax, tech, letter in zip(axes, ("solar", "wind"), "ab"):
        d = sc[(sc.tech == tech) & (sc.sc_capacity_MW > 0)].sort_values("rank_cf")
        x0 = (d.cum_capacity_MW - d.sc_capacity_MW) / 1000
        ax.bar(x0, d.cf_mean_ts * 100, width=d.sc_capacity_MW / 1000, align="edge",
               color=d.division.map(DIV), lw=0)
        ax.set_xlim(0, d.cum_capacity_MW.max() / 1000 * 1.01)
        ax.set_xlabel("Cumulative capacity (GW)")
        panel(ax, letter)
        ax.text(0.98, 0.95, TECH_LABEL[tech], transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, fontweight="bold")
        if tech == "wind":
            ax.axhline(15, color=INK, lw=0.8, ls="--")
            ax.text(d.cum_capacity_MW.max() / 1000 * 0.98, 15.6, "15% CF floor", ha="right", fontsize=6)
    axes[0].set_ylabel("Mean capacity factor, 2024 (%)")
    axes[0].set_ylim(0, 22)
    fig.legend(handles=[Patch(fc=c, label=k) for k, c in DIV.items()], loc="lower center", ncol=8,
               frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    save(fig, 4, "Supply_Curves")


# ---------------------------------------------------------------- Figure 4
def figure4() -> None:
    mon = tbl("Monthly_National")
    nat = tbl("National").set_index("tech")
    hourly = {t: tbl(f"Hourly_National_{t}").assign(time=lambda d: pd.to_datetime(d.time)).set_index("time").cf
              for t in ("solar", "wind")}
    fig = plt.figure(figsize=(DOUBLE, 120 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    m = np.arange(1, 13)
    for t in ("solar", "wind"):
        ax.plot(m, mon[f"{t}_cf"] * 100, color=TECH[t], lw=1.5, marker="o" if t == "solar" else "s", ms=3)
        ax.text(12.3, mon[f"{t}_cf"].iloc[-1] * 100, TECH_LABEL[t], color=INK, va="center", fontsize=6.5)
    ax.set_xticks(m, list("JFMAMJJASOND"))
    ax.set_xlim(0.5, 13.3)
    ax.set_ylim(0, 28)
    ax.set_xlabel("Month, 2024")
    ax.set_ylabel("Monthly mean CF (%)")
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1:])
    for t in ("solar", "wind"):
        daily = hourly[t].resample("D").mean() * 100
        ax.plot(daily.index, daily, color=TECH[t], lw=0.8, label=TECH_LABEL[t])
        p10 = nat.loc[t, "daily_cf_p10"] * 100
        ax.axhline(p10, color=TECH[t], lw=0.8, ls="--")
        ax.text(pd.Timestamp("2025-01-02"), p10, f"{TECH_LABEL[t]} P10", va="center", fontsize=6)
        s, e = pd.Timestamp(nat.loc[t, "longest_run_start"]), pd.Timestamp(nat.loc[t, "longest_run_end"])
        ax.axvspan(s, e + pd.Timedelta(days=1), color=TECH[t], alpha=0.18, lw=0)
        ax.annotate(f"{TECH_LABEL[t]} run {s:%d %b}–{e:%d %b}", xy=(s, 0), xytext=(s, -0.2),
                    textcoords=("data", "axes fraction"), xycoords=("data", "axes fraction"),
                    fontsize=6, ha="center", va="top", color=INK)
    ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b"))
    ax.set_ylim(0, None)
    ax.set_ylabel("Daily mean CF (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, ncol=2)
    panel(ax, "b")

    # Season names from figure_specs.md; November is in both NDJF and ON as named there.
    seasons = {"NDJF": [11, 12, 1, 2], "MAM": [3, 4, 5], "JJAS": [6, 7, 8, 9], "ON": [10, 11]}
    styles = {"NDJF": "-", "MAM": "--", "JJAS": ":", "ON": "-."}
    for k, t in enumerate(("solar", "wind")):
        ax = fig.add_subplot(gs[1, k])
        s = hourly[t]
        for name, months in seasons.items():
            sub = s[s.index.month.isin(months)]
            prof = sub.groupby(sub.index.hour).mean() * 100
            ax.plot(prof.index, prof.values, color=TECH[t], ls=styles[name], lw=1.1, label=name)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlim(0, 23)
        ax.set_ylim(0, None)
        ax.set_xlabel("Hour of day (local time, UTC+6)")
        ax.set_ylabel(f"{TECH_LABEL[t]} mean hourly CF (%)")
        panel(ax, "c" if k == 0 else "d")
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.legend(handles=[mpl.lines.Line2D([], [], color=INK, ls=v, lw=1.1, label=lab) for (k, v), lab in zip(styles.items(), (
        "NDJF  Nov–Feb", "MAM  Mar–May", "JJAS  Jun–Sep", "ON  Oct–Nov"))],
              loc="lower left", bbox_to_anchor=(0, 0.05), frameon=False, title="Season (c, d)")
    save(fig, 5, "Temporal_Profiles")


# ---------------------------------------------------------------- Figure 5
def figure5() -> None:
    wy = pd.read_csv(WY)
    lab = {2024: "#000000", 2023: "#D55E00", 2015: "#D55E00", 2011: "#666666"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 72 * MM), gridspec_kw=dict(width_ratios=[1, 1.5]))
    a.axhline(0, color="#BBBBBB", lw=0.5)
    a.axvline(0, color="#BBBBBB", lw=0.5)
    a.scatter(wy.z_ws100_ann, wy.z_ssrd_ann, s=12, color="#9E9E9E", ec="white", lw=0.4, zorder=2)
    for y, c in lab.items():
        r = wy[wy.year == y].iloc[0]
        a.scatter(r.z_ws100_ann, r.z_ssrd_ann, s=22, color=c, ec="white", lw=0.5, zorder=3,
                  marker="D" if y == 2024 else "o")
        off = (-6, -9) if y == 2011 else (4, 3)
        a.annotate(str(y), (r.z_ws100_ann, r.z_ssrd_ann), xytext=off, ha="right" if y == 2011 else "left", textcoords="offset points",
                   fontsize=6.5, color=INK, fontweight="bold" if y == 2024 else "normal")
    lim = float(np.ceil(np.abs(wy[["z_ws100_ann", "z_ssrd_ann"]]).to_numpy().max() * 2) / 2) + 0.3
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xlabel("Annual 100 m wind-speed anomaly (z, SD)")
    a.set_ylabel("Annual SSRD anomaly (z, SD)")
    panel(a, "a")

    d = wy.sort_values("year")
    cols = [lab.get(y, "#BDBDBD") if y in (2024, 2023, 2015) else "#BDBDBD" for y in d.year]
    b.bar(d.year, d.distance, color=cols, width=0.75)
    for y in (2024, 2023, 2015):
        r = d[d.year == y].iloc[0]
        b.text(y, r.distance + 0.03, f"rank {int(r['rank'])}", ha="center", fontsize=6)
    b.set_xlabel("Year")
    b.set_ylabel("Distance to climatology (–)")
    b.set_xlim(1994.3, 2024.7)
    b.set_xticks(range(1995, 2025, 5))
    panel(b, "b")
    fig.subplots_adjust(wspace=0.3)
    save(fig, 6, "Weather_Year")


def main() -> None:
    bnd = read_geo("boundary")
    cells = read_geo("cells")
    figure1(bnd, cells)
    figure2(bnd, cells)
    figure3()
    figure4()
    figure5()


if __name__ == "__main__":
    main()

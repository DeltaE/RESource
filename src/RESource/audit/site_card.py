"""Site audit cards: one evidence page per candidate site, built from pluggable sections.

A card answers "would this site survive a look at reality?" by putting next to each
other, for one store cell:

* model values (capacity factor from ERA5 and GWA, LCOE, potential, land share);
* built plants nearby (from :mod:`RESource.audit.validation`);
* the routed grid connection and the access road (from :mod:`RESource.grid_routing`,
  :mod:`RESource.access_roads`), with detour and friction factors;
* grid capacity evidence (node headroom of the routed target; regional path ATC);
* a map: cell outline, plants, route, road, optional imagery basemap.

Sections are functions ``section(ctx) -> Section | None`` registered with
:func:`register`; a section that has no evidence for a site returns None and is left
out, so a card never shows invented values. Basemaps are **off by default**: imagery
needs network access and carries its provider's terms. Name an ``xyzservices`` provider
(e.g. ``Esri.WorldImagery``) to switch it on; its attribution is printed on the map.

Usage::

    uv run python -m RESource.audit.site_card STORE.h5 --tech wind --top 20 \
        --routing DIR/routing_cells.csv --routes DIR/routing_paths.gpkg \
        --access DIR/access_roads_cells.csv --plants DIR/validation_plants.gpkg \
        --out notebooks/<study>/outputs/site_cards
"""

from __future__ import annotations

import argparse
import html
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

Row = tuple[str, Any, str, str]  # label, value, unit, source


@dataclass
class Section:
    title: str
    rows: list[Row] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class SiteContext:
    """Everything a section may read for one cell. Optional parts may be None."""

    cell_id: str
    tech: str
    cell: pd.Series
    geometry: Any  # shapely, EPSG:4326
    store: Path
    routing: pd.DataFrame | None = None  # routing_cells.csv
    routes: gpd.GeoDataFrame | None = None  # routing_paths.gpkg
    access: pd.DataFrame | None = None  # access_roads_cells.csv
    roads: gpd.GeoDataFrame | None = None  # access_roads.gpkg
    plants: gpd.GeoDataFrame | None = None  # validation_plants.gpkg
    transfer_summary: pd.DataFrame | None = None  # grid_capacity.path_summary
    radius_km: float = 25.0
    extra: dict[str, Any] = field(default_factory=dict)


def _v(s: pd.Series, key: str) -> Any:
    v = s.get(key, np.nan)
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def _rows(ctx: SiteContext, spec: list[tuple[str, str, str]], src: str) -> list[Row]:
    out = []
    for label, key, unit in spec:
        v = _v(ctx.cell, key.format(t=ctx.tech))
        if v is not None:
            out.append((label, v, unit, src))
    return out


def model_section(ctx: SiteContext) -> Section | None:
    t = ctx.tech
    spec = [
        ("Capacity factor, ERA5-based (mean)", "{t}_CF_mean", "-"),
        ("Screening LCOE", "lcoe_{t}", "$/MWh"),
        ("LCOE at cell capacity", "lcoe_actualCap_{t}", "$/MWh"),
        ("Potential capacity", "potential_capacity_{t}", "MW"),
        ("Developable area", "Developable_area_{t}", "km²"),
        ("Land availability share", "LandAvailability_ERA5_{t}", "-"),
        ("Straight distance to grid (store)", "nearest_station_distance_km", "km"),
    ]
    if t == "wind":
        spec += [
            ("Wind speed, ERA5", "windspeed_ERA5", "m/s"),
            ("Wind speed, GWA", "windspeed_gwa", "m/s"),
            ("IEC class (extreme loads)", "IEC_Class_ExLoads", "-"),
        ]
    rows = _rows(ctx, spec, "store")
    sec = Section("Model values", rows)
    era5, gwa = _v(ctx.cell, "windspeed_ERA5"), _v(ctx.cell, "windspeed_gwa")
    if t == "wind" and era5 and gwa:
        sec.notes.append(f"GWA/ERA5 wind speed ratio {gwa / era5:.2f} (bias-correction signal).")
    return sec if rows else None


def routing_section(ctx: SiteContext) -> Section | None:
    if ctx.routing is None or ctx.cell_id not in ctx.routing.index:
        return None
    r = ctx.routing.loc[ctx.cell_id]
    spec = [
        ("Straight line to grid", "straight_km", "km"),
        ("Routed line length", "routed_length_km", "km"),
        ("Cost-equivalent length", "routed_cost_equiv_km", "km"),
        ("Detour factor", "detour_factor", "-"),
        ("Friction factor", "friction_factor", "-"),
        ("Target type", "routed_target_power", ""),
        ("Target voltage", "routed_target_voltage_v", "V"),
        ("Connection moved vs straight", "connection_shift_km", "km"),
        (f"LCOE straight ({ctx.tech})", f"lcoe_straight_{ctx.tech}", "$/MWh"),
        (f"LCOE routed ({ctx.tech})", f"lcoe_routed_{ctx.tech}", "$/MWh"),
    ]
    rows = [(lab, _v(r, k), u, "grid_routing") for lab, k, u in spec if _v(r, k) is not None]
    sec = Section("Grid connection (routed)", rows)
    if "headroom_mw" in r and pd.notna(r.get("headroom_mw")):
        sec.rows.append(("Target node headroom", r["headroom_mw"], "MW", "grid_capacity"))
    return sec if rows else None


def access_section(ctx: SiteContext) -> Section | None:
    if ctx.access is None or ctx.cell_id not in ctx.access.index:
        return None
    r = ctx.access.loc[ctx.cell_id]
    spec = [
        ("Straight distance to usable road", "road_straight_km", "km"),
        ("Nearest road class", "road_class", ""),
        ("Routed road access", "road_routed_km", "km"),
        ("Road access cost", "road_cost_musd", "M$"),
    ]
    rows = [(lab, _v(r, k), u, "access_roads") for lab, k, u in spec if _v(r, k) is not None]
    return Section("Access road", rows) if rows else None


def plants_section(ctx: SiteContext) -> Section | None:
    if ctx.plants is None or ctx.plants.empty:
        return None
    from RESource.audit.validation import TECHS  # noqa: F401  (keeps the link explicit)

    cell = ctx.plants[ctx.plants["cell"].astype(str) == str(ctx.cell_id)]
    centre = gpd.GeoSeries([ctx.geometry.centroid], crs="EPSG:4326").to_crs("EPSG:6933").iloc[0]
    p = ctx.plants.to_crs("EPSG:6933")
    near = p[p.geometry.distance(centre) <= ctx.radius_km * 1000]
    rows: list[Row] = [
        ("Plants in this cell", int(len(cell)), "", "validation"),
        (f"Plants within {ctx.radius_km:g} km", int(len(near)), "", "validation"),
    ]
    for tech, g in near.groupby("technology"):
        mw = g["capacity_mw"].sum(min_count=1)
        rows.append(
            (
                f"  {tech} nearby (capacity known)",
                None if pd.isna(mw) else mw,
                "MW",
                ",".join(sorted(g["source"].unique())),
            )
        )
    sec = Section("Built plants", rows)
    if len(cell) and cell["eligible"].astype(str).eq("False").any():
        sec.notes.append(
            "A plant sits in this cell although the model excludes it: review the exclusion layers."
        )
    return sec


def transfer_section(ctx: SiteContext) -> Section | None:
    t = ctx.transfer_summary
    if t is None or t.empty:
        return None
    rows = []
    for _, r in t.iterrows():
        for kind in ("ttc", "atc"):
            lo, mid = r.get(f"{kind}_p05_mw"), r.get(f"{kind}_p50_mw")
            if lo is None or mid is None or pd.isna(lo) or pd.isna(mid):
                continue  # not published for this path: say nothing rather than nan
            rows.append(
                (
                    f"{r['path']} {r['direction']} {kind.upper()} p05 / p50",
                    f"{lo:.0f} / {mid:.0f}",
                    "MW",
                    str(r.get("source", "grid_capacity")),
                )
            )
    if not rows:
        return None
    return Section(
        "Regional transfer capability",
        rows,
        ["Path-level limits: they bound exports from the region, not this site's connection."],
    )


SectionFn = Callable[[SiteContext], Section | None]
_SECTIONS: dict[str, SectionFn] = {
    "model": model_section,
    "routing": routing_section,
    "access": access_section,
    "plants": plants_section,
    "transfer": transfer_section,
}


def register(name: str, fn: SectionFn) -> None:
    """Add a section (e.g. a local constraints register, a field-visit note)."""
    _SECTIONS[name] = fn


def build_sections(ctx: SiteContext, names: list[str] | None = None) -> list[Section]:
    return [s for n in (names or list(_SECTIONS)) if (s := _SECTIONS[n](ctx)) is not None]


def draw_map(ctx: SiteContext, path: Path, basemap: str | None = None) -> Path:
    """Cell outline, route, nearby roads and plants; optional imagery basemap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crs = "EPSG:3857"
    cell = gpd.GeoSeries([ctx.geometry], crs="EPSG:4326").to_crs(crs)
    xmin, ymin, xmax, ymax = cell.total_bounds
    pad = max(xmax - xmin, ymax - ymin) * 0.6
    box = (xmin - pad, ymin - pad, xmax + pad, ymax + pad)
    fig, ax = plt.subplots(figsize=(6, 6))
    from shapely.geometry import box as sbox

    clip = gpd.GeoSeries([sbox(*box)], crs=crs)
    if ctx.roads is not None and not ctx.roads.empty:
        r = gpd.clip(ctx.roads.to_crs(crs), clip)
        if not r.empty:
            r.plot(ax=ax, color="#8a6d3b", linewidth=0.8, label="usable road")
    if ctx.routes is not None and not ctx.routes.empty:
        rt = ctx.routes[ctx.routes["cell"].astype(str) == str(ctx.cell_id)]
        if not rt.empty:
            rt.to_crs(crs).plot(ax=ax, color="#c0392b", linewidth=2, label="routed connection")
    if ctx.plants is not None and not ctx.plants.empty:
        p = gpd.clip(ctx.plants.to_crs(crs), clip)
        for tech, colour, marker in (("wind", "#1f4e79", "1"), ("solar", "#d68910", "s")):
            g = p[p["technology"] == tech]
            if not g.empty:
                g.representative_point().plot(
                    ax=ax, color=colour, marker=marker, markersize=30, label=f"built {tech}"
                )
    cell.boundary.plot(ax=ax, color="black", linewidth=1.5, label="cell")
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    if basemap:
        import contextily as cx
        import xyzservices.providers as xyz

        provider = xyz.query_name(basemap)
        cx.add_basemap(ax, source=provider, crs=crs, attribution=provider.get("attribution"))
    ax.set_axis_off()
    ax.legend(loc="lower left", fontsize=7, frameon=True)
    ax.set_title(f"{ctx.cell_id} ({ctx.tech})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.3g}" if abs(v) < 10 else f"{v:,.1f}"
    return html.escape(str(v))


def render_html(ctx: SiteContext, sections: list[Section], map_file: str | None) -> str:
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>Site audit: {html.escape(ctx.cell_id)}</title>",
        "<style>body{font:14px system-ui,sans-serif;max-width:900px;margin:2em auto;color:#222}"
        "table{border-collapse:collapse;width:100%;margin-bottom:1em}"
        "td{border-bottom:1px solid #ddd;padding:3px 6px}td.v{text-align:right}"
        "td.s{color:#888;font-size:12px}.note{background:#fff4e0;padding:6px;margin:4px 0}"
        "</style></head><body>",
        f"<h1>Site audit: {html.escape(ctx.cell_id)}</h1>",
        f"<p>Technology: {ctx.tech}. Store: <code>{html.escape(str(ctx.store))}</code></p>",
    ]
    if map_file:
        parts.append(f"<img src='{html.escape(map_file)}' style='max-width:100%'>")
    for s in sections:
        parts.append(f"<h2>{html.escape(s.title)}</h2><table>")
        for label, v, unit, src in s.rows:
            parts.append(
                f"<tr><td>{html.escape(label)}</td><td class='v'>{_fmt(v)}</td>"
                f"<td>{html.escape(unit)}</td><td class='s'>{html.escape(src)}</td></tr>"
            )
        parts.append("</table>")
        parts += [f"<div class='note'>{html.escape(n)}</div>" for n in s.notes]
    parts.append(
        "<h2>Reviewer checklist</h2><ul>"
        "<li>Imagery: is the land free of buildings, water, steep slopes?</li>"
        "<li>Access: is the nearest road passable for heavy transport?</li>"
        "<li>Grid: does the target node have capacity (study, queue)?</li>"
        "<li>Plants: do nearby plants confirm the resource and the permitting climate?</li>"
        "</ul></body></html>"
    )
    return "".join(parts)


def select_sites(cells: pd.DataFrame, tech: str, top: int) -> list[str]:
    """Cheapest eligible cells by screening LCOE."""
    eligible = cells.get(f"potential_capacity_{tech}", pd.Series(0, index=cells.index)) > 0
    return list(cells.loc[eligible, f"lcoe_{tech}"].nsmallest(top).index.astype(str))


def build_cards(
    store: Path,
    tech: str,
    out_dir: Path,
    sites: list[str] | None = None,
    top: int = 10,
    basemap: str | None = None,
    sections: list[str] | None = None,
    **parts: Any,
) -> dict[str, Path]:
    """Write ``<cell>.html``, ``<cell>.png`` and ``<cell>.json`` per site, plus an index."""
    from RESource.grid_routing import read_store

    cells, _ = read_store(store)
    cells.index = cells.index.astype(str)
    sites = sites or select_sites(cells, tech, top)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    index_rows = []
    for cid in sites:
        if cid not in cells.index:
            raise KeyError(f"cell {cid} not in {store}")
        ctx = SiteContext(cid, tech, cells.loc[cid], cells.geometry.loc[cid], store, **parts)
        secs = build_sections(ctx, sections)
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in cid)
        png = draw_map(ctx, out_dir / f"{safe}.png", basemap)
        page = out_dir / f"{safe}.html"
        page.write_text(render_html(ctx, secs, png.name), encoding="utf-8")
        (out_dir / f"{safe}.json").write_text(
            json.dumps(
                {"cell": cid, "tech": tech, "sections": [s.__dict__ for s in secs]},
                default=str,
                indent=1,
            ),
            encoding="utf-8",
        )
        written[cid] = page
        index_rows.append(f"<li><a href='{page.name}'>{html.escape(cid)}</a></li>")
    idx = out_dir / "index.html"
    idx.write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Site audit cards</title></head>"
        f"<body><h1>Site audit cards ({tech})</h1><ul>{''.join(index_rows)}</ul></body></html>",
        encoding="utf-8",
    )
    written["index"] = idx
    return written


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--tech", default="wind", choices=["wind", "solar"])
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--site", action="append", help="cell id; repeatable (overrides --top)")
    ap.add_argument("--routing", type=Path)
    ap.add_argument("--routes", type=Path)
    ap.add_argument("--access", type=Path)
    ap.add_argument("--roads", type=Path)
    ap.add_argument("--plants", type=Path)
    ap.add_argument("--transfer-summary", type=Path)
    ap.add_argument("--basemap", help="xyzservices provider, e.g. Esri.WorldImagery (network)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    def csv(p):
        return None if p is None else pd.read_csv(p, index_col=0).rename(index=str)

    parts = {
        "routing": csv(a.routing),
        "routes": None if a.routes is None else gpd.read_file(a.routes),
        "access": csv(a.access),
        "roads": None if a.roads is None else gpd.read_file(a.roads),
        "plants": None if a.plants is None else gpd.read_file(a.plants),
        "transfer_summary": None if a.transfer_summary is None else pd.read_csv(a.transfer_summary),
    }
    for k, p in build_cards(a.store, a.tech, a.out, a.site, a.top, a.basemap, **parts).items():
        print(f"{k}: {p}")


if __name__ == "__main__":
    main()

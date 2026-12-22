"""Draw the hexagon region maps used on the RESource and study websites.

Writes one SVG per map to docs/source/_static/maps/. The site builds only read those
files, so this script is needed only when a map changes:

    uv run python docs/build_region_maps.py CACHE_DIR

Boundaries (downloaded to CACHE_DIR when missing; both may be redistributed):
- Natural Earth 5.x, public domain: countries, and the provinces of Canada.
- geoBoundaries gbOpen BGD-ADM1, CC0 1.0: the eight divisions of Bangladesh.
  Natural Earth still shows seven, without Mymensingh.
GADM is used by the workflow itself but may not be redistributed, so it is not used here.

The maps are schematic: hexagons carry no resource data, only the administrative area.
"""

from __future__ import annotations

import argparse
import math
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely import maximum_inscribed_circle
from shapely.geometry import Polygon

OUT = Path(__file__).resolve().parent / "source/_static/maps"
NATURAL_EARTH = "https://naciscdn.org/naturalearth"
GEOBOUNDARIES = (
    "https://www.geoboundaries.org/data/snapshots/"
    "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/"
    "gbOpen/BGD/ADM1/geoBoundaries-BGD-ADM1_simplified.geojson"
)
SOURCES = {
    "ne_10m_admin_1_states_provinces.zip": f"{NATURAL_EARTH}/10m/cultural/ne_10m_admin_1_states_provinces.zip",
    "ne_10m_admin_0_countries.zip": f"{NATURAL_EARTH}/10m/cultural/ne_10m_admin_0_countries.zip",
    "ne_50m_admin_0_countries.zip": f"{NATURAL_EARTH}/50m/cultural/ne_50m_admin_0_countries.zip",
    "bgd_adm1.geojson": GEOBOUNDARIES,
}
WORLD_CRS = "ESRI:54030"  # Robinson
WB6 = {
    "ALB": "Albania",
    "BIH": "Bosnia and Herzegovina",
    "KOS": "Kosovo",
    "MNE": "Montenegro",
    "MKD": "North Macedonia",
    "SRB": "Serbia",
}
# Current official spellings for names the boundary file spells differently.
DIVISIONS = {"Chittagong": "Chattogram", "Barisal": "Barishal", "Rajshani": "Rajshahi"}
SHORT = {"Bosnia and Herzegovina": "Bosnia & Herz.", "North Macedonia": "N. Macedonia"}
STUDY_SITES = {
    "canada": ("Canada", "https://eliasinul.github.io/VRE_studies_Canada/"),
    "wb6": ("Western Balkans", "https://eliasinul.github.io/VRE_studies_WB6/"),
    "bgd": ("Bangladesh", "https://eliasinul.github.io/VRE_studies_BGD/"),
}


def fetch(cache: Path, name: str) -> Path:
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCES[name], path)
    return path


def hexagons(units: gpd.GeoDataFrame, radius: float, min_share: float) -> gpd.GeoDataFrame:
    """Pointy-top hexagons (m), each given to the unit covering most of it.

    A hexagon is kept when all units together cover at least ``min_share`` of it, and
    every unit keeps at least one.
    """
    x0, y0, x1, y1 = units.total_bounds
    dx, dy = math.sqrt(3) * radius, 1.5 * radius
    corners = [(radius * math.sin(a), radius * math.cos(a)) for a in np.arange(6) * math.pi / 3]
    centres = [
        (x0 + (col + 0.5 * (row % 2)) * dx, y0 + row * dy)
        for row in range(int((y1 - y0) / dy) + 2)
        for col in range(-1, int((x1 - x0) / dx) + 2)
    ]
    grid = gpd.GeoDataFrame(
        {"hex": range(len(centres)), "px": [c[0] for c in centres], "py": [c[1] for c in centres]},
        geometry=[Polygon([(cx + a, cy + b) for a, b in corners]) for cx, cy in centres],
        crs=units.crs,
    )
    parts = gpd.overlay(grid, units[["name", "geometry"]], how="intersection")
    parts["share"] = parts.area / (1.5 * math.sqrt(3) * radius**2)
    covered = parts.groupby("hex")["share"].sum()
    best = parts.loc[parts.groupby("hex")["share"].idxmax()]
    best = best[best["hex"].map(covered) >= min_share].set_index("hex")
    # A unit too small to win a hexagon takes the one it covers most.
    for name in set(units["name"]) - set(best["name"]):
        largest = parts.loc[parts.loc[parts["name"] == name, "share"].idxmax()]
        best.loc[largest["hex"]] = largest.drop("hex")
    return best.reset_index()


def tone_classes(units: gpd.GeoDataFrame, reach: float, tones: int = 5) -> dict[str, int]:
    """Greedy colouring, so that units within ``reach`` (m) never share a tone."""
    tone: dict[str, int] = {}
    order = units.assign(size=units.area).sort_values("size", ascending=False)
    for _, unit in order.iterrows():
        touching = units[units.distance(unit.geometry) < reach]["name"]
        used = {tone[n] for n in touching if n in tone}
        tone[unit["name"]] = next(t for t in range(tones) if t not in used)
    return tone


class Canvas:
    """Map projected metres to SVG units for a hexagon radius of ``size`` units."""

    def __init__(self, cells: gpd.GeoDataFrame, radius: float, size: float, pad: float):
        self.k, self.size = size / radius, size
        self.left = cells.px.min() * self.k - size - pad
        self.top = -cells.py.max() * self.k - size - pad
        self.width = (cells.px.max() - cells.px.min()) * self.k + 2 * (size + pad)
        self.height = (cells.py.max() - cells.py.min()) * self.k + 2 * (size + pad)

    def xy(self, x: float, y: float) -> tuple[float, float]:
        return x * self.k - self.left, -y * self.k - self.top

    def path(self, cells: gpd.GeoDataFrame, shrink: float) -> str:
        r = self.size * shrink
        w, h = r * math.sqrt(3) / 2, r / 2
        shape = f"l{w:.1f} {h:.1f}v{r:.1f}l{-w:.1f} {h:.1f}l{-w:.1f} {-h:.1f}v{-r:.1f}z"
        out = []
        for cx, cy in zip(cells.px, cells.py, strict=True):
            x, y = self.xy(cx, cy)
            out.append(f"M{x:.1f} {y - r:.1f}{shape}")
        return "".join(out)


def region_svg(
    units: gpd.GeoDataFrame,
    radius: float,
    label: str,
    focus: str | None = None,
    min_share: float = 0.45,
) -> str:
    cells = hexagons(units, radius, min_share)
    canvas = Canvas(cells, radius, size=10, pad=14)
    tone = tone_classes(units, reach=2 * radius)
    # Drawn north to south, so that a raised tile overlaps the one behind it.
    order = cells.groupby("name")["py"].mean().sort_values(ascending=False).index
    groups, labels = [], []
    for i, name in enumerate(order):
        kind = f"t{tone[name]}" if focus is None else ("focus" if name == focus else "rest")
        groups.append(
            f'<g class="rs-unit {kind}" style="--i:{i}"><title>{name}</title>'
            f'<path d="{canvas.path(cells[cells["name"] == name], 0.9)}"/></g>'
        )
        if focus is None or name == focus:
            shape = units.loc[units["name"] == name, "geometry"].iloc[0]
            centre = maximum_inscribed_circle(shape, tolerance=radius / 10).coords[0]
            x, y = canvas.xy(*centre)
            labels.append(
                f'<text x="{x:.0f}" y="{y + 4:.0f}">{SHORT.get(name, name).replace("&", "&amp;")}</text>'
            )
    # Names come out about 11.5 px high in a hero about 435 px wide and 405 px high.
    font = 11.5 / min(435 / canvas.width, 405 / canvas.height)
    return (
        f'<svg class="rs-map" viewBox="0 0 {canvas.width:.0f} {canvas.height:.0f}" role="img" '
        f'aria-label="{label}">{"".join(groups)}<g class="rs-map-names" style="font-size:{font:.1f}px" aria-hidden="true">{"".join(labels)}</g></svg>\n'
    )


def world_svg(
    countries: gpd.GeoDataFrame, provinces: gpd.GeoDataFrame, radius: float = 150_000
) -> str:
    """World in hexagons with the three study regions as links to their websites."""
    land = countries[countries.ADM0_A3 != "ATA"].copy()
    land["name"] = "land"
    land.loc[land.ADM0_A3 == "CAN", "name"] = "canada"
    land.loc[land.ADM0_A3.isin(list(WB6)), "name"] = "wb6"
    land.loc[land.ADM0_A3 == "BGD", "name"] = "bgd"
    land = land[["name", "geometry"]].to_crs(WORLD_CRS).dissolve("name").reset_index()
    cells = hexagons(land, radius, min_share=0.4)
    canvas = Canvas(cells, radius, size=6, pad=8)
    bc = provinces.loc[provinces["name"] == "British Columbia"].to_crs(WORLD_CRS).union_all()
    out = [f'<path class="rs-land" d="{canvas.path(cells[cells["name"] == "land"], 0.86)}"/>']
    for key, (title, url) in STUDY_SITES.items():
        mine = cells[cells["name"] == key]
        anchor = mine
        paths = f'<path d="{canvas.path(mine, 0.92)}"/>'
        if key == "canada":  # British Columbia, the main study region, is lit more strongly
            in_bc = mine.within(bc) | gpd.GeoSeries.from_xy(
                mine.px, mine.py, index=mine.index, crs=mine.crs
            ).within(bc)
            anchor = mine[in_bc]
            paths = (
                f'<path class="rs-dim" d="{canvas.path(mine[~in_bc], 0.92)}"/>'
                f'<path d="{canvas.path(anchor, 0.92)}"/>'
            )
        x, y = canvas.xy(anchor.px.mean(), anchor.py.mean())
        dx, dy, side = {
            "canada": (-40, 78, "end"),
            "wb6": (-62, 74, "end"),
            "bgd": (44, 84, "start"),
        }[key]
        tick = 8 if side == "start" else -8
        out.append(
            f'<a class="rs-spot rs-land-{key}" href="{url}" aria-label="{title} study website">'
            f'<circle class="rs-pulse" cx="{x:.0f}" cy="{y:.0f}" r="22"/>{paths}'
            f'<g class="rs-callout"><path d="M{x:.0f} {y:.0f}l{dx} {dy}h{tick}"/>'
            f'<text x="{x + dx + 1.6 * tick:.0f}" y="{y + dy + 8:.0f}" text-anchor="{side}">{title}</text></g></a>'
        )
    return (
        f'<svg class="rs-world" viewBox="0 0 {canvas.width:.0f} {canvas.height:.0f}" role="group" '
        f'aria-label="World map with the three study regions">{"".join(out)}</svg>\n'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path, help="folder for the downloaded boundaries")
    cache = parser.parse_args().cache

    states = gpd.read_file(fetch(cache, "ne_10m_admin_1_states_provinces.zip"))
    canada = states.loc[states.adm0_a3 == "CAN", ["name", "geometry"]].to_crs("EPSG:3347")
    countries = gpd.read_file(fetch(cache, "ne_10m_admin_0_countries.zip"))
    balkans = countries.loc[countries.ADM0_A3.isin(list(WB6)), ["ADM0_A3", "geometry"]].to_crs(
        "EPSG:3035"
    )
    balkans["name"] = balkans.ADM0_A3.map(WB6)
    divisions = gpd.read_file(fetch(cache, "bgd_adm1.geojson")).to_crs("EPSG:32646")
    divisions["name"] = divisions.shapeName.replace(DIVISIONS)
    world = gpd.read_file(fetch(cache, "ne_50m_admin_0_countries.zip"))

    maps = {
        "canada": region_svg(
            canada,
            72_000,
            "Map of Canada with British Columbia highlighted",
            "British Columbia",
            min_share=0.3,
        ),
        "wb6": region_svg(balkans, 11_500, "Map of the six Western Balkan countries"),
        "bgd": region_svg(divisions, 11_500, "Map of the eight divisions of Bangladesh"),
        "world": world_svg(world, canada),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, svg in maps.items():
        (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")
        print(f"{name}: {len(svg) / 1024:.0f} kB")


if __name__ == "__main__":
    main()

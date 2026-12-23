"""Audit file of one grid-routing run, drawn by the Map tab of the RESource Dash.

``write_audit`` reads what a run wrote (``routing/`` folder and store), rebuilds the cost
surface from the inputs named in ``routing_meta.json``, prices every stored route again step
by step and writes ``routing/routing_audit.json``. The store is only read.

For a run made before this module existed, from the folder its relative paths start at::

    python -m RESource.routing_audit results/<country>/<region>/<run folder> [...]

The checks show that the stored routes are valid and priced as documented. They do not show
that each route is the cheapest one: the shortest-path search is not run again.

The file holds the geometry of grid nodes and policy layers. Treat it like the run's inputs
when these are restricted.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections.abc import Sequence
from dataclasses import fields
from importlib import resources
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import yaml
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

from RESource import grid_routing as gr

FORMAT, VERSION = "resource-routing-audit", 1
AUDIT_NAME = "routing_audit.json"
WEB_CRS = "EPSG:3857"  # Leaflet stretches an image linearly in this CRS
TOLERANCE_KM = 0.01  # largest accepted gap between a stored value and its recalculation
MAX_LISTED = 200  # cells listed under one check
# Lower bounds of the friction classes on the map, and their colours (light = cheap)
FRICTION_EDGES = (0.0, 1.0, 1.2, 1.5, 2.2, 4.0, 8.0, 20.0)
FRICTION_COLORS = (
    "#1b9e77", "#fff7ec", "#fee8c8", "#fdd49e", "#fdbb84", "#ef6548", "#b30000", "#4a0010",
)  # fmt: skip
OVERLAY_COLORS = ("#2ca25f", "#8856a7", "#2b8cbe", "#c08a00", "#d36fa8")
BARRIER_COLOR = "#d7191c"
LEGENDS = {
    "can_lc": "LandCover_CANgov_2020_legend.csv",
    "corine": "CLC_2018_legend.csv",
    "worldcover": "esa_worldcover_2021_legend.csv",
}


# ── recalculation ────────────────────────────────────────────────────────────


def price_routes(
    routes: gpd.GeoDataFrame,
    surface: gr.Surface,
    classes: np.ndarray,
    layers: np.ndarray,
    res: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Price each route from its own vertices.

    A step costs its length times the mean friction of the two pixels it joins, so each
    half step is booked to its own pixel. ``classes`` holds land-cover codes and
    ``layers`` a bit mask of the overlays covering each pixel.

    Returns (per route: km, equiv_km, valid, end pixel), (km and equiv_km per route,
    land-cover class and overlay mask), both indexed or keyed by ``cell``.
    """
    xy, owner = shapely.get_coordinates(routes.geometry.values, return_index=True)
    inv = ~surface.transform
    cols = np.floor(inv.a * xy[:, 0] + inv.b * xy[:, 1] + inv.c).astype(int)
    rows = np.floor(inv.d * xy[:, 0] + inv.e * xy[:, 1] + inv.f).astype(int)
    h, w = surface.shape
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    r, c = np.clip(rows, 0, h - 1), np.clip(cols, 0, w - 1)
    friction = np.where(inside, surface.friction[r, c], np.nan)

    a = np.flatnonzero(owner[1:] == owner[:-1])
    b = a + 1
    dr, dc = np.abs(rows[b] - rows[a]), np.abs(cols[b] - cols[a])
    half_km = np.hypot(dr, dc) * res / 2000
    parts = pd.DataFrame(
        {
            "route": np.concatenate([owner[a], owner[b]]),
            "class": np.concatenate([classes[r[a], c[a]], classes[r[b], c[b]]]),
            "layers": np.concatenate([layers[r[a], c[a]], layers[r[b], c[b]]]),
            "km": np.concatenate([half_km, half_km]),
            "equiv_km": np.concatenate([half_km * friction[a], half_km * friction[b]]),
        }
    )
    n = len(routes)
    total = parts.groupby("route")[["km", "equiv_km"]].sum(min_count=1).reindex(range(n))
    total["valid"] = ~np.isin(np.arange(n), owner[~np.isfinite(friction)])
    total["adjacent"] = ~np.isin(np.arange(n), owner[a][np.maximum(dr, dc) != 1])
    last = np.searchsorted(owner, np.arange(n), side="right") - 1  # works for no routes too
    total["end_row"], total["end_col"] = r[last], c[last]
    total.index = pd.Index(routes["cell"], name="cell")
    parts = parts.groupby(["route", "class", "layers"], as_index=False)[["km", "equiv_km"]].sum()
    parts["cell"] = routes["cell"].to_numpy()[parts.pop("route")]
    return total, parts


def expected_table(table: pd.DataFrame, total: pd.DataFrame) -> pd.DataFrame:
    """Routed length and cost (km) that the priced routes imply for the stored table.

    Adds the shifts of start and target and the straight-line floor as ``route_cells`` does. A
    routed cell without a line starts on a grid pixel, so its route has no length.
    """
    out = total[["km", "equiv_km"]].reindex(table.index)
    routed = table["routed_length_km"].notna()
    out[routed] = out[routed].fillna(0.0)
    out = out.add(table["snap_km"] + table.get("target_shift_km", 0.0), axis=0)
    factor = (out["equiv_km"] / out["km"]).where(out["km"] > 0, 1.0)
    short = out["km"] < table["straight_km"]
    out.loc[short, "km"] = table["straight_km"]
    out["equiv_km"] = np.maximum(out["equiv_km"], out["km"] * factor)
    return out


# ── checks ───────────────────────────────────────────────────────────────────


def _check(key: str, label: str, status: str, note: str, cells: Sequence = ()) -> dict:
    cells = [str(c) for c in cells]
    return {
        "id": key, "label": label, "status": status, "note": note,
        "n_cells": len(cells), "cells": cells[:MAX_LISTED],
    }  # fmt: skip


def run_checks(table, total, seeds, counts, meta, overlap, pixel_m) -> list[dict]:
    """Compare the stored results with the recalculation; ``crit`` marks a mismatch."""

    def verdict(key, good, bad, failed, note):
        failed = list(failed)
        return _check(key, bad if failed else good, "crit" if failed else "ok", note, failed)

    routed = table["routed_length_km"].notna()
    want = expected_table(table, total)
    # ~(gap <= tolerance) also catches a missing value
    off = {
        k: table.index[routed & ~((want[k] - table[c]).abs() <= TOLERANCE_KM)]
        for k, c in (("km", "routed_length_km"), ("equiv_km", "routed_cost_equiv_km"))
    }
    lines = total.index
    end = seeds[total["end_row"], total["end_col"]] - 1
    wrong_end = lines[end != table["routed_target_id"].reindex(lines).to_numpy()]
    res = float(meta["config"]["resolution_m"])
    out = [
        verdict("cost", "Every route cost recalculates", "Route costs differ from the recalculation",
                off["equiv_km"], f"Each step priced again on the rebuilt surface, within {TOLERANCE_KM} km."),
        verdict("length", "Every route length recalculates", "Route lengths differ from the recalculation",
                off["km"], f"Within {TOLERANCE_KM} km."),
        verdict("passable", "No route crosses a barrier or leaves the map",
                "Routes cross a barrier or pixels without data", lines[~total["valid"]],
                "Every vertex lies on a passable pixel."),
        verdict("steps", "Every route is unbroken", "Routes with gaps", lines[~total["adjacent"]],
                "Each step joins two neighbouring pixels."),
        verdict("target", "Every route ends at its grid target", "Routes end away from their target",
                wrong_end, "The last pixel holds the target named in the table."),
    ]  # fmt: skip
    diff = [f"{n}: {got} now, {was} in the run" for n, got, was in counts if got != was]
    out.append(
        _check(
            "layers",
            "Policy layers match the run" if not diff else "Policy layers changed since the run",
            "crit" if diff else "ok",
            "; ".join(diff)
            or f"Pixel counts of {len(counts)} overlays and barriers are identical.",
        )
    )
    if overlap:
        out.append(
            _check("overlap", f"{overlap:,} pixels lie under more than one overlay", "info",
                   "The highest multiplier applies there; they are not multiplied with each other.")
        )  # fmt: skip
    if max(abs(p - res) for p in pixel_m) > 0.001 * res:
        out.append(
            _check("pixel", f"Pixels measure {pixel_m[0]:.1f} x {pixel_m[1]:.1f} m, not {res:g} m",
                   "warn", "Route lengths use the nominal size.")
        )  # fmt: skip
    if (left_out := meta.get("targets_left_out")) is not None:  # absent in older runs
        n = len(meta["targets_moved_km"])
        out.append(
            _check("targets", f"{len(left_out)} substations are left out of the routing",
                   "warn" if left_out else "ok",
                   f"{n} others stand on an unusable pixel and connect at the nearest passable one; "
                   "that leg is added at open-land cost.")
        )  # fmt: skip
    lost = table.index[~routed]
    out.append(
        _check("unrouted", f"{len(lost)} cells have no route", "warn" if len(lost) else "ok",
               "Water without data, islands or barriers cut them off from every target.", lost)
    )  # fmt: skip
    moved = table.index[table["snap_km"] > 2 * res / 1000]
    out.append(
        _check("snap", f"{len(moved)} cells start more than 2 pixels from their centre", "info",
               "The centre lies on a pixel without data; the shift is added at open-land cost.", moved)
    )  # fmt: skip
    return out


# ── map layers ───────────────────────────────────────────────────────────────


def _legend(settings: dict) -> dict[int, tuple[str, str]]:
    """Land-cover code -> (name, colour), from the legend files of the package."""
    key = str(settings.get("friction_table") or "")
    name = next((f for prefix, f in LEGENDS.items() if key.startswith(prefix)), None)
    if name is None:
        return {}
    with resources.files("RESource").joinpath("assets/legends", name).open(encoding="utf-8") as f:
        t = pd.read_csv(f)
    return {
        int(c): (str(d).strip(), str(col)[:7])
        for c, d, col in zip(t["class"], t["description"], t["color"], strict=True)
    }


class _WebMap:
    """Turns arrays on the analysis grid into transparent PNGs for a Web Mercator map."""

    def __init__(self, surface: gr.Surface):
        h, w = surface.shape
        self.src = {"src_transform": surface.transform, "src_crs": surface.crs}
        bounds = rasterio.transform.array_bounds(h, w, surface.transform)
        self.transform, self.w, self.h = calculate_default_transform(
            surface.crs, WEB_CRS, w, h, *bounds
        )
        west, south, east, north = transform_bounds(
            WEB_CRS, "EPSG:4326", *rasterio.transform.array_bounds(self.h, self.w, self.transform)
        )
        self.bounds = [[south, west], [north, east]]

    def png(self, codes: np.ndarray, colors: dict[int, str]) -> str:
        """``codes`` (0 = transparent) as a data URI. Nearest neighbour: no value is blended."""
        dst = np.zeros((self.h, self.w), dtype="uint8")
        reproject(
            codes.astype("uint8"), dst, **self.src, dst_transform=self.transform,
            dst_crs=WEB_CRS, resampling=Resampling.nearest,
        )  # fmt: skip
        palette = np.zeros((256, 3), dtype="uint8")
        for code, color in colors.items():
            palette[code] = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        img = Image.fromarray(dst, mode="P")
        img.putpalette(palette.tobytes())
        buf = io.BytesIO()
        img.save(buf, "PNG", transparency=0, optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _friction_layer(friction: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    edges = np.array(FRICTION_EDGES)
    ok = np.isfinite(friction)
    codes = np.where(ok, np.searchsorted(edges, np.nan_to_num(friction), side="right"), 0)
    legend = []
    for i, (lo, color) in enumerate(zip(FRICTION_EDGES, FRICTION_COLORS, strict=True), start=1):
        hi = FRICTION_EDGES[i] if i < len(FRICTION_EDGES) else None
        n = int((codes == i).sum())
        if n:
            label = f"below {hi:g}" if lo == 0 else f"{lo:g} to {hi:g}" if hi else f"{lo:g} or more"
            legend.append({"code": i, "label": label, "color": color, "pixels": n})
    return codes, legend


def _encode(lines: gpd.GeoSeries) -> list[list[int]]:
    """Lon/lat in 1e-5 degrees, first point then differences: [x0, y0, dx1, dy1, ...]."""
    out = []
    for line in lines.simplify(1.0).to_crs("EPSG:4326"):
        q = np.rint(shapely.get_coordinates(line) * 1e5).astype(int)
        out.append(np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist())
    return out


# ── build ────────────────────────────────────────────────────────────────────


def _run_rules(run_dir: Path, meta: dict) -> list[gr.VectorRule]:
    """The overlays and barriers of the run, loaded again from its resolved config."""
    from RESource.routing_step import resolve_layer

    applied = meta["vector_layers"]
    if not applied["overlays"] and not applied["barriers"]:
        return []
    configs = [p for p in run_dir.glob("config_*.yaml") if "provenance" not in p.name]
    if len(configs) != 1:
        raise FileNotFoundError(f"{run_dir}: expected one config_*.yaml, found {len(configs)}")
    config = yaml.safe_load(configs[0].read_text(encoding="utf-8"))
    vectors = (config.get("custom_land_layers") or {}).get("vectors") or []

    def conservation():
        raise NotImplementedError(
            "This run routes around the national conservation layer. Route it again to get an audit file."
        )

    rules = []
    for ref in [*applied["overlays"], *applied["barriers"]]:
        if "name" not in ref:
            raise NotImplementedError(f"Layer {ref['path']} was given as a file, not by the config")
        ref = {**ref, "layer": ref["name"]}
        rules.append(
            gr.VectorRule(
                name=ref["name"],
                features=resolve_layer(ref, vectors, meta["region"], conservation),
                multiplier=ref.get("multiplier"),
                buffer_m=float(ref.get("buffer_m") or 0),
                where=ref.get("where"),
                reason=ref.get("reason"),
            )
        )
    return rules


def _config(meta: dict) -> gr.RoutingConfig:
    c = {k: v for k, v in meta["config"].items() if k in {f.name for f in fields(gr.RoutingConfig)}}
    c["clc_friction"] = {int(k): float(v) for k, v in c["clc_friction"].items()}
    return gr.RoutingConfig(**c)


def build_audit(run_dir: Path, rules: Sequence[gr.VectorRule] | None = None) -> dict:
    """Audit content of the run in ``run_dir``; ``rules`` saves loading the layers again."""
    run_dir = Path(run_dir)
    folder = run_dir / "routing"
    meta = json.loads((folder / "routing_meta.json").read_text(encoding="utf-8"))
    cfg = _config(meta)
    rules = _run_rules(run_dir, meta) if rules is None else list(rules)
    if sum(r.multiplier is not None for r in rules) > 8:
        raise ValueError("At most 8 overlays fit in the 8-bit layer mask")
    store = Path(meta["store"])
    table = pd.read_hdf(store, "routing/cells")
    cells = pd.read_hdf(store, "cells").loc[table.index]
    routes = gpd.read_file(folder / "routing_paths.gpkg")
    targets = gpd.read_file(folder / "routing_targets.gpkg")

    base = gr.build_friction(Path(meta["corine"]), cfg)
    surface, report = gr.apply_vector_layers(base, cfg, rules)
    # the same resampling with every code mapped to itself gives the land cover the router saw
    identity = gr.RoutingConfig(**{**vars(cfg), "dem_path": None})
    identity.clc_friction = {c: float(c) for c in range(1, 256)}
    classes = np.nan_to_num(gr.build_friction(Path(meta["corine"]), identity).friction).astype(int)

    web = _WebMap(surface)
    codes, legend = _friction_layer(surface.friction)
    rasters = [{
        "id": "friction", "name": "Line cost factor", "kind": "friction", "legend": legend,
        "png": web.png(codes, {x["code"]: x["color"] for x in legend}),
        "note": "Land cover, slope and overlays combined: 1 is open land. Barriers and areas without data are empty.",
    }]  # fmt: skip
    names = _legend(meta.get("settings") or {})
    found, n_px = np.unique(classes[classes > 0], return_counts=True)
    land = {
        int(c): {
            "code": int(c), "pixels": int(n), "factor": cfg.clc_friction.get(int(c), cfg.unknown_friction),
            "label": names.get(int(c), (f"class {c}", ""))[0],
            "color": names.get(int(c), ("", "#999999"))[1],
        }
        for c, n in zip(found, n_px, strict=True)
    }  # fmt: skip
    rasters.append({
        "id": "landcover", "name": "Land cover (routing)", "kind": "landcover", "legend": list(land.values()),
        "png": web.png(classes, {c: x["color"] for c, x in land.items()}),
        "note": f"Most common class in each {cfg.resolution_m:g} m pixel, with its cost factor.",
    })  # fmt: skip

    mask = np.zeros(surface.shape, dtype="uint8")
    overlays = [r for r in rules if r.multiplier is not None]
    covered = np.zeros(surface.shape, dtype="uint8")
    for i, rule in enumerate(rules):
        hit = gr._rasterize_features(rule.features, surface, rule.buffer_m) & np.isfinite(
            base.friction
        )
        overlay = rule.multiplier is not None
        title = Path(rule.name).stem  # a layer may be named by its file path
        if overlay:
            bit = sum(r.multiplier is not None for r in rules[:i])
            mask |= hit.astype("uint8") << bit
            covered += hit
            color, name = (
                OVERLAY_COLORS[bit % len(OVERLAY_COLORS)],
                f"{title} (x{rule.multiplier:g})",
            )
        else:
            color, name = BARRIER_COLOR, f"{title} (barrier)"
        rasters.append({
            "id": f"layer{i}", "name": name, "kind": "overlay" if overlay else "barrier",
            "legend": [{"code": 1, "label": name, "color": color, "pixels": int(hit.sum())}],
            "png": web.png(hit, {1: color}), "note": rule.reason or "No reason recorded in the config.",
        })  # fmt: skip

    total, parts = price_routes(routes, surface, classes, mask, cfg.resolution_m)
    was = meta["vector_layers"]
    counts = [
        (now.get("name") or now.get("path"), now["pixels"], old["pixels"])
        for kind in ("overlays", "barriers")
        for now, old in zip(report[kind], was[kind], strict=True)
    ]
    t = surface.transform
    checks = run_checks(
        table, total,
        gr.rasterize_targets(gr.place_targets(targets, surface, cfg.max_target_shift_km), surface),
        counts, meta,
        int((covered > 1).sum()), (abs(t.a), abs(t.e)),
    )  # fmt: skip

    def lonlat(x, y):
        p = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=surface.crs).to_crs("EPSG:4326")
        return np.round(np.c_[p.x, p.y], 5).tolist()

    lines = dict(zip(routes["cell"], _encode(routes.geometry), strict=True))
    split = {
        cell: g[["class", "layers", "km", "equiv_km"]].round(4).to_numpy().tolist()
        for cell, g in parts.sort_values("equiv_km", ascending=False).groupby("cell")
    }
    near = lonlat(table["straight_conn_x"], table["straight_conn_y"])
    keep = [
        "routed_length_km", "routed_cost_equiv_km", "straight_km", "snap_km", "detour_factor",
        "routed_target_id", "straight_target_id",
        *[c for c in table if c.startswith(("lcoe_routed_", "lcoe_straight_", "grid_cost_routed_"))],
    ]  # fmt: skip
    if "target_shift_km" in table:
        keep.append("target_shift_km")
    records = json.loads(table[keep].round(4).to_json(orient="index"))
    for i, (cell, rec) in enumerate(records.items()):
        rec["start"] = [float(cells["x"].iat[i]), float(cells["y"].iat[i])]
        rec["near"], rec["line"], rec["split"] = near[i], lines.get(cell), split.get(cell, [])

    spots = lonlat(targets.to_crs(surface.crs).centroid.x, targets.to_crs(surface.crs).centroid.y)
    label = next((c for c in ("node_name", "name", "node_code") if c in targets), None)
    return {
        "format": FORMAT, "version": VERSION, "store": store.name, "region": meta.get("region"),
        "crs": surface.crs, "resolution_m": cfg.resolution_m, "bounds": web.bounds,
        "overlays": [{"name": Path(r.name).stem, "factor": r.multiplier} for r in overlays],
        "classes": land, "rasters": rasters, "checks": checks, "cells": records,
        "targets": {
            int(i): {"name": str(n), "kind": str(k), "at": at}
            for i, n, k, at in zip(
                targets["target_id"], targets[label] if label else targets["target_id"],
                targets["power"], spots, strict=True,
            )
        },
    }  # fmt: skip


def write_audit(run_dir: Path, rules: Sequence[gr.VectorRule] | None = None) -> Path:
    """Write ``routing/routing_audit.json`` in ``run_dir`` and return its path."""
    audit = build_audit(run_dir, rules)
    path = Path(run_dir) / "routing" / AUDIT_NAME
    path.write_text(json.dumps(audit, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", nargs="+", type=Path, help="run folder that holds routing/")
    for run_dir in parser.parse_args().run_dir:
        path = write_audit(run_dir)
        checks = json.loads(path.read_text(encoding="utf-8"))["checks"]
        print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
        for c in checks:
            print(f"  {c['status']:<4} {c['label']}")


if __name__ == "__main__":
    main()

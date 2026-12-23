"""Grid routing as a configured pipeline step.

Reads ``infrastructure.routing`` from the regional configuration, prepares its inputs and
calls :mod:`RESource.grid_routing` on the finished store. Regional rules (a no-go zone, a
preferred corridor) are data in the configuration, normally under ``region_overrides``;
this module knows no region by name.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

from RESource import grid_routing as gr
from RESource import utility as utils

FRICTION_TABLES = {
    "corine_bv": gr.BV_CLC_FRICTION,
    "can_lc_bv": gr.BV_CAN_LC_FRICTION,
    "worldcover_bv": gr.BV_WORLDCOVER_FRICTION,
}
_REQUIRED = {"land_cover", "friction_table"}
_KEYS = _REQUIRED | {
    "enabled",
    "resolution_m",
    "min_line_voltage_kv",
    "include_substations",
    "max_target_shift_km",
    "tap_cost_musd",
    "max_connection_km",
    "dem_path",
    "lines",
    "barriers",
    "overlays",
}
_BARRIER_KEYS = {"layer", "where", "buffer_m", "reason"}
_OVERLAY_KEYS = _BARRIER_KEYS | {"multiplier"}


def _layer_refs(items, allowed: set[str], where: str) -> list[dict]:
    refs = []
    for item in items or []:
        ref = {"layer": item} if isinstance(item, str) else item
        if not isinstance(ref, dict) or not isinstance(ref.get("layer"), str):
            raise ValueError(f"{where}: each entry needs a 'layer' (a layer name or a file path)")
        if unknown := set(ref) - allowed:
            raise ValueError(f"{where} {ref['layer']!r}: unknown key(s) {sorted(unknown)}")
        refs.append(ref)
    return refs


def routing_settings(config: dict, force: bool = False) -> dict | None:
    """Checked ``infrastructure.routing`` section, or None when routing is off.

    ``force`` turns the step on whatever ``enabled`` says (the ``--route`` flag). Files are
    checked when the step runs, because earlier steps may still create them.
    """
    where = "infrastructure.routing"
    section = (config.get("infrastructure") or {}).get("routing") or {}
    if unknown := set(section) - _KEYS:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
    barriers = _layer_refs(section.get("barriers"), _BARRIER_KEYS, f"{where}.barriers")
    overlays = _layer_refs(section.get("overlays"), _OVERLAY_KEYS, f"{where}.overlays")
    for ref in overlays:
        if not float(ref.get("multiplier") or 0) > 0:
            raise ValueError(f"{where}.overlays {ref['layer']!r}: multiplier must be above 0")
    table = section.get("friction_table")
    if table is not None and table not in FRICTION_TABLES:
        raise ValueError(f"{where}.friction_table must be one of {sorted(FRICTION_TABLES)}")
    if not (force or section.get("enabled", False)):
        return None
    if missing := {key for key in _REQUIRED if not section.get(key)}:
        raise ValueError(f"{where}: missing {sorted(missing)}")
    return {**section, "barriers": barriers, "overlays": overlays}


def _input_file(template: str, region: str, key: str) -> Path:
    path = Path(str(template).replace("{region}", region))
    if not path.is_file():
        raise FileNotFoundError(f"infrastructure.routing.{key}: {path} not found")
    return path


def _land_cover_file(template: str, region: str, crs: str) -> Path:
    """The configured land cover, or the same file without the CRS in its name.

    The land step adds the CRS to a prepared raster's name only when an older file in
    another CRS already holds the plain name, so the name depends on the data folder.
    """
    from RESource.lands import _crs_tag, _raster_in_crs

    path = Path(str(template).replace("{region}", region))
    plain = path.with_stem(path.stem.removesuffix(f"_{_crs_tag(crs)}"))
    if not path.is_file() and plain.is_file() and _raster_in_crs(plain, crs):
        return plain
    return _input_file(template, region, "land_cover")


def resolve_layer(
    ref: dict,
    vectors: list[dict],
    region: str,
    load_conservation: Callable[[], gpd.GeoDataFrame],
) -> gpd.GeoDataFrame:
    """Features of one layer reference: a ``custom_land_layers.vectors`` name or a file."""
    name = ref["layer"]
    matches = [v for v in vectors if isinstance(v, dict) and v.get("name") == name]
    if len(matches) > 1:
        raise ValueError(f"Routing layer {name!r} matches {len(matches)} custom vector layers")
    if matches and matches[0].get("provider") == "government_conservation":
        gdf = load_conservation()
    elif matches:
        from RESource.lands import load_custom_vector_layer

        loaded = load_custom_vector_layer(dict(matches[0]))
        if loaded is None:
            raise ValueError(f"Routing layer {name!r} has no 'parquet' or 'geojson' file")
        gdf = loaded["gdf"]
    else:
        path = Path(name.replace("{region}", region))
        if not path.exists():
            raise FileNotFoundError(
                f"Routing layer {name!r} is neither a custom_land_layers.vectors name nor a file"
            )
        gdf = gpd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"Routing layer {name!r} has no CRS")
    if ref.get("where"):
        gdf = gdf.query(ref["where"], engine="python")
    if gdf.empty:
        utils.print_warning(f"{__name__}| Routing layer {name!r} has no features after filtering.")
    return gdf


def coders_lines(lines: pd.DataFrame, nodes: pd.DataFrame) -> gpd.GeoDataFrame:
    """CODERS line records as straight segments between their end nodes.

    CODERS has no line geometry, so the position between two substations is approximate.
    Records with an end node that has no coordinates are left out. Voltage: kV -> V.
    """
    xy = nodes.drop_duplicates("node_code").set_index("node_code")[["longitude", "latitude"]]
    xy = xy.astype(float)
    start = xy.reindex(lines["network_node_code_starting"]).to_numpy()
    end = xy.reindex(lines["network_node_code_ending"]).to_numpy()
    rows = [
        {"power": "line", "voltage": float(kv) * 1000, "geometry": LineString([a, b])}
        for a, b, kv in zip(start, end, lines["voltage"], strict=True)
        if not (pd.isna(a).any() or pd.isna(b).any() or (a == b).all())
    ]
    if not rows:
        raise ValueError("CODERS: no transmission line has two located end nodes")
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def _extra_lines(source: str | None, builder) -> gpd.GeoDataFrame | None:
    """Lines added to the grid features in the store, cut to the region."""
    if not source:
        return None
    if source == "coders":
        from RESource.coders import CODERSData

        coders = CODERSData(**builder.required_args)
        records = coders.get_table_provincial("transmission_lines")
        if not isinstance(records, pd.DataFrame):
            raise ValueError(f"CODERS has no transmission lines for {builder.region_short_code}")
        lines = coders_lines(records, coders.get_table_canada("substations")[0])
    else:
        lines = gr.load_osm_lines(_input_file(source, builder.region_short_code, "lines"))
    boundary = builder.gadmBoundary.get_region_boundary()
    return gpd.clip(lines, boundary.to_crs(lines.crs), keep_geom_type=True)


def run_routing(builder, settings: dict) -> dict[str, Path]:
    """Route every cell of the builder's store to the grid.

    Writes the ``routing/cells`` table to the store and the table, routes, targets,
    metadata and audit files to ``<run folder>/routing``. Other store keys are not touched.
    """
    from RESource.model_costs import transmission_costs_per_km
    from RESource.routing_audit import write_audit

    config, region = builder.config, builder.region_short_code
    transmission = config.get("infrastructure", {}).get("transmission", {})
    line_cost = transmission_costs_per_km(transmission)[0]
    tap_cost = float(settings.get("tap_cost_musd") or 0)
    if tap_cost and not line_cost:
        raise ValueError(
            "tap_cost_musd needs infrastructure.transmission.grid_connection_cost_per_Km"
        )
    dem = settings.get("dem_path")
    max_km = settings.get("max_connection_km")
    cfg = gr.RoutingConfig(
        resolution_m=float(settings.get("resolution_m", gr.RoutingConfig.resolution_m)),
        min_line_voltage_v=1000
        * float(settings.get("min_line_voltage_kv", gr.RoutingConfig.min_line_voltage_v / 1000)),
        include_substations=settings.get("include_substations", True),
        max_target_shift_km=float(
            settings.get("max_target_shift_km", gr.RoutingConfig.max_target_shift_km)
        ),
        clc_friction=dict(FRICTION_TABLES[settings["friction_table"]]),
        discount_rate=builder.discount_rate,
        tap_cost_musd=tap_cost,
        tap_line_cost_musd_per_km=line_cost or gr.RoutingConfig.tap_line_cost_musd_per_km,
        dem_path=str(_input_file(dem, region, "dem_path")) if dem else None,
        analysis_crs=str(builder.crs_m),
        max_connection_km=None if max_km is None else float(max_km),
    )

    def conservation() -> gpd.GeoDataFrame:
        from RESource.lands import ConservationLands

        args = {k: builder.required_args[k] for k in ("config_file_path", "region_short_code")}
        lands = ConservationLands(**args, resource_type=builder.resource_type)
        return lands.get_provincial_conserved_lands()

    vectors = (config.get("custom_land_layers") or {}).get("vectors") or []
    region_rules = builder.config_provenance.get("region_rules", {})
    rules, not_here = [], []
    for ref in [*settings["overlays"], *settings["barriers"]]:
        if ref["layer"] in region_rules.get("layers_not_in_region", []):
            not_here.append(ref["layer"])  # its own 'regions' key leaves this region out
            utils.print_update(
                level=2, message=f"{__name__}| Layer {ref['layer']!r} does not apply to {region}."
            )
            continue
        rules.append(
            gr.VectorRule(
                name=ref["layer"],
                features=resolve_layer(ref, vectors, region, conservation),
                multiplier=ref.get("multiplier"),
                buffer_m=float(ref.get("buffer_m") or 0),
                where=ref.get("where"),
                reason=ref.get("reason"),
            )
        )
    lines = _extra_lines(settings.get("lines"), builder)
    cells = pd.read_hdf(builder.store, "cells")
    paths = gr.run(
        builder.store,
        _land_cover_file(settings["land_cover"], region, str(builder.crs_m)),
        Path(builder.results_save_to) / "routing",
        cfg,
        write_store=True,
        extra_lines=lines,
        rules=rules,
        techs=tuple(
            t for t in ("wind", "solar") if {f"{t}_CF_mean", f"lcoe_{t}"} <= set(cells.columns)
        ),
        extra_meta={
            "region": region,
            "settings": settings,
            "region_rules": region_rules,
            "layers_not_in_region": not_here,
        },
    )
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    if moved := meta["targets_moved_km"]:
        utils.print_update(
            level=2,
            message=f"{__name__}| {len(moved)} substation(s) on an unusable pixel connect at the "
            f"nearest passable one, up to {max(moved.values()):.1f} km away.",
        )
    if left_out := meta["targets_left_out"]:
        utils.print_warning(
            f"{__name__}| {len(left_out)} substation(s) left out: no passable pixel within "
            f"{cfg.max_target_shift_km:g} km (target ids {left_out})."
        )
    paths["audit"] = write_audit(Path(builder.results_save_to), rules)
    return paths

"""Grid routing driven by ``infrastructure.routing`` on a toy region (1 km pixels)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from RESource.grid_routing import RoutingConfig, build_friction
from RESource.RESources import RESources_builder
from RESource.routing_step import _land_cover_file, coders_lines, routing_settings
from RESource.utility import resolve_region_config

CRS = "EPSG:32633"
X0, Y0 = 500_000, 5_000_000  # lower-left corner; the toy region is 11 km x 11 km


def _raster(path, classes, crs=CRS, x0=X0, y0=Y0, res=1000):
    classes = np.asarray(classes, dtype="uint8")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=classes.shape[0],
        width=classes.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        nodata=0,
        transform=from_origin(x0, y0 + classes.shape[0] * res, res, res),
    ) as dst:
        dst.write(classes, 1)


def _km(x, y):
    """Point at (x, y) km from the lower-left corner, in lon/lat."""
    return gpd.GeoSeries([Point(X0 + x * 1000, Y0 + y * 1000)], crs=CRS).to_crs(4326).iloc[0]


def _layer(path, geom, **columns):
    gpd.GeoDataFrame({k: [v] for k, v in columns.items()}, geometry=[geom], crs=CRS).to_file(path)
    return str(path)


def _box(x0, y0, x1, y1):
    return box(X0 + x0 * 1000, Y0 + y0 * 1000, X0 + x1 * 1000, Y0 + y1 * 1000)


@pytest.fixture
def region(tmp_path):
    """Cropland (friction 1), one cell 10 km west of the only substation, no lines."""
    _raster(tmp_path / "lc_R1.tif", np.full((11, 11), 15))
    cell, sub = _km(0.5, 5.5), _km(10.5, 5.5)
    cells = pd.DataFrame(
        {
            "x": [cell.x],
            "y": [cell.y],
            "geometry": [cell.buffer(0.01).wkt],
            "nearest_station_distance_km": [10.0],
            "potential_capacity_wind": [50.0],
            "wind_CF_mean": [0.3],
            "lcoe_wind": [70.0],
            "grid_connection_cost_per_km_wind": [2.0],
            "tx_line_rebuild_cost_wind": [0.5],
            "capex_wind": [1.5],
            "fom_wind": [0.04],
            "vom_wind": [0.0],
            "Operational_life_wind": [20],
        },
        index=["c1"],
    )
    store = tmp_path / "store.h5"
    subs = pd.DataFrame({"node_code": ["S"], "geometry": [sub.wkt]})
    cells.to_hdf(store, key="cells")
    subs.to_hdf(store, key="substations")

    def route(routing=None, vectors=(), overrides=None, code="R1"):
        config = {
            "region_mapping": {"R1": {}, "R2": {}},
            "region_overrides": overrides or {},
            "custom_land_layers": {"vectors": list(vectors)},
            "infrastructure": {
                "transmission": {"grid_connection_cost_per_Km": 2.0},
                "routing": {
                    "enabled": True,
                    "resolution_m": 1000,
                    "friction_table": "can_lc_bv",
                    "land_cover": str(tmp_path / "lc_{region}.tif"),
                    **(routing or {}),
                },
            },
        }
        config, rules = resolve_region_config(config, code)
        builder = SimpleNamespace(
            config=config,
            config_provenance={"region_rules": rules},
            region_short_code=code,
            resource_type="wind",
            store=store,
            results_save_to=tmp_path / "run",
            required_args={},
            discount_rate=0.07,
            crs_m=CRS,
            gadmBoundary=SimpleNamespace(
                get_region_boundary=lambda: gpd.GeoDataFrame(
                    geometry=[_box(0, 0, 11, 11)], crs=CRS
                ).to_crs(4326)
            ),
        )
        files = RESources_builder.route_to_grid(builder)
        meta = json.loads(files["meta"].read_text())
        return pd.read_hdf(store, "routing/cells").loc["c1"], meta, files

    route.store = store
    return route


def test_routing_step_writes_its_table_and_leaves_the_store_alone(region) -> None:
    before = {k: pd.read_hdf(region.store, k) for k in ("cells", "substations")}
    row, meta, files = region({"max_connection_km": 9})
    assert row["routed_length_km"] == pytest.approx(10.0, abs=0.01)
    assert row["routed_target_power"] == "substation"
    assert bool(row["beyond_max_connection"])  # 10 km > 9 km: flagged, still in the table
    assert meta["n_beyond_max_connection"] == 1
    assert meta["analysis_crs"] == CRS and meta["region"] == "R1"
    audit = json.loads(files["audit"].read_text())
    assert audit["cells"]["c1"]["split"] == [[15, 0, 10.0, 10.0]]  # 10 km of cropland, factor 1
    assert not [c for c in audit["checks"] if c["status"] in ("warn", "crit")]
    for key, frame in before.items():
        pd.testing.assert_frame_equal(pd.read_hdf(region.store, key), frame)


def test_barrier_from_region_overrides_forces_a_detour(region, tmp_path) -> None:
    """A no-go wall at x = 5 km with a gap in the top row, declared for R1 only.

    From (0, 5) to (10, 5) through (5, 10): 2 x 5 diagonal steps = 10 sqrt(2) = 14.14 km.
    """
    layer = {"name": "wall", "root": str(tmp_path), "geojson": "wall.geojson", "role": "flag"}
    walls = [_box(5.1, 0, 5.9, 9.9), _box(0, 0, 11, 11)]
    gpd.GeoDataFrame({"kind": ["no_go", "other"]}, geometry=walls, crs=CRS).to_crs(4326).to_file(
        tmp_path / "wall.geojson"
    )
    rule = {"layer": "wall", "where": "kind == 'no_go'", "reason": "test rule"}
    overrides = {"R1": {"infrastructure": {"routing": {"barriers": {"$append": [rule]}}}}}
    row, meta, files = region(vectors=[layer], overrides=overrides)
    assert row["routed_length_km"] == pytest.approx(10 * np.sqrt(2), abs=0.01)
    barrier = meta["vector_layers"]["barriers"][0]
    assert (barrier["name"], barrier["pixels"], barrier["reason"]) == ("wall", 10, "test rule")
    assert not gpd.read_file(files["routes"]).intersects(walls[0]).any()


def test_buffer_closes_the_gap(region, tmp_path) -> None:
    wall = _layer(tmp_path / "w.gpkg", _box(5.1, 0, 5.9, 9.9))
    row, meta, _ = region({"barriers": [{"layer": wall, "buffer_m": 1000}]})
    assert np.isnan(row["routed_length_km"]) and meta["n_unrouted"] == 1


def test_overlay_scales_the_cost_not_the_length(region, tmp_path) -> None:
    """Everything is inside an overlay of 0.5, then 3: 10 km cost 5 and 30 km-equivalents."""
    zone = _layer(tmp_path / "z.gpkg", _box(0, 0, 11, 11))
    for multiplier in (0.5, 3.0):
        row, _, _ = region({"overlays": [{"layer": zone, "multiplier": multiplier}]})
        assert row["routed_length_km"] == pytest.approx(10.0, abs=0.01)
        assert row["routed_cost_equiv_km"] == pytest.approx(10 * multiplier, abs=0.03)


@pytest.mark.parametrize(("first", "second", "expected"), [(5, 5, 5), (2, 3, 3), (3, 0.5, 3)])
def test_overlapping_overlays_use_the_higher_factor(
    region, tmp_path, first, second, expected
) -> None:
    """Two overlays cover everything: 10 km cost 10 x the higher factor, not the product."""
    zones = [_layer(tmp_path / f"{n}.gpkg", _box(0, 0, 11, 11)) for n in "ab"]
    refs = [{"layer": z, "multiplier": m} for z, m in zip(zones, (first, second), strict=True)]
    for overlays in (refs, refs[::-1]):  # the order must not matter
        row, _, _ = region({"overlays": overlays})
        assert row["routed_cost_equiv_km"] == pytest.approx(10 * expected, abs=0.03)


def test_route_stays_on_the_land_cover(region, tmp_path) -> None:
    """Nodata between cell and substation (a bay) is walked around, never crossed."""
    classes = np.full((11, 11), 15)
    classes[1:, 5] = 0
    _raster(tmp_path / "lc_R1.tif", classes)
    row, _, files = region()
    assert row["routed_length_km"] == pytest.approx(10 * np.sqrt(2), abs=0.01)
    vertices = gpd.read_file(files["routes"]).geometry.iloc[0].coords
    with rasterio.open(tmp_path / "lc_R1.tif") as src:
        assert all(value[0] == 15 for value in src.sample(vertices))


def test_lines_from_an_osm_file_are_targets(region, tmp_path) -> None:
    line = gpd.GeoSeries([LineString([(X0 + 4500, Y0), (X0 + 4500, Y0 + 11_000)])], crs=CRS)
    osm = gpd.GeoDataFrame(
        {"power": ["line"], "voltage": ["230000"]}, geometry=line.to_crs(4326).values, crs=4326
    )
    osm.to_file(tmp_path / "osm.geojson")
    row, _, _ = region({"lines": str(tmp_path / "osm.geojson")})
    assert row["routed_target_power"] == "line"
    assert row["routed_length_km"] == pytest.approx(4.0, abs=0.01)


def test_missing_layers_and_files_stop_the_run(region, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="nope"):
        region({"barriers": ["nope"]})
    with pytest.raises(FileNotFoundError, match="dem_path"):
        region({"dem_path": str(tmp_path / "no_dem.vrt")})
    with pytest.raises(FileNotFoundError, match="lc_R2"):
        region(code="R2")


def test_layer_limited_to_another_region_is_recorded_not_applied(region) -> None:
    vectors = [{"name": "r2_rule", "root": "x", "geojson": "x.geojson", "regions": ["R2"]}]
    row, meta, _ = region({"barriers": ["r2_rule"]}, vectors=vectors)
    assert row["routed_length_km"] == pytest.approx(10.0, abs=0.01)
    assert meta["layers_not_in_region"] == ["r2_rule"]


GOOD = {"enabled": True, "land_cover": "a.tif", "friction_table": "corine_bv"}


def test_routing_is_off_by_default_and_can_be_forced() -> None:
    assert routing_settings({}) is None
    off = {"infrastructure": {"routing": {**GOOD, "enabled": False}}}
    assert routing_settings(off) is None
    assert routing_settings(off, force=True)["land_cover"] == "a.tif"
    with pytest.raises(ValueError, match="missing"):
        routing_settings({}, force=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"land_cover": None}, "missing"),
        ({"friction_table": "x"}, "friction_table"),
        ({"max_conection_km": 1}, "unknown key"),
        ({"barriers": [{"layer": "a", "multiplier": 2}]}, "unknown key"),
        ({"overlays": ["a"]}, "multiplier"),
    ],
)
def test_wrong_settings_are_rejected(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        routing_settings({"infrastructure": {"routing": {**GOOD, **change}}})


def test_coders_lines_connect_the_end_nodes() -> None:
    nodes = pd.DataFrame(
        {"node_code": ["a", "b"], "longitude": ["10", "11"], "latitude": ["50", "51"]}
    )
    records = pd.DataFrame(
        {
            "network_node_code_starting": ["a", "a"],
            "network_node_code_ending": ["b", "unknown"],
            "voltage": [138, 500],
        }
    )
    lines = coders_lines(records, nodes)
    assert lines["voltage"].tolist() == [138_000]
    assert list(lines.geometry.iloc[0].coords) == [(10, 50), (11, 51)]


def test_friction_follows_the_analysis_crs(tmp_path) -> None:
    """Default: the raster's own CRS. With ``analysis_crs`` the classes are reprojected."""
    path = tmp_path / "clc.tif"
    _raster(path, np.full((20, 20), 12), crs="EPSG:3035", x0=4_500_000, y0=2_500_000)
    kept = build_friction(path, RoutingConfig(resolution_m=1000))
    moved = build_friction(path, RoutingConfig(resolution_m=1000, analysis_crs=CRS))
    assert kept.crs == "EPSG:3035" and moved.crs == CRS
    assert moved.transform.a == pytest.approx(1000)
    assert set(np.unique(moved.friction[np.isfinite(moved.friction)])) == {1.0}
    # 400 km2 of farmland; pixels only partly on the raster add up to one ring at the edge
    assert 400 <= np.isfinite(moved.friction).sum() <= 22 * 22
    _raster(path, [[12]], crs="EPSG:4326", x0=10, y0=50, res=1)
    with pytest.raises(ValueError, match="projected"):
        build_friction(path, RoutingConfig())


def test_land_cover_name_may_leave_out_the_crs(tmp_path) -> None:
    configured = str(tmp_path / "lc_{region}_100m_EPSG32633.tif")
    with pytest.raises(FileNotFoundError):
        _land_cover_file(configured, "R1", CRS)
    plain = tmp_path / "lc_R1_100m.tif"
    _raster(plain, np.full((3, 3), 15), crs="EPSG:3005")
    with pytest.raises(FileNotFoundError):  # the plain name holds another CRS
        _land_cover_file(configured, "R1", CRS)
    _raster(plain, np.full((3, 3), 15))
    assert _land_cover_file(configured, "R1", CRS) == plain
    tagged = tmp_path / "lc_R1_100m_EPSG32633.tif"
    _raster(tagged, np.full((3, 3), 15))
    assert _land_cover_file(configured, "R1", CRS) == tagged


def test_substation_on_an_unusable_pixel_connects_at_the_nearest_one(region, tmp_path) -> None:
    """The only substation (column 10) stands on nodata, 1 km east of the land.

    9 km of route plus the 1 km last leg = 10 km. With a limit of 0.5 km it is left out,
    and the second one, on land 10 km north-east of the cell, takes over.
    """
    classes = np.full((11, 11), 15)
    classes[:, 10] = 0
    _raster(tmp_path / "lc_R1.tif", classes)
    row, meta, files = region()
    assert row["target_shift_km"] == pytest.approx(1.0, abs=0.01)
    assert row["routed_length_km"] == pytest.approx(10.0, abs=0.02)
    assert row["routed_cost_equiv_km"] == pytest.approx(10.0, abs=0.02)
    assert not row["node_changed"]  # it is still the nearest substation
    assert list(meta["targets_moved_km"]) == ["0"] and meta["targets_left_out"] == []
    audit = json.loads(files["audit"].read_text())
    assert not [c for c in audit["checks"] if c["status"] in ("warn", "crit")]

    subs = pd.DataFrame(
        {"node_code": ["S", "T"], "geometry": [_km(10.5, 5.5).wkt, _km(9.5, 10.5).wkt]}
    )
    subs.to_hdf(region.store, key="substations")
    row, meta, files = region({"max_target_shift_km": 0.5})
    assert row["routed_target_id"] == 1 and meta["targets_left_out"] == [0]
    audit = json.loads(files["audit"].read_text())
    assert {c["id"]: c["status"] for c in audit["checks"]}["targets"] == "warn"


def test_a_moved_substation_does_not_replace_one_that_stands_there(region, tmp_path) -> None:
    classes = np.full((11, 11), 15)
    classes[:, 10] = 0
    _raster(tmp_path / "lc_R1.tif", classes)
    subs = pd.DataFrame(
        {"node_code": ["T", "S"], "geometry": [_km(9.5, 5.5).wkt, _km(10.5, 5.5).wkt]}
    )
    subs.to_hdf(region.store, key="substations")
    row, _, _ = region()
    assert row["routed_target_id"] == 0 and row["target_shift_km"] == 0
    assert row["routed_length_km"] == pytest.approx(9.0, abs=0.02)

"""Reality-check layer: installation adapters, validation, access roads, grid capacity,
routing barriers/overlays and site cards, all on toy data."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import LineString, Point, box

from RESource import access_roads, grid_capacity
from RESource.audit import installations as inst
from RESource.audit import site_card, validation
from RESource.grid_routing import RoutingConfig, Surface, apply_vector_layers, route_field


def _cells() -> gpd.GeoDataFrame:
    """Two 1x1 degree cells: A eligible and cheap, B excluded."""
    return gpd.GeoDataFrame(
        {
            "x": [0.5, 1.5],
            "y": [0.5, 0.5],
            "potential_capacity_wind": [100.0, 0.0],
            "lcoe_wind": [40.0, 90.0],
            "wind_CF_mean": [0.35, 0.2],
            "potential_capacity_solar": [50.0, 10.0],
            "lcoe_solar": [60.0, 50.0],
            "nearest_station_distance_km": [5.0, 10.0],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        index=pd.Index(["A", "B"], name="cell"),
        crs="EPSG:4326",
    )


# ── installations ────────────────────────────────────────────────────────────


def test_table_adapter_maps_columns_and_measures_polygons(tmp_path) -> None:
    g = gpd.GeoDataFrame(
        {"pid": ["s1"], "mw": [5.0]}, geometry=[box(0.1, 0.1, 0.11, 0.11)], crs="EPSG:4326"
    )
    p = tmp_path / "solar.gpkg"
    g.to_file(p)
    out = inst.load(
        {
            "adapter": "table",
            "path": str(p),
            "technology": "PV",
            "columns": {"source_id": "pid", "capacity_mw": "mw"},
        }
    )
    assert out.loc[0, "technology"] == "solar"
    assert out.loc[0, "source_id"] == "s1"
    assert out.loc[0, "area_m2"] == pytest.approx(1.23e6, rel=0.02)  # ~1.1 km x 1.1 km


def test_missing_mapped_column_is_an_error(tmp_path) -> None:
    p = tmp_path / "w.gpkg"
    gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)], crs=4326).to_file(p)
    with pytest.raises(inst.InstallationSourceError, match="not in"):
        inst.load(
            {
                "adapter": "grw",
                "path": str(p),
                "technology": "wind",
                "columns": {"first_seen": "nope"},
            }
        )


def test_file_without_crs_is_refused(tmp_path) -> None:
    p = tmp_path / "x.shp"
    gpd.GeoDataFrame({"a": [1]}, geometry=[Point(0, 0)]).to_file(p)  # no .prj written
    with pytest.raises(inst.InstallationSourceError, match="no CRS"):
        inst.load({"adapter": "table", "path": str(p), "technology": "wind"})


def test_existing_plants_adapter(tmp_path) -> None:
    p = tmp_path / "plants.csv"
    p.write_text("technology,lat,lon,name,capacity_MW\nwind,0.5,1.5,Farm,30\n")
    out = inst.load({"adapter": "existing_plants", "path": str(p)})
    assert out.loc[0, "capacity_mw"] == 30
    assert out.loc[0, "source_id"] == "Farm"


# ── validation ───────────────────────────────────────────────────────────────


def _plants() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "source": "toy",
            "source_id": ["w1", "w2", "w3"],
            "technology": ["wind", "wind", "wind"],
            "capacity_mw": [10.0, 20.0, np.nan],
            "area_m2": [np.nan, 1e6, np.nan],
            "first_seen": pd.NA,
            "status": pd.NA,
        },
        geometry=[Point(0.5, 0.5), Point(1.5, 0.5), Point(5, 5)],
        crs="EPSG:4326",
    )


def test_validation_flags_plants_in_excluded_cells() -> None:
    t = validation.plant_table(_plants(), _cells())
    assert list(t["cell"]) == ["A", "B", None] or t["cell"].isna().iloc[2]
    s = validation.summary(t).iloc[0]
    assert s["n_in_region"] == 2
    assert s["n_in_excluded_cells"] == 1
    assert s["capacity_mw_in_excluded_cells"] == 20.0
    assert s["observed_mw_per_km2_median"] == pytest.approx(20.0)
    assert s["n_density_samples"] == 1


# ── access roads ─────────────────────────────────────────────────────────────


def test_straight_distance_to_road() -> None:
    cells = _cells()
    roads = gpd.GeoDataFrame(
        {"source": "t", "road_class": ["primary"]},
        geometry=[LineString([(0.5, 0.6), (0.5, 0.9)])],
        crs="EPSG:4326",
    )
    d = access_roads.straight_distance(cells, roads, "EPSG:3857")
    assert d.loc["A", "road_straight_km"] == pytest.approx(11.1, rel=0.02)  # 0.1 deg lat
    assert d.loc["A", "road_class"] == "primary"


def test_table_road_adapter_filters_classes(tmp_path) -> None:
    p = tmp_path / "roads.gpkg"
    gpd.GeoDataFrame(
        {"cls": ["primary", "track"]},
        geometry=[LineString([(0, 0), (1, 1)]), LineString([(0, 1), (1, 0)])],
        crs=4326,
    ).to_file(p)
    r = access_roads.load_roads(
        {"adapter": "table", "path": str(p), "class_column": "cls"},
        gpd.GeoDataFrame(geometry=[box(-1, -1, 2, 2)], crs=4326),
    )
    assert list(r["road_class"]) == ["primary"]


# ── grid capacity ────────────────────────────────────────────────────────────


def test_transfer_table_needs_timezone_and_converts_to_utc(tmp_path) -> None:
    p = tmp_path / "ttc.csv"
    p.write_text("t,lim,avail\n2024-01-01 00:00,1000,100\n2024-01-01 01:00,1000,-5\n")
    spec = {
        "path": str(p),
        "columns": {"timestamp": "t", "ttc_mw": "lim", "atc_mw": "avail"},
        "fixed": {"path": "BC-AB", "direction": "export"},
    }
    with pytest.raises(grid_capacity.GridCapacityError, match="timezone"):
        grid_capacity.load_transfer(spec)
    df = grid_capacity.load_transfer({**spec, "timezone": "Etc/GMT+8"})
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 08:00", tz="UTC")
    s = grid_capacity.path_summary(df).iloc[0]
    assert s["share_hours_atc_le_0"] == 0.5
    assert s["ttc_p50_mw"] == 1000


def test_headroom_filter_keeps_unknown_and_drops_full_nodes() -> None:
    targets = gpd.GeoDataFrame(
        {"name": ["Sub A", "Sub B", "Sub C"], "target_id": [0, 1, 2]},
        geometry=[Point(0, 0)] * 3,
        crs=4326,
    )
    head = pd.DataFrame({"node": ["sub a", "SUB B"], "headroom_mw": [200.0, 20.0]})
    t = grid_capacity.attach_headroom(targets, head)
    kept = grid_capacity.filter_by_headroom(t, 100.0)
    assert list(kept["name"]) == ["Sub A", "Sub C"]
    assert list(grid_capacity.filter_by_headroom(t, 100.0, keep_unknown=False)["name"]) == ["Sub A"]


def test_coincident_atc_caps_exports() -> None:
    idx = pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")
    tr = pd.DataFrame(
        {"path": "P", "direction": "export", "timestamp": idx, "atc_mw": [50.0, -10.0]}
    )
    d = grid_capacity.coincident_atc(tr, pd.Series([80.0, 80.0], index=idx), "P", "export")
    assert list(d["exportable_mw"]) == [50.0, 0.0]


# ── routing: barriers and overlays ───────────────────────────────────────────


def test_barrier_and_overlay_change_the_surface(tmp_path) -> None:
    res = 1000.0
    s = Surface(np.ones((1, 9)), rasterio.Affine(res, 0, 0, 0, -res, 0), "EPSG:3035")
    wall = tmp_path / "wall.gpkg"
    gpd.GeoDataFrame(geometry=[box(3100, -900, 3900, -100)], crs="EPSG:3035").to_file(wall)
    zone = tmp_path / "zone.gpkg"
    gpd.GeoDataFrame(geometry=[box(5100, -900, 5900, -100)], crs="EPSG:3035").to_file(zone)
    cfg = RoutingConfig(barrier_paths=(str(wall),), friction_overlays=((str(zone), 3.0),))
    s2, rep = apply_vector_layers(s, cfg)
    assert np.isnan(s2.friction[0, 3])
    assert s2.friction[0, 5] == 3.0
    assert rep["barriers"][0]["pixels"] == 1
    seeds = np.zeros((1, 9), int)
    seeds[0, 0] = 1
    f = route_field(s2, seeds, res)
    assert not np.isfinite(f.cost_m[8])  # cut off by the barrier


# ── site cards ───────────────────────────────────────────────────────────────


def test_site_card_writes_only_sections_with_evidence(tmp_path) -> None:
    cells = _cells()
    store = tmp_path / "s.h5"
    c = pd.DataFrame(cells.drop(columns="geometry"))
    c["geometry"] = cells.geometry.to_wkt()
    sub = pd.DataFrame({"name": ["S"], "geometry": ["POINT (0.2 0.2)"]})
    with pd.HDFStore(store, "w") as h:
        h.put("cells", c)
        h.put("substations", sub)
    plants = validation.plant_table(_plants(), cells)
    out = site_card.build_cards(store, "wind", tmp_path / "cards", top=1, plants=plants)
    page = out["A"].read_text()
    assert "Model values" in page and "Built plants" in page
    assert "Grid connection" not in page  # no routing table given
    assert (tmp_path / "cards" / "A.png").exists()


def test_farm_density_from_turbine_hull() -> None:
    # 3x3 turbines on a 500 m grid: hull 1 km², spacing 500 m, buffered hull 1 km² + ring
    xy = [(x * 500, y * 500) for x in range(3) for y in range(3)]
    t = gpd.GeoDataFrame(geometry=[Point(p) for p in xy], crs="EPSG:3005")
    reg = gpd.GeoDataFrame(
        {"source_id": ["F", "Far"], "capacity_mw": [18.0, 5.0], "n_units": [9, 2]},
        geometry=[Point(500, 500), Point(1e6, 1e6)],
        crs="EPSG:3005",
    )
    d = validation.farm_density(t, reg, "EPSG:3005").set_index("farm")
    assert d.loc["F", "n_detected"] == 9
    assert d.loc["F", "hull_km2"] == pytest.approx(1.0)
    assert d.loc["F", "mw_per_km2_hull"] == pytest.approx(18.0)
    assert d.loc["F", "hull_buffered_km2"] > 1.0
    assert d.loc["Far", "n_detected"] == 0 and np.isnan(d.loc["Far", "mw_per_km2_hull"])


def test_hour_ending_to_utc_handles_dst_days():
    from RESource.grid_capacity import GridCapacityError, hour_ending_to_utc

    # spring day 23 rows, autumn day 25 rows, as in BC Hydro TTC workbooks
    tz = "America/Vancouver"
    spring = hour_ending_to_utc(pd.Series(["03/09/2025"] * 23 + ["03/10/2025"]), tz)
    assert str(spring.iloc[0]) == "2025-03-09 08:00:00+00:00"  # 00:00 PST
    assert str(spring.iloc[23]) == "2025-03-10 07:00:00+00:00"  # 00:00 PDT
    autumn = hour_ending_to_utc(pd.Series(["11/02/2025"] * 25 + ["11/03/2025"]), tz)
    assert str(autumn.iloc[0]) == "2025-11-02 07:00:00+00:00"  # 00:00 PDT
    assert str(autumn.iloc[25]) == "2025-11-03 08:00:00+00:00"  # 00:00 PST
    with pytest.raises(GridCapacityError):
        hour_ending_to_utc(pd.Series(["03/09/2025"] * 24 + ["03/10/2025"]), "America/Vancouver")

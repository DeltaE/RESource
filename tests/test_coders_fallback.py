import os
from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from RESource.coders import CODERSData
from RESource.power_nodes import GridNodeLocator
from RESource.RESources import RESources_builder


class _DataHandler:
    def __init__(self):
        self.stored = {}

    def to_store(self, data, key):
        self.stored[key] = data.copy()

    def refresh(self):
        pass

    def from_store(self, key):
        return self.stored[key].copy()


def test_coders_connection_filter_uses_node_type_and_transmission_topology():
    substations = gpd.GeoDataFrame(
        {
            "node_code": ["BC_GEN_GSS", "BC_TERM_TSS", "BC_SW_SWS", "BC_LOAD_DSS", "ORPHAN"],
            "node_type": ["Generation", "Terminal", "Switching", "Distribution", "Terminal"],
        },
        geometry=[Point(index, 0) for index in range(5)],
        crs="EPSG:4326",
    )
    transmission_lines = pd.DataFrame(
        {
            "network_node_code_starting": ["BC_GEN_GSS", "BC_TERM_TSS"],
            "network_node_code_ending": ["BC_SW_SWS", "BC_LOAD_DSS"],
        }
    )
    coders = SimpleNamespace(
        coders_data_config={
            "connection_filter": {
                "enabled": True,
                "eligible_node_types": ["Generation", "Terminal"],
                "excluded_node_suffixes": ["INT", "IPT", "SWS", "JCT"],
                "require_transmission_endpoint": True,
            }
        }
    )

    filtered = CODERSData.filter_connection_substations(coders, substations, transmission_lines)

    assert filtered["node_code"].tolist() == ["BC_GEN_GSS", "BC_TERM_TSS"]


def test_osm_connection_distance_is_reported_in_kilometers():
    cells = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:4326",
    )
    lines = gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (1, 0)])],
        crs="EPSG:4326",
    )

    _, distance_km = GridNodeLocator.find_nearest_connection_point(
        None, Point(0.5, 0.5), cells.geometry.iloc[0], cells, lines
    )

    # 0.5 deg due south at ~0.5 deg N on the WGS84 ellipsoid (110.57 km per degree of
    # latitude there); the old flat 111.32 km/deg factor gave 55.66.
    assert distance_km == pytest.approx(55.29, abs=0.01)


def test_missing_coders_credentials_fall_back_to_osm(monkeypatch):
    class UnauthenticatedCODERS:
        def __init__(self, **_kwargs):
            self.api_user = None

        def is_available(self, _table_name):
            return False

        def get_table_provincial(self, _table_name):
            raise AssertionError("CODERS should not be queried without credentials")

    cells = gpd.GeoDataFrame({"x": [0.5], "y": [0.5]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    fallback_cells = cells.assign(fallback=True)
    datahandler = _DataHandler()
    builder = SimpleNamespace(
        country_name="Canada",
        region_short_code="BC",
        required_args={},
        era5_cutout=SimpleNamespace(get_era5_cutout=lambda **_kwargs: (None, None)),
        weather_year=2024,
        gridNodesProcessor=SimpleNamespace(),
        datahandler=datahandler,
        get_buses_path=lambda: None,
        get_processed_substations_path=lambda _source: None,
        _find_grid_nodes_from_osm=lambda: fallback_cells,
    )
    monkeypatch.setattr("RESource.RESources.CODERSData", UnauthenticatedCODERS)

    result = RESources_builder.find_grid_nodes(builder, cells=cells)

    assert result["fallback"].tolist() == [True]


def test_coders_api_failure_falls_back_to_osm(monkeypatch):
    class UnavailableCODERS:
        def __init__(self, **_kwargs):
            self.api_user = "test-key"

        def is_available(self, _table_name):
            return True

        def get_table_provincial(self, _table_name):
            raise RuntimeError("CODERS API returned 503")

    cells = gpd.GeoDataFrame({"x": [0.5], "y": [0.5]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    fallback_cells = cells.assign(fallback=True)
    builder = SimpleNamespace(
        country_name="Canada",
        region_short_code="BC",
        required_args={},
        era5_cutout=SimpleNamespace(get_era5_cutout=lambda **_kwargs: (None, None)),
        weather_year=2024,
        gridNodesProcessor=SimpleNamespace(),
        datahandler=_DataHandler(),
        get_buses_path=lambda: None,
        get_processed_substations_path=lambda _source: None,
        _find_grid_nodes_from_osm=lambda: fallback_cells,
    )
    monkeypatch.setattr("RESource.RESources.CODERSData", UnavailableCODERS)

    result = RESources_builder.find_grid_nodes(builder, cells=cells)

    assert result["fallback"].tolist() == [True]


def test_general_region_uses_uploaded_substations(tmp_path):
    substations_path = tmp_path / "substations.csv"
    substations_path.write_text("name,longitude,latitude\nstation,20.0,42.0\n", encoding="utf-8")
    cells = gpd.GeoDataFrame(
        {"x": [20.0], "y": [42.0]}, geometry=[box(19, 41, 21, 43)], crs="EPSG:4326"
    )
    datahandler = _DataHandler()
    locator = SimpleNamespace(
        find_grid_nodes_ERA5_cells=lambda substations, stored_cells: stored_cells,
        get_OSM_grid_lines=lambda: (_ for _ in ()).throw(
            AssertionError("OSM should not be queried when uploaded substations are valid")
        ),
    )
    builder = SimpleNamespace(
        country_name="Montenegro",
        region_short_code="ME",
        era5_cutout=SimpleNamespace(get_era5_cutout=lambda **_kwargs: (None, None)),
        weather_year=2024,
        gridNodesProcessor=locator,
        datahandler=datahandler,
        get_buses_path=lambda: substations_path,
        get_processed_substations_path=lambda _source: (
            tmp_path / "processed" / "substations_ME.pkl"
        ),
    )
    builder._load_uploaded_substations = lambda path: RESources_builder._load_uploaded_substations(
        builder, path
    )

    result = RESources_builder.find_grid_nodes(builder, cells=cells)

    assert len(datahandler.stored["substations"]) == 1
    assert (tmp_path / "processed" / "substations_ME.pkl").is_file()
    assert result.equals(cells)


def test_general_region_falls_back_to_osm_when_substations_are_missing(tmp_path):
    grid_lines = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs="EPSG:4326")
    cells = gpd.GeoDataFrame({"x": [0.5], "y": [0.5]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    datahandler = _DataHandler()
    builder = SimpleNamespace(
        country_name="Montenegro",
        region_short_code="ME",
        era5_cutout=SimpleNamespace(get_era5_cutout=lambda **_kwargs: (None, None)),
        weather_year=2024,
        gridNodesProcessor=SimpleNamespace(
            get_OSM_grid_lines=lambda: grid_lines,
            find_nearest_connection_point=lambda *_args: (Point(0, 0), 11.132),
        ),
        datahandler=datahandler,
        get_buses_path=lambda: tmp_path / "missing.csv",
        get_processed_substations_path=lambda _source: (
            tmp_path / "processed" / "substations_ME.pkl"
        ),
    )
    builder._load_uploaded_substations = lambda path: RESources_builder._load_uploaded_substations(
        builder, path
    )
    builder._find_grid_nodes_from_osm = lambda: RESources_builder._find_grid_nodes_from_osm(builder)

    result = RESources_builder.find_grid_nodes(builder, cells=cells)

    assert "nearest_connection_point" in result
    assert result["nearest_distance"].tolist() == pytest.approx([11.132])
    assert result["nearest_station_distance_km"].tolist() == pytest.approx([11.132])
    assert "lines" in datahandler.stored


@pytest.fixture
def coders_without_key(tmp_path):
    """CODERSData as built by a run with no API key, with an empty download folder."""
    coders = object.__new__(CODERSData)
    coders.api_user = None
    coders.url = "http://unused"
    coders.query = ""
    coders.region_short_code = "R1"
    coders.region_code_validity = True
    coders.coders_data_config = {}
    coders.data_pull = {
        "root": str(tmp_path),
        "substations": "network",
        "transmission_lines": "network",
    }
    coders.table_list = list(coders.data_pull)
    coders.fetch_data = lambda _table: pytest.fail("the API must not be called without a key")
    return coders


def test_cached_table_is_used_without_a_key(coders_without_key, tmp_path, monkeypatch):
    folder = tmp_path / "network"
    folder.mkdir()
    path = folder / "substations.pkl"
    pd.DataFrame(
        {
            "node_code": ["a", "b"],
            "province": ["R1", "R2"],
            "longitude": ["10.0", "20.0"],  # the API delivers text
            "latitude": ["50.0", "60.0"],
        }
    ).to_pickle(path)
    os.utime(path, (1_700_000_000, 1_700_000_000))  # 14 Nov 2023
    messages = []
    monkeypatch.setattr(
        "RESource.coders.utils.print_update", lambda **kw: messages.append(kw["message"])
    )

    assert coders_without_key.is_available("substations")
    result = coders_without_key.get_table_provincial("substations")

    assert result["node_code"].tolist() == ["a"]
    assert (result.geometry.x.iloc[0], result.geometry.y.iloc[0]) == (10.0, 50.0)
    assert any("cached" in m and "2023-11-14" in m for m in messages)


def test_no_key_and_no_cache_is_an_error(coders_without_key):
    assert not coders_without_key.is_available("substations")
    with pytest.raises(RuntimeError, match="no API key and no cached"):
        coders_without_key.get_table_canada("substations")

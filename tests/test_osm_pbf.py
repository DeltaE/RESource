"""Tests for reading tagged OSM features from a local extract (RESource.osm_pbf)."""

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from RESource.osm_pbf import (
    OSMSourceError,
    build_where,
    parse_other_tags,
    read_pbf_features,
    validate_osm_config,
)

# Tiny extract: an aerodrome area (closed way), a helipad node, a runway line, a
# power line, a power line outside the boundary, and an untagged node.
_OSM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="test">
  <node id="1" lat="0.10" lon="0.10"/>
  <node id="2" lat="0.10" lon="0.20"/>
  <node id="3" lat="0.20" lon="0.20"/>
  <node id="4" lat="0.20" lon="0.10"/>
  <node id="5" lat="0.50" lon="0.50"><tag k="aeroway" v="helipad"/></node>
  <node id="6" lat="0.60" lon="0.60"/>
  <node id="7" lat="0.70" lon="0.70"/>
  <node id="8" lat="5.00" lon="5.00"/>
  <node id="9" lat="5.10" lon="5.10"/>
  <node id="10" lat="0.30" lon="0.30"><tag k="name" v="untagged"/></node>
  <way id="100"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="aeroway" v="aerodrome"/><tag k="name" v="Test Field"/></way>
  <way id="101"><nd ref="6"/><nd ref="7"/><tag k="aeroway" v="runway"/></way>
  <way id="102"><nd ref="6"/><nd ref="7"/><tag k="power" v="line"/></way>
  <way id="103"><nd ref="8"/><nd ref="9"/><tag k="power" v="line"/></way>
  <way id="104"><nd ref="1"/><nd ref="3"/><tag k="power" v="minor_line"/></way>
</osm>
"""


@pytest.fixture()
def extract(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.osm"
    path.write_text(_OSM_XML)
    return path


@pytest.fixture()
def boundary() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=4326)


def test_aeroway_features_match_tags_and_element_types(extract, boundary):
    gdf = read_pbf_features(extract, "aeroway", ["aerodrome", "runway", "helipad"], boundary)
    got = sorted(zip(gdf["element"], gdf["id"], gdf["aeroway"], strict=True))
    assert got == [("node", 5, "helipad"), ("way", 100, "aerodrome"), ("way", 101, "runway")]
    assert gdf.crs.to_epsg() == 4326
    assert gdf.loc[gdf["id"] == 100, "name"].item() == "Test Field"


def test_value_filter_is_exact_and_boundary_excludes_outside(extract, boundary):
    gdf = read_pbf_features(extract, "power", ["line"], boundary)
    assert gdf["id"].tolist() == [102]  # 103 outside, 104 is minor_line


def test_any_value_and_empty_result(extract, boundary):
    assert sorted(read_pbf_features(extract, "power", True, boundary)["id"]) == [102, 104]
    empty = read_pbf_features(extract, "substation", ["transmission"], boundary)
    assert empty.empty
    assert list(empty.columns) == ["element", "id", "substation", "name", "geometry"]


def test_missing_extract_raises(tmp_path, boundary):
    with pytest.raises(OSMSourceError, match="not found"):
        read_pbf_features(tmp_path / "missing.osm.pbf", "power", ["line"], boundary)


def test_build_where_uses_column_or_other_tags():
    assert build_where(["aeroway", "other_tags"], "aeroway", ["runway"]) == (
        '"aeroway" IN (\'runway\') OR other_tags LIKE \'%"aeroway"=>"runway"%\''
    )
    assert build_where(["name"], "power", ["line"]) == ""


def test_parse_other_tags():
    assert parse_other_tags('"power"=>"line","voltage"=>"132000"') == {
        "power": "line",
        "voltage": "132000",
    }
    assert parse_other_tags(None) == {}
    assert parse_other_tags(float("nan")) == {}


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({}, "overpass"),
        ({"source": "overpass"}, "overpass"),
        ({"source": "pbf", "pbf_path": "x"}, "pbf"),
    ],
)
def test_validate_osm_config_defaults_to_overpass(cfg, expected):
    assert validate_osm_config(cfg) == expected


@pytest.mark.parametrize("cfg", [{"source": "pbf"}, {"source": "geofabrik"}])
def test_validate_osm_config_rejects_bad_config(cfg):
    with pytest.raises(ValueError):
        validate_osm_config(cfg)

"""Existing plants: reading a plant list, writing it to a store and showing it in the dash."""

from __future__ import annotations

import json

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from RESource import existing_plants as ep
from RESource.dash import store_summary

CSV = """country,Technology,Latitude,Longitude,RESource_region_code,name,capacity_MW,status,coord_source,source
AAA,Wind,0.5,0.5,A,Krivača,105.6,operating (2019),town centre (about ±0.1°),key2019
AAA,Solar,0.2,0.8,A,,,,original list; source not recorded,
BBB,Wind,1.5,1.5,B,Second,30,,,
"""


@pytest.fixture
def plants_csv(tmp_path):
    path = tmp_path / "existing_VREs_TEST.csv"
    path.write_text(CSV, encoding="utf-8")
    return path


def _store(tmp_path, region, x0):
    """A store named like a RESource run, with a one-square boundary from x0 to x0 + 1."""
    path = tmp_path / f"resources_Test_{region}_run_2024_20261205.h5"
    boundary = gpd.GeoDataFrame(
        {"Region": [region]}, geometry=[box(x0, x0, x0 + 1, x0 + 1)], crs="EPSG:4326"
    )
    pd.DataFrame({"Region": boundary["Region"], "geometry": boundary.geometry.to_wkt()}).to_hdf(
        path, key="boundary"
    )
    return path


def test_read_plants_normalises_names_and_keeps_empty_cells_empty(plants_csv):
    plants = ep.read_plants(plants_csv)
    assert list(plants.columns[:8]) == list(ep.COLUMNS)
    assert {"country", "RESource_region_code", "geometry"} <= set(plants.columns)
    assert plants["technology"].tolist() == ["wind", "solar", "wind"]
    assert plants.loc[0, "name"] == "Krivača"
    assert plants.loc[0, "capacity_MW"] == pytest.approx(105.6)
    assert np.isnan(plants.loc[1, "capacity_MW"]) and plants.loc[1, "name"] == ""
    assert plants.crs.to_epsg() == 4326 and plants.index.name == "csv_row"
    assert (plants.loc[0, "geometry"].x, plants.loc[0, "geometry"].y) == (0.5, 0.5)


@pytest.mark.parametrize(
    "text, message",
    [
        ("Technology,Latitude\nWind,1\n", "missing column"),
        ("tech,lat,lon\nWind,95,1\n", "latitude missing or outside"),
        ("tech,lat,lon\n,1,1\n", "no technology"),
        ("tech,lat,lon,capacity\nWind,1,1,about 30\n", "capacity_MW is not a number"),
        ("tech,lat,lon,capacity\nWind,1,1,-5\n", "capacity_MW is not a number"),
    ],
)
def test_read_plants_rejects_unusable_rows_with_their_line(tmp_path, text, message):
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        ep.read_plants(path)


def test_lines_are_reported_as_csv_line_numbers(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("tech,lat,lon\nWind,1,1\nWind,x,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line\(s\) 3$"):
        ep.read_plants(path)


def test_store_region_and_selection(plants_csv, tmp_path):
    plants = ep.read_plants(plants_csv)
    store = _store(tmp_path, "A", 0)
    assert ep.store_region(store) == "A"
    with pytest.raises(ValueError, match="file name"):
        ep.store_region(tmp_path / "plants.h5")
    by_code = ep.select_region(plants, region="A", region_column="RESource_region_code")
    by_boundary = ep.select_region(plants, boundary=ep.store_boundary(store))
    assert by_code.index.tolist() == by_boundary.index.tolist() == [0, 1]
    with pytest.raises(ValueError, match="no column"):
        ep.select_region(plants, region="A", region_column="zone")


def test_write_replaces_the_table_and_records_its_source(plants_csv, tmp_path):
    plants = ep.read_plants(plants_csv)
    store = _store(tmp_path, "A", 0)
    assert ep.load_plants(store) is None
    ep.write_plants(store, plants, source=plants_csv)
    ep.write_plants(store, plants.iloc[:2], source=plants_csv)  # replaces, never merges
    back = ep.load_plants(store)
    assert back.index.tolist() == [0, 1]
    assert back.crs.to_epsg() == 4326
    assert back.loc[0, "name"] == "Krivača" and back.loc[1, "name"] == ""
    assert back.loc[0, "geometry"].equals(plants.loc[0, "geometry"])
    with h5py.File(store, "r") as h5:
        attrs = h5[ep.STORE_KEY].attrs
        assert attrs["resource_source_file"] == str(plants_csv)
        assert len(attrs["resource_source_sha256"]) == 64 and attrs["resource_rows"] == 2
    assert pd.read_hdf(store, "boundary")["Region"].tolist() == ["A"]  # other tables untouched


def test_an_empty_selection_removes_the_table(plants_csv, tmp_path):
    plants = ep.read_plants(plants_csv)
    store = _store(tmp_path, "C", 5)
    ep.write_plants(store, plants)  # an earlier list that did place plants here
    ep.write_plants(store, ep.select_region(plants, boundary=ep.store_boundary(store)))
    assert ep.load_plants(store) is None
    summary = json.loads(store_summary.summarize_store(str(store)))
    assert "plants" not in summary and not summary["problems"]


def test_cli_writes_each_store_its_own_plants(plants_csv, tmp_path, capsys):
    stores = [_store(tmp_path, "A", 0), _store(tmp_path, "B", 1)]
    assert ep.main([str(plants_csv), *map(str, stores), "--dry-run"]) == 0
    assert all(ep.load_plants(s) is None for s in stores)
    assert (
        ep.main([str(plants_csv), *map(str, stores), "--region-column", "RESource_region_code"])
        == 0
    )
    out = capsys.readouterr().out
    assert "A: wrote 2 plants (wind 1, solar 1)" in out and "B: wrote 1 plants (wind 1)" in out
    assert "outside the store boundary" not in out and "in no store" not in out
    assert ep.load_plants(stores[1])["name"].tolist() == ["Second"]


def test_cli_reports_plants_outside_the_boundary_and_plants_left_over(plants_csv, tmp_path, capsys):
    store = _store(tmp_path, "B", 3)  # boundary far from every plant
    assert ep.main([str(plants_csv), str(store), "--region-column", "RESource_region_code"]) == 0
    out = capsys.readouterr().out
    assert "outside the store boundary: Second (wind, 1.5000, 1.5000)" in out
    assert "2 plant(s) in no store" in out


def test_dash_summary_reads_plants_when_present(plants_csv, tmp_path):
    plants = ep.read_plants(plants_csv)
    a, b = _store(tmp_path, "A", 0), _store(tmp_path, "B", 1)
    bare = json.loads(store_summary.summarize_store(str(a)))
    assert "plants" not in bare and not bare["problems"]
    for store, region in ((a, "A"), (b, "B")):
        ep.write_plants(
            store,
            ep.select_region(plants, region=region, region_column="RESource_region_code"),
            source=plants_csv,
        )
    one = json.loads(store_summary.summarize_store(str(a)))
    assert not one["problems"]
    pl = one["plants"]
    assert (
        pl["key"] == "existing_plants" and pl["n"] == 2 and pl["techs"] == {"wind": 1, "solar": 1}
    )
    assert pl["sources"] == [str(plants_csv)]
    wind = pl["points"][0]
    assert wind == {
        "x": 0.5,
        "y": 0.5,
        "tech": "wind",
        "name": "Krivača",
        "mw": 105.6,
        "status": "operating (2019)",
        "coord": "town centre (about ±0.1°)",
        "src": "key2019",
    }
    solar = pl["points"][1]
    assert solar["name"] is None and solar["mw"] is None and solar["status"] is None
    both = json.loads(
        store_summary.combine_summaries(
            [store_summary.summarize_store(str(s)) for s in (a, b)], "All"
        )
    )
    assert both["plants"]["n"] == 3 and both["plants"]["techs"] == {"wind": 2, "solar": 1}
    assert [p["region"] for p in both["plants"]["points"]] == ["A", "A", "B"]


def test_text_columns_are_written_as_one_block(plants_csv, tmp_path):
    """pandas gives every text block at least 1 MiB on disk: keep them in one."""
    store = _store(tmp_path, "A", 0)
    ep.write_plants(store, ep.read_plants(plants_csv))
    with h5py.File(store, "r") as h5:
        group = h5[ep.STORE_KEY]
        text = [k for k in group if k.endswith("_values") and group[k].dtype == object]
    assert len(text) == 1

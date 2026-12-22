import geopandas as gpd
from shapely.geometry import box

from RESource.audit import tenures


def test_iul_filter():
    assert tenures.iul_filter(["WINDPOWER", "SOLAR POWER"]) == (
        "TENURE_SUBTYPE = 'INVESTIGATIVE LICENCE' AND TENURE_PURPOSE IN ('WINDPOWER','SOLAR POWER')"
    )


def test_overlap_dissolves_shared_ground():
    zones = gpd.GeoDataFrame(
        {"id": ["a", "b"]},
        geometry=[box(0, 0, 1000, 1000), box(5000, 0, 6000, 1000)],
        crs="EPSG:3005",
    ).set_index("id")
    # two tenures overlapping each other over zone a: union covers x 0..750
    t = gpd.GeoDataFrame(
        {"CROWN_LANDS_FILE": ["2", "1"]},
        geometry=[box(-100, 0, 500, 1000), box(250, 0, 750, 1000)],
        crs="EPSG:3005",
    )
    out = tenures.overlap(zones, t)
    assert out.loc["a", "tenure_km2"] == 0.75
    assert out.loc["a", "share"] == 0.75
    assert out.loc["a", "n_tenures"] == 2
    assert out.loc["a", "files"] == "1;2"
    assert out.loc["b", "share"] == 0.0
    assert out.loc["b", "files"] == ""


def test_overlap_empty_tenures():
    zones = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs="EPSG:3005")
    out = tenures.overlap(zones, zones.iloc[0:0])
    assert out["share"].tolist() == [0.0]

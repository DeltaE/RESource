"""Tests for the oblique layer-stack figure (RESource.layer_stack)."""

import geopandas as gpd
import matplotlib as mpl
import numpy as np
import pytest
import rasterio
from shapely.geometry import LineString, box

from RESource.layer_stack import (
    ExclusionPanel,
    SheetTransform,
    StackLayer,
    mosaic_binary,
    plot_layer_stack,
)

mpl.use("Agg")
CRS = "EPSG:3035"


@pytest.fixture
def outline():
    return gpd.GeoSeries([box(0, 0, 10_000, 20_000)], crs=CRS)


def test_fit_gives_unit_width_from_origin(outline):
    t = SheetTransform(tuple(outline.total_bounds), rotate_deg=-45, squash=0.35).fit(outline)
    x0, y0, x1, _ = t.geoms(outline).total_bounds
    assert x0 == pytest.approx(0, abs=1e-9)
    assert y0 == pytest.approx(0, abs=1e-9)
    assert x1 == pytest.approx(1)


def test_north_direction_after_rotation_and_squash(outline):
    # Rotating -45 deg then halving y: north (0, 1) -> (sin 45, 0.5 cos 45), i.e. atan(0.5) above east.
    t = SheetTransform(tuple(outline.total_bounds), rotate_deg=-45, squash=0.5)
    d = t.direction(0, 1)
    assert np.degrees(np.arctan2(d[1], d[0])) == pytest.approx(np.degrees(np.arctan(0.5)))


def test_flat_transform_keeps_north_up(outline):
    t = SheetTransform(tuple(outline.total_bounds), rotate_deg=0, squash=0.6)
    assert t.direction(0, 1) == pytest.approx([0, 1])


def test_raster_and_vector_transforms_agree(outline):
    t = SheetTransform(tuple(outline.total_bounds), rotate_deg=-45, squash=0.35).fit(outline)
    pt = (2_500.0, 7_500.0)
    vec = t.geoms(gpd.GeoSeries.from_xy([pt[0]], [pt[1]]), scale=0.5, dx=0.1, dy=0.2).iloc[0]
    ras = t.mpl(scale=0.5, dx=0.1, dy=0.2).transform([pt])[0]
    assert (vec.x, vec.y) == pytest.approx(tuple(ras))


def test_mosaic_binary_flags_excluded_classes(tmp_path, outline):
    # 2 x 1 km raster over the outline: class 1 on the west half, class 2 on the east half.
    data = np.ones((20, 10), dtype=np.int32)
    data[:, 5:] = 2
    path = tmp_path / "classes.tif"
    tf = rasterio.transform.from_origin(0, 20_000, 1_000, 1_000)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=10,
        count=1,
        dtype="int32",
        crs=CRS,
        transform=tf,
        nodata=-9999,
    ) as dst:
        dst.write(data, 1)
    arr, extent = mosaic_binary([path], lambda a: a == 2, outline, CRS, res=1_000)
    assert extent[0] == 0 and extent[3] == 20_000
    assert arr[:20, :5].sum() == 0  # the grid adds one pixel row and column beyond the outline
    assert arr[:20, 5:10].min() == 1


def test_plot_layer_stack_draws_all_parts(outline):
    cells = gpd.GeoSeries([box(0, 0, 5_000, 10_000), box(5_000, 10_000, 10_000, 20_000)], crs=CRS)
    lines = gpd.GeoSeries([LineString([(0, 0), (10_000, 20_000)])], crs=CRS)
    layers = [
        StackLayer("Grid", "grid", cells),
        StackLayer(
            "Land",
            "value",
            cells,
            values=[10.0, 90.0],
            cmap="Greens",
            norm=mpl.colors.Normalize(0, 100),
            unit="Share (%)",
            feed=True,
        ),
        StackLayer("Lines", "lines", lines),
    ]
    panels = [
        ExclusionPanel(
            "Raster rule", raster=np.eye(20, 10, dtype=np.uint8), extent=(0, 10_000, 0, 20_000)
        ),
        ExclusionPanel("Vector rule", geoms=cells.iloc[:1].buffer(500)),
    ]
    fig, ax = plot_layer_stack(outline, layers, panels, title="T", note="ERA5 weather year 2025")
    texts = {t.get_text() for t in ax.texts}
    assert {
        "Grid",
        "Land",
        "Lines",
        "Raster rule",
        "Vector rule",
        "Land exclusions",
        "N",
        "T",
    } <= texts
    assert len(ax.child_axes) == 1  # one colour bar (inset of the main axes)
    mpl.pyplot.close(fig)

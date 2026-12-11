"""Central plot styling: theme resolution, isolation from visuals.py, colour-vision safety."""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from RESource import plot_style as ps

# Machado, Oliveira & Fernandes (2009), severity 1.0, applied in linear RGB.
CVD = {
    "protan": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deutan": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "tritan": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}


def _linear(rgb):
    rgb = np.asarray(rgb, float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _simulate(hex_color, kind):
    lin = np.clip(np.asarray(CVD[kind]) @ _linear(mpl.colors.to_rgb(hex_color)), 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def _luminance(rgb):
    return _linear(rgb) @ np.array([0.2126, 0.7152, 0.0722])


@pytest.fixture(autouse=True)
def restore_rc():
    with mpl.rc_context():
        yield
    ps.use()


def test_default_is_arial_and_colorblind():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theme = ps.use()
    assert theme == {"font": "Arial", "palette": "colorblind", "look": "clean"}
    assert mpl.rcParams["font.family"] == ["sans-serif"]
    assert mpl.rcParams["font.sans-serif"][0] == "Arial"
    assert ps.color("solar") == "#E69F00" and ps.color("wind") == "#0072B2"


def test_explicit_arguments_beat_config_and_config_beats_defaults():
    cfg = {"plot_style": {"font": "Times New Roman", "palette": "classic"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ps.use(cfg=cfg) == {
            "font": "Times New Roman",
            "palette": "classic",
            "look": "classic",
        }
        assert mpl.rcParams["font.family"] == ["serif"]
        assert ps.use(palette="colorblind", cfg=cfg)["palette"] == "colorblind"
    assert ps.cmap("solar") == "YlOrBr"


def test_unknown_palette_is_rejected():
    with pytest.raises(ValueError, match="Unknown palette"):
        ps.use(palette="rainbow")


def test_context_restores_previous_theme():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps.use(palette="colorblind")
        with ps.context(palette="classic", font="Times New Roman"):
            assert ps.cmap("wind") == "BuPu"
            assert mpl.rcParams["font.family"] == ["serif"]
    assert ps.active()["palette"] == "colorblind"
    assert mpl.rcParams["font.family"] == ["sans-serif"]


def test_visuals_draws_with_the_active_theme_instead_of_resetting_it():
    import geopandas as gpd
    from shapely.geometry import box

    import RESource.visuals as vis

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps.use(font="Times New Roman")
    cells = gpd.GeoDataFrame(
        {
            "lcoe_solar": [60.0, 90.0],
            "solar_CF_mean": [0.15, 0.17],
            "potential_capacity_solar": [5.0, 9.0],
        },
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:3035",
    )
    fig, ax = plt.subplots()
    vis.get_data_in_map_plot(cells, resource_type="solar", datafield="score", ax=ax, show=False)
    plt.close(fig)
    assert mpl.rcParams["font.family"] == ["serif"]
    assert (
        ax.collections[-1].get_cmap().name == ps.cmap("solar") + "_r"
    )  # LCOE score: low cost = dark


@pytest.mark.parametrize("kind", sorted(CVD))
def test_solar_and_wind_stay_distinct_under_colour_vision_deficiency(kind):
    ps.use(palette="colorblind")
    solar, wind = (_simulate(ps.color(t), kind) for t in ("solar", "wind"))
    assert np.linalg.norm(solar - wind) > 0.4


@pytest.mark.parametrize("name", ["solar", "wind", "land", "sequential", "lcoe"])
def test_sequential_maps_have_monotonic_lightness(name):
    ps.use(palette="colorblind")
    lum = _luminance(mpl.colormaps[ps.cmap(name)](np.linspace(0, 1, 32))[:, :3])
    steps = np.diff(lum)
    assert (steps <= 1e-3).all() or (steps >= -1e-3).all()


def test_clean_look_is_default_and_classic_palette_brings_classic_look():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ps.use()["look"] == "clean"
        assert ps.weight() == "normal" and ps.weight("title") == "bold"
        assert mpl.rcParams["axes.spines.top"] is False and mpl.rcParams["axes.grid"] is True
        assert ps.use(palette="classic")["look"] == "classic"
        assert ps.weight() == "bold" and mpl.rcParams["axes.spines.top"] is True
        assert ps.use(palette="colorblind", look="classic")["look"] == "classic"
    with pytest.raises(ValueError, match="Unknown look"):
        ps.use(look="fancy")


def test_turbine_marker_stands_on_its_point_and_is_one_outline():
    from matplotlib.markers import MarkerStyle

    path = ps.turbine_marker()
    v = path.vertices
    assert v[:, 1].min() == pytest.approx(0.0)  # tower base on the marked point
    assert np.abs(v[v[:, 1] < 1e-9, 0]).max() < 0.2  # ... and centred on it horizontally
    # One silhouette: no holes or loose parts.
    assert (path.codes == mpl.path.Path.MOVETO).sum() == 1
    # Matplotlib scales a path marker by its largest absolute coordinate: the glyph is size/2 tall.
    marker = MarkerStyle(path)
    drawn = marker.get_transform().transform(marker.get_path().vertices)
    assert np.ptp(drawn[:, 1]) == pytest.approx(0.5)
    centred = ps.turbine_marker(centred=True).vertices
    assert centred[:, 1].min() == pytest.approx(-centred[:, 1].max())
    fig, ax = plt.subplots()
    ax.scatter([0, 1], [0, 1], marker=path, s=400, facecolors="#D55E00", edgecolors="white")
    fig.canvas.draw()
    plt.close(fig)

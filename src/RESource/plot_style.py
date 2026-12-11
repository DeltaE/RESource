"""Central plot styling for RESource figures: one font, one palette, set in one place.

Call :func:`use` once at the top of a notebook or script; every ``RESource.visuals``
function then draws with that font and those colours instead of forcing its own.

    >>> from RESource import plot_style as ps
    >>> ps.use(font="Arial")                     # colour-blind palette is the default
    >>> ps.use(palette="classic")                # pre-2026 colours and look, to recreate old figures
    >>> ps.use(look="classic")                   # bold text with the colour-blind palette
    >>> ps.use(cfg=cfg)                          # read ``plot_style: {font, palette}`` from a config
    >>> ps.color("solar"), ps.cmap("wind")
    >>> with ps.context(font="Times New Roman"):  # temporary override for one figure
    ...     ...

Precedence: explicit arguments > ``cfg["plot_style"]`` > defaults (Arial, colour-blind, clean).

Looks
-----
``clean`` (default): regular-weight text (titles stay bold), thin light-grey axes without
top/right spines, faint grid. ``classic``: the previous bold Elsevier look. If only
``palette="classic"`` is given, the classic look comes with it.

Palettes
--------
``colorblind`` (default): categorical colours from Okabe & Ito (2008), "Color Universal
Design", https://jfly.uni-koeln.de/color/; sequential colour maps with monotonic
lightness (readable under common colour-vision deficiencies and in greyscale); diverging
map ``PuOr``. ``classic`` reproduces the colours ``visuals.py`` used before this module.

Fonts
-----
Arial is requested first. It cannot be bundled (licence), so on machines without it the
metric-compatible Liberation Sans / Arimo is used and a single warning is issued; text
widths and line breaks then match Arial. Install Arial to embed the real font.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE_STYLE = Path(__file__).parent / "visual_styles" / "elsevier.mplstyle"

DEFAULT_FONT = "Arial"
DEFAULT_PALETTE = "colorblind"
DEFAULT_LOOK = "clean"

_AXIS_GREY = "#6f6f6f"
LOOKS: dict[str, dict] = {
    "clean": {
        "weight": "normal",
        "rc": {
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "bold",
            "axes.linewidth": 0.6,
            "axes.edgecolor": _AXIS_GREY,
            "axes.labelcolor": "#222222",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#e3e3e3",
            "grid.linewidth": 0.5,
            "xtick.color": _AXIS_GREY,
            "ytick.color": _AXIS_GREY,
            "xtick.labelcolor": "#222222",
            "ytick.labelcolor": "#222222",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
        },
    },
}
# classic: matplotlib defaults for every key the clean look touches, so switching back resets them
LOOKS["classic"] = {
    "weight": "bold",
    "rc": {k: mpl.rcParamsDefault[k] for k in LOOKS["clean"]["rc"] if k != "legend.frameon"},
}

# Okabe & Ito (2008) colour-universal-design set.
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}

PALETTES: dict[str, dict] = {
    "colorblind": {
        "cycle": [
            OKABE_ITO[k]
            for k in (
                "blue",
                "orange",
                "bluish_green",
                "vermillion",
                "reddish_purple",
                "sky_blue",
                "yellow",
                "black",
            )
        ],
        "colors": {
            "solar": OKABE_ITO["orange"],
            "wind": OKABE_ITO["blue"],
            "existing": OKABE_ITO["black"],
            "excluded": "#BDBDBD",
            "boundary": "#222222",
        },
        "cmaps": {
            "solar": "YlOrBr",  # single-hue-family, monotonic lightness
            "wind": "PuBu",
            "land": "Greens",
            "sequential": "cividis",
            "lcoe": "viridis",  # low cost = dark (matches the dashboard)
            "diverging": "PuOr",
            "excluded": "Greys",
        },
    },
    "classic": {
        "cycle": list(mpl.colormaps["Set2"].colors),
        "colors": {
            "solar": "#d6851c",
            "wind": "#6f32e0",
            "existing": "#000000",
            "excluded": "lightgrey",
            "boundary": "#222222",
        },
        "cmaps": {
            "solar": "YlOrRd",
            "wind": "BuPu",
            "land": "Greens",
            "sequential": "viridis",
            "lcoe": "viridis",
            "diverging": "coolwarm",
            "excluded": "Greys",
        },
    },
}

FONT_FALLBACKS = {
    "Arial": ["Arial", "Liberation Sans", "Arimo", "Helvetica", "DejaVu Sans"],
    "Times New Roman": ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
}
_SERIF = {"Times New Roman", "Times", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"}

_active: dict | None = None
_warned: set[str] = set()


def _font_available(name: str) -> bool:
    try:
        font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
        return True
    except ValueError:
        return False


def _font_rc(font: str) -> dict:
    chain = FONT_FALLBACKS.get(font, [font, "DejaVu Sans"])
    if not _font_available(font) and font not in _warned:
        _warned.add(font)
        used = next((f for f in chain if _font_available(f)), "DejaVu Sans")
        warnings.warn(f"Font {font!r} is not installed; using {used!r}.", stacklevel=3)
    family = "serif" if font in _SERIF else "sans-serif"
    return {"font.family": family, f"font.{family}": chain}


def _resolve(font, palette, cfg, look=None) -> tuple[str, str, str]:
    from_cfg = (cfg or {}).get("plot_style") or {}
    font = font or from_cfg.get("font") or DEFAULT_FONT
    palette = palette or from_cfg.get("palette") or DEFAULT_PALETTE
    look = look or from_cfg.get("look") or ("classic" if palette == "classic" else DEFAULT_LOOK)
    if palette not in PALETTES:
        raise ValueError(f"Unknown palette {palette!r}; choose from {sorted(PALETTES)}.")
    if look not in LOOKS:
        raise ValueError(f"Unknown look {look!r}; choose from {sorted(LOOKS)}.")
    return font, palette, look


def rc(
    font: str | None = None,
    palette: str | None = None,
    cfg: dict | None = None,
    look: str | None = None,
) -> dict:
    """Return the rcParams for a theme without applying them."""
    font, palette, look = _resolve(font, palette, cfg, look)
    params = dict(mpl.rc_params_from_file(BASE_STYLE, use_default_template=False))
    params.update(LOOKS[look]["rc"])
    params.update(_font_rc(font))
    params["axes.prop_cycle"] = mpl.cycler(color=PALETTES[palette]["cycle"])
    params["image.cmap"] = PALETTES[palette]["cmaps"]["sequential"]
    return params


def use(
    font: str | None = None,
    palette: str | None = None,
    cfg: dict | None = None,
    look: str | None = None,
) -> dict:
    """Apply a theme globally. Returns the resolved ``{"font", "palette", "look"}``."""
    global _active
    font, palette, look = _resolve(font, palette, cfg, look)
    mpl.rcParams.update(rc(font, palette, look=look))
    _active = {"font": font, "palette": palette, "look": look}
    return dict(_active)


def ensure_default() -> None:
    """Apply the default theme once, unless :func:`use` has already been called."""
    if _active is None:
        use()


def active() -> dict:
    """The theme currently applied (the default one if none was chosen)."""
    ensure_default()
    return dict(_active)


@contextmanager
def context(font: str | None = None, palette: str | None = None, look: str | None = None):
    """Temporarily switch font, palette and/or look; restores the previous theme afterwards."""
    global _active
    prev = active()
    font, palette = font or prev["font"], palette or prev["palette"]
    look = look or (
        "classic" if palette == "classic" and palette != prev["palette"] else prev["look"]
    )
    with plt.rc_context(rc(font, palette, look=look)):
        _active = {"font": font, "palette": palette, "look": look}
        try:
            yield
        finally:
            _active = prev


def color(name: str) -> str:
    """Named categorical colour of the active palette (``solar``, ``wind``, ``excluded`` ...)."""
    return PALETTES[active()["palette"]]["colors"][name]


def cmap(name: str) -> str:
    """Named colour-map of the active palette (``solar``, ``wind``, ``land``, ``lcoe`` ...)."""
    return PALETTES[active()["palette"]]["cmaps"][name]


def cycle() -> list:
    """Categorical colour cycle of the active palette."""
    return list(PALETTES[active()["palette"]]["cycle"])


def weight(kind: str = "text") -> str:
    """Font weight for annotations, labels and ticks under the active look (titles stay bold)."""
    return "bold" if kind == "title" else LOOKS[active()["look"]]["weight"]


def turbine_marker(centred: bool = False) -> mpl.path.Path:
    """Wind-turbine glyph (tapered tower, three-blade rotor) for marking wind farms on maps.

    The tower base is at (0, 0), so the glyph stands on the point it marks::

        ax.scatter(x, y, marker=ps.turbine_marker(), s=size**2)

    Matplotlib scales a path marker so that its largest absolute coordinate spans half the
    marker size; this glyph is therefore ``size / 2`` points tall. ``centred=True`` puts the
    glyph's vertical middle at (0, 0), for a legend handle: drawn with ``markersize=size / 2``
    it has the same height as the map glyph. The outline is a single polygon, so an edge or
    a white halo traces the silhouette only.
    """
    import numpy as np
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    hub = np.array([0.0, 1.0])
    tower = Polygon([(-0.11, 0.0), (0.11, 0.0), (0.05, 1.0), (-0.05, 1.0)])
    parts = [tower, Point(hub).buffer(0.13)]
    for angle in (90, 210, 330):
        d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])  # along the blade
        n = np.array([-d[1], d[0]])  # towards the leading edge
        blade = [hub + 0.05 * d, hub + 0.3 * d + 0.17 * n, hub + 0.82 * d, hub + 0.3 * d - 0.07 * n]
        parts.append(Polygon(blade))
    outline = np.asarray(unary_union(parts).exterior.coords)
    if centred:
        outline[:, 1] -= (outline[:, 1].min() + outline[:, 1].max()) / 2
    return mpl.path.Path(outline, closed=True)

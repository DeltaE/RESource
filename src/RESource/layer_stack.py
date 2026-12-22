"""Oblique layer-stack figure: from land and weather data to resource clusters.

Draws the map layers of a RESource assessment as flattened sheets stacked upwards
(e.g. ERA5 grid, land availability, wind speed, power lines, clusters), with the
individual land-exclusion layers as a column of small flat maps on the left whose
bracket feeds the land-availability sheet.

The module is study-agnostic: callers pass the region outline, the layers and the
exclusion panels already in one projected CRS (metres). Rasters are drawn with
``imshow`` through the same affine transform as the vector layers, so cells and
pixels stay aligned.

Example
-------
>>> fig, ax = plot_layer_stack(countries.geometry, layers, exclusions,
...                            title="From land and weather data to wind clusters")
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from shapely import affinity

__all__ = [
    "StackLayer",
    "ExclusionPanel",
    "SheetTransform",
    "plot_layer_stack",
    "mosaic_binary",
]


@dataclass
class StackLayer:
    """One sheet of the stack, listed bottom to top.

    kind
        ``'grid'``: outlines of ``geoms`` (e.g. ERA5 cells); ``'lines'``: line work
        (e.g. power lines); ``'value'``: polygons coloured by ``values`` with a
        colour bar.
    values
        Numbers per geometry for ``'value'`` layers (same order as ``geoms``).
    feed
        The exclusion bracket points at this sheet (the land-availability layer).
    """

    label: str
    kind: Literal["grid", "lines", "value"]
    geoms: gpd.GeoSeries
    values: Sequence[float] | None = None
    cmap: str | mpl.colors.Colormap | None = None
    norm: mpl.colors.Normalize | None = None
    ticks: Sequence[float] | None = None
    tick_labels: Sequence[float] | None = None  # subset of ticks to label (default: all)
    unit: str = ""
    color: str = "#888888"
    linewidth: float = 0.15
    edgecolor: str = "none"
    feed: bool = False


@dataclass
class ExclusionPanel:
    """One small map in the left column: a binary raster (1 = excluded) or geometries."""

    label: str
    raster: np.ndarray | None = None
    extent: tuple[float, float, float, float] | None = None  # (xmin, xmax, ymin, ymax), raster CRS
    geoms: gpd.GeoSeries | None = None


@dataclass
class SheetTransform:
    """Rotate about the outline centre, flatten vertically, normalise to unit width.

    ``rotate_deg=-45`` with ``squash≈0.35`` gives the usual oblique view in which a
    square grid reads as diamonds; ``rotate_deg=0`` gives a flat, squashed map.
    """

    bounds: tuple[float, float, float, float]  # outline total_bounds, CRS units
    rotate_deg: float = -45.0
    squash: float = 0.35
    _m: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        t = np.deg2rad(self.rotate_deg)
        rot = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        flat = np.diag([1.0, self.squash, 1.0])
        centre = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
        m = flat @ rot @ centre
        corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]]).T
        px, py = (m @ corners)[:2]
        k = 1.0 / (px.max() - px.min())  # bounding-box width -> 1 (refined by fit())
        self._m = np.array([[k, 0, -k * px.min()], [0, k, -k * py.min()], [0, 0, 1]]) @ m

    def fit(self, outline: gpd.GeoSeries) -> SheetTransform:
        """Rescale so the transformed outline (not its bounding box) is unit width from x = 0, y = 0."""
        bx0, by0, bx1, _ = self.geoms(outline).total_bounds
        k = 1.0 / (bx1 - bx0)
        self._m = np.array([[k, 0, -k * bx0], [0, k, -k * by0], [0, 0, 1]]) @ self._m
        return self

    def matrix(self, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
        return np.array([[scale, 0, dx], [0, scale, dy], [0, 0, 1]]) @ self._m

    def geoms(
        self, gs: gpd.GeoSeries, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0
    ) -> gpd.GeoSeries:
        m = self.matrix(scale, dx, dy)
        gs = gs[gs.notna() & ~gs.is_empty]
        p = [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]]
        return gs.apply(lambda g: affinity.affine_transform(g, p))

    def mpl(self, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> mpl.transforms.Affine2D:
        return mpl.transforms.Affine2D(self.matrix(scale, dx, dy))

    def direction(self, vx: float, vy: float) -> np.ndarray:
        """Unit vector of a map direction (e.g. north = (0, 1)) after the transform."""
        v = self._m[:2, :2] @ np.array([vx, vy])
        return v / np.hypot(*v)


def mosaic_binary(
    paths: Sequence,
    excluded: Callable[[np.ndarray], np.ndarray],
    outline: gpd.GeoSeries,
    crs,
    res: float = 1000.0,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Mosaic per-region rasters onto one grid and flag excluded pixels.

    Each raster is reprojected (nearest neighbour) to a ``res``-metre grid covering
    ``outline`` in ``crs``; a pixel is 1 where ``excluded(values)`` is true in any
    source, 0 elsewhere and outside the outline.

    Returns
    -------
    array, extent
        ``uint8`` array (row 0 = north) and ``(xmin, xmax, ymin, ymax)`` for ``imshow``.
    """
    import rasterio
    from rasterio import features, warp

    x0, y0, x1, y1 = outline.total_bounds
    w, h = int((x1 - x0) // res) + 1, int((y1 - y0) // res) + 1
    tf = rasterio.transform.from_origin(x0, y1, res, res)
    inside = features.geometry_mask(outline, (h, w), tf, invert=True)
    out = np.zeros((h, w), dtype=np.uint8)
    for path in paths:
        with rasterio.open(path) as src:
            dst = np.full((h, w), -1, dtype=np.int32)
            warp.reproject(
                src.read(1).astype(np.int32),
                dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=tf,
                dst_crs=crs,
                src_nodata=src.nodata,
                dst_nodata=-1,
                resampling=warp.Resampling.nearest,
            )
        hit = dst != -1
        out[hit] = np.maximum(out[hit], np.asarray(excluded(dst[hit])).astype(np.uint8))
    return np.where(inside, out, 0).astype(np.uint8), (x0, x0 + w * res, y1 - h * res, y1)


def _draw_sheet_base(ax, sheet, outline, z, dy, shadow):
    """Opaque white sheet (hides the layers below), optionally with a grey offset shadow."""
    if shadow:
        sheet.geoms(outline, dx=0.006, dy=dy - 0.010).plot(
            ax=ax, color="#d9d9d9", edgecolor="none", zorder=z - 0.5
        )
    sheet.geoms(outline, dy=dy).plot(ax=ax, color="white", edgecolor="none", zorder=z)


def plot_layer_stack(
    outline: gpd.GeoSeries,
    layers: Sequence[StackLayer],
    exclusions: Sequence[ExclusionPanel] = (),
    *,
    title: str | None = None,
    subtitle: str | None = None,
    note: str | None = None,
    excluded_label: str = "Excluded",
    excluded_color: str = "#c0504d",
    exclusions_label: str = "Land exclusions",
    borders: gpd.GeoSeries | None = None,
    rotate_deg: float = -45.0,
    squash: float = 0.35,
    overlap: float = 0.45,
    panel_squash: float = 0.55,
    shadow: bool = False,
    north_arrow: bool = True,
    figsize: tuple[float, float] = (7.5, 7.5),
    dpi: int = 150,
    fontsize: float = 9.0,
    panel_fontsize: float | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Draw the layer stack. See the module docstring.

    Parameters
    ----------
    outline
        Region (e.g. dissolved country) polygons; every sheet is cut from it.
    layers
        Sheets from bottom to top.
    exclusions
        Small maps in the left column, top to bottom; their bracket points at the
        layer with ``feed=True`` (or the second layer).
    title, subtitle, note
        Bold title, regular subtitle, light-grey note (e.g. the weather year), left-aligned.
    borders
        Lines drawn on every sheet (default: ``outline`` boundaries).
    rotate_deg, squash
        Oblique view of the sheets and the exclusion maps (``panel_squash`` for the latter).
    overlap
        Share of a sheet's height hidden by the sheet above (0 = no overlap).
    shadow
        Grey offset under each sheet (off by default: RESource figures use none).
    panel_fontsize
        Font size of the exclusion-map labels and legend (default ``fontsize + 1``).
    """
    sheet = SheetTransform(tuple(outline.total_bounds), rotate_deg, squash).fit(outline)
    small = SheetTransform(tuple(outline.total_bounds), rotate_deg, panel_squash).fit(outline)
    borders = outline.boundary if borders is None else borders
    sheet_h = sheet.geoms(outline).total_bounds[3]
    gap = sheet_h * (1 - overlap)
    top_y = (len(layers) - 1) * gap + sheet_h
    label_x = 1.03  # right of the sheets
    feed_i = next((i for i, layer in enumerate(layers) if layer.feed), min(1, len(layers) - 1))
    line = dict(color="#8c8c8c", lw=0.7)
    arrow = dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", lw=0.8, shrinkA=0, shrinkB=0)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for i, layer in enumerate(layers):
        z, dy = 10 * (i + 1), i * gap
        _draw_sheet_base(ax, sheet, outline, z, dy, shadow)
        g = gpd.GeoSeries(sheet.geoms(layer.geoms, dy=dy).values, crs=None)
        if layer.kind == "grid":
            g.plot(
                ax=ax,
                facecolor="none",
                edgecolor=layer.color,
                linewidth=layer.linewidth,
                zorder=z + 1,
            )
        elif layer.kind == "lines":
            g.plot(ax=ax, color=layer.color, linewidth=layer.linewidth, zorder=z + 1)
        else:
            vals = np.asarray(layer.values, dtype=float)
            keep = layer.geoms.notna().to_numpy() & ~layer.geoms.is_empty.to_numpy()
            norm = layer.norm or mpl.colors.Normalize(np.nanmin(vals), np.nanmax(vals))
            gpd.GeoDataFrame({"v": vals[keep]}, geometry=g.values).plot(
                ax=ax,
                column="v",
                cmap=layer.cmap,
                norm=norm,
                edgecolor=layer.edgecolor,
                linewidth=layer.linewidth if layer.edgecolor != "none" else 0,
                zorder=z + 1,
            )
        sheet.geoms(borders, dy=dy).plot(ax=ax, color="#333333", linewidth=0.5, zorder=z + 2)

        # Label to the right of the sheet; value layers get a colour bar under it.
        y_lab = dy + 0.55 * sheet_h
        ax.annotate(
            layer.label,
            (label_x, y_lab),
            ha="left",
            va="bottom" if layer.kind == "value" else "center",
            fontsize=fontsize + 2,
            zorder=200,
        )
        if layer.kind == "value":
            cax = ax.inset_axes([label_x, y_lab - 0.045, 0.27, 0.018], transform=ax.transData)
            cb = fig.colorbar(
                mpl.cm.ScalarMappable(norm=norm, cmap=layer.cmap), cax=cax, orientation="horizontal"
            )
            if layer.ticks is not None:
                cb.set_ticks(list(layer.ticks))
                shown = (
                    set(layer.tick_labels) if layer.tick_labels is not None else set(layer.ticks)
                )
                cb.set_ticklabels([f"{t:g}" if t in shown else "" for t in layer.ticks])
            cb.ax.tick_params(labelsize=fontsize, length=2.5, width=0.5, pad=1)
            cb.outline.set_linewidth(0.4)
            if layer.unit:
                cb.set_label(layer.unit, fontsize=fontsize, labelpad=2, loc="left")
                cb.ax.xaxis.label.set_horizontalalignment(
                    "left"
                )  # long units extend right, away from the sheet

    # Left column of exclusion maps, with a bracket into the feed sheet.
    x_min = -0.02
    if exclusions:
        n = len(exclusions)
        legend_h, label_h = 0.07, 0.075
        step = (top_y - legend_h) / n
        unit = small.geoms(outline).total_bounds  # height and width at scale 1
        scale = min(0.42, (step - label_h) / unit[3])
        pw = scale * unit[2]
        px = -0.16 - pw  # column right edge leaves room for the bracket label
        x_min = px - 0.02
        rights, mids = [], []
        pfs = fontsize + 1 if panel_fontsize is None else panel_fontsize
        for j, panel in enumerate(exclusions):
            py = top_y - (j + 1) * step + 0.005
            tf = dict(scale=scale, dx=px, dy=py)
            small.geoms(outline, **tf).plot(ax=ax, color="white", edgecolor="none", zorder=150)
            if panel.raster is not None:
                rgba = np.zeros(panel.raster.shape + (4,))
                rgba[panel.raster == 1] = mpl.colors.to_rgba(excluded_color)
                ax.imshow(
                    rgba,
                    extent=panel.extent,
                    origin="upper",
                    interpolation="nearest",
                    transform=small.mpl(**tf) + ax.transData,
                    zorder=151,
                )
            if panel.geoms is not None:
                small.geoms(panel.geoms, **tf).plot(
                    ax=ax, color=excluded_color, edgecolor=excluded_color, linewidth=0.4, zorder=151
                )
            small.geoms(borders, **tf).plot(ax=ax, color="#333333", linewidth=0.35, zorder=152)
            b = small.geoms(outline, **tf).total_bounds
            ax.annotate(
                panel.label,
                (px, b[3] + 0.008),
                ha="left",
                va="bottom",
                fontsize=pfs,
                linespacing=1.0,
                zorder=200,
            )
            rights.append(b[2])
            mids.append((b[1] + b[3]) / 2)
        # Bracket: a tick from each panel, one spine, an arrow into the feed sheet's left corner.
        xb = max(rights) + 0.025
        target = sheet.geoms(outline, dy=feed_i * gap)
        tx = target.total_bounds[0]
        corner = [c for g in target for c in getattr(g, "geoms", [g]) for c in c.exterior.coords]
        ty = min(corner, key=lambda c: c[0])[1]
        for r, m in zip(rights, mids, strict=True):
            ax.plot([r + 0.008, xb], [m, m], zorder=199, **line)
        ax.plot([xb, xb], [max(mids), min(min(mids), ty)], zorder=199, **line)
        ax.plot([xb, xb], [ty, max(min(mids), ty)], zorder=199, **line)
        ax.annotate(
            "", (tx - 0.008, ty), (xb, ty), zorder=199, arrowprops=dict(color="#8c8c8c", **arrow)
        )
        ax.annotate(
            exclusions_label,
            (xb + 0.014, (max(mids) + min(mids)) / 2),
            rotation=90,
            ha="left",
            va="center",
            fontsize=pfs + 2,
            zorder=200,
        )
        ly = top_y - n * step - 0.02
        ax.add_patch(
            mpl.patches.Rectangle((px, ly - 0.009), 0.018, 0.018, color=excluded_color, zorder=200)
        )
        ax.annotate(
            excluded_label,
            (px + 0.03, ly),
            ha="left",
            va="center",
            fontsize=pfs,
            zorder=200,
        )

    if north_arrow:
        d = sheet.direction(0, 1) * 0.11
        x0, y0 = 0.80, -0.02
        ax.annotate(
            "",
            (x0 + d[0], y0 + d[1]),
            (x0, y0),
            zorder=200,
            arrowprops=dict(color="#333333", **arrow),
        )
        ax.annotate(
            "N",
            (x0 + d[0], y0 + d[1]),
            xytext=(3, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=fontsize + 2,
            zorder=200,
        )

    # Explicit limits: imshow would otherwise rescale the axes to raster coordinates.
    ax.set_xlim(x_min, label_x + 0.36)
    ax.set_ylim(-0.05, top_y + 0.01)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        lines = [(title, dict(fontsize=fontsize + 5, fontweight="bold"))]
        if subtitle:
            lines.append((subtitle, dict(fontsize=fontsize + 2)))
        if note:
            lines.append((note, dict(fontsize=fontsize, color="0.45")))
        offset = 14.0
        for text, style in reversed(lines):
            ax.annotate(
                text,
                (x_min, top_y + 0.01),
                xytext=(0, offset),
                textcoords="offset points",
                ha="left",
                va="bottom",
                annotation_clip=False,
                **style,
            )
            offset += style["fontsize"] + 4
    return fig, ax

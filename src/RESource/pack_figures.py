"""Key figures for a RESource results pack, written to ``<run>/figures/`` at export.

Four PNG figures, in the study figure style (WB6 conventions):

1. ``cluster_map.png``: exported clusters coloured by screening LCOE in fixed USD/MWh bins
   (the five dash colours), every cluster labelled, substations as grey dots.
2. ``supply_curve.png``: cumulative capacity against annualised capital cost and screening LCOE.
3. ``cost_components.png``: annualised cost per cluster split into technology, grid and fixed O&M.
4. ``cf_profiles.png``: capacity-weighted monthly and mean diurnal capacity factor.

Inputs are the pack's own files (cluster CSVs and time series) and the run store (cluster
geometries, region boundary, substations). A figure that lacks its inputs is skipped, never faked.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LCOE_BINS = [50, 70, 85, 100, 115, 130]  # USD/MWh; fixed bins shared with the WB6 study figures
RANK_COLORS = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]  # dash colours, dark = cheap
TECH_COLORS = {"wind": "#0072B2", "solar": "#E69F00"}  # Okabe-Ito
LIGHT = {"color": "0.45", "fontweight": "light"}
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]
TECHS = ("wind", "solar")


def _title(fig, title: str, subtitle: str, weather_year, y: float = 1.0) -> None:
    """Three-line title block above the figure: bold title, subtitle, light weather-year line."""
    from matplotlib.transforms import offset_copy

    for dy, text, kw in (
        (0, title, {"fontsize": 13, "fontweight": "bold"}),
        (-18, subtitle, {"fontsize": 10}),
        (-33, f"ERA5 weather year {weather_year}", {"fontsize": 9, **LIGHT}),
    ):
        tr = offset_copy(fig.transFigure, fig=fig, x=0, y=dy + 48, units="points")
        fig.text(0.5, y, text, ha="center", va="top", transform=tr, **kw)


def _note(fig, text: str, y: float = 0.01) -> None:
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=8, wrap=True, **LIGHT)


def _load_pack(clusters_dir: Path, region_name: str, weather_year) -> dict[str, dict]:
    out = {}
    for t in TECHS:
        stem = clusters_dir / f"resource_options_{t}_{region_name}_{weather_year}"
        csv, ts = Path(f"{stem}.csv"), Path(f"{stem}_timeseries.csv")
        if csv.is_file():
            c = pd.read_csv(csv, index_col=0)
            out[t] = {
                "clusters": c,
                "ts": pd.read_csv(ts, index_col=0, parse_dates=True) if ts.is_file() else None,
            }
    return out


def cluster_map(pack, store, out: Path, region_name: str, weather_year, crs_m: str) -> Path | None:
    import geopandas as gpd

    try:
        boundary = store.from_store("boundary").to_crs(crs_m)
        subs = store.from_store("substations").to_crs(crs_m)
    except Exception:  # noqa: BLE001 - store may lack layers; skip the figure
        return None
    techs = [t for t in TECHS if t in pack]
    geoms = {}
    for t in techs:
        try:
            g = store.from_store(f"clusters/{t}")
        except Exception:  # noqa: BLE001
            continue
        # the store is indexed by cluster_id, the same IDs as the exported CSV
        g = g.rename_axis("cluster_id").reset_index()
        c = pack[t]["clusters"].rename_axis(None)
        g = g[g["cluster_id"].isin(c.index)][["cluster_id", "geometry"]]
        g = g.merge(c[["lcoe", "potential_capacity"]], left_on="cluster_id", right_index=True)
        geoms[t] = gpd.GeoDataFrame(g, crs=store.from_store(f"clusters/{t}").crs).to_crs(crs_m)
    if not geoms:
        return None

    cmap = mpl.colors.ListedColormap(RANK_COLORS)
    norm = mpl.colors.BoundaryNorm(LCOE_BINS, cmap.N)
    outline = boundary.dissolve()
    fig, axes = plt.subplots(1, len(geoms), figsize=(7.0 * len(geoms), 6.6))
    axes = np.atleast_1d(axes)
    for ax, (t, g) in zip(axes, geoms.items(), strict=True):
        boundary.plot(ax=ax, color="0.93", edgecolor="white", linewidth=0.6)
        outline.boundary.plot(ax=ax, color="white", linewidth=2.6)
        outline.boundary.plot(ax=ax, color="0.2", linewidth=0.8)
        subs.plot(ax=ax, color="0.55", markersize=4, zorder=3)
        g.plot(
            ax=ax, column="lcoe", cmap=cmap, norm=norm, edgecolor="0.15", linewidth=0.3, zorder=4
        )
        # numbered labels on the map (cheapest first); names, capacity and LCOE in a key
        g = g.sort_values("lcoe").reset_index(drop=True)
        for i, r in g.iterrows():
            p = r.geometry.representative_point()
            ax.annotate(
                str(i + 1), (p.x, p.y), fontsize=7.5, fontweight="bold", ha="center",
                va="center", zorder=5, path_effects=HALO,
            )  # fmt: skip
        rows = [f"{'No.':>3}  {'Cluster':<26}{'MW':>7}  LCOE"]
        rows += [
            f"{i + 1:>3}  {r['cluster_id'][:25]:<26}{r['potential_capacity']:>7,.0f}  {r['lcoe']:>4.0f}"
            for i, r in g.iterrows()
        ]
        ax.text(
            1.0, 1.0, "\n".join(rows), transform=ax.transAxes, ha="right", va="top",
            fontsize=6.2, family="monospace", linespacing=1.25, zorder=6,
            bbox={"facecolor": "white", "edgecolor": "0.85", "alpha": 0.92, "pad": 3},
        )  # fmt: skip
        ax.set_title(
            f"{t.capitalize()}: {len(g)} clusters, {g['potential_capacity'].sum() / 1e3:.1f} GW",
            fontsize=11,
        )
        ax.set_axis_off()
        ax.set_aspect("equal")
    fig.subplots_adjust(top=0.93, bottom=0.14, left=0.01, right=0.99, wspace=0.03)
    cax = fig.add_axes([0.32, 0.10, 0.36, 0.02])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
    )
    cb.set_label("Screening LCOE (USD/MWh)", fontsize=9)
    _title(
        fig,
        f"Candidate wind and solar clusters, {region_name}",
        "Coloured by screening LCOE",
        weather_year,
    )
    _note(
        fig,
        "Numbers: clusters, cheapest first (key: capacity in MW, screening LCOE in USD/MWh). "
        "Grey dots: eligible substations. Screening LCOE is the median cell of each cluster and is "
        "for ranking only; models should use capital_cost_annualised.",
    )
    path = out / "cluster_map.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def supply_curve(pack, out: Path, region_name: str, weather_year) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for t in [t for t in TECHS if t in pack]:
        c = pack[t]["clusters"]
        for ax, col in zip(axes, ("capital_cost_annualised", "lcoe"), strict=True):
            if col not in c:
                continue
            s = c.sort_values(col)
            x = np.r_[0, s["potential_capacity"].cumsum().to_numpy() / 1e3]
            ax.step(
                x,
                np.r_[s[col].iloc[0], s[col].to_numpy()],
                where="pre",
                color=TECH_COLORS[t],
                lw=2,
                label=t.capitalize(),
            )
    axes[0].set_ylabel("Annualised capital cost (million/MW/yr)")
    axes[1].set_ylabel("Screening LCOE (USD/MWh)")
    for ax in axes:
        ax.set_xlabel("Cumulative capacity (GW)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    _title(
        fig, f"Supply curves, {region_name}", "Clusters sorted from cheapest", weather_year, y=1.0
    )
    _note(
        fig,
        "Annualised capital cost = (technology + grid capex) × CRF + fixed O&M; currency per cost metadata.",
        y=-0.04,
    )
    path = out / "supply_curve.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def cost_components(pack, out: Path, region_name: str, weather_year) -> Path | None:
    techs = [t for t in TECHS if t in pack and {"crf", "grid_capex"} <= set(pack[t]["clusters"])]
    if not techs:
        return None
    fig, axes = plt.subplots(len(techs), 1, figsize=(11, 3.4 * len(techs)), squeeze=False)
    for ax, t in zip(axes[:, 0], techs, strict=True):
        c = pack[t]["clusters"].sort_values("capital_cost_annualised")
        parts = {
            "Technology capex × CRF": c["capex"] * c["crf"],
            "Grid connection × CRF": c["grid_capex"] * c["crf"],
            "Fixed O&M": c["fom"],
        }
        bottom = np.zeros(len(c))
        for (lab, v), col in zip(parts.items(), ("#56B4E9", "#D55E00", "0.7"), strict=True):
            ax.bar(range(len(c)), v, bottom=bottom, color=col, label=lab, width=0.8)
            bottom += v.to_numpy()
        ax.set_xticks(range(len(c)), c.index, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("million/MW/yr")
        ax.set_title(t.capitalize(), fontsize=11, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8)
    _title(
        fig,
        f"Annualised cost per cluster, {region_name}",
        "Technology, grid connection and fixed O&M",
        weather_year,
        y=1.0,
    )
    fig.tight_layout()
    path = out / "cost_components.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def cf_profiles(pack, out: Path, region_name: str, weather_year) -> Path | None:
    techs = [t for t in TECHS if t in pack and pack[t]["ts"] is not None]
    if not techs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for t in techs:
        c, ts = pack[t]["clusters"], pack[t]["ts"]
        cols = [x for x in ts.columns if x in c.index]
        w = c.loc[cols, "potential_capacity"]
        agg = ts[cols].mul(w, axis=1).sum(axis=1) / w.sum()
        monthly = agg.groupby(agg.index.month).mean()
        axes[0].plot(
            monthly.index,
            monthly.to_numpy(),
            marker="o",
            color=TECH_COLORS[t],
            label=t.capitalize(),
        )
        hourly = agg.groupby(agg.index.hour).mean()
        axes[1].plot(hourly.index, hourly.to_numpy(), color=TECH_COLORS[t], lw=2)
    axes[0].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[0].set_xlabel("Month")
    axes[1].set_xlabel("Hour of day (local, fixed offset)")
    for ax in axes:
        ax.set_ylabel("Capacity factor (–)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    _title(
        fig,
        f"Capacity factor profiles, {region_name}",
        "Capacity-weighted over exported clusters",
        weather_year,
        y=1.0,
    )
    path = out / "cf_profiles.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def write_pack_figures(
    run_dir: Path,
    region_name: str,
    weather_year,
    store=None,
    crs_m: str = "EPSG:3857",
) -> list[Path]:
    """Write the key figures into ``run_dir/figures`` and return their paths."""
    run_dir = Path(run_dir)
    pack = _load_pack(run_dir / "clusters", region_name, weather_year)
    if not pack:
        return []
    from RESource import plot_style

    plot_style.use(
        font="Arial", palette="colorblind"
    )  # study figure theme (falls back to Liberation Sans)
    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    paths = [
        supply_curve(pack, out, region_name, weather_year),
        cost_components(pack, out, region_name, weather_year),
        cf_profiles(pack, out, region_name, weather_year),
    ]
    if store is not None:
        paths.append(cluster_map(pack, store, out, region_name, weather_year, crs_m))
    return [p for p in paths if p is not None]

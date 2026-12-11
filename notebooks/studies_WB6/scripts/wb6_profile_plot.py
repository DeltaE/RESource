"""Figure: hourly CF of each cluster against its member cells, one row per WB6 country.

Solar: the single solar cluster, one July week. Wind: cluster 1 (lowest LCOE), one
January week. Grey = member ERA5 cells; colour = capacity-weighted cluster profile.

Usage: uv run python notebooks/studies_WB6/scripts/wb6_profile_plot.py [--year 2025]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from wb6_capacity_note import COUNTRIES, ROOT, build, load  # noqa: E402

from RESource import plot_style as ps  # noqa: E402

WEEKS = {"solar": ("07-01", "07-08"), "wind": ("01-13", "01-20")}  # start inclusive, end exclusive
COLOR = {"solar": "#E69F00", "wind": "#0072B2"}  # Okabe-Ito orange / blue


SATURATION_CF = (
    0.999  # cell-hour counts as saturated (power curve at rated output) at or above this CF
)
CUTOUT_FROM, CUTOUT_TO = (
    0.9,
    0.01,
)  # a cut-out step: CF >= CUTOUT_FROM one hour, <= CUTOUT_TO the next
STORM_DAY = "01-13"  # the January storm shown in the wind panels


def one_piece_per_cell(members: list[str]) -> list[str]:
    """Keep one cell piece per ERA5 cell. Piece ids end in '_<x>_<y>'; pieces of one cell share a profile."""
    seen: dict[tuple[str, str], str] = {}
    for m in members:
        seen.setdefault(tuple(m.rsplit("_", 2)[1:]), m)
    return list(seen.values())


def profile_stats(code: str, year: int, ts: dict, steps: dict) -> list[dict]:
    """Saturation share and cut-out steps per wind cluster, over the member cells' hourly CF.

    Counted over unique ERA5 cells (one piece per cell), so no cell is counted twice.
    saturation_share: fraction of all member cell-hours in the year with CF >= SATURATION_CF.
    cutout_steps_storm: number of (cell, hour) pairs on STORM_DAY where CF falls from
    >= CUTOUT_FROM to <= CUTOUT_TO between consecutive hours (turbine cut-out).
    cutout_steps_year: the same count over the whole year.
    """
    rows = []
    cf = ts["wind"]
    for cid, members in sorted(steps["members"].items()):
        if "_wind_" not in cid:
            continue
        m = cf[one_piece_per_cell(members)]
        drop = (m.shift(1) >= CUTOUT_FROM) & (m <= CUTOUT_TO)
        storm = m.index.strftime("%m-%d") == f"{STORM_DAY}"
        rows.append(
            {
                "cluster": cid,
                "n_cells": m.shape[1],
                "saturation_share": float((m >= SATURATION_CF).to_numpy().mean()),
                "cutout_steps_storm": int(drop.loc[storm].to_numpy().sum()),
                "cutout_steps_year": int(drop.to_numpy().sum()),
                "storm_day": f"{year}-{STORM_DAY}",
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument(
        "--out",
        default=str(
            ROOT
            / "notebooks/studies_WB6/manuscripts/2026-12-11_v3_internal/figures/WB6_capacity_and_profiles_2025_Figure5_Cluster_profiles.png"
        ),
    )
    ap.add_argument(
        "--stats",
        default=None,
        help="CSV of saturation share and cut-out steps per wind cluster "
        "(default: <out stem without _Figure5...>_Profile_stats.csv in the sibling stats/ folder)",
    )
    args = ap.parse_args()
    year = args.year
    ps.use(font="Arial", palette="colorblind")
    stats: list[dict] = []

    fig, axes = plt.subplots(len(COUNTRIES), 2, figsize=(7.2, 9.2), sharey=True)
    for r, (code, name) in enumerate(COUNTRIES.items()):
        _, prof, steps = build(code, year)
        _, ts = load(code, year)
        stats += profile_stats(code, year, ts, steps)
        for c, tech in enumerate(("solar", "wind")):
            ax = axes[r, c]
            cid = f"{code}_{tech}_1"
            a, b = (pd.Timestamp(f"{year}-{d}") for d in WEEKS[tech])
            idx = ts[tech].index
            # one line per unique ERA5 cell
            cells = ts[tech].loc[(idx >= a) & (idx < b), one_piece_per_cell(steps["members"][cid])]
            n_era5 = cells.shape[1]
            ax.plot(cells.index, cells.values, color="0.75", lw=0.4, alpha=0.6)
            ax.plot(cells.index, prof.loc[cells.index, cid], color=COLOR[tech], lw=1.4)
            ax.set_title(f"{name} ({n_era5} ERA5 cells)", loc="left", fontsize=7.5, pad=3)
            ax.set_ylim(0, 1.05)
            ax.xaxis.set_major_locator(mdates.DayLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            if r < len(COUNTRIES) - 1:
                ax.tick_params(labelbottom=False)
            if c == 0:
                ax.set_ylabel("CF (–)", fontsize=8)
    for c, t in enumerate(
        (
            f"Solar, lowest-cost cluster, 1–7 July {year}",
            f"Wind, lowest-cost cluster, 13–19 January {year}",
        )
    ):
        fig.text(0.29 + 0.48 * c, 0.995, t, ha="center", va="top", fontsize=9, weight="bold")
    # Title, regular subtitle and light weather-year line, as in figures 1-4
    fig.text(
        0.53,
        1.055,
        "Hourly capacity factor of cluster profiles and member ERA5 cells",
        ha="center",
        va="bottom",
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.53,
        1.03,
        "Western Balkans (WB6); cluster profile = capacity-weighted mean of member cells; time in UTC+2",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )
    fig.text(
        0.53,
        1.008,
        f"ERA5 weather year {year}",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="0.45",
    )
    handles = [
        plt.Line2D([], [], color="0.75", lw=1, label="Member ERA5 cells"),
        plt.Line2D([], [], color=COLOR["solar"], lw=1.6, label="Solar cluster"),
        plt.Line2D([], [], color=COLOR["wind"], lw=1.6, label="Wind cluster"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.975))
    out = Path(args.out)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(out)
    stats_path = (
        Path(args.stats)
        if args.stats
        else (out.parent.parent / "stats" if out.parent.name == "figures" else out.parent)
        / (out.name.split("_Figure5")[0] + "_Profile_stats.csv")
    )
    pd.DataFrame(stats).to_csv(stats_path, index=False, float_format="%.4f")
    print(stats_path)


if __name__ == "__main__":
    main()

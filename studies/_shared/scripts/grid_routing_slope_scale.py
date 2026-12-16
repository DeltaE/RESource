"""Slope-scale sensitivity for grid routing: slope at 100, 250 and 500 m (BC and WB6).

Run from the repository root: ``uv run python studies/_shared/scripts/grid_routing_slope_scale.py``.
Writes notebooks/studies_Canada/outputs/grid_routing/slope_scale/ and
notebooks/studies_WB6/outputs/grid_routing/slope_scale/ (git-ignored). Stores are read only.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from RESource import grid_routing as gr

ROOT = Path.cwd()
SCALES = (100.0, 250.0, 500.0)
rows = []


def summarise(region, case, scale, t, surf_mult):
    # surf_mult holds only valid pixels (1-D), see mult_map
    d = dict(
        region=region,
        case=case,
        slope_m=scale,
        slope_mult_median=float(np.nanmedian(surf_mult)),
        mountain_share_pct=float(100 * np.nanmean(surf_mult > 1.6)),
        friction_median=t.friction_factor.median(),
        detour_median=t.detour_factor.median(),
    )
    for tech in ("wind", "solar"):
        d[f"dlcoe_{tech}_median"] = t[f"lcoe_delta_{tech}"].median()
        d[f"dlcoe_{tech}_p90"] = t[f"lcoe_delta_{tech}"].quantile(0.9)
        d[f"routed_minus_store_{tech}_median"] = (
            t[f"lcoe_routed_{tech}"] - t[f"lcoe_store_{tech}"]
        ).median()
    return d


def mult_map(lc, cfg):
    s = gr.build_friction(lc, replace(cfg, dem_path=None))
    m = gr.slope_multiplier(Path(cfg.dem_path), s.transform, s.crs, s.shape, cfg)
    return m[np.isfinite(s.friction)]  # valid pixels only


tables = {}
# BC
STORE = (
    ROOT / "results/Canada/BC/BASELINE_2024_20261215/resources_Canada_BC_BASELINE_2024_20261215.h5"
)
LC = (
    ROOT
    / "data/downloaded_data/custom_land_layers/LandCover/landcover-2020-classification_clipped_BC.tif"
)
DEM = ROOT / "data/downloaded_data/DEM/COP90/BC/cop_dem_90.vrt"
LINES = gr.load_osm_lines(ROOT / "data/downloaded_data/OSM/BC_power.geojson")
OUT = ROOT / "notebooks/studies_Canada/outputs/grid_routing/slope_scale"
base = gr.RoutingConfig(
    resolution_m=1000, clc_friction=dict(gr.DEFAULT_CAN_LC_FRICTION), dem_path=str(DEM)
)
for sc in SCALES:
    cfg = replace(base, slope_resolution_m=sc)
    mm = mult_map(LC, cfg)
    for case, extra, tap in (
        ("substations", None, 0.0),
        ("lines_tap6.18", LINES, gr.BV_TAP_COST_230KV_MUSD),
    ):
        c2 = replace(cfg, tap_cost_musd=tap)
        p = gr.run(STORE, LC, OUT / f"{case}_{sc:g}m", c2, extra_lines=extra)
        t = pd.read_csv(p["table"], index_col=0)
        tables[("BC", case, sc)] = t
        rows.append(summarise("BC", case, sc, t, mm))
        print(rows[-1], flush=True)
# WB6
WOUT = ROOT / "notebooks/studies_WB6/outputs/grid_routing/slope_scale"
RUN = "VRElow_2025_20261210"
WDEM = ROOT / "data/downloaded_data/DEM/COP90/WB6/cop_dem_90.vrt"
for c in ("AL", "BA", "ME", "MK", "RS", "XK"):
    store = next((ROOT / "results").glob(f"**/{c}/{RUN}/*.h5"))
    clc = ROOT / f"data/downloaded_data/CORINE/U2018_CLC2018_V2020_20u1_clipped_{c}.tif"
    for sc in SCALES:
        cfg = gr.RoutingConfig(dem_path=str(WDEM), slope_resolution_m=sc)
        mm = mult_map(clc, cfg)
        p = gr.run(store, clc, WOUT / f"{c}_{sc:g}m", cfg)
        t = pd.read_csv(p["table"], index_col=0)
        tables[(c, "lines+substations", sc)] = t
        rows.append(summarise(c, "lines+substations", sc, t, mm))
        print(rows[-1], flush=True)

res = pd.DataFrame(rows)
# ranking stability against the 100 m run
sp = []
for (reg, case, sc), t in tables.items():
    b = tables[(reg, case, 100.0)]
    for tech in ("wind", "solar"):
        d = pd.concat([b[f"lcoe_routed_{tech}"], t[f"lcoe_routed_{tech}"]], axis=1).dropna()
        k = len(d) // 5
        kept = (
            100
            * len(set(d.iloc[:, 0].nsmallest(k).index) & set(d.iloc[:, 1].nsmallest(k).index))
            / max(k, 1)
        )
        sp.append(
            dict(
                region=reg,
                case=case,
                slope_m=sc,
                tech=tech,
                spearman_vs_100m=spearmanr(d.iloc[:, 0], d.iloc[:, 1]).statistic,
                cheapest20_kept_vs_100m_pct=kept,
            )
        )
res = res.merge(
    pd.DataFrame(sp)
    .pivot_table(index=["region", "case", "slope_m"], columns="tech")
    .reset_index()
    .pipe(
        lambda x: x.set_axis(
            ["region", "case", "slope_m"] + [f"{a}_{b}" for a, b in x.columns[3:]], axis=1
        )
    ),
    on=["region", "case", "slope_m"],
)
for out, regs in ((OUT, ["BC"]), (WOUT, ["AL", "BA", "ME", "MK", "RS", "XK"])):
    res[res.region.isin(regs)].round(3).to_csv(out / "slope_scale_summary.csv", index=False)
print(res.round(2).to_string())

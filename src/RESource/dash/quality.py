"""Result-quality deep dive for one store: the checks behind the dash's Quality tab.

Every check reads the store as it is and reports what it found; nothing is corrected.
Each check has a status:

* ``fail``: physically impossible values (a capacity factor above 1, a negative
  capacity, area or distance);
* ``warn``: values that are possible but need a look (robust outliers, a relation with
  the unexpected sign, plants built in cells the model excludes, unrouted cells);
* ``ok`` / ``info``: passed, or descriptive only.

Thresholds are review conventions, not physics, and are shown with each check:
``OUTLIER_Z`` (robust z-score from the median absolute deviation).

Depends on store_reader (same namespace when inlined into the dash). Pure numpy,
pandas, h5py and shapely so it runs in Pyodide.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

try:  # native import; inside the dash the modules share one namespace
    from store_reader import open_store, read_fixed_frame
except ImportError:  # pragma: no cover
    from .store_reader import open_store, read_fixed_frame

TECHS = ("solar", "wind")
LCOE_SENTINEL = 999_000.0
OUTLIER_Z = 5.0  # review convention: |x - median| / (1.4826 * MAD) above this is listed
MAX_LIST = 25

# column -> (label, unit, physical lower bound, physical upper bound); None = no bound
BOUNDS = {
    "{t}_CF_mean": ("Mean capacity factor", "-", 0.0, 1.0),
    "potential_capacity_{t}": ("Potential capacity", "MW", 0.0, None),
    "Developable_area_{t}": ("Developable area", "km²", 0.0, None),
    "LandAvailability_ERA5_{t}": ("Land availability share", "-", 0.0, 1.0),
    "lcoe_{t}": ("Screening LCOE", "USD/MWh", 0.0, None),
    "lcoe_actualCap_{t}": ("LCOE at cell capacity", "USD/MWh", 0.0, None),
    "capex_{t}": ("Capex", "as stored", 0.0, None),
    "nearest_station_distance_km": ("Straight distance to grid", "km", 0.0, None),
}
WIND_EXTRA = {
    "windspeed_ERA5": ("Wind speed ERA5", "m/s", 0.0, None),
    "windspeed_gwa": ("Wind speed GWA", "m/s", 0.0, None),
}


def _num(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def _r(v, sig=4):
    if v is None or not np.isfinite(v):
        return None
    return float(f"{v:.{sig}g}")


def _stats(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    q = np.percentile(x, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return dict(
        zip(("min", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "max"), map(_r, q), strict=True)
    )


def _hist(x, bins=30):
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.min() == x.max():
        return None
    lo, hi = np.percentile(x, [0.5, 99.5])
    if lo == hi:
        lo, hi = x.min(), x.max()
    if not hi - lo > 1e-9 * max(abs(hi), abs(lo), 1.0):  # (near-)constant column
        return None
    counts, edges = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    return {"edges": [_r(e) for e in edges], "counts": counts.tolist()}


def robust_z(x):
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(x)
    return (x - med) / mad


def _check(cid, title, status, detail, rows=None, cols=None):
    return {
        "id": cid,
        "title": title,
        "status": status,
        "detail": detail,
        "rows": rows or [],
        "cols": cols or [],
    }


def column_checks(cells, tech):
    """Physical bounds, missingness, distribution and outliers for each known column."""
    checks, dists = [], []
    spec = dict(BOUNDS)
    if tech == "wind":
        spec.update(WIND_EXTRA)
    eligible = _num(cells.get(f"potential_capacity_{tech}", pd.Series(0, index=cells.index))) > 0
    for pattern, (label, unit, lo, hi) in spec.items():
        col = pattern.format(t=tech)
        if col not in cells:
            continue
        x = _num(cells[col])
        if col.startswith("lcoe"):
            x = x.where(x < LCOE_SENTINEL)
        xe = x[eligible] if eligible.any() else x
        bad = pd.Series(False, index=x.index)
        if lo is not None:
            bad |= x < lo
        if hi is not None:
            bad |= x > hi
        n_bad = int(bad.sum())
        n_nan = int(xe.isna().sum())
        bound = f"[{'' if lo is None else lo}, {'' if hi is None else hi}]"
        if n_bad:
            rows = [[str(i), _r(v)] for i, v in x[bad].head(MAX_LIST).items()]
            checks.append(
                _check(
                    f"bounds:{col}",
                    f"{label} outside {bound}",
                    "fail",
                    f"{n_bad} cells hold values that cannot occur.",
                    rows,
                    ["cell", col],
                )
            )
        z = robust_z(xe.to_numpy())
        out = xe[np.abs(z) > OUTLIER_Z]
        if len(out):
            order = np.argsort(-np.abs(z[np.abs(z) > OUTLIER_Z]))
            rows = [
                [str(out.index[k]), _r(out.iloc[k]), _r(float(z[np.abs(z) > OUTLIER_Z][k]), 3)]
                for k in order[:MAX_LIST]
            ]
            checks.append(
                _check(
                    f"outliers:{col}",
                    f"{label}: {len(out)} robust outliers (|z| > {OUTLIER_Z:g})",
                    "warn",
                    "Possible but unusual among eligible cells. Inspect them on the map.",
                    rows,
                    ["cell", col, "robust z"],
                )
            )
        if n_nan:
            checks.append(
                _check(
                    f"missing:{col}",
                    f"{label}: {n_nan} eligible cells empty",
                    "warn",
                    "An eligible cell without this value drops out of rankings.",
                )
            )
        dists.append(
            {
                "col": col,
                "label": label,
                "unit": unit,
                "n": int(xe.notna().sum()),
                "stats": _stats(xe.to_numpy()),
                "hist": _hist(xe.to_numpy()),
            }
        )
    return checks, dists


def relation_checks(cells, tech):
    """Relations whose sign is known: more resource, lower cost; ERA5 and GWA agree."""
    checks = []
    elig = _num(cells.get(f"potential_capacity_{tech}", pd.Series(0, index=cells.index))) > 0
    c = cells[elig]

    def rho(a, b):
        if a not in c or b not in c:
            return None
        d = pd.DataFrame({"a": _num(c[a]), "b": _num(c[b])}).replace([np.inf, -np.inf], np.nan)
        d = d[d["b"] < LCOE_SENTINEL].dropna() if b.startswith("lcoe") else d.dropna()
        return (float(d["a"].rank().corr(d["b"].rank())), len(d)) if len(d) > 5 else None

    pairs = [(f"{tech}_CF_mean", f"lcoe_{tech}", -1, "Capacity factor vs LCOE")]
    if tech == "wind":
        pairs += [
            ("windspeed_ERA5", f"{tech}_CF_mean", 1, "ERA5 wind speed vs capacity factor"),
            ("windspeed_ERA5", "windspeed_gwa", 1, "ERA5 vs GWA wind speed"),
        ]
    for a, b, sign, title in pairs:
        r = rho(a, b)
        if r is None:
            continue
        v, n = r
        ok = np.sign(v) == sign and abs(v) >= 0.3
        checks.append(
            _check(
                f"rel:{a}:{b}",
                f"{title}: Spearman ρ = {v:.2f} (n = {n})",
                "ok" if ok else "warn",
                f"Expected {'negative' if sign < 0 else 'positive'} and clear (|ρ| ≥ 0.3, a review convention).",
            )
        )
    if tech == "wind" and {"windspeed_ERA5", "windspeed_gwa"} <= set(c):
        ratio = (_num(c["windspeed_gwa"]) / _num(c["windspeed_ERA5"])).replace(
            [np.inf, -np.inf], np.nan
        )
        s = _stats(ratio.to_numpy())
        if s:
            checks.append(
                _check(
                    "ratio:gwa_era5",
                    f"GWA / ERA5 wind speed ratio: median {s['p50']}, p5–p95 {s['p5']}–{s['p95']}",
                    "info",
                    "The spread shows how much the bias correction moves each cell.",
                )
            )
    cap, area = f"potential_capacity_{tech}", f"Developable_area_{tech}"
    if {cap, area} <= set(c):
        dens = (_num(c[cap]) / _num(c[area])).replace([np.inf, -np.inf], np.nan).dropna()
        if len(dens):
            s = _stats(dens.to_numpy())
            spread = (s["p95"] or 0) / s["p5"] if s["p5"] else None
            checks.append(
                _check(
                    "density",
                    f"Implied capacity density: median {s['p50']} MW/km² (p5 {s['p5']}, p95 {s['p95']})",
                    "info" if spread is None or spread < 1.5 else "warn",
                    "A single configured density should give one value; spread comes from haircuts or capacity adjustments.",
                )
            )
    return checks


def plant_checks(f, cells, tech):
    """Built plants of this technology that sit in cells the model excludes."""
    if "existing_plants" not in f or "geometry" not in cells:
        return []
    from shapely import STRtree, points
    from shapely import wkt as swkt

    p = read_fixed_frame(f, "existing_plants")
    cols = {c.lower(): c for c in map(str, p.columns)}
    tcol = cols.get("technology") or cols.get("tech")
    lat, lon = cols.get("latitude") or cols.get("lat"), cols.get("longitude") or cols.get("lon")
    if not (tcol and lat and lon):
        return []
    p = p[p[tcol].astype(str).str.lower().str.contains(tech)]
    if p.empty:
        return [_check("plants", f"No {tech} plants in the existing-plants table", "info", "")]
    geoms = [swkt.loads(g) for g in cells["geometry"]]
    tree = STRtree(geoms)
    pts = points(_num(p[lon]).to_numpy(), _num(p[lat]).to_numpy())
    pi, gi = tree.query(pts, predicate="within")
    hit = pd.Series(cells.index[gi], index=p.index[pi])
    hit = hit[~hit.index.duplicated()]
    cap = _num(cells.get(f"potential_capacity_{tech}", pd.Series(np.nan, index=cells.index)))
    excl = hit[cap.reindex(hit.values).to_numpy() <= 0]
    lcoe = _num(cells.get(f"lcoe_{tech}", pd.Series(np.nan, index=cells.index))).where(
        lambda v: v < LCOE_SENTINEL
    )
    pct = lcoe.where(cap > 0).rank(pct=True)
    med = pct.reindex(hit.values).median()
    name = cols.get("name")
    rows = [
        [str(p.loc[i, name]) if name else str(i), str(c)] for i, c in excl.head(MAX_LIST).items()
    ]
    out = [
        _check(
            "plants:excluded",
            f"{len(excl)} of {len(hit)} {tech} plants inside the region sit in excluded cells",
            "warn" if len(excl) else "ok",
            "Built where the model says nothing can be built: check the exclusion layers there.",
            rows,
            ["plant", "cell"],
        )
    ]
    if np.isfinite(med):
        out.append(
            _check(
                "plants:rank",
                f"Median LCOE percentile of cells with {tech} plants: {med:.2f}",
                "info",
                "0 = cheapest eligible cell. Developers weigh more than LCOE, so read this as plausibility only.",
            )
        )
    return out


def routing_checks(f):
    if "routing/cells" not in f:
        return []
    try:
        r = read_fixed_frame(f, "routing/cells")
    except KeyError:  # written in PyTables "table" format before 2026-12-16
        return [
            _check(
                "routing:format",
                "routing/cells is not in fixed format",
                "warn",
                "Rerun grid_routing with --write-store to rewrite it readably.",
            )
        ]
    out = []
    n_un = int(_num(r.get("routed_length_km", pd.Series(dtype=float))).isna().sum())
    out.append(
        _check(
            "routing:unrouted",
            f"{n_un} cells without a route",
            "warn" if n_un else "ok",
            "No path to any grid target on the friction surface (barriers, islands).",
        )
    )
    if "detour_factor" in r:
        s = _stats(_num(r["detour_factor"]).to_numpy())
        out.append(
            _check(
                "routing:detour",
                f"Detour factor median {s['p50']}, p95 {s['p95']}, max {s['max']}",
                "info",
                "",
            )
        )
    if "node_changed" in r:
        share = float(r["node_changed"].astype(bool).mean())
        out.append(
            _check(
                "routing:node",
                f"Routing changed the connection point for {share:.0%} of cells",
                "info",
                "",
            )
        )
    return out


ACCESS_FAR_KM = 30.0  # analyst review flag for "far from a usable road", not a cost threshold
ACCESS_COLS = (
    ("road_straight_km", "Access road distance, straight", "km"),
    ("road_routed_km", "Access road distance, routed", "km"),
)


def access_checks(f):
    """Access-road distances (``access/cells``, RESource.access_roads): checks + histograms."""
    if "access/cells" not in f:
        return [], []
    try:
        a = read_fixed_frame(f, "access/cells")
    except KeyError:
        return [_check("access:format", "access/cells is not in fixed format", "warn", "")], []
    checks, dists = [], []
    if "road_cost_equiv_km" in a:
        n_un = int(_num(a["road_cost_equiv_km"]).isna().sum())
        checks.append(
            _check(
                "access:unreachable",
                f"{n_un} cells cannot reach a usable road",
                "warn" if n_un else "ok",
                "No path over the friction surface (islands, barriers). Exclude or review.",
            )
        )
    if "road_routed_km" in a:
        r = _num(a["road_routed_km"])
        far = r > ACCESS_FAR_KM
        checks.append(
            _check(
                "access:far",
                f"{float(far.mean()):.0%} of cells are > {ACCESS_FAR_KM:.0f} km (routed) "
                "from a usable road",
                "info",
                "New access road needed; cost not in LCOE unless a road cost is set.",
                rows=[[str(i), _r(v)] for i, v in r[far].nlargest(10).items()],
                cols=["cell", "routed km"],
            )
        )
    if {"road_straight_km", "road_routed_km"} <= set(a.columns):
        ratio = _num(a["road_routed_km"]) / _num(a["road_straight_km"]).where(lambda x: x > 1.0)
        s = _stats(ratio.to_numpy())
        if s:
            checks.append(
                _check(
                    "access:detour",
                    f"Road detour factor median {s['p50']}, p95 {s['p95']}, max {s['max']}",
                    "info",
                    "Routed / straight distance, cells > 1 km from a road.",
                )
            )
    for col, label, unit in ACCESS_COLS:
        if col in a:
            x = _num(a[col]).to_numpy()
            dists.append(
                {
                    "col": col,
                    "label": label,
                    "unit": unit,
                    "n": int(np.isfinite(x).sum()),
                    "stats": _stats(x),
                    "hist": _hist(x),
                }
            )
    return checks, dists


def quality_report(path, tech):
    with open_store(path) as f:
        cells = read_fixed_frame(f, "cells")
        checks, dists = column_checks(cells, tech)
        checks += relation_checks(cells, tech)
        checks += plant_checks(f, cells, tech)
        checks += routing_checks(f)
        acc_checks, acc_dists = access_checks(f)
        checks += acc_checks
        dists += acc_dists
    order = {"fail": 0, "warn": 1, "ok": 2, "info": 3}
    checks.sort(key=lambda c: order[c["status"]])
    counts = {k: sum(c["status"] == k for c in checks) for k in order}
    return {
        "tech": tech,
        "n_cells": int(len(cells)),
        "counts": counts,
        "checks": checks,
        "distributions": dists,
        "outlier_z": OUTLIER_Z,
    }


def quality_report_json(path, tech):
    return json.dumps(quality_report(path, tech), default=lambda o: None)

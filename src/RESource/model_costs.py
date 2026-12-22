"""Cost columns for capacity-expansion models (e.g. PyPSA) in the cluster export.

The cluster table carries the technology overnight cost (``capex``) and fixed O&M
(``fom``) per MW. A one-year capacity-expansion model needs an annualised cost
per MW per year that also includes the grid connection, which until now entered
only the ``lcoe`` ranking value. This module adds those columns and writes a
metadata sidecar with units, so a downstream model does not have to guess.

Units follow :mod:`RESource.units`: capex in million currency units per MW,
fom in million per MW per year. The currency and dollar year are those of the
cost source (NREL ATB for technology, ``infrastructure.transmission`` for grid);
they are read from ``economic_parameters`` when the config records them and
are otherwise reported as unknown, never assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from RESource.score import smooth_scaling_grid_cost

MODEL_COST_COLUMNS = (
    "grid_capex",
    "capex_total",
    "discount_rate",
    "crf",
    "capital_cost_annualised",
)

COLUMN_UNITS = {
    "capex": "million currency/MW (overnight, technology only)",
    "fom": "million currency/MW/yr",
    "vom": "million currency/MWh",
    "grid_capex": "million currency/MW (grid connection, smooth scaling as in LCOE)",
    "capex_total": "million currency/MW (capex + grid_capex, overnight)",
    "discount_rate": "fraction per year",
    "crf": "1/yr (capital recovery factor)",
    "capital_cost_annualised": "million currency/MW/yr (capex_total * crf + fom)",
    "Operational_life": "years",
    "potential_capacity": "MW",
    "nearest_station_distance_km": "km",
    "lcoe": "currency/MWh (ranking value; median cell of the cluster)",
    "CF_mean": "fraction",
}


KM_PER_MILE = 1.609344


def transmission_costs_per_km(tx_cfg: dict) -> tuple[float, float]:
    """Return ``(grid_connection_cost_per_km, tx_line_rebuild_cost)`` in million currency per km.

    ``infrastructure.transmission.cost_length_unit`` states the unit of the two config values:
    ``km`` (default, the historical behaviour) or ``mile``. MISO's MTEP cost workbook, the
    source for the CAN config, gives million USD per mile, so CAN sets ``mile`` and the values
    are divided by 1.609344 here. The config key ``grid_connection_cost_per_Km`` keeps its old
    name for compatibility; its unit is the one stated in ``cost_length_unit``.

    Note: ``tx_line_rebuild_cost`` is applied once per connection in the LCOE (see
    :func:`RESource.score.smooth_scaling_grid_cost`), not per km; it is converted with the same
    factor so both values share one unit basis.
    """
    tx_cfg = tx_cfg or {}
    unit = str(tx_cfg.get("cost_length_unit", "km")).lower()
    if unit in ("km", "kilometre", "kilometer"):
        factor = 1.0
    elif unit in ("mile", "mi", "miles"):
        factor = 1.0 / KM_PER_MILE
    else:
        raise ValueError(
            f"infrastructure.transmission.cost_length_unit must be 'km' or 'mile', got {unit!r}"
        )
    return (
        float(tx_cfg.get("grid_connection_cost_per_Km", 0)) * factor,
        float(tx_cfg.get("tx_line_rebuild_cost", 0)) * factor,
    )


def drop_small_clusters(
    clusters: pd.DataFrame, timeseries: pd.DataFrame, min_capacity_mw: float = 0.0
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Remove clusters with ``potential_capacity`` <= ``min_capacity_mw`` (MW) before export.

    Such clusters are remnants (e.g. after the regional capacity cap); with a grid line
    spread over almost no capacity they get an extreme or undefined cost per MW, which a
    capacity-expansion model cannot use. They are dropped from both the cluster table and the
    time series (columns named by ``cluster_id``), and returned for the record.
    """
    if "potential_capacity" not in clusters.columns:
        return clusters, timeseries, []
    small = clusters["potential_capacity"].astype(float) <= float(min_capacity_mw)
    if not small.any():
        return clusters, timeseries, []
    # cluster_id is a column in the clustering output and the index in the exported CSV
    if "cluster_id" in clusters.columns:
        ids = clusters.loc[small, "cluster_id"]
    else:
        ids = clusters.index[small].to_series()
    caps = clusters.loc[small, "potential_capacity"].astype(float)
    dropped = [
        {"cluster_id": str(i), "potential_capacity": float(c)}
        for i, c in zip(ids, caps, strict=True)
    ]
    gone = {str(i) for i in ids}
    timeseries = timeseries[[c for c in timeseries.columns if str(c) not in gone]]
    keep = clusters.loc[~small]
    return keep, timeseries, dropped


def capital_recovery_factor(rate: float, years: float | np.ndarray) -> np.ndarray:
    """Return CRF = r(1+r)^n / ((1+r)^n - 1); 1/n when r == 0."""
    years = np.asarray(years, dtype=float)
    if rate == 0:
        return 1.0 / years
    growth = (1.0 + rate) ** years
    return rate * growth / (growth - 1.0)


def implied_capex_from_tariff(
    tariff_usd_per_mwh: float,
    capacity_factor: np.ndarray,
    grid_capex_per_mw: np.ndarray,
    fom_musd_per_mw: float,
    rate: float,
    years: float,
    weights: np.ndarray | None = None,
    vom_musd_per_mwh: float = 0.0,
) -> float:
    """Technology CAPEX (million USD/MW) at which the screening LCOE matches a tariff.

    Inverts the cell screening LCOE used in scoring,
    ``LCOE_i = ((capex + g_i) * CRF + fom) / (8760 * CF_i) + vom``, so that the
    ``weights``-weighted mean LCOE over cells equals ``tariff_usd_per_mwh``. ``g_i`` is
    the grid-connection cost per MW of a typical build. Use it to calibrate a
    configuration's ``resource_specs.<tech>.capex`` to observed auction prices; the
    result is an all-in proxy (land, development cost and margin included), not an
    equipment price.
    """
    cf = np.asarray(capacity_factor, dtype=float)
    g = np.asarray(grid_capex_per_mw, dtype=float)
    w = np.ones_like(cf) if weights is None else np.asarray(weights, dtype=float)
    ok = (cf > 0) & (w > 0)
    cf, g, w = cf[ok], g[ok], w[ok]
    if not len(cf):
        raise ValueError("No cells with positive capacity factor and weight.")
    crf = float(capital_recovery_factor(rate, years))
    energy = 8760.0 * cf  # MWh per MW-year
    target = (tariff_usd_per_mwh / 1e6 - vom_musd_per_mwh) * w.sum()
    fixed = (w * (g * crf + fom_musd_per_mw) / energy).sum()
    return (target - fixed) / (crf * (w / energy).sum())


def add_model_cost_columns(
    clusters: pd.DataFrame,
    discount_rate: float,
    grid_connection_cost_per_km: float,
    tx_line_rebuild_cost: float,
) -> pd.DataFrame:
    """Return a copy of ``clusters`` with the columns in ``MODEL_COST_COLUMNS``.

    ``grid_capex`` is the cluster's grid connection cost per MW, computed with the
    same smooth-scaling rule the LCOE uses, applied once at cluster level (cluster
    capacity, cluster ``nearest_station_distance_km``).
    """
    required = {"capex", "fom", "Operational_life", "potential_capacity"}
    missing = required - set(clusters.columns)
    if missing:
        raise KeyError(f"Cluster table lacks columns needed for model costs: {sorted(missing)}")
    dist_col = next(
        (c for c in ("nearest_station_distance_km", "nearest_distance") if c in clusters.columns),
        None,
    )
    if dist_col is None:
        raise KeyError("Cluster table lacks a grid distance column.")

    out = clusters.copy()
    capacity = out["potential_capacity"].astype(float)
    grid_total = np.array(
        [
            smooth_scaling_grid_cost(d, grid_connection_cost_per_km, tx_line_rebuild_cost, cap)
            for d, cap in zip(out[dist_col].astype(float), capacity, strict=True)
        ]
    )
    out["grid_capex"] = np.where(capacity > 0, grid_total / capacity.where(capacity > 0), np.nan)
    out["capex_total"] = out["capex"].astype(float) + out["grid_capex"]
    out["discount_rate"] = float(discount_rate)
    out["crf"] = capital_recovery_factor(float(discount_rate), out["Operational_life"])
    out["capital_cost_annualised"] = out["capex_total"] * out["crf"] + out["fom"].astype(float)
    return out


ATB_RECORD_FIELDS = (
    "atb_year",
    "core_metric_parameter",
    "core_metric_variable",
    "core_metric_case",
    "scenario",
    "tax_credit_case",
    "crpyears",
    "technology",
    "techdetail",
    "techdetail2",
    "display_name",
    "value",
)

LIMITATIONS = [
    "grid_capex uses the grid distance of the first cell in the cluster (cluster aggregation "
    "takes 'first'), not a capacity-weighted distance; per-cluster grid cost is indicative only.",
    "grid_connection_cost_per_km and tx_line_rebuild_cost are provisional: see grid_cost_source. "
    "The values are not yet matched to a row of the source (voltage, circuit, region, per mile "
    "vs per km), and the source may describe another region than the study area.",
    "Technology and grid costs may be in different currencies and dollar years; capex_total adds "
    "them without conversion.",
    "ATB core_metric_variable is the cost (projection) year selected per technology; wind and solar "
    "may use different years (see technology_cost_record).",
    "Clusters at or below min_cluster_capacity_MW (remnants after the capacity cap) are dropped "
    "at export (see dropped_clusters); otherwise they would get an extreme grid_capex per MW. "
    "The cluster lcoe does not show this because it is computed per cell.",
    "No interest during construction, financing fees, land or network-upgrade costs beyond the "
    "connection line are included.",
    "cost_currency / cost_dollar_year are null unless economic_parameters records them; do not "
    "assume them, and do not apply a flat exchange rate without the dollar year.",
]


def technology_cost_record(cost_csv: str | Path | None) -> list[dict] | None:
    """Return the ATB rows (selected fields) behind ``capex``/``fom``, or None if unreadable.

    ATB ``value`` is in USD/kW (OCC, CAPEX) and USD/kW-yr (Fixed O&M) in the ATB dollar
    year; RESource divides by 1000 to get million/MW.
    """
    if not cost_csv or not Path(cost_csv).exists():
        return None
    df = pd.read_csv(cost_csv)
    cols = [c for c in ATB_RECORD_FIELDS if c in df.columns]
    return df[cols].to_dict(orient="records")


def model_cost_metadata(config: dict, resource_type: str) -> dict:
    """Build the metadata sidecar: units, cost sources, limits, currency and dollar year."""
    econ = config.get("economic_parameters", {}) or {}
    tx = (config.get("infrastructure", {}) or {}).get("transmission", {}) or {}
    tech = config.get("technology", {}) or {}
    atb = tech.get("annual_technology_baseline", {}) or {}
    spec = (tech.get("resource_specs", {}) or {}).get(resource_type, {}) or {}
    cost_csv = spec.get("cost_data")
    return {
        "resource_type": resource_type,
        "units": COLUMN_UNITS,
        "discount_rate": econ.get("discount_rate"),
        "cost_currency": econ.get("cost_currency"),
        "cost_dollar_year": econ.get("cost_dollar_year"),
        "operational_life_years": spec.get("operational_life"),
        "technology_cost_source": {
            "provider": "NREL Annual Technology Baseline (ATB)",
            "source_urls": atb.get("source"),
            "about": atb.get("about"),
            "selector_column": atb.get("column"),
            "parameters_used": atb.get("cost_params"),
            "processed_file": cost_csv,
            "unit_conversion": "ATB USD/kW and USD/kW-yr divided by 1000 -> million/MW",
            "technology_cost_record": technology_cost_record(cost_csv),
        },
        "grid_cost_source": {
            **(tx.get("cost_source") or {"status": "[SOURCE NEEDED]"}),
            "config_values": {
                "grid_connection_cost_per_Km": tx.get("grid_connection_cost_per_Km"),
                "tx_line_rebuild_cost": tx.get("tx_line_rebuild_cost"),
                "cost_length_unit": tx.get("cost_length_unit", "km"),
            },
            "grid_connection_cost_per_km_used": transmission_costs_per_km(tx)[0],
            "tx_line_rebuild_cost_used": transmission_costs_per_km(tx)[1],
            "rule": "(distance_km * cost_per_km + rebuild_cost) * max(1, (P/100 MW)^0.8), "
            "divided by cluster capacity",
        },
        "limitations": LIMITATIONS,
        "notes": [
            "capital_cost_annualised is the value for a one-year capacity-expansion model "
            "(e.g. PyPSA Generator.capital_cost after unit conversion).",
        ],
    }


def write_model_cost_metadata(
    path: Path, config: dict, resource_type: str, dropped_clusters: list[dict] | None = None
) -> Path:
    """Write :func:`model_cost_metadata` as JSON to ``path`` and return it."""
    path = Path(path)
    meta = model_cost_metadata(config, resource_type)
    spec = (config.get("technology", {}) or {}).get("resource_specs", {}).get(
        resource_type, {}
    ) or {}
    meta["dropped_clusters"] = {
        "min_cluster_capacity_MW": spec.get("min_cluster_capacity_MW", 0),
        "clusters": dropped_clusters or [],
    }
    path.write_text(json.dumps(meta, indent=2, default=str))
    return path


def write_results_pack_readme(
    run_dir: Path,
    config_file_path: str | Path,
    weather_year: int,
    region_code: str,
    run_id: str,
    software: dict | None = None,
    command: str | None = None,
) -> Path:
    """Write ``README.md`` in the run folder: how the pack was produced and what it holds.

    Regenerated on every export, so it lists the files present after the last resource type.
    """
    run_dir = Path(run_dir)
    software = software or {}
    files = sorted(
        str(p.relative_to(run_dir))
        for p in run_dir.rglob("*")
        if p.is_file() and p.name != "README.md"
    )
    lines = [
        f"# RESource results pack: {run_id}",
        "",
        "Generated automatically by `resource` at export. Do not edit by hand.",
        "",
        "## Reproduce",
        "",
        "From a clean checkout at the commit below, with `uv sync --locked --all-extras`:",
        "",
        "```bash",
        command or f"uv run resource {config_file_path} --year {weather_year} -r {region_code}",
        "```",
        "",
        f"- Git commit: `{software.get('git_commit')}` (dirty: {software.get('git_dirty')})",
        f"- RESource {software.get('resource_version')}, atlite {software.get('atlite_version')}",
        f"- Resolved config and config hashes: `config_{region_code}_{run_id}.yaml`, "
        f"`config_provenance_{region_code}_{run_id}.yaml`",
        "",
        "## For capacity-expansion models (PyPSA)",
        "",
        "- `clusters/resource_options_<type>_<region>_<year>.csv`: one row per cluster. Use "
        "`capital_cost_annualised` (million currency/MW/yr) as the annual capital cost, "
        "`potential_capacity` (MW) as `p_nom_max`.",
        "- `clusters/..._timeseries.csv`: hourly capacity factor per cluster (`p_max_pu`).",
        "- `data_manifest_<run>.md/.json`: every input dataset (URL, licence, local file, SHA-256) "
        "and the facts a downstream model needs (time basis, capacity, grid cost unit conversion "
        "and source, currency, limitations).",
        "- `figures/`: cluster map (screening LCOE), supply curves, annualised cost per cluster, "
        "capacity-factor profiles. Made by `RESource.pack_figures` at export.",
        "- `clusters/..._cost_metadata.json`: units, cost sources (ATB record, grid cost source), "
        "discount rate, currency/dollar year and **limitations**. Read it before converting currency.",
        "",
        "## Files",
        "",
        *[f"- `{f}`" for f in files],
        "",
    ]
    out = run_dir / "README.md"
    out.write_text("\n".join(lines))
    return out

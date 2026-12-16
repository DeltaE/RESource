"""Automated data manifest for a RESource run.

Written into the run folder at export, next to the results it describes. For every dataset
group in the resolved config (a config block that names a ``root`` folder, a file, a URL or a
licence) it records:

* the config key path, source URLs, licence and version fields as given in the config;
* the local files the run most likely used, with size, last-modified date (UTC) and SHA-256.

Which files belong to a group is resolved from the config, never guessed from content:

1. string values that are existing file paths (``cost_data``, ``buses``, ``config`` ...);
2. ``root`` (or ``processed_root``/``processed``) joined with file-name values in the same block;
3. files under those roots whose name contains a configured file stem (e.g. a ``BC_`` clip of
   ``Canada_wspd_100m.tif``) or the run's region code and weather year (ERA5 cutouts, GADM clips).

Anything not found locally is listed as ``not_found`` so gaps are visible. Fields the config does
not record (retrieval date, licence, version) stay ``null``: the local modified date is a stand-in
for the retrieval date and is labelled as such. Paths under ``credentials/`` are never hashed or
listed. SHA-256 values are cached by (path, size, mtime) to keep large rasters cheap to re-check.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FILE_SUFFIXES = (
    ".tif", ".tiff", ".nc", ".csv", ".zip", ".geojson", ".gpkg", ".shp", ".parquet",
    ".pkl", ".pickle", ".yaml", ".yml", ".json", ".h5", ".xlsx", ".asc",
)  # fmt: skip
ROOT_KEYS = ("root", "processed_root", "processed")
LICENCE_KEYS = ("data_license", "license", "licence", "data_licence")
VERSION_KEYS = ("version", "last_updated", "release", "atb_year")
SKIP_PARTS = ("credentials",)
MAX_FILES_PER_GROUP = 60


@dataclass
class DatasetGroup:
    key: str
    urls: dict[str, str] = field(default_factory=dict)
    licence: str | None = None
    version: dict[str, Any] = field(default_factory=dict)
    roots: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)


def _is_url(v: str) -> bool:
    return v.startswith(("http://", "https://"))


def _looks_like_file(v: str) -> bool:
    return v.lower().endswith(FILE_SUFFIXES)


def _skip(path: str) -> bool:
    return any(p in Path(path).parts for p in SKIP_PARTS)


def _collect_groups(config: dict) -> list[DatasetGroup]:
    """Walk the config; every block with a root, file, URL or licence becomes a group.

    A block's own values include those of nested all-scalar dicts (``source: {csv, parquet}``,
    ``rasters: {...}``). Roots are inherited by child blocks (e.g. GAEZ ``raster_types``).
    """
    groups: list[DatasetGroup] = []

    def flat(d: dict) -> bool:
        return all(not isinstance(v, dict | list) for v in d.values())

    def walk(node: Any, path: str, inherited: list[str]) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{path}[{i}]", inherited)
            return
        if not isinstance(node, dict):
            return
        g = DatasetGroup(key=path)
        items = []
        for k, v in node.items():
            if isinstance(v, str):
                items.append((k, k, v))
            elif isinstance(v, dict) and flat(v):
                items += [(f"{k}.{kk}", kk, vv) for kk, vv in v.items() if isinstance(vv, str)]
        for kp, k, v in items:
            if _is_url(v):
                g.urls[kp] = v
            elif k in LICENCE_KEYS:
                g.licence = v
            elif k in ROOT_KEYS:
                g.roots.append(v)
            elif _looks_like_file(v) and not _skip(v):
                g.names.append(v)
            if k in VERSION_KEYS:
                g.version[kp] = v
        own_roots = list(g.roots)
        g.roots = own_roots + [r for r in inherited if r not in own_roots]
        if path and (g.urls or own_roots or g.names or g.licence):
            groups.append(g)
        for k, v in node.items():
            if isinstance(v, list) or (isinstance(v, dict) and not flat(v)):
                walk(v, f"{path}.{k}" if path else k, g.roots if path else [])

    walk(config, "", [])
    return groups


def _region_pattern(region_code: str, weather_year: int | str) -> re.Pattern:
    """File names clipped to the region: BC_<name>, <name>_BC.<ext>, BC_<year>.<ext>."""
    rc = re.escape(region_code)
    return re.compile(rf"(^{rc}_(?!\d)|_{rc}\.|^{rc}_{weather_year}\.|_{rc}_)")


def _resolve_files(
    g: DatasetGroup, repo: Path, pat: re.Pattern, region_code: str
) -> tuple[list[Path], list[str]]:
    found: list[Path] = []
    missing: list[str] = []
    roots = [repo / r for r in g.roots if not _skip(r)]
    for name in g.names:
        base = Path(name).name
        candidates = [repo / name] + [r / name for r in roots]
        candidates += [r / f"{region_code}_{base}" for r in roots]
        candidates += [r / region_code / base for r in roots]
        hit = next((c for c in candidates if c.is_file()), None)
        if hit:
            found.append(hit)
        else:
            missing.append(name)
    # region-specific files directly under the block's own roots (cutouts, clips, extracts)
    if not g.names:
        for r in roots:
            if r.is_dir():
                found += [
                    p
                    for p in r.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in FILE_SUFFIXES
                    and not p.name.startswith("tmp")
                    and pat.search(p.name)
                ]
    uniq = sorted({p.resolve() for p in found if not _skip(str(p))})
    return uniq[:MAX_FILES_PER_GROUP], missing


class _HashCache:
    def __init__(self, path: Path):
        self.path = path
        try:
            self.data = json.loads(path.read_text())
        except (OSError, ValueError):
            self.data = {}

    def sha256(self, p: Path) -> str:
        st = p.stat()
        key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self.data:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            self.data[key] = h.hexdigest()
        return self.data[key]

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data))
        except OSError:
            pass


def build_data_manifest(
    config: dict,
    region_code: str,
    weather_year: int | str,
    repo_root: Path = Path("."),
    hash_cache: Path | None = Path("data/downloaded_data/.sha256_cache.json"),  # git-ignored
) -> dict:
    """Return the manifest dict for a resolved run config."""
    repo = Path(repo_root).resolve()
    pat = _region_pattern(region_code, weather_year)
    cache = _HashCache(Path(hash_cache) if hash_cache else Path("/dev/null"))
    datasets = []
    for g in _collect_groups(config):
        files, missing = _resolve_files(g, repo, pat, region_code)
        entries = []
        for p in files:
            st = p.stat()
            rel = str(p.relative_to(repo)) if p.is_relative_to(repo) else str(p)
            entries.append(
                {
                    "path": rel,
                    "bytes": st.st_size,
                    "modified_utc": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(
                        timespec="seconds"
                    ),
                    "sha256": cache.sha256(p),
                }
            )
        if not (entries or missing or g.urls or g.licence):
            continue
        datasets.append(
            {
                "config_key": g.key,
                "source_urls": g.urls or None,
                "licence": g.licence,
                "version_fields": g.version or None,
                "local_files": entries,
                "not_found": missing or None,
            }
        )
    if hash_cache:
        cache.save()
    return {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "region_code": region_code,
        "weather_year": weather_year,
        "how_to_read": (
            "Generated from the resolved run config. modified_utc is the local file date, a stand-in "
            "for retrieval date. licence/version are null when the config does not record them: "
            "they are not checked against providers. Files under credentials/ are never listed."
        ),
        "downstream_model": downstream_model_notes(config, region_code, weather_year),
        "datasets": datasets,
    }


def downstream_model_notes(config: dict, region_code: str, weather_year: int | str) -> dict:
    """Facts a capacity-expansion model (e.g. PyPSA) needs to use the pack correctly."""
    from RESource.model_costs import KM_PER_MILE, LIMITATIONS, transmission_costs_per_km

    region = (config.get("region_mapping", {}) or {}).get(region_code, {}) or {}
    tech = config.get("technology", {}) or {}
    specs = tech.get("resource_specs", {}) or {}
    tx = (config.get("infrastructure", {}) or {}).get("transmission", {}) or {}
    econ = config.get("economic_parameters", {}) or {}
    unit = tx.get("cost_length_unit", "km")
    per_km, rebuild = transmission_costs_per_km(tx)

    def spec(rt: str) -> dict:
        s = specs.get(rt, {}) or {}
        out = {
            k: s.get(k)
            for k in ("max_capacity", "landuse_intensity", "operational_life", "cost_data")
            if k in s
        }
        if rt == "wind":
            t = s.get("turbines", {}) or {}
            out["turbine"] = {"NREL_ATB_type": t.get("NREL_ATB_type"), "atlite": t.get("atlite")}
            out["CF_range_filter"] = [s.get("CF_low"), s.get("CF_high")]
        else:
            out["panel"] = s.get("atlite_panel")
            out["tracking"] = s.get("tracking")
            out["NREL_ATB_type"] = s.get("NREL_ATB_type")
        return out

    return {
        "time_basis": {
            "weather_year": weather_year,
            "resolution": "hourly",
            "timezone": region.get("timezone_convert"),
            "note": "Time series index is naive local time after conversion to this timezone "
            "(Etc/GMT+N = fixed UTC-N, no daylight saving). Align with the model's snapshots; "
            "hydro and demand years in the model may differ from this weather year.",
            "values": "per-unit capacity factor (0-1): use as p_max_pu",
        },
        "capacity": {
            "column": "potential_capacity (MW): use as p_nom_max",
            "per_resource": {rt: spec(rt) for rt in ("wind", "solar") if rt in specs},
            "note": "max_capacity is the cap per ERA5 cell in MW; landuse_intensity is MW/km2.",
        },
        "costs": {
            "use_column": "capital_cost_annualised (million currency/MW/yr) = capex_total * crf + fom",
            "discount_rate": econ.get("discount_rate"),
            "technology_cost": "NREL ATB (see clusters/*_cost_metadata.json for the ATB rows); "
            "currency USD, ATB dollar year not recorded in config",
            "grid_connection": {
                "source": tx.get("cost_source"),
                "config_unit": f"million per {unit}",
                "config_values": {
                    "grid_connection_cost_per_Km": tx.get("grid_connection_cost_per_Km"),
                    "tx_line_rebuild_cost": tx.get("tx_line_rebuild_cost"),
                },
                "km_per_mile": KM_PER_MILE if unit == "mile" else None,
                "used_per_km": {
                    "grid_connection_cost_per_km": per_km,
                    "tx_line_rebuild_cost": rebuild,
                },
                "rule": "(distance_km * cost_per_km + rebuild_cost) * max(1, (P/100 MW)^0.8)",
                "distance": "straight-line km from cluster to nearest eligible substation "
                "(nearest_station_distance_km)",
                "proximity_filter_km": tx.get("proximity_filter_km"),
            },
            "currency": {
                "cost_currency": econ.get("cost_currency"),
                "cost_dollar_year": econ.get("cost_dollar_year"),
                "note": "Do not apply a flat exchange rate until both are recorded; technology and "
                "grid costs may differ in dollar year.",
            },
        },
        "spatial": {
            "default_crs": config.get("default_CRS"),
            "region_crs": {k: v for k, v in region.items() if "crs" in k.lower()} or None,
        },
        "limitations": LIMITATIONS,
    }


def _markdown(m: dict, run_id: str) -> str:
    out = [
        f"# Data manifest: {run_id}",
        "",
        f"Generated {m['generated_utc']} by `resource` from the resolved config. {m['how_to_read']}",
        "",
        "| Config key | Source URL(s) | Licence | Local file | Modified (UTC) | SHA-256 |",
        "|---|---|---|---|---|---|",
    ]
    for d in m["datasets"]:
        urls = "<br>".join(f"`{u}`" for u in (d["source_urls"] or {}).values()) or "—"
        lic = d["licence"] or "not recorded"
        files = d["local_files"] or [{"path": "—", "modified_utc": "—", "sha256": "—"}]
        for i, f in enumerate(files):
            first = i == 0
            sha = f["sha256"][:16] + "…" if len(f["sha256"]) > 16 else f["sha256"]
            out.append(
                f"| {'`' + d['config_key'] + '`' if first else ''} | {urls if first else ''} | "
                f"{lic if first else ''} | `{f['path']}` | {f['modified_utc'][:10]} | `{sha}` |"
            )
        if d["not_found"]:
            out.append(f"| | | | not found locally: {', '.join(d['not_found'])} | | |")
    dm = m.get("downstream_model", {})
    g = dm.get("costs", {}).get("grid_connection", {})
    out += [
        "",
        "## For downstream models (PyPSA)",
        "",
        f"- **Time series**: {dm.get('time_basis', {}).get('values')}; hourly, weather year "
        f"{dm.get('time_basis', {}).get('weather_year')}, timezone "
        f"`{dm.get('time_basis', {}).get('timezone')}`. {dm.get('time_basis', {}).get('note')}",
        f"- **Capacity**: {dm.get('capacity', {}).get('column')}.",
        f"- **Annual cost**: {dm.get('costs', {}).get('use_column')}; discount rate "
        f"{dm.get('costs', {}).get('discount_rate')}.",
        f"- **Grid cost**: config values in {g.get('config_unit')} "
        f"({g.get('config_values')}); km per mile {g.get('km_per_mile')}; used per km "
        f"{g.get('used_per_km')}. Rule: `{g.get('rule')}`.",
        f"- **Grid cost source**: {g.get('source')}",
        f"- **Currency**: {dm.get('costs', {}).get('currency')}",
        "",
        "### Limitations",
        "",
        *[f"- {x}" for x in dm.get("limitations", [])],
    ]
    out += [
        "",
        "Full SHA-256 values, sizes and version fields are in the JSON file of the same name.",
        "",
    ]
    return "\n".join(out)


def write_data_manifest(
    run_dir: Path, run_id: str, config: dict, region_code: str, weather_year: int | str, **kw
) -> tuple[Path, Path]:
    """Write ``data_manifest_<run_id>.json`` and ``.md`` into ``run_dir``."""
    run_dir = Path(run_dir)
    m = build_data_manifest(config, region_code, weather_year, **kw)
    j = run_dir / f"data_manifest_{run_id}.json"
    md = run_dir / f"data_manifest_{run_id}.md"
    j.write_text(json.dumps(m, indent=2, default=str))
    md.write_text(_markdown(m, run_id))
    return j, md

"""Write the input manifest and the number checks for manuscript v2 (Energy 360).

Run from the repository root after build_v2_tables.py and make_v2_figures.py:
    uv run python studies/2026-BGD/scripts/build_v2_checks.py

Outputs (version folder)
- <stem>_Input_Manifest.json: run paths and tags, SHA-256 of every input/output, Geofabrik OSM
  snapshot, git commit and dirty flag, dates.
- <stem>_Checks.csv: one row per number quoted in the text. Each row recomputes the value from a
  CSV in the version folder (or weather_year/), formats it as printed, and checks that (a) it equals
  the quoted string and (b) the quoted string occurs in the stated part of the Markdown source.
Exit code 1 if any check fails.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
VER = ROOT / "studies/2026-BGD/manuscripts/2026-12-05_v2"
STEM = "BD_RESource_E360_2026-12-05_v2"
WYDIR = ROOT / "studies/2026-BGD/weather_year"
RUNS = ["baseline_2024_20261205", "baseline_2020_20261205", "baseline_2015_20261205"]
COMPARISON_RUN = "baseline_2024_20261122"
REGIONS = [f"BD-0{i}" for i in range(1, 9)]


def sha(p: Path) -> dict:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {"path": str(p.relative_to(ROOT)), "sha256": h.hexdigest(), "bytes": p.stat().st_size}


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def manifest() -> None:
    osm = ROOT / "data/downloaded_data/OSM/geofabrik"
    state = dict(
        l.split("=", 1) for l in (osm / "bangladesh-updates-state.txt").read_text().splitlines() if "=" in l
    )
    runs = {}
    for run in RUNS:
        files = []
        for r in REGIONS:
            files += [sha(p) for p in sorted((ROOT / f"results/Bangladesh/{r}/{run}").glob("*"))]
        runs[run] = {"weather_year": int(run.split("_")[1]), "regions": REGIONS, "files": files}
    m = {
        "manuscript": STEM,
        "version_date": "2026-12-05",
        "venue": "Energy 360 (Elsevier)",
        "created": dt.date.today().isoformat(),
        "git": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
                "note": "Working tree dirty at manuscript build and at run time; the commit alone does not identify executed code."},
        "results": {
            "country": "Bangladesh",
            "headline_run": RUNS[0],
            "sensitivity_runs": RUNS[1:],
            "runs": runs,
            "comparison_only_runs": [COMPARISON_RUN],
            "excluded_runs": ["results/Bangladesh/BD-02/baseline_2024_20261205_smoke (smoke test, ignored)"],
            "run_note": "Stored config copies of the 2020 and 2015 runs read weather_year: 2024; the year was set by --year and is identified from the stored timestamps.",
        },
        "config": [sha(ROOT / "config/BGD/base.yaml")],
        "osm_geofabrik": {
            "url": "https://download.geofabrik.de/asia/bangladesh-latest.osm.pbf",
            "file": sha(osm / "bangladesh-latest.osm.pbf"),
            "md5": (osm / "bangladesh-latest.osm.pbf.md5").read_text().split()[0],
            "snapshot_timestamp": state.get("timestamp", "").replace("\\", ""),
            "sequence_number": state.get("sequenceNumber"),
            "retrieved": "2026-12-05 (see studies/2026-BGD/data_manifest.md)",
        },
        "gaez_processed": [sha(p) for r in REGIONS for p in sorted((ROOT / f"data/processed_data/GAEZ/{r}").glob("*.tif"))],
        "atb": {"edition": 2024, "file": "ATBe.parquet v3.0.0", "scenario": "Moderate", "case": "Market",
                "crpyears": 20, "cost_year": 2024, "citation_key": "nrel2024atb"},
        "weather_year": {"files": [sha(p) for p in sorted(WYDIR.glob("*")) if p.is_file()]},
        "scripts": [sha(p) for p in sorted((ROOT / "studies/2026-BGD/scripts").glob("*.py"))],
        "tables": [sha(p) for p in sorted(VER.glob(f"{STEM}_Table_*.csv"))],
        "figures": [sha(p) for p in sorted(VER.glob(f"{STEM}_Figure*"))],
        "commands": [
            "uv run python studies/2026-BGD/scripts/build_v2_tables.py",
            "uv run python studies/2026-BGD/scripts/make_v2_figures.py",
            "uv run python studies/2026-BGD/scripts/build_v2_checks.py",
        ],
    }
    (VER / f"{STEM}_Input_Manifest.json").write_text(json.dumps(m, indent=2) + "\n")


# --------------------------------------------------------------------------- checks
def T(name: str) -> pd.DataFrame:
    return pd.read_csv(VER / f"{STEM}_Table_{name}.csv")


def fmt(v: float, d: int, sign: bool = False, comma: bool = True) -> str:
    s = f"{v:+,.{d}f}" if sign else f"{v:,.{d}f}"
    if not comma:
        s = s.replace(",", "")
    return s.replace("-", "−")


def section(md: str, loc: str) -> str:
    """Return the text of a manuscript part named in `loc` (heading prefix or 'Highlights' etc.)."""
    heads = [(m.start(), m.group(1)) for m in re.finditer(r"^#+ (.+)$", md, flags=re.M)]
    for k, (pos, title) in enumerate(heads):
        if title.startswith(loc):
            end = len(md)
            for p2, t2 in heads[k + 1:]:
                if not t2.startswith(loc) and (t2[:1].isalpha() or len(t2.split()[0]) <= len(loc.split()[0])):
                    end = p2
                    break
            return md[pos:end]
    raise KeyError(loc)


def checks() -> pd.DataFrame:
    nat = T("National").set_index("tech")
    reg = T("Regional").set_index(["division", "tech"])
    sens = T("WeatherYear_Sensitivity")
    dens = T("CapacityDensity_Sensitivity")
    exc = T("Exclusion_Diagnostic").set_index(["division", "layer"])
    hw = T("Hourly_WeatherYears")
    hn = hw[hw["aggregate"] == "BGD"].set_index("year")
    cov = T("Coverage")
    mon = T("Monthly_National")
    wy = pd.read_csv(WYDIR / "ranking_1995_2024.csv").set_index("year")
    pol = pd.read_csv(VER / f"{STEM}_Table_Policy_Cost.csv", dtype={"value": str})

    def S(year, tech, basis, col, region="BGD"):
        r = sens[(sens.year == year) & (sens.tech == tech) & (sens.basis == basis) & (sens.region == region)]
        return float(r[col].iloc[0])

    def D(tech, basis, f, col):
        return float(dens[(dens.tech == tech) & (dens.basis == basis) & (dens.density_factor == f)][col].iloc[0])

    def cls(div, layer, c):
        parts = dict(x.split(":") for x in exc.loc[(div, layer), "class_shares_pct"].split(";"))
        return float(parts[str(c)])

    solar_share = reg.xs("solar", level="tech").capacity_MW / nat.loc["solar", "capacity_MW"] * 100
    bnd = reg.xs("solar", level="tech").boundary_area_km2
    excl5 = [cls(d, "exclusion_areas", 5) for d in reg.xs("solar", level="tech").index]
    hn_other = hn.drop(index=2024)

    C = []  # (location, quoted, source, description, value, decimals, kwargs)

    def add(loc, quoted, src, desc, value, d, **kw):
        C.append((loc, quoted, src, desc, value, d, kw))

    # National headline numbers
    for loc in ("Highlights", "Abstract", "3.2 Solar", "5 Conclusions"):
        add(loc, "31.7", "_Table_National.csv", "solar capacity_MW / 1000", nat.loc["solar", "capacity_MW"] / 1e3, 1)
    for loc in ("Highlights", "Abstract", "3.3 Little", "4.1 What", "5 Conclusions"):
        add(loc, "1.79", "_Table_National.csv", "wind capacity_MW (CF>=0.15, stored) / 1000", nat.loc["wind", "capacity_MW"] / 1e3, 2)
    for loc in ("Abstract", "3.2 Solar", "5 Conclusions"):
        add(loc, "51.2", "_Table_National.csv", "solar annual_energy_GWh / 1000", nat.loc["solar", "annual_energy_GWh"] / 1e3, 1)
    for loc in ("3.3 Little", "5 Conclusions"):
        add(loc, "2.63", "_Table_National.csv", "wind annual_energy_GWh / 1000", nat.loc["wind", "annual_energy_GWh"] / 1e3, 2)
    for loc in ("Abstract", "3.1 Eligible"):
        add(loc, "21,860", "_Table_National.csv", "solar eligible_area_km2", nat.loc["solar", "eligible_area_km2"], -1)
    add("3.1 Eligible", "21,828", "_Table_National.csv", "wind eligible_area_km2", nat.loc["wind", "eligible_area_km2"], 0)
    for loc in ("Abstract", "3.1 Eligible", "5 Conclusions"):
        add(loc, "15.7", "_Table_National.csv", "solar eligible_share_pct", nat.loc["solar", "eligible_share_pct"], 1)
    for loc in ("2.1 Study", "3.1 Eligible"):
        add(loc, "139,569", "_Table_National.csv", "boundary_area_all8_km2", nat.loc["solar", "boundary_area_all8_km2"], 0)
    add("3.1 Eligible", "362", "_Table_Coverage.csv", "sum n_cells", cov.n_cells.sum(), 0)
    add("3.1 Eligible", "245", "_Table_National.csv", "solar n_cells_with_capacity", nat.loc["solar", "n_cells_with_capacity"], 0)
    for loc in ("Highlights", "Abstract", "3.3 Little"):
        add(loc, "3.3", "_Table_National.csv", "wind filtered_share_of_unfiltered_pct", nat.loc["wind", "filtered_share_of_unfiltered_pct"], 1)
    for loc in ("Abstract", "3.3 Little", "4.1 What"):
        add(loc, "54.6", "_Table_National.csv", "wind capacity_unfiltered_MW / 1000", nat.loc["wind", "capacity_unfiltered_MW"] / 1e3, 1)
    add("3.3 Little", "38.7", "_Table_National.csv", "wind annual_energy_unfiltered_GWh / 1000", nat.loc["wind", "annual_energy_unfiltered_GWh"] / 1e3, 1)
    add("3.3 Little", "8.1", "_Table_National.csv", "wind mean_cf_unfiltered x100", nat.loc["wind", "mean_cf_unfiltered"] * 100, 1)
    add("3.3 Little", "16.7", "_Table_National.csv", "wind mean_cf_capweighted x100", nat.loc["wind", "mean_cf_capweighted"] * 100, 1)
    add("3.3 Little", "14", "_Table_National.csv", "wind n_cells_with_capacity", nat.loc["wind", "n_cells_with_capacity"], 0)
    for div in ("Chittagong", "Khulna", "Barisal"):
        add("3.3 Little", fmt(reg.loc[(div, "wind"), "capacity_MW"], 0), "_Table_Regional.csv", f"{div} wind capacity_MW", reg.loc[(div, "wind"), "capacity_MW"], 0)
    add("3.3 Little", "1.0", "_Table_National.csv", "wind cell_cf_min (unfiltered cells) x100", nat.loc["wind", "cell_cf_min"] * 100, 1)
    add("3.3 Little", "20.6", "_Table_National.csv", "wind cell_cf_max x100", nat.loc["wind", "cell_cf_max"] * 100, 1)
    add("3.3 Little", "24 cells", "_Table_National.csv", "wind n_cells_top10pct", nat.loc["wind", "n_cells_top10pct"], 0)
    add("3.3 Little", "2,087", "_Table_National.csv", "wind capacity_top10pct_cells_MW", nat.loc["wind", "capacity_top10pct_cells_MW"], 0)
    add("3.3 Little", "3.8%", "_Table_National.csv", "wind capacity_top10pct_cells_pct", nat.loc["wind", "capacity_top10pct_cells_pct"], 1)
    add("3.3 Little", "0.90", "_Table_CapacityDensity_Sensitivity.csv", "wind stored factor 0.5 /1000", D("wind", "stored", 0.5, "capacity_MW") / 1e3, 2)
    add("3.3 Little", "2.69", "_Table_CapacityDensity_Sensitivity.csv", "wind stored factor 1.5 /1000", D("wind", "stored", 1.5, "capacity_MW") / 1e3, 2)
    add("3.2 Solar", "15.8", "_Table_CapacityDensity_Sensitivity.csv", "solar factor 0.5 /1000", D("solar", "stored", 0.5, "capacity_MW") / 1e3, 1)
    add("3.2 Solar", "47.5", "_Table_CapacityDensity_Sensitivity.csv", "solar factor 1.5 /1000", D("solar", "stored", 1.5, "capacity_MW") / 1e3, 1)

    # Solar resource
    for loc in ("Highlights", "Abstract", "3.2 Solar"):
        add(loc, "16.8", "_Table_National.csv", "solar cell_cf_min x100", nat.loc["solar", "cell_cf_min"] * 100, 1)
        add(loc, "19.8", "_Table_National.csv", "solar cell_cf_max x100", nat.loc["solar", "cell_cf_max"] * 100, 1)
    add("3.2 Solar", "18.4", "_Table_National.csv", "solar mean_cf_capweighted x100", nat.loc["solar", "mean_cf_capweighted"] * 100, 1)
    add("3.2 Solar", "17.6", "_Table_Regional.csv", "Mymensingh solar mean CF x100", reg.loc[("Mymensingh", "solar"), "mean_cf_capweighted"] * 100, 1)
    add("3.2 Solar", "19.2", "_Table_Regional.csv", "Rajshahi solar mean CF x100", reg.loc[("Rajshahi", "solar"), "mean_cf_capweighted"] * 100, 1)
    rs = reg.xs("solar", level="tech")
    add("3.2 Solar", "1.09", "_Table_Regional.csv", "max/min division solar CF", rs.mean_cf_capweighted.max() / rs.mean_cf_capweighted.min(), 2)
    add("3.2 Solar", "24 cells", "_Table_National.csv", "solar n_cells_top10pct", nat.loc["solar", "n_cells_top10pct"], 0)
    add("3.2 Solar", "3,088", "_Table_National.csv", "solar capacity_top10pct_cells_MW", nat.loc["solar", "capacity_top10pct_cells_MW"], 0)
    add("3.2 Solar", "9.7", "_Table_National.csv", "solar capacity_top10pct_cells_pct", nat.loc["solar", "capacity_top10pct_cells_pct"], 1)
    add("3.2 Solar", "25.0", "_Table_National.csv", "solar highest_month_cf (Apr) x100", nat.loc["solar", "highest_month_cf"] * 100, 1)
    add("3.2 Solar", "10.6", "_Table_National.csv", "solar lowest_month_cf (Aug) x100", nat.loc["solar", "lowest_month_cf"] * 100, 1)
    add("3.2 Solar", "9.3", "_Table_National.csv", "solar daily_cf_p10 x100", nat.loc["solar", "daily_cf_p10"] * 100, 1)
    add("3.2 Solar", "3.0", "_Table_National.csv", "solar daily_cf_min x100", nat.loc["solar", "daily_cf_min"] * 100, 1)
    add("3.2 Solar", "8 days", "_Table_National.csv", "solar longest_run_days_below_p10", nat.loc["solar", "longest_run_days_below_p10"], 0)
    add("3.2 Solar", "16 to 23", "_Table_National.csv", "solar longest_run_start/end day", float(f"{nat.loc['solar','longest_run_start'][-2:]}"), 0)
    # Wind time series
    add("3.3 Little", "3.0", "_Table_National.csv", "wind lowest_month_cf (Nov) x100", nat.loc["wind", "lowest_month_cf"] * 100, 1)
    add("3.3 Little", "34.7", "_Table_National.csv", "wind highest_month_cf (Jul) x100", nat.loc["wind", "highest_month_cf"] * 100, 1)
    add("3.3 Little", "1.7", "_Table_National.csv", "wind daily_cf_p10 x100", nat.loc["wind", "daily_cf_p10"] * 100, 1)
    add("3.3 Little", "0.32", "_Table_National.csv", "wind daily_cf_min x100", nat.loc["wind", "daily_cf_min"] * 100, 2)
    add("3.3 Little", "7 days", "_Table_National.csv", "wind longest_run_days_below_p10", nat.loc["wind", "longest_run_days_below_p10"], 0)
    add("3.3 Little", "13 to 19", "_Table_National.csv", "wind longest_run_start day", float(nat.loc["wind", "longest_run_start"][-2:]), 0)
    # Correlations
    add("3.4 Wind", "−0.18", "_Table_National.csv", "pearson_hourly", nat.loc["wind", "pearson_hourly_wind_solar"], 2)
    for loc in ("Abstract", "3.4 Wind"):
        add(loc, "−0.52", "_Table_National.csv", "pearson_daily", nat.loc["wind", "pearson_daily_wind_solar"], 2)
    add("3.4 Wind", "−0.52 monthly", "_Table_National.csv", "pearson_monthly", nat.loc["wind", "pearson_monthly_wind_solar"], 2)

    # Land concentration and Barisal
    for loc in ("Highlights", "Abstract", "5 Conclusions"):
        add(loc, "80", "_Table_Regional.csv", "Chittagong+Mymensingh solar share %", solar_share[["Chittagong", "Mymensingh"]].sum(), 0)
    add("3.1 Eligible", "80.4", "_Table_Regional.csv", "Chittagong+Mymensingh solar share %", solar_share[["Chittagong", "Mymensingh"]].sum(), 1)
    add("3.1 Eligible", "64.6", "_Table_Regional.csv", "Chittagong solar share %", solar_share["Chittagong"], 1)
    add("3.1 Eligible", "22.2", "_Table_Regional.csv", "Chittagong boundary share %", 100 * bnd["Chittagong"] / bnd.sum(), 1)
    for div, txt in (("Barisal", "0.29"), ("Rajshahi", "0.94"), ("Mymensingh", "32.6"), ("Chittagong", "45.5")):
        add("3.1 Eligible", txt, "_Table_Regional.csv", f"{div} solar eligible_share_pct", reg.loc[(div, "solar"), "eligible_share_pct"], 2 if txt.startswith("0") else 1)
    for loc in ("Highlights", "Abstract", "3.2 Solar"):
        pass
    add("Abstract", "0.29", "_Table_Regional.csv", "Barisal eligible share", reg.loc[("Barisal", "solar"), "eligible_share_pct"], 2)
    add("Abstract", "45.5", "_Table_Regional.csv", "Chittagong eligible share", reg.loc[("Chittagong", "solar"), "eligible_share_pct"], 1)
    for div, txt in (("Chittagong", "68.9"), ("Mymensingh", "35.6"), ("Rajshahi", "2.0"), ("Barisal", "1.2")):
        add("3.1 Eligible", txt, "_Table_Exclusion_Diagnostic.csv", f"{div} exclusion_areas pass_share_pct", exc.loc[(div, "exclusion_areas"), "pass_share_pct"], 1)
    others = [x for d, x in zip(reg.xs("solar", level="tech").index, excl5) if d != "Chittagong"]
    add("3.1 Eligible", "62%", "_Table_Exclusion_Diagnostic.csv", "min class-5 share excl. Chittagong", min(others), 0)
    add("3.1 Eligible", "91%", "_Table_Exclusion_Diagnostic.csv", "max class-5 share", max(others), 0)
    add("3.1 Eligible", "28.7", "_Table_Regional.csv", "Barisal solar eligible_area_km2", reg.loc[("Barisal", "solar"), "eligible_area_km2"], 1)
    add("3.1 Eligible", "9,828", "_Table_Regional.csv", "Barisal boundary_area_km2", bnd["Barisal"], 0)
    add("3.1 Eligible", "98.8", "_Table_Exclusion_Diagnostic.csv", "Barisal 100 - exclusion pass share", 100 - exc.loc[("Barisal", "exclusion_areas"), "pass_share_pct"], 1)
    add("3.1 Eligible", "85.1", "_Table_Exclusion_Diagnostic.csv", "Barisal exclusion class 5", cls("Barisal", "exclusion_areas", 5), 1)
    add("3.1 Eligible", "11.1", "_Table_Exclusion_Diagnostic.csv", "Barisal exclusion class 4", cls("Barisal", "exclusion_areas", 4), 1)
    add("3.1 Eligible", "25.2", "_Table_Exclusion_Diagnostic.csv", "Barisal land_cover pass_share_pct", exc.loc[("Barisal", "land_cover"), "pass_share_pct"], 1)
    add("3.1 Eligible", "68.5", "_Table_Exclusion_Diagnostic.csv", "Barisal land_cover class 10", cls("Barisal", "land_cover", 10), 1)

    # Weather-year: monthly screen (Table 3 and text)
    for y, row in ((2024, "0.561"), (2011, "0.595"), (2023, "1.326"), (2015, "1.358")):
        add("3.5 Weather", row, "weather_year/ranking_1995_2024.csv", f"{y} distance", wy.loc[y, "distance"], 3)
    for y in (2024, 2011, 2023, 2015):
        for col in ("z_ws100_ann", "z_ssrd_ann", "z_ssrd_ndjf", "z_t2m_ann"):
            add("3.5 Weather", fmt(wy.loc[y, col], 2, sign=True), "weather_year/ranking_1995_2024.csv", f"{y} {col}", wy.loc[y, col], 2, sign=True)
    # Weather-year: hourly shortlist
    add("3.5 Weather", "5.4%", "_Table_Hourly_WeatherYears.csv", "BGD 2024 wind_cf_ann x100", hn.loc[2024, "wind_cf_ann"] * 100, 1)
    add("3.5 Weather", "4.2%", "_Table_Hourly_WeatherYears.csv", "BGD other years min wind_cf_ann", hn_other.wind_cf_ann.min() * 100, 1)
    add("3.5 Weather", "4.8%", "_Table_Hourly_WeatherYears.csv", "BGD other years max wind_cf_ann", hn_other.wind_cf_ann.max() * 100, 1)
    add("3.5 Weather", "(18.4%)", "_Table_Hourly_WeatherYears.csv", "BGD 2024 solar_cf_ann", hn.loc[2024, "solar_cf_ann"] * 100, 1)
    add("3.5 Weather", "17.8%", "_Table_Hourly_WeatherYears.csv", "solar_cf_ann min", hn.solar_cf_ann.min() * 100, 1)
    add("3.5 Weather", "19.0%", "_Table_Hourly_WeatherYears.csv", "solar_cf_ann max", hn.solar_cf_ann.max() * 100, 1)
    add("3.5 Weather", "fourth", "_Table_Hourly_WeatherYears.csv", "2024 rank_shortlist", hn.loc[2024, "rank_shortlist"], 0)
    add("3.5 Weather", "0.56%", "_Table_Hourly_WeatherYears.csv", "wind_p10_daily min", hn.wind_p10_daily.min() * 100, 2)
    add("3.5 Weather", "0.78%", "_Table_Hourly_WeatherYears.csv", "wind_p10_daily max", hn.wind_p10_daily.max() * 100, 2)
    add("3.5 Weather", "8.9%", "_Table_Hourly_WeatherYears.csv", "solar_p10_daily min", hn.solar_p10_daily.min() * 100, 1)
    add("3.5 Weather", "11.1%", "_Table_Hourly_WeatherYears.csv", "solar_p10_daily max", hn.solar_p10_daily.max() * 100, 1)
    add("3.5 Weather", "21 to 37", "_Table_Hourly_WeatherYears.csv", "wind_longest_spell_d min (max=37)", hn.wind_longest_spell_d.min(), 0)
    add("3.5 Weather", "−0.31", "_Table_Hourly_WeatherYears.csv", "corr_daily max", hn.corr_daily_wind_solar.max(), 2)
    add("3.5 Weather", "−0.45", "_Table_Hourly_WeatherYears.csv", "corr_daily min", hn.corr_daily_wind_solar.min(), 2)
    div_rank = hw[hw["aggregate"] != "BGD"].groupby("year").apply(lambda g: (g.loc[g.wind_cf_ann.idxmax(), "aggregate"], g.loc[g.wind_cf_ann.idxmin(), "aggregate"]))
    add("3.5 Weather", "Barisal had the highest and Sylhet the lowest", "_Table_Hourly_WeatherYears.csv",
        "BD-01 max and BD-08 min wind_cf_ann in every year (1 = true)", float(all(v == ("BD-01", "BD-08") for v in div_rank)), 0)
    # Weather-year: full-model sensitivity
    pct = lambda y, t, b: S(y, t, b, "annual_energy_GWh_pct_vs_2024")
    for loc in ("Abstract", "3.5 Weather"):
        add(loc, "0.7%", "_Table_WeatherYear_Sensitivity.csv", "PV energy 2020 vs 2024 (abs)", -pct(2020, "solar", "stored"), 1)
    for loc in ("Highlights", "Abstract", "3.5 Weather", "4.3 What", "5 Conclusions"):
        add(loc, "3.5%", "_Table_WeatherYear_Sensitivity.csv", "PV energy 2015 vs 2024 (abs)", -pct(2015, "solar", "stored"), 1)
    for loc in ("Abstract", "3.5 Weather"):
        add(loc, "24", "_Table_WeatherYear_Sensitivity.csv", "wind stored capacity 2020 vs 2024 (abs)", -S(2020, "wind", "stored", "capacity_MW_pct_vs_2024"), 0)
    add("3.5 Weather", "24.2%", "_Table_WeatherYear_Sensitivity.csv", "wind stored capacity 2020 vs 2024 (abs)", -S(2020, "wind", "stored", "capacity_MW_pct_vs_2024"), 1)
    for loc in ("Abstract", "3.5 Weather"):
        add(loc, "3.8%", "_Table_WeatherYear_Sensitivity.csv", "wind stored capacity 2015 vs 2024", S(2015, "wind", "stored", "capacity_MW_pct_vs_2024"), 1)
    add("3.5 Weather", "1.36", "_Table_WeatherYear_Sensitivity.csv", "wind stored 2020 capacity /1000", S(2020, "wind", "stored", "capacity_MW") / 1e3, 2)
    add("3.5 Weather", "1.86", "_Table_WeatherYear_Sensitivity.csv", "wind stored 2015 capacity /1000", S(2015, "wind", "stored", "capacity_MW") / 1e3, 2)
    add("3.5 Weather", "8.2% (2015)", "_Table_WeatherYear_Sensitivity.csv", "PV P10 2015", S(2015, "solar", "stored", "daily_cf_p10") * 100, 1)
    add("3.5 Weather", "10.5% (2020)", "_Table_WeatherYear_Sensitivity.csv", "PV P10 2020", S(2020, "solar", "stored", "daily_cf_p10") * 100, 1)
    add("3.5 Weather", "−23.3%", "_Table_WeatherYear_Sensitivity.csv", "wind stored energy 2020 vs 2024", pct(2020, "wind", "stored"), 1)
    add("3.5 Weather", "+8.3%", "_Table_WeatherYear_Sensitivity.csv", "wind stored energy 2015 vs 2024", pct(2015, "wind", "stored"), 1, sign=True)
    add("3.5 Weather", "−2.1%", "_Table_WeatherYear_Sensitivity.csv", "wind unfiltered energy 2020 vs 2024", pct(2020, "wind", "unfiltered"), 1)
    add("3.5 Weather", "+1.2%", "_Table_WeatherYear_Sensitivity.csv", "wind unfiltered energy 2015 vs 2024", pct(2015, "wind", "unfiltered"), 1, sign=True)
    add("4.3 What", "2.5%", "_Table_WeatherYear_Sensitivity.csv", "wind stored P10 2020", S(2020, "wind", "stored", "daily_cf_p10") * 100, 1)
    add("4.3 What", "1.6%", "_Table_WeatherYear_Sensitivity.csv", "wind stored P10 2015", S(2015, "wind", "stored", "daily_cf_p10") * 100, 1)
    add("4.3 What", "1.7%", "_Table_National.csv", "wind daily_cf_p10 2024", nat.loc["wind", "daily_cf_p10"] * 100, 1)
    add("4.3 What", "24%", "_Table_WeatherYear_Sensitivity.csv", "wind stored capacity 2020 vs 2024 (abs)", -S(2020, "wind", "stored", "capacity_MW_pct_vs_2024"), 0)
    add("5 Conclusions", "24%", "_Table_WeatherYear_Sensitivity.csv", "wind stored capacity 2020 vs 2024 (abs)", -S(2020, "wind", "stored", "capacity_MW_pct_vs_2024"), 0)
    add("2.2 Weather", "8,784", "_Table_WeatherYear_Sensitivity.csv", "hours 2024", S(2024, "solar", "stored", "hours"), 0)
    add("2.2 Weather", "8,760", "_Table_WeatherYear_Sensitivity.csv", "hours 2015", S(2015, "solar", "stored", "hours"), 0)

    # Table 4 rows (national sensitivity) -- every cell
    for y in (2024, 2020, 2015):
        for t, b, lab in (("solar", "stored", "PV"), ("wind", "stored", "Wind, CF ≥ 15%"), ("wind", "unfiltered", "Wind, all eligible land")):
            p10d = 2 if b == "unfiltered" else 1
            cells = [fmt(S(y, t, b, "capacity_MW"), 0), fmt(S(y, t, b, "mean_cf_capweighted") * 100, 1),
                     fmt(S(y, t, b, "annual_energy_GWh"), 0),
                     "0.0" if y == 2024 else fmt(pct(y, t, b), 1, sign=True).replace("−", "−"),
                     fmt(S(y, t, b, "daily_cf_p10") * 100, p10d)]
            if y != 2024 and cells[3].startswith("+") is False:
                pass
            add("3.5 Weather", f"| {lab} | {y} | " + " | ".join(cells) + " |", "_Table_WeatherYear_Sensitivity.csv",
                f"Table 4 row {lab} {y}", 0, 0, raw=True)
    # Table 2 rows -- every cell
    for div in list(reg.xs("solar", level="tech").index):
        s_, w_ = reg.loc[(div, "solar")], reg.loc[(div, "wind")]
        wcf = "–" if w_.capacity_MW == 0 else fmt(w_.mean_cf_capweighted * 100, 1)
        row = (f"| {div} | {fmt(s_.eligible_area_km2, 0)} | {s_.eligible_share_pct:.2f} | {fmt(s_.capacity_MW, 0)} | "
               f"{s_.mean_cf_capweighted * 100:.1f} | {fmt(s_.annual_energy_GWh, 0)} | {fmt(w_.capacity_MW, 0)} | {wcf} | "
               f"{fmt(w_.annual_energy_GWh, 0)} | {fmt(w_.capacity_unfiltered_MW, 0)} | {s_.mean_grid_distance_km_capweighted:.1f} |")
        add("3.1 Eligible", row, "_Table_Regional.csv", f"Table 2 row {div}", 0, 0, raw=True)
    s_, w_ = nat.loc["solar"], nat.loc["wind"]
    row = (f"| **Bangladesh** | **{fmt(s_.eligible_area_km2, 0)}** | **{s_.eligible_share_pct:.2f}** | **{fmt(s_.capacity_MW, 0)}** | "
           f"**{s_.mean_cf_capweighted * 100:.1f}** | **{fmt(s_.annual_energy_GWh, 0)}** | **{fmt(w_.capacity_MW, 0)}** | "
           f"**{w_.mean_cf_capweighted * 100:.1f}** | **{fmt(w_.annual_energy_GWh, 0)}** | **{fmt(w_.capacity_unfiltered_MW, 0)}** | |")
    add("3.1 Eligible", row, "_Table_National.csv", "Table 2 national row", 0, 0, raw=True)
    # Table 1 rows
    for _, c in cov.iterrows():
        row = f"| {c.region} | {c.division} | {fmt(bnd[c.division], 0)} | {c.n_cells} | {'yes' if c.solar_outputs else 'no'} | {'yes' if c.wind_outputs else 'no'} |"
        add("2.1 Study", row, "_Table_Coverage.csv; _Table_Regional.csv", f"Table 1 row {c.region}", 0, 0, raw=True)

    # Configuration values and policy/cost numbers (Discussion 4.5, from Table_Policy_Cost.csv)
    for loc, txt, desc in (("2.3 Land", "1.45", "solar density"), ("2.3 Land", "2.50", "wind density")):
        f = "solar" if "solar" in desc else "wind"
        add(loc, txt, "_Table_CapacityDensity_Sensitivity.csv", f"{desc} at factor 1.0", D(f, "stored", 1.0, "density_MW_per_km2"), 2)
    for _, p in pol.iterrows():
        q = str(p.value)
        q = {"1563": "1,563", "2344": "2,344"}.get(q, q)
        add("4.5 Policy", q, "_Table_Policy_Cost.csv", f"{p.quantity} [{p.source_key}]", float(p.value), len(q.split(".")[1]) if "." in q else 0, comma=True)
    return C


def main() -> None:
    manifest()
    md = (VER / f"{STEM}.md").read_text()
    rows, fails = [], 0
    for loc, quoted, src, desc, value, d, kw in checks():
        text = section(md, loc)
        if kw.get("raw"):
            recomputed, ok_val = quoted, True
        else:
            recomputed = fmt(value, max(d, 0), sign=kw.get("sign", False)) if d >= 0 else fmt(round(value, d), 0)
            num = re.sub(r"[^0-9.,+−]", "", quoted.split()[0] if quoted[0].isdigit() or quoted[0] in "−+(" else quoted)
            num = num.strip("()%")
            if quoted == "fourth":
                ok_val = int(value) == 4
            elif quoted.startswith("Barisal had"):
                ok_val = value == 1
            else:
                ok_val = num == recomputed or num == recomputed.replace(",", "")
        ok_txt = quoted in text
        ok = ok_val and ok_txt
        fails += not ok
        rows.append({"text_location": loc, "quoted_value": quoted, "source_csv": src, "column_row": desc,
                     "recomputed_value": recomputed if not kw.get("raw") else "row rebuilt from CSV",
                     "value_match": ok_val, "found_in_text": ok_txt, "result": "pass" if ok else "FAIL"})
    out = pd.DataFrame(rows)
    out.to_csv(VER / f"{STEM}_Checks.csv", index=False)
    print(out[out.result != "pass"].to_string() if fails else f"all {len(out)} checks pass")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

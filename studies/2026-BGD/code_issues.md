# Code issues found during the Bangladesh study

Register of code/output issues seen in BGD runs. No existing debt register was found
in the repository, so this file holds them. Status `open` means not fixed.

| # | Found | Issue | Where to look | Status |
|---|---|---|---|---|
| 1 | 2026-12-05 | Wind `CF_low: 0.15` was not applied: no code read `CF_low`/`CF_high` (only the old GWA `filter_GWA_cells` path used them, as an exclusion). | `src/RESource/cf_filter.py:44`, called at `src/RESource/RESources.py:603`; opt-in `apply_CF_filter: true` (BGD only); unfiltered capacity kept in `potential_capacity_wind_unfiltered`; test `tests/test_cf_filter.py` | fixed (BD-02 wind: 35 247 -> 1 243 MW) |
| 2 | 2026-12-05 | `resource-cutout-multiyear` created empty `results/<Country>/<region>/baseline_<year>_<date>/` (and `vis/...`) folders via `AttributesParser.__post_init__`. 42 empty folders from 2026-12-05 left in place for the user. | `src/RESource/cutout_multiyear.py:147,176` calls `src/RESource/run_dirs.py:15`; tests `tests/test_run_dirs.py`, `tests/test_cutout_multiyear.py::test_run_leaves_no_new_empty_run_folders` | fixed |
| 3 | 2026-12-05 | `resource` exits 0 when every job fails. Code already returns 1 (`src/RESource/cli.py:687`, also at HEAD); BD-02 run at 08:42 exited 1. The 0 seen earlier came from the calling shell, not `resource`. | `tests/test_cli_exit_code.py` | fixed (test added; no code change) |
| 4 | 2026-12-05 | LCOE unit label `MWH/USD`; solar cost year 2022 vs wind 2024 (hard-coded). | label: `src/RESource/units.py:16` (`USD/MWh`, test `tests/test_units_labels.py`); cost year: `src/RESource/atb.py:238,294` `resource_specs.<tech>.cost_year` (defaults 2022/2024 unchanged for CAN/WB6), BGD set to 2024 for both (user decision) | fixed |
| 5 | 2026-12-05 | atlite/RESource versions, git state and turbine model not recorded. | `src/RESource/provenance.py:31`, written at `src/RESource/RESources.py:221` to HDF5 `_meta` (`software`, `turbine_wind`); test `tests/test_provenance.py` | fixed |
| 6 | 2026-12-05 | Overpass API failed for BD-02 (non-JSON error page, `JSONDecodeError`). | `src/RESource/osm.py` | fixed: `infrastructure.OSM.source: pbf` (docs/source/notes/osm_local_extract.md) |

## (f) Stored run config ignores `--year` override — OPEN (found 2026-12-05)
Runs `baseline_{2020,2015}_20261205` store `weather_year: 2024` in their saved config, but their
timeseries cover 2020 and 2015 (checked in BD-02 `/timeseries/solar` index). Results are correct;
provenance record is wrong. Fix: write the effective weather year into the stored config / `_meta`.

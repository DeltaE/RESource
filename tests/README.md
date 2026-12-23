# RESource test suite

This guide explains what each test file protects, using small "toy" inputs where
that helps. RESource results feed planning decisions, so the tests do more than
check that the code runs. They pin units, coordinate reference systems (CRS),
identifiers, config contracts and how data is stored.

## Running

```bash
uv sync --locked --all-extras
uv run pytest                         # whole suite (about 25 s, no network)
uv run pytest tests/test_score_lcoe.py -v
uv run pytest -k snapshot             # select by name
uv run pytest --cov=RESource --cov-report=term-missing
```

No test downloads data or needs credentials. Tests that read real pipeline outputs
from `results/` **skip with a reason that names the missing file** when those
outputs are absent or incomplete.

## Conventions

| Convention | Meaning |
|---|---|
| **Toy** | A 1–6 row input whose expected output can be worked out by hand. The test docstring shows the arithmetic. |
| **Pinned** | Current behaviour that may be surprising (for example, a units inconsistency). The test fixes it in place so that any change is deliberate. Maintainers track each one as an open question. |
| `xfail(strict=True)` | A known defect. The test states the *correct* behaviour and is expected to fail. When someone fixes the defect, the test starts passing, and pytest reports that as an error until the `xfail` marker is removed. Known defects therefore stay visible and can't be fixed by accident without anyone noticing. |
| Snapshot | A reviewed JSON copy of a resolved config (`fixtures/config_snapshots/`). Any change shows up as a key-by-key diff. |
| `tmp_path` | Every test that writes files works in pytest's temporary directory, never in `data/` or `results/`. |

Ignored folders: `tests/_pending_deletion/` holds superseded tests that git
ignores. They wait for a maintainer decision and are not collected
(`norecursedirs` in `pyproject.toml`).

## Catalogue

### Science and numerical core

| File | What it guarantees | Toy example |
|---|---|---|
| `test_score_lcoe.py` | Capital recovery factor (CRF), the grid-cost variants and per-cell LCOE in `score.py` | 1 MW at CF 0.5 gives 4380 MWh/yr. 1 M$ capex × CRF 0.1 gives **22.83 $/MWh**. Adding FOM 0.02 M$/MW/yr and VOM 1 $/MWh gives 28.40. CF 0 returns the sentinel 999999. CRF(7 %, 25 yr) = 0.0858, and CRF(0 %, 20 yr) = 1/20. |
| `test_units_labels.py` | The LCOE unit label (`UNITS["p_lcoe"]`) is USD/MWh, matching `score.py` | — |
| `test_capacity_metrics.py` | Land availability from atlite becomes developable km² of the clipped piece, then MW, then sums per admin unit with GW and % columns | A 100 km² ERA5 cell has a 40 km² piece on our side of a border. atlite's 0.2 means 20 km² developable, which is **50 %** of the piece. 1500 MW gives 1.5 GW. |
| `test_windspeed.py` | ERA5 wind is rescaled so its mean equals the GWA mean while keeping the hourly shape. GWA pixel lookup picks the nearest pixel. | Hours [2, 4, 6, 8] (mean 5) with a GWA mean of 7.5 give [3, 6, 9, 12]. |
| `test_cluster_k_and_timezone.py` | How K is chosen (elbow tolerance) and UTC → local time for hourly profiles | Three LCOE groups at 40/80/120 $/MWh give K = 3. 08:00 UTC is 00:00 in Vancouver. |
| `test_cf_filter.py` | The wind CF_low/CF_high filter sets capacity to 0 outside the band and keeps the raw value. The filter is opt-in and idempotent. | Band 0.15–1.0 on capacities [5, 6, 7, 8] gives [0, 6, 7, 0]. `potential_capacity_wind_unfiltered` keeps [5, 6, 7, 8], and re-filtering starts from those values. |
| `test_system_losses.py` | `system_losses` scales every hour and the mean, for wind and solar. A percentage, a negative or a non-number is rejected. A value of 0 keeps existing stores current. | Hours [1.0, 0.5, 0.0] with losses of 0.2 give [0.8, 0.4, 0.0]. |
| `test_capacity_haircut_application.py` | Capacity haircuts are applied exactly once (store and dashboard). Stale data is flagged and never partly adjusted. | Applying solar 0.8 **twice** to [100, 50] MW still gives [80, 40]. The raw `cells` table is unchanged; adjusted values go to `capacity_haircuts/`. |
| `test_cluster_ids.py` | Cell ID format `{Region}_{x}_{y}` and its side effects. Spatial K-means labels are 1-based, deterministic, and k is capped at the number of rows. | `('British Columbia', -123.5, 49.25)` gives `BritishColumbia_-123.5_49.25`. Two groups of 3 points 10° apart with k=2 give two clean clusters. |
| `test_cost_bands.py` | Capacity cost bands (`RESource.cost_bands.capacity_bands`): a supply curve is cut into k = min(max_bands, ⌊total ÷ minimum⌋) bands of near-equal capacity; indivisible units (e.g. ERA5 cells made of several pieces) stay whole; bands under the minimum merge into the neighbour of closer cost; a total under the minimum gives no band; bad inputs are rejected | Ten units of 100 MW at ten costs give five bands of 200 MW (100 MW minimum, at most five bands). Units of 300, 50 and 300 MW at 10, 20 and 30 USD/MWh give bands [1, 1, 2]: the 50 MW middle band is under the 100 MW minimum and joins the cheaper neighbour on a tie. |
| `test_dash_cluster_profiles.py` | Dashboard cluster profiles follow the cluster settings and capacity weights, combine stores only when their hours match, and leave missing values out of hourly weights | — |
| `test_workflow_clustering.py` | Clustering runs only when requested, and the CLI and multi-year runs pass that choice through | — |
| `test_atb_cost_year.py` | The NREL ATB cost year comes from config, defaults to the previous behaviour, and must be an integer | — |
| `test_land_analytics.py`, `test_dash_land_analytics.py` | Land-class images count only valid pixels inside the boundary. The land version changes when config or region changes. | — |
| `test_grid_routing.py` | Least-cost grid routes go around barriers and high-friction land, slope and tap costs move the connection point, and voltages are read correctly | — |
| `test_routing_step.py` | Routing set in the config: barriers, buffers and overlays act as declared, a region override applies only there, missing layers stop the run, and existing store tables are unchanged | A cell 10 km from the substation routes 10 km. A wall with one gap 5 rows up gives 10√2 = **14.14 km**. |
| `test_routing_audit.py` | The routing audit prices stored routes like the router does, and finds planted errors: wrong cost, length or target, a crossed barrier, a gap, a missing line | A 4 km route with its last two pixels at factor 5 costs 1 + 1 + 3 + 5 = 10 km |
| `test_implied_capex.py` | The capital cost implied by a tariff inverts the screening LCOE | — |
| `test_model_costs.py` | Annualised costs in the cluster export: capital recovery factor, per-mile to per-km conversion, small clusters dropped, no currency invented in the metadata | — |
| `test_audit_reality.py` | Reality checks: plants in excluded cells are flagged, road distance and grid capacity are read with units and time zones, and files without a CRS are refused | — |
| `test_audit_tenures.py` | The share of a cell under Crown land tenures counts overlapping tenures once | Two tenures covering 0–500 m and 250–750 m of a 1 km² cell give a share of **0.75**. |

### Weather (ERA5)

| File | What it guarantees | Toy example |
|---|---|---|
| `test_era5_sources.py` | ERA5 sources are tried in the listed order (`era5-edh` = Earth Data Hub, `era5` = CDS). A fallback always warns and never mixes two sources in one file. A single name allows no fallback, and the key-loading order is fixed. | `module: [era5-edh, era5]` with no key warns and uses CDS. |
| `test_era5_retry.py` | Temporary CDS queue-limit errors are retried. Invalid requests are not. | — |
| `test_cutout_multiyear.py` | Multi-year cutout manifest: hour counts handle leap years, and the manifest is written atomically | `expected_hours(2016)` = 8784 and `expected_hours(2017)` = 8760. |
| `test_weather_drought.py` | Drought detection drops incomplete days, never bridges a gap of missing days, and uses a separate threshold for each month | Daily values [1, 1, NaN, 1, 1, 10, 10, 10] give two 2-day events, not one 5-day event. |
| `test_weather_map.py` | Annual maps: circular mean for wind direction, NaN handling, fixed colour scales | — |
| `test_cutout_time_axis.py` | A cached cutout whose hours don't match the region's UTC window is rejected | — |
| `test_cutout_prepared.py` | A complete cutout is recognised as prepared whatever the pandas text type or feature order, and one with a missing feature is not | — |
| `test_era5_windspeed_cells.py` | Each cell gets the mean wind speed of its own ERA5 pixel, and a cell off the grid gets NaN | — |
| `test_climate_projection.py` | Climate-model change factors: monthly ratios, members without data dropped, corner cases chosen from the ensemble, only wind is scaled | Annual changes of −3, −1, 0, 1 and 4 % give low, mid and high members at −3, 0 and 4 %. |

### Data inputs and storage

| File | What it guarantees | Toy example |
|---|---|---|
| `test_hdf5_datahandler.py` | Results-store round trips, CRS kept, merge-on-update semantics, all geometry columns rebuilt, metadata | Store `cf=[0.2,0.3]` for rows a, b, then save `cf=[0.7,0.5]` for rows b, c. The result is a=0.2, b=0.7, c=0.5. A UTM 10N layer reads back as EPSG:32610. |
| `test_provenance.py` | Each run records software versions, git state and the turbine model in the store `_meta`; outside git the git fields are empty | — |
| `test_region_rules.py` | `region_overrides` and layer `regions` change only the named region, reach the parser, the step cache, the provenance and the CLI, and wrong codes are rejected | Base appends one rule and the scenario another: the region gets both. |
| `test_step_cache.py` | A pipeline step is skipped only if its config keys are unchanged **and** its output is in the store | Changing the grid resolution from 0.25 to 0.1 forces `grid_cells` to rerun. Toggling a plot-only option doesn't. |
| `test_grid_distance.py` | Cell-to-grid distances are geodesic, and the connection point lies on the nearest line | 1° of longitude is 111.3 km at the equator, 102.0 km at Dhaka, 73.1 km at 49°N and 55.8 km at 60°N. |
| `test_lands_helpers.py` | Vector buffers, conversion of class rasters to uint8 (nodata → 255) and sampling classes at points | A 1 km square with a 100 m buffer covers 1.4314 km². int16 nodata −9999 becomes 255, not class 241. |
| `test_utility_helpers.py` | Cell and site IDs, path creation, pickle and JSON round trips, duration format | Regions [A, B, A] give site IDs A_1, A_2, B_1. |
| `test_raster_store.py` | Rasters stored in HDF5 keep their CRS, transform and values | — |
| `test_existing_plants.py` | Existing-plant lists: names are normalised and empty cells stay empty; unusable rows are rejected with their CSV line number; each store gets only its own region's plants, the table is replaced (or removed for an empty selection) with its source recorded; the CLI reports plants outside the boundary; the dashboard summary reads the table when present | — |
| `test_dash_browser_reader.py` | The dashboard's HDF5 reader (no PyTables) returns exactly what `pandas.read_hdf` returns | — |
| `test_download_utility.py` | Downloads are atomic and skipped when the file exists. Active configs keep custom layers under `data/downloaded_data/custom_land_layers/`. | — |
| `test_gaez_temporary_storage.py`, `test_gwa_temporary_storage.py`, `test_gadm_storage.py` | Source files are kept, extracted global rasters are temporary, and nothing is created until it is needed. Clipping keeps valid zeros and masks cells outside the boundary. | — |
| `test_raster_clip_output.py` | Clipped rasters can be written to a separate output directory. Clipping requires a projected CRS and reprojects to the requested regional CRS (regression for the land-cover projection bug). | — |
| `test_boundary_remove_areas.py` | `remove_areas` takes wrongly assigned areas out of a region and leaves the rest unchanged. A missing file, or areas that don't overlap the region, stop the run. | Removing two islands from three regions leaves mainland and coast. |
| `test_osm_pbf.py` | OSM tags are read from a local `.pbf` with exact value matching and boundary clipping | — |
| `test_coders_fallback.py` | Grid nodes: when CODERS credentials or the API are unavailable, the code falls back to OSM. Distances are in km. | Half a degree due south near the equator is 55.29 km. |
| `test_store_locations.py` | Stores are found under `results/` first, then in legacy locations | — |
| `test_assets.py` | Packaged legends and mappings exist and can't be addressed with path traversal | `legend_file("../secret.csv")` raises `ValueError`. |
| `test_gwa_fallback.py` | A cell sliver smaller than one GWA pixel takes the value at its representative point | — |
| `test_gwa_mapping_bounds.py` | Preselecting wind-atlas pixels by bounding box gives exactly the same cell means, including pixels on a cell edge | — |
| `test_custom_land_layers.py` | Land layers set in the config: tiles, archives, reclassification, flags and buffers | — |
| `test_data_manifest.py` | The per-run data manifest lists the files used and what depends on them | — |

### Configuration contract

| File | What it guarantees | Toy example |
|---|---|---|
| `test_config_inheritance.py` | `extends:` deep-merges mappings, replaces lists (or appends with `$append`), rejects typos and cycles. **Every scenario matches its reviewed snapshot.** | Base `tags: [base]` plus scenario `tags: [policy]` gives `[policy]`. A `Scenairo:` key is rejected. |
| `test_validate_environment.py` | The minimal CLI parse works, and CODERS credentials are optional and stored locally | — |

### CLI, reporting, notebooks and packaging

| File | What it guarantees |
|---|---|
| `test_cli_logging.py`, `test_cli_exit_code.py` | Verbose and config-inspection flags exist. Logs keep the full error text. The exit code is non-zero if any job fails. |
| `test_timing_report.py` | Run timing lists only the slow steps plus the total |
| `test_reporting.py` | Scenario discovery picks the latest run. The on-disk BC report smoke test runs only when that run is complete. |
| `test_run_configurator.py` | The standalone HTML command builder |
| `test_run_dirs.py` | Tools that write no results leave no empty run folders; existing or non-empty folders are kept |
| `test_plot_style.py` | Plot theme: defaults, config precedence, unknown palettes rejected, solar and wind stay distinct under colour-vision deficiency, sequential maps have monotonic lightness; the wind-turbine map marker stands on its point and is one outline |
| `test_dash_publication_export.py` | Dashboard figure exports are self-contained and include legends and map layers |
| `test_study_output.py` | Study outputs are isolated per run and names can't escape the output folder |
| `test_get_root.py` | The workspace root is found in a RESource checkout and in a study repository with `models/RESource` |
| `test_render_citations.py` | Study-note citations render as numbered Vancouver links in order of first citation, re-runs are stable (ranges read back from hidden keys), and locators or unknown keys are rejected |
| `test_notebooks.py` | Notebooks that git can see live in `notebooks/`, are valid JSON with at least one cell, and workflow notebooks don't use `sys.path` or `%cd` hacks |
| `test_google_drive.py` | Mounted-Drive lookups refuse ambiguous names and paths outside the mount |
| `test_hello_world.py` | Package metadata and entry points are installed |
| `test_dash_logo.py` | The Dash logos are the same files as the website's, and the page can crop them | — |
| `test_dash_quality.py` | The Quality tab flags impossible values and existing plants in unlikely cells |
| `test_layer_stack.py` | The oblique layer-stack figure keeps rasters and vectors aligned and north correct |
| `test_pack_figures.py` | Figures for an exported pack are written without a store |
| `test_zotero_sync.py` | DOIs are extracted, normalised and matched to library items |

## Config snapshots: reviewing an intentional change

`test_scenario_matches_reviewed_snapshot` fails with a list of the keys that changed:

```
config/CAN/scenarios/baseline.yaml drifted from CAN__baseline.json:
  weather.cutout.module: 'era5' -> 'era5-edh'
```

If the change is intended:

```bash
RESOURCE_UPDATE_CONFIG_SNAPSHOTS=1 uv run pytest tests/test_config_inheritance.py
git diff tests/fixtures/config_snapshots/   # review, then commit with the config change
```

A new scenario file fails `test_every_scenario_has_a_snapshot` until it has a
snapshot.

<!-- website:private-start (maintainer-only; not published on the docs site) -->
## Fixed with regression tests (2026-12-05)

| Defect | Effect before the fix | Test |
|---|---|---|
| CRF at r = 0 | Raised ZeroDivisionError; the result is now 1/N | `test_crf_zero_discount_rate_limit_is_one_over_n` |
| HDF5 CRS | Every geometry read back as EPSG:4326; the CRS is now stored with the table (old stores still read as 4326) | `test_projected_crs_survives_round_trip` |
| `to_store` without `force_update` | Changed values in existing columns were silently dropped; the new values now win | `test_update_without_force_overwrites_existing_columns` |
| `from_store` | Only the first geometry column was rebuilt, and reading the `timeseries` key returned `None` | `test_every_geometry_column_is_rebuilt`, `test_timeseries_key_returns_data` |
| VOM/FOM unit labels | VOM was labelled M$/MW; it is now M$/MWh. FOM is now M$/MW/yr. | `test_om_unit_labels_match_score_maths` |
| Grid distance | degrees × 111.32 overstated east–west distances by up to 1/cos(lat), about 1.5–2× in BC | `test_grid_distance.py` |
| uint8 class rasters | Nodata and codes above 255 wrapped into valid class codes | `test_nodata_becomes_255_not_a_valid_class` |
| GWA pixel lookup (`windspeed.get_speed`) | Returned the pixel one row south, and raised IndexError on the southern edge | `test_get_speed_nearest_pixel` |
| `windspeed.get_XY` | A point off the grid fell back to index 0, reading another cell's wind | `test_get_xy_rejects_point_off_grid` |
| `build_region_aggregated_capacity` | A store without `cells` crashed instead of being skipped | `test_region_aggregation_skips_store_without_cells` |
| `assign_raster_class_to_points` | Points outside the raster took the edge class, and the call crashed without its "optional" arguments | `test_point_outside_raster_or_on_nodata_gets_no_class` |

## Open questions for maintainers

These behaviours are pinned by tests. Changing them affects results, so each needs a
decision rather than a quiet code edit.

1. **`tx_line_rebuild_cost` is M$/km** (confirmed). The LCOE path
   (`calculate_total_cost_smooth_scaling`) adds it **once**, not × distance, while the
   tiered `calculate_total_cost` multiplies it by distance.
   (`test_tx_rebuild_cost_is_lump_sum_in_smooth_but_per_km_in_tiered`)
2. **The debug LCOE breakdown** (`calculate_score_debug`) recomputes grid cost
   without the power-law scaling above 100 MW, so for large sites it reports a
   different LCOE from `calculate_score`.
3. **ATB VOM conversion.** `_get_atb_value` divides every ATB value by 1e3. That is
   right for $/kW → M$/MW, but ATB VOM is reported in $/MWh, which would need 1e6 to
   reach M$/MWh. All current configs set `vom: None`, so VOM is 0 today.
4. **Optimal K.** The tolerance is a fraction of the *sum* of WCSS over k = 1..max_k
   (max_k is fixed at 15). If no k meets it, the function returns `None` and the
   caller drops that region from clustering with only a warning.
   (`test_threshold_depends_on_max_k_and_may_be_unmet`)
5. **Duplicate cell IDs.** `utility.assign_cell_id` keeps only the first row when a
   region has two pieces at the same x, y, so the second piece's area is lost.
   `cluster.assign_cluster_id` keeps duplicates. Both remove spaces from region names
   in the caller's frame.
6. **`windspeed.py` vs `wind.py`.** `wind.py` holds an untested duplicate of
   `get_speed` that still has the one-row-south bug. The production path calls
   `windspeed.py`.
7. **`__fix_timezone__`** returns a timezone-aware index. Its last line
   (`tz_localize(None)`) is discarded, so the docstring's "without timezone metadata"
   is not what happens.

<!-- website:private-end -->
## Adding a test

- Put it next to the module it covers (`test_<module>.py`) and use `tmp_path` for files.
- Give it a docstring with the toy input and the expected result worked out by hand.
- Don't use the network, credentials or `results/`. If a test must read real outputs,
  skip it with a reason that names the exact missing path.
- Use `xfail(strict=True)` for a known defect rather than leaving the test out.
- Update this catalogue.

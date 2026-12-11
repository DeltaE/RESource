# Changelog

Release notes for RESource, newest first. Each entry is meant to be used as the notes
of the GitHub release with the same tag.

## beta_v2.1.0 (tag moved to 00c03ad on 2026-12-11)

Changes since `beta_v2.0.0`.

### Fixes
- **Land-cover clipping projection (critical).** `lands.clip_to_boundary_and_resample_raster` now clips rasters in the regional CRS taken from the configuration. Previously they could be clipped in the British Columbia projection (EPSG:3005), which gave wrong land availability outside BC. Regional runs made with earlier versions outside BC should be rerun. The fix is covered by a regression test (`tests/test_raster_clip_output.py`).
- **Dash.** Fixed cluster profiles in the combined (multi-region) view and in the Cluster tab, and fixed the Cluster tab in light mode.

### New
- **Capacity-factor range filter** (`cf_filter`). Cells outside `CF_low`/`CF_high` are kept, and their capacity is set from the configured range; previously they were dropped.
- **Offline OpenStreetMap reader** (`osm_pbf`). Reads tagged features from a local `.osm.pbf`/`.osm` extract as an alternative to the Overpass API, with no new dependency.
- **Run provenance** (`provenance`). Software and model provenance is recorded in each run's HDF5 `_meta` group.
- **Weather analytics** (`analytics/weather_drought`, `weather_map`, `weather_report`). Area-weighted ERA5 weather-resource drought analysis, maps and reports.
- **Run-directory clean-up** (`run_dirs`). Removes empty result folders created by tools that do not write results, such as `resource-cutout-multiyear`.
- **Bundled legends** for CORINE Land Cover 2018, GAEZ (exclusion areas, land cover, terrain) and the Canadian land-cover and protected-area layers.
- **Dash.** Adds a k-sweep in the cluster explorer and a publication PNG/SVG export.
- **Capacity cost bands** (`cost_bands.capacity_bands`). Groups cells, sorted by screening LCOE, into up to *k* bands of near-equal capacity with a minimum size per band, as an alternative to clusters defined by cell counts.
- **Existing plants** (`existing_plants`, `python -m RESource.existing_plants`). Reads a checked CSV of built plants and writes each region's plants to the store table `existing_plants`, with the source CSV path and SHA-256 recorded. The data serves as reference evidence only; nothing is sized, costed or clustered from it. The dash draws the plants as technology glyphs, with legend entries and toggles.
- **Numbered citations** (`citations`). Renders pandoc citations in a study note as numbered Vancouver links and a reference list. The Elsevier Vancouver CSL style ships as a package asset, with its CC BY-SA 3.0 notice.
- **Study outputs** (`study.create_study_output`). Notebook figures go to `notebooks/<study>/outputs/`, which is git-ignored, together with an `images.md` of filled-in captions.
- **Plot style.** `plot_style.turbine_marker` gives a wind turbine glyph for wind farms on maps.

### Changed
- **Output locations.** `results/` now holds workflow outputs only. Run logs are written to `logs/` instead of `results/logs/`, and the default manifest path of `resource-cutout-multiyear` is now `studies/_shared/manifests/era5_cutouts/`.
- **Units.** Unit labels are read from the packaged `assets/units.csv`, and the package no longer writes a copy to `data/units.csv`. `assets/units.csv` and `assets/csl/*.csl` are now shipped as package data.

### Tests
- The test suite has been expanded, adding tests for grid distance, screening LCOE, the HDF5 data handler, the step cache, clustering, ERA5 sources, units and labels, the dash, and configuration snapshots for the BGD, CAN and WB6 configurations. The release also adds tests for capacity cost bands, existing plants (including the empty-selection case and the on-disk layout), the turbine marker and study outputs.

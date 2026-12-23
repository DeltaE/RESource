# Changelog

Release notes for RESource, newest first. Each entry is meant to be used as the notes
of the GitHub release with the same tag.

## Unreleased

- **System losses.** `technology.resource_specs.<tech>.system_losses` (a fraction, off by default) lowers every hour of the capacity-factor series, and with it the mean capacity factor and the LCOE. Without it, output is gross: no wakes, outages or electrical losses. Existing results and stores do not change.
- **Overlapping routing overlays.** Where friction overlays overlap, the highest multiplier now applies. Before, they were multiplied with each other (5 x 5 = 25). A preferred corridor (below 1) inside a costlier overlay gets the higher value. Runs with overlapping overlays need routing again; their old results fail the routing audit.
- **Routing no longer skips substations.** A substation on a pixel without land cover, or inside a barrier, was dropped without a message. It now connects at the nearest passable pixel within `infrastructure.routing.max_target_shift_km` (default 5 km), and the extra leg is added to length and cost (`target_shift_km`). Substations farther away are left out with a warning. Routed costs change where such a substation is the best connection.
- **Routing audit in the Dash.** Every routed run now writes `routing/routing_audit.json` (`RESource.routing_audit`). Open the run folder in the Dash and the Map adds the line cost surface, the land cover, each overlay and barrier, the grid targets and every routed and straight line to its layer stack. A click on a cell shows its route priced per land-cover class. Checks price every stored route again on a rebuilt cost surface. For older runs: `python -m RESource.routing_audit RUN_FOLDER`; stores are not changed. The file holds grid-node and policy-layer geometry, so do not share it when those inputs are restricted.
- **Dash logo.** The Stores and About pages show the website's animated logo, in its dark and light versions. Colours are unchanged.
- **ERA5 sources in order.** `weather.cutout.module` takes a list. The base configs use `[era5-edh, era5]`: Earth Data Hub first, Copernicus as the fallback, with a warning. An unfinished file from the first source is kept under a new name and never mixed with the second.
- **Faster wind-atlas mapping for large regions.** Only the pixels near a sub-region are overlaid with its cells. The cell means are identical.
- **Correct a region boundary.** `admin_boundary.GADM.remove_areas` names a file of areas to take out of the region, for example islands that GADM gives to the wrong province. The saved GADM file is not changed.
- **Rules per region.** `region_overrides.<code>` merges a partial config for one region, and `regions: [...]` limits a custom land layer to some regions. Both are recorded in the config provenance. Next to `$append`, `$update` changes one named item of an inherited list.
- **Grid routing as a pipeline step.** `infrastructure.routing` or `--route` adds a `routing/cells` table after scoring, with barriers, friction overlays and a maximum length set in the config. Overlay multipliers below 1 now lower the routed cost; before, it was floored at open-land cost.
- **CODERS without an API key** uses the saved tables when they exist, instead of falling back to OSM. Canadian runs without a key can therefore change their grid distances.
- **Land-cover rasters prepared in another CRS** are no longer reused after a region's `CRS_meters` changes. A new file with the CRS in its name is built and the old one is kept.

## dash_v1.1.0 (2026-12-11)

### Dash
- **Floating layer stack on Map and Cluster.** A stack of tilted plates in the top-right corner replaces the layer checkboxes. Click a plate to show or hide that layer: stored clusters, existing plants, substations, grid lines, boundary, and on the Map one cell colour layer at a time (screening LCOE, capacity factor or GWA wind speed, land availability, or the column chosen under *Colour by*). The stack can be minimized.
- **Report button.** *A4 report* is now *Report*. When the loaded Studies folder has a markdown report under `Studies/reports/` whose file name names the active store's region (or, for a combined view, its country; scenario and year break ties), the button renders it as A4 pages, one page per top-level heading, with its images taken from the Studies folder, ready to print or save as PDF. A button in the report bar switches to the figure report. Without a matching file the button shows the figure report as before. The renderer is built in and escapes all text; only web links, page anchors and Studies images are kept.
- **Strata view.** The former *Layers* tab is now the *Strata view* button in the stack: a full-screen exploded 3D stack of the store's layers (Esc to close). The tab itself is removed; saved sessions that open on it land on the Map.
- **Additional info.** The capacity-haircut text under the header is replaced by a highlighted *Additional info* button that opens a table with one row per region: solar and wind reduction, land-use share, LCOE limit, and whether clusters and cells are adjusted. The WB6 study method (`_meta.clusters_method`) is now recognized: its clusters are reported as after the haircut and its cells as the technical potential.
- **Tabs retired:** *Compare* and *Studies* are removed (saved sessions on them open on Stores). `Studies/reports/*.md` and `Studies/notes/` are still read when a folder is opened.
- **Info marks are never clipped.** Every ⓘ tip now shows in one window-level layer, below its mark or above when there is no room, instead of inside its scrolling card.
- **Default card layout.** On Map the layer stack sits in the left column under the controls and the legend keeps the right column; on Cluster the right column starts under the map's i/SVG/PNG bar. Cards no longer scroll sideways. Users can still drag, resize and minimize every card.
- The Map and Cluster layer stacks list only layers the store can draw; config-only screening layers (GAEZ, buffers) appear only in the Strata view.
- **Cards open minimized.** The Layers stack and the Map and Cluster legends start collapsed behind a round, glowing +/− button that pulses while the card is minimized (the Map legend gains this button). Drag grips and resize corners are drawn in the accent colour, and a card shows a dashed outline on hover.
- **Zoomable Cluster map.** Mouse wheel zooms about the pointer, drag pans, double-click resets; +, − and full-extent buttons sit beside the Immersive button. Lines keep their width when zoomed, and the view survives redraws (layer toggles, legend changes).
- **Immersive view** (Map and Cluster): a glowing button puts the page in browser full screen (like F11); the top bar slides away and returns while the pointer is at the top edge; Esc, the button or leaving the tab ends it. Cards keep their size and are refitted to the larger stage.
- **Basemap toggle.** The *Basemap* plate in the Layers stack turns the online tiles off or on (on by default, remembered between visits); tiles load only once panning stops, so dragging stays smooth.
- **Substations start hidden** on Map and Cluster; their plate shows them. Publication legends follow what is shown.
- **Screen-aware sizing.** UI fonts are in rem and the root size follows the window (13 px at 1280 x 720, 16 px at 1500 x 950, 21 px at 2560 x 1440); card columns and offsets scale with it. Report pages keep fixed A4 sizes. Moved cards are pulled back inside the stage after a window resize.
- **No sub-national boundaries on the maps.** Map, Cluster and the map export draw only the outer outline of a store (or the region outlines in a combined view), not its municipalities, and cells are stroked in their own colour, so no boundary line can be mistaken for a grid line. Region labels use the full names from the config (`region_mapping.<code>.name`, e.g. "Bosnia and Herzegovina"), drawn above plant and substation icons. The *Additional info* button is a small "i" that expands on hover.
- The loader now starts below the top bar, so the header stays visible and usable while data loads.
- The store dropdown in the top bar is hidden; the region dock and the Stores tab switch stores. The plants legend no longer lists source file paths.
- The Strata view's close button is a large glowing "Close (Esc)" button.
- **Loading screen:** a soft white halo pulses behind the loading animation.
- Strata view fix: it opened blank because the tab switch hid its view.
- Layers in light mode: the stage follows the page background, the ERA5 grid plate is drawn in slate, and the view redraws on a theme switch.
- Cost bands (this release removes the equal-capacity fallback in `cluster_explorer.cluster_cells` as well): no edges gives one band per group.

### Dash, also in 1.1.0
- Capacity-by-LCOE histogram: fine bins up to the 98th capacity percentile, with one overflow bar (e.g. "≥ 670") for the costliest 2 % of capacity, stated in a note; the histogram and the supply curve are now full width, histogram first.
- Cost bands in the dash are now set by LCOE edges only; the equal-capacity mode is removed. Suggested edges are round values across the middle 90 % of capacity; the user sets up to 19 edges (20 bands) by typing or by clicking the histogram. Bands under the flag size (default 100 MW) are kept and drawn in orange. An empty edge list gives one band. `RESource.cost_bands.capacity_bands` itself is unchanged and still used by the WB6 study.

## dash_v1.0.0 (2026-12-11)

First stable release of the RESource Dash (`resource-dash`, `RESource_dash.html`), a single HTML file that opens RESource `.h5` stores in the browser with Pyodide. No server, no installation and no data are baked into the file. Changes since Dash 0.3.0 (shipped with `beta_v2.1.0`).

### New
- **Cost bands in the Cluster tab.** A fourth grouping, *Cost bands*, uses the package rule `RESource.cost_bands.capacity_bands`, the same rule as the WB6 study, so the dash and the study cannot drift apart. Two modes:
  - *Equal capacity*: at most *k* bands of near-equal capacity, each at least a minimum size in MW, with whole ERA5 cells. A default *k* is suggested from the capacity-weighted LCOE distribution (one band per 10 USD/MWh between the 5th and 95th capacity percentiles, 2 to 8 bands, capped so that every band can reach the minimum). The rule and its reason are shown, and the user can override it.
  - *My edges*: the user sets the band edges in LCOE, by clicking the histogram or by typing them. Bands under the minimum size are kept and flagged.
- **Capacity by LCOE histogram.** Potential capacity per screening-LCOE bin, from the cheapest cell rounded down to the nearest ten to the costliest rounded up (or to the LCOE cut-off, with the capacity above it stated). Bins are contiguous, edge ticks are labelled and each bar shows its MW. Bands are drawn over the bins with their capacity.
- **Map coloured by band.** In cost-band mode, the cluster map and its publication export colour cells by band (viridis, band 1 darkest), with a legend giving each band's capacity and LCOE range.
- **Export metadata.** Every cluster CSV (clusters, cell membership, hourly profiles) starts with `#` lines that record the dash settings, the filters, the counts of cells left out and why, and for each store its run ID, git commit, configuration file and capacity haircut. Read them with `pd.read_csv(f, comment="#")`. The profile package's `metadata.json` also holds the band table and each store's full stored configuration and run record.

### Changed
- "LCOE proxy" is now called "screening LCOE" throughout.

### Fixes
- Cells with no LCOE value are no longer counted at an LCOE of zero in the histogram.

## beta_v2.1.0 (2026-12-11)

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

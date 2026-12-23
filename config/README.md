# Config layout: base files and scenarios

Each country directory (`CAN/`, `WB6/`, ...) has one `base.yaml` and a
`scenarios/` folder of files that `extends: ../base.yaml`. Resolution logic
lives in `resolve_config()` / `_merge_config()` in
[`src/RESource/utility.py`](../src/RESource/utility.py).

## Merge semantics

- `extends` is resolved relative to the file that declares it, and chains
  (scenario → base → ...) recursively.
- Mappings deep-merge: a scenario only needs to specify the keys it actually
  changes; everything else falls through from base.
- Lists **replace** on override, not merge — to add to a base list without
  rewriting it, use `{$append: [...]}` instead of a plain list.
- `{$update: {NAME: {key: value}}}` merges keys into the list item whose `name` is `NAME`
  and keeps its other keys. A name that is not in the list is an error. `$update` and
  `$append` can be used together:
  `vectors: {$update: {parks: {role: flag}}, $append: [{name: new_layer, ...}]}`.
- Top-level keys are validated against `KNOWN_CONFIG_TOP_LEVEL_KEYS` in
  `utility.py`; a typo'd top-level key raises rather than silently doing
  nothing.

## Rules for one region: `region_overrides`

`region_overrides.<region code>` holds a partial config. It is merged into the config of
that region with the semantics above, `$append` and `$update` included, once the region is known. Every
workflow step, the step cache and the config saved with the results see the merged
version. The provenance file lists what was applied under `region_rules`.

```yaml
region_overrides:
  R1:
    weather:
      GWA: {era5_reference_years: null}   # R1 has no multi-year cutouts
    custom_land_layers:
      vectors:
        $append:
        - {name: r1_heritage_zone, root: data/downloaded_data/custom_land_layers/R1, parquet: heritage.parquet}
```

- Unknown region codes and unknown top-level keys are rejected when the config is loaded.
  Quote codes that YAML reads as booleans, such as `'ON'` and `'NO'`.
- If a scenario and its base both `$append` to the same regional list, both lists are added.
  A plain list replaces the regional list.
- A custom layer with `regions: [R1, R2]` is used only in those regions. This key does not
  need `region_overrides`.
- `--show-config -r R1` prints the merged config of one region.

## Top-level category map

Top-level keys are grouped by theme rather than by data provider. When
adding a new data source, put it under the category that matches what the
data *is*, not where it happens to come from:

| Category | Contains | Was (legacy) |
| --- | --- | --- |
| `admin_boundary` | `GADM` (its optional `remove_areas` names a vector file of areas to take out of the region, normally set under `region_overrides`) | top-level `GADM` |
| `weather` | `cutout`, `GWA` | top-level `cutout`, `GWA` |
| `technology` | `annual_technology_baseline` (NREL ATB source), `resource_specs.<solar\|wind\|bess>` (per-resource cost/sizing model) | top-level `NREL.ATB`, `capacity_disaggregation` |
| `infrastructure` | `OSM`, `CODERS`, `transmission`, `routing` | top-level `OSM_data`, `CODERS`, `transmission` |
| `lands` | `GAEZ`, `CORINE`, `EU_DEM`, raster-processing defaults | top-level `GAEZ`, `CORINE`, `EU_DEM` |
| `demand_indicators` | `WorldPop`, `Gov.Population`, `Gov.CEEI` | top-level `WorldPop`, `custom_land_layers.Gov` |
| `filters` | `<solar\|wind>.vector_buffers` — siting exclusion buffers | `capacity_disaggregation.<solar\|wind>.vector_buffers` |
| `region_overrides` | partial config per region code, see above | new |
| `custom_land_layers` | `rasters`, `vectors` (raster/vector land-cover sources not tied to a named provider above) | unchanged |
| *(top-level, ungrouped)* | `Title`, `Developer`, `Affiliation`, `version`, `Release_Year`, `Scenario`, `country`, `default_CRS`, `weather_year`, `economic_parameters`, `region_mapping`, `multi_country_flag`, `description` | unchanged |

`resource_specs` holds the cost/sizing model for a resource (`landuse_intensity`,
`cost_data`, `operational_life`, turbine specs, ...). `filters` holds the
siting exclusion buffers (`vector_buffers`) for that same resource — they're
split because one describes the technology, the other describes a
regulatory/policy choice, and policy is what scenarios vary.

## What belongs in `base.yaml`

Anything that is a property of the country/dataset itself, or a default that
every scenario should share unless it has a specific reason not to:

- region mappings, CRS, data source URLs, credentials paths, static lookup
  tables (IUCN categories, land-cover classes, etc.)
- default technical/economic assumptions (e.g. `landuse_intensity`,
  `operational_life`, `max_capacity` per cell) — these describe the
  disaggregation/costing model, not a scenario's regulatory or policy
  assumptions.

If a value is identical across all (or nearly all) scenario files, that's a
signal it isn't actually scenario-specific — move it to `base.yaml` and
delete it from the scenarios.

## What belongs in a scenario file

Only the deltas that define what makes the scenario different: the
regulatory/policy assumptions being tested. Typical examples:

- `Scenario.run_id` / `Scenario.Description` (required, always scenario-local)
- `filters.<solar|wind>.vector_buffers` — buffer distances around exclusion
  features
- `infrastructure.transmission.proximity_filter_km` or other siting
  constraints
- weather year, cost-curve selection, or other explicit "what-if" swaps

A scenario file should read as a diff against the baseline assumptions, not
a restatement of them. If you find yourself copying the same block into
every scenario, that block belongs in base instead (see above).

## Parameter units reference

Key names carry their unit as a suffix where practical (`_km`, `_Km`, `_km2`)
— fields without a suffix are documented here. Keep this table in sync when
adding or renaming a config field.

### `technology.resource_specs.<solar|wind>`

| Key | Unit | Notes |
| --- | --- | --- |
| `max_capacity` | MW / cell | Upper bound on disaggregated capacity per grid cell |
| `landuse_intensity` | MW / km² | Installable capacity density used for cell sizing |
| `operational_life` | years | Asset lifetime, feeds LCOE/CRF calculation |
| `cell_static_CF_tolerance` | fraction (0–1) | Solar-only; capacity-factor homogeneity tolerance within a cell |
| `cell_capacity_tolerance` | fraction (0–1) | Allowed deviation in cell capacity during disaggregation |
| `WCSS_tolerance` | fraction (0–1) | Within-cluster sum-of-squares convergence tolerance for clustering |
| `system_losses` | fraction (0 to below 1) | Share of gross output lost to wakes, downtime, electrical losses and the like. Every hour of the capacity-factor series is multiplied by `1 - system_losses`. Absent or 0: gross output, as before. Example: NREL's [2025 ATB](https://atb.nlr.gov/electricity/2025/Land-Based_Wind) assumes 0.178 for the 2023 market-average land-based turbine. Do not also apply a loss factor downstream |
| `CF_low` / `CF_high` | fraction (0–1) | Wind-only; valid capacity-factor range used to filter turbine curves |

### `filters.<solar|wind>`

| Key | Unit | Notes |
| --- | --- | --- |
| `vector_buffers.*.buffer_mapping_key_buffers.<feature>` | meters | Exclusion buffer radius around the named OSM/land feature |

### `infrastructure.transmission`

| Key | Unit | Notes |
| --- | --- | --- |
| `grid_connection_cost_per_Km` | M$ / km | Marginal cost of new grid connection distance |
| `tx_line_rebuild_cost` | M$ / km | Cost to rebuild/upgrade an existing line |
| `proximity_filter_km` | km | Max distance from a site to a grid node/line to be considered connectable |
| `buses` | path | CSV of candidate substation/bus locations |
| `lines` | path | CSV of candidate transmission line geometries |

### `infrastructure.routing`

Optional least-cost routing of every cell to the grid, run after scoring when `enabled` is
true or the CLI gets `--route`. It adds the table `routing/cells` to the store and writes
`routing/routing_meta.json` in the run folder. The other tables, the LCOE in `cells` and
the clusters do not change. Method and limits: `docs/source/notes/grid_routing.md`.

| Key | Unit | Notes |
| --- | --- | --- |
| `enabled` | true / false | Default false |
| `land_cover` | path | Required. Land-cover raster of the region; `{region}` is replaced by the region code. Reprojected to the region's `CRS_meters` when needed. Routes cannot leave its valid pixels |
| `friction_table` | `corine_bv`, `can_lc_bv`, `worldcover_bv` | Required. Must match the classes of `land_cover` |
| `resolution_m` | meters | Pixel size of the routing grid (default 500) |
| `min_line_voltage_kv` | kV | Lines below this are not connection targets (default 110) |
| `include_substations` | true / false | Default true |
| `max_target_shift_km` | km | A substation on an unusable pixel connects at the nearest passable one up to this far away (default 5); farther ones are left out with a warning |
| `tap_cost_musd` | M$ | Fixed cost of connecting to a line between substations (default 0) |
| `max_connection_km` | km | Cells with a longer route, or none, get `beyond_max_connection = True`; no cell is removed |
| `dem_path` | path | Elevation raster for the slope term; `{region}` allowed |
| `lines` | `coders` or path | Lines added to the grid features in the store: the CODERS `transmission_lines` table (straight segments between substations, so positions are approximate) or an OSM power GeoJSON |
| `barriers` | list of layer references | Pixels no route may cross |
| `overlays` | list of layer references with `multiplier` and `reason` | Friction inside the shapes is multiplied: above 1 to discourage, below 1 to prefer. Where overlays overlap, the highest multiplier applies |

A layer reference is the name of a `custom_land_layers.vectors` entry or a file path. In
its mapping form it also takes `where` (pandas query), `buffer_m` and `reason`. The siting
`buffer` of a named layer is not used for routing. Give a layer that only matters for
routing `role: flag`, which keeps it out of the siting exclusions. A missing file or layer
name stops the run.

```yaml
infrastructure:
  routing:
    enabled: true
    land_cover: data/downloaded_data/land_cover/lc_{region}.tif
    friction_table: worldcover_bv
region_overrides:
  R1:
    infrastructure:
      routing:
        max_connection_km: 50
        barriers:
        - {layer: r1_heritage_zone, buffer_m: 500, reason: no new lines in the zone}
        overlays:
        - {layer: data/r1/corridor.gpkg, multiplier: 0.8, reason: designated line corridor}
```

### `economic_parameters`

| Key | Unit | Notes |
| --- | --- | --- |
| `discount_rate` | fraction (0–1) | WACC; used to compute the capital recovery factor for the LCOE proxy |

### `weather.cutout`

| Key | Unit | Notes |
| --- | --- | --- |
| `dx` / `dy` | degrees | ERA5 cutout spatial resolution |

### `weather.GWA.filter`

| Key | Unit | Notes |
| --- | --- | --- |
| `windspeed_low` / `windspeed_high` | m/s | Valid wind-speed range used to filter GWA raster cells |

### `region_mapping.<region>`

| Key | Unit | Notes |
| --- | --- | --- |
| `land_area_km2` | km² | Region land area |
| `percentage_national_land_area` | % | Share of total country land area |

### `custom_land_layers.rasters[]`

| Key | Unit | Notes |
| --- | --- | --- |
| `source_res_meters` | meters | Native resolution of the source raster |
| `target_res_meters` | meters | Resolution the raster is resampled to before use |
| `source` | URL | Single file downloaded to `root/raster` when missing |
| `tiles` | list | URLs, or `{url, file}` pairs, of tiles mosaicked over each region's bounding box (zips are unpacked) to `root/<raster stem>_<region>.tif`; `tile_dir` (default `tiles`), `bands` (1-based) and `bbox_pad` (CRS units) are optional |
| `reclass` | `[[low, high, class], ...]` | Right-open bins to uint8 classes before `class_inclusion`/`class_exclusion`; `high: null` = no upper bound; unmatched and nodata → 255 |
| `buffer` | meters, or `{resource: m}` | Exclusion buffer (also read from inside `class_exclusion`, the GAEZ convention); ignored for inclusion layers |
| `legends` | path | CSV `class,description,color` used by the land-analytics maps |

### Keys shared by `custom_land_layers.rasters[]` and `.vectors[]`

| Key | Values | Notes |
| --- | --- | --- |
| `resources` | e.g. `[solar]` | Layer applies only to these resource types (default: all) |
| `regions` | e.g. `[R1, R2]` | Layer is used only in these regions (default: all) |
| `role` | `exclusion` (default), `flag` | Flag layers are kept out of the excluder and reported per cell with `RESource.land_analytics.class_share_by_cell` |
| `stepwise_plot_title` | text | Title in the stepwise availability plot |

### `custom_land_layers.vectors[]`

| Key | Unit | Notes |
| --- | --- | --- |
| `parquet` / `geojson` | path under `root` | File read by the layer |
| `source` + `archive_glob` | URL, glob | Build the file from a zip (nested zips allowed) when missing, reading every file matching the glob, e.g. WDPA `*polygons.shp` |
| `where` | pandas query | Feature filter, e.g. `"STATUS in ['Designated', 'Inscribed']"` |
| `buffer` | meters, or `{resource: m}` | Exclusion buffer |

### `filters.<resource>.vector_buffers[]`

Each item is keyed by `conserved_lands` or by any key of `infrastructure.OSM.data_keys`
(e.g. `aeroway`, `highway`, `railway`, `power`). `buffer_mapping_key_buffers` gives the
buffer in meters per tag value. With `only_mapped: true`, features whose tag value has no
buffer are dropped instead of being excluded unbuffered.

### Top-level

| Key | Unit | Notes |
| --- | --- | --- |
| `weather_year` | calendar year | Targeted ERA5 cutout year |

## Adding a new scenario

1. Start from `extends: ../base.yaml` and a `Scenario.run_id` /
   `Scenario.Description`.
2. Add only the keys you're deliberately changing.
3. Before committing, check whether any value you added is identical to
   what's already in `base.yaml`, or duplicated across other scenarios —
   if so, it likely belongs in base, not in the scenario.

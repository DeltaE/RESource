# Development features: reality checks, routing and robustness

*Developer roadmap and status. Written 16 December 2026. Status markers:*
**[done]** *code, tests and docs merged;* **[partial]** *code exists, evidence or validation
missing;* **[planned]** *design only.*

## 1. Why this list exists

A screening model can be internally consistent and still wrong on the ground. RESource
already covers exclusions, ERA5/GWA resource, OSM/CODERS grid, least-cost routing, cost
bands and clustering. What it lacked was a way to **confront results with reality**:

- Are plants built where the model says nothing can be built?
- Can a site be reached by road and connected to a node that has capacity?
- Do the stored numbers pass basic physical and statistical checks?

The features below close those gaps. They are listed in the order in which they should be
built: each later feature leans on the earlier ones.

Comparable open tools, checked 16 December 2026:

- **NREL reV** (technical potential and supply curves) and its routing package **reVRt**
  (least-cost transmission paths with cost, friction and barrier layers).
- **Microsoft Global Renewables Watch (GRW)**: satellite-detected solar polygons and wind
  turbine points, Q4 2017 to Q2 2024, MIT licence.
- **TransitionZero TZ-SAM**: solar assets from satellite imagery
  (Zenodo 10.5281/zenodo.11368204).

GLAES, PyPSA-Earth/atlite, PyWake and FLORIS are named from prior knowledge and still need
a documented check before they are cited.

## 2. Design rule shared by every feature: adapters

Every external dataset enters through an **adapter**. An adapter reads one provider's file
(or API) and returns a fixed, documented schema. This rule follows from the agent
agreement: never invent a data source, CRS, unit or field name.

- **Column names are never assumed.** Each adapter takes a `columns` mapping from the
  canonical name to the source column. A mapped column that is missing raises an error.
- **No CRS is guessed.** A file without a CRS is refused.
- **Timestamps carry a timezone.** Naive timestamps need an explicit `timezone` key and are
  converted to UTC.
- **Unknown stays unknown.** Missing values are left empty. For example, unknown headroom
  is not zero headroom.
- **Registries.** A new source is one function plus `register(name, fn)`. The shared code
  needs no change.
- **Provenance travels with the data.** Extra keys in a spec (`licence`, `url`,
  `retrieved`) are kept in the output metadata. Record the same items in the study's
  `manifests/`.

## 3. Feature list

### 3.1 Ground-truth validation layer **[done: code]**

**Module.** `RESource.audit.installations` (adapters) and `RESource.audit.validation`
(comparison).

**Adapters.**

| Adapter | Source | What has been checked |
|---|---|---|
| `table` | any CSV/vector file | nothing assumed; give the mapping |
| `grw` | Global Renewables Watch release file (one technology per file) | `area_m2` for solar (Earth Engine community catalogue); other fields to be mapped after reading the file |
| `tz_sam` | TZ-SAM | no field checked yet; give the full mapping |
| `existing_plants` | the project's plant CSV (`RESource.existing_plants`) | own format |

**Canonical schema.** `source, source_id, technology (wind|solar), capacity_mw, area_m2,
first_seen, status, geometry`. Footprint areas of polygons are measured on EPSG:6933
(equal area) when the source gives none.

**Checks per source and technology.**

1. Share of plants and of capacity in cells with zero potential (**built where we
   exclude**). Each plant is listed for review. Nothing is corrected automatically.
2. LCOE percentile of each plant's cell among eligible cells (**built where we rank
   well**). This is a plausibility check, not a pass/fail test: developers weigh more than
   LCOE.
3. Observed MW/km² where capacity and area are both known (**density calibration**).
4. Per cell: built MW against model potential (`built_vs_potential > 1` means more is built
   than the model says fits).

**Run.**

```bash
uv run python -m RESource.audit.validation STORE.h5 --sources sources.yaml \
    --out notebooks/<study>/outputs/validation
```

**Next steps.**

1. Download one GRW release for a smoke region (BC or one WB6 country). Before you
   download, confirm the file names and the storage location. Record the release tag,
   URL, retrieval date, licence and SHA-256 in the study manifest.
2. Read the file's real columns and write them into the spec. Add the confirmed field
   names to the `grw` preset.
3. Review the plants in excluded cells on imagery. Classify each as a wrong exclusion, a
   plant older than the exclusion rule, or a detection error.
4. Compare observed densities with the configured capacity density. Change the config only
   with a written justification.

**First run: BC, store `PYPSA_BC_2025_V5_2025_20261216`, 16 December 2026.**

*Data.* GRW v1.0 (2024Q2 snapshot), with the checksums and the BC extract recorded in
`studies/_shared/manifests/grw/grw_v1.0.json`. The source spec is in
`studies/2026-CAN/manifests/grw_validation_sources.yaml` and the outputs in
`notebooks/studies_Canada/outputs/validation_grw/`, all in the Canada study repository
([VRE_studies_Canada](https://github.com/eliasinul/VRE_studies_Canada)). The BC extract holds 330 wind
turbines and 25 solar polygons.

*Real schema.* EPSG:3857; there is no capacity or id field; the solar `area` field is true
m². So the density check needs a register with capacities (step 4 below).

*Findings.*

- **No plant falls in a cell with zero potential.** At ERA5-cell resolution
  (0.25°) this is a weak test: some plant cells have only 1–2 % available land.
- **Wind:** the turbines fall in 12 cells, and 9 of them are in the cheapest quarter of
  eligible cells. The median turbine sits at LCOE percentile 0.04.
- **Solar:** 16 of 22 cells are in the cheapest quarter.
- **Cross-check with `data/validation_data/BC_generators.csv`:**
  - 317 of 330 turbines lie within 11 km of a registered farm.
  - 9 of the 10 registered farms have GRW turbines within 5 km. Moose Lake's nearest
    turbine is 8 km away, probably a coordinate offset.
  - 13 detections in East Kootenay are 300–380 km from any registered farm, in cells with
    ≤ 1.5 % available land. These are likely false detections or small private turbines.
    Review them on imagery before using them as evidence.

**Density check, BC, 16 December 2026.** Function: `validation.farm_density`. Outputs:
`wind_farm_density.csv` and `density_summary.json` in the same output folder.

*Method.*

- Capacities and unit counts come from `BC_generators.csv`.
- Each GRW turbine is assigned to the nearest registered farm within 15 km (an analyst
  threshold; the largest match was 11 km).
- Footprint: the convex hull of the farm's turbines, without and with a buffer of half
  the farm's median turbine spacing.

*Results (8 farms with a hull, 717 MW).*

- Aggregate density: 5.6 MW/km² (hull) and 5.0 MW/km² (buffered hull).
- Farm medians: 10.6 and 9.5 MW/km².
- Farms of 99 MW and above:

  | Farm | MW/km² (hull) |
  |---|---|
  | Quality | 2.0 |
  | Cape Scott | 4.7 |
  | Dokie | 8.9 |
  | Meikle | 12.3 |
  | Bear Mountain (ridge line) | 39 |

- The run uses `landuse_intensity: 3` MW/km² for wind. This sits at the low end of the
  observed range, which makes it a conservative value, not an outlier.

*Caveats.*

1. **Ridge-line farms** (Bear Mountain, Pennask, Shinish Creek) have near-linear hulls,
   so their densities (39–114 MW/km²) measure the hull method, not the land.
2. **GRW detects some turbines more than once.** Pennask has 8 detections for 5
   registered units, with a median spacing of 11 m. Cape Scott has 70 detections for 55
   units.
3. **A hull is a farm envelope.** The model's density applies to developable land inside
   a cell, so the comparison is indicative, not like-for-like.
4. **Solar is a single sample.** SunMine (1.1 MW) on a 0.052 km² GRW polygon gives
   21 MW/km². GRW polygons cover the panel arrays only, so this cannot be compared with
   the configured 1.45 MW/km², which applies to developable land.

**Done when** one region has a validation report, a reviewed list of plants in excluded
cells, and a density comparison table in its study folder.

### 3.2 Site audit cards **[done: code]**

**Module.** `RESource.audit.site_card`.

**What it produces.** One HTML page, a PNG map and a JSON file per site, plus an index.
Sections are pluggable functions `section(ctx) -> Section | None`. A section with no
evidence returns `None` and is left out, so a card never shows an invented value.

**Built-in sections.**

- **Model values:** CF, LCOE, potential, land share, ERA5/GWA wind and their ratio, IEC
  class.
- **Routed grid connection:** detour, friction, target, voltage, headroom.
- **Access road.**
- **Built plants:** in the cell and within a radius.
- **Regional transfer capability.**
- **Reviewer checklist.**

**Basemap.** Off by default. `--basemap Esri.WorldImagery` (any `xyzservices` provider)
adds imagery with the provider's attribution. It needs network access and the provider's
terms apply. Check those terms before you publish cards.

**Run.**

```bash
uv run python -m RESource.audit.site_card STORE.h5 --tech wind --top 20 \
    --routing R/routing_cells.csv --routes R/routing_paths.gpkg \
    --access A/access_roads_cells.csv --roads A/access_roads.gpkg \
    --plants V/validation_plants.gpkg --out notebooks/<study>/outputs/site_cards
```

**Next steps.**

1. Add a **constraints** section that lists the exclusion layers within 1 km of the cell.
   This needs the per-layer rasters from `land_analytics`.
2. Add a **terrain** section: slope distribution inside the cell from the DEM already
   used by routing.
3. Add a **multi-year** section: CF spread across the ERA5 reference years
   (`cutout_multiyear`).
4. Add a **reviewer verdict** file (accepted / rejected / needs visit, with a reason) that
   the next run can read, so review work is not lost between runs.

### 3.3 Least-cost routing improvements **[done: code]**

**Module.** `RESource.grid_routing` (extended; defaults unchanged, so earlier results
reproduce).

**New controls.**

- `barrier_paths`: vector files whose pixels become impassable (reVRt-style barriers),
  for example protected areas or military zones.
- `friction_overlays`: `(file, multiplier)` pairs that multiply friction inside the
  shapes. Examples are a lower value along existing rights-of-way and a higher value in
  sensitive zones. Where overlays overlap, the highest multiplier applies. Every multiplier is an **analyst assumption** and is written to
  `routing_meta.json`.
- `required_headroom_mw` with `headroom=` (see 3.4): nodes whose known headroom is below
  the build size are dropped. Unknown headroom is kept by default and counted in the
  metadata.
- The CLI gains `--dem`, `--barrier` (repeatable), `--overlay PATH=MULT` (repeatable),
  `--headroom-csv` and `--required-headroom-mw`.

**Open items (carried over from `grid_routing.md`).**

1. **Water crossings.** Use a fixed cost per crossing instead of only a friction
   multiplier. This needs a sourced cost per crossing type.
2. **Connection-cost split.** Separate line cost from substation/tap cost in the outputs
   so that each can be changed alone.
3. **Voltage-dependent line cost.** Use cost per km by voltage class from the configured
   cost source (MISO table rows are still to be identified, see `config/CAN/base.yaml`).
4. **Shared-network rerun.** Rerun with the new barrier and headroom controls.
5. **Validation against real spur lines** (CFP24, pyORPS). Compare routed paths with
   built connections: length ratio, and the share of the path within 1 km of the real
   line.
6. **DEM licence record** for Copernicus GLO-90 in the manifest.

### 3.4 Grid capacity: ATC/TTC and node headroom **[done: code; data needed]**

**Module.** `RESource.grid_capacity`.

**Two quantities, kept apart.**

- **Path transfer capability (TTC/ATC)** is posted per transfer path (interties). It
  tells whether energy can leave or enter BC, not whether a substation can take a plant.
  BC Hydro publishes historical hourly path TTC and non-firm ATC series on its
  "Historical Transmission Data" page. Its ATC method is set out in OATT Attachment C.
- **Node headroom** (MW a node can accept without upgrades) comes from interconnection
  studies, hosting-capacity data or queue records. Routing uses this quantity.

**Adapters.**

- `table` (CSV/XLSX with a column mapping, fixed values and a declared timezone).
- `coders`: the CODERS table name comes from config, because the CODERS
  transfer-capability tables have not been documented yet. A CODERS API key is required
  (`credentials/coders_api.yaml`, never committed).

**Outputs.**

- `path_summary`: per path and direction, the hours covered, TTC and ATC percentiles, and
  the share of hours with ATC ≤ 0.
- `coincident_atc`: hourly ATC beside a generation profile, and exportable MW.
- `attach_headroom` / `filter_by_headroom`: feed the routing.

**Next steps for BC.**

1. Download the BC Hydro historical TTC/ATC files. Record the URL, retrieval date and
   terms. Read the real column layout and write the spec. Confirm the timestamp timezone
   from the file's documentation, not by inference.
2. Ask the CODERS team (or read the API tutorial linked in `config/CAN/base.yaml`) which
   tables hold interprovincial transfer capacities. Map them with the `coders` adapter.
3. For node headroom, find a public source: BC Hydro interconnection queue or system
   impact studies. If none exists, record the gap. Do not fill it with an assumed
   number.
4. Add a BC study figure: wind and solar cluster profiles against coincident BC–AB and
   BC–US ATC.

### 3.5 Access roads **[done: code]**

**Module.** `RESource.access_roads`.

**Adapters.**

- `osm_pbf`: a dated local extract. This is the global default and is reproducible.
- `osm_overpass`: live query. It is not reproducible, so record the date.
- `table`: a national or provincial road network with a `class_column`.

**Outputs per cell.**

- `road_straight_km` and `road_class`.
- With a land-cover raster: `road_routed_km` and `road_cost_equiv_km` on the same friction
  surface as the grid routing.
- With `--cost-musd-per-km`: `road_cost_musd`. There is no default cost.

The usable OSM road classes (`ANALYST_OSM_USABLE`) are an **analyst assumption**: main
roads, tertiary and unclassified roads, and residential roads. Tracks and paths are left
out because their condition is unknown. Override them per study.

**Next steps.**

1. Run a BC smoke case with the provincial PBF already used for OSM layers. For a local
   adapter, use the BC Digital Road Atlas: check its licence and class field first.
2. Decide with the analyst whether forest service roads count as usable in BC. Record the
   decision in the assumption register.
3. Add a sourced road-building cost and fold `road_cost_musd` into the screening LCOE as
   an optional term.

### 3.6 Result-quality deep dive in the dash **[done]**

**Module.** `RESource.dash.quality` (bundled into the dash). The dash has a new
**Quality** tab.

**Checks per technology, sorted worst first.**

- **fail:** physically impossible values (CF outside [0, 1], negative capacity, area,
  distance or LCOE).
- **warn:** robust outliers (|z| > 5 from the median absolute deviation; a review
  convention), eligible cells with empty values, relations with an unexpected sign or a
  weak relation (CF against LCOE, ERA5 wind against CF, ERA5 against GWA), built plants in
  excluded cells, unrouted cells, and spread in implied capacity density.
- **info:** the GWA/ERA5 ratio distribution, the LCOE percentile of plant cells, and
  routing detour and node-change shares.
- Every check lists the offending cells (up to 25). The tab also shows a histogram of each
  key column for eligible cells, with CSV/SVG/PNG export.

**First finding (BC store `PYPSA_BC_2025_V4_2025_20261215`, 16 December 2026).**

- The ERA5 and GWA wind speeds barely agree: Spearman ρ = 0.13. The GWA/ERA5 ratio has a
  median of 1.94 and a p5–p95 range of 1.0–6.0.
- 572 eligible wind cells have no ERA5 wind speed.

These need an explanation (heights, units, the sampling cell, or the coastal and mountain
grid) before the bias-corrected CF is quoted.

**Next steps.**

1. Add a timeseries check: hours with CF > 1, flat-lined profiles, and timezone shift
   (daily solar peak hour against local solar noon).
2. Show a "quality" layer on the Map tab that colours cells by their worst check.
3. Show the `routing/cells` and validation outputs in the Story tab once they are written
   to stores.

### 3.7 Wind farm layouts with wake losses **[planned]**

This is roadmap item 1 (see the `resource-roadmap-2027` skill).

- **Plan.** Place turbines inside each eligible polygon with a spacing rule. Compute AEP
  with wakes using PyWake or FLORIS (licences to be checked). Return MW/km² and the wake
  loss per cell.
- **Validation.** Compare with GRW turbine spacing in existing farms (3.1). That gives an
  observed density instead of an assumed one.

### 3.8 Site-level engineering checks **[planned]**

- Wind: hub-height shear, and IEC class against the extreme wind from the multi-year
  cutouts.
- Solar: ground-cover ratio and terrain shading on slopes, using the routing DEM.

### 3.9 Higher-resolution terrain and land cover **[planned]**

- Copernicus GLO-30 DEM and 10 m land cover (for example ESA WorldCover; source to be
  checked).
- Measure how much land that passes at the current resolution fails at 30 m, and report
  it as a haircut sensitivity.

### 3.10 Multi-decade robustness and energy droughts **[partial]**

The cutout infrastructure exists (`cutout_multiyear`, `era5_reference_years`). The metrics
are not yet part of the outputs: P50/P90 CF per cell, drought frequency and duration, and
the complementarity index. See roadmap items 3–5 and the `weather-year-selection` skill.

### 3.11 Uncertainty bands and exclusion sensitivity **[planned]**

- Report P50/P90 CF and an LCOE range from the multi-year CF and the cost ranges.
- One-at-a-time exclusion sensitivity: the change in potential and in the ranking when
  each layer is removed. The `land_analytics` layer-impact figures are the starting
  point.

### 3.12 Benchmark against other open tools **[planned]**

Run one shared smoke region in RESource and reV, or PyPSA-Earth/atlite. Compare the
eligible area, the CF distribution and the supply curve. Publish the differences with
their causes.

### 3.13 Full provenance chain **[partial]**

`provenance.py` and `data_manifest.py` exist. Next:

- Write every input's SHA-256 and retrieval date into store attributes.
- Make the site card list the exact inputs behind each number.

## 4. Order of execution

1. **Smoke region (BC).** Validation with GRW (3.1), access roads with the BC PBF (3.5),
   and BC Hydro TTC/ATC (3.4). Explain the ERA5/GWA disagreement found by the Quality tab
   (3.6).
2. **Routing rerun** with barriers and headroom (3.3). Write the result to the store and
   render site cards for the top 20 wind and solar cells (3.2).
3. **Review** the cards with the analyst. Feed the verdicts back through the reviewer
   verdict file.
4. **Scale** to the WB6 countries with GRW and OSM. Use local adapters where national data
   are better.
5. **Layouts, terrain and robustness** (3.7–3.11), then the benchmark (3.12).

Every step follows the agent agreement:

- one small region first;
- confirm downloads, storage and runtime before running;
- write outputs only under `notebooks/<study>/outputs/`;
- keep manifests in the study folder.

## 5. Module map

| Feature | Module | Tests |
|---|---|---|
| Installation adapters | `src/RESource/audit/installations.py` | `tests/test_audit_reality.py` |
| Validation | `src/RESource/audit/validation.py` | `tests/test_audit_reality.py` |
| Site cards | `src/RESource/audit/site_card.py` | `tests/test_audit_reality.py` |
| Routing barriers, overlays, headroom | `src/RESource/grid_routing.py` | `tests/test_audit_reality.py`, `tests/test_grid_routing.py` |
| Grid capacity (TTC/ATC, headroom) | `src/RESource/grid_capacity.py` | `tests/test_audit_reality.py` |
| Access roads | `src/RESource/access_roads.py` | `tests/test_audit_reality.py` |
| Dash Quality tab | `src/RESource/dash/quality.py`, dash template | `tests/test_dash_quality.py` |

## 6. Sources checked for this note

- NREL reV: <https://nrel.gov/gis/renewable-energy-potential>
- reVRt: <https://github.com/nrel/revrt>; reVX least-cost transmission:
  <https://nrel.github.io/reVX/misc/examples.transmission.html>
- Global Renewables Watch: <https://arxiv.org/abs/2503.14860v1>;
  <https://gee-community-catalog.org/projects/grw/>
- TZ-SAM launch:
  <https://globalenergymonitor.org/press-release/transitionzero-launches-global-ai-generated-solar-plant-dataset-discovering-3x-additional-gw-capacity-for-smaller-facilities-than-alternatives/>
- BC Hydro ATC methodology:
  <https://www.bchydro.com/energy-in-bc/operations/transmission/transmission-system/atc-methodology.html>
- BC Hydro historical transmission data:
  <https://www.bchydro.com/energy-in-bc/operations/transmission/transmission-system/balancing-authority-load-data/historical-transmission-data.html>
- BC Hydro OATT Attachment C:
  <https://www.bchydro.com/content/dam/BCHydro/customer-portal/documents/corporate/tariff-filings/open-access-transmission-tariff/06-attachment-c-oatt.pdf>

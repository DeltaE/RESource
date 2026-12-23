# Least-cost grid-connection routing: method, rationale and limitations

*Technical report, RESource add-on `RESource.grid_routing`. Status: experimental, 15 December 2026.*

## Abstract

RESource prices a site's grid connection with a straight line from the cell centroid to
the nearest grid feature. `RESource.grid_routing` replaces that line with a least-cost path
over a raster of transmission building cost derived from land cover, reached from the
existing grid. It recomputes the store's screening LCOE with the routed cost. The module reads a finished
RESource store and never changes it unless asked (`--write-store`). It was applied to six
Western Balkan countries (WB6, CORINE 2018) and to British Columbia (BC, Canada Land Cover
2020). Terrain multipliers and the tap cost come from Black & Veatch (2014), and slope
from the Copernicus DEM GLO-90. In WB6 routing adds a median 3–11 USD/MWh to wind screening
LCOE. In BC, routing to substations only adds a median 74 USD/MWh, about half of it from
slope. Adding OSM transmission lines as targets halves the median spur (97 → 48 km), but
routed LCOE stays above the store's straight-line value (+16 USD/MWh with a 6.18 M$ line
tap). The glacier value and the split between route cost and connection cost are the main
open items (Sections 4.1 and 8).

## Use as a pipeline step

Routing also runs inside the workflow, after scoring, when `infrastructure.routing.enabled`
is true or the CLI gets `--route`. Barriers and overlays are set in the configuration, per
region through `region_overrides`; the keys are listed in `config/README.md`. The analysis
grid uses the region's `CRS_meters`. The standalone command keeps the CRS of its land-cover
raster (EPSG:3035 for CORINE).

A cell whose centroid lies off the land cover or inside a barrier starts at the nearest
passable pixel. That straight leg is part of the length and is reported as `snap_km`.

## 1. Purpose

Straight-line distance underestimates spur-line cost where lines must bend around water,
settlements or steep and forested ground, and it can pick a connection point a real line
would not use. The question this add-on answers is: *for each candidate cell, which grid
node or line would a cost-minimising spur reach, how long would it be, and how much does
that change the screening LCOE and the ranking of cells?*

## 2. Comparable tools and studies

Tag key: **[S]** confirmed by a web search on 15 December 2026 from the project's own
pages or the publication record. **[?]** found, but details not yet checked against the
full text.

| Tool / study | What it does | Relation to this add-on |
|---|---|---|
| **NREL reVX least-cost paths** [S] | Transmission cost from per-region costs, with multipliers by slope and land-use category on about 90 m cells; diagonal steps scaled. Feeds NREL reV supply curves. | Same method family; more complete cost model (slope, regional costs, voltage). Closest reference. |
| **NREL reVRt (reV Routing)** [S] | Successor to reVX routing. Least-cost path with land-composition costs, point-of-interconnection costs and network upgrade costs. Rust core, Python bindings, works with or without reV. | Adds connection and upgrade costs that we treat only as a tap placeholder. |
| **pyORPS** [S] | Python for Optimal Routes in Power Systems. Least-cost routing on high-resolution cost rasters, aimed at underground cables in distribution grids. Land-use cost tables, masks, several graph backends (NetworKit, Rustworkx, NetworkX, iGraph). | Better routing engine and cost layering; no link to a resource store or LCOE. Good cross-check. |
| **gridfinder** (Arderne et al., 2020) [S] | Predicts medium-voltage lines worldwide from night-time lights with a least-cost algorithm; transmission layer from OSM. | Same algorithm, used for mapping, not costing. |
| **Zipf et al. (2019), multi-criteria HV line routing for Europe** [?] | Open-source GIS method, verified on two planned HVDC projects; scripts on GitHub. | European routing reference. |
| **EPRI–GTC siting methodology** (EPRI report 1013080, 2006) [S] | GIS corridor siting with stakeholder-weighted criteria, from macro corridors to a preferred route. | Utility practice for route choice; source of criteria, not costs. |
| **Princeton Net-Zero America, Annex F** [S] | Least-cost transmission routing between project areas and load centres. | Published application of the method. |
| **SWITCH-WECC (2013)** [S] | Terrain cost multipliers, normalised so that existing lines average 1.50. | Historical source of multiplier values. |
| **CostMAP** [?] | Open-source package for building cost surfaces. | Possible tool for the friction layer. |

What RESource adds: it routes every ERA5 cell of a store in one search, links the route
to the store's own screening LCOE (checked to 1e-12), tests ranking stability under a
friction sweep, and keeps a register of assumptions. It does not yet match reVX or reVRt
on slope, voltage-dependent cost or network upgrades (Section 7).

## 3. Method

### 3.1 Cost surface

1. Land cover is resampled to the analysis pixel by **mode** while reading (GDAL), so the
   full-resolution raster is never held in memory.
2. Each class maps to a friction multiplier *f* ≥ 1; open land = 1. Nodata is impassable.
3. Optional slope term (`RoutingConfig.dem_path`): the DEM is resampled (bilinear) to
   100 m on a grid nested in the analysis grid; slope (%) by central differences; B&V
   classes < 2 % → 1.00, 2–8 % → 1.40, > 8 % → 1.75; mean per analysis pixel. Pixel friction
   = max(land-cover multiplier, slope multiplier), so forest on a slope is not counted twice.
4. Optional cost layer: building cost per pixel = *gcc* × *f* (M$/km), written as a float32
   GeoTIFF (`build_cost_layer`, `write_cost_layer`).

*Rationale:* the accumulated-cost-surface approach is the standard method in reVX, pyORPS
and gridfinder. A multiplier on a single unit cost keeps the link to the store's
`grid_connection_cost_per_km`, so straight-line and routed results are directly comparable.

### 3.2 Graph and search

* 8-connected pixel graph; edge cost = step length (1 or √2 pixels) × mean friction of the
  two pixels.
* One Dijkstra search (`scipy.sparse.csgraph.dijkstra`) from a virtual source node
  linked to every target pixel, so every cell's least-cost route is found in one run.
  The link cost is 0 for substations and the **tap cost** for line pixels. Each cell's
  route therefore weighs a nearby line tap against a farther substation.
* Where a substation and a line share a pixel, the substation wins (no tap).
* Cell centroids on nodata snap to the nearest valid pixel; the snap distance is added.
* A substation on nodata or inside a barrier connects at the nearest passable pixel, up to
  `max_target_shift_km` away (default 5 km, an assumption). That leg is added at open-land
  cost and reported as `target_shift_km`. Substations farther away are left out, with a
  warning. `route_on_cost_layer` and `shared_network` do not move targets yet.

*Rationale:* one search for every cell is far cheaper than one search per cell. A
virtual source is the standard way to give targets different entry costs.

### 3.3 Targets

* WB6: OSM `power=line|cable` ≥ 110 kV plus all substations, from the store.
* BC: the 144 CODERS substations in the store and, optionally, OSM lines and cables
  ≥ 110 kV from `data/downloaded_data/OSM/BC_power.geojson`. CODERS line records carry
  no geometry, so they cannot be used for routing.
* A multi-circuit voltage tag (for example `230000;138000`) counts at its highest value.
  Values below 1000 are read as kV.

*Rationale:* 110 kV is the lowest voltage at which a 100 MW typical build is usually
connected; 69 kV lines are left out (analyst choice).

### 3.4 Outputs per cell

`routed_length_km`, `routed_cost_equiv_km` (km × friction), `straight_km` (straight line
to the same target set in the analysis CRS), `detour_factor`, `friction_factor`,
`routed_target_power`, `connection_shift_km`, `node_changed` (connection point moves
more than 2 pixels), `tap_cost_musd`, and per technology the straight and routed
screening LCOE and grid cost.

Raster steps can make a route slightly shorter than the straight line. Routed lengths are
therefore floored at the straight distance (`floor_applied` flags these cells).

### 3.5 LCOE link

The store's `lcoe_<tech>` comes from `CellScorer.calculate_score_normalized`
(`src/RESource/score.py`). It assumes a 100 MW typical build:

capex per MW = capex + (*d* × *gcc* + rebuild + tap) / 100 MW;
LCOE = (capex per MW × CRF(*r*, life) + FOM + VOM × E) / E, with E = 8760 × CF.

`screening_lcoe` reproduces the stored value to within 1e-12 USD/MWh. The routed value
replaces *d* with `routed_cost_equiv_km` and adds the tap cost when the route ends on a
line. `lcoe_actualCap_<tech>` (cell's own capacity) is reproduced by
`actual_capacity_lcoe`, without the tap cost.

### 3.6 Sensitivity and extensions

* **Friction sweep:** global scaling *f* → 1 + *k*(*f* − 1), *k* ∈ {0, 0.5, 1, 2, 3}, and
  one land-cover group at a time ×2 / ×0.5. Reported: median and p90 ΔLCOE, Spearman ρ
  against the base, share of the cheapest 20 % of cells kept.
* **Tap cost sweep (BC):** 0, 5, 10, 20 M$ per line connection.
* **Shared network (WB6, prototype):** shortest-path-tree edges used by several sites,
  cost split by MW. Pieces of one ERA5 cell (municipality splits) are merged by (x, y)
  first.

## 4. Inputs and provenance

| Input | Value | Source | Status |
|---|---|---|---|
| Spur line cost *gcc* | 2.6 M$/km | `config/WB6/base.yaml`, `config/CAN/base.yaml`, commented "from MISO" | Inherited from the run config; MISO document not cited in the repo |
| Rebuild cost | 0.56 | same configs, commented "M$/km, from MISO" | Used as a **fixed M$ per build** in `score.py`; the unit in the config comment conflicts (Section 7) |
| Discount rate | 7 % | run configs | Inherited |
| Land cover, WB6 | CORINE Land Cover 2018, 100 m | Copernicus | Documented in the WB6 data manifest |
| Land cover, BC | Canada Land Cover 2020, 30 m, Open Government Licence – Canada | NRCan, via `config/CAN/base.yaml` | Documented |
| Substations, BC | CODERS | store; CODERS EULA | Documented |
| Lines, BC | OSM power lines and cables ≥ 110 kV | local extract `BC_power.geojson` | Completeness not checked against BC Hydro |
| Friction per class (A1 WB6, B1 BC) | B&V WECC terrain multipliers: farmland and scrub/flat 1.00, desert/barren 1.05, wetland 1.20, suburban 1.27, urban 1.59, forest 2.25 | Black & Veatch (2014), Table 2-5, WECC column | **Sourced.** Mapping of land-cover classes to B&V types is an analyst choice |
| Friction, water | 5 (inland water), 20 (sea) | analyst | **Below the only published value found:** NREL reVX sets every open-water cell to 10 (`WATER_MULT`, Section 4.1). No source for a separate sea value |
| Friction, glaciers / snow and ice, airports | 10 | analyst | **Unsourced.** No routing tool or cost guide reviewed gives one; reVX leaves perennial ice at 1 (Section 4.1) |
| Tap cost (B6) | 6.18 M$ central; swept 0–20 M$ | derived from B&V (2014), Table 4-6: 230 kV substation base 1.706 M$ + 3 ring-bus line positions × 1.493 M$ (2014 USD) | Three-position layout is an analyst design assumption |
| DEM (A10 WB6, B7 BC) | Copernicus DEM GLO-90, 1° COG tiles, EGM2008; WB6 71 of 72 tiles, BC 328 of 420 (the rest are open sea) | AWS Open Data `copernicus-dem-90m`, retrieved 15 December 2026; manifest `studies/_shared/manifests/dem/cop_dem_90.json` in the WB6 and Canada study repositories | Copernicus DEM licence (free); terms not yet copied into the manifest |
| Slope scale and combination rule | 100 m slope, mean multiplier per pixel, max with land cover | analyst choice | Tested at 100, 250, 500 m: median premium changes ≤ 18 %, ranking unchanged |
| Analysis pixel | 500 m (WB6), 1 km (BC) | runtime and memory choice | Sensitivity not tested |
| Analysis CRS | EPSG:3035 (WB6), EPSG:3005 (BC) | equal-area CRS of each land-cover raster | Standard |

The B&V report was read from a copy filed with the Missouri Public Service Commission
(4 April 2017). Table 2-5 gives columns for PG&E, SCE, SDG&E, WREZ and the recommended WECC
values; the WECC column is used. The report states that the multipliers were not changed
from its 2012 edition. The previous analyst values (forest 1.5, wetland 4, urban 3–10)
are kept in the module as `ANALYST_CLC_FRICTION` and `ANALYST_CAN_LC_FRICTION` for
comparison.

Other reference points:

* SWITCH-WECC uses multipliers normalised so that existing lines average 1.50. reVX
  multipliers are given in Section 4.1.
* BC Hydro system impact studies (SIS) give non-binding estimates of the network upgrade cost
  for each project, in CAD:

  | Project | Report | Size, POI | Scope | Network upgrade cost |
  |---|---|---|---|---|
  | Long Lake Hydro | ASP2010-T053, August 2010 | 34.2 MW, new 138 kV switching station on 1L381 | switching station, protection, 3 MVAr capacitor | 29.0 M$ |
  | Queue 9b (name redacted) | TGI 2025-08 SIS, 20 August 2025 | 197.2 MW (189.3 MW injection), new 230 kV switching station on 2L154 | switching station, re-termination of 2L154 | 76.8 M$ (+100 %/−35 %) |

  Both were read from the PDFs on 22 December 2026. Two earlier figures, 4.3 M$ (Elko, 2016)
  and 62–115 M$ for 2024–2025 studies, were not checked again and are **[SOURCE NEEDED]**.
  The estimates include work beyond the tap, so the 6.18 M$ B&V value is a lower bound for
  a BC connection. In 2025 dollars the Queue 9b tap costs about 12 times the B&V value,
  before currency and inflation adjustment.

### 4.1 Published water, wetland and ice multipliers

NREL reVX (`NatLabRockies/reVX`, read 22 December 2026, `main` at commit `c920d2a`) is the only
routing tool found that publishes a water value:

* `config/constants.py`: `WATER_MULT = 10.0` for NLCD class 11 (open water). In
  `layers/dry_cost_creator.py` it is set last and replaces land use and slope. The comment
  explains why: this avoids "super high multipliers at water body boundaries next to steep
  slopes".
* `config/iso_multipliers.json`, wetland: TEPPC (WECC) 1.2, MISO 1.8, Southeast 1.33,
  SCE 2. The TEPPC set equals B&V Table 2-5 (forest 2.25, urban 1.59, slope 1.4 above 2 % and
  1.75 above 8 %).
* Perennial ice and snow (NLCD 12) and barren land have no class in `land_use_classes.json`.
  `_compute_land_use_mult` leaves such cells at 1 ("Land classes without specified
  multipliers are left a 1").
* reVX **multiplies** land use by slope. This add-on takes the **maximum** of the two
  (Section 3.1), which is lower on steep forest.

PNNL geopath's example configuration uses the same B&V values (wetland 1.2, forest 2.25,
barren 1.05) and sets water and perennial ice to 1. It is a quick-start example for a window
in the Appalachians, not a calibrated study, so it is not used as a source.

The MISO Transmission Cost Estimation Guide has a terrain multiplier section (2.4). Its values
could not be read from the copies found and are not used.

Consequence: water 5 is half the reVX value, and the glacier value of 10 has no published
support. reVX sets ice to 1, but that reflects the absence of glaciers from its scope, not a
measured cost.

## 5. Results summary

All results use the B&V multipliers and the slope term (re-executed 15 December 2026).
Values without slope (B&V land cover only) are in brackets. BC rows: store
`PYPSA_BC_2025_V5_2025_20261216`, water friction 10, rerun 22 December 2026; bracketed BC values
are from the earlier store and water 5, not rerun.

| Case | Median routed / straight km | Median friction | Wind ΔLCOE median (p90), USD/MWh | Ranking |
|---|---|---|---|---|
| WB6, OSM lines + substations | 5–7 / 4–6 | 1.43–1.70 [1.02–1.10] | +3.0 to +11.0 (23–39), routed − straight [+1.0 to +4.9] | Wind ρ ≥ 0.96; solar ρ 0.84–0.98 |
| BC, substations only | 97 / 87 [103 / 87] | 1.85 [1.33] | +74 (+224), routed − straight [+67 (+215)] | ρ ≥ 0.99; 87 % (wind) / 90 % (solar) of cheapest 20 % kept |
| BC, + OSM lines, tap 0 | 48 / 44 [52 / 46] | | +14 (+115), routed − store [+0.5] | 86 % of cells tap a line |
| BC, + OSM lines, tap 6.18 M$ (B&V) | 48 / 44 | | +16 (+119), routed − store [+3.1] | 83 % tap a line |
| BC, + OSM lines, tap 20 M$ | 48 / 44 | | +22 (+126), routed − store [+8.3] | 78 % tap a line |

**Slope.** Measured at 100 m, most of both regions falls in the B&V mountain class: the
median slope multiplier is 1.71 in BC (66 % of pixels above 1.6) and 1.60–1.74 in WB6 (50 %
in RS to 82 % in ME). Slope exceeds the land-cover multiplier in 26 % of BC pixels; forest
(2.25) still sets the cost elsewhere. Because routes on steep ground have no cheap way round,
the detour factor *falls* with slope (BC median 1.14 → 1.09) while the cost per km rises.

**Slope scale.** Slope was also measured at 250 m and 500 m (script
`studies/_shared/scripts/grid_routing_slope_scale.py` in the WB6 and Canada study repositories; outputs in
`outputs/grid_routing/slope_scale/`). The BC rows come from the earlier store with water 5 and
were not rerun; the BC table above has the current values:

| Region | Mountain share 100 / 250 / 500 m | Wind ΔLCOE median, 100 / 250 / 500 m (USD/MWh) | Spearman ρ vs 100 m |
|---|---|---|---|
| BC, substations only | 66 / 64 / 59 % | +119 / +116 / +114 | 1.00 |
| BC, lines + 6.18 M$ tap (routed − store) | 66 / 64 / 59 % | +23.6 / +22.9 / +22.3 | 1.00 |
| AL | 80 / 72 / 66 % | +6.5 / +6.4 / +6.1 | 1.00 |
| BA | 72 / 58 / 51 % | +11.0 / +9.4 / +9.0 | 1.00 |
| ME | 82 / 73 / 69 % | +6.6 / +7.1 / +7.6 | 1.00 |
| MK | 75 / 65 / 60 % | +9.2 / +9.4 / +8.3 | 1.00 |
| RS | 50 / 37 / 30 % | +3.0 / +2.9 / +2.4 | 1.00 |
| XK | 69 / 55 / 46 % | +8.4 / +8.4 / +8.4 | 1.00 |

Coarser slope removes some mountain pixels, but most of the terrain stays above 8 % because
the B&V threshold is low. The premium falls by at most 1–4 % in BC and 0–18 % in WB6 (ME rises
slightly, because routes shift), and at least 90 % of the cheapest fifth of cells stay in the
cheapest fifth. The 100 m setting is kept as the default; it is the most conservative (highest
cost) of the three.

**Sensitivity.** The friction sweep scales land-cover multipliers only. With land cover
ignored (*k* = 0) the BC premium is +39 USD/MWh, which is the slope term alone; forest ×2
gives +105, ×0.5 gives +55. Water ×2 (20) adds 1 USD/MWh at the median and ×0.5 (5) removes
1. The tap cost matters less than terrain: going from 0 to 20 M$ adds 8 USD/MWh at the median.

Shared collector networks save 0–7 % in WB6 (computed with the earlier analyst values,
not rerun), because ERA5 cells are about 25 km apart while the grid is a median 5 km away.

A BC evidence note with a figure and its explanation is kept in the Canada study repository,
`studies/2026-CAN/technical_note/grid_routing_BC_evidence.md`. Study results stay outside this
public repository.

The notebooks (`WB6_grid_routing.ipynb`, `BC_grid_routing.ipynb`),
figures and earlier outputs (analyst friction values; B&V without slope) are in the study
repositories [VRE_studies_WB6](https://github.com/eliasinul/VRE_studies_WB6) (`notebooks/studies_WB6/`) and
[VRE_studies_Canada](https://github.com/eliasinul/VRE_studies_Canada) (`notebooks/studies_Canada/`).

## 6. Verification

* Unit tests (`tests/test_grid_routing.py`, 7 tests) cover:
  - open-land cost;
  - a detour around a barrier;
  - high friction moving the target;
  - a tap cost sending the route to a farther substation;
  - voltage parsing, including multi-circuit tags;
  - the LCOE formula checked by hand.
* The recomputed straight-line LCOE matches the stored `lcoe_<tech>` to within 1e-12 for
  WB6 and BC.
* Not yet done:
  - comparison with real spur routes or real points of interconnection;
  - a cross-check of routes against pyORPS or reVRt.

## 7. Limitations

1. **The class mapping and the water, snow and ice values are assumptions.** B&V gives
   terrain types, not land-cover classes. It has no class for open water, sea, glaciers or
   airports. The only published water value found is reVX's 10, twice the value used here
   (Section 4.1). No published glacier value was found.
2. **The tap layout is a design assumption.** The tap cost is derived from B&V unit costs for
   a three-position ring bus at 230 kV. BC Hydro project studies are much higher, because
   they include network upgrades.
3. **Slope scale is a modest uncertainty.** B&V does not state the scale of its 2 % / 8 %
   classes. Measuring slope at 250 m or 500 m instead of 100 m lowers the mountain share
   (BC 66 → 59 %; WB6 by 10–28 points) but changes the median premium by only 1–4 % in BC
   and up to 18 % in WB6 (Section 5), and leaves the cell ranking unchanged.
4. **One cost per km for every voltage.** There are no network upgrade costs and no check of
   substation or line headroom.
5. **The rebuild cost unit is ambiguous.** The config comment says M$/km but `score.py` uses
   the value as a fixed M$. The add-on follows `score.py` so it matches the store. This should
   be resolved in the core package.
6. **Islands are unreachable.** There is no subsea option, and 72 BC cells (mostly Haida Gwaii)
   are unrouted.
7. **Some targets are unverified or excluded.** OSM line completeness in BC is not verified
   against BC Hydro, and CODERS lines cannot be used without geometry.
8. **Routing starts at cell centroids, at 0.5–1 km pixels.** Short spurs are floored at the
   straight distance, and pixel-size sensitivity is untested.
9. **Routes stay inside each country.** There are no cross-border connections in WB6.
10. **The shared network is a prototype.** It has no hub location, no trunk sizing by MW, and
    is not rerun with the B&V values.
11. **Routes have not been validated against real connections.** The BC Call for Power 2024
    points of interconnection are still unverified (placeholder P3 in `studies/2026-CAN` of the Canada study repository).
12. **B&V costs are WECC (US) 2014 values.** They are applied to the store's 2.6 M$/km without
    inflation or currency adjustment. The multipliers are ratios, so this matters only for the
    derived tap cost.

## 8. Design: taking the best of each tool and filling the gaps

### 8.1 What each tool does best

| Tool | Best at | What to adopt here |
|---|---|---|
| B&V 2014 (WECC) | Public, documented unit costs: terrain multipliers, substation base, line positions, transformers ($/MVA), per voltage class | Done: terrain multipliers and tap cost. Next: voltage-dependent line cost and transformer cost |
| reVX / reVRt (NREL) | Cost raster with slope and land-use multipliers, point-of-interconnection and network-upgrade costs, connection to a supply curve | Slope from a DEM; split route cost from connection cost; upgrade cost per substation |
| pyORPS | Routing engine: several graph backends, masks, layered costs, fine rasters | Cross-check routes; optional backend for local, high-resolution routing of short-listed sites |
| gridfinder | Same Dijkstra method, open, global; predicted MV grid | Possible target layer where OSM lines are missing |
| EPRI–GTC | Stakeholder-weighted corridor criteria | Hard exclusions (parks, reserves) as impassable masks |
| RESource `grid_routing` | Every cell of a store in one search, linked to screening LCOE, sweeps, assumption register | Keep as the integration layer |

### 8.2 Separating route cost from connection cost

Most of the cost of a BC Hydro interconnection is equipment at the connection point:
transformers, breakers and substation work. This cost is roughly fixed per connection,
so it raises LCOE but does not change the route. It matters for routing only through the
**difference** between connection types (a line tap needs a new switching station; an
existing substation needs a new line position). The design therefore splits the cost into
two parts:

| Component | Enters routing? | Source / form |
|---|---|---|
| Spur line: length × *gcc*(voltage) × terrain multiplier × slope multiplier | yes, per pixel | B&V Table 2-5 (terrain), slope classes from a DEM, *gcc* per voltage class |
| Connection type: tap (new switching station) vs existing substation (new line position) | yes, as the target's entry cost | B&V Table 4-6: base 1.71 M$ + positions × 1.49 M$ (230 kV) |
| Plant step-up transformer and collector substation | no, fixed per build | B&V Table 3-3, $/MVA × MVA rating, added to LCOE only |
| Network upgrades at the POI | no (one value per target), or yes if headroom differs by target | BC Hydro system impact studies, or a per-substation table |

The current code already has the second component (`tap_cost_musd`). The next step is to
give an existing substation its own entry cost (one line position, 1.49 M$) and to add the
equipment that does not depend on the route as a separate LCOE term. The tap's extra cost
over a substation would then be about 4.7 M$, not 6.18 M$.

### 8.3 Filling the gaps, in order

1. **Slope:** done (Copernicus GLO-90, B&V classes, max with land cover; slope-scale
   sensitivity shows ≤ 18 % change in the median premium). Still to do: the licence text in
   the manifest.
2. **Connection costs:** entry cost per target type and voltage (8.2), plus fixed station
   equipment in LCOE.
3. **Voltage-dependent line cost:** *gcc* by voltage class from B&V Table 2-1 / 4-1, chosen
   from the plant size.
4. **Water and exclusions:** replace the analyst water values with a crossing cost per
   crossing (a span or a submarine cable section). Treat protected areas as impassable
   masks, as in EPRI–GTC and pyORPS.
5. **Headroom:** a per-substation capacity table (CODERS, if it has ratings) to remove
   saturated targets.
6. **Validation:** cross-check 20–50 routes with pyORPS on the same raster, and compare with
   CFP24 points of interconnection once they are sourced.

## References

* Black & Veatch (2014). *Capital Costs for Transmission and Substations: Updated
  Recommendations for WECC Transmission Expansion Planning.* B&V project 181374. Copy read:
  Missouri PSC EFIS, DocId 936076825 (filed 4 April 2017),
  <https://efis.psc.mo.gov/mpsc/commoncomponents/viewdocument.asp?DocId=936076825>.
  Table 2-5 terrain multipliers, Tables 3-1/3-2/4-6 substation costs. The same WECC
  terrain values are reproduced in UT Austin (2017), *The Full Cost of Electricity:
  Estimation of Transmission Costs for New Generation*, Table 4,
  <https://energy.utexas.edu/sites/default/files/UTAustin_FCe_TransmissionCosts_2017.pdf>.

* Arderne, C., Zorn, C., Nicolas, C., Koks, E. E. (2020). Predictive mapping of the global
  power system using open data. *Scientific Data* 7, 19.
  <https://doi.org/10.1038/s41597-019-0347-4>. Data: <https://zenodo.org/records/3628142>.
* NREL reVX least-cost paths documentation:
  <https://natlabrockies.github.io/reVX/misc/examples.transmission.html>
* NREL reVRt: <https://github.com/nrel/revrt>
* pyORPS documentation: <https://pyorps.readthedocs.io/en/stable/>; PyPI:
  <https://pypi.org/project/pyorps/>
* Zipf et al. (2019), multi-criteria HV power line routing, *ISPRS Int. J. Geo-Inf.* 8(8),
  316: <https://www.mdpi.com/2220-9964/8/8/316> [?]
* CostMAP: <https://arxiv.org/pdf/1906.08872> [?]
* EPRI–GTC siting methodology fact sheet:
  <https://www.gatransmission.com/wp-content/uploads/2017/08/GTC_EPRISitingMethodologyFactSheet_v2.pdf>
* Princeton Net-Zero America, Annex F, HV transmission:
  <https://netzeroamerica.princeton.edu/img/NZA%20Annex%20F%20-%20HV%20Transmission.pdf>
* SWITCH-WECC documentation (2013):
  <https://rael.berkeley.edu/old_drupal/sites/default/files/SWITCH-WECC_Documentation_October_2013.pdf>
* Land use trade-offs in decarbonization of electricity generation in the American West
  (Black & Veatch terrain multipliers reported): <https://arxiv.org/pdf/2211.05062>
* BC Hydro (2010). *Long Lake Hydro Project: Interconnection System Impact Study.* Report
  ASP2010-T053, August 2010. Network upgrade estimate 29.0 M$.
  <https://www.bchydro.com/content/dam/BCHydro/customer-portal/documents/transmission/tgi/studies/long-lake-system-impact-study-report.pdf>
* BC Hydro (2025). *Interconnection System Impact Study Report, Queue 9b.* Letter dated
  20 August 2025. Network upgrade estimate 76.8 M$, accuracy +100 %/−35 %.
  <https://app.bchydro.com/content/dam/BCHydro/customer-portal/documents/transmission/tgi/studies/2025/tgi-2025-08-queue-9b-system-impact-study.pdf>
* NREL reVX, least-cost transmission: `reVX/least_cost_xmission/config/constants.py`
  (`WATER_MULT`), `config/iso_multipliers.json`, `layers/dry_cost_creator.py`.
  <https://github.com/NatLabRockies/reVX> (commit `c920d2a`, read 22 December 2026);
  constant documented at
  <https://natlabrockies.github.io/reVX/_autosummary/reVX.least_cost_xmission.config.constants.WATER_MULT.html>
* PNNL geopath, example configuration `example_data/config.toml`:
  <https://github.com/pnnl/geopath>

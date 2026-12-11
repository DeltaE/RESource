---
title: "VRE Resource Assessment Study on Western Balkans (WB6):  Utility scale solar and onshore wind"
subtitle: "RESource results for weather year 2025"
date: "11 December 2026"
---

# 1. Summary <a id="sec-summary"></a>

This study reports, for each of the six Western Balkan countries, the developable solar
and onshore wind capacity, how the wind capacity is split into cost-ranked clusters,
and the hourly capacity-factor (CF) profiles for each resulting technology. It also
sets out every rule used to obtain these values, checks the results against published
capacities, projects and prices ([Section 5](#sec-comparison)), and explains how to reproduce every
number in the RESource dash ([Section 7.2](#sec-dash)).

- **Weather year:** 2025 (ERA5 reanalysis, hourly, 8,760 steps).
- **Technologies per country:** one solar cluster and five wind clusters, which are cost
  bands of at least 100 MW each ([Section 4.5](#sec-clustering)).
- **Capacity basis:** technical potential after exclusions, then land-use sharing
  between solar and wind, then a country-specific haircut, then a screening-LCOE threshold.

| Country | Solar (MW) | Wind (MW) | Wind clusters |
|---|---:|---:|---:|
| Albania | 3,868 | 4,126 | 5 |
| Bosnia and Herzegovina | 6,129 | 9,564 | 5 |
| Kosovo | 1,596 | 2,731 | 5 |
| Montenegro | 1,122 | 4,686 | 5 |
| North Macedonia | 2,469 | 1,671 | 5 |
| Serbia | 13,862 | 30,161 | 5 |
| **WB6 total** | **29,047** | **52,938** | **30** |

: Table 1. Developable solar and onshore wind capacity and number of wind clusters by country, Western Balkans (WB6), weather year 2025. Capacity is the value after land-use sharing, the country haircut and the screening LCOE threshold ([Sections 4.4](#sec-sharing) and [4.5](#sec-clustering)). Totals are summed before rounding. <a id="tbl-capacity"></a>

> Source: RESource regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units), followed by the study post-processing stage: land-use sharing, country haircut and screening-LCOE threshold ([Sections 4.4](#sec-sharing)–[4.5](#sec-clustering)). Reproduce in the RESource dash from the summary cards and the Clusters tab ([Section 7.2](#sec-dash)).

Every country has five wind clusters. Each is a cost band of near-equal capacity cut
from the country's wind supply curve, made of whole ERA5 cells, and holds at least 100 MW,
the smallest block treated as a viable investment ([Section 4.5](#sec-clustering)). The
cheapest band costs 53–93 USD/MWh, depending on the country, and the most expensive
119–129 USD/MWh ([Table 2](#tbl-clusters)).

> **Note: the 100 MW minimum.** Each wind cost band enters the downstream capacity-expansion
model as one investment option. A band smaller than 100 MW is treated as too small to be a
viable investment and is merged into the neighbouring band of closer cost; a country with less
than 100 MW of eligible wind would have no wind band. The 100 MW value is the analyst's
assumption, not a value taken from the literature or calibrated against project data. We
tested minimums of 50, 100 and 200 MW. The bands are identical under all three, because for
weather year 2025 the cap of five bands, not the minimum, decides how many bands each country
gets: the smallest country total (North Macedonia, 1,671 MW) still allows five bands of more
than 330 MW, and the smallest band after whole ERA5 cells are assigned is 244 MW (MK_wind_2).
Country wind capacity does not depend on the minimum, because the bands only divide the same
eligible cells. What the bands add is the cost spread within each country, which a cost-driven
model needs: North Macedonia's cheapest band offers 417 MW at 93 USD/MWh against a country
average of 112 USD/MWh, Kosovo's 581 MW at 78 against 99, and Montenegro's 885 MW at 53
against 84. Each band profile still represents its member cells well: the capacity-weighted
mean correlation between member-cell hourly CF and the band profile is 0.78–0.94 across
countries. Source: [`scripts/wb6_min_mw_sensitivity.py`](../scripts/wb6_min_mw_sensitivity.py),
results in [`stats/WB6_capacity_and_profiles_2025_Min_MW_sensitivity.csv`](stats/WB6_capacity_and_profiles_2025_Min_MW_sensitivity.csv).

## 1.1 What is new compared with the British Columbia study <a id="sec-new"></a>

RESource was first applied to British Columbia \[[1](#ref-islam2026bc)\]<!--cite: @islam2026bc-->. This study is its first
application to several countries at once. Compared with the British Columbia study, it contributes
in three areas: an empirically grounded method for multi-country assessment, a simpler and
reproducible way of turning cells into model-ready supply steps, and tooling that makes the
results accessible and auditable for users who do not program.

**1. Empirically grounded multi-country method.** The six countries are run separately with one
shared configuration ([`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml)) and compared on a common basis
([Section 4.1](#sec-data)). The land rules are derived from evidence in the region:

- Land cover uses CORINE Land Cover 2018, and the eligible classes were chosen from where existing
  solar and wind plants in the region are built ([Section 4.2](#sec-land)).
- Land suited to both technologies is split 40/60 between solar and wind, and a country-specific
  haircut is then applied ([Section 4.4](#sec-sharing)).
- Results are checked against installed capacity, published potentials, existing plant locations,
  capacity factors and auction prices ([Section 5](#sec-comparison)).

**2. Simpler, reproducible clustering.** Each country's wind supply curve is cut into up to five cost
bands of near-equal capacity, each at least 100 MW and made of whole ERA5 cells, so no weather cell
is split between two bands ([Sections 4.5](#sec-clustering) and [4.6](#sec-cellpieces)). The rule is a tested library function
(`RESource.cost_bands`), and the 100 MW minimum is tested for sensitivity in Section 1. The
dash lets a reader set their own cost edges for the bands on a histogram of capacity by screening
LCOE and see at once how much capacity each band holds.

**3. Accessible, auditable results.** Changes to the RESource tool since the British Columbia study
(repository history, August–December 2026) aim to let a reader who does not program inspect, check and
reuse the results:

- *Reproducible runs.* Packages are pinned in a locked `uv` environment, so a run can be recreated from
  a clean checkout ([Section 7.1](#sec-inputs)). Output folders are named by scenario, year and date, and each
  store records its own run: software versions, git commit and the full configuration.
- *Checked correctness.* A critical error in land-cover clipping was found and fixed: rasters had been
  clipped in the British Columbia projection (EPSG:3005) instead of each region's projection. The
  land-availability calculation was also corrected. All WB6 runs were rebuilt after the fix, which a
  regression test now covers.
- *Results without code.* The RESource dash is a single HTML file that opens the regional stores in a
  web browser, with no installation or server; it needs only an internet connection to load its
  Python runtime (Pyodide) ([Section 7.2](#sec-dash)). It shows maps, supply curves, the LCOE
  distribution, cost bands, hourly profiles and the existing plants on the same map. Every export
  records the settings, filters and store run that produced it.

These additions can be checked against what has actually been built. Of the 18 operating or commissioning
wind farms in the region, 13 lie in the two cheapest cost bands of their country, which hold only
about 40 % of its eligible wind capacity, and the dash shows each farm over its band
([Section 5.3](#sec-sites)).

# 2. Capacity by country and cluster <a id="sec-capacity"></a>

[Table 2](#tbl-clusters) lists the solar and wind clusters of each country.

| Country | Technology ID | Capacity (MW) | Cells | Screening LCOE (USD/MWh) | CF mean | CF p50 | CF p95 | Low-CF hours (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Albania | AL_solar_1 | 3,868 | 60 | 85.1 | 0.222 | 0.001 | 0.708 | 54 |
|  | AL_wind_1 | 913 | 9 | 74.5 | 0.315 | 0.247 | 0.854 | 29 |
|  | AL_wind_2 | 816 | 6 | 101.1 | 0.230 | 0.152 | 0.705 | 37 |
|  | AL_wind_3 | 806 | 6 | 109.7 | 0.208 | 0.133 | 0.670 | 42 |
|  | AL_wind_4 | 649 | 6 | 123.3 | 0.187 | 0.101 | 0.706 | 50 |
|  | AL_wind_5 | 943 | 4 | 128.9 | 0.181 | 0.083 | 0.740 | 54 |
| Bosnia and Herzegovina | BA_solar_1 | 6,129 | 89 | 91.1 | 0.202 | 0.008 | 0.692 | 55 |
|  | BA_wind_1 | 1,687 | 6 | 67.3 | 0.340 | 0.222 | 0.997 | 34 |
|  | BA_wind_2 | 2,092 | 6 | 80.6 | 0.273 | 0.155 | 0.960 | 40 |
|  | BA_wind_3 | 1,979 | 8 | 88.6 | 0.260 | 0.150 | 0.908 | 41 |
|  | BA_wind_4 | 1,778 | 9 | 102.8 | 0.226 | 0.112 | 0.897 | 48 |
|  | BA_wind_5 | 2,028 | 9 | 121.2 | 0.186 | 0.083 | 0.796 | 55 |
| Kosovo | XK_solar_1 | 1,596 | 21 | 87.1 | 0.214 | 0.000 | 0.710 | 55 |
|  | XK_wind_1 | 581 | 3 | 77.9 | 0.287 | 0.168 | 0.959 | 39 |
|  | XK_wind_2 | 411 | 3 | 90.2 | 0.251 | 0.117 | 0.934 | 47 |
|  | XK_wind_3 | 740 | 2 | 97.8 | 0.232 | 0.118 | 0.844 | 46 |
|  | XK_wind_4 | 462 | 3 | 109.4 | 0.203 | 0.088 | 0.818 | 52 |
|  | XK_wind_5 | 536 | 3 | 119.3 | 0.202 | 0.092 | 0.784 | 52 |
| Montenegro | ME_solar_1 | 1,122 | 34 | 88.3 | 0.214 | 0.000 | 0.721 | 55 |
|  | ME_wind_1 | 885 | 2 | 53.4 | 0.416 | 0.307 | 1.000 | 31 |
|  | ME_wind_2 | 977 | 4 | 67.7 | 0.353 | 0.236 | 1.000 | 32 |
|  | ME_wind_3 | 1,062 | 5 | 83.8 | 0.270 | 0.140 | 0.967 | 43 |
|  | ME_wind_4 | 787 | 5 | 97.0 | 0.255 | 0.142 | 0.902 | 44 |
|  | ME_wind_5 | 975 | 3 | 119.3 | 0.192 | 0.083 | 0.848 | 55 |
| North Macedonia | MK_solar_1 | 2,469 | 48 | 89.6 | 0.216 | 0.000 | 0.711 | 55 |
|  | MK_wind_1 | 417 | 3 | 93.4 | 0.248 | 0.131 | 0.910 | 44 |
|  | MK_wind_2 | 244 | 1 | 103.9 | 0.230 | 0.111 | 0.924 | 48 |
|  | MK_wind_3 | 410 | 4 | 115.3 | 0.212 | 0.113 | 0.840 | 47 |
|  | MK_wind_4 | 299 | 2 | 125.0 | 0.198 | 0.087 | 0.832 | 53 |
|  | MK_wind_5 | 301 | 1 | 128.7 | 0.193 | 0.086 | 0.876 | 54 |
| Serbia | RS_solar_1 | 13,862 | 130 | 91.6 | 0.201 | 0.008 | 0.679 | 55 |
|  | RS_wind_1 | 6,220 | 17 | 75.5 | 0.299 | 0.217 | 0.852 | 31 |
|  | RS_wind_2 | 5,661 | 17 | 84.2 | 0.273 | 0.177 | 0.847 | 37 |
|  | RS_wind_3 | 6,139 | 22 | 92.7 | 0.253 | 0.174 | 0.755 | 35 |
|  | RS_wind_4 | 6,022 | 23 | 105.7 | 0.215 | 0.137 | 0.673 | 41 |
|  | RS_wind_5 | 6,119 | 26 | 119.2 | 0.194 | 0.116 | 0.660 | 46 |

: Table 2. Solar and wind clusters by country, Western Balkans (WB6), weather year 2025. Capacity is the developable capacity after land-use sharing and the country haircut ([Section 4.4](#sec-sharing)). Cells is the number of unique 0.25° ERA5 cells in the cluster; a cell cut by municipality borders counts once ([Section 4.6](#sec-cellpieces)). Screening LCOE is the capacity-weighted mean screening LCOE of the member cells, including grid connection, used to rank and threshold cells ([Section 4.5](#sec-clustering)). CF mean is the annual mean of the cluster's hourly capacity-factor profile. CF p50 is the median hourly capacity factor; for wind it lies well below the mean, showing that annual energy comes disproportionately from a minority of windy hours. CF p95 is the 95th percentile of the 8,760 hourly values, i.e. the value exceeded in 5 % of hours (438 h), and characterises near-peak output; a value near 1.0 indicates power-curve saturation ([Section 6](#sec-limitations)). Low-CF hours is the share of hours with capacity factor below 0.10, an indicator of how often the cluster needs firming from other resources. For solar, CF p50 and low-CF hours are dominated by night-time hours (about 55 % of the year) and mainly confirm the diurnal cycle; for wind they differentiate clusters with similar mean CF (e.g. RS_wind_2 and BA_wind_2 have the same mean CF of 0.273, but medians of 0.177 and 0.155 and low-CF shares of 37 % and 40 %). <a id="tbl-clusters"></a>

> Source: RESource regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units), followed by the study post-processing stage (sharing, haircut, threshold and cost-band clustering, [Section 4.5](#sec-clustering)); CF statistics from the cluster profiles of ERA5 2025. Reproduce in the dash Clusters tab and cluster supply curve ([Section 7.2](#sec-dash)). CF p50 and low-CF hours are computed in the same post-processing stage and reported in the cluster table only; the dash does not display them.

![<a id="fig-clusters"></a>**Figure 1. Wind clusters by cost band, Western Balkans (WB6), weather year 2025.** Cells with wind screening LCOE ≤ 130 USD/MWh are grouped per country into five cost bands of near-equal capacity, each of at least 100 MW and made of whole ERA5 cells ([Sections 4.5](#sec-clustering) and [4.6](#sec-cellpieces)); no cluster crosses a border. Fill gives the capacity-weighted screening LCOE of each cluster in five fixed bins (50–70, 70–85, 85–100, 100–115 and 115–130 USD/MWh; dark = cheaper), so that colours compare across countries; the cost-band rank of each cluster within its country is given in [Table 2](#tbl-clusters). The inset shows the capacity of each country split by the same bins, after the 40/60 land split and the country haircut, as in [Table 2](#tbl-clusters). Turbine symbols mark the 24 existing wind farms in the study's validation list ([`data/validation_data/existing_VREs_WB6.csv`](../../../data/validation_data/existing_VREs_WB6.csv)) at approximate locations: three farms (Krivača, Zatriq and Dren) are placed at their nearest town, and two points 0.9 km apart near Bogdanci may be the same farm. Light-grey cells are above the threshold or have no developable land.](figures/WB6_capacity_and_profiles_2025_Figure1_Wind_clusters.png)

> Source: RESource regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units); cell screening LCOE and capacity from the cost stage, grouped into cost bands by the clustering step of [Section 4.5](#sec-clustering); existing wind farms from the validation list [`data/validation_data/existing_VREs_WB6.csv`](../../../data/validation_data/existing_VREs_WB6.csv), which records name, capacity, status and coordinate source where known. Reproduce in the dash Clusters tab (cluster view, "Publication" export).

# 3. Capacity-factor time series <a id="sec-profiles"></a>

One hourly CF profile is provided for each technology in [Table 2](#tbl-clusters) (36 profiles in
total), as one CSV file per country in [`clusters/timeseries/`](clusters/timeseries/):

| File | Columns |
|---|---|
| [`WB6_AL_2025_CF_profiles.csv`](clusters/timeseries/WB6_AL_2025_CF_profiles.csv) | `time`, `AL_solar_1`, `AL_wind_1` … `AL_wind_5` |
| [`WB6_BA_2025_CF_profiles.csv`](clusters/timeseries/WB6_BA_2025_CF_profiles.csv) | `time`, `BA_solar_1`, `BA_wind_1` … `BA_wind_5` |
| [`WB6_XK_2025_CF_profiles.csv`](clusters/timeseries/WB6_XK_2025_CF_profiles.csv) | `time`, `XK_solar_1`, `XK_wind_1` … `XK_wind_5` |
| [`WB6_ME_2025_CF_profiles.csv`](clusters/timeseries/WB6_ME_2025_CF_profiles.csv) | `time`, `ME_solar_1`, `ME_wind_1` … `ME_wind_5` |
| [`WB6_MK_2025_CF_profiles.csv`](clusters/timeseries/WB6_MK_2025_CF_profiles.csv) | `time`, `MK_solar_1`, `MK_wind_1` … `MK_wind_5` |
| [`WB6_RS_2025_CF_profiles.csv`](clusters/timeseries/WB6_RS_2025_CF_profiles.csv) | `time`, `RS_solar_1`, `RS_wind_1` … `RS_wind_5` |

: Table 3. Hourly capacity-factor profile files, one per country. Each column after `time` holds the profile of one technology in [Table 2](#tbl-clusters). <a id="tbl-files"></a>

> Source: RESource regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units); hourly ERA5 2025 capacity factors per cell (wind rescaled to Global Wind Atlas 100 m mean speed), aggregated per cluster with final cell capacities as weights. Reproduce in the dash Profiles tab.

- **Values:** per-unit CF (0–1) of installed capacity, five decimals.
- **Time stamps:** local time, UTC+2 (`Etc/GMT-2`), from 2025-01-01 09:00 to
  2026-01-01 08:00, 8,760 hours. There are no daylight-saving shifts.
- **Construction:** each cluster profile is the capacity-weighted mean of the hourly
  profiles of its ERA5 cells. The weights are the final cell capacities after
  land-use sharing and haircut. Hourly generation of a cluster in MW is therefore
  capacity ([Table 2](#tbl-clusters)) × CF.

![<a id="fig-profiles"></a>**Figure 5. Hourly capacity factor of the lowest-cost solar and wind cluster of each country and of its member ERA5 cells, Western Balkans (WB6), weather year 2025.** Left: solar, 1–7 July; right: onshore wind, 13–19 January, each in the season of highest output. Grey lines are the profiles of the individual 0.25° × 0.25° member cells; coloured lines are the cluster profiles supplied in the CSV files, i.e. the mean of the cell profiles weighted by cell capacity after land-use sharing and haircut ([Section 4.4](#sec-sharing)). Panel titles give the number of unique ERA5 member cells, and each cell is drawn once; time is local (UTC+2). Solar cell profiles agree closely, so the cluster mean retains most of their information. Wind cell profiles diverge, and averaging smooths the cluster profile, which should therefore not be read as single-site output; the fewer the member cells, the less the profile is smoothed (two cells in Montenegro, 17 in Serbia). Plateaus at CF = 1.0 in the Albanian, Bosnian and Montenegrin wind panels reflect power-curve saturation ([Section 6](#sec-limitations)); the drops of member cells to zero on 13 January in the same three panels are turbine cut-out above 25 m/s during a storm, with 2, 8 and 3 member cell-hours, respectively, falling from CF ≥ 0.9 to ≤ 0.01 between consecutive hours.](figures/WB6_capacity_and_profiles_2025_Figure5_Cluster_profiles.png)

> Source: RESource regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units); hourly ERA5 2025 capacity factors of the member cells and the capacity-weighted cluster profiles of [Table 3](#tbl-files).

# 4. Method and assumptions <a id="sec-method"></a>

## 4.1 Spatial unit and data <a id="sec-data"></a>

- Study area: Albania, Bosnia and Herzegovina, Kosovo, Montenegro, North Macedonia and
  Serbia. Each country was run separately, over its GADM 4.1 level-1 units.
- Resource unit: ERA5 grid cell of 0.25° × 0.25° (about 20 km × 28 km at 43° N), cut to the
  country boundary. Areas were calculated in EPSG:3035 (ETRS89 / LAEA Europe).
- Weather: ERA5 hourly reanalysis for 2025. Wind speeds are corrected with Global Wind
  Atlas 100 m mean wind speed and IEC class 3 capacity factors.
- Datasets, versions, licences and CRS: [`../data_manifest.md`](../data_manifest.md).

![<a id="fig-layers"></a>**Figure 2. Layers of the wind resource assessment, Western Balkans (WB6), weather year 2025.** From bottom to top: GADM 4.1 level-1 boundaries; the ERA5 0.25° × 0.25° grid; the four exclusion layers, each shown separately (GAEZ v4 protected and sensitive areas, GAEZ v4 terrain slope, CORINE Land Cover 2018 and OpenStreetMap airports with a 100 m buffer, drawn enlarged for visibility; red marks land excluded for wind); the resulting share of each cell available for wind (%); 100 m wind speed rescaled to the Global Wind Atlas (m/s); OpenStreetMap transmission lines; and cost-band clusters of cells with screening LCOE ≤ 130 USD/MWh (darker = cheaper). The schematic is not to scale. Solar uses the same structure with the layers in Tables [4](#tbl-clc) and [5](#tbl-slope).](figures/WB6_capacity_and_profiles_2025_Figure2_Layer_stack.png)

> Source: GADM 4.1 boundaries, ERA5 2025, Global Wind Atlas, GAEZ v4, CORINE Land Cover 2018 and OpenStreetMap layers as processed in the RESource regional runs `VRElow_2025_20261210` (configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml)); shown for the six countries as a schematic. Reproduce in the dash Layers tab.

## 4.2 Land eligibility (applied to every cell) <a id="sec-land"></a>

Land available for each technology is the cell area that remains after all of the
following rules.

**Land cover (CORINE Land Cover 2018, 100 m).** Only the classes below are kept. They
were chosen by mapping where existing solar and onshore wind plants in the region
are built. All other classes are excluded.

| CLC raster code | Class | Solar | Wind |
|---:|---|:-:|:-:|
| 2 | Discontinuous urban fabric | ✓ | |
| 3 | Industrial or commercial units | ✓ | |
| 7 | Mineral extraction sites | ✓ | |
| 12 | Non-irrigated arable land | ✓ | ✓ |
| 15 | Vineyards | ✓ | |
| 18 | Pastures | ✓ | ✓ |
| 20 | Complex cultivation patterns | ✓ | |
| 21 | Agriculture with significant natural vegetation | ✓ | ✓ |
| 23 | Broad-leaved forest | | ✓ |
| 26 | Natural grasslands | | ✓ |
| 28 | Sclerophyllous vegetation | ✓ | ✓ |
| 29 | Transitional woodland-shrub | | ✓ |
| 32 | Sparsely vegetated areas | ✓ | ✓ |

: Table 4. CORINE Land Cover 2018 classes retained as eligible for solar and onshore wind (✓). All other classes are excluded. No buffer is applied around excluded land-cover classes. <a id="tbl-clc"></a>

> Source: Copernicus Land Monitoring Service, CORINE Land Cover 2018 (raster `U2018_CLC2018_V2020_20u1`, 100 m), clipped and resampled in EPSG:3035; class lists set in the `lands → CORINE → class_inclusion` block of the WB6 base configuration and applied in the land-availability stage of every regional run.

**Terrain slope (GAEZ v4 median terrain slope, 30 arc-second, about 1 km).**

| GAEZ class | Slope | Solar | Wind |
|---:|---|:-:|:-:|
| 1–6 | 0–30 % | kept | kept |
| 7 | 30–45 % | kept | excluded |
| 8 | > 45 % | excluded | excluded |
| 9 | Water | excluded | excluded |

: Table 5. GAEZ v4 median terrain-slope classes retained or excluded for solar and onshore wind. No buffer is applied around excluded slope classes. <a id="tbl-slope"></a>

> Source: FAO/IIASA GAEZ v4 median terrain-slope classes (30 arc-second); excluded classes and buffer (0 m) set in the `lands → GAEZ → terrain_resources` block of the WB6 base configuration and applied in the land-availability stage of every regional run.

**Protected and sensitive areas (GAEZ v4 exclusion mask, 30 arc-second).** All of the
following are excluded for both technologies, with no additional buffer (0 m): IUCN-category
areas in WDPA; WDPA areas without an IUCN category; Key Biodiversity Areas outside
protected areas; GLWD-3 wetland classes 4–9; 30 arc-second buffers around protected
areas (a buffer defined within the GAEZ mask itself, not added in this study); and water.

**Airports (OpenStreetMap).** A 100 m buffer around aerodromes, runways, taxiways,
helipads, aprons and gates is excluded for both technologies. This is the only buffer added in the land-eligibility screen.

[Figure 3](#fig-land) shows the result of the four rules. The share of land available for wind exceeds that for solar in all six countries (Serbia 59.4 % against 53.4 %, Kosovo 52.2 % against 41.2 %, Bosnia and Herzegovina 51.3 % against 37.7 %, Montenegro 49.1 % against 21.7 %, Albania 37.2 % against 33.7 %, North Macedonia 35.2 % against 22.5 %), because the wind class list keeps broad-leaved forest, natural grassland and transitional woodland-shrub ([Table 4](#tbl-clc)), which the solar list excludes. The gap is largest in Montenegro (27 percentage points). For both technologies, availability is highest in the lowlands of northern Serbia and lowest in the mountainous south of the region, in Montenegro, North Macedonia and northern Albania. These shares are land eligibility only; the capacities in [Table 1](#tbl-capacity) are further reduced by land-use sharing, the country haircut and the screening-LCOE threshold.

[Table A1](#tbl-stepwise) and Figures [A1](#fig-a1)–[A6](#fig-a6) ([Annex A](#sec-annex-stepwise)) show how much land each rule removes when the rules are applied one after another, in the order used by RESource: protected and sensitive areas, terrain slope, land cover, then airports. For solar, land cover removes the most land in every country (30–59 percentage points of country area). For wind, slope removes the most land in Albania, Montenegro and Bosnia and Herzegovina. In North Macedonia and Kosovo the protected and sensitive areas remove the most. In Serbia land cover removes the most. Airport buffers remove less than 0.05 percentage points everywhere. A rule's loss depends on its position in the sequence, because each rule can only remove land that earlier rules have left. The losses therefore show the contribution of each rule in this order, not its effect on its own.

![<a id="fig-land"></a>**Figure 3. Share of land available for utility-scale solar PV (left) and onshore wind (right) after all exclusions, by ERA5 cell, Western Balkans (WB6).** Shading gives the share of each 0.25° × 0.25° ERA5 cell, clipped to the country boundary, that remains after the land-cover, slope, protected-area and airport rules of [Section 4.2](#sec-land) (0 % = fully excluded, 100 % = fully eligible). Labels give each country's eligible area as a share of its total land area. Thin white lines are GADM level-1 boundaries; thick lines are country borders. Land availability is independent of the weather year; the year is stated for consistency with the other figures.](figures/WB6_capacity_and_profiles_2025_Figure3_Land_availability.png)

> Source: CORINE Land Cover 2018, GAEZ v4 slope and exclusion masks and OpenStreetMap aeroway features, applied in the land-availability stage of the RESource regional runs `VRElow_2025_20261210` (configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), `lands` and `filters` blocks); country shares are area-weighted sums over the cells. Reproduce in the dash Layers tab (Land availability) and the developable-share summary card.

## 4.3 Capacity density, cost and grid connection <a id="sec-cost"></a>

| Parameter | Solar | Wind |
|---|---|---|
| Land-use intensity (MW/km²) | 1.45 | 3.0 |
| Technology | Utility PV, crystalline Si; yield model with dual-axis tracking (`tracking: dual`) | Senvion 3.2M114 power curve (3.2 MW, 114 m rotor, OEDB), with the Global Wind Atlas IEC class 3 wind correction |
| Cost source | NREL ATB 2024, Utility PV Class 5, moderate | NREL ATB 2024, land-based wind T3, moderate |
| CAPEX (USD/kW) | 1,367 | 1,565 |
| Fixed O&M (USD/kW-yr) | 23.8 | 40.4 |
| Economic life (years) | 20 | 20 |
| Discount rate | 7 % | 7 % |

: Table 6. Technology, land-use intensity and cost parameters for utility-scale solar PV and onshore wind. <a id="tbl-tech"></a>

> Source: WB6 base configuration (`technology → resource_specs` and `technology → annual_technology_baseline` blocks): land-use intensities after the PyPSA-Eur defaults; costs from NREL ATB 2024, moderate scenario (Utility PV Class 5; land-based wind, Turbine Technology 3); Senvion 3.2M114 power curve from the Open Energy Platform turbine library.

Screening LCOE for each cell includes a connection cost to the nearest grid node: 2.6 million
USD per km for new connection and 0.56 million USD per km for line rebuild, both as
configured in RESource
(`grid_connection_cost_per_Km`, `tx_line_rebuild_cost` in [`config/WB6/base.yaml`](../../../config/WB6/base.yaml)).
The configuration attributes both values to MISO (Midcontinent Independent System Operator,
United States) transmission cost estimates. These are US costs applied unchanged to the Western Balkans. This is the same MISO source used in the British Columbia application \[[1](#ref-islam2026bc)\]<!--cite: @islam2026bc-->. Grid nodes are taken from OpenStreetMap power infrastructure, searched within 200 km. Cheaper, closer cells
rank higher.

**How to read the screening LCOE.** Following the British Columbia application of
RESource \[[1](#ref-islam2026bc)\]<!--cite: @islam2026bc-->, each cell is ranked by a screening levelised cost of
electricity,

$$\text{screening LCOE}_i = \frac{\text{CRF}\cdot C_i^{\text{cap}} + \text{FOM}_i}{E_i}\quad[\text{USD/MWh}],$$

where $C_i^{\text{cap}}$ is plant capital plus grid-connection capital, CRF the capital
recovery factor at the discount rate and economic life of [Table 6](#tbl-tech),
$\text{FOM}_i$ the annual fixed O&M and $E_i$ the annual energy yield of the cell for
weather year 2025. It is a relative, LCOE-like ranking metric, not an
investment-grade LCOE: it omits financing structure, taxes, permitting, curtailment
and market revenue, and uses a single United States cost basis for all six countries.
Differences between cells and clusters are therefore meaningful, and a lower value
marks a site that yields more energy per unit of capital and grid access. Absolute
values are comparable only with other screening-LCOE values computed under the same
assumptions; they should not be compared directly with auction prices without
calibration to regional costs ([Section 5.5](#sec-auctions)). The thresholds of
100 USD/MWh (solar) and 130 USD/MWh (wind) are screening cut-offs on this metric.

![<a id="fig-lcoe"></a>**Figure 4. Screening levelised cost of electricity (screening LCOE) by ERA5 cell for solar (left) and onshore wind (right), Western Balkans (WB6), weather year 2025.** Colours give cell screening LCOE in USD/MWh, including grid connection ([Section 4.3](#sec-cost)); darker cells are cheaper. Light-grey cells lie above 100 USD/MWh for solar or 250 USD/MWh for wind (a display limit only), or have no developable land. Labels give each country's developable capacity in GW after the 40/60 land-use split and the country haircut ([Section 4.4](#sec-sharing)), before the screening LCOE threshold; they correspond to the "after haircut" columns of [Table 8](#tbl-steps). The capacities in Tables [1](#tbl-capacity) and [2](#tbl-clusters) are lower because they also apply the threshold.](figures/WB6_capacity_and_profiles_2025_Figure4_LCOE_cells.png)

> Source: cost stage of the RESource regional runs `VRElow_2025_20261210` (configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), `economic_parameters`, `technology` and `infrastructure` blocks, ERA5 weather year 2025). Reproduce in the dash Layers tab (Cost score (LCOE)) and its "Publication" export.

## 4.4 Shared land between solar and wind, and haircuts <a id="sec-sharing"></a>

The technical capacity of a cell is its available land × land-use intensity. Two
reductions are then applied, in this order.

**1. Land-use sharing.** Most cells have land that suits both solar and wind. The
wind land-cover set overlaps heavily with the solar set ([Table 4](#tbl-clc)), so the two would
double-count the same land. In every cell with developable land for both, solar keeps
**40 %** and wind keeps **60 %** of its technical capacity. Cells that suit only one
technology keep 100 % for that technology.

**2. Country haircut.** The land kept is mostly farmland and pasture. Developing all
of it is unlikely, given setbacks and public acceptance. A country-specific factor
was set from population density and the share of farmland layers:

| Country | Solar factor | Wind factor |
|---|---:|---:|
| Albania | 0.70 | 0.60 |
| Bosnia and Herzegovina | 0.70 | 0.60 |
| Kosovo | 0.65 | 0.50 |
| Montenegro | 0.70 | 0.65 |
| North Macedonia | 0.80 | 0.70 |
| Serbia | 0.70 | 0.55 |

: Table 7. Country-specific capacity haircut factors applied after land-use sharing. The retained land is mainly farmland and pasture, where regulatory permitting, setbacks and public acceptance make development of the full technical potential unlikely. A uniform factor for all countries was judged to misrepresent national differences in acceptance; each factor was therefore set by expert judgement from a population-density map and the share of the retained agricultural and livestock land-cover layers. The factors have not been calibrated against permitting data or tested for sensitivity ([Section 6](#sec-limitations)). <a id="tbl-haircut"></a>

> Source: WB6 study deck of 12 April 2026, slides 37–38 (removed from the repository on 11 December 2026; retrieve it with `git show 931f3de:"notebooks/studies_WB6/2026 04 12 - WB6_RESource.pptx"`); applied in the study post-processing stage after land-use sharing.

[Table 8](#tbl-steps) shows the effect of each step on capacity before the screening LCOE threshold.

| Country | Cells (shared) | Solar technical | after sharing | after haircut | Wind technical | after sharing | after haircut |
|---|---:|---:|---:|---:|---:|---:|---:|
| Albania | 71 (70) | 14,019 | 5,607 | 3,925 | 32,039 | 19,229 | 11,537 |
| Bosnia and Herzegovina | 127 (124) | 27,925 | 11,170 | 7,819 | 78,670 | 47,202 | 28,321 |
| Kosovo | 35 (32) | 6,479 | 2,592 | 1,685 | 16,965 | 10,182 | 5,091 |
| Montenegro | 41 (37) | 4,187 | 1,675 | 1,172 | 19,630 | 11,802 | 7,671 |
| North Macedonia | 61 (56) | 8,143 | 3,259 | 2,607 | 26,318 | 15,809 | 11,066 |
| Serbia | 190 (183) | 60,581 | 24,233 | 16,963 | 139,503 | 83,712 | 46,041 |

: Table 8. Capacity (MW) by country after each reduction step, before the screening LCOE threshold. *Cells (shared)* gives the number of unique ERA5 cells with developable land and, in brackets, those developable for both technologies (land-use sharing itself is applied per cell piece); <a id="tbl-steps"></a>

> Source: RESource regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units): *technical* is the cell potential capacity of the stores (dash summary cards); the later columns are the land-use sharing and haircut steps of the study post-processing stage.

**How to read Table 8.** The columns are capacity in MW, and each one follows from the one before:

- **Technical:** all eligible land × land-use intensity (1.45 MW/km² for solar, 3.0 MW/km² for wind;
  [Table 6](#tbl-tech)). This is the capacity if every eligible km² were used for that technology alone.
- **After sharing:** technical capacity after the 40/60 land split. In a cell piece where land suits
  both technologies, solar is counted at 40 % and wind at 60 %; pieces that suit only one
  technology keep 100 %. Almost all cells suit both, so this column is close to 40 % of the
  technical value for solar and 60 % for wind.
- **After haircut:** the after-sharing value × the country factor in [Table 7](#tbl-haircut).

Example, Albania: solar 14,019 MW technical → 5,607 MW after sharing (14,019 × 0.40) →
3,925 MW after haircut (5,607 × 0.70). Wind 32,039 MW → 19,229 MW (slightly above 60 %, because
a few pieces suit wind only) → 11,537 MW (19,229 × 0.60). The screening-LCOE threshold
([Section 4.5](#sec-clustering)) is applied after this table and gives the capacities in
[Table 1](#tbl-capacity).

## 4.5 Screening-LCOE thresholds and clustering <a id="sec-clustering"></a>

- **Solar:** cells with screening LCOE ≤ 100 USD/MWh are kept and combined into one cluster per
  country.
- **Wind:** cells with screening LCOE ≤ 130 USD/MWh are kept. Within each country the
  kept cell pieces are first combined into whole ERA5 cells (capacity summed, screening LCOE
  capacity-weighted; [Section 4.6](#sec-cellpieces)). The ERA5 cells are sorted by screening
  LCOE to form the country's wind supply curve, which is cut into *k* bands of near-equal
  capacity, where *k* = min(5, ⌊country wind capacity ÷ 100 MW⌋). Each ERA5 cell goes to the
  band that contains the midpoint of its capacity on the cumulative curve, so no cell is split
  and bands are near-equal rather than equal. A band smaller than 100 MW is merged into the
  neighbouring band whose screening LCOE is closer (the cheaper one on a tie), smallest band
  first. No cluster crosses a country border; clusters are cost bands and need not be
  contiguous. The rule is implemented in `RESource.cost_bands.capacity_bands`.
- **Why a capacity minimum.** Each band is offered to the downstream capacity-expansion model as
  one investment option, so it must be large enough to be built. A band below 100 MW is
  considered not viable as an investment; this threshold is the analyst's assumption
  ([Section 1](#sec-summary) note). Bands of equal capacity, rather than of equal numbers of
  cells, keep the cheap end of a small country's supply curve as an option of its own: with
  eleven eligible ERA5 cells, a rule of at least ten cells per band would give North Macedonia
  a single wind cluster at its country average of 112 USD/MWh, whereas its cheapest band offers
  417 MW at 93 USD/MWh.

## 4.6 Cell pieces and ERA5 cells: issue and choice <a id="sec-cellpieces"></a>

> **Issue.** RESource cuts each 0.25° ERA5 cell (about 20 × 28 km) along municipality
borders, so a cell that touches three municipalities becomes three rows of the cell
table ("cell pieces"). Each piece has its own land area, capacity, grid distance and
screening LCOE, but all pieces of one ERA5 cell share the same hourly weather and
therefore the same capacity-factor profile. The wind clusters of this study list 426
pieces in only 218 ERA5 cells, the solar clusters 787 pieces in 382 cells. If pieces
were banded separately, two pieces of one ERA5 cell could fall into neighbouring cost
bands and give both bands the same weather series, and piece counts would overstate the
weather diversity behind each profile.
>> **Decision and Choice.** Cells are counted and clustered as unique ERA5 cells. Pieces are combined
into their ERA5 cell before the cost-band cut, each ERA5 cell belongs to exactly one
cluster, and every reported cell count ([Tables 2](#tbl-clusters) and [8](#tbl-steps),
[Figure 5](#fig-profiles)) is a count of unique ERA5 cells. Pieces are kept for capacity and
cost, where the municipality split carries real information.
>>> **Why (Rationale).** A cluster profile is the capacity-weighted mean of the weather of its
cells, and only unique ERA5 cells add independent weather series. Keeping each cell whole
also keeps the band profiles distinct: no two bands share a weather series.
>>>>**Consequence.** Bands are near-equal rather than equal in capacity, because a cell cannot
be split. Across countries they range from 244 MW (MK_wind_2) to 6,220 MW (RS_wind_1); within
a country the largest band is 1.1 (Serbia) to 1.8 (Kosovo) times the smallest. Where a few
large cells dominate, a band holds only one or two ERA5 cells (MK_wind_2 and MK_wind_5 one
each; ME_wind_1, XK_wind_3 and MK_wind_4 two each), so its profile is the weather of one or
two locations and is smoothed much less than the Serbian bands of 17–26 cells. Country
capacities do not depend on the banding ([Table 1](#tbl-capacity)), because the threshold,
not the clustering, decides which capacity is kept.

# 5. Comparison with published data <a id="sec-comparison"></a>

> **Note on how this section was compiled.** The reference data in this section were found with Google searches and AI-assisted (Claude) searches, and then compiled by AI. They are not a systematic literature review. Before you cite any of these numbers, check it against its primary source, using the [V]/[K]/[?] tags below.

This section compares the model with what exists or has been published for the six
countries. All reference data were collected on 2026-12-10; each number carries a tag
in [`WB6_capacity_and_profiles_2025_Literature_Verification.md`](WB6_capacity_and_profiles_2025_Literature_Verification.md): [V] the primary page
was opened and read, [K] known from a search snippet or a secondary page that was not
opened, [?] uncertain or conflicting. Numbers marked "(calc)" there are capacity
factors computed from a stated annual generation and capacity. The site comparison in
[Section 5.3](#sec-sites) is produced by [`scripts/wb6_site_check.py`](../scripts/wb6_site_check.py) and stored in
[`stats/WB6_capacity_and_profiles_2025_Site_check.csv`](stats/WB6_capacity_and_profiles_2025_Site_check.csv).

## 5.1 Installed capacity against developable capacity <a id="sec-installed"></a>

| Country | Installed wind 2024 (MW) | Installed solar 2024 (MW) | Developable wind, [Table 1](#tbl-capacity) | Developable solar, [Table 1](#tbl-capacity) |
|---|---:|---:|---:|---:|
| Albania | 0 | 307 | 4,126 | 3,868 |
| Bosnia and Herzegovina | 219 | 212 | 9,564 | 6,129 |
| Kosovo | 138 (sum of plants) | not found | 2,731 | 1,596 |
| Montenegro | 118 | 30 | 4,686 | 1,122 |
| North Macedonia | 74 | 833 | 1,671 | 2,469 |
| Serbia | 604 | 241 | 30,161 | 13,862 |
| WB6 total | 1,153 | 1,623 (without Kosovo) | 52,938 | 29,047 |

: Table 9. Installed wind and solar capacity at end-2024 against the developable capacity of this study (MW). For Kosovo, the IRENA profile was not reachable; the wind value is the sum of Selac, Kitka and Golesh before Zatriq (70 MW) came online in 2026. A regional total of about 1.0 GW wind and 1.0 GW solar at end-2023 appears in an OECD chapter seen only as a search snippet [K]. <a id="tbl-installed"></a>

> Source: installed capacity at end-2024 from the IRENA country profiles \[[2](#ref-irena2025profiles)\]<!--cite: @irena2025profiles-->; for Kosovo, the sum of the plant capacities reported in \[[3](#ref-bgen2026zatriq),[4](#ref-ero2025annual)\]<!--cite: @bgen2026zatriq; @ero2025annual-->. All values were retrieved on 2026-12-10 and tagged [V]/[K]/[?] in the study's literature-verification record. Developable capacity is from the RESource regional runs `VRElow_2025_20261210` (configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025), after the study post-processing stage (land-use sharing, country haircut and screening-LCOE threshold), as in [Table 1](#tbl-capacity).

The developable capacity is about 45 times the installed wind and 18 times the
installed solar capacity (totals in [Table 9](#tbl-installed)), as expected for a potential study. Every project in the
current pipeline fits inside it: Štip 400 MW, Čibuk 2 155 MW and the permitted
Vetrozelena 291 MW for wind \[[5](#ref-bgen2025dren),[6](#ref-wikipedia2026serbiawind)\]<!--cite: @bgen2025dren; @wikipedia2026serbiawind-->, Stolac 125 MW
and Bitola 134 MW for solar \[[7](#ref-pvmag2025stolac)\]<!--cite: @pvmag2025stolac-->. One country stands out: North
Macedonia already has 833 MW of solar, a third of the 2,469 MW this study calls
developable, which suggests that either the IRENA figure includes much rooftop and
distributed PV, or the solar screen for North Macedonia is tight (its solar cells
keep only 18–27 % of their area at the two plants checked in [Table 11](#tbl-sites)).

## 5.2 Technical potential against published estimates <a id="sec-potential"></a>

| Country | Wind: this study, technical / after thresholds | Wind: IRENA 2017 technical | Wind: national studies | Solar: this study, technical / after thresholds | Solar: IRENA 2017 technical | Solar: national studies |
|---|---:|---:|---:|---:|---:|---:|
| Albania | 32,039 / 4,126 | 7,483 | not found | 14,019 / 3,868 | 2,378 | not found |
| Bosnia and Herzegovina | 78,670 / 9,564 | 13,141 | not found | 27,925 / 6,129 | 2,964 | not found |
| Kosovo | 16,965 / 2,731 | 2,329 | 1,200 (World Bank 2020) | 6,479 / 1,596 | 581 | 3,600 (World Bank 2020) |
| Montenegro | 19,630 / 4,686 | 2,936 | 650 low-conflict (TNC 2026); about 400 in the 2030 strategy [K] | 4,187 / 1,122 | 723 | 15,630 low-conflict (TNC 2026) |
| North Macedonia | 26,318 / 1,671 | 4,940 | not found | 8,143 / 2,469 | 1,480 | not found |
| Serbia | 139,503 / 30,161 | 29,670 | 11,500 "technically usable" | 60,581 / 13,862 | 6,902 | 24,000 (about half rooftop) |

: Table 10. Technical and screened potential of this study against published estimates (MW). *This study* gives technical potential ([Table 8](#tbl-steps)) and capacity after thresholds ([Table 1](#tbl-capacity)); *IRENA 2017* is suitability-screened technical potential. <a id="tbl-potential"></a>

> Source: published estimates from IRENA 2017 suitability-screened technical potential \[[8](#ref-irena2017see)\]<!--cite: @irena2017see-->; Kosovo from the WBIF 2021 report citing a World Bank 2020 study \[[9](#ref-wbif2021kosovo)\]<!--cite: @wbif2021kosovo-->; Montenegro from the TNC 2026 smart-siting guide \[[10](#ref-tnc2026montenegro)\]<!--cite: @tnc2026montenegro-->; Serbia from \[[11](#ref-durisic2022serbia)\]<!--cite: @durisic2022serbia-->. All were retrieved on 2026-12-10 and tagged in the study's literature-verification record. Values for this study come from the RESource regional runs `VRElow_2025_20261210` (configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025): *technical* is the cell potential capacity of the stores ([Table 8](#tbl-steps), dash summary cards), and *after thresholds* is the post-processed capacity of [Table 1](#tbl-capacity).

The technical potential of this study is four to seven times IRENA's for wind and five
to eleven times for solar. The difference is screening, not resource: IRENA kept only
land scoring at least 60 % on six criteria that include population density and
distance to the grid, whereas the screen here is a land-cover class list, a slope
limit and protected areas ([Section 4.2](#sec-land)). After the screening LCOE thresholds the wind totals of
this study fall within a factor of two of IRENA in five of six countries (Serbia 30.2 GW
against 29.7 GW; Montenegro and Kosovo above IRENA, Bosnia and Albania below); North
Macedonia keeps only a third of IRENA's figure. Solar after thresholds is 1.5 to 2.8
times IRENA 2017, but close to the roughly 12 GW of utility-scale potential implied for Serbia by Đurišić and Škrbić
(half of 24 GWp) and below the World Bank figure for Kosovo. The spread between
published studies is as large as the spread between them and this study; the capacity
numbers are decided by screening rules and should be read with [Section 4](#sec-method) in hand.
Montenegro is the exception in both directions: the wind figure here (4.7 GW) is above
every published estimate, which [Section 5.4](#sec-cf) links to overstated wind speeds, and the
solar figure (1.1 GW) is far below the 15.6 GW of low-conflict land in the TNC smart
siting guide, because the slope and land-cover rules of this study remove most
Montenegrin solar land.

## 5.3 Location of existing plants within the modelled cost ranking <a id="sec-sites"></a>

[Table 11](#tbl-sites) lists every operating or commissioning wind farm of at least 20 MW that the
reference search found, the first Albanian wind farm (permitted for 2028), and six
utility-scale solar plants. For each, the ERA5 cell containing it is looked up in the
regional store, and the table gives the cell's cost band in [Table 2](#tbl-clusters), its screening LCOE and mean
CF, its Global Wind Atlas wind speed and its share of land kept. Coordinates come from
the cited source where it states them ("src") and otherwise from the town named in the
source ("town", about ±0.1°, adequate to pick a 0.25° cell but not a plant site).

| Plant | MW | Cost band | Cell screening LCOE (USD/MWh) | Cell CF | Reported CF | GWA (m/s) | Land kept |
|---|---:|---|---:|---:|---:|---:|---:|
| Čibuk 1, Kovin (RS) \[[12](#ref-ebrd2019cibuk)\]<!--cite: @ebrd2019cibuk--> | 158 | RS_wind_2 | 84.2 | 0.269 | 0.32 [K] | 6.0 | 0.78 |
| Krivača, Golubac (RS) \[[13](#ref-bgen2024krivaca)\]<!--cite: @bgen2024krivaca--> | 105.6 | RS_wind_5 | 112.7 | 0.235 | 0.335 (calc) | 5.4 | 0.10 |
| Kovačica (RS) \[[6](#ref-wikipedia2026serbiawind)\]<!--cite: @wikipedia2026serbiawind--> | 104.5 | RS_wind_3 | 87.2 | 0.278 | – | 5.7 | 0.85 |
| Košava I, Vršac (RS) \[[6](#ref-wikipedia2026serbiawind)\]<!--cite: @wikipedia2026serbiawind--> | 69 | RS_wind_2 | 84.8 | 0.266 | – | 5.8 | 0.67 |
| Alibunar (RS) \[[6](#ref-wikipedia2026serbiawind)\]<!--cite: @wikipedia2026serbiawind--> | 42 | RS_wind_1 | 71.6 | 0.319 | – | 6.3 | 0.58 |
| Mesihovina, Tomislavgrad (BA) \[[14](#ref-kfw2022mesihovina)\]<!--cite: @kfw2022mesihovina--> | 50.6 | BA_wind_1 | 55.4 | 0.390 | 0.365 (calc) | 7.3 | 0.77 |
| Podveležje, Mostar (BA) \[[15](#ref-serbiaenergy2023bih)\]<!--cite: @serbiaenergy2023bih--> | 48 | BA_wind_2 | 85.3 | 0.258 | 0.29 | 5.8 | 0.76 |
| Jelovača, Tomislavgrad (BA) \[[15](#ref-serbiaenergy2023bih)\]<!--cite: @serbiaenergy2023bih--> | 36 | BA_wind_1 | 55.4 | 0.390 | 0.36 | 7.3 | 0.77 |
| Ivovik, Livno (BA) \[[16](#ref-bgen2025ivovik)\]<!--cite: @bgen2025ivovik--> | 84 | BA_wind_2 | 76.2 | 0.289 | – | 6.2 | 0.38 |
| Krnovo, Nikšić (ME) \[[17](#ref-masdar2026krnovo),[18](#ref-wikipedia2026montenegro)\]<!--cite: @masdar2026krnovo; @wikipedia2026montenegro--> | 72 | ME_wind_1 | 53.7 | 0.404 | 0.317 (calc) | 5.3 | 0.62 |
| Možura, Bar/Ulcinj (ME) \[[18](#ref-wikipedia2026montenegro),[19](#ref-bgen2019mozura)\]<!--cite: @bgen2019mozura; @wikipedia2026montenegro--> | 46 | above 130 | 159.5 | 0.138 | 0.278 (calc) | 4.4 | 0.40 |
| Gvozd, Nikšić (ME) \[[18](#ref-wikipedia2026montenegro),[20](#ref-bgen2026gvozd)\]<!--cite: @bgen2026gvozd; @wikipedia2026montenegro--> | 54.6 | ME_wind_2 | 59.2 | 0.406 | 0.314 (calc) | 6.4 | 0.74 |
| Bogdanci (MK) \[[21](#ref-esm2017bogdanci)\]<!--cite: @esm2017bogdanci--> | 36.8 | MK_wind_1 | 85.7 | 0.253 | 0.31 (calc) | 5.7 | 0.11 |
| Bogoslovec, Sveti Nikole (MK) \[[22](#ref-bgen2024bogoslovec)\]<!--cite: @bgen2024bogoslovec--> | 36 | MK_wind_4 | 129.4 | 0.191 | – | 4.8 | 0.52 |
| Dren, Demir Kapija (MK) \[[5](#ref-bgen2025dren)\]<!--cite: @bgen2025dren--> | 44 | MK_wind_2 | 103.9 | 0.230 | – | 5.1 | 0.37 |
| Bajgora/Selac, Mitrovica (XK) \[[23](#ref-ebrd2019bajgora),[24](#ref-wikipedia2026kosovo)\]<!--cite: @ebrd2019bajgora; @wikipedia2026kosovo--> | 105 | XK_wind_1 | 68.6 | 0.327 | – | 5.4 | 0.41 |
| Kitka, Kamenica (XK) \[[3](#ref-bgen2026zatriq),[24](#ref-wikipedia2026kosovo)\]<!--cite: @bgen2026zatriq; @wikipedia2026kosovo--> | 32.4 | XK_wind_2 | 96.2 | 0.261 | – | 5.7 | 0.65 |
| Zatriq, Rahovec (XK) \[[3](#ref-bgen2026zatriq)\]<!--cite: @bgen2026zatriq--> | 70 | XK_wind_5 | 121.4 | 0.179 | 0.302 (calc) | 4.8 | 0.70 |
| Spille, Rrogozhinë (AL, planned 2028) \[[25](#ref-bgen2026spille)\]<!--cite: @bgen2026spille--> | 72.6 | AL_wind_5 | 128.7 | 0.183 | – | 4.4 | 0.73 |
| Karavasta, Fier (AL, solar) \[[26](#ref-ebrd2023karavasta)\]<!--cite: @ebrd2023karavasta--> | 140 | AL_solar_1 | 91.4 | 0.229 | – | – | 0.40 |
| Bileća EFT (BA, solar) \[[27](#ref-bgen2025bileca)\]<!--cite: @bgen2025bileca--> | 60 | BA_solar_1 | 82.4 | 0.219 | 0.19 [K] | – | 0.59 |
| Stolac (BA, solar, construction) \[[7](#ref-pvmag2025stolac)\]<!--cite: @pvmag2025stolac--> | 125 | BA_solar_1 | 80.3 | 0.223 | 0.183 (calc) | – | 0.72 |
| Novaci (MK, solar) \[[28](#ref-bgen2023novaci)\]<!--cite: @bgen2023novaci--> | 55 | MK_solar_1 | 83.5 | 0.214 | 0.176 (calc) | – | 0.18 |
| Oslomej 1, Kičevo (MK, solar) \[[29](#ref-ebrd2022oslomej)\]<!--cite: @ebrd2022oslomej--> | 10 | MK_solar_1 | 87.2 | 0.213 | 0.171 (calc) | – | 0.27 |
| Ada, Utrine (RS, solar) \[[30](#ref-bgen2025ada)\]<!--cite: @bgen2025ada--> | 27 | RS_solar_1 | 95.7 | 0.195 | 0.14 (calc, DC) | – | 0.73 |

: Table 11. Operating and planned plants against the model cell that contains them. *Cell CF* is the annual mean capacity factor of the cell for weather year 2025 with the turbine of [Table 6](#tbl-tech); *reported CF* is the plant's own long-term or expected value, so differences of a few points are expected. *Land kept* is the share of the cell area available for the technology. <a id="tbl-sites"></a>

> Source: plant capacity, location and reported output from the references in the first column (retrieved 2026-12-10); model values are those of the containing ERA5 cell in the regional runs `VRElow_2025_20261210` (one per country; configuration [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), ERA5 weather year 2025, GADM 4.1 level-1 units).

Of the 18 operating or commissioning wind farms, 6 lie in the cheapest band of their
country and 7 in the second, so 13 of 18 (72 %) are in the two cheapest bands, which hold
only 36–42 % of each country's eligible wind capacity. Kovačica is in the third band,
Bogoslovec in the fourth, Krivača and Zatriq in the fifth, and Možura above the threshold.
The misses arise where a 0.25° cell does not represent the plant site. Krivača's cell keeps
only 10 % of its land for wind (22 MW of potential against 105.6 MW built), because the
slope rule of [Table 5](#tbl-slope) removes the ridge where the turbines stand; Možura's cell
averages the Adriatic coastal plain with the hill and reaches only 4.4 m/s in the Global Wind
Atlas mean; Zatriq's cell, located from the town of Rahovec, has a mean CF of 0.179 against
the 0.302 expected for the plant; Bogoslovec's cell sits at 129.4 USD/MWh, at the threshold;
and Kovačica is located from its town centre, near the corner of the cell it selects, so its
band is uncertain. All six solar plants are in their country's solar cluster. Where a cell
hosts a real plant, the cell's own potential is at least the built capacity in every case but
Krivača (and Bogdanci, 58 MW potential against 36.8 MW built plus 13.8 MW planned, is close).

## 5.4 Capacity factors <a id="sec-cf"></a>

For the ten wind farms with a reported capacity factor, the model cell is on average
0.027 lower (mean absolute difference 0.074). The errors are not random:

- **Bosnia and Herzegovina** agrees within ±0.03 (Mesihovina 0.390 against 0.365,
  Jelovača 0.390 against 0.36, Podveležje 0.258 against 0.29). The national wind utilisation
  of 30 % in 2023 \[[2](#ref-irena2025profiles)\]<!--cite: @irena2025profiles--> and the
  2022 fleet average of 33 % \[[15](#ref-serbiaenergy2023bih)\]<!--cite: @serbiaenergy2023bih--> lie
  between BA_wind_2 (0.273) and BA_wind_1 (0.340), the two bands that hold the four Bosnian plants.
- **Inland Montenegro** is overstated by about 0.09 (Krnovo 0.404 against 0.317,
  Gvozd 0.406 against 0.314). This is the saturation described in [Section 6](#sec-limitations): the
  two cells of ME_wind_1 sit at rated output in 15.5 % of cell-hours, those of ME_wind_2 in
  10.3 %. The capacity-weighted mean CF of all Montenegrin wind bands (0.296) is close to the
  national utilisation of 30 %, but the cheapest bands, ME_wind_1 (885 MW, mean CF 0.416,
  53 USD/MWh) and ME_wind_2 (977 MW, 0.353, 68 USD/MWh), are overstated, and Montenegro's
  wind capacity (4,686 MW, [Table 1](#tbl-capacity)) is an upper bound.
- **Ridge and coastal sites** are understated by 0.05 to 0.14 (Krivača −0.10,
  Zatriq −0.12, Možura −0.14, Bogdanci −0.06, Čibuk 1 −0.05): the plant occupies the
  windiest part of a cell whose mean the model uses. North Macedonia's national
  utilisation of 33 % \[[2](#ref-irena2025profiles)\]<!--cite: @irena2025profiles--> against 0.19–0.25 for its five wind bands (capacity-weighted 0.218)
  points the same way. Serbia's 27 % national figure lies between RS_wind_1 (0.299) and the
  capacity-weighted mean of all Serbian wind clusters (0.247).

For solar, the model cells give 0.195–0.229 while the plants report 0.14–0.19.
The yield model assumes dual-axis tracking ([Table 6](#tbl-tech)), whereas these plants are
fixed-tilt or single-axis arrays, so the model cells are expected to sit above the
plants; the size of that tracking gain is not quantified in this study. The national
solar utilisation of 22 % for Albania \[[2](#ref-irena2025profiles)\]<!--cite: @irena2025profiles--> matches the Albanian cells
(0.222–0.229) directly. Users who model fixed-tilt PV should re-run with the
`tracking` key of [`config/WB6/base.yaml`](../../../config/WB6/base.yaml) changed rather than scale these profiles.

## 5.5 Screening LCOE against auction prices <a id="sec-auctions"></a>

Recent competitive prices in the region (EUR/MWh, contracts for difference): Serbia
2025 wind 53.6–68.3 under a 79 ceiling and solar 50.9–59.0 under 72
\[[31](#ref-bgen2025serbiaauction2)\]<!--cite: @bgen2025serbiaauction2-->; Serbia 2023 wind 64.5–79.0 \[[32](#ref-bgen2023serbiaauction1)\]<!--cite: @bgen2023serbiaauction1-->;
Albania 2023 wind 44.9–75.0 \[[33](#ref-ebrd2023albaniawind)\]<!--cite: @ebrd2023albaniawind--> and 2024 solar 39.7 lowest, 51.3
average \[[34](#ref-bgen2024albaniasolar)\]<!--cite: @bgen2024albaniasolar-->; Kosovo 2024 solar 48.9 \[[35](#ref-bgen2024kosovosolar)\]<!--cite: @bgen2024kosovosolar--> and
2026 wind 75.9 \[[36](#ref-bgen2026kosovowind)\]<!--cite: @bgen2026kosovowind-->; Montenegro's 2025 solar auction (ceiling 65) was
annulled \[[37](#ref-serbiaenergy2026montenegro)\]<!--cite: @serbiaenergy2026montenegro-->. No 2023–2025 auction prices were found for
Bosnia and Herzegovina or North Macedonia. The IRENA global weighted averages for 2024
are 34 USD/MWh for onshore wind and 43 USD/MWh for utility PV \[[38](#ref-irena2025costs)\]<!--cite: @irena2025costs-->.

The cheapest wind cluster of each country costs 53–93 USD/MWh ([Table 2](#tbl-clusters)). At the 2025
average ECB reference rate of 1.13 USD per EUR \[[39](#ref-bof2025fx)\]<!--cite: @bof2025fx-->, the Serbian 2025
wind bids are 61–77 USD/MWh against RS_wind_1 at 76; Albania's bids 51–85 against
AL_wind_1 at 75; Kosovo's 86 against XK_wind_1 at 78. The cheapest wind band therefore lies
within the range of accepted bids in Serbia (near its upper end) and Albania, and below the
Kosovo bid. Solar is not: the solar clusters
cost 85–92 USD/MWh while the auctions cleared at 45–67 USD/MWh, a factor of 1.3 to 2.
The cause is the cost basis of [Table 6](#tbl-tech), which is a United States utility-scale
tracking plant from NREL ATB 2024 (Utility PV Class 5, whose cost basis is single-axis
tracking; 1,367 USD/kW) financed at 7 % real, whereas
regional EPC costs and CfD-backed financing are lower, and some auction designs
exclude grid connection. The 100 USD/MWh solar threshold therefore works as a relative
screen (it keeps 21–130 ERA5 cells per country), but absolute solar screening LCOE should be
calibrated to regional costs before it is compared with auction results.

## 5.6 Implications for the use of the results <a id="sec-implications"></a>

1. The cost ranking is sound: 13 of the 18 operating wind farms lie in the two cheapest bands
   of their country, which hold about 40 % of its eligible capacity, and the misses are
   explained by cell size, a town-level location or a cell at the threshold.
2. ME_wind_1, ME_wind_2 and the Montenegro total are upper bounds until the Global
   Wind Atlas rescaling is capped or validated against measured output.
3. Ridge sites are under-represented at 0.25°: a finer land-availability or sub-cell
   wind analysis would recover Krivača- and Možura-type sites (RESource roadmap).
4. Solar screening LCOE needs a regional cost basis; the solar capacities are not affected by
   this, but the solar cluster screening LCOE values in [Table 2](#tbl-clusters) are.
5. The North Macedonian solar figure should be checked against the composition of the
   833 MW installed before it is used as a ceiling.

# 6. Limitations and points to confirm <a id="sec-limitations"></a>

1. **The thresholds are provisional.** The screening LCOE limits (100 and 130 USD/MWh), the
   40/60 land split and the haircut factors come from the April 2026 study deck and
   publication notebook. None has been tested for sensitivity. Capacities change
   strongly with each of them. [Section 5](#sec-comparison) compares them with auction prices.
2. **The haircuts are expert judgement.** They come from population density and
   farmland proxies, not from a permitting dataset.
3. **The land split is a fixed rule.** The 40/60 split does not optimise which
   technology should use a given cell.
4. **The best wind clusters are overstated.** ME_wind_1 sits at rated output
   (CF ≥ 0.999) in 15.5 % of its member ERA5 cell-hours, BA_wind_1 in 10.8 %, ME_wind_2 in
   10.3 % and AL_wind_1 in 7.0 % ([`stats/WB6_capacity_and_profiles_2025_Profile_stats.csv`](stats/WB6_capacity_and_profiles_2025_Profile_stats.csv), written by
   [`scripts/wb6_profile_plot.py`](../scripts/wb6_profile_plot.py)).
   The Global Wind Atlas correction overstates wind at exposed coastal and mountain
   sites, so the power curve saturates; the same storms then trigger cut-out to zero
   ([Figure 5](#fig-profiles)). Treat the CF of these clusters as an upper bound until the GWA
   rescaling is capped or validated against measured output ([Section 5](#sec-comparison)).
5. **The time convention needs checking.** Profiles start at 09:00 local time, not
   midnight. Confirm that this matches the model the profiles feed into.
6. **The profiles are not adjusted.** Haircuts reduce capacity only. They do not
   change the CF profiles or screening LCOE.
7. **One weather year.** All results use 2025 only; inter-annual variability is not
   represented. Runs for 2023 and 2024 that predate the correction of the land-cover
   clipping projection were not retained; rerun
   `resource … --year 2023` to recreate them.
8. **Slope rule.** Only the GAEZ 30 arc-second slope layer was applied; the finer
   Copernicus DEM slope layer listed in the configuration was not on disk.
9. **The band rule is an assumption.** The 100 MW minimum per wind band and the cap of five
   bands per country are the analyst's choices. The minimum does not bind for weather year
   2025 ([Section 1](#sec-summary) note); a different cap would change band costs and
   profiles, but not country capacity.

# 7. Reproducibility <a id="sec-reproducibility"></a>

## 7.1 Inputs and code <a id="sec-inputs"></a>

- **Source code:** RESource (<https://github.com/DeltaE/RESource>), branch `main`,
  commit and working-tree state in [`provenance/WB6_capacity_and_profiles_2025_Input_Manifest.json`](provenance/WB6_capacity_and_profiles_2025_Input_Manifest.json).
- **Configuration:** [`config/WB6/scenarios/baseline.yaml`](../../../config/WB6/scenarios/baseline.yaml), which extends
  [`config/WB6/base.yaml`](../../../config/WB6/base.yaml), scenario `VRElow`, `--year 2025`.
- **Regional runs:** `results/WesternBalkanRegions/<code>/VRElow_2025_20261210/`
  (six stores, 5 min 54 s on 12 jobs; runtime log in the input manifest).
- **Post-processing:** `uv run python notebooks/studies_WB6/scripts/wb6_capacity_note.py --year 2025 --write-store` ([script](../scripts/wb6_capacity_note.py))
  writes [`clusters/WB6_2025_capacity_clusters.csv`](clusters/WB6_2025_capacity_clusters.csv), [`method_and_steps.json`](provenance/method_and_steps.json) (kept here in [`provenance/`](provenance/)) and the six
  profile files (copied into this folder), and puts the clusters into the stores.
- **[Figure 5](#fig-profiles):** `uv run python notebooks/studies_WB6/scripts/wb6_profile_plot.py --year 2025` ([script](../scripts/wb6_profile_plot.py)).
- **Figures [1](#fig-clusters)–[4](#fig-lcoe):** [`notebooks/studies_WB6/publication_plots.ipynb`](../publication_plots.ipynb) with
  `WEATHER_YEAR = 2025`, `DATESTAMP = '20261210'`; output folder in the input manifest.
- **Figures A1–A6 ([Annex A](#sec-annex-stepwise)):** drawn by the regional runs themselves; stacked with
  `uv run python notebooks/studies_WB6/scripts/wb6_stepwise_land_figures.py notebooks/studies_WB6/technical_note/figures` ([script](../scripts/wb6_stepwise_land_figures.py)).
- **Band-size sensitivity ([Section 1](#sec-summary) note):**
  `uv run python notebooks/studies_WB6/scripts/wb6_min_mw_sensitivity.py --year 2025` ([script](../scripts/wb6_min_mw_sensitivity.py)),
  copied to [`stats/WB6_capacity_and_profiles_2025_Min_MW_sensitivity.csv`](stats/WB6_capacity_and_profiles_2025_Min_MW_sensitivity.csv).
- **Existing wind farms ([Figure 1](#fig-clusters)):** [`data/validation_data/existing_VREs_WB6.csv`](../../../data/validation_data/existing_VREs_WB6.csv)
  (name, capacity, status and coordinate source per farm where known).
- **Checks:** [`stats/WB6_capacity_and_profiles_2025_Checks.csv`](stats/WB6_capacity_and_profiles_2025_Checks.csv) (dash against study outputs) and
  [`provenance/WB6_capacity_and_profiles_2025_Deliverables.sha256`](provenance/WB6_capacity_and_profiles_2025_Deliverables.sha256) (check from this folder with `sha256sum -c provenance/WB6_capacity_and_profiles_2025_Deliverables.sha256`).

**Reproducibility statement.** Every table, figure and number in this report can be regenerated from a clean, locked checkout (`uv sync --locked --all-extras`) with the configuration and commands listed above. The six country runs come from the RESource workflow. Everything else is produced from the country results by the scripts and notebook listed there. No value was edited by hand in an output file. One value has weaker provenance than the rest: the percentages in [Table A1](#tbl-stepwise) are copied from the panel titles of the run maps, because the workflow does not save them to a data file; regenerating the maps reproduces them. The grid connection costs are configured inputs taken from MISO transmission cost estimates, the same source used in the British Columbia application ([Section 4.3](#sec-cost)).

## 7.2 Reproducing the numbers in the RESource dash <a id="sec-dash"></a>

1. **Write the report's clusters into the stores.** Run once:
   `uv run python notebooks/studies_WB6/scripts/wb6_capacity_note.py --year 2025 --write-store` ([script](../scripts/wb6_capacity_note.py)).
   This applies the settings of this report (40/60 land sharing, country haircut, screening
   LCOE ≤ 100 USD/MWh for solar and ≤ 130 USD/MWh for wind, up to five wind cost bands of
   near-equal capacity, each of at least 100 MW). It saves the resulting clusters and their hourly profiles in each
   country store.
2. **Open the dash.** Open [`RESource_dash.html`](../../../RESource_dash.html) (repository root) in a web browser and load
   the six stores with the file picker:
   `results/WesternBalkanRegions/<code>/VRElow_2025_20261210/resources_WesternBalkanRegions_<code>_VRElow_2025_20261210.h5`
   (`AL BA XK ME MK RS`).
3. **Read the clusters.** The dash reads the stored clusters directly:
   - **Supply** tab (level *clusters*, the default): capacity and screening LCOE of each cluster
     ([Tables 1](#tbl-capacity) and [2](#tbl-clusters)).
   - **Map** tab, with the *clusters* overlay switched on: cluster outlines ([Figure 1](#fig-clusters)).
   - **Profiles** tab: hourly cluster profiles ([Table 3](#tbl-files)).

Do not use the **Cluster** tab to reproduce these clusters. It regroups cells with its own k-means on
location and cost, and no setting there reproduces the report's cost bands, land sharing or haircut.

# Annex A. Stepwise land exclusion by country <a id="sec-annex-stepwise"></a>

The four land rules of [Section 4.2](#sec-land) are applied in sequence:

1. GAEZ v4 protected and sensitive areas (classes 2–7, both technologies).
2. GAEZ v4 terrain slope (classes 8–9 for solar and 7–9 for wind; [Table 5](#tbl-slope)).
3. CORINE Land Cover 2018, which keeps only the classes in [Table 4](#tbl-clc).
4. OpenStreetMap airport features with a 100 m buffer.

[Table A1](#tbl-stepwise) gives the share of country land that is still available after each rule and the loss at each step. Figures A1–A6 map the same steps.

: Table A1. Land available after each exclusion rule, applied in sequence, and loss at each step, by country and technology, Western Balkans (WB6). Values are percentages of country land area; losses (in brackets) are percentage points removed by that step. <a id="tbl-stepwise"></a>

| Country | Technology | After protected areas | After slope | After land cover | After airports (final) |
|---|---|--:|--:|--:|--:|
| Albania | Solar | 78.4 (−21.6) | 68.6 (−9.9) | 33.6 (−35.0) | 33.6 (−0.0) |
| Albania | Wind | 78.4 (−21.6) | 49.5 (−29.0) | 36.4 (−13.1) | 36.4 (−0.0) |
| Bosnia and Herzegovina | Solar | 95.4 (−4.6) | 91.1 (−4.3) | 37.8 (−53.4) | 37.7 (−0.0) |
| Bosnia and Herzegovina | Wind | 95.4 (−4.6) | 76.6 (−18.9) | 51.3 (−25.3) | 51.3 (−0.0) |
| Kosovo | Solar | 79.5 (−20.5) | 78.7 (−0.8) | 41.2 (−37.4) | 41.2 (−0.0) |
| Kosovo | Wind | 79.5 (−20.5) | 71.1 (−8.4) | 52.0 (−19.1) | 52.0 (−0.0) |
| Montenegro | Solar | 89.3 (−10.8) | 80.3 (−9.0) | 21.7 (−58.6) | 21.7 (−0.0) |
| Montenegro | Wind | 89.3 (−10.8) | 61.4 (−27.9) | 48.7 (−12.7) | 48.7 (−0.0) |
| North Macedonia | Solar | 62.6 (−37.4) | 59.4 (−3.2) | 22.3 (−37.1) | 22.2 (−0.0) |
| North Macedonia | Wind | 62.6 (−37.4) | 44.3 (−18.3) | 34.5 (−9.8) | 34.5 (−0.0) |
| Serbia | Solar | 83.7 (−16.3) | 83.3 (−0.5) | 53.3 (−30.0) | 53.3 (−0.0) |
| Serbia | Wind | 83.7 (−16.3) | 76.5 (−7.2) | 59.5 (−17.1) | 59.4 (−0.0) |

> Source: percentages printed in the panel titles of the RESource run visuals
`vis/WesternBalkanRegions/<code>/VRElow_2025_20261210/<tech>/lands/stepwise_land_availability_plot_<tech>.png`
(computed by `RESource.lands` on the exclusion raster grid). Losses are the differences between consecutive steps.
Airport losses are below 0.05 percentage points in every case.

The final shares are computed on the exclusion raster grid. They differ by up to 0.9 percentage points from the Figure 3 labels, which are summed from the ERA5 cell table (`Developable_area_<tech>` ÷ `geom_area_km2`). For example, Albania wind is 36.4 % here and 37.2 % in Figure 3. Use Figure 3 and [Table 1](#tbl-capacity) for reported values; use Table A1 for the relative weight of each rule.

Each figure below shows one country, with solar in the top row and wind in the bottom row. From left to right, the four panels show the land still available (green) after each rule in the sequence above. The percentage in each panel title is the share of country land still available at that step. White areas have been excluded by that rule or an earlier one. Thin black lines are GADM level-1 boundaries. The RESource workflow is run separately for each country, and it draws these stepwise maps automatically as part of each run. They are therefore the only figures in this report that come directly from the workflow. Here they are only stacked, solar over wind, by [`notebooks/studies_WB6/scripts/wb6_stepwise_land_figures.py`](../scripts/wb6_stepwise_land_figures.py), and are otherwise unchanged. All other figures in this report are produced afterwards by post-processing the country results ([Section 7](#sec-reproducibility)).

## A.1 Albania <a id="sec-annex-a1"></a>

![<a id="fig-a1"></a>**Figure A1. Stepwise land availability for solar PV (top) and onshore wind (bottom), Albania.** Protected areas and slope remove most of the mountainous north and east for wind (49.5 % left after slope). Land cover removes the most land for solar (35 percentage points).](figures/WB6_capacity_and_profiles_2025_FigureA1_Stepwise_land_AL.png)

## A.2 Bosnia and Herzegovina <a id="sec-annex-a2"></a>

![<a id="fig-a2"></a>**Figure A2. Stepwise land availability for solar PV (top) and onshore wind (bottom), Bosnia and Herzegovina.** Protected areas remove little (4.6 percentage points). Land cover removes 53 percentage points for solar; for wind, slope and land cover together remove 44 percentage points.](figures/WB6_capacity_and_profiles_2025_FigureA2_Stepwise_land_BA.png)

## A.3 Kosovo <a id="sec-annex-a3"></a>

![<a id="fig-a3"></a>**Figure A3. Stepwise land availability for solar PV (top) and onshore wind (bottom), Kosovo.** Protected and sensitive areas remove 20.5 percentage points before any other rule. Slope matters little for solar (0.8 percentage points).](figures/WB6_capacity_and_profiles_2025_FigureA3_Stepwise_land_XK.png)

## A.4 Montenegro <a id="sec-annex-a4"></a>

![<a id="fig-a4"></a>**Figure A4. Stepwise land availability for solar PV (top) and onshore wind (bottom), Montenegro.** Land cover removes 58.6 percentage points for solar, the largest single loss in the region, leaving 21.7 %. For wind, slope removes the most land (27.9 percentage points).](figures/WB6_capacity_and_profiles_2025_FigureA4_Stepwise_land_ME.png)

## A.5 North Macedonia <a id="sec-annex-a5"></a>

![<a id="fig-a5"></a>**Figure A5. Stepwise land availability for solar PV (top) and onshore wind (bottom), North Macedonia.** Protected and sensitive areas remove 37.4 percentage points, the largest such loss in the region, before slope and land cover are applied.](figures/WB6_capacity_and_profiles_2025_FigureA5_Stepwise_land_MK.png)

## A.6 Serbia <a id="sec-annex-a6"></a>

![<a id="fig-a6"></a>**Figure A6. Stepwise land availability for solar PV (top) and onshore wind (bottom), Serbia.** Slope removes little in the northern lowlands (0.5 percentage points for solar). Land cover is the main loss for both technologies, so Serbia keeps the highest final shares in the region.](figures/WB6_capacity_and_profiles_2025_FigureA6_Stepwise_land_RS.png)

# References

<a id="ref-islam2026bc"></a>\[1\] Islam ME, McWhannel P, Niet T. Mapping feasible renewable transition space: Land-use, conservation, and grid-access constraints on wind and solar in British Columbia. Energy 360 2026;6:100077. <https://doi.org/10.1016/j.energ.2026.100077>.

<a id="ref-irena2025profiles"></a>\[2\] IRENA. [Energy profiles: Albania, Bosnia and Herzegovina, Montenegro, North Macedonia, Serbia (data year 2024, edition 22 September 2025)](https://www.irena.org/-/media/Files/IRENA/Agency/Statistics/Statistical_Profiles/Europe/Serbia_Europe_RE_SP.pdf). International Renewable Energy Agency; 2025.

<a id="ref-bgen2026zatriq"></a>\[3\] Balkan Green Energy News. [Fourth wind park in Kosovo comes online](https://balkangreenenergynews.com/fourth-wind-park-in-kosovo-comes-online/) 2026.

<a id="ref-ero2025annual"></a>\[4\] Energy Regulatory Office of Kosovo. [Annual report 2024](https://www.ero-ks.org/zrre/sites/default/files/Publikimet/Raportet%20Vjetor/Annual%20Report%202024%20(1).pdf). 2025.

<a id="ref-bgen2025dren"></a>\[5\] Balkan Green Energy News. [North Macedonia’s third wind farm enters trial operation](https://balkangreenenergynews.com/north-macedonias-third-wind-farm-enters-trial-operation/) 2025.

<a id="ref-wikipedia2026serbiawind"></a>\[6\] Wikipedia contributors. [Wind power in Serbia](https://en.wikipedia.org/wiki/Wind_power_in_Serbia) 2026.

<a id="ref-pvmag2025stolac"></a>\[7\] pv magazine. [Bosnia and Herzegovina breaks ground on 125 MW solar plant](https://www.pv-magazine.com/2025/05/21/bosnia-and-herzegovina-breaks-ground-on-125-mw-solar-plant/) 2025.

<a id="ref-irena2017see"></a>\[8\] IRENA. [Cost-competitive renewable power generation: Potential across South East Europe](https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2017/IRENA_Cost-competitive_power_potential_SEE_2017.pdf). International Renewable Energy Agency; 2017.

<a id="ref-wbif2021kosovo"></a>\[9\] WBIF IPF7. [Assessment of the potential to deliver utility-scale dispatchable renewable power to Kosovo (WBEC-KOS-ENE-01), final report](https://reskosovo.rks-gov.net/wp-content/uploads/2022/05/WBEC-KOS-ENE-01-Final-report-2021-05-17.pdf). Western Balkans Investment Framework; 2021.

<a id="ref-tnc2026montenegro"></a>\[10\] The Nature Conservancy and Eco-team. [Smart siting guide: Montenegro (press release)](https://www.nature.org/en-us/newsroom/renewable-energy-smart-siting-guide-montenegro-published/) 2026.

<a id="ref-durisic2022serbia"></a>\[11\] Đurišić Ž, Škrbić B. Potencijal energije sunca i vetra za strateško planiranje dekarbonizacije proizvodnje električne energije u Srbiji. Energija, Ekonomija, Ekologija 2022;24. <https://doi.org/10.46793/EEE22-4.01D>.

<a id="ref-ebrd2019cibuk"></a>\[12\] EBRD. [Čibuk windfarm starts producing clean energy for Serbia](https://www.ebrd.com/home/news-and-events/news/2019/ibuk-windfarm-starts-producing-clean-energy-for-serbia.html) 2019.

<a id="ref-bgen2024krivaca"></a>\[13\] Balkan Green Energy News. [Krivača, first wind farm in Serbia south of Danube, officially starts production](https://balkangreenenergynews.com/krivaca-first-wind-farm-in-serbia-south-of-danube-officially-starts-production/) 2024.

<a id="ref-kfw2022mesihovina"></a>\[14\] KfW Development Bank. [Ex post evaluation: Bosnia and Herzegovina, Mesihovina wind farm](https://www.entwicklungsbank.kfw.de/PDF/Evaluierung/Ergebnisse-und-Publikationen/PDF-Dokumente-A-D_EN/BosnienH_Mesihovina_2022_E.pdf). 2022.

<a id="ref-serbiaenergy2023bih"></a>\[15\] Serbia Energy. [BiH wind energy production reached 392 GWh in 2022](https://serbia-energy.eu/bih-wind-energy-production-reached-392-gwh-in-2022/) 2023.

<a id="ref-bgen2025ivovik"></a>\[16\] Balkan Green Energy News. [Ivovik, BiH’s largest wind farm, starts trial operation](https://balkangreenenergynews.com/ivovik-bihs-largest-wind-farm-starts-trial-operation) 2025.

<a id="ref-masdar2026krnovo"></a>\[17\] Masdar. [Krnovo wind farm factsheet](https://masdar.ae/-/media/corporate/projects/downloads/krnovo-wind-farm/krnovo_v4.pdf) 2026.

<a id="ref-wikipedia2026montenegro"></a>\[18\] Wikipedia contributors. [List of power stations in Montenegro](https://en.wikipedia.org/wiki/List_of_power_stations_in_Montenegro) 2026.

<a id="ref-bgen2019mozura"></a>\[19\] Balkan Green Energy News. [Možura wind farm, Montenegro’s second largest, officially starts operation](https://balkangreenenergynews.com/mozura-wind-farm-montenegros-second-largest-officially-starts-operation) 2019.

<a id="ref-bgen2026gvozd"></a>\[20\] Balkan Green Energy News. [Montenegro’s EPCG starts trial run of its first wind park Gvozd](https://balkangreenenergynews.com/montenegros-epcg-starts-trial-run-of-its-first-wind-park-gvozd/) 2026.

<a id="ref-esm2017bogdanci"></a>\[21\] JSC ESM. [WP Bogdanci II project sheet](https://www.esm.com.mk/wp-content/uploads/2017/04/Bogdanci_II_19-eng.pdf) 2017.

<a id="ref-bgen2024bogoslovec"></a>\[22\] Balkan Green Energy News. [GGF-backed Bogoslovec wind farm is model for green energy investments in Balkans](https://balkangreenenergynews.com/ggf-backed-bogoslovec-wind-farm-is-model-for-green-energy-investments-in-balkans) 2024.

<a id="ref-ebrd2019bajgora"></a>\[23\] EBRD. [EUR 57.5m EBRD loan to build Kosovo’s biggest wind farm](https://www.ebrd.com/home/news-and-events/news/2019/575m-ebrd-loan-to-build-kosovos-biggest-wind-farm.html) 2019.

<a id="ref-wikipedia2026kosovo"></a>\[24\] Wikipedia contributors. [List of wind farms in Kosovo](https://en.wikipedia.org/wiki/List_of_wind_farms_in_Kosovo) 2026.

<a id="ref-bgen2026spille"></a>\[25\] Balkan Green Energy News. [Albania, Verbund seal deal to build Spille wind farm, country’s first](https://balkangreenenergynews.com/albania-verbund-seal-deal-to-build-spille-wind-farm-countrys-first/) 2026.

<a id="ref-ebrd2023karavasta"></a>\[26\] EBRD. [EBRD leads on financing for landmark solar plant in Albania](https://www.ebrd.com/home/news-and-events/news/2023/ebrd-leads-on-financing-for-landmark-solar-plant-in-albania.html) 2023.

<a id="ref-bgen2025bileca"></a>\[27\] Balkan Green Energy News. [Solar agroland to build 270 MW power plant in Bileća](https://balkangreenenergynews.com/solar-agroland-to-build-270-mw-power-plant-in-bileca) 2025.

<a id="ref-bgen2023novaci"></a>\[28\] Balkan Green Energy News. [Biggest solar power plant in Western Balkans completed in Novaci](https://balkangreenenergynews.com/biggest-solar-power-plant-in-western-balkans-completed-in-novaci-in-north-macedonia/) 2023.

<a id="ref-ebrd2022oslomej"></a>\[29\] EBRD. [EBRD and donor-funded solar plant starts operating in North Macedonia](https://www.ebrd.com/home/news-and-events/news/2022/ebrd-and-donorfunded-solar-plant-starts-operating-in-north-macedonia.html) 2022.

<a id="ref-bgen2025ada"></a>\[30\] Balkan Green Energy News. [Nofar Energy commissions Serbia’s largest solar park](https://balkangreenenergynews.com/nofar-energy-commissions-serbias-largest-solar-park) 2025.

<a id="ref-bgen2025serbiaauction2"></a>\[31\] Balkan Green Energy News. [Serbia allocates entire quota at second auctions, investors to install 645 MW of wind, solar](https://balkangreenenergynews.com/serbia-allocates-entire-quota-at-second-auctions-investors-to-install-645-mw-of-wind-solar) 2025.

<a id="ref-bgen2023serbiaauction1"></a>\[32\] Balkan Green Energy News. [Serbia awards CfDs for 400 MW in wind power capacity, 11.6 MW for solar in first auctions](https://balkangreenenergynews.com/serbia-awards-cfds-for-400-mw-in-wind-power-capacity-11-6-mw-for-solar-in-first-auctions/) 2023.

<a id="ref-ebrd2023albaniawind"></a>\[33\] EBRD. [Albania announces results of first onshore wind auction](https://www.ebrd.com/home/news-and-events/news/2023/albania-announces-results-of-first-onshore-wind-auction.html) 2023.

<a id="ref-bgen2024albaniasolar"></a>\[34\] Balkan Green Energy News. [Albania declares eight winners at 300 MW solar power auction](https://balkangreenenergynews.com/albania-declares-eight-winners-at-300-mw-solar-power-auction/) 2024.

<a id="ref-bgen2024kosovosolar"></a>\[35\] Balkan Green Energy News. [Kosovo completes first solar power auction at EUR 48.88 per MWh](https://balkangreenenergynews.com/kosovo-completes-first-solar-power-auction-at-eur-48-88-per-mwh) 2024.

<a id="ref-bgen2026kosovowind"></a>\[36\] Balkan Green Energy News. [Akuo wins Kosovo’s first wind power auction with 98 MW project](https://balkangreenenergynews.com/akuo-wins-kosovos-first-wind-power-auction-with-98-mw-project/) 2026.

<a id="ref-serbiaenergy2026montenegro"></a>\[37\] Serbia Energy. [Montenegro scraps first solar auction and prepares new renewables tender for 2026](https://serbia-energy.eu/montenegro-scraps-first-solar-auction-and-prepares-new-renewables-tender-for-2026/) 2026.

<a id="ref-irena2025costs"></a>\[38\] IRENA. [Renewable power generation costs in 2024](https://www.irena.org/publications/2025/Jun/Renewable-Power-Generation-Costs-in-2024). International Renewable Energy Agency; 2025.

<a id="ref-bof2025fx"></a>\[39\] Bank of Finland. [Average annual exchange rates for the year 2025 (ECB euro reference rates)](https://www.suomenpankki.fi/en/statistics/interest-rates-and-exchange-rates/exchange-rates/average-annual-exchange-rates-for-the-year-2025/) 2025.

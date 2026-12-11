# WB6 publication plots

Input run: VRElow_2025_20261210. Weather year (ERA5): 2025; every figure states it. Scenario configuration: `config/WB6/scenarios/baseline.yaml`.
Notebook: `notebooks/studies_WB6/publication_plots.ipynb`.

## Fig1_resource_potential_solar_wind.png
Weather year 2025. Relative cost score (LCOE, USD/MWh) per ERA5 cell for solar (left) and wind (right),
with solar cells above 100 and wind cells above 250 USD/MWh
(or without developable land) in grey. Labels give country potential capacity in GW
of all cells, with no LCOE threshold and no capacity haircut.

## Fig2_land_availability_solar_wind.png
Weather year 2025 (sets the ERA5 cell grid; exclusions do not depend on weather). Share of each ERA5 cell's area left for solar (left) and wind (right) after all
configured exclusions (slope, terrain, land cover, protected areas and buffers as set
in the scenario configuration). Labels give the country-level share.

## Fig3_wind_clusters_lcoe130.png
Weather year 2025. Wind cells with LCOE <= 130 USD/MWh grouped per country into
up to 5 cost bands of near-equal capacity, each of at least 100 MW (the smallest
block treated as a viable investment; `RESource.cost_bands.capacity_bands`): whole ERA5 cells
sorted by LCOE, k = min(5, total MW // 100), so clusters are cost bands and need
not be contiguous. Fill shows capacity-weighted mean LCOE in fixed bins; circles are existing
wind farms; the inset gives capacity per country by bin (all clusters are in the CSV).
Grey cells are above the threshold or have no developable land.

## Fig4_layer_stack_wind.png
Weather year 2025. Oblique schematic of the wind assessment layers, bottom to
top: administrative boundary, ERA5 cells, the individual wind land layers spread
horizontally (GAEZ exclusion areas, GAEZ terrain slope, CORINE land cover, OSM aeroway
with its buffer drawn enlarged; red = excluded for wind), land availability, GWA-rescaled wind speed,
OSM grid lines and the Fig. 3 clusters (<= 130 USD/MWh, dark = cheap). Not to scale.

## wind_clusters_lcoe130.csv
Table behind Fig. 3: one row per country and cluster.

# WB6 publication plots

Input run: ${run_tag}. Scenario configuration: `${scenario_config}`.
Notebook: `notebooks/studies_WB6/publication_plots.ipynb`.

## Fig1_resource_potential_solar_wind.png
Relative cost score (LCOE, USD/MWh) per ERA5 cell for solar (left) and wind (right),
with solar cells above ${solar_lcoe_max} and wind cells above ${score_max} USD/MWh
(or without developable land) in grey. Labels give country potential capacity in GW
of all cells, with no LCOE threshold and no capacity haircut.

## Fig2_land_availability_solar_wind.png
Share of each ERA5 cell's area left for solar (left) and wind (right) after all
configured exclusions (slope, terrain, land cover, protected areas and buffers as set
in the scenario configuration). Labels give the country-level share.

## Fig3_wind_clusters_lcoe${wind_lcoe_max}.png
Wind cells with LCOE <= ${wind_lcoe_max} USD/MWh grouped per country into
k = clamp(n_cells // ${min_cells}, 1, ${n_clusters}) clusters with the RESource default
("ranked") method: cells sorted by LCOE then capacity and cut into k equal groups, so
clusters are cost bands and need not be contiguous. Fill shows capacity-weighted mean
LCOE; labels give cluster capacity in GW (clusters >= 0.5 GW only; all are in the CSV).
Grey cells are above the threshold or have no developable land.

## wind_clusters_lcoe${wind_lcoe_max}.csv
Table behind Fig. 3: one row per country and cluster.

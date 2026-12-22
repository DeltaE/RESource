# WB6 capacity note 2025: provenance of reported values (internal)

Removed from the report (former Section 7.2) on 2026-12-10 at the author's request; kept here for internal tracing.
Paths are relative to the manuscript folder.

Tables [1](#tbl-capacity) and [2](#tbl-clusters) are read from `clusters/WB6_2025_capacity_clusters.csv`; [Table 8](#tbl-steps) from
`provenance/method_and_steps.json` (`steps.<code>`); [Table 3](#tbl-files) from `clusters/timeseries/`. The figure
labels in Figures [3](#fig-land) and [4](#fig-lcoe) are the notebook's own aggregates of the `cells` tables (Figure 4 after the land-use split and haircut of `wb6_capacity_note.py`).
[Table 11](#tbl-sites) and the site statistics of [Sections 5.3](#sec-sites) and [5.4](#sec-cf) come from
`stats/WB6_capacity_and_profiles_2025_Site_check.csv` (`scripts/wb6_site_check.py`); the
saturation and cut-out counts of [Section 6](#sec-limitations) and the [Figure 5](#fig-profiles) caption from
`stats/WB6_capacity_and_profiles_2025_Profile_stats.csv` (`scripts/wb6_profile_plot.py`);
the dash checks of [Section 7.3](#sec-dash) from `stats/WB6_capacity_and_profiles_2025_Checks.csv`.
Reference numbers are in `WB6_capacity_and_profiles_2025_Literature_Verification.md`.

Wind cost bands (2026-12-11): the values of the [Section 1](#sec-summary) note and of
[Sections 4.5](#sec-clustering), [5.4](#sec-cf) and [5.6](#sec-implications) that describe a
country as a whole (capacity-weighted wind screening LCOE and mean CF, the cheapest band's
capacity, the capacity share of the two cheapest bands, the smallest band, the member-to-band
profile correlation and the 50/100/200 MW comparison) come from
`stats/WB6_capacity_and_profiles_2025_Min_MW_sensitivity.csv` (`scripts/wb6_min_mw_sensitivity.py`;
columns `lcoe_country_wavg`, `CF_country_wavg`, `cheapest_band_MW`, `cheapest_two_bands_share`,
`smallest_band_MW`, `mean_r_member_vs_band`). The piece counts of [Section 4.6](#sec-cellpieces)
(wind 394, solar 787) are the numbers of member IDs in `provenance/method_and_steps.json`
(`steps.<code>.members`); the matching ERA5 cell counts (244 and 382) are the sums of `n_cells`
in `clusters/WB6_2025_capacity_clusters.csv`. The existing wind farms of [Figure 1](#fig-clusters)
are the 24 wind rows of [`data/validation_data/existing_VREs_WB6.csv`](../../../../data/validation_data/existing_VREs_WB6.csv) (columns `name`,
`capacity_MW`, `status`, `coord_source`, `source`); 15 rows have no recorded source.

## Dash: detailed reproduction steps (former report Section 7.3)

The dash is a single HTML file that reads `.h5` stores in the browser. It runs the
same Python (`RESource.dash.store_summary.summarize_store`, under Pyodide) that
`scripts/wb6_dash_check.py` runs on the command line, so what the dash shows can be
checked without a browser.

1. **Build and open.** `uv sync --locked --extra dash && uv run resource-dash --out dash/RESource_dash.html`,
   then open the file in a browser.
2. **Load the six stores** with the file picker:
   `results/WesternBalkanRegions/<code>/VRElow_2025_20261215/resources_WesternBalkanRegions_<code>_VRElow_2025_20261215.h5`
   for `AL BA XK ME MK RS`. The stores must have been post-processed with
   `wb6_capacity_note.py --write-store` ([Section 7.1](#sec-inputs)); the run metadata then shows
   `clusters_source` and `clusters_method`.
3. **Where each number appears.**

   | Note | Dash | Store table |
   |---|---|---|
   | [Table 8](#tbl-steps) "technical" MW | Summary cards: Solar GW, Wind GW (× 1,000) | `cells.potential_capacity_<tech>` |
   | [Figure 3](#fig-land) labels (land share) | Summary card: developable share | `cells.Developable_area_<tech>` / `geom_area_km2` |
   | [Table 1](#tbl-capacity), [Table 2](#tbl-clusters) capacity and screening LCOE | Summary card: clusters, cluster capacity; Clusters tab and cluster supply curve | `clusters/<tech>` (`potential_capacity`, `lcoe`, `Rank`, `n_cells`, `CF_mean`, `CF_p95`, `municipalities`) |
   | [Figure 1](#fig-clusters) cluster map | Clusters tab map (per store) or Map tab cluster outlines | `clusters/<tech>.geometry` |
   | [Table 3](#tbl-files) profiles | Profiles tab: fleet = capacity-weighted mean of the clusters; per-cluster monthly and diurnal means | `timeseries/clusters/<tech>` |
   | Figures [3](#fig-land), [4](#fig-lcoe) cell maps | Layers tab: Land availability, Cost score (LCOE); "Publication" export gives the PNG | `cells` |

4. **What the dash does not reproduce.** The dash's cell capacities are the technical
   potential; the 40/60 sharing and the country haircut exist only in the cluster
   tables written by the study script (their `potential_capacity` is the final
   capacity, as stated in `_meta.clusters_method`). The dash's own *Cluster explorer*
   is an exploratory k-means on location and screening LCOE; it is not the ranked cost-band
   method of [Section 4.5](#sec-clustering) and will not return [Table 2](#tbl-clusters). Use the stored clusters.
5. **Automated check.** `uv run python notebooks/studies_WB6/scripts/wb6_dash_check.py <note run dir> <Checks.csv>`
   compares, for every store and technology, the dash's technical capacity, cluster
   count, cluster capacity, cluster screening LCOE range, every cluster's capacity and screening LCOE,
   profile length and start, and the capacity-weighted fleet CF with the CSV/JSON of
   this folder. The result for this study is in
   `stats/WB6_capacity_and_profiles_2025_Checks.csv`.

## Verification of the land-cover clipping projection (former report Section 7.3)

During preparation of this study, the CORINE land-cover raster was found to have been
clipped and resampled in EPSG:3005 (NAD83 / BC Albers) rather than in the configured
regional CRS, EPSG:3035. Reprojecting the 100 m raster through an unrelated Albers
projection before class selection shifted class boundaries by up to one raster cell
and changed the available area per ERA5 cell by a few per cent. All results in this
study use the corrected clipping. [Table 12](#tbl-crs) quantifies the effect of the correction on
the aggregate results: solar capacity rose by 2–5 % in every country; wind capacity
changed by less than 1 % except in Albania (+14 %) and North Macedonia (+18 %); and
cells crossing the 130 USD/MWh threshold changed the number of wind clusters in three
countries.

| Quantity | Clipped in EPSG:3005 | Clipped in EPSG:3035 (this study) | Change |
|---|---:|---:|---|
| WB6 solar (MW) | 27,969 | 29,047 | +3.9 % |
| WB6 wind (MW) | 52,313 | 52,938 | +1.2 % |
| Wind clusters | 24 | 25 | Albania 4 → 5, Bosnia and Herzegovina 5 → 4, North Macedonia 3 → 4 |

: Table 12. Aggregate results with the CORINE land-cover raster clipped in EPSG:3005 and in the configured EPSG:3035, weather year 2025. *Change* is the EPSG:3035 result relative to the EPSG:3005 result; for wind clusters it lists the countries whose cluster count changed because cells crossed the 130 USD/MWh screening threshold. Wind cluster counts in this table were obtained with the piece-based count of [Section 4.6](#sec-cellpieces); the comparison is between the two projections, both under that count. <a id="tbl-crs"></a>

> Source: regional runs `VRElow_2025_20261118` (CORINE clipped in EPSG:3005) and `VRElow_2025_20261210` (EPSG:3035), identical configuration and post-processing otherwise.

The clipping function `RESource.lands.clip_to_boundary_and_resample_raster` now
requires the regional CRS from the configuration; the behaviour is fixed by the
regression test `tests/test_raster_clip_output.py`. The corresponding source patch is
committed to main as e6098cf (2026-12-10).

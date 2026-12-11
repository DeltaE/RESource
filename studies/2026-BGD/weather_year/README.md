# Weather-year screen (step 1: ERA5 monthly means)

## Provenance
- Dataset: ERA5 monthly averaged data on single levels from 1940 to present, DOI 10.24381/cds.f17050d7 (Copernicus CDS, `reanalysis-era5-single-levels-monthly-means`, product `monthly_averaged_reanalysis`).
- Licence: Copernicus licence (CC-BY 4.0 for C3S products). Attribution is required.
- Retrieved: 2026-12-05 through cdsapi (`~/.cdsapirc`). The raw zip is at `data/downloaded_data/era5_monthly/Bangladesh/era5_monthly_BGD_1991_2024.nc` (1.8 MB, git-ignored) and its extracted contents are in `extracted/`.
- Variables: 100 m u/v wind, SSRD and 2 m temperature. Grid is 0.25°. The box is 88.0–92.75 °E, 20.5–26.75 °N, the union of the BD-01..08 cutouts. Period 1991–2024, monthly values in UTC.
- Script: `studies/2026-BGD/scripts/era5_monthly_screen.py`.

## Method
- Box mean is cos-latitude weighted, with no land mask, so it includes the Bay of Bengal and Indian cells.
- Wind speed is computed as |(mean u, mean v)|. This underestimates true mean speed, so it is used only for ranking anomalies.
- SSRD is reported in kWh/m²/day.
- Seasons: JJAS for the monsoon and NDJF for the dry season (same calendar year).
- Distance = sqrt(mean of [z annual wind², z annual SSRD², RMSE of monthly z-profile wind², RMSE of monthly z-profile SSRD²]).
- Three climatologies were run: 1995–2024 (main), 1991–2020, and 1995–2024 with SSRD detrended per calendar month.
- No conversion to capacity factor and no bias correction were applied.

## Results (1995–2024)

| Year | ws100 z | SSRD z | Distance | Rank | >1 SD flags |
|---|---|---|---|---|---|
| 2024 | -0.15 | +0.03 | 0.561 | 1 | t2m_ann (+1.72) |
| 2011 | -0.47 | -0.03 | 0.595 | 2 | - |
| 2020 | -0.03 | -0.79 | 0.608 | 3 | - |
| 2000 | -0.08 | -0.06 | 0.618 | 4 | t2m_ann |
| 2001 | +0.12 | -0.11 | 0.674 | 5 | - |

- **Stress years:** the lowest wind is 2023 (z -1.53) and the lowest SSRD is 2015 (z -1.61). With SSRD detrended, the lowest SSRD becomes 2017.
- **2024 across sensitivities:** rank 1 in the main and detrended runs. In the detrended run 2024 adds an ssrd_jjas flag. 2024 falls outside the 1991–2020 period; that run's top 5 is 2020, 2000, 2011, 1994, 2001.
- **Trends:** SSRD +0.024 and ws100 -0.085 m/s per decade. Neither was tested for significance.

Full tables: `ranking_*.csv`, `monthly_box_means.csv`. Figure: `annual_anomalies_1995_2024.png`.

## Caveats
- Monthly means cannot resolve hourly droughts, P10 daily capacity factor or wind–solar correlation. That needs the hourly step 2.
- 2024 is the warmest year in the record (+1.7 SD), which lowers PV temperature efficiency slightly.
- ENSO and monsoon context was not assessed against a primary source.

# Step 2: hourly metrics for the shortlist (added 2026-12-05)

## Data and method
- Input: the existing ERA5 hourly cutouts `data/downloaded_data/cutout/Bangladesh/BD-0[1-8]_{2000,2001,2011,2015,2020,2023,2024}.nc` (0.25°). They were fetched in the main session; see `results/logs/bgd_cutout_shortlist_20261205.log` and `studies/2026-BGD/manifests/era5_cutouts/`.
- Each year has 8760 or 8784 hours; 2000, 2020 and 2024 are leap years. Time is shifted from UTC to BST (UTC+6).
- Script: `studies/2026-BGD/scripts/era5_hourly_weather_years.py`.
- Conversion with atlite 0.7.0, using the settings in `timeseries.py` and `config/BGD/base.yaml`:
  - wind: Enercon_E82_3000kW turbine (`add_cutout_windspeed=True`)
  - solar: CSi panel, latitude-optimal orientation, horizontal tracking
- Aggregation: values are area-weighted over the land inside each GADM 4.1 L1 polygon. The national value is weighted by region area.
- No bias correction and no Global Wind Atlas (GWA) scaling, so wind CF is far lower than in the main pipeline.
- Drought definition: a day whose daily CF is below 50 % of the pooled shortlist mean daily CF. The national thresholds are wind 0.023 and solar 0.092. An event is 3 or more consecutive drought days. A compound day is one where both wind and solar are below threshold.
- Ranking: RMS z-distance to the shortlist mean over 7 statistics. These are annual CF (wind and solar), P10 daily CF (wind and solar), longest drought spell (wind and solar) and the daily wind–solar correlation.
- Full results: `hourly_metrics.csv` (national row `BGD` plus BD-01..BD-08).

## National results

| Year | Wind CF | Solar CF | Wind P10 | Solar P10 | Wind events / longest (d) | Solar days / longest (d) | r(daily) | Hourly rank | Monthly rank |
|---|---|---|---|---|---|---|---|---|---|
| 2000 | 0.048 | 0.185 | 0.007 | 0.111 | 17 / 33 | 17 / 3 | -0.40 | 3 | 4 |
| 2001 | 0.043 | 0.185 | 0.006 | 0.106 | 18 / 26 | 23 / 5 | -0.31 | 5 | 5 |
| 2011 | 0.045 | 0.186 | 0.007 | 0.099 | 18 / 33 | 33 / 8 | -0.45 | 2 | 2 |
| 2015 | 0.047 | 0.178 | 0.006 | 0.089 | 22 / 37 | 39 / 6 | -0.45 | 7 | 29 |
| 2020 | 0.044 | 0.182 | 0.008 | 0.109 | 21 / 24 | 23 / 5 | -0.43 | 1 | 3 |
| 2023 | 0.042 | 0.190 | 0.008 | 0.111 | 25 / 21 | 25 / 6 | -0.40 | 6 | 28 |
| 2024 | 0.054 | 0.184 | 0.008 | 0.103 | 20 / 34 | 28 / 7 | -0.44 | 4 | 1 |

## Findings
- 2024 has the highest wind CF of the shortlist (0.054 against a shortlist mean of 0.046, z = +1.9). Its monthly mean wind speed, however, was near normal (z = -0.15). The extra CF therefore comes from a few high-wind episodes, which the non-linear power curve amplifies. Cyclone Remal in May 2024 is a likely candidate [?, not checked].
- Solar in 2024 is near normal.
- Figure: `studies/2026-BGD/manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2_Figure6_Weather_Years.png` / `.pdf`.

## Recommendation
- **Baseline:** keep 2024 for solar and for the existing run. For wind, report 2020 alongside it as the representative year, or switch the wind baseline to 2020. 2020 ranks 1st on hourly metrics, 3rd on monthly metrics, and has no |z| > 1.
- **Stress year:** 2015. It is the lowest-solar year (CF 0.178, P10 0.089, 39 drought days) and has the longest wind spell (37 d). It ranks 29 of 30 on the monthly screen. 2023 is the secondary wind stress year, with the most wind drought events (25) and the lowest wind CF (0.042).

## Caveats
- The ranking is relative to a 7-year shortlist, not a 30-year climatology.
- Wind CF is very low without bias correction, so treat absolute values as proxies.
- With only 7 years, the drought threshold is pooled across them.

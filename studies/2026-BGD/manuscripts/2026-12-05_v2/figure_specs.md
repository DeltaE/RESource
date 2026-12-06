# Figure specifications, BD_RESource_E360_2026-12-05_v2

All data paths are relative to this folder unless stated. Prefix `S` = `BD_RESource_E360_2026-12-05_v2`. Output: `S_FigureN_<Slug>.png` (and .pdf), Elsevier widths 90 mm (single) or 190 mm (double), 300 dpi minimum. Chittagong has no outputs: show it hatched or grey and label "no outputs", never as zero. PV and wind share land: never stack them.

| # | Slug | Purpose (one message) | Data | Panels |
|---|---|---|---|---|
| 1 | StudyArea_Workflow | Where the study is and how numbers are produced | Division boundaries from `/boundary` in each `results/Bangladesh/BD-0*/baseline_2024_20261205/*.h5`; cell x/y from `S_Table_Cells.csv`; `S_Table_Coverage.csv` | (a) map of 8 divisions with 0.25° ERA5 cells, Chittagong hatched; (b) schematic: ERA5 + GWA -> atlite CF; GAEZ/OSM exclusions -> eligible area x density -> capacity -> energy |
| 2 | Land_Availability | Eligible land is a small, concentrated share of Bangladesh; GAEZ exclusion classes remove most of it | Rebuilt by `../../scripts/make_v2_landmap.py` from `data/processed_data/GAEZ/BD-0*/` (exclusion_2017, slpmed05, faocmb_2010; 5 arc-min), `data/downloaded_data/OSM/BD-0*_aeroway.geojson` buffers, config/BGD/base.yaml rules; atlite 100 m grid, EPSG:32646; checked against `S_Table_Regional.csv` in `S_Table_LandAvailability_Check.csv` | single map: eligible PV+wind, PV only, excluded by reason (GAEZ exclusion, slope, land cover, aeroway); division boundaries, scale bar, north arrow |
| 3 | Eligibility_Capacity | Eligible land, not resource, sets totals; concentrated in Mymensingh and Dhaka | `S_Table_Cells.csv` (eligible_area_km2 / cell area; capacity_MW), `S_Table_Regional.csv` (capacity_MW, capacity_cf_ge_0p15_MW) | (a) cell map of eligible share; (b) PV capacity by division (bar, MW); (c) wind capacity by division, part >= 15% CF highlighted |
| 4 | Supply_Curves | PV curve flat, wind curve steep; little wind above 15% CF | `S_Table_SupplyCurve_CF.csv` (cum_capacity_MW vs cf_mean_ts, by tech, colour by division) | (a) PV; (b) wind with horizontal line at CF 0.15 |
| 5 | Temporal_Profiles | PV and wind are seasonal and out of phase; low-output days | `S_Table_Monthly_National.csv`; `S_Table_Hourly_National_solar.csv`, `_wind.csv`; P10 and run dates in `S_Table_National.csv` | (a) monthly CF both techs; (b) daily CF with P10 lines and longest runs shaded (PV 27 Jun–5 Jul, wind 13–16 Oct); (c) mean diurnal profile by season (NDJF, MAM, JJAS, ON) |
| 6 | Weather_Year | 2024 is closest of 30 years to climatology; stress years 2023 and 2015 | `../../weather_year/ranking_1995_2024.csv` (z_ws100_ann, z_ssrd_ann, distance, rank); may reuse `../../weather_year/annual_anomalies_1995_2024.png` as reference only | (a) scatter z wind vs z SSRD, label 2024/2023/2015/2011; (b) distance by year, 2024 highlighted |
| 7 | Hourly_MultiYear | PENDING: does 2024 represent hourly behaviour? | [[HOURLY-WY: metrics CSV from hourly runs]] | (a) national CF by year, both techs; (b) P10 daily CF and longest low-output run by year |

Notes for the figure agent
- Define CF, PV, SSRD, P10 in each caption.
- Do not plot LCOE: units unresolved (`lcoe_model_units`).
- Figure 7 must not be produced until the hourly results exist.

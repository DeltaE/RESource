# Data manifest: 2026-WB6

All paths are relative to the repository root. Retrieval dates are the modification dates of the files on disk in `data/downloaded_data/`
(no download log exists); verify against the providers' version pages before external
publication. Configuration keys are in `config/WB6/base.yaml` and
`config/WB6/scenarios/baseline.yaml`.

| Dataset | Provider / version | Source | On disk | Retrieved | Licence | CRS | Units / resolution | Preprocessing in RESource |
|---|---|---|---|---|---|---|---|---|
| Administrative boundaries | GADM 4.1, level 1 | https://gadm.org | `data/downloaded_data/GADM` | 2026-11-15 (`gadm41_*_L1.geojson`) | GADM: free for academic and non-commercial use; redistribution or commercial use needs permission | EPSG:4326 | polygons | dissolved per country; region = level-1 unit |
| Weather reanalysis | ERA5 hourly (ECMWF/C3S) via atlite cutout | https://cds.climate.copernicus.eu | `data/downloaded_data/cutout/` | 2026-08-04 (`cutout/WesternBalkanRegions/<code>_2025.nc`) | C3S/ECMWF licence (CC-BY-4.0 attribution) | EPSG:4326 | 0.25° × 0.25°, hourly, 2025 | cutout per country; CF from power curve (wind) and PV model (solar) |
| Wind speed correction | Global Wind Atlas 3 (DTU/World Bank), 100 m mean wind speed and IEC class CF | https://globalwindatlas.info | `data/downloaded_data/GWA` | 2026-11-15 (`<code>_<ISO3>_wspd_100m.tif`) | CC-BY-4.0 | EPSG:4326 | m/s, ~250 m | cell mean; ERA5 wind rescaled to GWA cell mean |
| Land cover | CORINE Land Cover 2018 (EEA, U2018_CLC2018_V2020_20u1) | https://land.copernicus.eu | `data/downloaded_data/CORINE/U2018_CLC2018_V2020_20u1.tif` | 2026-11-15 | Copernicus free, full, open | EPSG:3035 | 100 m, 44 classes | clipped per country to EPSG:3035 at 100 m (fixed 2026-12-10; previously EPSG:3005), class inclusion per technology (Table 4 of the note) |
| Terrain slope | GAEZ v4 median terrain slope class (`slpmed30s.tif`) | https://gaez.fao.org | `data/downloaded_data/GAEZ/LR`, `data/processed_data/GAEZ/<code>/` | 2026-08-04 (`GAEZ/LR.zip`; extracted 2026-11-17) | CC-BY-NC-SA 3.0 IGO (FAO/IIASA) | EPSG:4326 | 30 arc-second, 9 classes | class exclusion per technology (Table 5 of the note) |
| Protected and sensitive areas | GAEZ v4 exclusion mask (`exclusion_2017.tif`) | https://gaez.fao.org | same | 2026-08-04 (`GAEZ/LR.zip`) | CC-BY-NC-SA 3.0 IGO | EPSG:4326 | 30 arc-second, 7 classes | classes 2–7 excluded for both technologies |
| Airports | OpenStreetMap `aeroway` features (Geofabrik extracts) | https://download.geofabrik.de | `data/downloaded_data/OSM/<code>_aeroway.geojson` | 2026-11-15 | ODbL 1.0 | EPSG:4326 | vectors | 100 m buffer excluded |
| Grid | OpenStreetMap `power` lines and substations | https://download.geofabrik.de | `data/downloaded_data/OSM/<code>_power.geojson`, `<code>_substation.geojson` | 2026-11-15 (only AL has a `_substation` file) | ODbL 1.0 | EPSG:4326 | vectors | nearest node within 200 km; distance in EPSG:3035 |
| Technology cost | NREL ATB 2024, Utility PV Class 5 and Land-Based Wind T3, moderate scenario | https://atb.nrel.gov | `data/processed_data/*_NREL_ATB2024.csv` | 2026-10-08 (`NREL/ATB/ATBe.parquet`; the processed CSVs are rewritten each run) | Public domain (U.S. Government work); cite NREL ATB 2024 | – | USD/kW, USD/kW-yr | CAPEX, fixed O&M, lifetime read per technology |
| Turbine | Senvion/REpower 3.2M114 power curve (OEDB) | https://openenergy-platform.org | `data/downloaded_data/OEDB/3.2M114_NES.yaml` | 2026-08-04 | ODbL 1.0 (Open Energy Platform) | – | kW vs m/s | atlite wind conversion |
| Existing VRE plants (Figure 1 markers, validation) | Study compilation: 18 wind rows from the original list (added 2025-09-16, commit a3493aa, source not recorded); 3 Montenegrin farms added 2026-12-11 from Wikipedia; 3 farms (Krivača, Zatriq, Dren) added 2026-12-11 at town centres | per row: `coord_source` and `source` columns (bib keys of the note's References.bib) | `data/validation_data/existing_VREs_WB6.csv` | 2026-12-10/11 for the identified rows | not recorded for the original rows; Wikipedia text CC BY-SA 4.0 | EPSG:4326 | points; `capacity_MW` for 9 of 24 wind rows | map markers and site check context only, not used in any capacity number; town-centre rows are about ±0.1°; two rows 0.9 km apart near Bogdanci may be one farm |
| Population (context only) | WorldPop 2020 UN-adjusted, 1 km | https://www.worldpop.org | `data/downloaded_data/worldpop/raw/<iso3>_pd_2020_raw.tif` | 2026-11-18 | CC-BY-4.0 | EPSG:4326 | persons/km² | not used in the capacity numbers; haircut factors were set by expert judgement |

Not used in this version: Copernicus DEM slope (`EU_DEM` block of the config): the
data folder is absent on disk, so the GAEZ slope layer was the only slope rule applied.

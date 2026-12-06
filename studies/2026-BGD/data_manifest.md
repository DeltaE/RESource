# Data manifest: 2026-BGD

## OpenStreetMap extract (Geofabrik)

| Field | Value |
|---|---|
| Provider | Geofabrik GmbH, extract of OpenStreetMap |
| URL | https://download.geofabrik.de/asia/bangladesh-latest.osm.pbf |
| Local path | `data/downloaded_data/OSM/geofabrik/bangladesh-latest.osm.pbf` (gitignored by `data/downloaded_data/*`) |
| Retrieved | 2026-12-05 (08:39-08:41 local) |
| Snapshot | Geofabrik `bangladesh-updates/state.txt`: `timestamp=2026-12-04T21:21:30Z`, `sequenceNumber=4959` (OSM minutely sequence 7401151) |
| Size | 356 326 885 bytes |
| md5 | `000eafdab33588764575e422d422f80f` (matches Geofabrik `.md5`) |
| sha256 | `41c076206b98997e8d87c65385ff09c64e804495c54f34b38970fd526980752b` |
| Licence | ODbL 1.0, © OpenStreetMap contributors |
| CRS | EPSG:4326 |
| Used by | `config/BGD/base.yaml` `infrastructure.OSM.source: pbf` (aeroway, power, substation layers) |
| Cache | `data/downloaded_data/OSM/pbf/bangladesh-latest_41c076206b98/` |
| Side files | `.md5`, `bangladesh-updates-state.txt`, `bangladesh-latest.headers.txt` next to the extract |

Note: the file name says `latest`. Re-downloading replaces it; the sha256-keyed cache folder
changes with it, but update this entry and keep the old file if comparison is needed.

## NREL ATB cost inputs (solar and wind)

| Field | Value |
|---|---|
| Source | NREL Annual Technology Baseline (ATB), 2024 edition, electricity |
| URL | https://oedi-data-lake.s3.amazonaws.com/ATB/electricity/parquet/2024/v3.0.0/ATBe.parquet (about: https://atb.nrel.gov/electricity/2024/technologies) |
| Local file | `data/downloaded_data/NREL/ATB/ATBe.parquet` (local mtime 2025-10-08; `atb_year` = 2024) |
| Filter | scenario Moderate, core_metric_case Market, crpyears 20, tax_credit_case PTC |
| Cost year | `core_metric_variable` = 2024 for both (config `cost_year`; user decision 2026-12-05). Solar was 2022 before. |
| Solar | Utility PV, Class5: OCC 1378.92, CAPEX 1551.27, Fixed O&M 21.61 (2022 was 1366.60 / 1482.68 / 23.77) |
| Wind | Land-Based Wind, Technology 3 (Class9 row): OCC 1564.56, CAPEX 1764.36, Fixed O&M 40.43 |
| Units | Not stated in the file (`units` column empty). Config comments say OCC "$/ kW" and Fixed O&M "mill. $/ MW"; these disagree in scale and need checking against the ATB 2024 documentation. |

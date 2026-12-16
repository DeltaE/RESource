# Data manifest: inputs to PYPSA_BC_2025 (run of 2026-12-15)

Run: `results/Canada/BC/PYPSA_BC_2025_V4_2025_20261215/` (repointed 2026-12-15; V1, for which this manifest was first compiled, was deleted). Provenance note: `../provenance/PYPSA_BC_2025_V4_20261215.md`. Each run now also writes an automated file-level manifest (`data_manifest_<run>.md/.json`) with current SHA-256 values; this document keeps the licence review and open items, which the automated one does not do.
Config: `config/CAN/base.yaml` via `config/CAN/scenarios/pypsa_bc_2025.yaml`. Compiled 2026-12-15 from the resolved
run config, the run log, the local files and their timestamps.

## How to read this manifest

**Local date** is the file's last-modified date on disk. It is used as a stand-in for the retrieval date,
except where a manifest or log records the retrieval itself.

**Licence tags:**

| Tag | Meaning |
|---|---|
| [config] | The licence URL is in the run config. |
| [V 2026-12-15] | Checked on the provider's own page on 2026-12-15. |
| [K] | Known licence. It was not checked against the provider page on the date of this manifest. |
| [SOURCE NEEDED] | The licence is not known. |

Every [K] needs a check against the provider page before publication. The results of the 2026-12-15 check are in §6.

## 1. Weather and resource

| Dataset | Provider / version | Source URL | Local file (date, SHA-256) | CRS / resolution / units | Licence |
|---|---|---|---|---|---|
| ERA5 hourly reanalysis, 2025 | ECMWF / Copernicus C3S, via `era5-edh` | see cutout manifest | `data/downloaded_data/cutout/Canada/BC_2025.nc`, downloaded 2026-12-15 (20:47–20:52 UTC per manifest), `8ef83db3606f5d48848782bf7e09fef8f0a37a734fb193ad21ec125bf7a003ff` | EPSG:4326, 102 × 49 cells (0.25°), 8,760 h, UTC 2025-01-01 08:00 to 2026-01-01 07:00; 15 variables incl. `wnd100m` (m/s), `influx_*` (W/m²) | CC BY 4.0 (CDS dataset page) [V 2026-12-15]; see §6 |
| Global Wind Atlas, mean wind speed 100 m | DTU / World Bank, GWA version [SOURCE NEEDED] | `https://globalwindatlas.info/api/gis/country/CAN/wind-speed/100` | `data/downloaded_data/GWA/BC_Canada_wspd_100m.tif`, 2026-08-04, `77acff2238d5a4c1c4836ac8afa69655610833d7c7a15e3801fc4c048d643434` | m/s, 250 m [K] | CC BY 4.0 [K]: the provider page could not be read; see §6 |

Note on the GWA file: the config names it `Canada_wspd_100m.tif`, but the file on disk is a BC clip with a
`BC_` prefix.

Cutout manifest: `studies/_shared/manifests/era5_cutouts/era5_cutouts_BC_2025_2025.json` (`all_valid: true`,
no duplicate timesteps).

## 2. Boundaries

| Dataset | Provider / version | Source URL | Local file (date, SHA-256) | CRS / notes | Licence |
|---|---|---|---|---|---|
| GADM 4.1, level 2, British Columbia | GADM 4.1 | [SOURCE NEEDED]; the config records no URL | `data/processed_data/regions/gadm41_Canada_L2_BC.geojson`, 2026-10-08, `03c566f80893790a9ed29fb0bd8da3165757121f7dae17fb8513a39267f12384` | EPSG:4326; 28 regional districts; `NAME_2` → `Region` | Free for academic and other non-commercial use; redistribution and commercial use need prior permission (gadm.org/license.html) [V 2026-12-15] |

The raw GADM download for Canada is not in `data/downloaded_data/GADM/`, so the processing step cannot be
re-traced.

## 3. Land eligibility (exclusions)

| Dataset | Provider / version | Source URL | Local file (date, SHA-256) | CRS / resolution | Licence |
|---|---|---|---|---|---|
| GAEZ v4 land resources (`LR.zip`) | FAO / IIASA, GAEZ v4 | `https://s3.eu-west-1.amazonaws.com/data.gaezdev.aws.fao.org/LR.zip` | `data/downloaded_data/GAEZ/LR.zip`, 2026-08-04, `491830101065dce05f716e59f6c5d317f409863fad05f58a47759ec5e44a855f` | EPSG:4326, 5 arc-min [K] | [SOURCE NEEDED]: no v4 data licence found; see §6 |
| Excluded areas, 2017 (BC clip) | GAEZ v4, `LR/excl` | as above | `data/processed_data/GAEZ/BC/exclusion_2017.tif`, 2026-10-08, `45e19c0fd4ecc4c05fd94cc5f3cf67c9270ae88da5b6175ebcab5428910716f5` | classes 2–7 excluded for wind and solar | as above |
| Median terrain slope (BC clip) | GAEZ v4, `LR/ter` | as above | `data/processed_data/GAEZ/BC/slpmed05.tif`, 2026-10-08, `a1c71c9a98584929c1ddb981e73dcab3dc1e62adcec1d8ea554b7787589f6e43` | wind excludes classes 7–9, solar 8–9 | as above |
| Land Cover of Canada 2020 | Natural Resources Canada | `https://datacube-prod-data-public.s3.ca-central-1.amazonaws.com/store/land/landcover/landcover-2020-classification.tif` | `data/downloaded_data/custom_land_layers/LandCover/landcover-2020-classification.tif`, 2026-08-04, `ebfecdb31e5f55adbd2c17350468d4d6f5ecf49326d75d3202b9f649344bd323` | 30 m, resampled to 100 m; excluded classes in the config | Open Government Licence – Canada [config]; not re-checked |
| CPCAD protected and conserved areas | ECCC, CPCAD 2025 | `https://data-donnees.az.ec.gc.ca/api/file?path=%2Fspecies%2Fprotectrestore%2Fcanadian-protected-conserved-areas-database%2FDatabases%2FProtectedConservedArea_2025.zip` | `data/downloaded_data/lands/ProtectedConservedArea_BC.pickle`, 2026-08-04, `5d6aeafcd04cafc816cab93839e8337080ed68a5bed39ffeac438eb466ff5406` | buffers by IUCN category in the config | Open Government Licence – Canada (ECCC catalogue record, use limitation) [V 2026-12-15] |
| Agricultural Land Reserve | BC Agricultural Land Commission, `last_updated: 2025-12` (from the config) | `https://www.alc.gov.bc.ca/assets/alc/assets/about-the-alc/alr-and-maps/maps-and-gis/gis-mapping-folder/alr_polygons.zip` (and `alr_lines.zip`) | `data/downloaded_data/custom_land_layers/ALC/alr_merged.geojson`, 2026-08-04, `eae131c4e2f5563c9566aaeb26f40999a0821b6ec8ebe4231245137bae843d2f` | EPSG:3005 | [SOURCE NEEDED] |
| OSM aeroways | OpenStreetMap contributors | Overpass / OSM extract; query date [SOURCE NEEDED] | `data/downloaded_data/OSM/BC_aeroway.geojson`, 2026-08-04, `52d66cb8a61449a5433bb84dda3ecfdbb520b4d1405b3e924b2cc67f9dcb4230` | tags aerodrome, runway, taxiway, helipad, apron, gate; buffered | ODbL 1.0, credit "© OpenStreetMap contributors" (openstreetmap.org/copyright) [V 2026-12-15] |

Two dates in this section disagree and need a check:

- **ALR:** the config says `last_updated: 2025-12`, but the local file is dated 2026-08-04. Check which ALR
  release the file holds.
- **CPCAD:** the file is dated 2026-08-04. Confirm that it was built from the 2025 release named in the URL.

## 4. Grid

| Dataset | Provider / version | Source | Local file (date, SHA-256) | Notes | Licence |
|---|---|---|---|---|---|
| CODERS substations | CODERS (SESIT, University of Victoria), API | `http://api.sesit.ca` (credentials in `credentials/coders_api.yaml`, not tracked) | `data/downloaded_data/CODERS/network/substations.pkl`, fetched during the run on 2026-12-15 14:16, `a27b547349578fb763ddbd9e09400a6d6023b15c41673081b8c21a9928844517` | filter kept 144 of 644 substations | [SOURCE NEEDED]; access needs an API key |
| CODERS transmission lines | as above | as above | `data/downloaded_data/CODERS/network/transmission_lines.pkl`, 2026-12-15 14:16, `fe0bd14b50c34bb653a8770da0158154389fda1b309f32f429fb2d1e7bde45e9` | | [SOURCE NEEDED] |

The CODERS API has no version identifier. A later fetch may return different data, so the files above are the
only record of what this run used. Keep them.

## 5. Technology and cost

| Dataset | Provider / version | Source URL | Local file (date, SHA-256) | Notes | Licence |
|---|---|---|---|---|---|
| Annual Technology Baseline, electricity | NREL ATB 2024, v3.0.0 | `https://oedi-data-lake.s3.amazonaws.com/ATB/electricity/parquet/2024/v3.0.0/ATBe.parquet` | `data/downloaded_data/NREL/ATB/ATBe.parquet`, 2026-10-08, `22e75dfcb93f8c61e94f9fa3390f04bf943d67ad224b1c6b428c71cfbea7350b` | Land-based wind (Wind Turbine Technology 3, Class 9) and utility PV (Class 7, tracking); `core_metric_parameter` OCC → `capex`, Fixed O&M → `fom`; case Market, scenario Moderate, crpyears 20; `core_metric_variable` (cost year) 2024 for wind, 2022 for solar; ATB USD/kW ÷ 1000 → million/MW. Full rows are copied into each export's `_cost_metadata.json`. ATB dollar year [SOURCE NEEDED] | CC BY 4.0 (OEDI submission 6006) [V 2026-12-15] |
| Grid connection cost (`grid_connection_cost_per_Km` 2.6, `tx_line_rebuild_cost` 0.56) | MISO Transmission Cost Estimation Guide and Exploratory Cost Estimate Workbook for MTEP26 (drafts, PSC item 04, 2026-03-11); source named by the analyst 2026-12-15 | `https://cdn.misoenergy.org/20260311%20PSC%20Item%2004%20MISO%20Transmission%20Cost%20Estimation%20Workbook%20for%20MTEP26_Draft745047.xlsx` (guide: `..._Guide_for_MTEP26_Draft744888.pdf`) | not stored; workbook retrieved 2026-12-15, SHA-256 `9b4a5668cce2a9fe51cd43db7ba1f872fbc746d65a9ded5360246852e15660c3` | 2026 USD, **million USD per mile**, by US state. Table 4.1-1 new AC single circuit: 230 kV 2.15–2.78, 345 kV 3.48–4.35; Table 4.1-3 reconductor 138–230 kV 0.50. No exact match. `docs/source/notes/config.md` lists 1.616 and 0.348 per km = 2.6 and 0.56 ÷ 1.609, so the values are most likely per mile but RESource applies them per km (grid cost ~1.6× too high); `tx_line_rebuild_cost` is applied once per connection, not per mile. US Midwest costs, not BC. Provisional | Not stated in guide or workbook [SOURCE NEEDED] |
| Wind turbine power curve, `3.2M114_NES` (ID 93, 3.2 MW, Senvion/REpower) | Open Energy Platform, wind turbine library | `https://openenergy-platform.org/api/v0/schema/supply/tables/wind_turbine_library/rows` | `data/downloaded_data/OEDB/3.2M114_NES.yaml`, 2026-08-04, `06e6ce3e45a8d383d65528e5b320c93e3f1581dde0c3a1e1893ff74d30627b54` | hub height as set in the YAML | ODbL 1.0 [K]: the OEP page shows no licence; see §6 |

## 6. Licence check of 2026-12-15

| Dataset | Result | Evidence |
|---|---|---|
| ERA5 | **Conflict.** The CDS dataset page gives "CC-BY licence". ECMWF Confluence pages say the "Licence to use Copernicus products" applies. The manifest takes the dataset page. Either way, cite DOI 10.24381/cds.adbb2d47 and credit Copernicus. | https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels |
| GADM 4.1 | Verified. Use in journal maps is allowed. **Redistributing the boundary file needs permission**, so do not publish `gadm41_Canada_L2_BC.geojson`. | https://gadm.org/license.html |
| CPCAD | Verified: Open Government Licence – Canada. | ECCC catalogue record 6c343726-1e92-451a-876a-76e17d398a1c |
| OSM | Verified: ODbL 1.0. A derived database must stay under ODbL; maps may use any licence if they credit OSM. | https://www.openstreetmap.org/copyright |
| NREL ATB 2024 | Verified: CC BY 4.0, "unless otherwise noted". | https://data.openei.org/submissions/6006 |
| Global Wind Atlas | **Not verified.** The site loads its text with JavaScript, so it could not be read. World Bank, EEA and energydata.info catalogues list CC BY 4.0. | https://datacatalog.worldbank.org/search/dataset/0038957 |
| GAEZ v4 | **Not verified.** The only FAO user agreement found is for GAEZ **v3.0** (2012): non-commercial reproduction is allowed with acknowledgement of FAO/IIASA; commercial use needs permission. The v4 download page shows no terms, and the earlier "CC BY-NC-SA 3.0 IGO" belongs to an FAO publication, not the data. | https://www.fao.org/fileadmin/user_upload/gaez/docs/User_Agreement_and_Disclaimer_EN.pdf ; ask GAEZ@fao.org |
| OEP wind turbine library | **Not verified.** The OEP table pages show no licence. A GitHub issue gives the credit line "© Reiner Lemoine Institut, ODbL-1.0" and notes that some manufacturers' entries may carry their own restrictions. | https://github.com/OpenEnergyPlatform/data-preprocessing/issues/28 |

## 7. Open items

1. Find the licences marked [SOURCE NEEDED]: ALR and CODERS.
2. Record the GADM source URL and keep the raw Canada download.
3. Record the GWA version and the OSM query date.
4. Record the ATB dollar year used for the LCOE.
5. Confirm the ALR release and the CPCAD release (see the notes under §3).
6. Resolve the ERA5 licence conflict, and get licence statements for GWA, GAEZ v4 and the OEP turbine library from the providers (see §6).
7. Do not redistribute the GADM-derived boundary file without permission from GADM.
8. Fix the grid cost units (values look per mile, used per km), pick a MISO MTEP26 workbook row (voltage, circuit, state) or a BC source, record currency and dollar year in `economic_parameters`.
9. Align the ATB cost year (`core_metric_variable`) for wind (2024) and solar (2022), or justify the difference.

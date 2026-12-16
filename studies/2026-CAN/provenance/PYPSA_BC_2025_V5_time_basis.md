# PyPSA_BC 2025 results pack V5: time basis and checks against V4

Run `PYPSA_BC_2025_V5_2025_20261216` (pack: `results/Canada/BC/PYPSA_BC_2025_V5_2025_20261216/`),
16 December 2026. V5 re-exports V4 (`PYPSA_BC_2025_V4_2025_20261215`) in UTC−7 so that the
hourly profiles align with the PyPSA_BC model snapshots, which are naive `Etc/GMT+7`
(PyPSA_BC `config/params.yaml`, `snapshot.timezone_convert`). V1–V4 are kept unchanged.

## What changed

| Item | V4 | V5 |
|---|---|---|
| BC `timezone_convert` | `Etc/GMT+8` (UTC−8, PST; `config/CAN/base.yaml`) | `Etc/GMT+7` (UTC−7), set in `config/CAN/scenarios/pypsa_bc_2025.yaml` only |
| ERA5 2025 window (UTC) | 2025-01-01 08:00 to 2026-01-01 07:00 | 2025-01-01 07:00 to 2026-01-01 06:00 |
| Profile time stamps (naive local) | 2025-01-01 00:00 to 2025-12-31 23:00, UTC−8 | 2025-01-01 00:00 to 2025-12-31 23:00, UTC−7 |
| Code | `ac2ba31` | `73149cc` (adds the cached-cutout time-axis check, `269c588`) |

The time stamps are a fixed offset all year (no daylight saving): UTC−7 equals Pacific
Daylight Time in summer and is one hour ahead of Pacific Standard Time in winter.

The `base.yaml` BC default stays `Etc/GMT+8`. `Etc/GMT+N` means UTC−N (POSIX sign).

## ERA5 inputs

- `data/downloaded_data/cutout/Canada/BC_2025.nc` was rebuilt for the UTC−7 window on
  2026-12-16. The UTC−8 file used by V4 was moved, not deleted, to
  `data/downloaded_data/cutout/Canada/_superseded_GMT+8/BC_2025.nc`.
- The wind rescaling uses the ERA5 mean 100 m wind speed over `weather.GWA.era5_reference_years`
  [2000, 2024] (`config/CAN/base.yaml`). The cutouts for 2014–2021 and 2023 were deleted on
  2026-12-15 (their window was one hour off for UTC−8) and re-downloaded on 2026-12-16 for
  the UTC−7 window; manifests in `studies/2026-CAN/manifests/era5_cutouts/`. A one-hour shift
  of the window has no material effect on a 25-year mean.
- Known flaw: the pack's `data_manifest_*.json` also lists the superseded
  `_superseded_GMT+8/BC_2025.nc` (picked up by the manifest's file pattern); it was not used.

## Checks

| Check | V4 | V5 | Result |
|---|---:|---:|---|
| Wind clusters / capacity | 17 / 15.00 GW | 18 / 15.00 GW | one cluster added, see below |
| Solar clusters / capacity | 12 / 5.00 GW | 12 / 5.00 GW | same |
| Capacity-weighted `capital_cost_annualised`, wind / solar (M/MW/yr) | 0.216 / 0.150 | 0.216 / 0.150 | same |
| Capacity-weighted mean CF, wind / solar | 0.399 / 0.223 | 0.400 / 0.223 | same |
| Rows, first and last time stamp | 8,760; 2025-01-01 00:00; 2025-12-31 23:00 | 8,760; 2025-01-01 00:00; 2025-12-31 23:00 | as required |
| Solar shift against V4 | | V5 hour *h* = V4 hour *h* − 1 (correlation 1.00000) | one hour, as intended |
| Solar noon | | profile centroid 13:21 in V5 stamps; solar noon 12:57 UTC−7 at 119.3° W (capacity-weighted) | consistent (same 0.4 h lag as the WB6 check) |

**Extra wind cluster.** All 162 candidate wind clusters are the same in V4 and V5; their screening
LCOE differs by at most 0.03 USD/MWh, because the one-hour window shift changes each annual mean
slightly. This swaps two near-tied clusters at ranks 19 and 20: `Skeena-QueenCharlotte_5`
(80.5 MW, 84.03 USD/MWh) and `PeaceRiver_2` (4,439 MW, 84.06). The selection is greedy by rank
and stops at the first cluster that does not fit the 15 GW budget. In V4, `PeaceRiver_2` came
first and stopped the selection; in V5, `Skeena-QueenCharlotte_5` is taken first. The 15 GW
total is kept by trimming the last cluster: `Thompson-Nicola_2` from 881.9 MW (V4) to 801.4 MW (V5).

## Open issue (not fixed; affects V4 and V5 alike)

`RESources.select_top_sites` (`src/RESource/RESources.py`) fills the remaining budget with
`sites[sites.index > top_sites.index.max()].head(1)`. The index is the cluster name, so this
picks the next cluster in alphabetical order, not in rank order. Both packs therefore trim
`Thompson-Nicola_2` (rank 27, 87.8 USD/MWh) instead of the next-ranked cluster, `PeaceRiver_2`
(84.06 USD/MWh). Correcting it would replace about 0.8 GW at 87.8 USD/MWh with the same
capacity at 84.06 USD/MWh and change the pack, so it needs the maintainer's decision.

# 2026-CAN: BC wind and solar clusters for PyPSA_BC

Scope: British Columbia, wind and solar. Profiles use ERA5 weather year 2025, hourly in UTC, 8,760 h, not rescaled.
Variability columns use the ERA5 BC cutouts for 2000 to 2024.

- Config: `config/CAN/scenarios/pypsa_bc_2025.yaml` (run_id PYPSA_BC_2025_V4)
- Committed projects (fixed, not clustered): `manifests/BC_CFP24_committed.csv`, built from
  `data/validation_data/BC_CFP24.csv` (see `BC_CFP24_SOURCE.md`)
- ERA5 cutout manifests: `studies/_shared/manifests/era5_cutouts/era5_cutouts_BC_*.json`
- Open values: `placeholder_register.md`
- Current run: `results/Canada/BC/PYPSA_BC_2025_V4_2025_20261215/`. Provenance: `provenance/PYPSA_BC_2025_V4_20261215.md`
- Input data manifest: generated in the run folder (`data_manifest_<run>.md/.json`); the curated licence review is `manifests/data_manifest_PYPSA_BC_2025.md`
- Superseded V1 provenance note: `archive/PYPSA_BC_2025_20261215.md`

Hydro alignment: PyPSA_BC `config/params.yaml` sets `model_year: 2021`. These profiles are 2025;
PyPSA_BC must move to 2025 or the years will not match.

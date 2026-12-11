# Superseded on 2026-12-11

This version (v2, 2026-12-10) grouped wind cells into cost bands of at least ten ERA5
cells per band, which left Kosovo, Montenegro and North Macedonia with a single wind
cluster priced at the country average (North Macedonia 112 USD/MWh). The cost-sensitive
downstream model then saw no competitive wind option in those countries. The note was
reissued as `manuscripts/2026-12-11_v3_internal/` with capacity-based cost bands
(up to five per country, each of at least 100 MW; `RESource.cost_bands`), rebuilt from
the same regional runs `VRElow_2025_20261210`.

Paths inside this folder still point at the former layout: `studies/2026-WB6/scripts/`
is now `notebooks/studies_WB6/scripts/` (the min-cells sensitivity script became
`wb6_min_mw_sensitivity.py`), and `results/Studies/...` outputs moved to
`notebooks/studies_WB6/outputs/` (git-ignored). The stores no longer hold the v2
clusters: `--write-store` replaced them with the v3 bands on 2026-12-11. Kept intact for
the record; do not cite.

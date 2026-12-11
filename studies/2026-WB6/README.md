# 2026-WB6: Western Balkans solar and wind capacity and profiles

Regional study of developable solar and onshore wind capacity, cost-ranked wind
clusters and hourly capacity-factor profiles for Albania, Bosnia and Herzegovina,
Kosovo, Montenegro, North Macedonia and Serbia (WB6), weather year 2025.

**Current manuscript:** [manuscripts/2026-12-10_v2_internal/WB6_capacity_and_profiles_2025.md](manuscripts/2026-12-10_v2_internal/WB6_capacity_and_profiles_2025.md)
(also as `.docx` in the same folder).

## Folder layout

| Path | Content |
|---|---|
| `manuscripts/2026-12-10_v2_internal/` | Current note (`.md`, `.docx`), references and their verification, working-tree patch, `clusters/` (cluster table and hourly profiles in `timeseries/`), `stats/` (dash checks, site check of 25 plants, profile statistics), `figures/` (Figures 1–5), `provenance/` (input manifest, `method_and_steps.json`, SHA-256 checksums) |
| `scripts/wb6_capacity_note.py` | Post-processing: land-use sharing, haircuts, LCOE thresholds, clusters, profiles; `--write-store` puts the clusters into the regional stores for the dash |
| `scripts/wb6_profile_plot.py` | Figure 5 (cluster vs member-cell profiles) and `_Profile_stats.csv` (saturation share, cut-out steps per wind cluster) |
| `scripts/wb6_dash_check.py` | Verifies that the RESource dash reproduces the note's numbers (writes the Checks CSV) |
| `data_manifest.md` | Datasets with provider, version, retrieval, licence, CRS, units |
| `archive/2026-12-10_v1_internal/` | Superseded version, kept intact (see its `SUPERSEDED.md`) |

## Cell pieces and ERA5 cells

Rows of a regional `cells` table are *cell pieces*: 0.25° ERA5 cells cut by municipality
borders. Pieces carry their own land, capacity and screening LCOE but share one weather
profile. Wind cost bands are therefore built from whole ERA5 cells (`wind_bands` in
`scripts/wb6_capacity_note.py`, imported by the publication notebook): pieces are combined
per cell, cells are sorted by screening LCOE and cut into k = clamp(n_ERA5_cells // 10, 1, 5)
bands per country, so each band holds at least ten independent weather series and no cell
is split. All cell counts (`n_cells`, Table 8, Figure 5) are unique ERA5 cells. Issue,
choice and consequences: manuscript Section 4.6.

## Inputs

Regional runs `results/WesternBalkanRegions/<code>/VRElow_2025_20261210/` from
`config/WB6/scenarios/baseline.yaml` (`uv run resource config/WB6/scenarios/baseline.yaml --year 2025`).
Publication figures 1–4 come from `notebooks/studies_WB6/publication_plots.ipynb`.
Every path, run tag and commit is listed in the manuscript's `provenance/…_Input_Manifest.json`.

## Rebuild

```bash
uv sync --locked --all-extras
uv run resource config/WB6/scenarios/baseline.yaml --year 2025          # six regional stores (~6 min)
uv run python studies/2026-WB6/scripts/wb6_capacity_note.py --year 2025 --write-store
uv run python studies/2026-WB6/scripts/wb6_profile_plot.py --year 2025
uv run python studies/2026-WB6/scripts/wb6_dash_check.py results/Studies/WB6_capacity_note/<run> studies/2026-WB6/manuscripts/<v>/stats/<Name>_Checks.csv
uv run python studies/2026-WB6/scripts/wb6_site_check.py results/Studies/WB6_capacity_note/<run> studies/2026-WB6/manuscripts/<v>/stats/<Name>_Site_check.csv
# figures 1-4: run notebooks/studies_WB6/publication_plots.ipynb (WEATHER_YEAR = 2025, DATESTAMP = '20261210')
# citations: numbered Vancouver links + reference list, rendered from the .bib (re-run after editing citations)
uv run python studies/2026-WB6/scripts/render_citations.py studies/2026-WB6/manuscripts/2026-12-10_v2_internal/WB6_capacity_and_profiles_2025.md studies/2026-WB6/manuscripts/2026-12-10_v2_internal/WB6_capacity_and_profiles_2025_References.bib
cd studies/2026-WB6/manuscripts/2026-12-10_v2_internal
pandoc WB6_capacity_and_profiles_2025.md --lua-filter ../../scripts/html_anchors.lua -o WB6_capacity_and_profiles_2025.docx
S=provenance/WB6_capacity_and_profiles_2025_Deliverables.sha256; sha256sum $(awk '{print $2}' $S) > /tmp/sha && mv /tmp/sha $S
```

# 2026-WB6: Western Balkans solar and wind capacity and profiles

Regional study of developable solar and onshore wind capacity, cost-ranked wind
clusters and hourly capacity-factor profiles for Albania, Bosnia and Herzegovina,
Kosovo, Montenegro, North Macedonia and Serbia (WB6), weather year 2025.

**Current manuscript:** [manuscripts/2026-12-11_v3_internal/WB6_capacity_and_profiles_2025.md](manuscripts/2026-12-11_v3_internal/WB6_capacity_and_profiles_2025.md).
No `.docx` has been built for this version; build it on request (command below).

Everything for this study lives in this folder: notebooks, scripts, manuscripts and
their deliverables. `results/` holds only workflow outputs (the six regional stores).
Study outputs that scripts and notebooks write go to `outputs/` (git-ignored); a
manuscript version folder keeps copies of what it reports.

## Folder layout

| Path | Content |
|---|---|
| `manuscripts/2026-12-11_v3_internal/` | Current note (`.md`), references and their verification, `clusters/` (cluster table and hourly profiles in `timeseries/`), `stats/` (dash checks, site check of 25 plants, profile statistics, band-size sensitivity), `figures/` (Figures 1–5, A1–A6), `provenance/` (input manifest, `method_and_steps.json`, SHA-256 checksums, internal value provenance) |
| `publication_plots.ipynb` | Figures 1–4 of the note (wind cost bands with existing wind farms, layer stack, land availability, cell screening LCOE) |
| `Visuals_WB6_CELLS_combined.ipynb`, `Visuals_WB6_LANDs_combined.ipynb` | Cell and land maps of the six countries (templates `publication_cells_images.md`, `publication_lands_images.md`); not used in the note |
| `wb6_population_notebook.ipynb` | WorldPop 2020 population-density maps (context for the haircut factors) |
| `explore_Store_n_Visuals_WB6.ipynb` | Exploration of the regional stores |
| `scripts/wb6_capacity_note.py` | Post-processing: land-use sharing, haircuts, LCOE thresholds, cost bands, profiles; `--write-store` puts the clusters into the regional stores for the dash |
| `scripts/wb6_min_mw_sensitivity.py` | Band-size sensitivity (50, 100, 200 MW) and country-level wind statistics |
| `scripts/wb6_profile_plot.py` | Figure 5 (cluster vs member-cell profiles) and `_Profile_stats.csv` (saturation share, cut-out steps per wind cluster) |
| `scripts/wb6_site_check.py` | Site check: the model cell and cost band that hold each existing plant |
| `scripts/wb6_dash_check.py` | Verifies that the RESource dash reproduces the note's numbers (writes the Checks CSV) |
| `scripts/wb6_stepwise_land_figures.py`, `scripts/html_anchors.lua` | Annex figures A1–A6 (stacked run maps); pandoc filter for the optional `.docx` |
| `data_manifest.md` | Datasets with provider, version, retrieval, licence, CRS, units |
| `outputs/` | Git-ignored study outputs: `capacity_note/<year>_<stamp>/`, `capacity_note/min_mw_sensitivity_<year>_<stamp>/`, `publication_plots/<stamp>/` |
| `archive/2026-12-10_v1_internal/`, `archive/2026-12-10_v2_internal/` | Superseded versions, kept intact (see each `SUPERSEDED.md`) |

## Wind cost bands

Rows of a regional `cells` table are *cell pieces*: 0.25° ERA5 cells cut by municipality
borders. Pieces carry their own land, capacity and screening LCOE but share one weather
profile, so pieces are first combined into whole ERA5 cells. The cells of a country with
screening LCOE ≤ 130 USD/MWh are sorted by cost into a supply curve, which
`RESource.cost_bands.capacity_bands` (called by `wind_bands` in
`scripts/wb6_capacity_note.py` and by the publication notebook) cuts into
k = min(5, total MW // 100) bands of near-equal capacity. Each cell goes to the band
holding the midpoint of its capacity, so no cell is split; a band under 100 MW merges into
the neighbour with closer cost.

**100 MW is the analyst's assumption** (2026-12-11): a band below 100 MW is treated as too
small to be a viable investment option for the downstream capacity-expansion model. It is
not taken from the literature. For weather year 2025 the cap of five bands binds in every
country, so 50, 100 and 200 MW give identical bands (smallest band 244 MW). All cell counts
(`n_cells`, Table 8, Figure 5) are unique ERA5 cells. Rule, rationale and consequences:
manuscript Sections 1 (note), 4.5 and 4.6.

## Inputs

Regional runs `results/WesternBalkanRegions/<code>/VRElow_2025_20261215/` from
`config/WB6/scenarios/baseline.yaml` (`uv run resource config/WB6/scenarios/baseline.yaml --year 2025`).
Existing wind farms on Figure 1: [`data/validation_data/existing_VREs_WB6.csv`](../../data/validation_data/existing_VREs_WB6.csv) (name,
capacity, status and coordinate source per row where known). Every path, run tag and
commit is listed in the manuscript's `provenance/…_Input_Manifest.json`.

## Rebuild

```bash
uv sync --locked --all-extras
uv run resource config/WB6/scenarios/baseline.yaml --year 2025          # six regional stores (~6 min with cached ERA5)
uv run python notebooks/studies_WB6/scripts/wb6_capacity_note.py --year 2025 --write-store
uv run python notebooks/studies_WB6/scripts/wb6_min_mw_sensitivity.py --year 2025
uv run python notebooks/studies_WB6/scripts/wb6_profile_plot.py --year 2025
uv run python notebooks/studies_WB6/scripts/wb6_dash_check.py notebooks/studies_WB6/outputs/capacity_note/<run> notebooks/studies_WB6/manuscripts/<v>/stats/<Name>_Checks.csv
uv run python notebooks/studies_WB6/scripts/wb6_site_check.py notebooks/studies_WB6/outputs/capacity_note/<run> notebooks/studies_WB6/manuscripts/<v>/stats/<Name>_Site_check.csv
# figures 1-4: run notebooks/studies_WB6/publication_plots.ipynb (WEATHER_YEAR = 2025, DATESTAMP = '20261215')
# citations: numbered Vancouver links + reference list, rendered from the .bib (re-run after editing citations)
uv run python -m RESource.citations notebooks/studies_WB6/manuscripts/<v>/WB6_capacity_and_profiles_2025.md notebooks/studies_WB6/manuscripts/<v>/WB6_capacity_and_profiles_2025_References.bib
cd notebooks/studies_WB6/manuscripts/<v>
# optional, only when a .docx is wanted:
# pandoc WB6_capacity_and_profiles_2025.md --lua-filter ../../scripts/html_anchors.lua -o WB6_capacity_and_profiles_2025.docx
S=provenance/WB6_capacity_and_profiles_2025_Deliverables.sha256; sha256sum $(awk '{print $2}' $S) > $S.new && mv $S.new $S
```

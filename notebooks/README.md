# RESource notebooks

All repository notebooks live under this directory. Start Jupyter from the
repository root so configuration and data paths resolve consistently:

```bash
uv sync --locked --extra notebooks
uv run jupyter lab notebooks/
```

New notebooks must import the installed package as `RESource`. Do not modify
`sys.path`, change the process working directory, or install packages from a
notebook cell.

## BC weather-resource variability and droughts

`post_processing/BC_weather_drought.ipynb` analyzes the 2005–2024 BC annual
cutouts, including joint low wind and solar resource days, event durations,
seasonality, threshold sensitivity and an interactive animation. It needs the
GADM BC boundary in `data/processed_data/regions/` and all 20 annual files under
`data/downloaded_data/cutout/Canada/`. It fails rather than silently skipping a
missing year or incompatible field. The cutouts can be acquired with
`resource-cutout-multiyear`; review the download requirements first.

From the repository root, after installing the notebook extra, create a new
portable HTML report (the output must not already exist):

```bash
uv run python -m RESource.analytics.weather_report \
  notebooks/post_processing/BC_weather_drought.ipynb \
  --output results/Studies/BC_ERA5_weather_years/weather_2005_2024_new.html
```

Set `BC_WEATHER_START` and `BC_WEATHER_END` for a different inclusive period.
Shorter runs are exploratory and do not represent the 20-year climatology.
The notebook records the selected years, source modules, timestamp bounds,
input SHA-256 hashes, missing days and methodology. It uses fixed UTC−8 and
BC-area weighting; incomplete days break events. Overlapping UTC timestamps
use the file matching the local year, and the report records discrepancies
between the provincial averages. These are meteorological
resource droughts, not generation shortfalls or energy adequacy estimates.
Verify ERA5/ERA5T status and input licence terms before publishing.

For an offline interactive spatial map of all cutout variables, use:

```bash
uv run python -m RESource.analytics.weather_map \
  --output results/Studies/BC_ERA5_weather_years/bc_weather_map_new.html
```

The map uses annual cell means, fixed layer-specific scales across years, and
an optional difference from the period mean. Azimuths use circular means;
directional anomalies are not shown. Boundary cells are displayed in full.
See the map's provenance section for source files, checksums and missing hours.
`--start` and `--end` select another inclusive period.

## Recommended starting points

The maintained end-to-end regional workflows are:

- `workflows/resources_playground_CAN.ipynb`
- `workflows/resources_playground_WB6.ipynb`

These notebooks demonstrate orchestration and analysis. Reusable implementation
belongs in `src/RESource`, not in notebook cells.

## Organization

This folder holds samples only. Study notebooks live in the study repositories:
[VRE_studies_Canada](https://github.com/eliasinul/VRE_studies_Canada), [VRE_studies_WB6](https://github.com/eliasinul/VRE_studies_WB6) and [VRE_studies_BGD](https://github.com/eliasinul/VRE_studies_BGD).

- `workflows/`: end-to-end runs for Canada and the Western Balkans.
- `explore_store.ipynb`: open a results store and plot from it.
- `post_processing/`: samples of work on finished runs:
  - `WB6_grid_routing.ipynb`: grid connection by least-cost routing.
  - `BC_weather_drought.ipynb`: variability and resource droughts from ERA5.
- `Publication_resources_EGY360/`: figures and sensitivity analysis of the
  [published BC paper](https://doi.org/10.1016/j.energ.2026.100077), also kept in the
  Canada study repository.
- `enhancements/`: experimental features not part of the stable workflow.
- `archive/NREL_ATB_notebooks/`: provenance of the removed `lcoe_calculator` module; not runnable.

The samples keep their saved outputs. Rerunning them needs the inputs or stores they name:
run the workflow for the region first, or work in the study repository, where they are complete.

## Maintenance policy

A notebook may be removed when it is empty, an exact or source-equivalent copy,
explicitly marked old, replaced by package code, or dependent on APIs that no
longer exist. Historical work that remains scientifically relevant should move
into a clearly named case-study or publication folder instead of being copied
into documentation directories.

Automated tests verify that notebooks are valid JSON and that none are stored
outside this directory. Full notebook execution is intentionally separate because
many analyses require large external datasets and service credentials.

## WB6 combined analytics

The dashboard uses adjusted capacities when a store holds validated `capacity_haircuts/`
tables, and reports the reductions. Its Data tab previews and exports the original tables as
stored. If source tables later change, the dashboard warns and shows original capacities
instead. The notebooks that write these tables, with the WB6 factors and assumptions, are in
[VRE_studies_WB6](https://github.com/eliasinul/VRE_studies_WB6).

## Publishing notebook studies

The dashboard's **Studies** tab displays PNG, JPEG, GIF and WebP images anywhere
under `Studies`. From the Stores tab, open `results/`, `Studies/`, or another
parent folder; browsers require this selection for access. Studies need no
store or Pyodide. Images without a description are still shown.

For another notebook, prepare an `images.md` template with an optional introductory
paragraph and one `## filename.png` heading per image, followed by its description as plain text. Headings must match
the image filenames exactly. Keep scientific assumptions, units and provenance
accurate; mark unknowns explicitly. Markdown is displayed as plain text.
Use `create_study_output` to create a fresh, non-overwriting run:

```python
from RESource.study import create_study_output

run = create_study_output(ROOT, "my_study", "my_notebook", ROOT / "notebooks/my_images.md")
figure_dir = run / "figures"
# Save figures into figure_dir.
```

The dashboard associates each image with the closest ancestor `images.md`.
Templates may use Python `string.Template` placeholders, supplied through the
optional `variables` argument. Each run gets its own copy, which may be edited
to record run-specific details. Previously generated runs are not moved or
overwritten.

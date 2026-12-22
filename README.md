<img src="docs/source/_static/Issue_msg_box.png" alt="Issue" width="600"/>


__One of the many solutions ?__

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/brand/resource-morph.svg">
  <img src="docs/source/_static/brand/resource-morph-light.svg" alt="RESource logo" width="250">
</picture>

__A Modular and Transparent Open-Source Framework for Sub-National Assessment of Solar and Land-based Wind Potential.__

> RESource is described and applied in the peer-reviewed publication
> [Mapping feasible renewable transition space: Land-use, conservation, and grid-access constraints on wind and solar in British Columbia](https://doi.org/10.1016/j.energ.2026.100077).

RESource is developed to enable reproducible, adaptable assessments of VRE potential that are sensitive to local constraints and planning priorities. We developed a structured, modular workflow that integrates geospatial, temporal, economic, and regulatory data to evaluate site suitability for solar and wind energy development. This structured methodology ensures transparency and transferability, allowing RESource to be adapted for different regions and scaled for long-term strategic energy planning.


## Workflow overview
<img src="docs/source/_static/workflow.jpg" alt="high_level_workflow" width="1000"/>

## 🚀 Quick Start

**New to RESource?** Get started with

📖 **[Full Quickstart Guide](https://deltae.github.io/RESource/#quick-start)** | 📚 **[Complete Documentation](https://deltae.github.io/RESource/)**

### Installation

After the first PyPI release, install the `deltae-resource` distribution.
The Python import name remains `RESource`:

```bash
pip install deltae-resource
```

Until that release is published, clone the repository and use the locked `uv`
development workflow below.

For local development, `uv` creates the environment from the committed lockfile
and installs RESource in editable mode:

```bash
git clone https://github.com/DeltaE/RESource.git
cd RESource
uv sync --locked
uv run pytest
uv run resource --help
```

Notebook users can install the notebook extra:

```bash
uv sync --locked --extra notebooks
uv run jupyter lab notebooks/
```

See the [notebook index](notebooks/README.md) for maintained workflows and the
notebook retention policy.

New code should import the package as `RESource`. The former `RES` namespace is
temporarily retained as a compatibility layer for existing notebooks.

#### Just want to explore a results store?

If you only care about the output of a scenario run — the `.h5` store
under `results/<Country>/<Region>/<RUN_ID>/` — you don't need to install the full RESource pipeline
(no `atlite`, `cdsapi`, `cfgrib`, `rioxarray`, `osmnx`, `pygadm`, ...).
Every store is a plain `pandas.HDFStore` file, so a much lighter
environment is enough to open it and do post-processing:

New pipeline runs write stores under `results/`. Existing stores under
`data/store/` are not moved or reused automatically; the first run in the new
location recomputes any missing cached steps. `find_stores()` searches both
locations, from the working directory up to the project root.

```bash
uv venv .venv-viewer
source .venv-viewer/bin/activate   # .venv-viewer\Scripts\activate on Windows
uv pip install -r requirements-viewer.txt
uv pip install --no-deps -e .
jupyter lab notebooks/
```

[`notebooks/explore_store.ipynb`](notebooks/explore_store.ipynb) walks through
listing available store files, inspecting what keys/tables they contain,
loading a table (with geometry columns auto-decoded if `geopandas` is
installed), and a few basic post-processing/plotting examples. It uses the
lightweight reader in [`src/RESource/store_viewer.py`](src/RESource/store_viewer.py)
from the local package installation above. `--no-deps` keeps this optional
viewer environment from installing the full assessment pipeline dependencies.

For an interactive browser dashboard, install the `dash` extra and build it:

```bash
uv sync --locked --extra dash
uv run resource-dash   # writes dash/RESource_dash.html
```

<video src="https://github.com/DeltaE/RESource/raw/main/docs/source/_static/videos/RESource_Dash_showcase_30s.mp4" controls width="600"></video>

*30-second tour of the RESource Dash.*

Open the generated HTML and select a store. The **Land analytics** tab shows
the stored land maps, class distributions and layer-impact figures; larger
images can be loaded on demand. A combined view can be filtered by region.
Stores without these figures show an empty state. The browser reads the stores
locally; Pyodide is downloaded when needed.

The **Profiles** tab derives hourly cluster profiles from cell time series using
the current Cluster tab settings. They are exploratory and do not modify the
store. Older stores without cell inputs show their stored cluster profiles instead.
In a combined-region view, Cluster can group the whole area or group each region
separately; the Profiles tab uses the same choice.

Chart **SVG** and **PNG** buttons export a white-background publication figure
with its title, study context, legends and notes. SVG text uses Arial with
Liberation Sans/Arimo fallbacks; fonts are not embedded. PNGs are 4,000 pixels
wide (600 pixels per inch at a 6.67-inch manuscript width); set the physical
size in the manuscript or image editor. Review labels and journal requirements
before submission.

The Map tab also has publication export buttons. Exports follow the current
viewport and selected layers, cropping unused space around visible geometry,
with legends; background map tiles are omitted. Cell maps use consistent
metric-specific palettes across the dashboard: green for land availability,
blue-green for developable area, orange-red for solar capacity factor, purple
for wind capacity factor, slate for grid distance and the Story cost palette
for LCOE. Cluster rank retains its own palette.
Cluster-map exports include the rank and visible grid legends even when the
on-screen legend is minimized. Maps use the dashboard's simplified geometry and
rounded summaries, not the full-resolution GIS data in the store.

Use **A4 report** in the header to prepare an in-browser report for the active
store or combined view, then print it or save it as a PDF. It includes a cover,
available cell maps and supply curve, exploratory cluster maps and monthly
profiles using the current Cluster settings, and stored land analytics images.
All PNGs loaded from a Studies folder are included as supplementary images with
their paths, not automatically matched to the active store. Unavailable figures
and read errors are listed in the report. It does not include every interactive
tab, filter or profile. Review provenance, assumptions, labels and results
against the original store before publishing; files remain local.

When a store contains validated adjusted cell and cluster capacities, the
dashboard uses them and displays the applied reductions. Original tables remain
available in the Data tab. See the [notebook guide](notebooks/README.md#wb6-combined-analytics)
for the WB6 assumptions and storage format.

The **Studies** tab shows notebook images and their Markdown descriptions from
a selected folder named `Studies/`. Study notebooks and scripts now write their
figures to `notebooks/<study>/outputs/` (git-ignored), which the tab does not yet
recognise; runs written earlier under `results/Studies/` still load. See the
[notebook study guide](notebooks/README.md#publishing-notebook-studies) for the
reusable output format.

```python
from RESource.RESources import RESources_builder
```

### 🔑 API keys and licences

> [!IMPORTANT]
> **Never commit a key.** Keep keys and licence files out of code, notebooks, saved notebook
> output, configuration files and logs. Git ignores the real files in `credentials/`.

RESource reads its keys from these places:

| Service | Used for | Where RESource looks | When you need it |
|---|---|---|---|
| [Earth Data Hub](https://earthdatahub.destine.eu/) | ERA5 weather cutouts | `credentials/edh_api.yaml` or `EARTHDATAHUB_API_KEY` | Creating a cutout with the first source, `era5-edh`; without it the base configs fall back to Copernicus |
| [Copernicus CDS](https://cds.climate.copernicus.eu/how-to-api) | ERA5 weather cutouts | `~/.cdsapirc` | Only with `weather.cutout.module: era5` |
| CODERS | Canadian grid data | `credentials/coders_api.yaml` | Canadian runs; without a key, a saved copy of the tables is used, else grid nodes come from OpenStreetMap |

**Setting up by hand:** follow the [credentials guide](credentials/README.md). This is all you need
to run RESource.

> [!TIP]
> **Several projects sharing the same keys? We suggest [Claviger](https://github.com/eliasinul/Claviger).**
> It keeps API keys and solver licences (such as Gurobi, for models that use RESource outputs) in
> one local folder, links them into each project and can make an encrypted backup.
> Claviger is optional, and its repository is private, so the link opens only for people with access.

With Claviger cloned next to RESource and your keys saved in it, run:

```bash
cd ../Claviger
./claviger.py status                  # which keys are present and private
./claviger.py link edh ../RESource    # link the Earth Data Hub key into credentials/
./claviger.py link coders ../RESource # Canadian runs only
./claviger.py leaks ../RESource       # check tracked files for your keys before you push (not the Git history)
```

If a key has been committed, revoke it at the provider and create a new one. Deleting the file is
not enough, because the key stays in the Git history.

### Enhanced Analysis Pipeline

The installed `resource` command provides flexible region selection with colored output:

| Command | Description |
|---------|-------------|
| `resource config/CAN/scenarios/baseline.yaml --year 2024` | Canadian analysis (all provinces) |
| `resource config/WB6/scenarios/baseline.yaml --year 2023` | Western Balkans analysis (all countries) |
| `resource config/WB6/scenarios/baseline.yaml --year 2023 -r AL BA` | Specific regions only |
| `resource-multiyear config/CAN/scenarios/baseline.yaml --start 2014 --end 2024 -r BC` | Sequential multi-year assessment |
| `resource --help` | Show all available options |

**Features:** Smart region detection • Input validation • Colored error messages • Flexible region selection

By default, the pipeline writes scored cells and cell-level time series for Dash
without clustering. Add `--cluster` to `resource` or `resource-multiyear` to
produce the legacy cluster and top-site outputs.

Open the [standalone run configurator](src/RESource/assets/web_ui/index.html) in
a browser to prepare a shell command without a server. It does not execute the
workflow or validate inputs against the configuration; running the command still
requires a RESource environment.

### Country Reports

The `resource-report` command builds a self-contained HTML report for a country — resolved input config per scenario (with diffs against the base config), a scenario-vs-scenario contrast, and solar plots — directly from existing `resource` pipeline outputs on disk. It never re-runs the assessment; it only reads whatever is already in `results/<Country>/<Region>/<RUN_ID>/`.

**1. Install the `reporting` extra** (pulls in `jinja2`):

```
uv sync --extra reporting
```

**2. Make sure the pipeline has run at least once** for the scenarios/regions you want to report on, e.g.:

```
resource config/CAN/scenarios/baseline.yaml --year 2024 -r BC
```

**3. Build the report:**

```
resource-report CAN --regions BC
```

| Command | Description |
|---------|-------------|
| `resource-report CAN --regions BC` | Report for one region, all scenarios found under `config/CAN/scenarios/` |
| `resource-report CAN` | Report for every region declared in the scenario configs |
| `resource-report CAN --scenarios baseline no_buffers` | Restrict to specific scenarios |
| `resource-report CAN --regions BC AB --out /tmp/my_reports` | Custom regions and output directory |
| `resource-report --help` | Show all available options |

Output is written to `reports/<Country>/<Country>_<Regions>_report_<timestamp>.html` — a single portable file (images are embedded as base64) that opens directly in a browser, offline.

See [`docs/examples/CAN_BC_solar_report.html`](docs/examples/CAN_BC_solar_report.html) for a sample report generated from the Canada/BC scenarios.

------

## 🗺️ Studies using RESource

This repository holds the tool: source code, tests, documentation, sample configurations and
a few sample notebooks. Each study keeps its data, post-processing, manuscripts and reports in
its own repository, with RESource as a submodule in `models/RESource`.

| Study | Repository | Scope |
|---|---|---|
| Canada and British Columbia | [VRE_studies_Canada](https://github.com/eliasinul/VRE_studies_Canada) | BC wind and solar clusters for PyPSA, wind variability and climate, investigative licences and the grid, other provinces. Includes the [published BC paper](https://doi.org/10.1016/j.energ.2026.100077) |
| Western Balkans (WB6) | [VRE_studies_WB6](https://github.com/eliasinul/VRE_studies_WB6) | Solar and wind capacity, cost bands and hourly profiles for six countries |
| Bangladesh | [VRE_studies_BGD](https://github.com/eliasinul/VRE_studies_BGD) | Weather-driven solar and wind potential of the eight divisions, and energy planning under uncertainty |

The study repositories are private while the work is under way, so their links open only for
people with access.

------

## 📋 Key Features

- **🌍 Multi-Regional**: Canada, Western Balkans, and custom regions
- **⚡ Multi-Technology**: Wind and solar resource assessment
- **🔧 Modular Design**: Configurable exclusions, constraints, and parameters
- **📊 Rich Outputs**: Time series, capacity maps, and interactive visualizations
- **🔄 Reproducible**: Locked environments and standardized workflows

------

## Build the documentation

Documentation is built with Sphinx through the locked uv environment:

```bash
uv sync --locked --extra docs
uv run sphinx-build -W --keep-going -b html docs/source docs/_build/html
```

Preview the generated site locally:

```bash
uv run python -m http.server 8000 --directory docs/_build/html
```

Then open <http://localhost:8000>. For a complete clean rebuild, use:

```bash
uv run sphinx-build -E -a -W --keep-going \
  -b html docs/source docs/_build/html
```

Documentation pages live in `docs/source/notes/`, navigation is maintained in
`docs/source/index.md`, and images belong in `docs/source/_static/`. Add every new
page to an appropriate `toctree` in `index.md` and resolve all strict-build warnings.
The generated `docs/_build/` directory is ignored; commit documentation sources,
not generated HTML.

Authorized maintainers can deploy a reviewed build through the established
`gh-pages` branch workflow:

```bash
uvx ghp-import --no-jekyll --push --force \
  --branch gh-pages --remote origin docs/_build/html
```

This force-pushes generated documentation to the remote `gh-pages` branch. Review
the local site and follow the [developer deployment guide](docs/source/notes/deployment.md)
before running it.

------

## 📚 Resources

- **[Complete Setup Guide](docs/source/notes/setup_guide.md)** - Installation and environment setup
- **[Quickstart Guide](docs/source/notes/quickstart.md)** - Get running in 5 minutes
- **[🏔️ BC Case Study](https://deltae.github.io/RESource/notes/case_BC.html)** - Detailed regional analysis
- **[📘 Full Documentation](https://deltae.github.io/RESource/)** - Complete reference
- **[📄 Peer-reviewed publication](https://doi.org/10.1016/j.energ.2026.100077)** - Methodology and British Columbia application
- **[Contributing](CONTRIBUTING.md)** - Development setup, standards, and pull-request expectations
- **[Developer deployment](docs/source/notes/deployment.md)** - Package and documentation release procedure
- **[Development pipeline](docs/source/notes/development_pipeline.md)** - Active and planned methodological work

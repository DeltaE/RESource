---
html_theme.sidebar_secondary.remove: true
---

# RESource

<section class="rs-hero">
  <div class="rs-hero-copy">
    <span class="rs-chip"><i></i>Open source · peer-reviewed method</span>
    <h2 class="rs-h1">Where can wind and solar <em>really</em> be built?</h2>
    <p class="rs-lede">RESource is a modular, transparent framework for sub-national
    assessment of solar and land-based wind potential. It combines land eligibility,
    ERA5 weather, grid access and cost into site-level capacity, capacity factors
    and supply curves you can rebuild from a locked checkout.</p>
    <div class="rs-actions">
      <a class="rs-cta rs-primary" href="sections/get_started.html">
        <b>Get started</b><small>Install and run your first region</small>
      </a>
      <a class="rs-cta rs-ghost" href="notes/case_BC.html">
        <b>See a case study</b><small>British Columbia, wind and solar</small>
      </a>
    </div>
  </div>
  <div class="rs-hero-art">
    <div class="rs-intro">
      <picture>
        <source media="(prefers-reduced-motion: reduce)" srcset="_static/brand/resource-morph.svg#still">
        <img class="dark-light" src="_static/brand/resource-morph.svg" alt="A sun and a wind turbine glide together and become the RESource logo">
      </picture>
      <button class="rs-replay" type="button" hidden aria-label="Replay the intro animation" title="Replay">↻</button>
    </div>
  </div>
</section>

<div class="rs-stats">
  <div class="rs-stat"><b>2</b><span>Technologies: solar PV and land-based wind</span></div>
  <div class="rs-stat"><b>Hourly</b><span>ERA5 profiles, wind bias-corrected to GWA</span></div>
  <div class="rs-stat"><b>{{tests_functions}}</b><span>Test functions across {{tests_files}} files</span></div>
  <div class="rs-stat"><b>1 CLI</b><span><code>resource CONFIG --year YEAR</code></span></div>
</div>

<h2 class="rs-sec">Explore</h2>

<div class="rs-grid rs-grid-4">
  <a class="rs-card" href="sections/get_started.html"><span class="rs-n">01</span><b>Get started</b><p>Install, configure and run from the command line.</p></a>
  <a class="rs-card" href="sections/user_guide.html"><span class="rs-n">02</span><b>User guide</b><p>Configuration, assumptions, data sources and methods.</p></a>
  <a class="rs-card" href="sections/studies.html"><span class="rs-n">03</span><b>Studies</b><p>British Columbia case study. In progress: Bangladesh, Western Balkans, advanced BC studies.</p></a>
  <a class="rs-card" href="sections/testing.html"><span class="rs-n">04</span><b>Testing</b><p>What the suite guarantees, and how to run it.</p></a>
</div>

<a class="rs-card rs-present" href="https://eliasinul.github.io/presentations/talks/resource.html" target="_blank" rel="noopener">
  <span class="rs-present-ico" aria-hidden="true">▶</span>
  <span class="rs-present-txt"><span class="rs-n">Presenting RESource?</span><b>Use the ready-made talk deck</b><p>An overview deck of RESource for talks, lectures and project meetings. Opens in a new tab.</p></span>
  <span class="rs-present-go" aria-hidden="true">→</span>
</a>

<h2 class="rs-sec" id="robust">Why you can trust the numbers</h2>

<p class="rs-sub">Results feed planning decisions, so the tests pin units, CRS, identifiers,
the configuration contract and storage, not only "the code runs". The suite runs
offline, with no credentials, in a temporary directory.</p>

<div class="rs-grid rs-grid-3">
  <div class="rs-card rs-static"><span class="rs-tag">{{tests_rows_science}} files</span><b>Science core</b><p>LCOE and capital recovery, capacity from land availability, GWA wind rescaling, CF filters, cluster choice and time zones, each checked against hand-worked toy inputs.</p></div>
  <div class="rs-card rs-static"><span class="rs-tag">{{tests_rows_weather}} files</span><b>Weather (ERA5)</b><p>One ERA5 source per config with no silent fallback, retry only on queue limits, leap-year hour counts, and drought events that never bridge missing days.</p></div>
  <div class="rs-card rs-static"><span class="rs-tag">{{tests_rows_data}} files</span><b>Data and storage</b><p>Store round trips keep CRS and merge correctly, geodesic grid distances, atomic downloads, and step caching that reruns only when relevant config changes.</p></div>
  <div class="rs-card rs-static"><span class="rs-tag">{{tests_rows_config}} files · {{tests_snapshots}} snapshots</span><b>Config contract</b><p>Reviewed snapshots of resolved regional configs. Any change shows up as a key-by-key diff before it reaches a result.</p></div>
  <div class="rs-card rs-static"><span class="rs-tag">{{tests_rows_cli}} files</span><b>CLI and reporting</b><p>Exit codes, logging, run folders, provenance and timing reports, notebooks and packaged assets behave the same on every machine.</p></div>
  <div class="rs-card rs-static"><span class="rs-tag">Regression guard</span><b>Bugs stay fixed</b><p>Every fixed defect gets a regression test. A known, unfixed defect is written as the correct behaviour and marked strict xfail, so it cannot change silently.</p></div>
</div>

<p class="rs-more"><a href="sections/testing.html">Read the full test catalogue →</a></p>

<h2 class="rs-sec">Run it</h2>

```bash
python -m pip install deltae-resource
resource --help
```

Contributors working from source use `uv` only:

```bash
uv sync --locked --all-extras
uv run resource CONFIG --year YEAR -r REGION   # start with one small region
uv run pytest
```

See the [quick-start guide](notes/quickstart.md), the
[installation guide](notes/setup_guide.md) and the
[command-line guide](notes/run_usage.md).

<h2 class="rs-sec">The method</h2>

<a class="rs-pub" id="publication" href="https://doi.org/10.1016/j.energ.2026.100077" target="_blank" rel="noopener">
  <span class="rs-pub-ico" aria-hidden="true"><svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/></svg></span>
  <span class="rs-pub-body">
    <span class="rs-pub-chip">Publication</span>
    <span class="rs-pub-kicker">Journal article · Energy 360 · 2026</span>
    <span class="rs-pub-title">Where can wind and solar realistically be built in British Columbia?</span>
    <span class="rs-pub-text">This study maps where new wind and solar projects could realistically go in British Columbia.
    It removes places that are protected, environmentally sensitive, or unsuitable for development.
    It also checks whether promising locations are close enough to the electricity grid.
    The results show how land choices can change the amount of renewable energy available.
    The maps can help planners compare practical pathways toward a cleaner electricity system.</span>
    <span class="rs-pub-link">Read the paper in Energy 360 ↗</span>
  </span>
</a>


RESource enables reproducible, adaptable assessments of VRE potential that respond to
local constraints and planning priorities. Its modular workflow integrates
geospatial, temporal, economic and regulatory data to evaluate site suitability for
solar and wind energy, so it can be adapted to other regions and scaled for
long-term planning.

<img class="rs-figure" src="_static/Assessment_steps_highLevel.jpg" alt="High-level assessment steps"/>

<img class="rs-figure" src="_static/workflow.jpg" alt="RESource workflow overview"/>

<h2 class="rs-sec">RESource Dash</h2>

<video class="rs-figure" src="_static/videos/RESource_Dash_showcase_30s.mp4" controls></video>

*A 30-second tour of RESource Dash, a browser-based viewer for exploring assessment
stores (land analytics, capacity and country reports) without re-running the
pipeline.*

<div class="rs-footer-card">
  <img src="_static/brand/delta-e.png" alt="Delta E+ Research Lab">
  <p>RESource is developed at the <a href="https://github.com/DeltaE">Delta E+ Research Lab</a>,
  Simon Fraser University. <a href="https://github.com/DeltaE/RESource">Source</a> ·
  <a href="https://github.com/DeltaE/RESource/issues">Report an issue</a> ·
  <a href="notes/citation.html">Cite</a> ·
  <a href="https://eliasinul.github.io/presentations/talks/resource.html">Talk deck</a></p>
</div>

```{toctree}
:hidden:
:maxdepth: 2

sections/get_started
sections/user_guide
sections/studies
sections/testing
sections/developers
```

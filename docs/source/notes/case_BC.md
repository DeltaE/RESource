<img src="../_static/graphic_RES_banner_BC.jpg" alt="assessment_steps" width="800"/>

# Case study: VRE site selection in British Columbia

To demonstrate RESource's practical utility, we apply the framework to the Canadian province of British Columbia (BC). BC presents an ideal testbed due to its varied geography—coastal areas, rugged mountains, and interior plateaus—and a favorable policy environment, including the [Clean Energy Act](https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/10022_01), [expedited permitting processes for wind projects](https://news.gov.bc.ca/releases/2025ECS0006-000100) and renewable energy targeted call for power [2024](https://www.bchydro.com/work-with-us/selling-clean-energy/2024-call-for-power.html), [2025](https://www.bchydro.com/work-with-us/selling-clean-energy/2025-call-for-power.html) by BC Hydro. These characteristics offer a rich context for testing spatial, technical, and regulatory dimensions of VRE siting.

## Data sources
The RESource framework integrates multiple data sources to characterize VRE potential in BC:
Here is a quick overview of the data sources used in this case study:

<img src="../_static/Data_CAN_study.jpg" alt="Extraction of Spatial Grid Cells in BC" width="600"/>

```{seealso}
[Detailed overview of the data sources used in this case study.](https://deltae.github.io/RESource/notes/data.html)
```

## Coordinate Reference System (CRS)

CRS is a critical choice when it comes to geospatial analysis. RESource involves area calculations as an impact of spatial filters usage on land availability for site development.

Here is a summary of the CRS used in this tool and study.

| CRS ([EPSG](https://epsg.io/about)) | Name / Projection                | Units   | Coverage    | Purpose and Recommended Use in BC Study                                                         |
| ---------- | -------------------------------- | ------- | ----------- | ------------------------------------------------------------------------------ |
| **4326**   | WGS 84 (Geographic)              | Degrees | Global      | Storage, data exchange, global overlays.                                       |
| **3005**   | NAD83 / BC Albers Equal Area     | Meters  | BC          | Provincial analyses (area, buffers, land use, siting). Official BC projection. |
| **3347**   | NAD83 / Canada Albers Equal Area | Meters  | Canada-wide | Pan-Canadian analyses (NRCan datasets, multi-province work). 3005 is better suitable for  land-area calculations in BC explicit studies.                   |
| **3035**   | ETRS89 / LAEA Europe             | Meters  | Europe      | European datasets only (default CRS for atlite's Exclusion Container, i.e. for land area calculation). **Not suitable for BC.**                               |

```{tip}
Users of this tool (or in any other geospatial analysis!) should critically review the preferred CRS for area calculation. Check EPSG Resources for more details on regional coordinate system suitability. Meter/degree-based (default/explicit for regions) CRS is configurable in RESource.
```

---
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


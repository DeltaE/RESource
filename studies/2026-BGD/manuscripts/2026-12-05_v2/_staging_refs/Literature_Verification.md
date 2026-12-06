# Literature verification, v2 staging (2026-12-05)

Method: every DOI resolved via the Crossref REST API (api.crossref.org/works/DOI) on 2026-12-05; title, all authors, year, venue, volume/issue/pages matched and written to refs.bib from that record. **[V] here covers the bibliographic record only.** Relevance lines are from title and prior knowledge; abstracts were not re-read in this pass. Read at least the abstract before citing each one for a specific claim.

## v1 re-verification (7 entries)

| v1 key | new key | tag | finding |
|---|---|---|---|
| Shiraishi2019 | shiraishi2019geospatial | [V] | Matches Crossref. |
| Heimiller2018 | heimiller2018southasia | [V] | Matches the OSTI record. |
| Hasan2024 | hasan2024bangladesh | [V] | Matches Crossref. |
| Hofmann2021 | hofmann2021atlite | [V] | Matches Crossref. v1 had no issue number; issue = 62 added. The version used still needs to be stated. |
| Jacobson2018 | jacobson2018assessing | [V] | v1 used "Jacobson and others". OSTI/Crossref lists Jacobson, Draxl, Jimenez, O'Neill, Capozzola, Lee, Vandenberghe, Haupt, so the full list is now filled in. Cross-check it against the report title page. |
| Joshi2023 | joshi2023identifying | [K] | nrel.gov could not be reached today. The record was checked in v1. |
| NREL2024ATBPV | nrel2024atbpv | [K] | atb.nrel.gov could not be reached today. |

v1 also had two non-bibliographic problems. Its verification file states that "Energy" has ISSN 2753-3751, but that ISSN belongs to Environmental Research: Energy. The v1 target was also ERE, not Energy 360, so the journal-fit text must be rewritten.

## All entries

| key | tag | source checked | URL/DOI | date | relevance | section |
|---|---|---|---|---|---|---|
| shiraishi2019geospatial | [V] | Crossref API record | https://doi.org/10.1016/j.apenergy.2018.10.123 | 2026-12-05 | Prior BD national GIS/MCDA siting with land-use conflict | Intro; Discussion |
| heimiller2018southasia | [V] | Crossref API record | https://doi.org/10.2172/1479639 | 2026-12-05 | NREL South Asia wind/solar supply curves incl. BD | Intro; Discussion benchmark |
| hasan2024bangladesh | [V] | Crossref API record | https://doi.org/10.1016/j.esd.2024.101511 | 2026-12-05 | High-res BD solar PV potential reassessment | Intro; Discussion |
| hofmann2021atlite | [V] | Crossref API record | https://doi.org/10.21105/joss.03294 | 2026-12-05 | atlite software (state version used) | Methods |
| jacobson2018assessing | [V] | Crossref API record | https://doi.org/10.2172/1476253 | 2026-12-05 | NREL/USAID BD wind measurement and mapping | Intro; Validation |
| hersbach2020era5 | [V] | Crossref API record | https://doi.org/10.1002/qj.3803 | 2026-12-05 | ERA5 reanalysis | Methods (data) |
| staffell2016using | [V] | Crossref API record | https://doi.org/10.1016/j.energy.2016.08.068 | 2026-12-05 | Bias-corrected reanalysis wind power (Renewables.ninja) | Methods; Validation |
| pfenninger2016longterm | [V] | Crossref API record | https://doi.org/10.1016/j.energy.2016.08.060 | 2026-12-05 | 30-yr validated PV output from reanalysis/satellite | Methods; Weather years |
| pfenninger2017dealing | [V] | Crossref API record | https://doi.org/10.1016/j.apenergy.2017.03.051 | 2026-12-05 | Planning implications of single vs multiple weather years | Intro gap; Weather years |
| bloomfield2016quantifying | [V] | Crossref API record | https://doi.org/10.1088/1748-9326/11/12/124025 | 2026-12-05 | Power-system sensitivity to climate variability rises with VRE | Intro; Weather years |
| collins2018impacts | [V] | Crossref API record | https://doi.org/10.1016/j.joule.2018.06.020 | 2026-12-05 | Inter-annual wind/solar variation effects on power system | Weather years |
| raynaud2018energy | [V] | Crossref API record | https://doi.org/10.1016/j.renene.2018.02.130 | 2026-12-05 | Definition/climatology of VRE energy droughts | Energy droughts |
| ohlendorf2020frequency | [V] | Crossref API record | https://doi.org/10.1088/1748-9326/ab91e9 | 2026-12-05 | Frequency/duration of low-wind events from 40 yr reanalysis | Energy droughts |
| gruber2022towards | [V] | Crossref API record | https://doi.org/10.1016/j.energy.2021.121520 | 2026-12-05 | Multi-country validation ERA5/MERRA-2 wind with GWA bias correction | Methods; Validation |
| davis2023global | [V] | Crossref API record | https://doi.org/10.1175/BAMS-D-21-0075.1 | 2026-12-05 | Global Wind Atlas dataset description | Methods (data) |
| ryberg2018evaluating | [V] | Crossref API record | https://doi.org/10.3390/en11051246 | 2026-12-05 | Land eligibility constraint methods | Methods (land eligibility) |
| trondle2019homemade | [V] | Crossref API record | https://doi.org/10.1016/j.esr.2019.100388 | 2026-12-05 | Multi-scale eligibility/potential, Europe | Methods; Discussion |
| lopez2012us | [V] | Crossref API record | https://doi.org/10.2172/1219777 | 2026-12-05 | NREL GIS technical potential method | Methods |
| mckenna2022highresolution | [V] | Crossref API record | https://doi.org/10.1016/j.renene.2021.10.027 | 2026-12-05 | Review of potential definitions and wind assessment methods | Intro; Methods |
| horsch2018pypsaeur | [V] | Crossref API record | https://doi.org/10.1016/j.esr.2018.08.012 | 2026-12-05 | Network/site clustering in open models | Methods (clustering) |
| frysztacki2021strong | [V] | Crossref API record | https://doi.org/10.1016/j.apenergy.2021.116726 | 2026-12-05 | Effect of spatial resolution/clustering on VRE results | Methods (clustering); Discussion |
| siala2019impact | [V] | Crossref API record | https://doi.org/10.1016/j.esr.2019.100362 | 2026-12-05 | Region choice/clustering of VRE potentials | Methods (clustering) |
| hoffmann2020review | [V] | Crossref API record | https://doi.org/10.3390/en13030641 | 2026-12-05 | Time-series aggregation review | Weather years; Discussion |
| jurasz2020review | [V] | Crossref API record | https://doi.org/10.1016/j.solener.2019.11.087 | 2026-12-05 | Complementarity concepts and metrics | Discussion |
| ramon2019what | [V] | Crossref API record | https://doi.org/10.1002/qj.3616 | 2026-12-05 | Reanalysis near-surface wind skill comparison | Methods; Limitations |
| urraca2018evaluation | [V] | Crossref API record | https://doi.org/10.1016/j.solener.2018.02.059 | 2026-12-05 | ERA5 GHI evaluation (Europe) | Methods; Limitations |
| murcia2022validation | [V] | Crossref API record | https://doi.org/10.1016/j.apenergy.2021.117794 | 2026-12-05 | Validation of simulated wind time series | Validation |
| mondal2010assessment | [V] | Crossref API record | https://doi.org/10.1016/j.rser.2010.05.006 | 2026-12-05 | Early BD RE resource potential | Intro |
| halder2015energy | [V] | Crossref API record | https://doi.org/10.1016/j.rser.2015.07.069 | 2026-12-05 | BD energy scarcity and RE potential review | Intro |
| grams2017balancing | [V] | Crossref API record | https://doi.org/10.1038/nclimate3338 | 2026-12-05 | Weather regimes and spatial balancing of wind | Discussion |
| kapica2024potential | [V] | Crossref API record | https://doi.org/10.1016/j.rser.2023.114011 | 2026-12-05 | Climate change and renewable energy droughts | Energy droughts; Discussion |
| mondal2011potential | [V] | Crossref API record | https://doi.org/10.1016/j.renene.2010.11.033 | 2026-12-05 | BD grid-connected PV potential | Intro |
| jourdier2020evaluation | [V] | Crossref API record | https://doi.org/10.5194/asr-17-63-2020 | 2026-12-05 | ERA5 vs others for wind power (France) | Limitations |
| joshi2023identifying | [K] | v1 check only | https://www.nrel.gov/docs/fy24osti/88268.pdf | 2026-11-22 | NREL BD REZ candidates | Discussion benchmark |
| nrel2024atbpv | [K] | v1 check only | https://atb.nrel.gov/electricity/2024/utility-scale_pv | 2026-11-22 | AC/DC capacity convention | Methods |
| esmap2019globalsolaratlas | [K] | GSA methodology page (HTTP 200) | https://globalsolaratlas.info/support/methodology | 2026-12-05 | Global Solar Atlas (GSA) solar benchmark | Methods; Validation |
| iepmp2023bangladesh | [?] | not retrieved | - | 2026-12-05 | BD RE targets | Intro (only after verification) |
| mcpp2021bangladesh | [?] | site 403 | - | 2026-12-05 | BD climate/RE ambition | Intro (only after verification) |

## Dropped or not found
- SREDA RE target pages: sreda.gov.bd could not be reached, so no entry was added. The local file background/Modelling_Notes_SREDA_Wind_Guideline_2026.md is a draft note and does not count as a source.
- Energy 360 scope: sciencedirect.com returned HTTP 403, so the scope is not verified. Check the Guide for Authors by hand.
- ERA5 wind or solar bias **specific to South Asia or Bangladesh**: Crossref searches found no clearly matching peer-reviewed record I could verify. Only general or European evaluations are included (ramon2019what, urraca2018evaluation, jourdier2020evaluation, gruber2022towards). This remains an open evidence gap.
- Bloomfield et al. on energy droughts (beyond the 2016 paper): not searched separately. kapica2024potential is co-authored by Bloomfield.

## Added 2026-12-05 (coordinator request)
| key | tag | source checked | URL/DOI | date | relevance | section |
|---|---|---|---|---|---|---|
| fao2024bangladesh | [V] | Crossref + FAO OKR abstract (abstract only) | https://doi.org/10.4060/cd1950en | 2026-12-05 | Cyclone Remal struck BD on 26 May 2024 (date only; humanitarian, not meteorological, source) | Discussion (extreme weather) |

Remal landfall location/time: NOT verified. The RSMC New Delhi report index (https://rsmcnewdelhi.imd.gov.in/report.php) loaded, but it lists no Remal report. Guessed IMD PDF URL returned 404. BMD was not tried. A Research Square preprint on Remal exists (10.21203/rs.3.rs-9883892/v1, not peer reviewed, not read).

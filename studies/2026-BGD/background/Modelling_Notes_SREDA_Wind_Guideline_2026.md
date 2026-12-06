# Modelling Notes: Alignment of RESource Framework with SREDA Onshore Wind Power Project Development Guideline, 2026 (Draft)

**Date:** 2026-07-05  
**Author:** Eliasinul Islam  
**Source document:** SREDA, "Onshore Wind Power Project Development Guideline for Bangladesh, 2026 (Draft, 01.07.2026)," Power Division, Ministry of Power, Energy & Mineral Resources. Available: https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-sreda/2026/6/fb5d9b1b-7318-46ff-9658-cbd590fe66da.pdf

---

## 1. Purpose

This note maps each substantive SREDA guideline requirement onto a corresponding RESource modelling component (exclusion layer, scoring weight, or methodology step). Items marked **[REQUIRED]** must be implemented or explicitly discussed in the paper. Items marked **[GAP]** are guideline requirements that current RESource cannot satisfy from available open data and must be flagged in the Discussion section.

---

## 2. Geospatial Exclusion Layers

| SREDA Guideline Requirement | Layer Type | RESource Implementation | Status |
|---|---|---|---|
| Reserved forests, protected areas (Forest Act 1927; Wildlife Act 2012) | Hard exclusion | Protected Areas shapefile (WDPA / BFD) buffered at project boundary | **[REQUIRED]** |
| Sundarbans UNESCO WHS + Ramsar + mangrove + tidal flats + coastal buffer zones | Hard exclusion | Sundarbans boundary + mangrove extent (Global Mangrove Watch) + Ramsar polygon | **[REQUIRED]** |
| UNESCO World Heritage / archaeological sites | Hard exclusion | UNESCO polygon + Bangladesh Archaeology Dept GIS (limited availability) | **[GAP — data availability]** |
| Bird / bat migration corridors (§3.6) | Hard exclusion / seasonal curtailment zone | BirdLife IBA polygons; no national BD bat corridor dataset | **[GAP — data availability]** |
| Occupied dwellings / residences | Hard exclusion — **300 m setback** (§5.2) | WorldPop / GPW population raster reclassified to built-up; 300 m buffer | **[REQUIRED]** |
| Public roads and highways | Hard exclusion — **1.1 × tip height** (~180–230 m for 165 m tip) | OSM road network buffered by 200 m (conservative) | **[REQUIRED]** |
| Railways | Hard exclusion — 1.1 × tip height | OSM railway layer buffered | **[REQUIRED]** |
| High-voltage overhead transmission lines | Setback (1.1 × tip height) AND proximity **scoring bonus** | BPDB/PGBPLC transmission line GIS; 200 m exclusion buffer + inverse distance grid scoring | **[REQUIRED]** — dual role |
| Public/community buildings: schools, hospitals, mosques (§5.2) | Hard exclusion — 1.1 × tip height | OSM amenity layer buffered | **[REQUIRED]** |
| Civil Aviation corridors (CAAB; §3.7) | Hard exclusion | CAAB flight path data — **not publicly available** | **[GAP — data not open]** |
| Agricultural land (§3.8 — NOC from Dept. of Agriculture Extension required, not blanket exclusion) | **Scenario layer** (not hard exclusion) | Three scenarios: S1 full exclusion; S2 single-crop / fallow available with NOC; S3 agrivoltaic dual use | **[REQUIRED]** — same S1/S2/S3 structure as BC paper |
| Flood embankments / Water Development Board structures | Hard exclusion / buffer | BWDB embankment GIS — limited open availability | **[GAP — partial data]** |
| BERC-regulated zones (char lands, riverine migration zones) | Risk scoring penalty | Char extent derived from Landsat temporal analysis (IWFM / CEGIS data) | **[REQUIRED]** |
| Cyclone storm surge zone (implied by §2.1 "climatic conditions: cyclone risk"; §3.5 climate vulnerability per IPCC AR6) | Risk scoring penalty / conditional exclusion | NOAA/SRTM storm surge inundation layer; wind turbine Class I zone | **[REQUIRED]** |

---

## 3. Wind Resource Data Standard (§2.4 / Schedule 1)

| Requirement | RESource Implementation | Status |
|---|---|---|
| Minimum 1 year measured data at hub height + 2 additional heights | ERA5 hourly reanalysis (hub height extracted via power law); SREDA mast data for validation | **[REQUIRED]** — note ERA5 as proxy for in-situ; flag P90 unavailability from reanalysis alone |
| Long-term correction ≥ 10 years (ERA5/MERRA-2 acceptable) | ERA5 1979–2024 used for long-term mean wind speed | **[REQUIRED]** |
| Cross-validation against SREDA national wind atlas | SREDA mast locations from WB project (§36 of WB ICR) — limited sites; Khurushkul 60 MW as validation anchor | **[REQUIRED]** |
| P50/P75/P90 yield estimates with uncertainty | Not directly computed in RESource v1; report P50 only; note limitation | **[GAP — methodology note required]** |
| Seasonal and directional analysis (wind rose, Weibull parameters) | ERA5 directional decomposition at cell level | **[REQUIRED]** |

---

## 4. Technical Scoring Parameters (§5.2, §5.4)

| Parameter | Guideline Value | RESource Input |
|---|---|---|
| Onshore wind CUF range for Bangladesh | **25–35%** (§5.4) | Use 28–32% range for coastal cells; 22–26% for inland cells |
| Residential setback | **300 m** | Hard exclusion buffer |
| Road/infrastructure setback | **1.1 × tip height** (use 200 m for 165 m tip) | Hard exclusion buffer |
| Inter-turbine spacing | 3D crosswind, 5D downwind | Inform theoretical density calculation (MW/km²) |
| Wake losses cap | ≤ 10% gross AEP | Apply 8–10% wake loss factor in net AEP calculation |
| Design life | 20–25 years | Use 25 years for LCOE calculation |
| IEC Wind Class | Class II (Vref ≥ 42.5 m/s) for most coastal; Class I (Vref ≥ 50 m/s) for high cyclone-risk zones | Flag Class I zones separately |

---

## 5. Grid Integration Scoring (§2.5 / Schedule 1)

| Requirement | RESource Implementation |
|---|---|
| Interconnection Feasibility Study (IFS) — formal requirement pre-PPA | RESource scores grid proximity as inverse distance to nearest 132/230 kV substation (PGBPLC network) |
| Grid reinforcement cost included in IFS | Use km-to-substation as cost proxy; assign penalty score >50 km |
| 37% VRE absorption limit (World Bank ICR, 2026) | Apply as system-level cap: total installed wind + solar ≤ 37% of peak demand in constrained scenarios |
| Real-time SCADA / ABT metering at pooling station (§6.1) | Model assumption — all cells assumed SCADA-capable at ≥50 MW scale |
| Energy storage requirement (§5.4 — SREDA/PGBPLC may require it) | Flag cells in remote coastal zones with >80 km grid distance as storage-mandatory |

---

## 6. Environmental / Social Scoring Layers

| Requirement | RESource Layer |
|---|---|
| 12-month avian/bat survey (§3.6, Schedule 1) | IBA polygons as proxy exclusion; flag as data gap |
| Noise: 2 km sensitive receptor radius (§3.2) | 300 m residential setback already captures most; note noise model not implemented at grid-cell scale |
| Shadow flicker: ≤30 hrs/yr / ≤30 min/day (§3.3) | Not modelled at grid scale — flag as project-level (post-RESource) requirement |
| CAAB aviation clearance (§3.7) | Not modelled — flag as project-level |
| Community Benefits Agreement (§7.2) | Not modelled — governance/policy layer outside RESource scope |

---

## 7. Agricultural Land Scenarios (Key BD-Specific Feature)

The guideline does **not** impose a blanket exclusion on agricultural land — it requires an NOC from the Department of Agriculture Extension and a land-use compliance check (§2.3). This is structurally analogous to BC's Agricultural Land Reserve but more permissive. The three RESource scenarios should be:

- **S1 — Full agricultural exclusion:** Conservative baseline. All cropland (multi-season) excluded. Aligns with IPP practice of avoiding agricultural land controversy.
- **S2 — Single-crop / fallow land available:** Cells classified as single-season cropland or seasonal fallow eligible, subject to modelled NOC pathway. SREDA guideline §2.3 supports this interpretation.
- **S3 — Agrivoltaic dual use:** Wind turbines on agricultural land with inter-row cropping maintained. No explicit prohibition in the guideline. Requires turbine spacing ≥ 3D crosswind (§5.2) to preserve light access.

---

## 8. Flood / Cyclone / Char Instability Layers (BD-Specific, No Guideline Analog in BC)

These are RESource additions with no BC equivalent:

- **Storm surge / cyclone inundation:** SREDA §3.5 requires IPCC AR6 climate vulnerability assessment. RESource should overlay a storm surge inundation zone (0–4 m above MSL in coastal southwest) as a risk penalty or conditional exclusion. Turbines in Class I wind zones (storm exposure) cost more and must be modelled separately.
- **Char land instability:** Ephemeral river islands (chars) have high wind exposure but zero land tenure stability — hard exclusion or high-penalty scoring tier. No guideline treatment; this is a RESource design choice. Source: CEGIS / IWFM char dynamics data.
- **Seasonal flooding of project sites:** WB ICR §81 confirms the 75 MW Feni plant and Sirajganj 68 MW plant operate on seasonally inundated land (6–7 months/year). RESource must model elevated foundation cost as a capacity factor penalty or LCOE adder for flood-affected cells.

---

## 9. New References Identified from this Guideline

To add to `make_bd_paper.js` reference list:

| Ref No. | Citation |
|---|---|
| [23] | JICA IEPMP Appendix A (already flagged from prior session) |
| [24] | World Bank, "Implementation Completion and Results Report: Bangladesh Scaling-up Renewable Energy Project (P161869)," Report No. ICR00402, January 29, 2026. Available: https://documents1.worldbank.org/curated/en/099021126190033544/pdf/BOSIB-415e90ad-7ddd-4bce-a2b2-1d5b58ece616.pdf |
| [25] | SREDA, "Onshore Wind Power Project Development Guideline for Bangladesh, 2026 (Draft)," Sustainable and Renewable Energy Development Authority, Power Division, GoB, July 1, 2026. Available: https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-sreda/2026/6/fb5d9b1b-7318-46ff-9658-cbd590fe66da.pdf |
| [26] | BC Energy Regulator, "Renewable Energy Projects Regulation Introduced (TU 2026-06)," March 13, 2026. Available: https://www.bc-er.ca/news/renewable-energy-projects-regulation-introduced-tu-2026-06/ |

---

## 10. Paper Section Mapping

| Paper Section | Uses This Note |
|---|---|
| II-A (Planning Lineage) | §7 agricultural land scenarios; §8 flood/char layers |
| II-C (Grid Constraint) | §5 grid scoring; 37% VRE cap from WB ICR [24] |
| III (Methodology) | §2 exclusion layers; §3 wind data standard; §4 technical parameters; §6 E&S layers |
| Table I (BD Restriction Taxonomy) | All of §2 — cite [25] as regulatory basis column |
| IV (Results — placeholder) | CUF range 25–35% from [25]; benchmark cost US¢2.3/kWh from [24] |
| V (Discussion) | §6 gaps (CAAB, shadow flicker, P90); §8 BD-specific layers |

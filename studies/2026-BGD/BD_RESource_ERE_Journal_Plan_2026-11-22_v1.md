# Bangladesh RESource: journal research and publication plan

Date: 22 November 2026 | Version: v1 | Target: IOP Environmental Research: Energy

Status: Research-development plan. Proposed experiments and dates below are commitments to organize work, not completed analyses or a guaranteed submission schedule. Scope: onshore wind and utility-scale solar photovoltaic (PV) resource assessment and cost-screened renewable supply curves.

## 1. Purpose and continuity

Build the journal paper around a reproducible comparison of land-constrained, cost-screened renewable resources, and explicitly test the robustness of its conclusions. The scientific contribution is to explain how competing spatial assumptions change resource quantity, location and lower-cost supply. Producing another national potential map or supply curve alone is insufficient differentiation from existing Bangladesh work.

This plan preserves the research questions accepted in **Journal publishing advice** (conversation 6b02fda1-de1c-83e8-8f45-223ce4ef18a1). It also incorporates the accessible **Prepare RESource BGD manuscript** Work conversation (01a203d0-ba60-7153-b2f9-c5fe5eefd264) and the current local manuscript release. Coordination here consists of reading those discussions and their saved outputs; no other chat was restarted, messaged or modified.

The current manuscript and its supporting audit are in `manuscripts/2026-11-22_v1/`. Earlier IEEE PES GM materials and the provisional journal draft are archived; the literature review and SREDA modelling notes are in `background/`. This plan is saved at the project root as requested and does not supersede or alter the manuscript release.

## 2. Agreed research question and four RQs

**Central research question:** How do spatial resource quality, competing land uses and development-cost assumptions shape the technically developable solar and onshore wind supply in Bangladesh?

“Technically developable” is a screening construct conditional on the stated assumptions. It does not establish ownership, permits, grid headroom, project bankability or actual deployment feasibility. Until those assumptions and outputs are reconciled, describe the results as technically eligible resources.

| RQ | Agreed question | Required evidence and manuscript output |
| --- | --- | --- |
| RQ1 | What is the spatial distribution of technically developable utility-scale solar PV and onshore wind potential? | Complete national and divisional resource/eligibility maps; eligible km², GW and annual TWh; technology-specific capacity factors and spatial concentration. |
| RQ2 | How do progressively restrictive land-use criteria alter technical potential and resource geography? | Controlled baseline and constrained masks; absolute and percentage changes; maps of retained and removed resources; overlapping exclusions accounted for. |
| RQ3 | How do land-use constraints change the volume and spatial distribution of lower-cost renewable resources? | Comparable cumulative supply curves on a verified common cost basis; resource retained below common cost thresholds; cost at common resource quantities; location and ranking changes. |
| RQ4 | Which model inputs and assumptions dominate uncertainty in estimated potential and resource rankings? | Multi-year and input sensitivity experiments; effect sizes, ranking stability and spatial overlap; explicit distinction between scenario ranges and probabilistic uncertainty. |

The key hypothesis is that stricter land protections may disproportionately remove lower-cost resources. This is a testable hypothesis, not an assumed finding. Proportional losses or stable rankings are also valid outcomes and should be reported if supported.

## 3. Journal positioning and intended contribution

The selected target is **Environmental Research: Energy**, following the user's decision. Its energy/environment interface supports a paper linking land competition, environmental protection and renewable planning. Lead with the transferable planning insight: which siting assumptions control the supply available in a land-constrained setting, and whether those conclusions survive uncertainty. RESource is the analytical framework rather than the novelty claim.

Working title: **Land-use constraints and cost-screened renewable energy supply in Bangladesh: a spatial assessment of utility-scale solar PV and onshore wind**.

Three linked contributions should be demonstrated: (1) quantify land-constraint versus resource-cost trade-offs; (2) provide reproducible spatial and regional supply curves with harmonized assumptions; and (3) identify the assumptions that change both resource totals and rankings. A comparison explaining differences from MapRE/NREL would strengthen these contributions. Claim only the advance actually demonstrated.

The official journal identifier is **2753-3751**. The earlier chat's `2977-3504` URL should not govern journal selection. Use the [official journal support page](https://publishingsupport.iopscience.iop.org/journals/environmental-research-energy/) and its homepage link. Official guidance was checked on 22 November 2026: original, rigorous work with a substantial contribution is expected; a substantially unchanged conference paper is unsuitable. Review the IEEE draft's actual submission/publication status and disclose any overlap. Recheck article type, current formatting, data policy, charges, waivers and institutional agreements before submission; the earlier chat's fee quotation is not a verified current budget.

Renewable Energy and Energy for Sustainable Development remain possible alternatives if editorial fit later warrants reassessment. They are not simultaneous submission destinations, and this plan does not reopen the agreed target choice.

## 4. Prior literature and comparison design

| Prior work | Established relevance | What this study must demonstrate or check |
| --- | --- | --- |
| Shiraishi, Shirley and Kammen (2019), MapRE Bangladesh, Applied Energy 235, 1457–1467 | Direct prior art for geospatial resource screening, land-use conflict and development costs. | Compare eligibility definitions, land datasets, resource models, capacity densities and infrastructure treatment. Demonstrate a controlled constraint-cost and robustness analysis beyond a refreshed map. |
| Heimiller et al. (2018), South Asia Wind and Solar Supply Curves, NREL/TP-6A20-71679 | Already includes Bangladesh utility-scale wind and solar supply curves. | Harmonize technology, capacity basis, weather, exclusions and money year before quantitative comparison; explain residual differences. |
| Hasan, Kesapabutr and Möller (2024), Energy for Sustainable Development 81, 101511 | High-resolution Bangladesh solar reassessment and agricultural-land relevance. | Separate utility ground PV from rooftop, floating and agrivoltaic deployment. Compare only matching scope. |
| Jacobson et al. (2018), Bangladesh wind assessment, NREL/TP-5000-71077 | Measurement-informed wind resource benchmark. | Obtain usable observations/metadata; match heights and periods, and assess independence from correction datasets. |
| Joshi et al. (2023), Identifying Potential Candidates for Renewable Energy Zones (REZs) in Bangladesh, NREL publication 88268 | Spatial planning benchmark for candidate zones. | Obtain actual zone geometries and screening criteria; quantify overlap and explain disagreement rather than equating agreement with validation. Verify report identifier against title page before final bibliography. |

Create a literature comparison sheet with source/page, study domain, technology, capacity basis, weather period, land classes, density, exclusions, grid treatment, cost equation/year, and reported capacity/energy. Recalculate comparisons where definitions can be aligned. If inputs are unavailable, explain differences qualitatively rather than attributing numerical gaps to a single cause.

The existing local literature-verification record distinguishes abstract/catalogue checks from full-text review. The NREL supply-curve catalogue and journal support page were rechecked for this plan; the MapRE primary repository record was located, but full numerical replication was not performed. Obtain full texts before importing headline literature estimates. The 2026 wind-suitability article suggested in the earlier chat remains a candidate for full bibliographic/method review, not a quantitative benchmark adopted here.

## 5. Starting evidence and immediate blockers

The following are findings of the existing local manuscript audit, read for this plan; the underlying model was not rerun here.

- The configuration covers eight divisions, but capacity fields are available for four solar divisions and three wind divisions. Missing outputs must remain unavailable rather than zero; national estimates require complete, consistent runs.
- Cell/hourly mean capacity factors agree after identifier matching. This establishes internal arithmetic consistency, not independent meteorological accuracy.
- All six available cluster totals differ from cell totals. Dhaka solar increases from about 2.779 to 3.211 GW; Dhaka wind falls from about 4.784 to 0.045 GW. Inspect membership, filtering and capacity assignment before using the clusters as supply quantities. Shared connection attributes alone do not justify deleting records.
- Stored hourly outputs cover leap-year 2024 (8784 hours), whereas configuration cutout dates conflict. Resolve the effective weather period and document it.
- Cost metadata includes an inverted energy/currency label and ambiguous operating-cost units. Verify equations, money year, annual basis, AC/DC capacity convention and connection-cost denominators before calling values USD/MWh or LCOE.
- Wind threshold semantics, effective turbine and hub height, capacity-density rationale, land-class codebooks and implemented exclusions need source-level confirmation. The archived run reports a dirty working tree; a commit alone cannot reproduce it.
- The archive does not yet quantify the RQ2–RQ4 experiments. SREDA notes are proposed modelling guidance, not proof of implemented layers or current legal compliance.

Use the audit as the initial issue register. Close each item with a source, calculation, corrected run or justified limitation. Preserve all original exports.

## 6. Controlled analytical design

Freeze the effective code and uncommitted changes, environment, input checksums, configuration, raster/vector versions, spatial reference systems, temporal coverage and technology assumptions. Build one manifest linking every output to its run. Complete national coverage before calculating national totals; keep both technology outputs separate.

Use a compact scenario design with a common weather, technology and financial basis:

| Case | Definition | Purpose |
| --- | --- | --- |
| S0: technical reference | Common documented technical exclusions; all mandatory protections retained. | Consistent screening reference, not an unconstrained or legally developable upper bound. |
| S1: environmental restriction | S0 plus explicitly identified additional environmental restrictions. | Isolate the incremental environmental effect. |
| S2: land competition | S0 plus explicit agricultural/competing-use restrictions. | Isolate land-competition effects. |
| S3: combined restriction | Union of S1 and S2 restrictions. | Measure combined loss and overlap. |
| S4: sensitivity ensemble | Selected weather, land, technology and cost variants. | Test robustness; S4 is a family of experiments, not a nested exclusion level. |

S1 and S2 are separate branches. Progressive comparisons are S0→S1→S3 and S0→S2→S3. Record each layer's date, resolution, class codes, buffer and rationale. Distinguish legal requirements from exploratory policy assumptions. Mandatory protections cannot be relaxed in a case represented as compliant.

Within the agricultural branch, compare full cropland exclusion with explicitly mapped partial eligibility where defensible. Treat any dual-use/agrivoltaic case as a separately parameterized extension with its own density and performance assumptions; it is not automatically part of conventional utility PV. Flood, seasonal water, river migration and cyclone-related restrictions need traceable data and defensible rules before inclusion.

For each technology, scenario and division, calculate eligible area, capacity, annual energy, weighted capacity factor, excluded fractions and geographic concentration. Compute combined masks before area totals; individual exclusion losses cannot simply be summed. Do not add independent wind and PV potentials into a jointly developable total where land overlaps. A joint allocation experiment is optional and must specify land-sharing rules.

For unit i, define capacity K_i in MW and hourly capacity factor CF_it. Annual energy in TWh is E_i = K_i × sum(CF_it × delta_t) / 1,000,000, where delta_t is hours. Use actual timestamps, not an assumed 8760 hours. Report gross generation unless losses are explicitly represented; do not imply grid-delivered energy.

After verifying screening cost c_i, construct S(C) = sum(E_i for c_i ≤ C), with a companion cumulative capacity curve. Distinguish relative ranking scores, simplified generation LCOE and delivered cost. Document omitted network reinforcement, curtailment, land acquisition and financing factors. Set common cost thresholds after the cost audit, before comparing scenario outcomes; also compare costs at common energy quantities within their shared range.

To test disproportionate loss, compare constrained-to-reference retention below each fixed threshold with retention of total energy. Lower low-cost retention than total retention supports selective loss, conditional on uncertainty. Handle zero denominators explicitly and do not extrapolate curves beyond their available supply.

## 7. Validation plan and acceptance evidence

| Component | Test and output | Completion criterion |
| --- | --- | --- |
| Coverage and provenance | Eight-division/technology coverage matrix; input/run manifest; effective weather and code record. | Every intended output present or explicitly excluded with a defensible revised scope; no missing-as-zero totals. |
| Resource conversion | Independent wind measurements or benchmark model; solar irradiation observations/climatologies; height/period matching. Report bias, RMSE, correlation, seasonal patterns and sample coverage. | Explain residual error and its implications; set tolerances using data quality and use case before evaluating results. Correction data reused as a benchmark are not independent validation. |
| Land eligibility | Stratified checks across divisions, retained/excluded cells and key land classes; contemporary imagery/reference labels; confusion matrix and sampled area disagreement. | Document sample design, label confidence and geographic gaps; resolve material errors before interpretation. |
| Capacity and energy | Area × density reconciliation; hourly IDs; leap-year accounting; cell-to-cluster membership and weighted aggregation. | Within a predeclared numerical tolerance, retained capacity/energy conserved or every change explained by an explicit filter. No unexplained capacity creation. |
| Cost and supply curves | Independently work through representative units; check annualization, units, capacity basis, distances and currency year; check sorting and duplicated allocation. | Reproduce implemented costs, document transfer assumptions and omissions; monotonic cumulative quantities and consistent units. |
| Spatial benchmarks | Known project locations and NREL REZ geometry overlap, with coverage and eligibility definitions stated. | Report included/excluded sites and reasons; agreement is plausibility evidence, not proof of investment feasibility. |
| Literature comparison | Harmonized MapRE/NREL comparison matrix and differences by assumption. | Only compare matching definitions; identify any unresolvable mismatch. |

Validation should proceed alongside the scenario work. If observations cannot be obtained, use independent datasets for triangulation and state the resulting weaker evidence explicitly. Internal arithmetic alone cannot support a claim of external validation.

## 8. Uncertainty and robustness plan

Start with interpretable one-factor sensitivities, then test a small set of interactions among influential inputs. Prioritize meteorological year and wind correction; land-cover dataset, resampling, buffers and parcel contiguity; capacity density; turbine/hub height and PV configuration/losses; discount rate, CAPEX/FOM and connection costs. Use literature- and metadata-supported ranges, with their rationale recorded before interpreting outputs.

Use multiple weather years if feasible and report interannual spread. If only 2024 is available, limit claims to that year's conditions and keep long-term resource uncertainty unresolved. A resolution experiment must distinguish weather-grid resolution from land-mask and parcel resolution.

For every variant report changes in km², GW, annual TWh, supply below common thresholds, and cost at common supply quantities. Assess rank correlation over common spatial units and overlap of the lowest-cost set at a fixed cumulative energy or capacity volume. State the set definition and denominator; variable cluster labels cannot be compared directly without spatial matching.

Report scenario envelopes rather than confidence intervals unless a justified probabilistic design is implemented. One-factor tests identify sensitivity over chosen ranges; they do not establish universal variance dominance. If interactions materially change the conclusion, expand the design or qualify RQ4. Test whether disproportionate low-cost losses persist across plausible input combinations.

## 9. Manuscript development and milestones

Dates are proposed planning windows starting from this dated plan. The research lead assigns modelling, GIS, validation and writing responsibilities; named owners and data access remain to be confirmed. Advance according to evidence gates rather than dates alone.

| Milestone | Proposed window | Deliverable and decision gate |
| --- | --- | --- |
| M0: scope and evidence freeze | 23–27 Nov 2026 | Research lead/modeller: frozen provenance, issue register, literature matrix, agreed scenario definitions and validation tolerances. |
| M1: baseline repair | 30 Nov–11 Dec 2026 | Modeller: complete consistent coverage, resolved aggregation, effective weather/technology record and independently reproduced cost examples. Gate: national baseline and cost basis defensible. |
| M2: land experiments | 14–23 Dec 2026 | Modeller/GIS reviewer: S0–S3 masks, overlap accounting, regional totals and paired curves; traceable RQ1–RQ3 tables. |
| M3: validation and uncertainty | 4–15 Jan 2027 | Validation lead/modeller: external resource and land checks, multi-year/input sensitivities, ranking stability, harmonized literature comparisons. Gate: limitations and uncertainty adequate for each claim. |
| M4: integrated manuscript v2 | 18–22 Jan 2027 | Writing lead: complete evidence-based draft, final-result figures, supplementary methods, references and data/code package. Any M1–M3 delay shifts this date. |
| M5: independent/co-author review | 25 Jan–5 Feb 2027 | Co-authors: numerical/source review, novelty challenge against MapRE/NREL, reproducibility check and prior-publication assessment; response-to-review log. |
| M6: submission-readiness decision | 8–12 Feb 2027 | Research lead/co-authors: final manuscript version, declarations, cover letter and current journal-policy/fee checks. Submit only after explicit author approval and all essential gates pass. |

Manuscript structure: Introduction (gap, literature and RQs); Data and methods (workflow, inputs and definitions); Scenario design and validation; Results organized by RQ1–RQ4; Discussion (comparison, environmental/planning implications, uncertainty and limits); Conclusions restricted to supported findings.

Planned main figures: resource/eligibility maps; nested constraint losses with overlap; matched national and regional supply curves; geography of lower-cost resources retained/lost; validation comparisons; uncertainty and ranking stability. Supporting tables should retain precise data and source/run identifiers. Use annual TWh for energy; round narrative values to whole TWh with approximately signs where useful, retaining exact underlying values for reproducibility.

The current development manuscript remains v1. Later manuscript revisions and this plan have independent version sequences. Increment to v2, v3 and so on with the actual revision date, preserving earlier files. No national headline, scenario-effect claim or USD/MWh curve should be promoted from the present diagnostics until its gate passes.

## 10. Submission package and final checklist

Prepare the editable manuscript, figures and captions, supplementary methods, scenario input register, machine-readable result tables, code/environment archive and data-availability statement with licensing/access limitations. Add author contributions, affiliations, funding, conflicts and any required AI-use disclosure under the policy current at submission. Confirm all authors approve the content and target.

The cover letter should identify the land-constraint/cost finding, its robustness and its advance over MapRE/NREL. Avoid first-ever claims, policy-compliance assertions without official sources, project feasibility claims, and unsupported causal explanations. Recheck all references against primary documents and all headline numbers against final tables. Complete a reproducibility run and a journal-format review before submission. If essential national outputs, cost definitions or independent checks remain unresolved, continue development rather than represent the draft as submission-ready.

## 11. Sources and project records

External sources, accessed or cross-checked 22 November 2026 unless otherwise noted:

1. [IOP Environmental Research: Energy — official support and author guidance](https://publishingsupport.iopscience.iop.org/journals/environmental-research-energy/). Current scope and substantial-contribution/prior-publication expectations checked for this plan.
2. [IOP launch editorial](https://doi.org/10.1088/2753-3751/ad3967). Journal identity and interdisciplinary positioning; historical fee statements do not establish current charges.
3. [Shiraishi et al. (2019), MapRE Bangladesh](https://doi.org/10.1016/j.apenergy.2018.10.123); [primary repository copy](https://escholarship.org/content/qt153814hh/qt153814hh.pdf?t=qay3vo). Prior-art relevance supported by the earlier local verification and retrieved repository metadata; numerical results not replicated here.
4. [Heimiller et al. (2018), South Asia Wind and Solar Supply Curves](https://research-hub.nlr.gov/en/publications/south-asia-wind-and-solar-supply-curves/), DOI [10.2172/1479639](https://doi.org/10.2172/1479639). Official catalogue confirms Bangladesh coverage.
5. [Hasan et al. (2024)](https://doi.org/10.1016/j.esd.2024.101511). Qualitative relevance carried from the project's literature-verification record; full comparison remains planned.
6. [Jacobson et al. (2018), Bangladesh wind assessment](https://doi.org/10.2172/1476253). Planned resource-validation reference; reconcile full authors against title page.
7. [Joshi et al. (2023), Bangladesh REZ candidates](https://www.nrel.gov/docs/fy24osti/88268.pdf). Planned spatial benchmark; geometries and overlap not evaluated here.
8. [NREL ATB 2024 utility-scale PV](https://atb.nrel.gov/electricity/2024/utility-scale_pv). Capacity-basis and cost-assumption audit reference, not proof of Bangladesh project costs.

Project evidence read for this plan:

- `manuscripts/2026-11-22_v1/BD_RESource_ERE_2026-11-22_v1.md`.
- `manuscripts/2026-11-22_v1/BD_RESource_ERE_2026-11-22_v1_Review_Notes.md`.
- `manuscripts/2026-11-22_v1/BD_RESource_ERE_2026-11-22_v1_Literature_Verification.md`.
- `README.md`, plus the two accessible conversations identified in section 1.

Version record: 2026-11-22_v1 — initial consolidated plan preserving the accepted questions, incorporating current audit blockers, and proposing gated development milestones. Existing project files preserved.

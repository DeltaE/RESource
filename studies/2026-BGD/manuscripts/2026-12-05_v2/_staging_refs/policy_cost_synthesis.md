# Policy and cost reality: evidence staging (checked 2026-12-05)

Keys refer to `policy_cost_bib.bib`. Tags follow the reference-verification skill. News items are [V] as records but are secondary reports of government data. Cite them as reports, not as the primary instrument.

## Numbers

| Quantity | Value | Unit | Year | Source | Tag |
|---|---|---|---|---|---|
| RE Policy 2025 target | 20% of demand from RE by 2030 | share | 2025 | pc_dailystar2025repolicy | [V] (news) |
| RE Policy 2025 target | 30% by 2040 | share | 2025 | Chambers guide / CPD (search snippets only) | [?] |
| RE capacity at policy launch | ~1,563 MW (~8% of demand) | MW | 2025 | pc_dailystar2025repolicy | [V] (news) |
| NDC 3.0 RE target | 25% of power mix from RE by 2035 | share | 2025 | pc_gob2025ndc3 | [V] |
| NDC 3.0 GHG cut vs BAU 2035 | 6.39% uncond. / 13.92% cond. | % | 2025 | pc_gob2025ndc3 | [V] |
| Open-tender solar, average bid | 8.27 | US¢/kWh | 2025 | pc_hossen2025solartariff | [V] (news) |
| Open-tender range | 7.49 to 9.29 | US¢/kWh | 2025 | pc_hossen2025solartariff | [V] (news) |
| Earlier negotiated solar (N. Bengal / Chattogram) | 10.42 / 12.10 | US¢/kWh | pre-2025 | pc_hossen2025solartariff | [V] (news) |
| Average existing solar generation cost | 13.29 | US¢/kWh | 2025 | pc_hossen2025solartariff | [V] (news) |
| Unsolicited solar deals cancelled | 34 plants, 2,344 | MW | 2025 | pc_hossen2025solartariff | [V] (news) |
| Mongla 55 MW wind PPA (20 yr) | 13.20 | US¢/kWh | 2022 | pc_unb2022mongla | [V] (news) |
| Net-metering export tariff | BDT 10.50 (~0.086 USD) | per kWh | 2026 | pc_islam2026netmetering | [V] (news) |
| WACC, small solar case study | 9.65 (equity 13.84%, debt 6.30% after tax) | % | 2026 | pc_moazzem2026feasibility, Table 8 | [V] |
| LCOE vs contract tariff, same case | 9.85 vs 14.74 | BDT/kWh | 2026 | pc_moazzem2026feasibility, Table 9 | [V] |
| Concessional loan rates | IDCOL 6%; green refinance up to 5% | %/yr | 2025 | pc_alam2025catalysing | [V] |
| BDT depreciation vs USD | 27% (31 May 2022 to 2 Jan 2025) | % | 2025 | pc_alam2025catalysing | [V] |
| BPDB subsidy FY2023-24 | Tk 382.9 bn (US$3.14 bn) | BDT/USD | 2025 | pc_alam2025catalysing | [V] |
| Reserve margin FY2024-25 | 61.3% (58.6% derated) | % | 2026 | pc_alam2026fostering | [V] |
| Capacity payments, private coal / HFO | BDT 5.9 (0.048 USD) / 9.5 (0.077 USD) | per kWh | 2026 | pc_alam2026fostering | [V] |

## Known

- The official targets are 20% RE by 2030 (RE Policy 2025, as reported) and 25% of the power mix by 2035 (NDC 3.0, primary text) [@pc_dailystar2025repolicy; @pc_gob2025ndc3].
- Utility solar tariffs are far above global benchmark LCOEs. Negotiated deals sat at about 10 to 12 US¢/kWh. The 2025 open tenders cut bids to about 7.5 to 9.3 US¢/kWh (average 8.27) [@pc_hossen2025solartariff]. The only commercial wind PPA with a reported tariff (Mongla) is 13.2 US¢/kWh [@pc_unb2022mongla].
- Financing is expensive. One case study uses a WACC of 9.65% with equity at 13.84% [@pc_moazzem2026feasibility]. The taka fell 27% against the dollar from 2022 to 2025, and lenders cite currency risk and costly swaps [@pc_alam2025catalysing].
- BPDB depends on subsidy (Tk 382.9 bn in FY2023-24) and pays large capacity charges under a 61% reserve margin. Offtaker payment risk therefore adds to the cost of capital [@pc_alam2025catalysing; @pc_alam2026fostering].

## Debated

- The averages for the 2025 tender round differ: 8.27 US¢/kWh (TBS) against 7.80 US¢ for 918 MW signed (Ittefaq, not fetched). The two figures may describe different subsets of the round.
- Whether the 2030 target is reachable. CPD and IEEFA question it, and IEEFA estimates financing needs of up to US$980 million a year to 2030 (search snippet, not read in full).
- Whether the IEPMP 2023 still governs planning. A 2026 draft Energy and Power Sector Master Plan has been reported (CPD presentation, not read).

## Missing (not verified)

- The primary RE Policy 2025 gazette/PDF, and the 30%-by-2040 target in its text.
- The status of the Mujib Climate Prosperity Plan after 2024. NDC 3.0 refers to a "Bangladesh Climate Prosperity Plan (BCPP, 2022-2041)", which suggests a renaming, but this was not confirmed.
- Net-metering: the 2018 guideline is mentioned in the news; the primary 2025 guideline was not read.
- The 2024-25 rooftop solar programme, BERC tariff orders, and a tariff for the Cox's Bazar 60 MW wind plant.
- Land cost per acre and a primary source on land scarcity. Utility-scale grid-connection cost for Bangladesh.
- An IRENA, IMF or CPI country-level cost-of-capital figure for Bangladesh. No primary record was found.
- NREL ATB 2024 is not in the study bib. Add it from the ATB site with the exact cost year and scenario used in the run.

## ATB vs Bangladesh: why the modelled LCOE is a lower bound

ATB 2024 capex and fixed O&M reflect US markets. ATB's financing assumptions also reflect US conditions; confirm the exact discount rate in the run config, because it is not verified here. Bangladesh adds four costs. Cost of capital is higher (WACC about 9.7% in one case and equity near 14%) [@pc_moazzem2026feasibility]. Currency and offtaker risk pass through to USD-indexed tariffs [@pc_alam2025catalysing]. Land on a densely populated floodplain is costly; this needs a source. Grid connection costs are not in a cell-level LCOE. The best competitive tariffs (7.5 to 9.3 US¢/kWh) are therefore a closer real-world anchor than the modelled LCOE. The gap should be stated as an argument from these sources, not as a measured quantity.

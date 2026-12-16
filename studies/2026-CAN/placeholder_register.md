# Placeholder register: 2026-CAN

| ID | Item | Value used | Status |
|---|---|---|---|
| P1 | CFP24 project coordinates (10 projects) | author estimates in BC_CFP24.csv | [SOURCE NEEDED] |
| P2 | CFP24 per-project annual GWh | carried as `annual_energy_GWh_unverified`, not used | [SOURCE NEEDED] |
| P3 | CFP24 in-service dates and points of interconnection | carried as `*_unverified`, not used | [SOURCE NEEDED] |
| P4 | Firm-energy percentile (P90 annual CF) | industry convention | [SOURCE NEEDED] for this use |
| P5 | Confidence class cut-offs (cf_cv, rank stability, n_years) | to be set | [SOURCE NEEDED] |
| P6 | How committed MW are removed from candidate cells | not applied | deferred by user (2026-12-15) |
| P7 | Hydro weather year in PyPSA_BC (2021) vs profiles (2025) | mismatch | user to check in PyPSA_BC |
| P8 | Grid connection cost (2.6 /km, 0.56 per connection) | MISO MTEP26 workbook (2026 USD, M$/mile); values look per mile but are used per km; no exact row | [SOURCE NEEDED], analyst revising |
| P9 | Currency and dollar year of `capex` / `capital_cost_annualised` | `economic_parameters.cost_currency/cost_dollar_year` unset → null in metadata | [SOURCE NEEDED] |

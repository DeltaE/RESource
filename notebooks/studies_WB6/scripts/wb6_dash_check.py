"""Check that the RESource dash reproduces the note's numbers, without a browser.

Runs RESource.dash.store_summary.summarize_store (the same function the dash runs
under Pyodide) on each regional store and compares its output with the note's
CSV/JSON. Writes a Checks CSV (one row per number, PASS/FAIL).

Usage: uv run python notebooks/studies_WB6/scripts/wb6_dash_check.py NOTE_OUTPUT_DIR CHECKS_CSV
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from wb6_capacity_note import COUNTRIES, store_path  # noqa: E402

from RESource.dash.store_summary import summarize_store  # noqa: E402


def main(note_dir: Path, checks_csv: Path) -> int:
    meta = json.load(open(note_dir / "method_and_steps.json"))
    table = pd.read_csv(note_dir / f"WB6_{meta['year']}_capacity_clusters.csv")
    rows = []

    def check(code, what, dash_value, note_value, tol=1e-4):
        if tol == 1e-4 and ("LCOE" in what or "CF" in what):
            tol = 5e-4  # the dash rounds LCOE and CF to 4 significant figures
        ok = abs(float(dash_value) - float(note_value)) <= tol * max(1.0, abs(float(note_value)))
        rows.append(
            {
                "country": code,
                "quantity": what,
                "dash": dash_value,
                "note": note_value,
                "result": "PASS" if ok else "FAIL",
            }
        )

    for code in COUNTRIES:
        p = store_path(code, meta["year"])
        j = json.loads(summarize_store(str(p), p.name))
        if j.get("problems"):
            rows.append(
                {
                    "country": code,
                    "quantity": "store problems",
                    "dash": str(j["problems"]),
                    "note": "",
                    "result": "FAIL",
                }
            )
        st = meta["steps"][code]
        for tech in ("solar", "wind"):
            s = j["story"][tech]
            check(
                code,
                f"{tech} technical capacity MW (Table 8)",
                s["capacity_mw"],
                st["technical_MW"][f"potential_capacity_{tech}"],
            )
            t = table[(table.code == code) & (table.technology == tech)].sort_values("cluster")
            check(code, f"{tech} clusters (Table 2 rows)", s["clusters"], len(t), 0)
            check(
                code,
                f"{tech} cluster capacity MW (Table 1)",
                s["cluster_capacity_mw"],
                t.capacity_MW.sum(),
            )
            check(
                code,
                f"{tech} cluster LCOE min (Table 2)",
                s["cluster_lcoe_min"],
                t.lcoe_USD_per_MWh.min(),
            )
            check(
                code,
                f"{tech} cluster LCOE max (Table 2)",
                s["cluster_lcoe_max"],
                t.lcoe_USD_per_MWh.max(),
            )
            cl = j["clusters"][tech]["cols"]
            for i, r in enumerate(t.itertuples()):
                check(code, f"{r.id} capacity MW", cl["potential_capacity"][i], r.capacity_MW)
                check(code, f"{r.id} LCOE", cl["lcoe"][i], r.lcoe_USD_per_MWh)
            prof = j["profiles"][tech]
            check(code, f"{tech} profile hours (Table 3)", prof["fleet"]["hours"], 8760, 0)
            check(
                code,
                f"{tech} fleet CF mean (capacity-weighted)",
                prof["fleet"]["mean"],
                (t.CF_mean * t.capacity_MW).sum() / t.capacity_MW.sum(),
            )
            check(
                code,
                f"{tech} profile start",
                0 if prof["fleet"]["start"].startswith(f"{meta['year']}-01-01 09:00") else 1,
                0,
                0,
            )
    df = pd.DataFrame(rows)
    df.to_csv(checks_csv, index=False)
    n_fail = int((df.result == "FAIL").sum())
    print(df.groupby("result").size().to_dict(), "->", checks_csv)
    if n_fail:
        print(df[df.result == "FAIL"].to_string(index=False))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

# Bangladesh renewable resource assessment

Current journal draft for *Energy 360*: [Markdown manuscript](manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2.md). The .docx and .pdf are built locally and are not tracked; the PDF with `scripts/build_v2_pdf.sh`.

Citations are numbered (Elsevier Vancouver) and rendered from the .bib into the Markdown. After adding or changing a `[@key]` citation, re-run:

```bash
uv run python studies/2026-WB6/scripts/render_citations.py \
  studies/2026-BGD/manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2.md \
  studies/2026-BGD/manuscripts/2026-12-05_v2/BD_RESource_E360_2026-12-05_v2_References.bib
```

| Location | Contents |
| --- | --- |
| [2026-12-05_v2](manuscripts/2026-12-05_v2/) | Current manuscript (Energy 360): Markdown source, .docx, figures, tables, references, input manifest, checks, checksums, Zenodo manifest and one-page summary. Runs: `baseline_{2024,2020,2015}_20261205`. |
| [Environmental Research: Energy archive / 2026-11-22_v1](archive/Environmental_Research_Energy/2026-11-22_v1/) | v1 (ERE), superseded by v2 on 2026-12-05; moved intact. |
| [Background](background/) | July literature review and SREDA modelling notes. |
| [Study outputs](RESource_BGD_study/) | Extracted model results. The original RESource_BGD_study.zip is alongside this index. |
| [IEEE PES GM archive](archive/IEEE_PES_GM/) | Conference outline, manuscript and temporary draft copy. |
| [Environmental Research: Energy archive](archive/Environmental_Research_Energy/) | Provisional journal draft superseded by v1. |

For the next revision, give the new manuscript and supporting files their own dated version folder under manuscripts, update the current link here, and move the superseded version folder intact into the journal archive.

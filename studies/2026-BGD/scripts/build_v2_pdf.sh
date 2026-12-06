#!/usr/bin/env bash
# Build the typeset manuscript PDF from the v2 Markdown (pandoc + XeLaTeX, Lato font).
# Figures are inline in the .md (PNG); swapped to vector PDF here and fixes anchors for LaTeX. Run from repo root.
set -euo pipefail
V=studies/2026-BGD/manuscripts/2026-12-05_v2; S=BD_RESource_E360_2026-12-05_v2
T=$(mktemp -d); cd "$V"
python3 - "$S" "$T/pdf.md" <<'PY'
import re,sys,glob
S,out=sys.argv[1:]; t=open(S+'.md').read()
t=re.sub(r'(\]\()(BD_RESource_E360_2026-12-05_v2_Figure\d_\w+)\.png\)',r'\1\2.pdf)',t)  # vector figures in PDF
ids=set(re.findall(r'\{#([\w-]+)[\s}]',t))
t=re.sub(r'<a id="([\w-]+)"></a>',lambda m:'' if m.group(1) in ids else '[]{#'+m.group(1)+'}',t)
t=re.sub(r'\n# References',r'\n\\clearpage\n\n# References',t,count=1)
open(out,'w').write(t)
PY
pandoc "$T/pdf.md" --citeproc --bibliography ${S}_References.bib --pdf-engine=xelatex \
  -V geometry:margin=2cm -V mainfont="Lato" -V fontsize=10pt -V colorlinks=true \
  -V linkcolor=NavyBlue -V urlcolor=NavyBlue -V citecolor=NavyBlue \
  -H ../../scripts/v2_pdf_header.tex --resource-path=. -o ${S}.pdf

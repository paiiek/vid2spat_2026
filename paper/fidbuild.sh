#!/bin/bash
# Faithful page count against the REAL template font.
#
# spconf.sty sets \rmdefault{ptm}. Under the conda tectonic (XeTeX, TU encoding) TU/ptm is
# undefined and silently falls back to Latin Modern, which is wider and inflates the count.
# Adding [T1]{fontenc} makes T1/ptm resolve to URW Nimbus Roman -- the exact Type 1 face a
# real pdflatex ICASSP build embeds (verify with pdffonts: NimbusRomNo9L-*). This supersedes
# the earlier TeX Gyre Termes substitute, which measured ~4 body lines short (2026-08-20).
set -e
cd "$(dirname "$0")"
python3 - <<'PY'
src=open('main.tex').read()
i=src.index(r'\begin{document}')
open('main_fid.tex','w').write(src[:i]+"\\usepackage[T1]{fontenc}\n"+src[i:])
PY
rm -f main_fid.bbl
mkdir -p /tmp/tecout
<ROOT>/miniforge3/envs/texc/bin/tectonic -X compile main_fid.tex --outdir /tmp/tecout 2>&1 | grep -Ei "^error|undefined|Font shape" | head -20
<ROOT>/miniforge3/envs/texfull/bin/pdfinfo /tmp/tecout/main_fid.pdf | grep -i Pages
<ROOT>/miniforge3/envs/texfull/bin/pdffonts /tmp/tecout/main_fid.pdf | grep -q NimbusRom \
  || echo "WARNING: ptm did not resolve -- page count is NOT faithful"
<ROOT>/miniforge3/envs/texfull/bin/pdftotext /tmp/tecout/main_fid.pdf - | python3 -c "
import sys
pp=sys.stdin.read().split('\f')
for i,p in enumerate(pp,1):
    w=len(p.split())
    if not w: continue
    ref='  <-- REFERENCES START' if 'REFERENCES' in p else ''
    print(f'p{i}: {w}w  {p.strip()[:60]!r}{ref}')"
rm -f main_fid.tex main_fid.bbl

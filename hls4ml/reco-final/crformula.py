"""The Cramer-Rao limit formula for 'reco final - fall26.pptx', typeset (pdflatex standalone, as make_plots.py latex_png) -> plots/f_crlb.png.
Run (needs pdflatex + pymupdf):  python crformula.py
"""
import subprocess
import tempfile
from pathlib import Path

import fitz  # pymupdf

PLOTS = Path(__file__).resolve().parent / "plots"
TEX = (r"\sigma(\hat\theta_k)\;\ge\;\sqrt{\Bigl[\bigl(J^{\mathsf T}\,V^{-1}J\bigr)^{-1}\Bigr]_{kk}},\qquad "
       r"J_{ik}=\frac{\partial\,(\text{hit } i)}{\partial\,\theta_k},\qquad V=V_{\text{hits}}+V_{\text{scattering}}")
doc = (r"\documentclass[border=2pt]{standalone}\usepackage{amsmath,amssymb}\begin{document}"
       rf"\fontsize{{20}}{{24}}\selectfont ${TEX}$\end{{document}}")
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "f.tex").write_text(doc)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=d, check=True, capture_output=True)
    fitz.open(Path(d) / "f.pdf")[0].get_pixmap(dpi=600, alpha=True).save(PLOTS / "f_crlb.png")
print("wrote", PLOTS / "f_crlb.png")

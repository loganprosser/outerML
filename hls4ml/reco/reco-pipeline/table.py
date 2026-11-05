"""Table of summary.tex: 1σ resolution per input on the same prompt ttbar PU200 tracks (|dxy| < 1 mm, fitted by every input), all / barrel
(true |eta| < 0.9) / pT bins. Inputs fit different track sets, so numbers_<sample>.json compares them on different tracks; this does not.
Writes out/table_ttbar_pu200.tex (LaTeX rows).

Run on lnx4555 from claude_autorun/outerML/hls4ml/reco/reco-pipeline:  PYTHONPATH=../../../small-NN ../../../../venv/bin/python table.py
"""
import numpy as np
import config as CFG
import evaluate as EV

T, F = np.load(CFG.OUT / "tracks_ttbar_pu200.npz"), np.load(CFG.OUT / "fits_ttbar_pu200.npz")
tr, PT = T["truth"], T["pt"]
ROWS = (("lower_ff", "FastFit, lower clusters"), ("lower_rob", "robust, lower clusters"), ("both_rob", "robust, both sensors"),
        ("stubs_rob", "robust, own stubs"), ("road_rob", "robust, road stubs"))
m = np.abs(tr[:, 3]) < 0.1
for k, _ in ROWS:
    m &= np.isfinite(F[k]).all(1)
pt, aeta = PT[m], np.abs(tr[m, 1])
cols = [np.ones(m.sum(), bool), aeta < 0.9] + [(pt >= a) & (pt < b) for a, b in ((2, 3), (3, 5), (5, 10), (10, 30), (30, np.inf))]
lines = [f"% {m.sum()} tracks; per column {[int(c.sum()) for c in cols]}"]
PARAMS = (("d0", r"$d_0$ [$\mu$m]", 1, "{:.0f}"), ("z0", r"$z_0$ [mm]", 1e-3, "{:.2f}"), ("phi", r"$\phi$ [mrad]", 1, "{:.2f}"),
          ("pt", r"$p_T$ [\%]", 1, "{:.2f}"), ("eta", r"$\eta$ [$10^{-4}$]", 1, "{:.1f}"))
for t, label, k_, fmt in PARAMS:
    for i, (key, name) in enumerate(ROWS):
        e = EV.errors(F[key][m], tr[m])[t]
        vals = " & ".join(fmt.format(EV.s68(e[c]) * k_) for c in cols)
        lines.append(f"{label if i == 0 else '':24s} & {name:24s} & {vals}\\\\")
    lines.append(r"\addlinespace[2pt]")
(CFG.OUT / "table_ttbar_pu200.tex").write_text("\n".join(lines[:-1]) + "\n")
print("\n".join(lines))

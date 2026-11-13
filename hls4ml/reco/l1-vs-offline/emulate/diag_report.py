"""Table of the diagnostic fits (barrel / all / >=135 GeV), same recipe as report.py; (ii), (iv), (i) from existing files."""
import json
import numpy as np
import evaluate as EV
import report as R
from pathlib import Path
HERE = Path(__file__).resolve().parent
d = dict(np.load(EV.FC / "data_reco" / "test_disp.npz")); tr = dict(np.load(EV.FC / "data_reco" / "train_disp.npz")); n_tr = len(tr["d0"])
reg = EV.regions(d["eta"], d["pt"])
bt, btr = EV.load("test_disp"), EV.load("train")
def pick(f, rows=None):
    i = [f["V"].index(v) for v in ("R2 chosen", "FPGA chosen")]
    g = dict(out=f["out"][:, i], V=["R2 chosen", "FPGA chosen"], rows=f["rows"])
    if rows is not None:
        m = np.isin(f["rows"], rows); g = dict(out=g["out"][m], V=g["V"], rows=g["rows"][m])
    return g
def score(f, ftr):
    E = EV.mu_errors(f, d); t_ = {k: v[ftr["rows"]] for k, v in tr.items()}; Et = EV.mu_errors(ftr, t_)
    v, vt = 0, 0; E["R2 chosen + LUT"] = {}
    for t in EV.TARGETS:
        m = EV.lut(Et["R2 chosen"][t], ftr["out"][:, vt, :5], f["out"][:, v, :5]); E["R2 chosen + LUT"][t] = EV.corrected(E["R2 chosen"][t], m, t)
    return {t: {g: EV.s68(E[R.BEST[t]][t][reg[g]]) * R.SCALE[t] for g in R.GROUPS} for t in EV.TARGETS}
out = {"(i) real both, 1-in-8 LUT": score(pick(bt), pick(btr, btr["rows"][::8]))}
for nm, f_, g_ in (("(ii) pseudo", "fits_%s_half.npz", "fits_%s_half.npz"), ("(iv) lower only", "fits_%s_low.npz", "fits_%s_low.npz")):
    out[nm] = score(R.load(HERE / (f_ % "test_disp")), R.load(HERE / (g_ % "train_disp")))
for k, nm in (("a", "(a) real upper, smallest-|bend| choice"), ("b", "(b) pseudo, zero quantisation")):
    out[nm] = score(R.load(HERE / f"diag_fits_test_disp_{k}.npz"), R.load(HERE / f"diag_fits_train_disp_{k}.npz"))
print(f"{'':40s}{'grp':>11s}" + "".join(f"{t:>10s}" for t in EV.TARGETS))
for nm, r in out.items():
    for g in R.GROUPS:
        print(f"{nm:40s}{g:>11s}" + "".join(f"{r[t][g]:10.4g}" for t in EV.TARGETS))
(HERE / "diag_report.json").write_text(json.dumps(out, indent=1))

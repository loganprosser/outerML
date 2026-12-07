"""box evaluation on the common muons of the manual-gigafitter harness (evaluate_stubs.py, imported, unchanged).
Rows added (beam mode from coll 0, free mode (d0) from coll 1 of out/box_test_fin.npz): 'holistic Gaussian (our rerun)', 'box eps0.1', 'box eps0' each without and with a LUT fitted on the TRAINING
samples (out/box_trainb_fin_n40000.npz beam, out/box_trainf_fin_n40000.npz free; ES.my_lut).  usage: eval_box.py [B=400] -> results_box.json, tables_box.md"""
import json
import sys
from pathlib import Path

import numpy as np

import evaluate_stubs as ES

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
HR = ES.HR
PAR = HR.K.PAR
ROWS = [("holistic Gaussian (rerun)", 0), ("box eps0.1", 1), ("box eps0", 2)]
REFS = (ES.IMPL, "kf-holistic final + test-fitted LUT", ES.G_ROWS[2], ES.OFF)


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    te = np.load(OUT / "box_test_fin.npz")
    res = dict(B=nb)
    for mode, c, trn in (("beam", 0, "trainb"), ("free", 1, "trainf")):
        tr = np.load(OUT / f"box_{trn}_fin_n40000.npz")
        rtr = tr["res1" if c else "res0"]
        P_te = te[f"res{c}"]

        def add(E, idx, pars, D):
            ih = ES.lookup(D, te["pt"], te["eta"], te["phi"], te["evt"])[0]
            for nm, k in ROWS:
                P = np.stack([ES.take(P_te[:, k, j], ih) for j in range(5)], 1)
                e = HR.errs(D, P)
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in e.items()}
                ok = np.isfinite(rtr[:, k]).all(1)
                Dtr = {q: tr[q][ok] for q in ("pt", "eta", "phi", "d0h", "z0h")}
                E[nm + " + LUT"] = ES.my_lut(Dtr, rtr[ok, k], D, P, pars)

        ctx = ES.prepare("g17", mode, extra=add)
        sig = ES.sigma_tables(ctx)
        names = [n for n in ctx["E"] if n.startswith(("box", "holistic Gaussian"))]
        w = ES.wtl(ctx, names, nb, refs=REFS + tuple(n for n in names if n.endswith("+ LUT") and n.startswith("holistic")))
        res[mode] = dict(notes=ctx["notes"], sigma=sig, wtl=w, wtl_param=ES.per_param(w, ctx["pars"]))
        print(mode, ctx["notes"], flush=True)
        for k, v in w.items():
            print("  ", k, v["count"], flush=True)
    (HERE / "results_box.json").write_text(json.dumps(res, default=float))
    ES.ORDER[:] = ES.ORDER + [n for r in ROWS for n in (r[0], r[0] + " + LUT")]
    (HERE / "tables_box.md").write_text(ES.summary_md(res) + "\n" + ES.md_tables(res, "g17"))


if __name__ == "__main__":
    main()

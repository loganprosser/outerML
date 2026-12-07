"""boxfast evaluation on the common muons of the manual-gigafitter harness (evaluate_stubs.py, imported unchanged), as box/eval_box.py.
usage: eval_bf.py TEST [B=400]   TEST = g17 | pu  -> results_boxfast_{TEST}.json, tables_boxfast_{TEST}.md
Rows: holistic Gaussian (rerun, row 0), every boxfast row (variant x iteration) of out/bf_{test}_fin.npz, the box sampler (box/out/box_*_fin*.npz, eps 0.1), each without and with a LUT fitted on the TRAINING
samples (non-holdout, out/bf_trainb_fin_n40000.npz beam, out/bf_trainf_fin_n40000.npz free; the box sampler uses its own training file, same muons)."""
import json
import sys
from pathlib import Path

import numpy as np

import evaluate_stubs as ES

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
BOX = HERE.parent / "box" / "out"
HR = ES.HR
PRIMARY = "bf ep/tab/both/lut0.25 it1"  # fixed from the training holdout before the test run (report.md)


def label(s, k):
    return f"bf {s['mode']}/{s['cav']}/{s['sel']}" + (f"/lut{s['lut'][0]}" if s.get("lut") else "") + f" it{k}"


def main():
    test = sys.argv[1]
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    te = np.load(OUT / f"bf_{'test' if test == 'g17' else 'pu'}_fin.npz")
    specs = [json.loads(s) for s in te["specs"]]
    ROWS = [("holistic Gaussian (rerun)", 0)]
    i = 1
    for s in specs:
        for k in range(1, s["nit"] + 1):
            ROWS.append((label(s, k), i))
            i += 1
    bx = np.load(BOX / "box_test_fin.npz") if test == "g17" else None
    res = dict(B=nb, primary=PRIMARY, rows=[r[0] for r in ROWS])
    for mode, c, trn in (("beam", 0, "trainb"), ("free", 1, "trainf")):
        tr = np.load(OUT / f"bf_{trn}_fin_n40000.npz")
        rtr = tr["res1" if c else "res0"]
        P_te = te[f"res{c}"]
        if bx is not None:
            assert np.array_equal(bx["evt"], te["evt"])
            btr = np.load(BOX / f"box_{trn}_fin_n40000.npz")
            assert np.array_equal(btr["evt"], tr["evt"]) and len(btr["evt"]) == len(tr["evt"])

        def add(E, idx, pars, D):
            ih = ES.lookup(D, te["pt"], te["eta"], te["phi"], te["evt"])[0]
            jobs = [(nm, P_te[:, k], rtr[:, k], tr) for nm, k in ROWS]
            if bx is not None:
                jobs.append(("box sampler eps0.1", bx[f"res{c}"][:, 1], btr["res1" if c else "res0"][:, 1], btr))
            for nm, Pk, Rk, trf in jobs:
                P = np.stack([ES.take(Pk[:, j], ih) for j in range(5)], 1)
                e = HR.errs(D, P)
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in e.items()}
                ok = np.isfinite(Rk).all(1)
                Dtr = {q: trf[q][ok] for q in ("pt", "eta", "phi", "d0h", "z0h")}
                E[nm + " + LUT"] = ES.my_lut(Dtr, Rk[ok], D, P, pars)

        ctx = ES.prepare(test, mode, extra=add)
        sig = ES.sigma_tables(ctx)
        names = [n for n in ctx["E"] if n.startswith(("bf ", "box sampler", "holistic Gaussian"))]
        sel = [n for n in names if n.endswith("+ LUT") and (n.startswith("bf ") and (n[:-6].endswith("it1") or n[:-6] == PRIMARY[:-1] + "2" or n[:-6] == PRIMARY[:-1] + "3") or n.startswith(("box sampler", "holistic Gaussian")))]
        refs = (ES.IMPL, "kf-holistic final + test-fitted LUT", ES.G_ROWS[2], ES.OFF, "box sampler eps0.1 + LUT", "holistic Gaussian (rerun) + LUT")
        refs = tuple(r for r in refs if r in ctx["E"])
        w = ES.wtl(ctx, sel, nb, refs=refs)
        res[mode] = dict(notes=ctx["notes"], sigma=sig, wtl=w, wtl_param=ES.per_param(w, ctx["pars"]))
        print(mode, ctx["notes"], flush=True)
        for k, v in w.items():
            if k.startswith(PRIMARY):
                print("  ", k, v["count"], flush=True)
    (HERE / f"results_boxfast_{test}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()

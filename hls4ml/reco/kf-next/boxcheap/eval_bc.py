"""boxcheap evaluation on the common muons of the manual-gigafitter harness (evaluate_stubs.py imported unchanged), same procedure as boxfast/eval_bf.py.
usage: eval_bc.py TEST [B=400]   TEST = g17 | pu  -> results_boxcheap_{TEST}.json
Rows: every row of out/bc_{test}_fin.npz (part A) and out/bk_{test}_fin.npz (part B), the boxfast rows 'holistic Gaussian (rerun)' (row 0) and 'boxfast primary' (ep/tab/both/lut0.25 it1) of boxfast/out/bf_{test}_fin.npz,
each without and with a calibration LUT (ES.my_lut) fitted on the TRAINING muons (non-holdout, 40,000 per mode, same muons in all files: evt arrays asserted equal) of the same row.
W/T/L (paired bootstrap, harness code) of every '+ LUT' row of ours against the references below."""
import json
import sys
from pathlib import Path

import numpy as np

import evaluate_stubs as ES

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
BF = HERE.parent / "boxfast" / "out"
HR = ES.HR
PRIMARY = ["A1 GN, EP, GN (primary)", "A2 GN, GN, EP, GN (primary)", "B1 K4 RTS + EP table cavity + outside-in pass (primary)", "B2 K4c + inline EP, 5d cavity incl. own module (primary)"]
BFP, BF0 = "boxfast primary", "holistic Gaussian (rerun)"


def bf_primary_idx(specs):
    i = 1
    for s in specs:
        for it in range(1, s["nit"] + 1):
            if s["mode"] == "ep" and s["cav"] == "tab" and s["sel"] == "both" and s.get("lut") == [0.25, 0.25] and not s.get("w") and it == 1:
                return i
            i += 1
    raise KeyError


def rows_of(f, c, extra=None):
    d = np.load(f, allow_pickle=True)
    sp = [json.loads(s) for s in d["specs"]]
    return d, [(s["name"], d[f"res{c}"][:, i]) for i, s in enumerate(sp)]


def main():
    test = sys.argv[1]
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    tn = "test" if test == "g17" else "pu"
    res = dict(B=nb, primary=PRIMARY)
    for mode, c, trn in (("beam", 0, "trainb"), ("free", 1, "trainf")):
        da, ra = rows_of(OUT / f"bc_{tn}_fin.npz", c)
        db, rb = rows_of(OUT / f"bk_{tn}_fin.npz", c)
        bf = np.load(BF / f"bf_{tn}_fin.npz", allow_pickle=True)
        bsp = [json.loads(s) for s in bf["specs"]]
        assert np.array_equal(da["evt"], db["evt"]) and np.array_equal(da["evt"], bf["evt"])
        ta, tra = rows_of(OUT / f"bc_{trn}_fin_n40000.npz", c)
        tb, trb = rows_of(OUT / f"bk_{trn}_fin_n40000.npz", c)
        tf = np.load(BF / f"bf_{trn}_fin_n40000.npz", allow_pickle=True)
        assert np.array_equal(ta["evt"], tb["evt"]) and np.array_equal(ta["evt"], tf["evt"])
        k = bf_primary_idx(bsp)
        te_rows = ra + rb + [(BF0, bf[f"res{c}"][:, 0]), (BFP, bf[f"res{c}"][:, k])]
        tr_rows = dict(tra + trb + [(BF0, tf[f"res{c}"][:, 0]), (BFP, tf[f"res{c}"][:, k])])

        def add(E, idx, pars, D):
            ih = ES.lookup(D, da["pt"], da["eta"], da["phi"], da["evt"])[0]
            for nm, Pk in te_rows:
                P = np.stack([ES.take(Pk[:, j], ih) for j in range(5)], 1)
                e = HR.errs(D, P)
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in e.items()}
                Rk = tr_rows[nm]
                ok = np.isfinite(Rk).all(1)
                Dtr = {q: ta[q][ok] for q in ("pt", "eta", "phi", "d0h", "z0h")}
                E[nm + " + LUT"] = ES.my_lut(Dtr, Rk[ok], D, P, pars)

        ctx = ES.prepare(test, mode, extra=add)
        sig = ES.sigma_tables(ctx)
        mine = [n for n, _ in te_rows]
        sel = [n + " + LUT" for n in mine]
        refs = tuple(r for r in (ES.IMPL, BFP + " + LUT", "kf-holistic final + test-fitted LUT", BF0 + " + LUT", ES.G_ROWS[2], ES.OFF) if r in ctx["E"])
        w = ES.wtl(ctx, sel, nb, refs=refs)
        res[mode] = dict(notes=ctx["notes"], sigma=sig, wtl=w, wtl_param=ES.per_param(w, ctx["pars"]), rows=mine)
        print(mode, ctx["notes"], flush=True)
        for kk, v in w.items():
            if kk.split(" vs ")[0].replace(" + LUT", "") in PRIMARY:
                print("  ", kk, v["count"], flush=True)
    (HERE / f"results_boxcheap_{test}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()

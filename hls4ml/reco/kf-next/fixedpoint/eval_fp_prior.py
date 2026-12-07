"""[tighter-prior version, 2026-12-07: reference row = row 1 (float, seed-based prior) for k >= 2; spec pf: rows >= 1 vs row 0 (original prior); results_SPEC.json]
float vs fixed point on the gun17 test muons, harness evaluation as boxcheap/eval_bc.py (evaluate_stubs imported unchanged): every row without and with a calibration LUT (ES.my_lut) fitted on the TRAINING
muons (non-holdout, 40,000 per mode) of the SAME row (the fixed row gets its own LUT).  Paired bootstrap B resamples, 95 %.
usage: eval_fp.py SPEC [B=400]   needs out/fp_{test,trainb,trainf}_SPEC[_n40000].npz (row 0 of SPEC = float)  ->  results_SPEC.json
comparisons (W = first row better): fixed + LUT vs float + LUT (same algorithm); B1 + LUT vs K4 RTS + LUT (float and fixed)."""
import json
import sys
from pathlib import Path

import numpy as np

import evaluate_stubs as ES

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
HR = ES.HR
MN = {"k4c": "K4c", "rts": "K4 RTS", "b1": "B1"}


def rows_of(f, c):
    d = np.load(f, allow_pickle=True)
    sp = [json.loads(s) for s in d["specs"]]
    ms = list(d["modes"])
    return d, [(f"{s['name']} {MN[m]}", d[f"res{c}"][:, i, j]) for i, s in enumerate(sp) for j, m in enumerate(ms)], sp, ms


def main():
    ss = sys.argv[1]
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    res = dict(B=nb)
    for mode, c, trn in (("beam", 0, "trainb"), ("free", 1, "trainf")):
        d, te_rows, sp, ms = rows_of(OUT / f"fp_test_{ss}.npz", c)
        tr, tr_rows, _, _ = rows_of(OUT / f"fp_{trn}_{ss}_n40000.npz", c)
        tr_rows = dict(tr_rows)

        def add(E, idx, pars, D):
            ih = ES.lookup(D, d["pt"], d["eta"], d["phi"], d["evt"])[0]
            for nm, Pk in te_rows:
                P = np.stack([ES.take(Pk[:, j], ih) for j in range(5)], 1)
                e = HR.errs(D, P)
                E[nm] = {t: (v if t in pars else np.full(len(v), np.nan)) for t, v in e.items()}
                Rk = tr_rows[nm]
                ok = np.isfinite(Rk).all(1)
                Dtr = {q: tr[q][ok] for q in ("pt", "eta", "phi", "d0h", "z0h")}
                E[nm + " + LUT"] = ES.my_lut(Dtr, Rk[ok], D, P, pars)

        ctx = ES.prepare("g17", mode, extra=add)
        sig = ES.sigma_tables(ctx)
        names = [s["name"] for s in sp]
        w = {}
        for k, fx in enumerate(names):
            ref = names[0] if (ss.startswith("pf") or k == 1) else names[1]
            if k == 0 or (k == 1 and False):
                continue
            for m in ms:
                a, b = f"{fx} {MN[m]} + LUT", f"{ref} {MN[m]} + LUT"
                w.update(ES.wtl(ctx, [a], nb, refs=(b,)))
        for nm in names:
            if "B1" in [MN[m] for m in ms] and "rts" in ms:
                w.update(ES.wtl(ctx, [f"{nm} B1 + LUT"], nb, refs=(f"{nm} K4 RTS + LUT",)))
        res[mode] = dict(notes=ctx["notes"], sigma=sig, wtl=w, wtl_param=ES.per_param(w, ctx["pars"]), rows=[n for n, _ in te_rows])
        print(mode, ctx["notes"], flush=True)
        for kk, v in w.items():
            print("  ", kk, v["count"], flush=True)
    (HERE / f"results_{ss}.json").write_text(json.dumps(res, default=float))


if __name__ == "__main__":
    main()

"""verifier: verdict of single cells (all |eta|, >= 135 GeV, pT and d0; phi all bins) for the nets vs gigafit + Lorentz + LUT, own rng (bash run.sh verify/vcell.py g17)"""
import json
import sys

import numpy as np

import evaluate_stubs as ES
import report as HR

test = sys.argv[1]
key = "test_e" if test == "g17" else "pu_e"
HR.NB = 400
out = {}
for mode, cells in (("beam", [("pt", 6), ("phi", 0), ("phi", 3), ("phi", 6), ("z0", 6), ("eta", 6)]), ("free", [("d0", 6), ("d0", 5), ("d0", 4)])):
    ctx = ES.prepare(test, mode)
    D, E, cm, idx = ctx["D"], ctx["E"], ctx["common"], ctx["idx"]
    for t, b in cells:
        m = cm & HR.cell_mask(D, "all", b)
        ref = E["gigafit + Lorentz + LUT"][t][m]
        for c in ("2", "3", "123"):
            es = [ES.take(np.load(ES.HERE / "runs" / f"{c}_{t}_16x16_lr0.003_s{s}.npz")[key].astype(np.float64), idx)[m] for s in range(1, 6)]
            v = []
            for e in es + [np.mean(es, 0)]:
                d = HR.boot(e, ref, np.random.default_rng(12345))
                v.append(f"{HR.verdict(d)} {d[3]:.4f}")
            out[f"{t}|all|{HR.BINS[b]}|NN{c}"] = v
    print(mode, flush=True)
json.dump(out, open(ES.HERE / "verify" / f"vcell_{test}.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)

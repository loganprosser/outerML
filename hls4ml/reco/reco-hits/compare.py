"""1σ resolution (half the 15.87-84.13% interval of predicted - true) of FastFit and the FPGA nets on truth hits vs reco hits:
d0 16x16 on the displaced and z0 8x8 on the prompt test tracks, every input set; fixed point (holdout-calibrated), 3-seed mean
prediction, learning rate with the best mean holdout NLL (as hits-deck/make_plots.py). All tracks, barrel (|eta| < 0.9), per pT group.
Writes reco-hits/compare_{truth,reco}.json; the arguments pick which (truth hits run locally, reco on lnx4555).

Run from outerML (after run_reco.sh):  ../venv/bin/python hls4ml/reco/reco-hits/compare.py [truth] [reco]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "hits-deck"))
import make_plots as mp  # noqa: E402  run selection, s68, pT groups

SETS = ("ff", "ff_cl", "ff_local", "ff_local_cl")


def main():
    out = {}
    for hits, data, runs in (("truth", "data", "runs"), ("reco", "data_reco", "runs_reco")):
        if hits not in (sys.argv[1:] or ("truth", "reco")):
            continue
        T = {tag: np.load(mp.FC / data / f"test_{tag}.npz") for tag in ("disp", "prompt")}
        out[hits] = {}
        for t, size, tag in (("d0", "16x16", "disp"), ("z0", "8x8", "prompt")):
            d = T[tag]
            true, ff = 1e4 * d[t], 1e4 * d["X"][:, 3 if t == "d0" else 4]
            groups = [("all", np.ones(len(true), bool)), ("barrel", d["eta"] < 0.9)] + \
                     [(f"pT {lo:g}-{hi:g}", (d["pt"] >= lo) & (d["pt"] < hi)) for lo, hi in zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])]
            res = lambda e: {g: mp.s68(e[m]) for g, m in groups}
            o = out[hits][t] = {"FastFit": res(ff - true)}
            for s in SETS:
                try:
                    p = np.mean([r[1][f"{tag}_fixq_pred_um"] for r in mp.runs(lambda lr, sd: mp.FC / runs / size / f"{t}_{s}_lr{lr}_seed{sd}")], 0)
                except FileNotFoundError:
                    continue
                o[s] = res(p - true if t == "d0" else ff + p - true)
    for hits, O in out.items():
        (HERE / f"compare_{hits}.json").write_text(json.dumps(O, indent=1))
    for hits, O in out.items():
        for t, o in O.items():
            print(f"{hits:5s} {t}: " + " | ".join(f"{k} {v['all']:.1f} ({v['barrel']:.1f})" for k, v in o.items()) + "  um, all (barrel)")


if __name__ == "__main__":
    main()

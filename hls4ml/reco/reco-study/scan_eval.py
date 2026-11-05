"""Net size scan (scan.py) against the lower-sensor fits: 1σ resolution per size (float, 3-seed mean, lr by mean holdout NLL) and DSP
(train.py's dsp), d0 / phi / pT / eta on displaced, z0 on prompt test tracks, all tracks and barrel. The nets see only lower-sensor
hits, so the fits compared are lower-sensor ones (lin.json: fixed-step FPGA recipe; extras.json: converged W and robust WR).
Writes reco-study/scan.json.

Run from outerML on lnx4555:  FC_DATA=data_recofit FC_RUNS=runs_recoscan ../venv/bin/python hls4ml/reco/reco-study/scan_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "hits-deck")]
import analyze as A  # noqa: E402  err(), scores(), SAMPLE (base = X[:, :5] = FastFit here)
import scan  # noqa: E402,F401  (the input set)
import make_plots as mp  # noqa: E402

T = A.T
SIZES = ("16x16", "32x32", "64x64", "128x128", "256x256")


def main():
    D = {k: dict(np.load(T.DATA / f"test_{k}.npz")) for k in ("prompt", "disp")}
    cols = T.SETS["ff_local_cl_e"]
    out = {}
    for t in T.TARGETS:
        tag = A.SAMPLE[t]
        d = D[tag]
        out[t] = {"FastFit": A.scores(A.err(t, d, np.zeros(len(d["d0"]))), d)}
        for size in SIZES:
            try:
                R = mp.runs(lambda lr, sd: T.RUNS / size / f"{t}_ff_local_cl_e_lr{lr}_seed{sd}")
            except FileNotFoundError:
                continue
            p = np.mean([x[1][f"{tag}_float_pred_um"] for x in R], 0)
            p = p - 1e4 * d["X"][:, 3] if t == "d0" else p
            out[t][f"net {size}"] = dict(A.scores(A.err(t, d, p), d), dsp=T.dsp(len(cols), [int(h) for h in size.split("x")]))
    (HERE / "scan.json").write_text(json.dumps(out, indent=1))
    for t, o in out.items():
        print(t, " | ".join(f"{k} {v['all']:.4g} ({v['barrel']:.3g})" + (f" {v['dsp']} DSP" if "dsp" in v else "") for k, v in o.items()))


if __name__ == "__main__":
    main()

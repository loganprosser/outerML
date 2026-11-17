"""W-based nets (train_g.py on data_recow, runs_recow) -> hls4ml/reco-final/data/w_nets.npz, as extract_reco_nets.py writes reco_nets.npz.
Per target: the deck's size (d0 16x16, others 8x8); over the 4 input sets and 3 learning rates the (set, lr) with the best mean
holdout NLL (best_hold_nll) over the 3 seeds (never the test sample); then the 3 seeds' holdout-calibrated fixed-point predictions and
sigmas on the reco test tracks: {t}_{prompt,disp}_{pred,sigma} [3, N] float32 in the target's units (d0: d0 itself in um; z0, phi, pT,
eta: the correction to the W base in um, urad, %, 1e-4).

Run on lnx4555 from claude_autorun/outerML:  ../venv/bin/python hls4ml/reco/reco-wnets/extract_w.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "fpga-config" / "runs_recow"
OUT = HERE.parents[1] / "reco-final" / "data"
SIZE = dict(d0="16x16", z0="8x8", phi="8x8", pt="8x8", eta="8x8")
SETS = ("ff", "ff_local_cl", "ff_local_cl_eq", "ff_all")
LRS, SEEDS = ("0.003", "0.001", "0.0003"), (42, 1337, 2024)
js = lambda t, s, lr, sd: json.loads((RUNS / SIZE[t] / f"{t}_{s}_lr{lr}_seed{sd}.json").read_text())


def pick(t, s=None):
    """(set, lr, mean holdout NLL) with the best mean holdout NLL over the 3 seeds; one set if s is given"""
    nll = {(s_, lr): np.mean([js(t, s_, lr, sd)["best_hold_nll"] for sd in SEEDS]) for s_ in ([s] if s else SETS) for lr in LRS}
    k = min(nll, key=nll.get)
    return k[0], k[1], float(nll[k]), nll


def main():
    out, meta = {}, {}
    for t in SIZE:
        s, lr, nll, allnll = pick(t)
        rs = [np.load(RUNS / SIZE[t] / f"{t}_{s}_lr{lr}_seed{sd}.npz") for sd in SEEDS]
        for tag in ("prompt", "disp"):
            for k in ("pred", "sigma"):
                out[f"{t}_{tag}_{k}"] = np.array([r[f"{tag}_fixq_{k}_um"] for r in rs], np.float32)
        meta[t] = dict(size=SIZE[t], inputs=s, lr=lr, seeds=list(SEEDS), hold_nll=nll, dsp=js(t, s, lr, SEEDS[0])["dsp"],
                       all_hold_nll={f"{a}_lr{b}": float(v) for (a, b), v in allnll.items()})
        print(t, {k: v for k, v in meta[t].items() if k != "all_hold_nll"}, flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "w_nets.npz", meta=json.dumps(meta), **out)


if __name__ == "__main__":
    main()

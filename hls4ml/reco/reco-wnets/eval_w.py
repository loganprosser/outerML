"""Scores for the W-based nets on the reco test tracks (d0, phi, pT, eta on test_disp, z0 on test_prompt). 1 sigma resolution =
(P84.13 - P15.87)/2 of (estimate - truth) as reco-study/analyze.py (same err/scores code). Units: d0 um, z0 mm, phi mrad, pT % (pT_est/pT_true - 1), eta 1e-4.
  (a) the W base, (b) W + chosen net (w_nets.npz, 3-seed mean prediction), (c) every input set at the chosen size (3-seed mean, lr by holdout NLL),
  (d) comparison with numbers.json["ml"] (G base). Writes reco-wnets/eval.json.
Run from outerML:  FC_DATA=data_recow FC_RUNS=runs_recow FC_CLIP_WIDTHS=75 PYTHONPATH=small-NN:small-NN/z0d0_64x64 ../venv/bin/python hls4ml/reco/reco-wnets/eval_w.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "reco-study"), str(HERE.parents[1] / "hits-deck")]
import extract_w as E  # noqa: E402
import train_g  # noqa: E402
import make_plots as mp  # noqa: E402

T = train_g.T
SAMPLE = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
UNIT = dict(d0=1.0, z0=1e-3, phi=1.0, pt=1.0, eta=1.0)  # err() gives um, um, mrad, %, 1e-4; z0 reported in mm


def corr(d, t):
    return T.target(d, t) - (1e4 * d["X"][:, 3] if t == "d0" else 0.0)


def err(t, d, p):
    y = corr(d, t)
    e = 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)
    return e * UNIT[t]


def sc(e, d):
    return dict(all=mp.s68(e), barrel=mp.s68(e[d["eta"] < 0.9]))


def main():
    D = {k: dict(np.load(T.DATA / f"test_{k}.npz")) for k in ("prompt", "disp")}
    W = np.load(HERE.parents[1] / "reco-final" / "data" / "w_nets.npz")
    out = dict(base={}, chosen={}, sets={})
    for t in T.TARGETS:
        d = D[SAMPLE[t]]
        out["base"][t] = sc(err(t, d, np.zeros(len(d["d0"]))), d)
        p = W[f"{t}_{SAMPLE[t]}_pred"].astype(float).mean(0)
        p = p - 1e4 * d["X"][:, 3] if t == "d0" else p
        out["chosen"][t] = sc(err(t, d, p), d)
        out["chosen"][t]["per_seed_all"] = [sc(err(t, d, (q.astype(float) - 1e4 * d["X"][:, 3]) if t == "d0" else q.astype(float)), d)["all"] for q in W[f"{t}_{SAMPLE[t]}_pred"]]
        out["sets"][t] = {}
        for s in E.SETS:
            _, lr, nll, _ = E.pick(t, s)
            rs = [np.load(E.RUNS / E.SIZE[t] / f"{t}_{s}_lr{lr}_seed{sd}.npz") for sd in E.SEEDS]
            q = np.mean([r[f"{SAMPLE[t]}_fixq_pred_um"] for r in rs], 0)
            q = q - 1e4 * d["X"][:, 3] if t == "d0" else q
            out["sets"][t][s] = dict(sc(err(t, d, q), d), lr=lr, hold_nll=nll)
    f = HERE.parent / "reco-study" / "numbers.json"  # only on the Mac (not copied to the cluster)
    if f.exists():
        nums = json.loads(f.read_text())["ml"]
        out["G_ref"] = {t: {k: v for k, v in nums[t]["W + scattering"].items() if k in ("base fit", "+ net 8×8", "+ best net (≤ 64×64)")} for t in nums}
    (HERE / "eval.json").write_text(json.dumps(out, indent=1))
    for k in ("base", "chosen"):
        for t in T.TARGETS:
            print(k, t, SAMPLE[t], {a: round(b, 4) for a, b in out[k][t].items() if a != "per_seed_all"})
    for t in T.TARGETS:
        for s, v in out["sets"][t].items():
            print("set", t, E.SIZE[t], s, round(v["all"], 4), round(v["barrel"], 4), v["lr"])


if __name__ == "__main__":
    main()

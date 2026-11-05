"""Reco-hit study: every way of recovering the five track parameters, scored alike on the test tracks (d0, phi, pT, eta on the
displaced copies, z0 on the prompt ones, as in the truth-hit studies; the other sample is kept too).
  FastFit, W (hit-error-weighted helix), G (W + multiple scattering, the base): from fits.py / swap.py
  LUT : G + the median correction per (charge, |eta| bin of 0.2, |c| octile), from the training tracks: 0 DSP
  nets: train_g.py, every size and input set; fixed point (holdout-calibrated), 3-seed mean, lr by mean holdout NLL; DSP per train.py
  BDT : bdt_g.py (fixed point as conifer); per input set the (depth, lr, trees) with the best holdout core, and the same within ~5k LUTs
Scores: 1σ resolution (half the 15.87-84.13% interval) of the error, all tracks, barrel (|eta| < 0.9), per pT group. Units: d0, z0 um;
phi mrad; pT: pT_pred / pT_true - 1 in %; eta 1e-4. Writes reco-study/study.json.

Run from outerML on lnx4555:  FC_DATA=data_recog FC_RUNS=runs_recog ../venv/bin/python hls4ml/reco/reco-study/analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "hits-deck")]
import train_g  # noqa: E402  (patched train: 81 columns, study sets)
import make_plots as mp  # noqa: E402  run selection, s68, pT groups

T = train_g.T
SIZES = ("8x8", "16x16", "32x32", "64x64")
SAMPLE = dict(d0="disp", z0="prompt", phi="disp", pt="disp", eta="disp")
OFF = dict(d0=0, z0=1, phi=2, pt=3, eta=4)  # column offset within the 5-column fit blocks
LUT_BUDGET = 5000
# labels of the base fit (X[:, :5]) and of the 68-72 block, per dataset (swap.py, fits2.py)
BASE, OTHER = dict(data_recofit=("FastFit", "G"), data_recog=("G", "W"), data_recor2=("R2", "G"))[T.DATA.name]


def corr(d, t):
    """the correction to the base fit that would be exact, in the target's units"""
    return T.target(d, t) - (1e4 * d["X"][:, 3] if t == "d0" else 0.0)


def err(t, d, p):
    """error of G + correction p in physical units (as fpga-config/bdt.py)"""
    y = corr(d, t)
    return 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)


def scores(e, d):
    g = [("all", np.ones(len(e), bool)), ("barrel", d["eta"] < 0.9)] + \
        [(f"pT {lo:g}-{hi:g}", (d["pt"] >= lo) & (d["pt"] < hi)) for lo, hi in zip(mp.PT_EDGES[:-1], mp.PT_EDGES[1:])]
    return {k: mp.s68(e[m]) for k, m in g}


def lut(tr, d, t):
    """median correction per (charge, |eta| bin, |c| octile) of the training tracks (un-mirrored for z0)"""
    n = len(tr["d0"])
    rows = (np.arange(n) // (n // T.K_COPIES)) % 2 == 0 if t == "z0" else np.ones(n, bool)
    c_edges = np.quantile(np.abs(tr["X"][rows, 0]), np.linspace(0, 1, 9)[1:-1])
    key = lambda X: (np.sign(X[:, 0]) > 0) * 1000 + np.minimum(np.abs(X[:, 1]) // 0.2, 13).astype(int) * 10 + np.searchsorted(c_edges, np.abs(X[:, 0]))
    k, y = key(tr["X"][rows]), corr(tr, t)[rows]
    table = {u: float(np.median(y[k == u])) for u in np.unique(k)}
    return np.array([table.get(u, 0.0) for u in key(d["X"])])


def main():
    D = {k: dict(np.load(T.DATA / f"test_{k}.npz")) for k in ("prompt", "disp")}
    tr = dict(np.load(T.DATA / "train_disp.npz"))
    bdt_rows = json.loads(f.read_text()) if (f := T.HERE / "tables" / f"bdt_{T.DATA.name}.json").exists() else []
    out = {}
    for t in T.TARGETS:
        o = out[t] = {}
        for tag, d in D.items():
            r = o[tag] = {}
            r["FastFit"] = scores(err(t, d, d["X"][:, 63 + OFF[t]]), d)
            r[OTHER] = scores(err(t, d, d["X"][:, 68 + OFF[t]]), d)
            r[BASE] = scores(err(t, d, np.zeros(len(d["d0"]))), d)
            r[f"{BASE} + LUT"] = scores(err(t, d, lut(tr, d, t)), d)
            for size in SIZES:
                for s in train_g.STUDY_SETS:
                    try:
                        R = mp.runs(lambda lr, sd: T.RUNS / size / f"{t}_{s}_lr{lr}_seed{sd}")
                        p = np.mean([x[1][f"{tag}_fixq_pred_um"] for x in R], 0)
                    except (FileNotFoundError, KeyError):
                        continue
                    p = p - 1e4 * d["X"][:, 3] if t == "d0" else p  # the d0 nets predict d0 itself
                    r[f"net {size} {s}"] = dict(scores(err(t, d, p), d), dsp=T.dsp(len(T.SETS[s]), [int(h) for h in size.split("x")]))
        # BDTs: pick on the holdout, report the test sample of this target
        for s in sorted({b["inputs"] for b in bdt_rows if b["target"] == t}):
            B = [b for b in bdt_rows if b["target"] == t and b["inputs"] == s]
            for lab, pool in (("BDT", B), (f"BDT <= {LUT_BUDGET} LUTs", [b for b in B if b["luts"] <= LUT_BUDGET])):
                if pool:
                    b = min(pool, key=lambda b: b["hold_fixed"]["core"])
                    o.setdefault("bdt", {})[f"{lab} {s}"] = dict(depth=b["depth"], trees=b["trees"], lr=b["lr"], luts=b["luts"],
                                                                  **{k: b[f"{k}_fixed"] for k in ("prompt", "disp")})
    (HERE / f"study_{T.DATA.name}.json").write_text(json.dumps(out, indent=1))
    for t, o in out.items():
        r = o[SAMPLE[t]]
        best = min((k for k in r if k.startswith("net")), key=lambda k: r[k]["all"], default=None)
        line = " | ".join(f"{k} {r[k]['all']:.3g} ({r[k]['barrel']:.3g})" for k in ("FastFit", OTHER, BASE, f"{BASE} + LUT"))
        if best:
            line += f" | best net {best.removeprefix('net ')} {r[best]['all']:.3g} ({r[best]['barrel']:.3g}) {r[best]['dsp']} DSP"
        for k, b in o.get("bdt", {}).items():
            line += f" | {k} {b[SAMPLE[t]]['core']:.3g} ({b[SAMPLE[t]]['core_barrel']:.3g})"
        print(f"{t} ({SAMPLE[t]}): {line}")


if __name__ == "__main__":
    main()

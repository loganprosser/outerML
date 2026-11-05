"""XGBoost BDTs instead of the nets: same leak-free data, inputs and targets as train.py, all five parameters as corrections
to FastFit (for d0 too: the trees add to FastFit d0), same robust clipping, z0 on the un-mirrored rows only. Absolute-error loss:
in a pilot (depth 6, 200 trees, all inputs, holdout) it gave the best all-|eta| core width for all five, ahead of squared error
and pseudo-Huber (e.g. d0 36.5 vs 37.5 um, pT 0.99 vs 1.04 %).
Fixed point as conifer would run it: every input cast to its own ap_fixed<18,I> (I from the training range, saturate) for
training and testing, so the split thresholds sit on the input grid; each tree's leaf scores rounded to ap_fixed<20,I> (I from
the holdout range) and summed. One fit per (target, inputs, depth, learning rate), scored at several tree counts; the holdout
core width picks the learning rate for each (depth, trees). Cost: the rough conifer-style LUT estimate of
small-NN/z0d0_64x64/bdt.py (+-2x, not synthesis), 0 DSP; one instance at II=1 serves all 22 tracks per nonant.
Writes tables/bdt.json.
--big: all inputs, ensembles far past the budget (up to 3000 trees of depth 10), trained as large ensembles usually are (low
learning rate, row and column subsampling, >= 100 tracks per leaf), to see where BDTs saturate. Also counts the LUTs on the
actual splits (luts_nodes). Writes tables/bdt_big[_<targets>].json after every fit.

Run from outerML (xgboost venv):
  d0-recovery/codex/.venv/bin/python hls4ml/fpga-config/bdt.py [--big] [--targets d0 ...] [--nthread 10]
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import CLIP, CLIP_WIDTHS, DATA, K_COPIES, SETS, TARGETS, ibits, q, target  # noqa: E402

_spec = importlib.util.spec_from_file_location("snn_bdt", HERE.parents[1] / "small-NN" / "z0d0_64x64" / "bdt.py")
snn_bdt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(snn_bdt)
lut_estimate = snn_bdt.lut_estimate

BDT_SETS = ("ff", "ff_local_cl")  # without hits, and everything (trees ignore inputs they do not use)
DEPTHS, LRS, TREES = (3, 4, 6, 8), (0.1, 0.3), (10, 25, 50, 100, 200, 400)
BIG = dict(sets=("ff_local_cl",), depths=(4, 6, 8, 10), lrs=(0.03, 0.1), trees=(50, 100, 200, 400, 800, 1200, 2000, 3000),
           params=dict(subsample=0.7, colsample_bytree=0.8, min_child_weight=100))
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2)


def corr(d, t):
    """the correction to FastFit, in the target's units (d0: um)"""
    return target(d, t) - (1e4 * d["X"][:, 3] if t == "d0" else 0.0)


def err(t, d, p):
    """error of FastFit + correction p: d0, z0 [um], phi [mrad], pT_pred / pT_true - 1 [%], eta [1e-4]"""
    y = corr(d, t)
    return 100 * ((1 + y / 100) / (1 + p / 100) - 1) if t == "pt" else (p - y) * (1e-3 if t == "phi" else 1.0)


def leaf_table(df, step):
    """[trees, nodes] leaf scores from bst.trees_to_dataframe(), rounded to the output grid (step 0: exact)"""
    df = df[df.Feature == "Leaf"]
    table = np.zeros((df.Tree.max() + 1, df.Node.max() + 1))
    table[df.Tree.to_numpy(), df.Node.to_numpy()] = np.round(df.Gain.to_numpy() / step) * step if step else df.Gain.to_numpy()
    return table


def leaf_scores(bst, dm, table):
    """[N, trees] score of every tree for every track; prediction of the first k trees = base + scores[:, :k].sum(1)"""
    return table[np.arange(len(table))[None, :], bst.predict(dm, pred_leaf=True).astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    ap.add_argument("--nthread", type=int, default=10)
    args = ap.parse_args()
    cfg = BIG if args.big else dict(sets=BDT_SETS, depths=DEPTHS, lrs=LRS, trees=TREES, params={})
    trees = cfg["trees"]
    name = ("bdt_big" if args.big else "bdt") + ("" if args.targets == list(TARGETS) else "_" + "_".join(args.targets))
    name += "" if DATA.name == "data" else "_" + DATA.name  # FC_DATA: other datasets (e.g. data_recog)
    D = {k: np.load(DATA / f"{k}.npz") for k in ("train_disp", "hold_disp", "test_prompt", "test_disp")}
    tr = D["train_disp"]
    n = len(tr["d0"])
    mirrored = (np.arange(n) // (n // K_COPIES)) % 2 == 1
    out = []
    for s in cfg["sets"]:
        cols = SETS[s]
        ib = np.array([ibits(np.percentile(np.abs(c), 99.99)) for c in tr["X"][:, cols].T])  # per-input integer bits
        X = {k: q(d["X"][:, cols], 18, ib).astype(np.float32) for k, d in D.items()}
        for t in args.targets:
            y = corr(tr, t)
            rows = ~mirrored if t == "z0" else np.ones(n, bool)
            med = float(np.median(y[rows]))
            if t in CLIP:
                c = CLIP_WIDTHS * 1.4826 * float(np.median(np.abs(y[rows] - med))) if CLIP_WIDTHS > 0 else CLIP[t]  # as train.py
                y = np.clip(y, med - c, med + c)
            dtr = xgb.QuantileDMatrix(X["train_disp"][rows], y[rows])
            dm = {k: xgb.DMatrix(X[k]) for k in ("hold_disp", "test_prompt", "test_disp")}
            for depth in cfg["depths"]:
                for lr in cfg["lrs"]:
                    t0 = time.time()
                    bst = xgb.train(dict(max_depth=depth, eta=lr, tree_method="hist", nthread=args.nthread, objective="reg:absoluteerror",
                                         base_score=med, seed=0, **cfg["params"]), dtr, max(trees))
                    df = bst.trees_to_dataframe()
                    splits = np.bincount(df.Tree[df.Feature != "Leaf"], minlength=max(trees))
                    step = 2.0 ** (ibits(np.abs(bst.predict(dm["hold_disp"])).max()) - 20)  # ap_fixed<20,I> scores
                    exact = med + leaf_scores(bst, dm["hold_disp"], leaf_table(df, 0)).sum(1)
                    assert np.abs(exact - bst.predict(dm["hold_disp"])).max() < 1e-3 * np.std(y), "leaf table"
                    table = leaf_table(df, step)
                    cum = {d: np.cumsum(leaf_scores(bst, dm[d], table), 1) for d in dm}
                    for k in trees:
                        # luts_nodes: lut_estimate's cost per split (W/2 + W/3) and per tree (W), W = 18, on the actual splits
                        row = dict(target=t, inputs=s, depth=depth, lr=lr, trees=k, luts=lut_estimate(k, depth),
                                   luts_nodes=int(15 * splits[:k].sum() + 18 * k))
                        assert row["luts_nodes"] <= row["luts"] + 1e-6, "more splits than a full tree"
                        for tag, d in (("hold", "hold_disp"), ("prompt", "test_prompt"), ("disp", "test_disp")):
                            for kind, p in (("float", bst.predict(dm[d], iteration_range=(0, k))), ("fixed", med + cum[d][:, k - 1])):
                                e, b = err(t, D[d], p), D[d]["eta"] < 0.9
                                row[f"{tag}_{kind}"] = dict(core=s68(e), core_barrel=s68(e[b]), core_endcap=s68(e[~b]), bias=float(np.median(e)))
                        out.append(row)
                    r = out[-1]
                    print(f"{t:4} {s:12} D{depth} lr{lr}: {max(trees)} trees in {time.time() - t0:4.0f}s | hold core "
                          + " ".join(f"{o['trees']}:{o['hold_fixed']['core']:.4g}" for o in out[-len(trees):])
                          + f" | float-fixed {r['hold_float']['core'] - r['hold_fixed']['core']:+.2g}", flush=True)
                    (HERE / "tables" / f"{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

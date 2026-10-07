"""XGB 25x3 zero-shot on new samples: does the muon-trained XGB d0 correction
transfer, and do the routing verdicts hold? (codex venv)

XGB trained on muon train split (same data.npz), evaluated on 6pion/ttbar
arrays (already contain nn_resid from the frozen NN).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xgb_study"))

from run_xgb_study import make_model  # noqa: E402

wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))
D0, DZ = 3, 4

# features for XGB: standardized how? In the xgb study, XGB trains on the same
# standardized x as the NN? Check run_xgb_study main for the exact input.
# -> It trains on d['x'] (raw rotated hits+fastfit) with target residual.
# We replicate: x = arrays['x'], y = residual (both stored in newdata npz).


def z_kink_flag(x):
    masks = x[:, 4::5][:, :6] > 0.5
    r, z = x[:, 3::5][:, :6], x[:, 2::5][:, :6]
    flag = np.zeros(len(x), bool)
    for i in range(len(x)):
        m = masks[i]
        rs, zs = r[i][m], z[i][m]
        o = np.argsort(rs)
        rs, zs = rs[o], zs[o]
        if len(rs) < 4:
            continue
        h = len(rs) // 2
        flag[i] = abs(np.polyfit(rs[-h:], zs[-h:], 1)[0]
                      - np.polyfit(rs[:h], zs[:h], 1)[0]) > 0.02
    return flag


def main():
    mu = np.load(HERE.parent / "xgb_study" / "data.npz")
    x_tr = mu["x"][mu["train_idx"]]
    y_tr = mu["residual"][mu["train_idx"]]
    nn_tr = mu["nn_resid"][mu["train_idx"]]      # frozen-NN residual pred (train split)
    scale = y_tr.std(axis=0)
    scale[scale < 1e-12] = 1.0
    boost_plain, boost_hyb = {}, {}
    for k in range(5):
        m = make_model(25, 3, seed=42 + k)
        m.fit(x_tr, y_tr[:, k] / scale[k])
        boost_plain[k] = m
        m2 = make_model(25, 3, seed=42 + k)
        m2.fit(x_tr, (y_tr[:, k] - nn_tr[:, k]) / scale[k])   # hybrid A: leftover
        boost_hyb[k] = m2

    for name in ("6pion", "ttbar"):
        nd = np.load(HERE.parent / "newdata" / f"{name}_arrays.npz")
        x, t, f = nd["x"], nd["y_truth_raw"], nd["fast_fit_raw"]
        kink = z_kink_flag(x)
        prompt = np.abs(t[:, 3]) < 0.01
        nn_resid = nd["nn_resid"]
        xgb_resid = np.column_stack([boost_plain[k].predict(x) * scale[k]
                                     for k in range(5)])
        hyb_resid = np.column_stack([boost_hyb[k].predict(x) * scale[k]
                                     for k in range(5)]) + nn_resid
        hyb_resid[:, 2] = wrap(hyb_resid[:, 2])
        sel = ~kink & prompt
        print(f"\n=== {name} clean+prompt (n={sel.sum()}) ===")
        for meth, resid in [("fastfit", np.zeros_like(f)),
                            ("nn", nn_resid),
                            ("xgb25x3", xgb_resid),
                            ("hybA(nn+xgb)", hyb_resid)]:
            pred = f + resid
            err_d0 = np.abs(pred[sel, D0] - t[sel, D0]) * 1e4
            err_dz = np.abs(pred[sel, DZ] - t[sel, DZ]) * 10
            err_phi = np.abs(wrap(pred[sel, 2] - t[sel, 2])) * 1e3
            print(f"  {meth:14s}: d0 med={np.median(err_d0):8.1f} p99={np.quantile(err_d0,.99):9.1f} | "
                  f"dz med={np.median(err_dz):7.2f} | phi med={np.median(err_phi):6.2f}mrad")


if __name__ == "__main__":
    main()

"""Re-test key study assumptions on the new samples (codex venv, saved arrays).

1. sigma-gate: does the NN uncertainty still isolate bad tracks?
   (flag rate, flagged-vs-kept error separation, AUC)
2. hybrid/XGB: does XGB(25x3) on top of NN still help d0 on clean tracks?
3. routing verdicts: is 'd0/dz from NN-hybrid, eta from FastFit, phi gated-NN'
   still the right recipe on ttbar?
4. seed stability: (skipped here — training happens in torch venv)

Run: /Users/logan/Documents/dev/classe/trackDL/outerML/d0-recovery/codex/.venv/bin/python newdata/check_assumptions.py
"""
from __future__ import annotations

import numpy as np

wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))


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


def gate_eval(name, thresh_um=25.0):
    nd = np.load(f"newdata/{name}_arrays.npz")
    t, f, x = nd["y_truth_raw"], nd["fast_fit_raw"], nd["x"]
    nn_resid, nn_sig = nd["nn_resid"], nd["nn_sigma"]
    kink = z_kink_flag(x)
    prompt = np.abs(t[:, 3]) < 0.01
    # errors in rotated frame for d0 (rotation-invariant)
    err_nn = np.abs((f + nn_resid)[:, 3] - t[:, 3]) * 1e4
    err_ff = np.abs((f - t)[:, 3]) * 1e4
    sig = nn_sig[:, 3] * 1e4
    sig = np.minimum(sig, 1e12)
    print(f"\n=== {name} ===")
    for split, sel in [("all", np.ones(len(t), bool)), ("clean", ~kink),
                       ("clean_prompt", ~kink & prompt)]:
        if sel.sum() == 0:
            continue
        s, e = sig[sel], err_nn[sel]
        gate = s > thresh_um
        # separation quality: point-biserial / AUC via rank
        from scipy.stats import rankdata
        rk = rankdata(s)
        n1, n0 = gate.sum(), (~gate).sum()
        auc = (rk[gate].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
        print(f"  [{split:12s}] n={sel.sum():6d} gate {gate.mean()*100:5.1f}%  "
              f"flagged med {np.median(e[gate]) if gate.any() else 0:9.1f}um  "
              f"kept med {np.median(e[~gate]) if (~gate).any() else 0:7.1f}um  "
              f"kept p99 {np.quantile(e[~gate], .99) if (~gate).any() else 0:9.1f}um  AUC={auc:.3f}")
    return nd


if __name__ == "__main__":
    for nm in ("6pion", "ttbar"):
        gate_eval(nm)

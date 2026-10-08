"""XGBoost correction vs/with the transformer (part 5), on the shared split.

Mirrors part-3 method (25x3 boosters, one per target, scaled residuals):
  - plain XGB 25x3 on the 35 raw features (the part-3 winner);
  - hybrid A: XGB 25x3 on each transformer's LEFTOVER residual
    (true residual - transformer residual), added on top of the transformer;
  - baselines: FastFit, each transformer, the part-3 NN (xgb_study/data.npz).

Both exported transformers are evaluated (best hetero + best mean-only from
export_tr_for_xgb.py).  Reports clean-prompt d0/dz/phi med/p99 per method
(part-4 population convention, z-kink flag) plus all-track d0 stats, saved to
xgb_tr_results.json for make_tr_tables.py.

Run with the CODEX venv (xgboost, no torch):
  /Users/logan/Documents/dev/classe/trackDL/outerML/d0-recovery/codex/.venv/bin/python xgb_tr_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
D0, DZ, PHI = 3, 4, 2


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def z_kink_flag(x):
    masks = x[:, 4:30:5] > 0.5
    r, z = x[:, 3:30:5], x[:, 2:30:5]
    flag = np.zeros(len(x), bool)
    for i in range(len(x)):
        m2 = masks[i]
        rs, zs = r[i][m2], z[i][m2]
        if len(rs) < 4:
            continue
        o = np.argsort(rs)
        rs, zs = rs[o], zs[o]
        h = len(rs) // 2
        flag[i] = abs(np.polyfit(rs[-h:], zs[-h:], 1)[0] - np.polyfit(rs[:h], zs[:h], 1)[0]) > 0.02
    return flag


def make_model(n_trees=25, depth=3, seed=42):
    return xgb.XGBRegressor(
        n_estimators=n_trees, max_depth=depth, learning_rate=0.09,
        objective="reg:squarederror", n_jobs=4, random_state=seed,
        tree_method="hist",
    )


def eval_methods(d, ref, tag, results, train_hybrid=True, train_plain=True):
    """Train boosters against one transformer export and score all methods."""
    x, resid = d["x"], d["residual"]
    t_raw, f_raw = d["y_truth_raw"], d["fast_fit_raw"]
    tr_idx, va_idx = d["train_idx"], d["val_idx"]
    tr_resid = d["tr_resid"]
    run_name = str(d["tr_run"]) if "tr_run" in d else tag

    assert np.array_equal(ref["val_idx"], va_idx)

    x_tr, y_tr = x[tr_idx], resid[tr_idx]
    trr_tr = tr_resid[tr_idx]
    scale = y_tr.std(axis=0)
    scale[scale < 1e-12] = 1.0

    if train_plain:
        print(f"[{tag}] training plain XGB 25x3 (5 targets)...", flush=True)
    boost_plain = {}
    for k in range(5):
        m = make_model()
        m.fit(x_tr, y_tr[:, k] / scale[k])
        boost_plain[k] = m

    if train_hybrid:
        print(f"[{tag}] training hybrid-A XGB 25x3 on leftover...", flush=True)
    boost_hyb = {}
    for k in range(5):
        m = make_model()
        m.fit(x_tr, (y_tr[:, k] - trr_tr[:, k]) / scale[k])
        boost_hyb[k] = m

    x_va, t_va, f_va = x[va_idx], t_raw[va_idx], f_raw[va_idx]
    kink = z_kink_flag(x_va)
    prompt = np.abs(t_va[:, D0]) * 1e4 < 100
    sel = ~kink & prompt

    methods = {}
    methods["fastfit"] = np.zeros_like(f_va)
    methods["transformer"] = tr_resid[va_idx]
    methods["xgb25x3"] = np.column_stack([boost_plain[k].predict(x_va) * scale[k] for k in range(5)])
    hyb = np.column_stack([boost_hyb[k].predict(x_va) * scale[k] for k in range(5)]) + tr_resid[va_idx]
    hyb[:, PHI] = wrap(hyb[:, PHI])
    methods["hybridA(tr+xgb)"] = hyb
    methods["nn_part3"] = ref["nn_resid"][va_idx]

    # rotated-frame truth (fastfit_rot + residual; d0/dz/eta/c rotation-invariant)
    fast_rot = d["fast_fit"][va_idx]
    truth_rot = fast_rot + resid[va_idx]

    print(f"\n[{tag}] val n={len(va_idx)}  clean+prompt n={sel.sum()}  (run: {run_name})", flush=True)
    out = {}
    for meth, rr in methods.items():
        pred_rot = fast_rot + rr
        err_d0 = np.abs(pred_rot[:, D0] - truth_rot[:, D0]) * 1e4
        err_dz = np.abs(pred_rot[:, DZ] - truth_rot[:, DZ]) * 10
        err_phi = np.abs(wrap(pred_rot[:, PHI] - truth_rot[:, PHI])) * 1e3
        e = err_d0[sel]
        print(f"{meth:16s}: d0 med={np.median(e):8.2f} p99={np.quantile(e, .99):9.1f} rmse={np.sqrt((e**2).mean()):9.1f} | "
              f"dz med={np.median(err_dz[sel]):6.2f} | phi med={np.median(err_phi[sel]):6.3f} mrad", flush=True)
        e_all = err_d0
        print(f"{'':16s}  all-tracks d0 med={np.median(e_all):8.2f} p99={np.quantile(e_all, .99):9.1f}", flush=True)
        out[meth] = {
            "clean_prompt": {
                "d0_med": float(np.median(e)), "d0_p99": float(np.quantile(e, .99)),
                "d0_rmse": float(np.sqrt((e ** 2).mean())),
                "dz_med": float(np.median(err_dz[sel])),
                "phi_med": float(np.median(err_phi[sel])),
            },
            "all": {
                "d0_med": float(np.median(e_all)),
                "d0_p99": float(np.quantile(e_all, .99)),
            },
        }
    results[tag] = {"tr_run": run_name, "methods": out}


def main():
    ref = np.load(HERE.parent / "xgb_study" / "data.npz")
    results = {}
    d_het = np.load(HERE / "xgb_tr_data.npz")
    eval_methods(d_het, ref, "hetero", results)
    d_mean = np.load(HERE / "xgb_tr_data_mean.npz")
    eval_methods(d_mean, ref, "mean", results)
    # plain XGB is identical across both exports; keep one copy under its own tag
    results["xgb_only"] = {"methods": {"xgb25x3": results["hetero"]["methods"]["xgb25x3"]}}
    (HERE / "xgb_tr_results.json").write_text(json.dumps(results, indent=2))
    print(f"saved {HERE / 'xgb_tr_results.json'}", flush=True)


if __name__ == "__main__":
    main()

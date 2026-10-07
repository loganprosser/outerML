"""Fair comparison of the 3 combined configs on MATCHED splits (clean+prompt),
per band, plus gate behavior with per-sample threshold calibration."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import HeteroTrackNet, rotate_phi_column, wrap_angle_np
from pipeline_full import prepare_full_arrays

ROOT = Path(__file__).resolve().parent.parent
RUNS_COMBINED = ROOT / "runs_combined"
wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))

HIDDEN = (256, 128)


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


def load_model(run_name):
    ck = torch.load(RUNS_COMBINED / run_name / "final.pt",
                    map_location="cpu", weights_only=False)
    model = HeteroTrackNet(35, list(HIDDEN))
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck["standard"]


def predict(model, std, x_full, fast_fit):
    x_std = (x_full - std["x_mean"]) / std["x_std"]
    with torch.no_grad():
        mu, sigma = model(torch.from_numpy(x_std).float())
    mu = mu.numpy() * std["y_std"] + std["y_mean"]
    sig = np.minimum((sigma.numpy() * std["y_std"]), 1e6)
    return fast_fit + mu, sig


def main():
    # eval sets
    muon = prepare_full_arrays(ROOT / "data/filtered_particles_noEta.csv",
                               cache_path=ROOT / "data/fastfit_cache_noeta.npz")
    n = muon["n_used"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    muon_val = np.sort(perm[:int(n * 0.2)])

    def load_new(name):
        nd = np.load(ROOT / f"newdata/{name}_arrays.npz")
        arr = {k: nd[k] for k in nd.files}
        arr["x_full"] = arr["x"]
        arr["fast_fit"] = rotate_phi_column(arr["fast_fit_raw"],
                                            arr["rotation_angles"])
        return arr

    ttbar = load_new("ttbar")
    pion = load_new("6pion")
    r = np.random.default_rng(42)
    p = r.permutation(len(ttbar["residual"]))
    ttbar_val = np.sort(p[:int(len(ttbar["residual"]) * 0.2)])

    eval_sets = []
    muon_kink = z_kink_flag(muon["x_full"])
    eval_sets.append(("muon_holdout", muon, muon_val, muon_kink[muon_val]))
    tt_kink = z_kink_flag(ttbar["x_full"])
    eval_sets.append(("ttbar_val", ttbar, ttbar_val, tt_kink[ttbar_val]))
    pi_kink = z_kink_flag(pion["x_full"])
    eval_sets.append(("pion_all", pion, np.arange(len(pion["residual"])),
                      pi_kink))

    results = {}
    for run_name in ("muon_only", "muon_ttbar", "muon_pion_ttbar",
                     "muon_new_clean"):
        model, std = load_model(run_name)
        results[run_name] = {}
        for set_name, arr, idx, kink in eval_sets:
            sub = {k: arr[k][idx] for k in ("x_full", "fast_fit", "y_truth_raw",
                                            "fast_fit_raw")}
            pred_rot, sig = predict(model, std, sub["x_full"], sub["fast_fit"])
            t = sub["y_truth_raw"]
            err = pred_rot[:, 3] - t[:, 3]      # d0 rotation-invariant
            eta = np.abs(t[:, 1])
            prompt = np.abs(t[:, 3]) < 0.01
            clean = ~kink
            rec = {}
            for split_name, sel in [("clean_prompt", clean & prompt),
                                    ("all", np.ones(len(t), bool))]:
                if sel.sum() == 0:
                    continue
                e = np.abs(err[sel]) * 1e4
                s = sig[sel, 3] * 1e4
                gate25 = s > 25.0
                # percentile-calibrated gate: flag top 5% sigma within the split
                thr5 = np.quantile(s, 0.95)
                gate5 = s > thr5
                bands = {}
                for bname, lo, hi in [("barrel", 0, 0.9), ("transition", 0.9, 2.2),
                                      ("endcap", 2.2, 9.9), ("overall", 0, 9.9)]:
                    b = sel & (eta >= lo) & (eta < hi)
                    if b.sum() < 10:
                        continue
                    eb = np.abs(err[b]) * 1e4
                    bands[bname] = {"n": int(b.sum()),
                                    "med": float(np.median(eb)),
                                    "p99": float(np.quantile(eb, .99))}
                rec[split_name] = {
                    "n": int(sel.sum()),
                    "med_um": float(np.median(e)),
                    "p99_um": float(np.quantile(e, .99)),
                    "rmse_um": float(np.sqrt(np.mean(e ** 2))),
                    "gate25_flag_pct": float(gate25.mean() * 100),
                    "gate25_kept_rmse": float(np.sqrt(np.mean(e[~gate25] ** 2))) if (~gate25).any() else None,
                    "gate25_flagged_med": float(np.median(e[gate25])) if gate25.any() else None,
                    "gate5_flagged_med": float(np.median(e[gate5])) if gate5.any() else None,
                    "gate5_kept_p99": float(np.quantile(e[~gate5], .99)) if (~gate5).any() else None,
                    "bands": bands,
                }
            results[run_name][set_name] = rec
            cp = rec.get("clean_prompt", {})
            al = rec.get("all", {})
            print(f"[{run_name:18s} | {set_name:12s}] clean_prompt n={cp.get('n',0):6d} "
                  f"med={cp.get('med_um',0):6.1f} p99={cp.get('p99_um',0):8.1f} | "
                  f"all rmse={al.get('rmse_um',0):9.1f} med={al.get('med_um',0):6.1f}", flush=True)

    out = ROOT / "runs_combined" / "config_comparison.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()

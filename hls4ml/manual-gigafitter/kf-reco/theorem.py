"""kf-reco: theorem check. The improved Kalman filter with process noise off = the converged hit-error-weighted fit (gf.py fit 2 with many Gauss-Newton steps), per track.
Compares estimate (report units) and predicted sigma (report units, gf.sigmas) on test_disp (all 12,126 tracks and the 'ok' ones: gf.cache criteria) -> theorem.json"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

import gf
import kfr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
KEYS = ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")
_D = {}


def work(a):
    i0, i1 = a
    torch.set_num_threads(1)
    b = {k: torch.tensor(_D[k][i0:i1], dtype=gf.f64) for k in KEYS}
    o = {}
    with torch.no_grad():
        gf.N_GN = 2
        p, C, _, _ = gf.plain(b)
        o["fit2"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        good = (gf.seed(b["h"], b["mk"])[0][:, 0].abs() < 0.01) & (p[:, 2].abs() < 3) & (p[:, 3].abs() < 50)
        o["ok"] = good.numpy()
        gf.N_GN = 30
        p, C, _, _ = gf.plain(b)
        o["conv"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        for nl in (1, 2, 3, 5, 10, 30):
            p, C = kfr.filt(b, "improved", n_lin=nl, pn=False)
            o[f"kf{nl}"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        for sc in (10.0, 100.0):  # weaker prior
            p, C = kfr.filt(b, "improved", n_lin=30, pn=False, scale=sc)
            o[f"kf30_prior{sc:g}"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        p, C = kfr.filt(b, "improved", n_lin=10, pn=True)
        o["kf10_pn"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
    return o


def stat(d):
    d = d[np.isfinite(d)]
    return dict(max=float(np.abs(d).max()), p99=float(np.percentile(np.abs(d), 99)), median=float(np.median(np.abs(d))), n=int(len(d)))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "test_disp"
    t0 = time.time()
    D = np.load(f"{DATA}/{name}.npz", allow_pickle=False)
    _D.update({k: D[k] for k in KEYS})
    N = len(_D["mk"])
    with Pool(int(os.environ.get("RK_PROCS", 40))) as p:
        res = p.map(work, [(i, min(i + 256, N)) for i in range(0, N, 256)], chunksize=1)
    cat = lambda k, j: np.concatenate([r[k][j] for r in res])
    ok = np.concatenate([r["ok"] for r in res])
    out = dict(set=name, n_tracks=N, n_ok=int(ok.sum()), units=dict(d0="um", z0="mm", phi="mrad", pt="% of pT", eta="1e-4"), seconds=time.time() - t0)
    pairs = [("conv", k) for k in ("kf1", "kf2", "kf3", "kf5", "kf10", "kf30", "kf30_prior10", "kf30_prior100")] + [("fit2", "kf30"), ("fit2", "kf30_prior100"), ("fit2", "kf2"), ("fit2", "conv"), ("conv", "kf10_pn")]
    for ref, k in pairs:
        for sel, m in (("all", np.ones(N, bool)), ("ok", ok)):
            r = {}
            for i, t in enumerate(gf.PAR):
                es, sg = cat(ref, 0)[m][:, i], cat(ref, 1)[m][:, i]
                ek, sk = cat(k, 0)[m][:, i], cat(k, 1)[m][:, i]
                r[t] = dict(estimate_diff=stat(ek - es), sigma_diff=stat(sk - sg), sigma_rel_diff=stat((sk - sg) / sg), estimate_diff_in_sigma=stat((ek - es) / sg))
            out[f"{k} vs {ref} [{sel}]"] = r
    json.dump(out, open(f"{HERE}/theorem_{name}.json", "w"), indent=1)
    print(json.dumps({k: {t: (v[t]["sigma_diff"]["max"], v[t]["sigma_diff"]["p99"]) for t in v} for k, v in out.items() if isinstance(v, dict) and "[ok]" in k}, indent=0))
    print(f"{time.time() - t0:.0f} s")

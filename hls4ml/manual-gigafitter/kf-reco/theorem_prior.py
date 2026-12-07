"""kf-reco: prior-scale dependence of the theorem check. Improved KF, process noise off, n linearisations, prior sd x scale, vs the converged fit (n Gauss-Newton steps), 'ok' tracks of test_disp
(gf.cache criteria). scale 1, 10, 100 (n = 30) and 1000 (n = 50, as the verifier's re-run) -> theorem_prior.json"""
import json, os, sys
import numpy as np, torch
from multiprocessing import Pool
import gf, kfr
HERE = os.path.dirname(os.path.abspath(__file__)); GF = os.path.dirname(HERE)
KEYS = ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")
D = dict(np.load(f"{GF}/data/test_disp.npz")); N = len(D["mk"])
CFG = ((1, 30), (10, 30), (100, 30), (1000, 30), (1000, 50), (1000, 100))
def work(a):
    i0, i1 = a; torch.set_num_threads(1)
    b = {k: torch.tensor(D[k][i0:i1], dtype=gf.f64) for k in KEYS}; o = {}
    with torch.no_grad():
        gf.N_GN = 2; p, C, _, _ = gf.plain(b)
        o["ok"] = ((gf.seed(b["h"], b["mk"])[0][:, 0].abs() < 0.01) & (p[:, 2].abs() < 3) & (p[:, 3].abs() < 50)).numpy()
        for n in sorted({c[1] for c in CFG}):
            gf.N_GN = n; p, C, _, _ = gf.plain(b); o[f"conv{n}"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        for sc, n in CFG:
            p, C = kfr.filt(b, "improved", n_lin=n, pn=False, scale=float(sc)); o[f"kf s{sc} n{n}"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
    return o
if __name__ == "__main__":
    with Pool(40) as pl: R = pl.map(work, [(i, min(i + 256, N)) for i in range(0, N, 256)], chunksize=1)
    cat = lambda k, j: np.concatenate([r[k][j] for r in R]); ok = np.concatenate([r["ok"] for r in R])
    out = dict(set="test_disp", n_tracks=N, n_ok=int(ok.sum()))
    for sc, n in CFG:
        ea, sa, eb, sb = cat(f"conv{n}", 0)[ok], cat(f"conv{n}", 1)[ok], cat(f"kf s{sc} n{n}", 0)[ok], cat(f"kf s{sc} n{n}", 1)[ok]
        rel, est = np.abs(sb - sa) / sa, np.abs(eb - ea) / sa
        f = lambda x, q: float(np.nanpercentile(x, q))
        out[f"prior x{sc}, {n} linearisations vs {n} GN steps"] = {t: dict(sigma_rel_max=float(np.nanmax(rel[:, i])), sigma_rel_p99=f(rel[:, i], 99), n_sigma_rel_gt_1e3=int((rel[:, i] > 1e-3).sum()),
                       est_in_sigma_max=float(np.nanmax(est[:, i])), est_in_sigma_p99=f(est[:, i], 99)) for i, t in enumerate(gf.PAR)}
    json.dump(out, open(f"{HERE}/theorem_prior.json", "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict): print(k); [print("  ", t, {a: float(f"{b:.3g}") for a, b in x.items()}) for t, x in v.items()]

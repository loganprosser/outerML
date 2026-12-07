"""verifier: re-run plain parity (full test sets), filter determinism and the theorem on a subset of test_disp"""
import json, os, sys, numpy as np, torch
from multiprocessing import Pool
import gf, kfr
from rows import ROWS
HERE = os.path.dirname(os.path.abspath(__file__)); KR = os.path.dirname(HERE); GF = os.path.dirname(KR)
KEYS = ("h", "mk", "U", "lam", "radl", "d0", "z0", "c_t", "eta_t", "phi_t", "rot")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
D = dict(np.load(f"{GF}/data/test_disp.npz"))
def work(a):
    i0, i1 = a; torch.set_num_threads(1)
    b = {k: torch.tensor(D[k][i0:i1], dtype=gf.f64) for k in KEYS}
    o = {}
    with torch.no_grad():
        gf.N_GN = 2; p, C, _, _ = gf.plain(b); o["fit2"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        o["ok"] = ((gf.seed(b["h"], b["mk"])[0][:, 0].abs() < 0.01) & (p[:, 2].abs() < 3) & (p[:, 3].abs() < 50)).numpy()
        gf.N_GN = 50; p, C, _, _ = gf.plain(b); o["conv50"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        p, C = kfr.filt(b, "improved", n_lin=50, pn=False, scale=1000.0); o["kf50_p1000"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        p, C = kfr.filt(b, "improved", n_lin=2, pn=False); o["kf2"] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
        for r in ("O5", "I2"):
            p, C = kfr.filt(b, **ROWS[r]); o[r] = (gf.errors(p, b).numpy(), gf.sigmas(p, C).numpy())
    return o
if __name__ == "__main__":
    with Pool(16) as pl:
        R = pl.map(work, [(i, min(i + 256, N)) for i in range(0, N, 256)])
    cat = lambda k, j: np.concatenate([r[k][j] for r in R]); ok = np.concatenate([r["ok"] for r in R])
    out = dict(N=N, n_ok=int(ok.sum()))
    O = np.load(f"{KR}/out/test_disp.npz")
    for r in ("O5", "I2"):
        out[f"determinism {r} max|err-stored|"] = np.nanmax(np.abs(cat(r, 0) - O[r + "_err"][:N]), 0).tolist()
    pl0 = {t: np.load(f"{GF}/runs/0_{t}_16x16_lr0.003_s1.npz")["test_e"][:N] for t in ("d0", "phi", "pt", "eta")}
    out["parity fit2 vs runs/0 max|diff|"] = {t: float(np.nanmax(np.abs(cat("fit2", 0)[:, gf.PAR.index(t)] - pl0[t]))) for t in pl0}
    for a, b in (("conv50", "kf50_p1000"), ("fit2", "kf2"), ("conv50", "fit2")):
        ea, sa = cat(a, 0)[ok], cat(a, 1)[ok]; eb, sb = cat(b, 0)[ok], cat(b, 1)[ok]
        rel = np.abs(sb - sa) / sa; est = np.abs(eb - ea) / sa
        out[f"{b} vs {a}"] = {t: dict(sig_rel_max=float(np.nanmax(rel[:, i])), sig_rel_p99=float(np.nanpercentile(rel[:, i], 99)), n_sig_rel_gt_1e3=int((rel[:, i] > 1e-3).sum()),
                                     est_sig_max=float(np.nanmax(est[:, i])), est_sig_p99=float(np.nanpercentile(est[:, i], 99))) for i, t in enumerate(gf.PAR)}
    print(json.dumps(out, indent=1)); json.dump(out, open(f"{HERE}/v2.json", "w"), indent=1)

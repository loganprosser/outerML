"""C: W refit on the 12,126 test tracks (prompt), four variants with the same tracks:
  1  kept hits (baseline)
  2  + every same-layer other-module hit (reco-overlap category (a)) as an ordinary Gaussian hit  [reproduces reco-overlap]
  3a coarse-class pairs: the kept hit becomes the box-intersection pseudo-measurement (centre of the intersection, sigma_coarse = width/sqrt12,
     precise axes as before) and the extra hit keeps only its precise axis; precise-class extras are added as in 2
  3b the same for every cat-(a) extra, whatever the overlap direction
  3b+ 3b with the intersection widened by DELTA cm on each side (sensitivity)
Pair class (coarse/precise) = module geometry of analysis_a.py (|D_u|/L_mod > |D_v|/W_mod). Failed/empty intersections fall back to variant 2 for that hit.
Run from outerML: PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-edges RS_PROCS=24 ../venv/bin/python hls4ml/reco/reco-edges/run_c.py"""
import json, os
from multiprocessing import Pool
import numpy as np
import ed, core

fits = core.fits
H = ed.load()
G = dict(np.load(ed.HERE / "pairs_geo.npz", allow_pickle=True))
R = dict(np.load(ed.HERE.parent / "reco-hits" / "reco_hits.npz"))
nh = (R["reco"][:, :, 0] != -999).sum(1)
test_rows = np.flatnonzero(nh >= 3)[np.load(ed.HERE.parent.parent / "hits-signal" / "data" / "split.npz")["test"]]
ok = ~np.isnan(H["reco"][:, 0])
U, V, N, LL, WW = ed.frame(np.nan_to_num(H["cov"], nan=1e-8))
coarse_of = {int(j): bool(c) for j, c in zip(G["J"], G["coarse"])}
start = np.searchsorted(H["trk"], np.arange(len(nh) + 1))
BIG, FLOOR, DELTA = 50.0 ** 2, 0.02, 0.05
VARS = ["1 kept", "2 + overlap hits (Gaussian)", "3a coarse pairs: box", "3b all pairs: box", "3b+ all pairs: box, +0.5 mm margin", "3a-2S coarse pairs on 2S modules: box", "3a-PS coarse pairs on PS modules: box"]


def cov_of(r):
    return fits.cov3(H["cov"][r])


def one(trk):
    rows = np.arange(start[trk], start[trk + 1])
    kept = [r for r in rows if H["kind"][r] == 0 and ok[r]]
    ext = {}
    for r in rows:
        if H["kind"][r] == 1 and H["cat"][r] == 0 and ok[r]:
            ext.setdefault(int(H["slot"][r]), []).append(r)
    kept = [r for r in kept]
    hk = H["reco"][kept].astype(float)
    Ck = np.array([cov_of(r) for r in kept])
    try:
        _, t = core.wfit_tangent(hk, Ck)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None
    out = {}
    stat = dict(has_coarse=0, has_coarse_2S=0, nbox=0, nempty=0)
    for v in VARS:
        hits, covs = [], []
        for k, r in enumerate(kept):
            ex = [e for e in ext.get(int(H["slot"][r]), [])]
            h_i, C_i = H["reco"][r].astype(float), cov_of(r)
            if v == VARS[0] or not ex:
                hits.append(h_i), covs.append(C_i)
                continue
            if v == VARS[1]:
                hits.append(h_i), covs.append(C_i)
                for e in ex:
                    hits.append(H["reco"][e].astype(float)), covs.append(cov_of(e))
                continue
            use = [e for e in ex if (v not in (VARS[2], VARS[5], VARS[6]) or coarse_of[e]) and (v != VARS[5] or LL[r] > 1) and (v != VARS[6] or LL[r] < 1)]
            d = DELTA if v == VARS[4] else 0.0
            lo, hi = -LL[r] / 2 - d, LL[r] / 2 + d
            good = []
            for e in use:
                a, b, _, _ = core.interval(H["reco"][r], U[r], N[r], LL[r], H["reco"][e], U[e], N[e], LL[e], t[k])
                if b + d < a - d:
                    continue
                lo, hi, good = max(lo, a - d), min(hi, b + d), good + [e]
            if lo > hi:
                good, lo, hi = [], -LL[r] / 2 - d, LL[r] / 2 + d
            w = max(hi - lo, FLOOR)
            if good:
                u = U[r]
                hits.append(h_i + 0.5 * (lo + hi) * u), covs.append(C_i + (w ** 2 / 12 - LL[r] ** 2 / 12) * np.outer(u, u))
                for e in good:
                    hits.append(H["reco"][e].astype(float)), covs.append(cov_of(e) + (BIG - LL[e] ** 2 / 12) * np.outer(U[e], U[e]))
            else:
                hits.append(h_i), covs.append(C_i)
            for e in ex:  # extras not used in the box are ordinary Gaussian hits
                if e not in good:
                    hits.append(H["reco"][e].astype(float)), covs.append(cov_of(e))
        try:
            (pw, _), _ = fits.fit_wg(np.array(hits), np.array(covs), np.zeros(len(hits)), mat=0.0)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pw = np.full(5, np.nan)
        out[v] = pw
    for k, r in enumerate(kept):
        for e in ext.get(int(H["slot"][r]), []):
            if coarse_of[e]:
                stat["has_coarse"] = 1
                stat["has_coarse_2S"] |= int(LL[r] > 1 or LL[e] > 1)
    return out, stat


if __name__ == "__main__":
    with Pool(int(os.environ.get("RS_PROCS", 24))) as pool:
        res = pool.map(one, [int(t) for t in test_rows], chunksize=32)
    fail0 = [i for i, r in enumerate(res) if r is None]
    print("tracks failing the tangent fit:", len(fail0))
    P = {v: np.array([r[0][v] if r else np.full(5, np.nan) for r in res]) for v in VARS}
    S = {k: np.array([r[1][k] if r else 0 for r in res]) for k in ("has_coarse", "has_coarse_2S")}
    truth = R["truth"][test_rows].astype(float)
    good = ~np.any([np.isnan(P[v]).any(1) for v in VARS], axis=0)
    s68 = lambda x: float(np.diff(np.percentile(x, [15.87, 84.13]))[0] / 2)

    def err(p):
        return {"d0 [um]": 1e4 * (p[:, 3] - truth[:, 3]), "z0 [mm]": 10 * (p[:, 4] - truth[:, 4]), "phi [mrad]": 1e3 * fits.wrap_angle_np(p[:, 2] - truth[:, 2]),
                "pT [% of true pT]": 100 * (np.abs(truth[:, 0] / p[:, 0]) - 1), "eta [1e-4]": 1e4 * (p[:, 1] - truth[:, 1])}
    bar = np.abs(truth[:, 1]) < 0.9
    hc, h2 = S["has_coarse"] > 0, S["has_coarse_2S"] > 0
    subsets = {"all": good, "barrel |eta|<0.9": good & bar, "tracks with a coarse-direction overlap": good & hc, "same, barrel": good & hc & bar,
               "same, with a 2S module in the pair": good & h2, "tracks with a coarse-direction overlap, endcap |eta|>=0.9": good & hc & ~bar}
    out = {"n_tracks": {k: int(m.sum()) for k, m in subsets.items()}, "failed_any_variant": int((~good).sum()), "fits": {}}
    for v in VARS:
        e = err(P[v])
        out["fits"][v] = {s: {p: s68(e[p][m]) for p in e} for s, m in subsets.items()}
    for s, m in subsets.items():
        print(s, int(m.sum()))
        for v in VARS:
            print("  %-38s" % v, {p: round(x, 3) for p, x in out["fits"][v][s].items()})
    json.dump(out, open(ed.HERE / "run_c.json", "w"), indent=1)
    np.savez_compressed(ed.HERE / "run_c_params.npz", **{f"p{i}": P[v] for i, v in enumerate(VARS)}, truth=truth, good=good)

"""Two classical ideas on the test tracks, with the hit-error-weighted fit W of fits.py (its scattering version G changes nothing on reco hits):
  W2 : both sensors of each module (extract_upper.py): two measurements per module instead of the lower sensor only (a step toward stubs)
  WR : outlier-robust W: with >= 5 hits, refit without each hit in turn and drop the one whose removal lowers chi2 the most, if by > 9 + 2
Prints the 1σ resolution of FastFit, W, W2, WR per parameter (train.py's targets) and the fraction of tracks WR changes.
Writes reco-study/extras.json.

Run on lnx4555 from outerML (as fits.py):
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64 \
    ../venv/bin/python hls4ml/reco/reco-study/extras.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fits as FT

HERE = Path(__file__).resolve().parent
hs, GROUPS = FT.hs, FT.GROUPS
CUT = 11.0  # chi2 drop for removing one hit (2 measured coordinates): 9 + 2


def w_fit(hits, C):
    """W (no scattering): FastFit-convention params and chi2"""
    (pw, _), chi = FT.fit_wg(hits, C, np.zeros(len(hits)), mat=0)
    return pw, chi[0] * max(2 * len(hits) - 5, 1)


def one(job):
    row, truth, delta, mirror, cov, radl, up, upcov = job
    slots = [k for k, g in enumerate(GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[GROUPS[k]["x"]], row[GROUPS[k]["y"]], row[GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    C = np.array([FT.cov3(cov[k]) for k in slots])
    us = [k for k in slots if up[k, 0] != -999]
    both = np.r_[hits, up[us]]
    Cb = np.r_[C, np.array([FT.cov3(upcov[k]) for k in us]).reshape(-1, 3, 3)]
    assert not mirror
    if delta:  # one displacement for all hits of the track (hits-signal's re-propagation is per hit)
        both = hs.repropagate(both, np.array(truth, dtype=np.float64), delta)[0]
        hits = both[:len(hits)]
    order = np.argsort(np.linalg.norm(both, axis=1))  # along the track
    ff = FT.fit_helix_xyz_pca_linearized(hits).astype(np.float64)
    out = np.full(16, np.nan)
    try:
        pw, chi = w_fit(hits, C)
        out[:5] = FT.offsets(pw, ff)
        out[5:10] = FT.offsets(w_fit(both[order], Cb[order])[0], ff)
        best, drop = pw, 0.0
        if len(hits) >= 5:
            loo = [w_fit(np.delete(hits, i, 0), np.delete(C, i, 0)) for i in range(len(hits))]
            i = int(np.argmin([c for _, c in loo]))
            if chi - loo[i][1] > CUT:
                best, drop = loo[i][0], 1.0
        out[10:15], out[15] = FT.offsets(best, ff), drop
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out


def main():
    U = np.load(HERE.parent / "stubs" / "upper_hits.npz")
    R = np.load(HERE.parent / "reco-hits" / "reco_hits.npz")
    assert np.allclose(U["truth"], R["truth"])  # same tracks, same order
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    up, upcov = U["reco"][nh >= 3], U["cov"][nh >= 3]
    snn = FT.D.module("snn_train", HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    T = FT.module("fc_train", FT.FC / "train.py")
    s68 = lambda v: float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2)
    res = {}
    for name, J in FT.jobs(["test_prompt", "test_disp"]).items():
        with Pool(int(FT.os.environ.get("RS_PROCS", 60))) as pool:
            new = np.array(pool.map(one, [j + (up[i], upcov[i]) for j, i in zip(J, va)], chunksize=32))
        d = dict(np.load(FT.D.DATA / f"{name}.npz"))
        ok = ~np.isnan(new[:, :15]).any(1)
        b = d["eta"] < 0.9
        res[name] = dict(failed=int((~ok).sum()), robust_changed=float(np.nanmean(new[:, 15])))
        print(f"{name}: failed {res[name]['failed']}, WR drops a hit on {100 * res[name]['robust_changed']:.1f}% of tracks")
        for i, t in enumerate(T.TARGETS):
            y, base = T.target(d, t)[ok], (1e4 * d["X"][ok, 3] if t == "d0" else 0.0)
            off = {"FastFit": 0.0 * y, "W": new[ok, i], "W2": new[ok, 5 + i], "WR": new[ok, 10 + i]}
            # as analyze.py: pT_pred / pT_true - 1 in %, phi in mrad
            e = {k: 100 * ((1 + y / 100) / (1 + o / 100) - 1) if t == "pt" else (base + o - y) * (1e-3 if t == "phi" else 1.0) for k, o in off.items()}
            res[name][t] = {k: dict(all=s68(v), barrel=s68(v[b[ok]]), tail3=float(np.mean(np.abs(v - np.median(v)) > 3 * s68(v))))
                            for k, v in e.items()}
            print(f"  {t:4s} 1σ (barrel) " + " | ".join(f"{k} {r['all']:.3g} ({r['barrel']:.3g})" for k, r in res[name][t].items()), flush=True)
    (HERE / "extras.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

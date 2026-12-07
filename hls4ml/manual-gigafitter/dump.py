"""manual-gigafitter: the reco-hit tracks of deck Steps 4-5 (lower sensor, muon gun) frozen as arrays, so gf.py can run hits -> FastFit seed -> 2 weighted
Gauss-Newton steps in torch. Same rows, mirrors and leak-free displacements as fpga-config/data_reco (reco-study/fits.py jobs()).
Per track, hits sorted along the track (|x|, as lin.py), padded to 6: h [6,3] cm, mk [6], error ellipse of C + EPS as eigen-axes U [6,3,3] (columns: normal,
across the strip, along the strip; each signed so its largest (r, phi, z) component is positive) and variances lam [6,3] cm^2, radl [6];
truth d0, z0 [cm], c_t, eta_t, phi_t (canonical frame: + rot), pt, eta (|eta|), mirror; FastFit X[:, :5] (as data_reco).
Test / hold sets also get lin.py's own numpy fit (seed and 'odr 2 steps', perigee) for gf.py's parity check: p_seed, p_ref.
Run on lnx4555 from outerML (as lin.py):
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study \
    ../venv/bin/python hls4ml/manual-gigafitter/dump.py"""
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fits as FT
import lin as L

HERE = Path(__file__).resolve().parent
NS = 6
NAMES = ("test_prompt", "test_disp", "hold_disp", "train_disp")


def axes(h, C):
    lam, U = np.linalg.eigh(C + FT.EPS * np.eye(3))
    phi = np.arctan2(h[:, 1], h[:, 0])
    B = np.stack([np.stack([np.cos(phi), np.sin(phi), 0 * phi], 1), np.stack([-np.sin(phi), np.cos(phi), 0 * phi], 1), np.tile([0.0, 0, 1], (len(h), 1))], 1)
    loc = np.einsum("nbi,nik->nbk", B, U)  # (r, phi, z) components of each axis
    big = np.take_along_axis(loc, np.abs(loc).argmax(1)[:, None, :], 1)[:, 0]
    return U * np.where(big < 0, -1.0, 1.0)[:, None, :], np.maximum(lam, FT.EPS)


def one(job):
    row, truth, delta, mirror, cov, radl, ref = job
    slots = [k for k, g in enumerate(FT.GROUPS) if row[g["mask"]] > 0.5]
    hits = np.array([[row[FT.GROUPS[k]["x"]], row[FT.GROUPS[k]["y"]], row[FT.GROUPS[k]["z"]]] for k in slots], dtype=np.float64)
    C = np.array([FT.cov3(cov[k]) for k in slots])
    truth = np.array(truth, dtype=np.float64)
    if mirror:  # as fits.one
        hits[:, 2] *= -1
        truth[[1, 4]] *= -1
        C[:, :2, 2] *= -1
        C[:, 2, :2] *= -1
    if delta:
        hits = FT.hs.repropagate(hits, truth, delta)[0]
    o = np.argsort(np.linalg.norm(hits, axis=1))
    H, CH, rl = hits[o], C[o], np.asarray(radl)[slots][o]
    U, lam = axes(H, CH)
    n = len(H)
    out = dict(h=np.zeros((NS, 3)), mk=np.zeros(NS), U=np.tile(np.eye(3), (NS, 1, 1)), lam=np.ones((NS, 3)), radl=np.zeros(NS),
               rot=-np.arctan2(hits[0, 1], hits[0, 0]))  # phi_t is in hits-signal's canonical frame: first hit (slot order) at phi = 0
    out["h"][:n], out["mk"][:n], out["U"][:n], out["lam"][:n], out["radl"][:n] = H, 1, U, lam, rl
    if ref:
        p0 = L.seed(hits)  # lin.py: the seed from the lower hits in slot order
        out["p_seed"] = p0
        try:
            out["p_ref"] = L.fit_odr(H, CH, p0, 2, False)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            out["p_ref"] = np.full(5, np.nan)
        out["ff_ref"] = FT.F3.params(H, *FT.F3.from_perigee(out["p_ref"])) if np.isfinite(out["p_ref"]).all() else np.full(5, np.nan)
    return out


def main():
    (HERE / "data").mkdir(exist_ok=True)
    for name, J in FT.jobs(list(NAMES)).items():
        d = dict(np.load(FT.D.DATA / f"{name}.npz"))
        assert len(J) == len(d["X"]), name
        ref = name != "train_disp"
        with Pool(int(os.environ.get("RS_PROCS", 48))) as pool:
            res = pool.map(one, [j + (ref,) for j in J], chunksize=256)
        out = {k: np.array([r[k] for r in res], dtype=np.float32 if k in ("h", "U", "lam", "radl", "mk") else np.float64) for k in res[0]}
        out["h"] = np.array([r["h"] for r in res], dtype=np.float64)  # positions in float64: the Kasa circle needs it
        out.update(d0=d["d0"], z0=d["z0"], c_t=d["c_t"], eta_t=d["eta_t"], phi_t=d["phi_t"], pt=d["pt"], eta=d["eta"], ff=d["X"][:, :5],
                   mirror=np.array([j[3] for j in J], bool))
        if ref:
            ok = np.isfinite(out["ff_ref"]).all(1)
            print(name, "lin.py fit failed", int((~ok).sum()), flush=True)
        np.savez(HERE / "data" / f"{name}.npz", **out)
        print(name, len(J), "rows, hits/track", float(out["mk"].sum(1).mean()), flush=True)


if __name__ == "__main__":
    main()

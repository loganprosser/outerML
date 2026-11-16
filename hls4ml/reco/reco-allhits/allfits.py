"""Fits of the reco-hit track with more hits per track, on the 12,126 test tracks, test_prompt and test_disp (reco-study's displacement), per variant:
  kept | +a | +b | +b one per layer/disk | +a+b      (hits from hits_table.npz; lower sensor, first reco candidate, stated 3x3 errors)
  W        : fitlib.wfit (hit-error weighted helix, stated errors, mat=0)
  R        : fitlib.robust (drop the hit whose removal lowers chi2 by more than 11, >= 5 hits)
  crlb     : fitlib.wfit's predicted 1 sigma at the simhit positions (both) and with Highland kinks (ms), as reco-hitmodel/crlb.py but stated errors
Errors are scored in the units and with the targets of reco-improve/evaluate.py (offsets from FastFit against fpga-config/train.py targets).
Run on lnx4555 from outerML (48 procs max):
  FC_DATA=data_reco FC_HITS_CSV=$PWD/hls4ml/reco/reco-hits/filtered_particles_reco.csv PYTHONPATH=small-NN:small-NN/z0d0_64x64:hls4ml/reco/reco-study:hls4ml/reco/reco-improve \
    RS_PROCS=48 ../venv/bin/python hls4ml/reco/reco-allhits/allfits.py"""
import os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

os.environ.setdefault("FC_DATA", "data_reco")
HERE = Path(__file__).resolve().parent
import fits as FT
import fitlib as FL

hs = FT.hs
VARS = ("kept", "+a", "+b", "+b 1/layer", "+a+b")
A = dict(np.load(HERE / "hits_table.npz"))
R = dict(np.load(HERE.parent / "reco-hits" / "reco_hits.npz"))
order = np.argsort(A["trk"], kind="stable")
starts = np.searchsorted(A["trk"][order], np.arange(len(R["truth"]) + 1))
KEY = A["subdet"] * 10000 + A["layer"] * 10 + A["side"]


def gsigma(hits, C, radl):
    """predicted 1 sigma of the W + Highland-kink fit at its solution (reco-limits/limits.py)"""
    w, S, A_ = FL._w(hits, C)
    n, q = len(hits), w.x
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    th = FT.theta0(radl[:-1], hits[:-1, 2], pt * np.sqrt(1 + q[4] ** 2), q[4])
    white = lambda x: np.einsum("nij,nj->ni", A_, hits - FT.traj(x[:5], x[5:5 + n], x[5 + n:].reshape(-1, 2))).ravel()
    xs = np.r_[S, np.repeat(th, 2)]
    g = least_squares(lambda x: np.r_[white(x), x[5 + n:] / np.repeat(th, 2)], np.r_[q, np.zeros(2 * (n - 1))], method="lm", x_scale=xs, xtol=1e-12, ftol=1e-12)
    JS = g.jac * xs
    return FL.sigma(hits, g.x[:5], (xs[:, None] * np.linalg.pinv(JS.T @ JS) * xs[None, :])[:5, :5])


def select(trk):
    """variant -> table indices (kept first, in table order)"""
    idx = order[starts[trk]:starts[trk + 1]]
    idx = idx[A["hasreco"][idx]]
    kind = A["kind"][idx]
    K = idx[kind == 0]
    seen = set(KEY[K]); b1 = []
    for i in idx[kind == 2]:
        if KEY[i] not in seen:
            seen.add(KEY[i]); b1.append(i)
    return {"kept": K, "+a": idx[(kind == 0) | (kind == 1)], "+b": idx[(kind == 0) | (kind == 2)], "+b 1/layer": np.r_[K, b1].astype(int),
            "+a+b": idx[kind <= 2]}


def one(job):
    trk, truth, delta, mirror = job
    truth = np.array(truth, dtype=np.float64)
    sel = select(trk)
    kslots = np.flatnonzero(R["reco"][trk][:, 0] != -999)
    ffh = R["reco"][trk][kslots].astype(np.float64)

    def frame(H, C):
        H, C = H.copy(), C.copy()
        t = truth.copy()
        if mirror:
            H[:, 2] *= -1; t[[1, 4]] *= -1; C[:, :2, 2] *= -1; C[:, 2, :2] *= -1
        if delta:
            H = hs.repropagate(H, t, delta)[0]
        return H, C

    ffh, _ = frame(ffh, np.zeros((len(ffh), 3, 3)))
    ff = FT.fit_helix_xyz_pca_linearized(ffh).astype(np.float64)
    out = {v: dict(w=np.full(5, np.nan), r=np.full(5, np.nan), drop=-2, n=0, cb=np.full(5, np.nan), cm=np.full(5, np.nan), sw=np.full(5, np.nan)) for v in VARS}
    for v in VARS:
        i = sel[v]
        i = i[np.argsort(np.linalg.norm(A["xyz"][i], axis=1))]
        H0, S0 = A["xyz"][i].astype(np.float64), A["sim"][i].astype(np.float64)
        C0 = np.array([FT.cov3(c) for c in A["cov"][i]])
        H, C = frame(H0, C0)
        S, _ = frame(S0, C0)
        rl = np.nan_to_num(A["radl"][i], nan=0.04)
        o = out[v]; o["n"] = len(i)
        try:
            w = FL.wfit(H, C)
            o["w"] = FT.offsets(w[0], ff)
            rr = FL.robust(H, C, out=w)
            o["r"], o["drop"] = FT.offsets(rr[0], ff), rr[4]
            o["sw"] = w[3]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
        try:
            o["cb"] = FL.wfit(S, C)[3]
            o["cm"] = gsigma(S, C, rl)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    return out, ff


def main():
    snn_dir = None
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    test_rows = np.flatnonzero(nh >= 3)[np.load(HERE.parent.parent / "hits-signal" / "data" / "split.npz")["test"]]
    J = FT.jobs(["test_prompt", "test_disp"])
    res = {}
    for name, jj in J.items():
        assert len(jj) == len(test_rows)
        T = np.array([j[1] for j in jj], float); M = np.array([j[3] for j in jj]); D = np.array([j[2] for j in jj], float)
        print(name, "mirror rows", int(M.sum()), "delta rows", int((D != 0).sum()), "truth max diff to reco_hits", np.abs(np.where(M[:, None], T * np.array([1, -1, 1, 1, -1]), T) - R["truth"][test_rows]).max(), flush=True)
        t0 = time.time()
        with Pool(int(os.environ.get("RS_PROCS", 48))) as pool:
            r = pool.map(one, [(int(t), j[1], j[2], j[3]) for t, j in zip(test_rows, jj)], chunksize=32)
        print(name, "fits done in %.0f s" % (time.time() - t0), flush=True)
        d = dict(np.load(FT.D.DATA / f"{name}.npz"))
        ffa = np.array([x[1][[0, 1, 3, 4]] for x in r]); r = [x[0] for x in r]
        assert np.allclose(ffa, d["X"][:, [0, 1, 3, 4]], rtol=1e-6, atol=1e-7), name  # same tracks and kept hits as the datasets
        sv = {}
        for v in VARS:
            for k in ("w", "r", "cb", "cm", "sw"):
                sv[f"{v}|{k}"] = np.array([x[v][k] for x in r])
            sv[f"{v}|n"] = np.array([x[v]["n"] for x in r]); sv[f"{v}|drop"] = np.array([x[v]["drop"] for x in r])
        sv["rows"] = test_rows
        sv["eta_abs"], sv["pt"] = d["eta"], d["pt"]
        for k in ("X", "d0", "z0", "c_t", "eta_t", "phi_t"): sv["d_" + k] = d[k]
        np.savez_compressed(HERE / f"fits_{name}.npz", **sv)
        print(name, {v: int(np.isnan(sv[f"{v}|w"]).any(1).sum()) for v in VARS}, "failed W", flush=True)


if __name__ == "__main__":
    main()

"""Fits of the best reco variants (R2 chosen, FPGA chosen) on the muon test (and training, for the LUT) tracks with what a stub carries.
Modes (per module; lower cluster = full hit in all of them, cluster chosen by chi2 among the lower candidates as reco-improve):
  base : reco-improve's fit itself (both sensors, full hits): reproduction (i), compared track by track with fits_test_disp.npz
  half : (ii)  upper sensor -> pseudo-hit from the bend at half-strip precision (stubs_lib.stub 'half'); no upper cluster -> lower only
  code : (iii) strict: bend windowed and compressed to 3/4 bits (stubs_lib.stub 'code'); no pair in the window or no usable upper cluster -> module dropped
  codeT: (iii) with the Tracklet decode table instead of the group centre
  keep : (iii) but a module without a usable upper cluster keeps its lower hit: only the official window drops modules (headline (iii))
  keepT: keep with the Tracklet decode table
  low  : (iv)  lower sensor only
Output rows as reco-improve/run_fits.py (params 5, offsets from FastFit 5, sigma 5, chi2, ndf, dropped idx), variants R2 chosen / FPGA chosen.
Run on lnx4555 from outerML (see run_emulate.sh).
"""
import itertools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fitlib as FL
import fits as FT
import run_fits as RF
import stubs_lib as SL

HERE = Path(__file__).resolve().parent
RI = RF.HERE
VARS = ("R2 chosen", "FPGA chosen")
MODES = ("base", "half", "code", "codeT", "keep", "keepT", "low")
MIN_MODULES = 3


def jobs(name, every=1):
    """as run_fits.mu_jobs (copied: it does not return the row index) + the module geometry; every > 1 keeps one training row in `every`"""
    H = dict(np.load(RI / "hits_mu.npz"))
    G = np.load(HERE / "geo_mu.npz")["geo"]
    keep = (~np.isnan(H["cand"][:, 0, :, 0, 0])).sum(1) >= 3
    H = {k: v[keep] for k, v in H.items() if k in ("cand", "cov", "sim", "merged")}
    G = G[keep]
    J = FT.D.jobs()
    snn = FT.D.module("snn_train", RF.HERE.parents[2] / "small-NN" / "z0d0_64x64" / "train.py")
    _, _, va, _ = snn.load("direct", "ff_only", cols=[3])
    sp = np.load(RF.hs.OUT / "split.npz")
    i = dict(test_disp=va, train_disp=np.tile(sp["fit"], RF.hs.K))[name]
    rows, T, d, m, _, _ = J[name]
    sel = np.arange(len(i)) if name != "train_disp" else np.sort(np.random.default_rng(0).choice(len(i), RF.N_TRAIN, replace=False))
    sel = sel[::every]
    k = i[sel]
    return [(H["cand"][j], H["cov"][j], H["sim"][j], H["merged"][j], T[a], d[a], m[a], G[j]) for j, a in zip(k, sel)], sel


def options(P, Cv, ent, geo, mode):
    """per module (slot) with a lower cluster: list of options [(hits [n,3], covs [n,3,3])], one per lower candidate, and bookkeeping.
    Per lower candidate: the upper candidates of the same module (stack id) form the pairs; if there is none the stub cannot be emulated
    ('unpaired': no upper cluster extracted, or only one of a neighbouring module); else the pair with the smallest |bend| that passes the window
    (modes code*, keep*) or the smallest |bend| (half) gives the pseudo-hit. Policy: low = lower only; half = pseudo-hit, unpaired -> lower only;
    code/codeT = window + 3/4 bit code, unpaired or outside the window -> module dropped; keep/keepT = same but unpaired -> lower only."""
    idx = {e: i for i, e in enumerate(ent)}
    windowed = mode in ("code", "codeT", "keep", "keepT")
    drop_unpaired = mode in ("code", "codeT")
    decode = "table" if mode in ("codeT", "keepT") else "centre"
    mods, st = [], dict(modules=0, unpaired=0, paired=0, window=0, n_pairs=0, n_pairs_out=0)
    for k in range(6):
        if (0, k) not in idx:
            continue
        lo, up = idx[(0, k)], idx.get((1, k))
        st["modules"] += 1
        opts, paired, any_in = [], False, False
        for a in range(len(P[lo])):
            h, c = [P[lo][a]], [Cv[lo][a]]
            gl, best, bq, has_pair = geo[0, k, a], None, None, False
            if mode != "low" and up is not None:
                for b in range(len(P[up])):
                    if geo[1, k, b][0] >> 2 != gl[0] >> 2:  # not the same module
                        continue
                    has_pair = True
                    s = SL.stub(P[lo][a], Cv[lo][a], P[up][b], gl, "code" if windowed else "half", decode)
                    st["n_pairs"] += 1
                    st["n_pairs_out"] += not s["in_window"]
                    if s["in_window"] and (best is None or abs(s["bend"]) < abs(best["bend"])):
                        best, bq = s, b
            paired |= has_pair
            if best is not None:
                any_in = True
                q = SL.pitch(Cv[lo][a])[0] / 2
                Cp = Cv[up][bq] + q * q / 12 * np.outer(best["u"], best["u"]) + 100.0 * np.outer(best["v"], best["v"])  # quantisation; no independent information along the strip
                h.append(best["pseudo"]), c.append(Cp)
            elif windowed and has_pair:
                continue  # outside the window: no stub
            elif windowed and drop_unpaired:
                continue
            opts.append((np.array(h), np.array(c)))
        st["unpaired"] += (mode != "low") and not paired
        st["paired"] += paired
        st["window"] += paired and not any_in and windowed
        if opts:
            mods.append(opts)
    return mods, st


def assemble(mods, sel):
    H = np.concatenate([m[j][0] for m, j in zip(mods, sel)])
    C = np.concatenate([m[j][1] for m, j in zip(mods, sel)])
    o = np.argsort(np.linalg.norm(H, axis=1))
    return H[o], C[o]


def choose(mods):
    """lowest W chi2 over the ambiguous modules' options (reco-improve fitlib.choose, on whole modules)"""
    amb = [i for i, m in enumerate(mods) if len(m) > 1]
    if not amb:
        return [0] * len(mods)
    k = [len(mods[i]) for i in amb]
    while np.prod(k) > FL.MAX_COMBOS:
        k[int(np.argmax(k))] -= 1
    best, pick = np.inf, None
    for combo in itertools.product(*[range(j) for j in k]):
        sel = [0] * len(mods)
        for i, j in zip(amb, combo):
            sel[i] = j
        try:
            chi = FL.wfit(*assemble(mods, sel))[1]
        except (ValueError, np.linalg.LinAlgError):
            continue
        if chi < best:
            best, pick = chi, sel
    return pick if pick is not None else [0] * len(mods)


def one(arg):
    job, mode = arg
    if mode == "base":  # reco-improve's own per-track function (all variants), the two we need
        o, i = RF.one(job[:7])
        return o[[RF.VARIANTS.index(v) for v in VARS]], np.r_[i[3], i[4], np.zeros(6)]
    P, Cv, S, M, _, low, ff = RF.prepare(job[:7])
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(job[0][s, k, 0, 0])]
    out = np.full((len(VARS), 18), np.nan)
    mods, st = options(P, Cv, ent, job[7], mode)
    info = np.array([st["modules"], st["unpaired"], st["window"], st["paired"], len(mods), np.nan, st["n_pairs"], st["n_pairs_out"]])
    if len(mods) < MIN_MODULES:
        return out, info
    sel = choose(mods)
    H, C = assemble(mods, sel)
    put = lambda v, p, rest: out.__setitem__((VARS.index(v), slice(None)), np.r_[p, FT.offsets(p, ff), rest])
    try:
        w = FL.wfit(H, C)
        r = FL.robust(H, C, out=w)
        put("R2 chosen", r[0], np.r_[r[3], r[1], r[2], r[4]])
        info[5] = len(H)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    try:
        lower = np.array([m[j][0][0] for m, j in zip(mods, sel)])
        put("FPGA chosen", FL.fpga(H, C, lower[np.argsort(np.linalg.norm(lower, axis=1))]), np.full(8, np.nan))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out, info


def run(name, mode, every=1):
    J, sel = jobs(name, every)
    with Pool(int(os.environ.get("RI_PROCS", 8))) as pool:
        res = pool.map(one, [(j, mode) for j in J], chunksize=16)
    out, info = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    np.savez_compressed(HERE / f"fits_{name}_{mode}{os.environ.get('L1_TAG', '')}.npz", out=out, info=info, variants=VARS, rows=sel)
    print(f"{name} {mode}: {len(out):,} tracks, no fit {np.isnan(out[:, 0, 0]).sum()} (R2) {np.isnan(out[:, 1, 0]).sum()} (FPGA); "
          f"modules {info[:, 0].sum():.0f}, unpaired {info[:, 1].sum():.0f}, paired {info[:, 3].sum():.0f}, dropped by window {info[:, 2].sum():.0f}, pairs {info[:, 6].sum():.0f} out {info[:, 7].sum():.0f}", flush=True)


if __name__ == "__main__":
    name, mode, every = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
    run(name, mode, every)

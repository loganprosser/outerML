"""Diagnostic for (ii) ~ (iv) in the barrel. kinds (all: upper cluster of the same module with the smallest |bend|, whole modules as the choice unit,
unpaired module -> lower only, exactly as run_emulate mode 'half'):
  ii : pseudo-hit of mode half (reference, = run_emulate half)
  a  : the REAL upper cluster (its own error matrix), no quantisation
  b  : pseudo-hit with zero quantisation: E + ((Q - E).u) u, same error matrix as the pseudo-hit of (ii)
usage: diag_run.py fit test_disp|train_disp KIND [every]   -> diag_fits_<set>_<kind>.npz
       diag_run.py stats                                     -> diag_stats.json  ((pseudo - real).u distribution and fit pulls, barrel)
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import fitlib as FL
import fits as FT
import run_emulate as RE
import run_fits as RF
import stubs_lib as SL

HERE = RE.HERE


def options(P, Cv, ent, geo, kind, rec=None):
    idx = {e: i for i, e in enumerate(ent)}
    mods = []
    for k in range(6):
        if (0, k) not in idx:
            continue
        lo, up = idx[(0, k)], idx.get((1, k))
        opts = []
        for a in range(len(P[lo])):
            h, c, tag = [P[lo][a]], [Cv[lo][a]], [0]
            gl, best, bq = geo[0, k, a], None, None
            if up is not None:
                for b in range(len(P[up])):
                    if geo[1, k, b][0] >> 2 != gl[0] >> 2:
                        continue
                    s = SL.stub(P[lo][a], Cv[lo][a], P[up][b], gl, "half")
                    if best is None or abs(s["bend"]) < abs(best["bend"]):
                        best, bq = s, b
            if best is not None:
                Q, Pl, Cl = P[up][bq], P[lo][a], Cv[lo][a]
                n, u, v = SL.axes(Cl)
                q = SL.pitch(Cl)[0] / 2
                Cp = Cv[up][bq] + q * q / 12 * np.outer(u, u) + 100.0 * np.outer(v, v)
                if kind == "a":
                    h.append(Q), c.append(Cv[up][bq])
                elif kind == "b":
                    E = Pl * (Q @ n) / (Pl @ n)
                    h.append(E + ((Q - E) @ u) * u), c.append(Cp)
                else:
                    h.append(best["pseudo"]), c.append(Cp)
                tag.append(1)
                if rec is not None:
                    rec.append(((best["pseudo"] - Q) @ u * 1e4, gl[1] == 5, best["ps"]))
            opts.append((np.array(h), np.array(c), tag, gl[1] == 5))
        if opts:
            mods.append(opts)
    return mods


def assemble(mods, sel):
    H = np.concatenate([m[j][0] for m, j in zip(mods, sel)])
    C = np.concatenate([m[j][1] for m, j in zip(mods, sel)])
    T = np.concatenate([m[j][2] for m, j in zip(mods, sel)])
    B = np.concatenate([[m[j][3]] * len(m[j][0]) for m, j in zip(mods, sel)])
    o = np.argsort(np.linalg.norm(H, axis=1))
    return H[o], C[o], T[o], B[o]


def choose(mods):  # RE.choose with the extra tag arrays
    import itertools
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
            chi = FL.wfit(*assemble(mods, sel)[:2])[1]
        except (ValueError, np.linalg.LinAlgError):
            continue
        if chi < best:
            best, pick = chi, sel
    return pick if pick is not None else [0] * len(mods)


def one(arg):
    job, kind, pulls = arg
    P, Cv, S, M, _, low, ff = RF.prepare(job[:7])
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(job[0][s, k, 0, 0])]
    rec = []
    mods = options(P, Cv, ent, job[7], kind, rec)
    out = np.full((2, 18), np.nan)
    if len(mods) < 3:
        return out, rec, []
    sel = choose(mods)
    H, C, T, B = assemble(mods, sel)
    if pulls:
        try:
            w, S5, A = FL._w(H, C)
            r = w.fun.reshape(-1, 3)[:, 1]  # whitened residual along the middle (measuring) axis
            return None, rec, [(float(x), int(t), bool(b)) for x, t, b in zip(r, T, B)]
        except (ValueError, np.linalg.LinAlgError):
            return None, rec, []
    put = lambda i, p, rest: out.__setitem__((i, slice(None)), np.r_[p, FT.offsets(p, ff), rest])
    try:
        w = FL.wfit(H, C)
        r = FL.robust(H, C, out=w)
        put(0, r[0], np.r_[r[3], r[1], r[2], r[4]])
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    try:
        lower = np.array([m[j][0][0] for m, j in zip(mods, sel)])
        put(1, FL.fpga(H, C, lower[np.argsort(np.linalg.norm(lower, axis=1))]), np.full(8, np.nan))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    return out, rec, []


def pool(n):
    return Pool(min(n, 8))


def fit(name, kind, every):
    J, sel = RE.jobs(name, every)
    with pool(8) as p:
        res = p.map(one, [(j, kind, False) for j in J], chunksize=16)
    out = np.array([r[0] for r in res])
    np.savez_compressed(HERE / f"diag_fits_{name}_{kind}.npz", out=out, variants=RE.VARS, rows=sel, info=np.zeros((len(out), 6)))
    print(name, kind, len(out), "no fit", np.isnan(out[:, 0, 0]).sum(), flush=True)


def stats():
    J, sel = RE.jobs("test_disp")
    res = {}
    with pool(8) as p:
        for kind in ("ii", "a", "b"):
            r = p.map(one, [(j, kind, True) for j in J[::4]], chunksize=16)
            pl = [x for a in r for x in a[2]]
            res[kind] = {}
            for lab, tag in (("lower", 0), ("upper/pseudo", 1)):
                v = np.array([x[0] for x in pl if x[1] == tag and x[2]])  # barrel only
                res[kind][lab] = dict(n=len(v), rms=float(np.sqrt((v ** 2).mean())), s68=float(np.diff(np.percentile(v, [15.87, 84.13]))[0] / 2))
            if kind == "ii":
                d = np.array([(x[0], x[1], x[2]) for a in r for x in a[1]])
                for lab, m in (("barrel all", d[:, 1] > 0), ("barrel PS", (d[:, 1] > 0) & (d[:, 2] > 0)), ("barrel 2S", (d[:, 1] > 0) & (d[:, 2] == 0))):
                    v = d[m, 0]
                    res["pseudo_minus_real_u_um"] = res.get("pseudo_minus_real_u_um", {}) | {lab: dict(n=int(len(v)), rms=float(np.sqrt((v ** 2).mean())),
                        mean=float(v.mean()), p16=float(np.percentile(v, 15.87)), p84=float(np.percentile(v, 84.13)), p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)))}
    (HERE / f"diag_stats{os.environ.get('L1_TAG', '')}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats()
    else:
        fit(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)

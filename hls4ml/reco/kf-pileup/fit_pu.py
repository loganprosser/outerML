"""kf-pileup: final pipeline of kf-holistic (run_fits.run_row, common.gfit) on EVERY track of a prep_pu.py npz (genuine, loosely genuine, combinatoric, fake, duplicate).
Per track: rows ROWS (fit parameters FastFit-style c, eta, phi, d0, z0; beam mode for collections 0 and 2, free mode for collection 1), index of the removed stub (original stub order, -1 none),
plus the chi2 of the free scattering-aware fit incl. the bend pseudo-hits (K.gfit chi2: white residuals + kink priors) and ndf = 3 n_lower + 2 n_pseudo - 5.
Usage: fit_pu.py SAMPLE.npz OUT.npz [full=matched|all] [maxevt=N]   env RI_PROCS
full=signal: all rows only for tracks matched (loosely genuine) to a primary-interaction TP; the others get the chi2-only free fit. bg=N: those others only for collections 0,2 and the first N events."""
import os
import sys
from multiprocessing import Pool

import numpy as np

import common as K
import fitlib as FL
import run_fits as RF

import pickle
from pathlib import Path
_ext = Path(__file__).resolve().parent / 'modtab_pu.pkl'
if _ext.exists():  # gun17 table + modules only hit with pileup (ext_modtab.py)
    RF.T = pickle.load(open(_ext, 'rb'))
T = RF.T
ROWS = {"final": RF.R(pre=0.08), "disk x2": RF.R(pre=0.08, rd=2.0), "R1 loo": RF.R(pre=0.08, rem="loo"), "R2 max": RF.R(pre=0.08, rem="max")}


def stubs_of(a):
    return [dict(Pin=a["pin"][i], detId=int(a["det"][i]), bendFE=float(a["bfe"][i]), bendOff=float(a["bof"][i])) for i in range(len(a["det"]))]


def one(a):
    nr = len(ROWS)
    res = np.full((nr, 5), np.nan)
    drop = np.full(nr, -2, int)
    nh = np.zeros(nr, int)
    chi2, ndf = np.nan, 0
    S = stubs_of(a)
    if len(S) < 3 or any(s["detId"] not in T for s in S):
        return res, drop, nh, chi2, ndf, -1
    order = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
    beam = a["coll"] != 1
    try:
        H, C, Rr, si, isps = K.assemble(S, T)
        p, chi2, hchi, _ = K.gfit(H, C, Rr, None, 1.0, 0.08, 8.0)
        ndf = 3 * len(S) + 2 * int(isps.sum()) - 5
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return res, drop, nh, np.nan, 0, 0
    for r, (name, spec) in enumerate(ROWS.items()):
        if not a["full"]:
            break
        try:
            res[r], d, nh[r] = RF.run_row(spec, S, beam, 0.0)
            drop[r] = int(order[d]) if d >= 0 else d
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
            pass
    return res, drop, nh, chi2, ndf, 1


def main(inp, out, full="signal", maxevt=None, bg=None):
    d = np.load(inp)
    d = {k: d[k] for k in d.files}  # NpzFile access re-reads the array each time
    n = len(d["tr_evt"])
    off = d["st_off"]
    sel = d["tr_ns"] >= 3
    if maxevt:
        ue = np.unique(d["tr_evt"])[:maxevt]
        sel &= np.isin(d["tr_evt"], ue)
    ke = lambda e, i: e.astype(np.int64) * (1 << 24) + i.astype(np.int64)
    prim = ke(d["tp_evt"], d["tp_idx"])[d["tp_event"] == 0]
    matched = (d["tr_tpIdx"] >= 0) & np.isin(ke(d["tr_evt"], np.maximum(d["tr_tpIdx"], 0)), prim) if full == "signal" else (d["tr_tpIdx"] >= 0)
    if bg is not None:  # non-signal tracks: only collections 0 and 2, only the first `bg` events (chi2 of the free fit only; cost control)
        ue = np.unique(d["tr_evt"])[:bg]
        sel &= matched | (np.isin(d["tr_evt"], ue) & (d["tr_coll"] != 1))
    idx = np.flatnonzero(sel)

    def gen():
        for i in idx:
            s = slice(off[i], off[i + 1])
            yield dict(pin=d["st_pin"][s], det=d["st_detId"][s], bfe=d["st_bendFE"][s], bof=d["st_bendOff"][s], coll=int(d["tr_coll"][i]), full=(full == "all") or bool(matched[i]))

    with Pool(int(os.environ.get("RI_PROCS", 24))) as p:
        o = p.map(one, gen(), chunksize=32)
    nr = len(ROWS)
    res = np.full((n, nr, 5), np.nan)
    drop = np.full((n, nr), -3, int)
    nh = np.zeros((n, nr), int)
    chi2 = np.full(n, np.nan)
    ndf = np.zeros(n, int)
    ok = np.zeros(n, int)
    for i, (r, dr, h, c, nd, k) in zip(idx, o):
        res[i], drop[i], nh[i], chi2[i], ndf[i], ok[i] = r, dr, h, c, nd, k
    np.savez_compressed(out, res=res, drop=drop, nh=nh, chi2=chi2, ndf=ndf, ok=ok, rows=np.array(list(ROWS)))
    print(inp, "tracks", n, "fitted", int((ok == 1).sum()), "module missing", int((ok == -1).sum()), "fit failed", int((ok == 0).sum()), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    kw = dict(x.split("=") for x in a[2:])
    main(a[0], a[1], kw.get("full", "signal"), int(kw["maxevt"]) if "maxevt" in kw else None, int(kw["bg"]) if "bg" in kw else None)

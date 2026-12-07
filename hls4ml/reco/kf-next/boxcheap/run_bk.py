"""boxcheap part B runs: run_bk.py MODE SPECSET [limit]  MODE test | pu | hold | trainb | trainf (same muons as boxfast run_bf).  Output out/bk_{MODE}_{SPECSET}[_n{limit}].npz res0/res1 [N, len(variants), 5], meta"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import bckf as BK
import bflib as B
import run_bf as RB

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
V = lambda mode, fuse="scalar", **k: dict(mode=mode, fuse=fuse, **k)
Nn = lambda name, mode, fuse="scalar", **k: dict(name=name, mode=mode, fuse=fuse, **k)
SPECSETS = {
    "tuneC": [V("k4c"), V("inline", "5d"), V("inline", "5d+own"), V("pass2", "5d+own"), V("inline", "smean"), V("pass2", "smean"), V("inline", "5d+own", lut=False)],
    "tuneE": [V("k4c")] + [V(m, "5d+own", lutb=l) for m in ("inline", "pass2") for l in (0.25, 0.0625, 0.015625, None)],
    "tuneF": [dict(mode="rts"), dict(mode="rts+ep", lutb=0.25), dict(mode="rts+ep", lutb=0.0625), dict(mode="rts+ep", lutb=None)],
    "tuneG": [dict(mode="rts"), dict(mode="rts+ep", lutb=0.0625), dict(mode="rts+oi", lutb=0.0625), dict(mode="rts+oi", lutb=None), dict(mode="rts+oi", lutb=0.25)],
    "fin": [Nn("B0 improved KF K4c (port)", "k4c"), Nn("B0r K4 RTS (port)", "rts"), Nn("B1 K4 RTS + EP table cavity + outside-in pass (primary)", "rts+oi", lutb=0.0625),
            Nn("B1r K4 RTS + EP table cavity + second RTS pass", "rts+ep", lutb=0.0625), Nn("B2 K4c + inline EP, 5d cavity incl. own module (primary)", "inline", "5d+own", lutb=0.0625),
            Nn("B2p K4c + EP, 5d cavity, extra outside-in pass", "pass2", "5d+own", lutb=0.0625)],
    "tuneB": [V("k4c"), V("inline", "scalar"), V("inline", "5d"), V("pass2", "scalar"), V("pass2", "5d"), V("inline", "scalar", lut=False)],
}


TABC = {0: {}, 1: {}}


def ctab_of(S, Hh, Ch, Rh, si, c):
    """cavity-table value per real hit (boxfast cavtab_{c}.json, lookup as bclib.run / bflib.fit_all)"""
    o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
    cl = RB.cls_of(S, o)[si][Rh > 0]
    w0 = FL._w(Hh, Ch)[0]
    pt = 0.3 * 3.8 / (100 * abs(w0.x[0]))
    ptb = "%d" % np.searchsorted([5.0, 10.0, 30.0], pt)
    pat = ",".join(cl)
    tb = TABC[c]

    def look(i, k):
        for key in (f"{pat}|{ptb}|{i}", f"{pat}|{i}", k + "|" + ptb, k):
            if key in tb:
                return tb[key]
        return 1.0
    return np.array([look(i, k) for i, k in enumerate(cl)])


def one(a):
    job, colls, specs = a
    out = {}
    T = B.make_lut(0.25, 0.25)
    for c in colls:
        res = np.full((len(specs), 5), np.nan)
        if c in job["off"]:
            St = job["off"][c]["stubs"]
            if len(St) >= 3 and all(s["detId"] in RB.T for s in St):
                try:
                    Hh, Ch, Rh, si, isps = K.assemble(St, RB.T, lorentz=True, bend=True)
                    w, _, _ = FL._w(Hh, Ch, FL.BS if c == 0 else None)
                    ct = ctab_of(St, Hh, Ch, Rh, si, c)
                    ir = [i for i, s in enumerate(specs) if s["mode"].startswith("rts")]
                    ik = [i for i in range(len(specs)) if i not in ir]
                    if ir:
                        res[ir] = BK.run_rts(Hh, Ch, Rh, si, isps, w.x[:5], c == 0, [specs[i] for i in ir], ct)
                    if ik:
                        res[ik] = BK.run_k4c(Hh, Ch, Rh, si, isps, w.x[:5], c == 0, [specs[i] for i in ik], T, ct)[0]
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                    pass
        out[c] = res
    return out


def main():
    mode, ss = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    specs = SPECSETS[ss] if ss in SPECSETS else json.load(open(HERE / f"specs_{ss}.json"))
    for c in (0, 1):
        TABC[c] = json.load(open(RB.Path(RB.__file__).resolve().parent / f"cavtab_{c}.json"))
    colls = (0, 1) if mode in ("test", "pu") else ((1,) if mode == "trainf" else (0,))
    jobs = RB.jobs_for(mode, limit)
    print(mode, len(jobs), "jobs", len(specs), "rows", flush=True)
    with Pool(min(int(os.environ.get("RI_PROCS", 12)), 16)) as p:
        out = p.map(one, [(j, colls, specs) for j in jobs], chunksize=8)
    d = {f"res{c}": np.array([o[c] for o in out]) for c in colls}
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(OUT / f"bk_{mode}_{ss}{'_n' + str(limit) if limit else ''}.npz", specs=np.array([json.dumps(s) for s in specs]), **d, **meta)
    for c in colls:
        print("coll", c, "NaN fraction per row:", np.isnan(d[f"res{c}"][:, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()

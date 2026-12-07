"""boxcheap part A runs.  Usage (cluster, run.sh):  run_bc.py MODE SPECSET [limit]    MODE: test | pu | hold | trainb | trainf (as boxfast/run_bf.py, same muons; jobs_for imported)
Output out/bc_{MODE}_{SPECSET}[_n{limit}].npz: res0 / res1 [N, len(progs), 5], meta.  Programs: see bclib docstring; seed per spec."""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import bclib as BC
import bflib as B
import run_bf as RB

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
BOXFAST = Path(RB.__file__).resolve().parent
P = lambda prog, seed="FF", **k: dict(prog=prog, seed=seed, **k)
SPECSETS = {
    "tuneA": [P("g", s) for s in ("FF", "W")] + [P("g g", s) for s in ("FF", "W")] + [P("g g g", s) for s in ("FF", "W")] + [P("g g g g", s) for s in ("FF", "W")]
    + [P(pr, s, **k) for s in ("FF", "W") for pr, k in (("g e g", dict(zmode="cur")), ("g e g", dict(zmode="pred")), ("g e g", dict(zmode="cur", lut=False)), ("g g e g", dict(zmode="cur")), ("g g e g", dict(zmode="pred")), ("g e g g", dict(zmode="cur")), ("g g e g g", dict(zmode="cur")))],
}
SPECSETS["tuneD"] = [P(pr, "FF", **k) for pr, k in (("g g", {}), ("g e g", dict(lutb=0.25)), ("g e g", dict(lutb=0.0625)), ("g e g", dict(lutb=0.015625)), ("g e g", dict(lutb=None)), ("g e g", dict(lutb=0.0625, zmode="pred")), ("g e g", dict(lutb=None, zmode="pred")),
                                                      ("g g e g", dict(lutb=0.25)), ("g g e g", dict(lutb=0.0625)), ("g g e g", dict(lutb=None)))]
N = lambda name, prog, **k: dict(name=name, prog=prog, seed="FF", **k)
SPECSETS["fin"] = [N("A0 FF seed + 1 GN step", "g"), N("A0 FF seed + 2 GN steps (base)", "g g"),
                   N("A1 GN, EP, GN (primary)", "g e g", lutb=0.0625), N("A1x A1 with exact moments", "g e g", lutb=None), N("A1p A1 with EP on the predicted z", "g e g", lutb=0.0625, zmode="pred"),
                   N("A2 GN, GN, EP, GN (primary)", "g g e g", lutb=0.0625)]
SPECSETS["tuneH"] = [dict(name=f"{sd} {pr}", prog=pr, seed=sd, **k) for sd in ("K", "FF") for pr, k in (("g", {}), ("g g", {}), ("g g g", {}), ("g e g", dict(lutb=0.0625)), ("g g e g", dict(lutb=0.0625)), ("g g g e g", dict(lutb=0.0625)))]
SPECSETS["tuneI"] = [dict(name=f"{sd} {pr}", prog=pr, seed=sd, **k) for sd in ("KW", "K") for pr, k in (("g g", {}), ("g g g", {}), ("g e g", dict(lutb=0.0625)), ("g g e g", dict(lutb=0.0625)))]
SPECSETS["fin0"] = SPECSETS["fin"][:2]
TABC = {0: {}, 1: {}}


def one(a):
    job, colls, specs = a
    out = {}
    T_lut = None
    for c in colls:
        res = np.full((len(specs), 5), np.nan)
        if c in job["off"]:
            S = job["off"][c]["stubs"]
            if len(S) >= 3 and all(s["detId"] in RB.T for s in S):
                try:
                    H, C, Rr, si, isp = K.assemble(S, RB.T, lorentz=True, bend=True, bend_w=1.0, bend_quant=True, rd=1.0)
                    o = np.argsort([np.linalg.norm(s["Pin"]) for s in S])
                    cl = RB.cls_of(S, o)[si]
                    for sd in ("FF", "W", "K", "KW"):
                        idx = [i for i, s in enumerate(specs) if s["seed"] == sd]
                        if idx:
                            res[idx] = BC.run(H, C, Rr, FL.BS if c == 0 else None, cl, [specs[i] for i in idx], TABC[c], sd, T_lut)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                    pass
        out[c] = res
    return out


def main():
    mode, ss = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    specs = SPECSETS[ss] if ss in SPECSETS else json.load(open(HERE / f"specs_{ss}.json"))
    for c in (0, 1):
        TABC[c] = json.load(open(BOXFAST / f"cavtab_{c}.json"))
    colls = (0, 1) if mode in ("test", "pu") else ((1,) if mode == "trainf" else (0,))
    jobs = RB.jobs_for(mode, limit)
    print(mode, len(jobs), "jobs", len(specs), "rows", flush=True)
    with Pool(min(int(os.environ.get("RI_PROCS", 12)), 16)) as p:
        out = p.map(one, [(j, colls, specs) for j in jobs], chunksize=8)
    d = {f"res{c}": np.array([o[c] for o in out]) for c in colls}
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(OUT / f"bc_{mode}_{ss}{'_n' + str(limit) if limit else ''}.npz", specs=np.array([json.dumps(s) for s in specs]), **d, **meta)
    for c in colls:
        print("coll", c, "NaN fraction per row:", np.isnan(d[f"res{c}"][:, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()

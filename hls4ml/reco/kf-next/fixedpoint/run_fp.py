"""fixedpoint runs.  Usage (cluster, run.sh):  run_fp.py MODE SPEC [limit] [modes]
MODE: test | hold | trainb | trainf (same muons / jobs as boxcheap/run_bk.py; colls: test = beam + free, hold/trainb = beam, trainf = free)
SPEC: json file specs_{SPEC}.json = list of dict(name, spec {group: [kind, W]}, hk [lsb exponents r, phi, z] | null, rc {A, nr, nrw, tw} | {}), or 'calib' (records class ranges -> ranges.json)
modes: comma list of k4c,rts,b1 (default all).  Output out/fp_{MODE}_{SPEC}[_n{limit}].npz: res{c} [N, len(cfgs), len(modes), 5] + meta, sat json."""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import run_bk as RK
import run_bf as RB
import fplib as P
import specs as SP

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MB = {}
SUF = os.environ.get("FP_SUF", "")  # "_prior": ranges_*_prior.json, ranges_prior.json
PT = {}  # prior table


def prior_sd(cf, q, c):
    """seed-based prior widths (prior_table.py): 3 x sigma(seed - truth) per parameter and seed pT bin; kappa relative"""
    if not cf.get("prior"):
        return None
    t = PT["beam" if c == 0 else "free"]
    pt = 0.3 * 3.8 / (100 * abs(q[0]))
    s = t["sigma"][int(np.searchsorted(t["edges"], pt))]
    k = cf["prior"]
    return k * np.array([s[0] * abs(q[0]), s[1], s[2], s[3], s[4]])


def one(a):
    job, colls, cfgs, modes, calib = a
    out, sat, mx = {}, {}, {}
    for c in colls:
        res = np.full((len(cfgs), len(modes), 5), np.nan)
        if c in job["off"]:
            St = job["off"][c]["stubs"]
            if len(St) >= 3 and all(s["detId"] in RB.T for s in St):
                try:
                    Hh, Ch, Rh, si, isps = K.assemble(St, RB.T, lorentz=True, bend=True)
                    w, _, _ = FL._w(Hh, Ch, FL.BS if c == 0 else None)
                    q = w.x[:5]
                    ct = RK.ctab_of(St, Hh, Ch, Rh, si, c)
                    cache = {}
                    for k, cf in enumerate(cfgs):
                        hk = tuple(cf["hk"]) if cf.get("hk") else None
                        if hk not in cache:
                            cache[hk] = P.prep_steps(Hh, Ch, Rh, si, isps, q, hk)
                        stf, pgg = cache[hk]
                        F = P.Fmt(SP.mk({g: tuple(v) for g, v in cf["spec"].items()}), MB, rec=calib, recip_cfg=cf.get("rc"))
                        st, pg = P.qsteps(F, stf, pgg)
                        o = P.run_all(F, st, pg, q, c == 0, ct, modes, prior_sd(cf, q, c))
                        for j, m in enumerate(modes):
                            res[k, j] = FL.params(Hh, o[m])
                        if calib:
                            for n_, v in F.mx.items():
                                mx.setdefault(c, {})[n_] = np.maximum(mx.get(c, {}).get(n_, 0), v)
                        else:
                            sat.setdefault(c, {})[cf["name"]] = F.satrate()
                except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                    pass
        out[c] = res
    return out, sat, mx


def main():
    mode, ss = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "0" else None
    modes = sys.argv[4].split(",") if len(sys.argv) > 4 else ["k4c", "rts", "b1"]
    calib = ss == "calib"
    cfgs = [dict(name="float prior", spec={}, hk=None, prior=float(os.environ.get("FP_K", "10")))] if calib and SUF else [dict(name="float", spec={}, hk=None)] if calib else json.load(open(HERE / f"specs_{ss}.json"))
    if not calib and (HERE / f"ranges{SUF}.json").exists():
        MB.update({k: np.array(v) for k, v in json.load(open(HERE / f"ranges{SUF}.json")).items()})
    if (HERE / "prior_table_prior.json").exists():
        PT.update(json.load(open(HERE / "prior_table_prior.json")))
    for c in (0, 1):
        RK.TABC[c] = json.load(open(Path(RB.__file__).resolve().parent / f"cavtab_{c}.json"))
    colls = (0, 1) if mode == "test" else ((1,) if mode == "trainf" else (0,))
    jobs = RB.jobs_for(mode, limit)
    print(mode, len(jobs), "jobs", len(cfgs), "cfgs", modes, flush=True)
    with Pool(min(int(os.environ.get("RI_PROCS", 12)), 32)) as p:
        out = p.map(one, [(j, colls, cfgs, modes, calib) for j in jobs], chunksize=8)
    if calib:
        mx = {}
        for _, _, m in out:
            for c, d in m.items():
                for k, v in d.items():
                    mx[k] = np.maximum(mx.get(k, 0), v)
        F = P.Fmt()
        F.mx = mx
        json.dump({k: np.asarray(v).tolist() for k, v in F.finish_ranges().items()}, open(HERE / f"ranges_{mode}{SUF}.json", "w"))
        print("ranges for", len(mx), "classes", flush=True)
        return
    sat = {}
    for _, s, _ in out:
        for c, d in s.items():
            for nm, r in d.items():
                t = sat.setdefault(f"{c}|{nm}", {})
                for cl, (a_, b_) in r.items():
                    t[cl] = [t.get(cl, [0, 0])[0] + a_, t.get(cl, [0, 0])[1] + b_]
    d = {f"res{c}": np.array([o[0][c] for o in out]) for c in colls}
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    np.savez_compressed(OUT / f"fp_{mode}_{ss}{'_n' + str(limit) if limit else ''}.npz", specs=np.array([json.dumps(s) for s in cfgs]), modes=np.array(modes), **d, **meta)
    json.dump(sat, open(OUT / f"sat_{mode}_{ss}{'_n' + str(limit) if limit else ''}.json", "w"))
    for c in colls:
        print("coll", c, "NaN fraction per cfg:", np.isnan(d[f"res{c}"][:, :, 0, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()

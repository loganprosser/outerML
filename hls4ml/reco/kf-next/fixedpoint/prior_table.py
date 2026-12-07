"""seed-based prior table (2026-12-07).  Centre = the reference helix q = W fit (FL._w, LM) that kfimp / bckf use as their seed.  Width per parameter and seed-pT bin from the spread of (seed - truth) on TRAINING muons:
sigma = (P84.13 - P15.87)/2 ; kappa relative to the truth kappa.  Truth perigee: |kappa| = 0.3 * 3.8 / (100 pT), tan(lambda) = sinh(eta), phi0 = phi, d = d0h, z0 = z0h (signs of kappa and d chosen by the smaller spread).
usage: prior_table.py [N=12000] -> prior_table_prior.json  {beam|free: {edges, sigma[bin][5] (kappa rel, phi, d, z, tanl)}}"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import fitlib as FL
import run_bf as RB

EDG = [5.0, 10.0, 30.0, 65.0, 100.0]


def one(a):
    job, c = a
    if c not in job["off"]:
        return None
    St = job["off"][c]["stubs"]
    if len(St) < 3 or not all(s["detId"] in RB.T for s in St):
        return None
    try:
        Hh, Ch, Rh, si, isps = K.assemble(St, RB.T, lorentz=True, bend=True)
        w, _, _ = FL._w(Hh, Ch, FL.BS if c == 0 else None)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
        return None
    q = w.x[:5]
    return np.r_[q, job["pt"], job["q"], job["eta"], job["phi"], job["d0h"], job["z0h"]]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    out = {}
    for name, mode, c in (("beam", "trainb", 0), ("free", "trainf", 1)):
        jobs = RB.jobs_for(mode, n)
        with Pool(int(os.environ.get("RI_PROCS", 12))) as p:
            r = [x for x in p.map(one, [(j, c) for j in jobs], chunksize=16) if x is not None]
        r = np.array(r)
        q, pt, ch, eta, phi, d0, z0 = r[:, :5], r[:, 5], r[:, 6], r[:, 7], r[:, 8], r[:, 9], r[:, 10]
        sg = lambda v: 0.5 * (np.percentile(v, 84.13) - np.percentile(v, 15.87))
        kt = 0.3 * 3.8 / (100 * pt)
        sk = np.sign(np.median(q[:, 0] * ch)) or 1.0
        kapp = lambda s: sg(q[:, 0] / (s * ch * kt) - 1)
        sk = min((1.0, -1.0), key=lambda s: abs(np.median(q[:, 0] / (s * ch * kt) - 1)))
        sd = min((1.0, -1.0), key=lambda s: sg(q[:, 2] - s * d0))
        print(name, len(r), "kappa sign", sk, "d sign", sd, "median offsets (kappa rel, phi, d, z, tanl):", np.median(q[:, 0] / (sk * ch * kt) - 1), np.median(q[:, 1] - phi), np.median(q[:, 2] - sd * d0), np.median(q[:, 3] - z0), np.median(q[:, 4] - np.sinh(eta)), flush=True)
        err = np.stack([q[:, 0] / (sk * ch * kt) - 1, (q[:, 1] - phi + np.pi) % (2 * np.pi) - np.pi, q[:, 2] - sd * d0, q[:, 3] - z0, q[:, 4] - np.sinh(eta)], 1)
        b = np.searchsorted(EDG, pt)
        sig = []
        for i in range(len(EDG) + 1):
            m = b == i
            sig.append([float(sg(err[m, j])) for j in range(5)])
            print(name, "bin", i, int(m.sum()), "sigma", np.round(sig[-1], 6), flush=True)
        out[name] = dict(edges=EDG, sigma=sig)
    json.dump(out, open("prior_table_prior.json", "w"), indent=1)


if __name__ == "__main__":
    main()

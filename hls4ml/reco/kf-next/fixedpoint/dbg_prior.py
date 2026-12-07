import json, sys, traceback
import numpy as np
import run_fp as R
import run_bf as RB
import run_bk as RK
import common as K, fitlib as FL, fplib as P, specs as SP
from pathlib import Path
R.MB.update({k: np.array(v) for k, v in json.load(open("ranges_prior.json")).items()})
R.PT.update(json.load(open("prior_table_prior.json")))
for c in (0, 1):
    RK.TABC[c] = json.load(open(Path(RB.__file__).resolve().parent / f"cavtab_{c}.json"))
jobs = RB.jobs_for("hold", 200)
spec = json.loads(sys.argv[1])
cf = dict(prior=10.0)
nfail = 0
for job in jobs[:60]:
    St = job["off"][0]["stubs"]
    try:
        Hh, Ch, Rh, si, isps = K.assemble(St, RB.T, lorentz=True, bend=True)
        w, _, _ = FL._w(Hh, Ch, FL.BS)
    except Exception:
        continue
    q = w.x[:5]
    ct = RK.ctab_of(St, Hh, Ch, Rh, si, 0)
    stf, pgg = P.prep_steps(Hh, Ch, Rh, si, isps, q, None)
    F = P.Fmt(SP.mk({g: tuple(v) for g, v in spec.items()}), R.MB)
    try:
        st, pg = P.qsteps(F, stf, pgg)
        o = P.run_all(F, st, pg, q, True, ct, ["k4c", "rts"], R.prior_sd(cf, q, 0))
        F0 = P.Fmt({}, {}); st0, pg0 = P.qsteps(F0, stf, pgg); o0 = P.run_all(F0, st0, pg0, q, True, ct, ["k4c", "rts"], R.prior_sd(cf, q, 0))
        print({m: np.abs(FL.params(Hh, v) - FL.params(Hh, o0[m])).max() for m, v in o.items()}, F.satrate() and {k: v for k, v in F.satrate().items() if v[0]})
    except Exception:
        nfail += 1
        if nfail < 2: traceback.print_exc()
print("fails", nfail)

import json, sys, traceback
import numpy as np
import run_fp as R
import run_bf as RB
import run_bk as RK
import common as K, fitlib as FL, fplib as P, specs as SP
from pathlib import Path
R.MB.update({k: np.array(v) for k, v in json.load(open("ranges.json")).items()})
for c in (0, 1):
    RK.TABC[c] = json.load(open(Path(RB.__file__).resolve().parent / f"cavtab_{c}.json"))
jobs = RB.jobs_for("hold", 20)
spec = json.loads(sys.argv[1])
for job in jobs[:6]:
    St = job["off"][0]["stubs"]
    Hh, Ch, Rh, si, isps = K.assemble(St, RB.T, lorentz=True, bend=True)
    w, _, _ = FL._w(Hh, Ch, FL.BS)
    q = w.x[:5]
    ct = RK.ctab_of(St, Hh, Ch, Rh, si, 0)
    stf, pgg = P.prep_steps(Hh, Ch, Rh, si, isps, q, None)
    F = P.Fmt(SP.mk({g: tuple(v) for g, v in spec.items()}), R.MB)
    try:
        st, pg = P.qsteps(F, stf, pgg)
        o = P.run_all(F, st, pg, q, True, ct, ["k4c", "b1"])
        print({m: FL.params(Hh, v) for m, v in o.items()})
    except Exception:
        traceback.print_exc(); break

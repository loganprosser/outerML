"""Where the z / eta information comes from, measured with real fits: the robust weighted fit (R2) on the first linked clusters of the prompt test tracks (12,126),
with the along-strip information of a class of modules removed (the hit's variance along its coarse axis raised to (100 cm)^2, i.e. no information).
Classes: PS-p (macro-pixel, 1.467 mm), PS-s (PS strip sensor, 2.35 cm), 2S (5.025 cm). Reported: 1 sigma resolution of z0 and eta, and the share of information lost
= 1 - (sigma_full / sigma_without)^2. (The fit's predicted sigma was tried first and is not used: with a class removed J^T J gets ill-conditioned and pinv drops a direction.)
Run via reco-why/run.sh info.py (RW_PROCS workers)."""
import json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import run_fits as RF
import fitlib as FL
import fits as FT
import evaluate as EV

HERE = Path(__file__).resolve().parent
VAR = ("full", "no PS-p", "no PS-s", "no 2S", "PS-p only")
DROP = ((), (0,), (1,), (2,), (1, 2))


def inflate(Cv, drop):
    C = Cv.copy()
    for i, c in enumerate(Cv):
        lam, U = np.linalg.eigh(c)
        sc = np.sqrt(max(lam[2], 0))
        if (0 if sc < 0.1 else 1 if sc < 1.0 else 2) in drop:
            C[i] = c + 1e4 * np.outer(U[:, 2], U[:, 2])
    return C


def one(job):
    P, Cv, S, M, _, low, ff = RF.prepare(job)
    H_, C = FL.ordered(P, Cv, [0] * len(P))
    out = np.full((len(VAR), 5), np.nan)
    for v, drop in enumerate(DROP):
        try:
            out[v] = FT.offsets(FL.robust(H_, inflate(C, drop))[0], ff)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
    return out


if __name__ == "__main__":
    jb, sel, _ = RF.mu_jobs(("test_prompt",))["test_prompt"]
    with Pool(int(os.environ.get("RW_PROCS", 16))) as pool:
        o = np.array(pool.map(one, jb, chunksize=16))
    d = dict(np.load(EV.FC / "data_reco" / "test_prompt.npz"))
    full = np.full((len(o), len(VAR), 18), np.nan)
    full[:, :, 5:10] = o
    E = EV.mu_errors(dict(out=full, V=list(VAR)), d)
    eta = np.abs(d["eta"])
    reg = dict(all=np.ones(len(eta), bool), barrel=eta < 0.9, endcap=eta >= 0.9)
    reg |= {"|eta| 0.9-1.5": (eta >= 0.9) & (eta < 1.5), "|eta| >= 1.5": eta >= 1.5}
    J = {r: {"tracks": int(m.sum())} for r, m in reg.items()}
    for t in EV.TARGETS:
        for r, m in reg.items():
            s = {v: EV.s68(E[v][t][m]) for v in VAR}
            J[r][t] = {v: dict(sigma=s[v], share_lost=1 - (s["full"] / s[v]) ** 2, failed=int((~np.isfinite(E[v][t][m])).sum())) for v in VAR}
    (HERE / "info.json").write_text(json.dumps(J, indent=1))
    for r in J:
        print(r, J[r]["tracks"])
        for t in ("z0", "eta"):
            print("  ", t, {v: (round(a["sigma"], 4), round(a["share_lost"], 3)) for v, a in J[r][t].items()})

"""Cache of the chosen-cluster hits per track (cls+fpga errors) for the cheap-fit study, reusing reco-hitmodel's cluster choice.
Per split (test_disp, test_prompt, train_disp): padded [N,12] arrays of the chosen hits ordered along the track (radius), 3x3 error matrices,
slot ids (sensor*6 + layer slot), class ids, radL, bend-exact flag, the lin.py seed and its arc lengths, FastFit.
Run on lnx4555:  reco-hitmodel/run.sh hls4ml/reco/reco-cheapfit/cache.py <split> [procs]"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import hmfit as HF
import models
import fitlib as FL
import fits as FT
import run_fits as RF
import lin as L

HERE = Path(__file__).resolve().parent
F3 = FT.F3
G = {}


def work(a):
    job, kk = a
    P, Cv, S, M, _, low, ff = RF.prepare(job[:7])
    ent = [(s, k) for s in range(2) for k in range(6) if not np.isnan(job[0][s, k, 0, 0])]
    out = dict(ok=False)
    try:
        ch = FL.choose(P, Cv)
        pts = np.array([P[i][c] for i, c in enumerate(ch)])
        Cs = np.array([Cv[i][c] for i, c in enumerate(ch)])
        o = np.argsort(np.linalg.norm(pts, axis=1))
        lower = np.array([P[i][ch[i]] for i in low])
        lower = lower[np.argsort(np.linalg.norm(lower, axis=1))]
        p0 = L.seed(lower)
        H = pts[o]
        s0 = np.cumsum(np.linalg.norm(np.diff(np.r_[F3.helix(p0, np.zeros(1)), H][:, :2], axis=0), axis=1))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return out
    n = len(H)
    r = dict(n=n, H=np.zeros((12, 3)), C=np.zeros((12, 3, 3)), slot=np.full(12, -1), cls=np.full(12, -1), mtype=np.full(12, -1),
             sub=np.full(12, -1), radl=np.zeros(12), bx=np.zeros(12, bool), s0=np.zeros(12), p0=p0, ff=ff, ok=True)
    r["H"][:n], r["C"][:n], r["s0"][:n] = H, Cs[o], s0
    for j, i in enumerate(o):
        s, k = ent[i]
        c = ch[i]
        r["slot"][j] = s * 6 + k
        r["cls"][j] = G["cls"][kk][s, k, c]
        r["mtype"][j] = G["mtype"][kk][s, k, c]
        r["sub"][j] = G["sub"][kk][s, k, c]
        r["radl"][j] = G["radl"][kk][s, k, c]
        r["bx"][j] = G["bx"][kk][k]
    return r


def main(split, procs):
    H, F = HF.load_all()
    Hm, _ = models.apply("cls+fpga", H, F)
    jobs, rows, k = HF.jobs_for(split, Hm)
    G["cls"] = HF.class_id(F, False, F["bendexact"])
    G["mtype"], G["sub"], G["radl"], G["bx"] = F["mtype"], F["sub"], H["radl"], F["bendexact"]
    ref = np.load(HF.HERE / "fits_hm" / f"cls+fpga_{split}.npz")
    assert np.array_equal(ref["rows"], rows), "rows differ from the cls+fpga fits"
    with Pool(procs) as pool:
        res = pool.map(work, list(zip(jobs, k)), chunksize=16)
    ok = np.array([r["ok"] for r in res])
    keys = [x for x in res[int(np.argmax(ok))] if x != "ok"]
    out = {x: np.array([r[x] if r["ok"] else np.zeros_like(next(q[x] for q in res if q["ok"])) for r in res]) for x in keys}
    np.savez_compressed(HERE / f"cache_{split}.npz", ok=ok, rows=rows, **out)
    print(split, len(res), "failed", int((~ok).sum()), "mean hits", out["n"].mean(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40)

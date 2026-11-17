"""Fit rows of the kf-holistic pipeline on the official stubs (gun17 jobs), per official collection (0 prompt -> beam mode, 1 extended -> free d0).
Row = dict(lor, bend, bw, model, rem, ms, quant)  (see ROWSETS).  Output hol_{sample}_{set}[_parityP][_test].npz with res [N, 2 coll, rows, 5 params (FastFit: c, eta, phi, d0, z0)].
Usage (cluster, via run.sh): run_fits.py SAMPLE SET [all|even|odd] [limit]      env RI_PROCS (<= 24)"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common as K
import lin as L
import fitlib as FL

HERE = Path(__file__).resolve().parent
G17 = Path("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/l1-vs-offline/gun17/fits")
T = pickle.load(open(HERE / "modtab.pkl", "rb"))


def R(model="G", lor=1, bend=1, bw=1.0, rem=None, ms=1.0, quant=1, pre=0.0, sm=8.0, rd=1.0):
    return dict(model=model, lor=lor, bend=bend, bw=bw, rem=rem, ms=ms, quant=quant, pre=pre, sm=sm, rd=rd)


ROWSETS = {
    # cumulative ingredients; each row adds one thing to the previous
    "steps": {"0 W raw stubs": R("W", 0, 0), "1 W +Lorentz": R("W", 1, 0), "2 W +Lorentz +bend": R("W", 1, 1), "3 G (+scattering)": R("G", 1, 1),
              "4 G + removal(loo, G chi2)": R("G", 1, 1, rem="loo"), "5 G + removal(max share)": R("G", 1, 1, rem="max"),
              "6 G no bend": R("G", 1, 0), "7 G bend, no code degradation": R("G", 1, 1, quant=0)},
    "pre": {"P0 G (= row 3)": R(), "P1 pre-kink x/X0 0.03 at r=8cm": R(pre=0.03), "P2 pre-kink 0.08 at 8cm": R(pre=0.08), "P3 pre-kink 0.2 at 8cm": R(pre=0.2),
            "P4 pre-kink 0.08 at 15cm": R(pre=0.08, sm=15.0), "P5 pre-kink 0.2 at 15cm": R(pre=0.2, sm=15.0)},
    "final": {"P2 pre-kink 0.08 at 8cm": R(pre=0.08), "D1 + disk radl x2": R(pre=0.08, rd=2.0), "D2 + disk radl x4": R(pre=0.08, rd=4.0), "D3 + disk radl x0.5": R(pre=0.08, rd=0.5),
              "R1 + removal(loo)": R(pre=0.08, rem="loo"), "R2 + removal(max share)": R(pre=0.08, rem="max"), "N1 no bend (pre-kink)": R(pre=0.08, bend=0),
              "N2 W + Lorentz + bend + pre-kink 0.08 (no scattering kinks, W)": R("W", 1, 1)},
    # fix experiments on the final G row (3), tuned on even events, scored on odd
    "fix": {"F0 G (= row 3)": R(), "F1a pre-kink x/X0 0.03": R(pre=0.03), "F1b pre-kink x/X0 0.08": R(pre=0.08), "F1c pre-kink x/X0 0.15": R(pre=0.15),
            "F2a bend weight 1+(3/pT)^2": R(bw=lambda p: 1 + (3.0 / p) ** 2), "F2b bend weight 1+(6/pT)^2": R(bw=lambda p: 1 + (6.0 / p) ** 2),
            "F3a theta0^2 x0.5": R(ms=0.5), "F3b theta0^2 x2": R(ms=2.0)},
}


def seed_pt(H):
    p = L.seed(H)
    return 0.3 * 3.8 / (100 * abs(p[0]))


def run_row(spec, S, beam, spt):
    bw = spec["bw"](spt) if callable(spec["bw"]) else spec["bw"]
    H, C, Rr, si, isps = K.assemble(S, T, lorentz=bool(spec["lor"]), bend=bool(spec["bend"]), bend_w=bw, bend_quant=bool(spec["quant"]), rd=spec["rd"])
    bs = FL.BS if beam else None
    drop = -1
    if spec["model"] == "W":
        o = np.argsort(np.linalg.norm(H, axis=1), kind="stable")
        return K.wfit(H, C, bs)[0], drop, len(H)
    # G
    if spec["rem"] is None:
        return K.gfit(H, C, Rr, bs, spec["ms"], spec["pre"], spec["sm"])[0], drop, len(H)
    p0, chi, hchi, _ = K.gfit(H, C, Rr, None, spec["ms"], spec["pre"], spec["sm"])
    keep = K.removal(H, C, Rr, si, bs, spec["ms"], chi, hchi, spec["rem"], pre=spec["pre"])
    if not keep.all():
        drop = int(si[~keep][0])
    if beam or not keep.all():
        p0 = K.gfit(H[keep], C[keep], Rr[keep], bs, spec["ms"], spec["pre"], spec["sm"])[0]
    return p0, drop, int(keep.sum())


def one(job, rows=None):
    rows = ROWS
    res = np.full((2, len(rows), 5), np.nan)
    drop = np.full((2, len(rows)), -2, int)
    nh = np.zeros((2, len(rows)), int)
    nst = np.zeros(2, int)
    for c in (0, 1):
        if c not in job["off"]:
            continue
        S = job["off"][c]["stubs"]
        nst[c] = len(S)
        if len(S) < 3:
            continue
        try:
            Hl = K.assemble(S, T, lorentz=True, bend=False)[0]
            spt = seed_pt(Hl)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        for r, (name, spec) in enumerate(rows.items()):
            try:
                res[c, r], drop[c, r], nh[c, r] = run_row(spec, S, c == 0, spt)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, KeyError):
                pass
    return res, drop, nh, nst


def main(name, setname, part="all", limit=None):
    global ROWS
    ROWS = ROWSETS[setname]
    jobs = pickle.load(open(G17 / f"jobs_{name}.pkl", "rb"))
    if part != "all":
        jobs = [j for j in jobs if j["evt"] % 2 == (0 if part == "even" else 1)]
    jobs = jobs[:limit]
    with Pool(min(int(os.environ.get("RI_PROCS", 24)), 24)) as p:
        out = p.map(one, jobs, chunksize=8)
    res, drop, nh, nst = (np.array([o[i] for o in out]) for i in range(4))
    meta = {k: np.array([j[k] for j in jobs]) for k in ("evt", "tp", "q", "pt", "eta", "phi", "d0h", "z0h")}
    off = {f"off{c}_{k}": np.array([j["off"][c][k] if c in j["off"] else np.nan for j in jobs]) for c in (0, 1) for k in ("pt", "eta", "phi", "z0", "d0")}
    tag = f"{setname}" + ("" if part == "all" else f"_{part}") + ("_test" if limit else "")
    np.savez_compressed(HERE / f"hol_{name}_{tag}.npz", res=res, drop=drop, nh=nh, nst=nst, rows=np.array(list(ROWS)), **meta, **off)
    print(name, setname, part, len(jobs), "done; NaN fraction per row (beam):", dict(zip(ROWS, np.isnan(res[:, 0, :, 0]).mean(0).round(4))), "(free):", np.isnan(res[:, 1, :, 0]).mean(0).round(4), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = int(a[-1]) if a[-1].isdigit() else None
    a = a[:-1] if lim else a
    for n in a[0].split(","):
        main(n, a[1], a[2] if len(a) > 2 else "all", lim)

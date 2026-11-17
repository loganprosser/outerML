"""kf-pileup analysis driver (cluster via runpy.sh).
  analyze_pu.py res    OUT_PREFIX SAMPLE1[,SAMPLE2] KIND [sel=all|odd|even] [rows=...]   resolution grids (3a/3b) -> OUT_PREFIX.json/_tables.md/_grids.md
  analyze_pu.py wrong  OUT_PREFIX SAMPLE1[,SAMPLE2] KIND                                 wrong stubs + hit removal (3c)
  analyze_pu.py effake OUT_PREFIX SAMPLE KIND                                            efficiency vs fake rate (3d)
SAMPLE = name of kf-pileup/data/SAMPLE.npz (prep_pu) with SAMPLE_fit.npz (fit_pu).  KIND = mu (|pdg| 13) | charged (all charged with lxy < 1 cm, pT > 2 GeV) """
import json
import sys
from pathlib import Path

import numpy as np

import common as K
import effake as EF
import evalpu as EV
import report as R

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def tp_sel(kind):
    if kind == "mu":
        return lambda P: np.abs(P["tp_pdgId"]) == 13
    return lambda P: (np.hypot(P["tp_vx"], P["tp_vy"]) < 1) & (P["tp_pt"] > 1.9)


def load(samples, kind, genuine_only=False):
    Ds, Rs, Dr, P = [], [], [], None
    for s in samples:
        D, rows, drop, names, P, F = EV.build(DATA / f"{s}.npz", DATA / f"{s}_fit.npz", tp_sel(kind), genuine_only)
        D["sample"] = np.full(len(D["pt"]), s)
        Ds.append(D)
        Rs.append(rows)
        Dr.append(drop)
    trk = None
    keys = [k for k in Ds[0] if k != "trk"]
    D = {k: np.concatenate([d[k] for d in Ds]) for k in keys}
    D["trk"] = [d["trk"] for d in Ds]
    return D, np.concatenate(Rs), np.concatenate(Dr), names, [EV.np.load(DATA / f"{s}.npz") for s in samples]


def cmd_res(out, samples, kind, kw):
    D, rows, drop, names, _ = load(samples, kind)
    names = [str(x) for x in names]
    import pickle
    fz = HERE / "gun17_lut.pkl"
    frozen = pickle.load(open(fz, "rb")) if fz.exists() and kw.get("frozen", "1") == "1" else None
    res, md, gm = EV.grids(D, rows, names, "final", ["final"], sel=kw.get("sel", "all"), extra_rows=[n for n in names if n != "final"] if kw.get("extra", "1") == "1" else [], tag=out, frozen=frozen)
    res["n_signal_tp"] = int(len(D["pt"]))
    for c in (0, 1, 2):
        res[f"n_with_track_coll{c}"] = int(np.isfinite(D[f"off{c}_pt"]).sum())
    (HERE / f"{out}_tables.md").write_text("\n".join(md))
    (HERE / f"{out}_grids.md").write_text("\n".join(gm))
    (HERE / f"{out}.json").write_text(json.dumps(res, indent=1, default=float))
    for m in ("beam", "free"):
        print(m, res[m]["n_official"], res[m]["n_common"], json.dumps(res[m].get("grid_summary", {})), json.dumps(res[m].get("rowcmp_summary", {})))


def cmd_wrong(out, samples, kind, kw):
    D, rows, drop, names, Ps = load(samples, kind)
    names = [str(x) for x in names]
    R.NB = 400
    res = {}
    n = len(D["pt"])
    # (i) fraction of official tracks with >= 1 wrong stub (tracks matched to a signal TP / all LG-matched tracks)
    for c, nm in ((0, "default prompt"), (1, "default extended"), (2, "firmware")):
        h = np.isfinite(D[f"off{c}_pt"])
        nw = D[f"off{c}_nwrong"][h]
        res[f"signal_matched_{nm}"] = dict(n=int(h.sum()), frac_ge1_wrong=float((nw >= 1).mean()), mean_nstub=float(np.mean(D[f"off{c}_nstub"][h])), mean_wrong=float(nw.mean()),
                                           by_pt={BIN: (lambda m: dict(n=int(m.sum()), frac=float((D[f"off{c}_nwrong"][m] >= 1).mean()) if m.sum() else None))(h & (D["pt"] >= K.PT[b]) & (D["pt"] < K.PT[b + 1])) for b, BIN in enumerate(K.BINS)})
    allt = {}
    for c, nm in ((0, "default prompt"), (1, "default extended"), (2, "firmware")):
        tot = ge = nfake = 0
        for P in Ps:
            m = (P["tr_coll"] == c) & (P["tr_ns"] >= 4)
            lg = m & (P["tr_looselyGenuine"] == 1) & (P["tr_tpIdx"] >= 0)
            tot += int(m.sum()); nfake += int((m & ~lg).sum()); ge += int((lg & (P["tr_nwrong"] >= 1)).sum())
        allt[nm] = dict(tracks=tot, not_matched=nfake, lg_matched_with_ge1_wrong=ge, lg_matched=tot - nfake)
    res["all_tracks"] = allt
    # (ii) hit removal: resolution without/with, subsets all and tracks with >= 1 wrong stub, beam (coll 0) and free (coll 1)
    for mode, c in (("beam", 0), ("free", 1)):
        sub = {"all signal TPs": np.isfinite(D[f"off{c}_pt"]), "tracks with >= 1 wrong stub": np.isfinite(D[f"off{c}_pt"]) & (D[f"off{c}_nwrong"] >= 1)}
        res.setdefault("removal", {})[mode] = {}
        for sname, sm in sub.items():
            pars = K.PAR if mode == "free" else ("z0", "phi", "pt", "eta")
            ok = sm.copy()
            for i in range(len(names)):
                ok &= np.isfinite(rows[:, c, i]).all(1)
            E = {nm: R.errs(D, rows[:, c, i]) for i, nm in enumerate(names)}
            out_s = dict(n=int(ok.sum()))
            for nm in names:
                out_s[nm] = {}
                for p in pars:
                    out_s[nm][p] = {BIN: K.s68(E[nm][p][ok & (D["pt"] >= K.PT[b]) & (D["pt"] < K.PT[b + 1])]) for b, BIN in enumerate(K.BINS)}
            cnt = {}
            rng = np.random.default_rng(5)
            for nm in ("R1 loo", "R2 max"):
                cc = {"W": 0, "T": 0, "L": 0}
                for p in pars:
                    for b in range(len(K.BINS)):
                        for gq in ("barrel", "transition", "endcap"):
                            m = ok & R.cell_mask(D, gq, b)
                            v = R.verdict(R.boot(E[nm][p][m], E["final"][p][m], rng))
                            cc[v] += 1
                cnt[nm + " vs final"] = cc
            out_s["wtl_vs_final_cells"] = cnt
            res["removal"][mode][sname] = out_s
        # drop precision (tracks with removal in the signal-matched sample): dropped stub wrong?
        for nm_i, nm in enumerate(names):
            if nm not in ("R1 loo", "R2 max"):
                continue
            dr = drop[:, c, nm_i]
            did = np.flatnonzero(dr >= 0)
            hit = tot = 0
            nwr = np.isfinite(D[f"off{c}_pt"]) & (D[f"off{c}_nwrong"] >= 1)
            for s_i in range(len(Ps)):
                pass
            res["removal"][mode][f"{nm}: tracks with a removal"] = dict(n_removed=int(len(did)), n_signal_tracks=int(np.isfinite(D[f"off{c}_pt"]).sum()), n_with_wrong=int(nwr.sum()),
                                                                        removed_among_wrong=int((dr[nwr] >= 0).sum()), removed_among_clean=int((dr[~nwr & np.isfinite(D[f"off{c}_pt"])] >= 0).sum()))
    (HERE / f"{out}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "removal"}, indent=1, default=float)[:3000])
    print(json.dumps({m: {s: {k: v for k, v in d.items() if k in ("n", "wtl_vs_final_cells")} for s, d in r.items() if isinstance(d, dict) and "n" in d} for m, r in res["removal"].items()}, indent=1))


def cmd_effake(out, sample, kind, kw):
    P = np.load(DATA / f"{sample}.npz")
    P = {k: P[k] for k in P.files}
    F = np.load(DATA / f"{sample}_fit.npz")
    chi = np.where(F["ndf"] > 0, F["chi2"] / np.maximum(F["ndf"], 1), np.nan)
    c = P["tr_coll"]
    pick = lambda arr, cc: np.where(c == cc, arr, np.nan)
    vals = {0: {"default KF chi2/dof": pick(P["tr_chi2red"], 0), "default chain MVA (1 - mva1)": pick(1 - P["tr_mva1"], 0), "our fit chi2/ndf (default KF stubs)": pick(chi, 0)},
            2: {"firmware chi2/dof": pick(P["tr_chi2red"], 2), "firmware TQ MVA (1 - mva1)": pick(1 - P["tr_mva1"], 2), "our fit chi2/ndf (firmware KF stubs)": pick(chi, 2)}}
    # common event subset: events whose non-signal tracks were fitted (bg=N events for the muon gun); same tracks and TPs for every quality variable
    ke = lambda e, i: e.astype(np.int64) * (1 << 24) + i.astype(np.int64)
    prim = ke(P["tp_evt"], P["tp_idx"])[P["tp_event"] == 0]
    sigm = (P["tr_tpIdx"] >= 0) & np.isin(ke(P["tr_evt"], np.maximum(P["tr_tpIdx"], 0)), prim)
    E = np.unique(P["tr_evt"][np.isfinite(chi) & ~sigm & (c != 1)])
    inE = np.isin(P["tr_evt"], E)
    for cc in vals:
        for k in vals[cc]:
            vals[cc][k] = np.where(inE, vals[cc][k], np.nan)
    res = {"n_events": int(len(E))}
    masks = {k: m & np.isin(P["tp_evt"], E) for k, m in EF.tp_masks(P).items()}
    for mk in ([kind] if kind != "both" else ["pi", "charged"]):
        for cc, v in vals.items():
            r = EF.curves(P, masks[mk], cc, v)
            res[f"{mk}|coll{cc}"] = r
    (HERE / f"{out}.json").write_text(json.dumps(res, indent=1, default=float))
    for k, r in res.items():
        if k == "n_events":
            continue
        for n, s in r.items():
            print(k, n, "TPs", s["n_tp"], "eff_max %.4f" % s["eff_max"], "fake_frac_nocut %.4f" % s["fake_frac_nocut"], "pu_frac %.3f" % s["pu_frac_nocut"], {t: round(a["fake_frac"], 4) for t, a in s["at"].items()})


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd, out = a[0], a[1]
    kw = dict(x.split("=") for x in a[4 + (cmd != "effake") * 0:] if "=" in x)
    if cmd == "effake":
        cmd_effake(out, a[2], a[3], kw)
    else:
        {"res": cmd_res, "wrong": cmd_wrong}[cmd](out, a[2].split(","), a[3], kw)

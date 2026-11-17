"""kf-pileup evaluation helpers (cluster, via runpy.sh; reuses kf-holistic/report.py and common.py unchanged).
build(): prep_pu.py npz + fit_pu.py npz  ->  D (per signal TP, same keys as the kf-holistic hol_*.npz plus collection 2 = firmware) and fit rows [N, coll, 5].
Matching: best (lowest chi2red) LOOSELY GENUINE track of the TP per collection (as the L1TrackNtupleMaker matchtrk; kf-holistic used genuine only), TTTrackAssociator.
coll 0 = default prompt (beam mode), 1 = default extended (free mode, d0), 2 = firmware TFP (4 parameters, beam mode)."""
import numpy as np

import common as K
import report as R

PAR, PT, BINS, REG, UNIT, s68, wrap = K.PAR, K.PT, K.BINS, K.REG, K.UNIT, K.s68, K.wrap


def key(evt, idx):
    return evt.astype(np.int64) * (1 << 24) + idx.astype(np.int64)


def best_track(P, c, genuine_only=False):
    """-> dict key(evt, tpIdx) -> track index, lowest chi2red among (loosely) genuine tracks of collection c"""
    ok = (P["tr_coll"] == c) & (P["tr_tpIdx"] >= 0) & ((P["tr_genuine"] == 1) if genuine_only else (P["tr_looselyGenuine"] == 1))
    ix = np.flatnonzero(ok)
    k = key(P["tr_evt"][ix], P["tr_tpIdx"][ix])
    o = np.lexsort((P["tr_chi2red"][ix], k))
    ix, k = ix[o], k[o]
    first = np.r_[True, k[1:] != k[:-1]]
    return dict(zip(k[first], ix[first]))


def build(prep, fit, tp_sel, genuine_only=False):
    P, F = np.load(prep), np.load(fit)
    P = {k: P[k] for k in P.files}
    F = {k: F[k] for k in F.files}
    sel = (P["tp_event"] == 0) & (P["tp_bx"] == 0) & tp_sel(P)
    ti = np.flatnonzero(sel)
    D = {k: P["tp_" + k][ti] for k in ("evt", "idx", "pdgId", "charge", "pt", "eta", "phi", "vx", "vy", "vz", "nStubTP", "nLayTP")}
    D["tp"], D["q"], D["d0h"], D["z0h"] = D["idx"], D["charge"], P["tp_d0_helix"][ti], P["tp_z0_helix"][ti]
    n = len(ti)
    tk = key(D["evt"], D["idx"])
    nr = len(F["rows"])
    D["trk"] = {}
    rows = np.full((n, 3, nr, 5), np.nan)
    drop = np.full((n, 3, nr), -3, int)
    for c in (0, 1, 2):
        bt = best_track(P, c, genuine_only)
        t = np.array([bt.get(k, -1) for k in tk])
        D["trk"][c] = t
        h = t >= 0
        for name, src in (("pt", "tr_pt"), ("eta", "tr_eta"), ("phi", "tr_phi"), ("z0", "tr_z0"), ("d0", "tr_d0"), ("chi2red", "tr_chi2red"), ("nstub", "tr_ns"), ("nwrong", "tr_nwrong")):
            D[f"off{c}_{name}"] = np.where(h, P[src][np.maximum(t, 0)], np.nan)
        rows[h, c] = F["res"][t[h]]
        drop[h, c] = F["drop"][t[h]]
    return D, rows, drop, F["rows"], P, F


def rowdict(rows, names):
    """-> {name: [N, 2 modes, 5]} for the shown mode columns (0 prompt/beam, 1 extended/free)"""
    return {str(nm): rows[:, :2, i] for i, nm in enumerate(names)}


def off_err(D, c):
    g = lambda k: D[f"off{c}_{k}"]
    return dict(d0=1e4 * (g("d0") - D["d0h"]) if c == 1 else np.full(len(D["pt"]), np.nan), z0=10 * (g("z0") - D["z0h"]), phi=1e3 * wrap(g("phi") - D["phi"]),
                pt=100 * (g("pt") / D["pt"] - 1), eta=1e4 * (g("eta") - D["eta"]))


def grids(D, rows, names, final, lutrows, sel="all", NB=400, extra_rows=(), seed=7, with_fw=True, tag="", frozen=None):
    """Resolution tables and paired-bootstrap W/T/L grids exactly as kf-holistic report.py main(): ours = final row + parity cross-fitted LUT (and without) vs official KF, official KF + LUT, firmware KF (+LUT).
    -> (res dict, tables md lines, grid md lines)"""
    R.NB = NB
    n = len(D["pt"])
    ev = D["evt"].astype(int)
    rng = np.random.default_rng(seed)
    RW = rowdict(rows, names)
    res, md, gm, GR = {"n_tp": n}, [], [], {}
    E_fw = off_err(D, 2)
    for mode, c in (("beam", 0), ("free", 1)):
        S = np.isfinite(D[f"off{c}_pt"])
        P = {nm: RW[nm][:, c] for nm in RW}
        E = {"official KF": off_err(D, c)}
        for nm in RW:
            E[nm] = R.errs(D, P[nm])
        common = S & np.all([np.isfinite(P[nm]).all(1) for nm in RW], axis=0)
        for nm in lutrows:
            E[nm + " + LUT"] = R.with_lut(E[nm], P[nm], common, ev)
        po = np.stack([np.sign(P[final][:, 0]) * 0.3 * 3.8 / (100 * D[f"off{c}_pt"]), D[f"off{c}_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
        E["official KF + LUT"] = R.with_lut(E["official KF"], po, common, ev)
        fin = final + " + LUT"
        has_fw = np.isfinite(D["off2_pt"])
        frz = final + " + LUT (gun17 frozen)"
        if frozen is not None:  # LUT trained on all gun17 muons, applied unchanged (no cross-fitting): ours and official KF
            Z = frozen[mode]
            E[frz] = {t: R.corrected(E[final][t], R.lut(Z["ours"][t], Z["p_ours"], P[final]), t) for t in PAR}
            E["official KF + LUT (gun17 frozen)"] = {t: R.corrected(E["official KF"][t], R.lut(Z["off"][t], Z["p_off"], po), t) for t in PAR}
        if with_fw and mode == "beam":
            pf = np.stack([np.sign(P[final][:, 0]) * 0.3 * 3.8 / (100 * D["off2_pt"]), D["off2_eta"], np.zeros(n), np.zeros(n), np.zeros(n)], 1)
            E["firmware KF + LUT"] = R.with_lut(E_fw, pf, common & has_fw, ev)
        if sel != "all":
            common = common & (ev % 2 == (0 if sel == "even" else 1))
        pars = PAR if mode == "free" else ("z0", "phi", "pt", "eta")
        shown = list(dict.fromkeys(["official KF", "official KF + LUT"] + ([frz, "official KF + LUT (gun17 frozen)"] if frozen is not None else []) + list(RW) + [nm + " + LUT" for nm in lutrows] + (["firmware KF"] if with_fw and mode == "beam" else [])))
        if with_fw and mode == "beam":
            E["firmware KF"] = E_fw
        ncell = {f"{gq}|{BINS[b]}": int((common & R.cell_mask(D, gq, b)).sum()) for gq in REG for b in range(len(BINS))}
        res[mode] = dict(n_official=int(S.sum()), n_common=int(common.sum()), n_cell=ncell)
        res[mode]["rows"] = {}
        for nm in shown:
            cm = common & (has_fw if nm.startswith("firmware") else True)
            res[mode]["rows"][nm] = {f"{p}|{gq}|{BINS[b]}": s68(E[nm][p][cm & R.cell_mask(D, gq, b)]) for p in pars for gq in REG for b in range(len(BINS))}
        res[mode]["median"] = {nm: {f"{p}|{gq}|{BINS[b]}": float(np.nanmedian(E[nm][p][common & R.cell_mask(D, gq, b)])) if (common & R.cell_mask(D, gq, b)).sum() else None for p in pars for gq in REG for b in range(len(BINS))}
                               for nm in ["official KF", final, fin] + ([frz, "official KF + LUT (gun17 frozen)"] if frozen is not None else [])}
        for gq in REG:
            md.append(f"\n### {tag} mode {mode}, |eta| {gq}: {res[mode]['n_official']} signal TPs with an official track, {int(common.sum())} common to all rows\n")
            md.append("TPs per bin: " + ", ".join(f"{BINS[b]}: {ncell[f'{gq}|{BINS[b]}']}" for b in range(len(BINS))) + "\n")
            for p in pars:
                md.append(f"\n{p} [{UNIT[p]}]  (1 sigma)\n\n| row | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for nm in shown:
                    md.append(f"| {nm} | " + " | ".join(f"{res[mode]['rows'][nm][f'{p}|{gq}|{BINS[b]}']:.4g}" for b in range(len(BINS))) + " |")
        refs = {"official KF": (E["official KF"], common), "official KF + LUT (fairness)": (E["official KF + LUT"], common)}
        if frozen is not None:
            refs["official KF + LUT (gun17 frozen)"] = (E["official KF + LUT (gun17 frozen)"], common)
        if with_fw and mode == "beam":
            cf = common & has_fw
            refs["firmware KF"] = (E_fw, cf)
            refs["firmware KF + LUT"] = (E["firmware KF + LUT"], cf)
        for rname, (Er, cm) in refs.items():
            for oname in ((fin, frz) if frozen is not None else (fin,)):
                cnt = {"W": 0, "T": 0, "L": 0}
                gm.append(f"\n### {tag} {mode} mode: {oname}  vs  {rname}\n\nCell = verdict (ratio ours/KF of 1 sigma). Tie = 95% bootstrap interval of the difference contains 0 (B={NB} paired draws, same TPs). TPs common: {int(cm.sum())}.\n")
                for gq in REG:
                    gm.append(f"\n|eta| {gq}\n\n| par | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                    for p in pars:
                        cells = []
                        for b in range(len(BINS)):
                            m = cm & R.cell_mask(D, gq, b)
                            d = R.boot(E[oname][p][m], Er[p][m], rng)
                            v = R.verdict(d)
                            cnt[v] += 1
                            GR[f"{mode}|{oname}|{rname}|{p}|{gq}|{BINS[b]}"] = dict(v=v, ratio=d[3], diff=d[0], lo=d[1], hi=d[2], n=int(m.sum()))
                            cells.append(f"{v} {d[3]:.3f}" if np.isfinite(d[3]) else "- (n<20)")
                        gm.append(f"| {p} | " + " | ".join(cells) + " |")
                gm.append(f"\nsummary {tag} {mode} | {oname} vs {rname}: W {cnt['W']}, T {cnt['T']}, L {cnt['L']} of {sum(cnt.values())} cells (cells with n < 20 TPs are counted as T)\n")
                res[mode].setdefault("grid_summary", {})[f"{oname} vs {rname}"] = cnt
        # paired comparisons of our own rows (|eta| all and per region) against the final row
        for nm in extra_rows:
            cnt = {"W": 0, "T": 0, "L": 0}
            gm.append(f"\n### {tag} {mode} mode: row `{nm}` vs `{final}` (both without LUT, paired)\n")
            for gq in ("all", "barrel", "transition", "endcap"):
                gm.append(f"\n|eta| {gq}\n\n| par | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
                for p in pars:
                    cells = []
                    for b in range(len(BINS)):
                        m = common & R.cell_mask(D, gq, b)
                        d = R.boot(E[nm][p][m], E[final][p][m], rng)
                        v = R.verdict(d)
                        if gq != "all":
                            cnt[v] += 1
                        GR[f"rowcmp|{mode}|{nm}|{final}|{p}|{gq}|{BINS[b]}"] = dict(v=v, ratio=d[3], lo=d[1], hi=d[2], n=int(m.sum()))
                        cells.append(f"{v} {d[3]:.3f}" if np.isfinite(d[3]) else "- (n<20)")
                    gm.append(f"| {p} | " + " | ".join(cells) + " |")
            gm.append(f"\nsummary {tag} {mode} | {nm} vs {final} over the 3 sub-regions: W {cnt['W']}, T {cnt['T']}, L {cnt['L']}\n")
            res[mode].setdefault("rowcmp_summary", {})[f"{nm} vs {final}"] = cnt
    res["grids"] = GR
    return res, md, gm

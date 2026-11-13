"""Part 1: hit-level answers (muon gun and ttbar PU200). Inputs: reco-improve/hits_{mu,tt}.npz, l1-vs-offline/emulate/geo_mu.npz, simhits_mu.npz.
Precise axis = eigenvector of the stated 3x3 hit covariance with the middle eigenvalue (smallest ~0: module normal; largest: along the strip / macro-pixel);
sign fixed so it points along +phi-hat. Residual = reco cluster - simhit. Barrel: |z_simhit| < 120 cm (as reco-improve/evaluate.py); PS module (either sensor): coarse sigma < 1 cm (macro-pixel 0.042 cm, PS strip sensor 0.68 cm), else 2S (1.45 cm).
Writes part1.json. Run on lnx4555 from outerML via reco-why/run.sh part1.py."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RI = HERE.parent / "reco-improve"
EPS = (5e-4) ** 2
EDGES = [0, 5, 30, 65, 100, 135, np.inf]
GN = ["<5", "5-30", "30-65", "65-100", "100-135", ">=135"]
s68 = lambda e: float(np.diff(np.percentile(e, [15.87, 84.13]))[0] / 2) if len(e) > 20 else None
frac = lambda m, n=None: None if (m.size if n is None else n) == 0 else float(m.mean())


def mat(c):
    M = np.zeros(c.shape[:-1] + (3, 3))
    M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1] = c[..., 0], c[..., 1], c[..., 1], c[..., 2]
    M[..., 2, 2], M[..., 1, 2], M[..., 2, 1], M[..., 0, 2], M[..., 2, 0] = c[..., 3], c[..., 4], c[..., 4], c[..., 5], c[..., 5]
    return M


def analyze(H, geo=None):
    N = len(H["pt"])
    pt, aeta = H["pt"], np.abs(H["truth"][:, 1])
    grp = np.digitize(pt, EDGES[1:-1])  # 0..5
    out = {"tracks": N, "per_group_tracks": [int((grp == g).sum()) for g in range(6)]}
    res = {}
    for s, sn in enumerate(("lower", "upper")):
        sim, cand, cov, nc, mg = H["sim"][:, s], H["cand"][:, s], H["cov"][:, s], H["ncand"][:, s], H["merged"][:, s]
        pres = ~np.isnan(sim[..., 0])  # [N, 6]
        T, K = np.nonzero(pres)  # one row per present (track, slot)
        S, Cd, Cv, n, Mg = sim[T, K], cand[T, K], cov[T, K], nc[T, K], mg[T, K]  # [R,3], [R,4,3], [R,4,6], [R], [R,4]
        valid = ~np.isnan(Cd[..., 0])
        M = mat(np.nan_to_num(Cv[:, 0]) if False else Cv[:, 0])
        M = np.where(np.isnan(M), np.eye(3), M)
        lam, U = np.linalg.eigh(M)
        lam = np.maximum(lam, 0)
        r = np.hypot(S[:, 0], S[:, 1])
        barrel, ps = np.abs(S[:, 2]) < 120, np.sqrt(lam[:, 2]) < 1.0  # PS module: macro-pixel sensor (0.42 mm) or PS strip sensor (0.68 cm); 2S: 1.45 cm
        u, w = U[:, :, 1], U[:, :, 2]
        mt = np.where(np.sqrt(lam[:, 2]) < 0.1, 0, np.where(np.sqrt(lam[:, 2]) < 1.0, 1, 2))  # PS-p, PS-s, 2S
        phat = np.stack([-S[:, 1], S[:, 0], np.zeros(len(S))], 1) / r[:, None]
        sg = np.where((np.einsum("ri,ri->r", u, phat) < 0)[:, None], -1.0, 1.0)
        u = u * sg
        d = Cd[:, 0] - S  # first linked cluster
        rp, rc = np.einsum("ri,ri->r", d, u), np.einsum("ri,ri->r", d, w)  # cm
        sp, sc = np.sqrt(lam[:, 1]), np.sqrt(lam[:, 2])
        pull = rp / sp
        # oracle: cluster nearest the simhit in its own error metric
        Mall = np.where(np.isnan(mat(Cv)), np.eye(3), mat(Cv)) + EPS * np.eye(3)
        dd = np.nan_to_num(Cd - S[:, None])
        d2 = np.where(valid, np.einsum("rki,rkij,rkj->rk", dd, np.linalg.inv(Mall), dd), np.inf)
        jo = np.argmin(d2, 1)
        ar = np.arange(len(S))
        dn = np.einsum("ri,ri->r", dd[ar, jo], u)  # nearest cluster, precise axis
        multi = n > 1
        first_m = Mg[:, 0]
        # ---- rates
        def rates(mask):
            k = mask.sum()
            return dict(n=int(k), multi=frac(multi[mask], k), merged_first=frac(first_m[mask], k), merged_any=frac((Mg & valid)[mask].any(1), k),
                        wrong_first=frac((jo != 0)[mask], k), wrong_first_given_multi=frac((jo != 0)[mask & multi], (mask & multi).sum()),
                        first_over5sig=frac((np.abs(pull) > 5)[mask], k), first_over100um=frac((np.abs(rp) > 0.01)[mask], k))
        sub = {}
        for gi in range(6):
            m = grp[T] == gi
            sub[f"pT {GN[gi]}"] = rates(m)
        sub["all"] = rates(np.ones(len(S), bool))
        for nm, m in (("barrel PS", barrel & ps), ("barrel 2S", barrel & ~ps), ("endcap PS", ~barrel & ps), ("endcap 2S", ~barrel & ~ps)):
            sub[nm] = rates(m)
        for k in range(6):
            sub[f"slot {k + 1}"] = rates(K == k)
        # tail decomposition of the first cluster: what kind of hit is beyond 5 sigma
        big = np.abs(pull) > 5
        sub["tail_decomposition"] = dict(n_over5sig=int(big.sum()), of_which_multi=frac(multi[big]), of_which_merged=frac(first_m[big]),
                                         of_which_clean_single=frac((~multi & ~first_m)[big]), rate_clean_single=frac(big[~multi & ~first_m]),
                                         rate_multi=frac(big[multi]), rate_merged=frac(big[first_m]))
        # first-linked cluster off by: distance along the precise axis, first vs nearest, ncand > 1
        mm = multi & valid[:, 1]
        sub["multi_distance_um"] = dict(first_median_abs=float(1e4 * np.median(np.abs(rp[mm]))), nearest_median_abs=float(1e4 * np.median(np.abs(dn[mm]))),
                                        first_p90_abs=float(1e4 * np.percentile(np.abs(rp[mm]), 90)), first_wrong_median_abs=float(1e4 * np.median(np.abs(rp[mm & (jo != 0)]))),
                                        ncand_mean=float(n[multi].mean()), ncand_over_K=frac(n[multi] > 4))
        out[sn] = sub
        # ---- residuals per module type (clean = one cluster, not merged), first cluster
        if geo is not None:
            g = geo[T, s, K, 0]  # [R, 6] detId subdet layer side rod ring
            rows = {}
            for sub_, tn in ((5, "barrel"), (4, "endcap")):
                for ptype, pn in ((0, "PS-p"), (1, "PS-s"), (2, "2S")):
                    for L in sorted(set(g[:, 2][(g[:, 1] == sub_)])):
                        m = (g[:, 1] == sub_) & (g[:, 2] == L) & (mt == ptype)
                        if m.sum() < 200:
                            continue
                        c = m & ~multi & ~first_m
                        e = lambda x, q: x[c] if q else x[m]
                        rec = dict(n=int(m.sum()), n_clean=int(c.sum()), stated_sigma_um=float(1e4 * np.median(sp[m])), stated_coarse_cm=float(np.median(sc[m])))
                        for nm, q in (("clean", True), ("all", False)):
                            x = rp[c] if q else rp[m]; z = rc[c] if q else rc[m]; st = sp[c] if q else sp[m]; stc = sc[c] if q else sc[m]
                            rec[nm] = dict(bias_um=float(1e4 * np.mean(x)), median_um=float(1e4 * np.median(x)), s68_um=1e4 * s68(x), rms_um=float(1e4 * x.std()),
                                           tail5=float(np.mean(np.abs(x / st) > 5)), tail_gt_100um=float(np.mean(np.abs(x) > 0.01)),
                                           coarse_bias_cm=float(np.mean(z)), coarse_s68_cm=s68(z), coarse_rms_cm=float(z.std()), coarse_tail5=float(np.mean(np.abs(z / stc) > 5)))
                        rows[f"{tn} L{L} {pn}"] = rec
            out[f"{sn}_residuals"] = rows
            # residual s68 by pT group, barrel / endcap x PS / 2S, clean
            byg = {}
            for tn, bb in (("barrel", barrel), ("endcap", ~barrel)):
                for pn, pp in (("PS", ps), ("2S", ~ps)):
                    byg[f"{tn} {pn}"] = [dict(group=GN[gi], n=int((bb & (pp) & ~multi & ~first_m & (grp[T] == gi)).sum()),
                                              s68_um=(lambda x: None if s68(x) is None else 1e4 * s68(x))(rp[bb & pp & ~multi & ~first_m & (grp[T] == gi)]))
                                         for gi in range(6)]
            out[f"{sn}_residual_by_pt"] = byg
            out[f"{sn}_barrel_rule_vs_geo"] = float(np.mean((g[:, 1] == 5) == barrel))
    # ---- track-level slots (lower)
    pres = ~np.isnan(H["sim"][:, 0, :, 0])
    has = ~np.isnan(H["cand"][:, 0, :, 0, 0])
    out["lower_slots_per_track"] = {f"pT {GN[gi]}": float(has[grp == gi].sum(1).mean()) for gi in range(6)}
    out["tracks_with_at_least_3_lower_clusters"] = {f"pT {GN[gi]}": float((has[grp == gi].sum(1) >= 3).mean()) for gi in range(6)} | {"all": float((has.sum(1) >= 3).mean())}
    out["slots_present_equals_with_cluster"] = bool(np.array_equal(pres, has))
    out["tracks_with_n_lower_slots"] = {int(k): int((has.sum(1) == k).sum()) for k in range(7)}
    both = has & ~np.isnan(H["sim"][:, 1, :, 0])
    out["upper_present_where_lower"] = float((~np.isnan(H["cand"][:, 1, :, 0, 0]) & has).sum() / has.sum())
    return out


def missing(S):
    """OT simhits of the muon tracks (all radii, both sensors) with no linked reco cluster of any type (empty simhit_hitType)"""
    t, sen, r, z, ncl, nty = (S[k] for k in ("htype", "sensor", "r", "z", "ncl", "nty"))
    pt = S["pt"][S["track"]]
    ot = ((t == 4) & (sen < 2)) | ((nty == 0) & (r > 21.5))
    miss = ot & (nty == 0)
    edges = [21.5, 30, 45, 60, 80, 100, 120]
    slot = np.digitize(r, edges[1:-1])
    grp = np.digitize(pt, EDGES[1:-1])
    barrel, ps = np.abs(z) < 120, r < 60
    f = lambda m: dict(ot_simhits=int(m.sum()), missing=int((m & miss).sum()), rate=frac(miss[m], m.sum()))
    o = {"all": f(ot), "lower": f(ot & (sen == 0)), "upper": f(ot & (sen == 1)), "unassigned_sensor_missing": int((miss & (sen == 2)).sum()),
         "ncl_eq_0_among_linked": int(((t == 4) & (ncl == 0)).sum())}
    for g in range(6):
        o[f"pT {GN[g]}"] = f(ot & (grp == g))
    for k in range(6):
        o[f"slot {k + 1} (r {edges[k]}-{edges[k + 1]} cm)"] = f(ot & (slot == k))
    for nm, m in (("barrel PS", barrel & ps), ("barrel 2S", barrel & ~ps), ("endcap PS", ~barrel & ps), ("endcap 2S", ~barrel & ~ps)):
        o[nm] = f(ot & m)
    ntr = int(S["track"].max()) + 1
    tr_has_miss = np.zeros(ntr, bool); tr_has_miss[S["track"][miss]] = True
    tr_has_ot = np.zeros(ntr, bool); tr_has_ot[S["track"][ot]] = True
    o["tracks_with_ot_simhit"] = int(tr_has_ot.sum()); o["tracks_with_missing_ot_simhit"] = int(tr_has_miss.sum())
    o["missing_r_hist"] = np.histogram(r[miss], [0, 21.5, 30, 45, 60, 80, 100, 120, 300])[0].tolist()
    o["missing_abs_z_hist_0_300_step50"] = np.histogram(np.abs(z[miss]), np.arange(0, 301, 50))[0].tolist()
    # slot-level: lower OT simhit per radius slot incl. empty-type, vs slots with a cluster
    return o


if __name__ == "__main__":
    geo = np.load(HERE.parent / "l1-vs-offline/emulate/geo_mu.npz")["geo"]
    R = dict(mu=analyze(dict(np.load(RI / "hits_mu.npz")), geo), tt=analyze(dict(np.load(RI / "hits_tt.npz"))), missing_mu=missing(np.load(HERE / "simhits_mu.npz")))
    (HERE / "part1.json").write_text(json.dumps(R, indent=1))
    print("done")

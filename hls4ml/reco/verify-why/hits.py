"""Own hit-level checks of reco-why part 1 (no imports from their code).
(1) slot-level rates from reco-improve/hits_{mu,tt}.npz; (2) residual widths along phi-hat (independent of their eigen-axis choice);
(3) missing rates from reco-why/simhits_mu.npz with my own definitions. -> verify-why/hits.json
Run from hls4ml: ../../venv/bin/python reco/verify-why/hits.py"""
import json
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parents[2]
RI = B / "reco/reco-improve"
OUT = {}


def s1(x):
    a, b = np.percentile(x, [15.87, 84.13])
    return float((b - a) / 2)


def cov33(c):
    M = np.empty(c.shape[:-1] + (3, 3))
    xx, xy, yy, zz, yz, zx = (c[..., i] for i in range(6))
    M[..., 0, 0], M[..., 0, 1], M[..., 0, 2] = xx, xy, zx
    M[..., 1, 0], M[..., 1, 1], M[..., 1, 2] = xy, yy, yz
    M[..., 2, 0], M[..., 2, 1], M[..., 2, 2] = zx, yz, zz
    return M


def slots(H, s, geo=None):
    sim, cand, cov, n, mg = H["sim"][:, s], H["cand"][:, s], H["cov"][:, s], H["ncand"][:, s], H["merged"][:, s]
    T, K = np.nonzero(~np.isnan(sim[..., 0]))
    S, C, V, n, M = sim[T, K], cand[T, K], cov[T, K], n[T, K], mg[T, K]
    valid = ~np.isnan(C[..., 0])
    assert valid[:, 0].all(), "slot with a simhit but no first cluster"
    r = np.hypot(S[:, 0], S[:, 1])
    ph = np.stack([-S[:, 1] / r, S[:, 0] / r, np.zeros(len(r))], 1)
    d = C - S[:, None]  # [R,K,3]
    M0 = cov33(V[:, 0])
    ev, EV = np.linalg.eigh(M0)  # ascending
    u = EV[:, :, 1] * np.sign(np.einsum("ri,ri->r", EV[:, :, 1], ph))[:, None]  # precise axis, oriented along +phi
    dphi = np.einsum("rki,ri->rk", np.nan_to_num(d), u)
    dnorm = np.abs(np.einsum("ri,ri->r", d[:, 0], EV[:, :, 0]))
    sig_p, sig_c = np.sqrt(np.maximum(ev[:, 1], 0)), np.sqrt(np.maximum(ev[:, 2], 0))
    # along-strip axis = eigenvector of the largest eigenvalue
    w = EV[:, :, 2]
    dc = np.abs(np.einsum("ri,ri->r", d[:, 0], w))
    dist3 = np.where(valid, np.linalg.norm(np.nan_to_num(d), axis=2), np.inf)
    MA = cov33(np.nan_to_num(V)) + (5e-4) ** 2 * np.eye(3)
    MA[~valid] = np.eye(3)
    m2 = np.where(valid, np.einsum("rki,rkij,rkj->rk", np.nan_to_num(d), np.linalg.inv(MA), np.nan_to_num(d)), np.inf)
    return dict(dnorm=dnorm, T=T, K=K, S=S, n=n, M=M, valid=valid, dphi=dphi, sig_p=sig_p, sig_c=sig_c, dc=dc, near3=np.argmin(dist3, 1), nearM=np.argmin(m2, 1),
                barrel=np.abs(S[:, 2]) < 120, cls=np.where(sig_c < 0.1, 0, np.where(sig_c < 1.0, 1, 2)), geo=None if geo is None else geo[T, s, K, 0])


def rates(H, name, geo=None):
    o = {}
    pt = H["pt"]
    for s, sn in enumerate(("lower", "upper")):
        X = slots(H, s, geo)
        multi = X["n"] > 1
        pull = X["dphi"][:, 0] / X["sig_p"]
        big = np.abs(pull) > 5
        wrongM, wrong3 = X["nearM"] != 0, X["near3"] != 0
        r = dict(slots=int(len(multi)), multi=float(multi.mean()), merged_first=float(X["M"][:, 0].mean()),
                 wrong_first_errmetric=float(wrongM.mean()), wrong_first_3d=float(wrong3.mean()),
                 wrong_given_multi=float(wrongM[multi].mean()),
                 median_abs_dphi_um_when_wrong=float(1e4 * np.median(np.abs(X["dphi"][wrongM, 0]))),
                 over5sig=float(big.mean()), over5sig_frac_multi=float(multi[big].mean()), over5sig_frac_merged=float(X["M"][big, 0].mean()),
                 over5sig_frac_wrong=float(wrongM[big].mean()))
        tp = pt[X["T"]]
        r["multi_by_pt"] = {f"{a}-{b}": float(multi[(tp >= a) & (tp < b)].mean()) for a, b in ((0, 5), (5, 30), (30, 65), (65, 100), (100, 135), (135, 1e9)) if ((tp >= a) & (tp < b)).sum() > 100}
        r["merged_by_pt"] = {f"{a}-{b}": float(X["M"][(tp >= a) & (tp < b), 0].mean()) for a, b in ((0, 5), (5, 30), (30, 65), (65, 100), (100, 135), (135, 1e9)) if ((tp >= a) & (tp < b)).sum() > 100}
        r["wrong_by_pt"] = {f"{a}-{b}": float(wrongM[(tp >= a) & (tp < b)].mean()) for a, b in ((0, 5), (5, 30), (30, 65), (65, 100), (100, 135), (135, 1e9)) if ((tp >= a) & (tp < b)).sum() > 100}
        if name == "mu":
            clean = ~multi & ~X["M"][:, 0]
            wd = {}
            for reg, bm in (("barrel", X["barrel"]), ("endcap", ~X["barrel"])):
                for ci, cn in enumerate(("PS-p", "PS-s", "2S")):
                    for k in range(6):
                        m = clean & bm & (X["cls"] == ci) & (X["K"] == k)
                        if m.sum() < 300:
                            continue
                        x = X["dphi"][m, 0]
                        wd[f"{reg} {cn} slot{k + 1}"] = dict(n=int(m.sum()), stated_um=float(1e4 * np.median(X["sig_p"][m])), s1_um=1e4 * s1(x), bias_um=float(1e4 * np.mean(x)),
                                                            along_stated_cm=float(np.median(X["sig_c"][m])), along_s1_cm=s1(np.r_[X["dc"][m], -X["dc"][m]]), normal_median_um=float(1e4 * np.median(X["dnorm"][m])))
            r["widths"] = wd
            if X["geo"] is not None:
                r["barrel_rule_vs_geo_subdet5"] = float(np.mean((X["geo"][:, 1] == 5) == X["barrel"]))
        o[sn] = r
    return o


Hm = dict(np.load(RI / "hits_mu.npz"))
geo = np.load(B / "reco/l1-vs-offline/emulate/geo_mu.npz")["geo"]
OUT["mu"] = rates(Hm, "mu", geo)
OUT["tt"] = rates(dict(np.load(RI / "hits_tt.npz")), "tt")

# missing, from their flat simhit table but my own OT definition variants
S = dict(np.load(B / "reco/reco-why/simhits_mu.npz"))
ty, sen, r, z, ncl, nty = S["htype"], S["sensor"], S["r"], S["z"], S["ncl"], S["nty"]
none = nty == 0
OUT["simhits_table"] = dict(rows=int(len(ty)), tracks=int(len(S["pt"])),
                            no_cluster_any_type_r_gt_21p5=int((none & (r > 21.5)).sum()),
                            type4_first=int((ty == 4).sum()), type4_first_sensor_lt2=int(((ty == 4) & (sen < 2)).sum()),
                            linked_r_gt_21p5_but_no_type4=int((~none & (ncl == 0) & (r > 21.5)).sum()),
                            linked_r_gt_21p5_no_type4_first_types=np.unique(ty[~none & (ncl == 0) & (r > 21.5)], return_counts=True)[1].tolist(),
                            none_r_21p5_25_absz_gt_150=int((none & (r > 21.5) & (r < 25) & (np.abs(z) > 150)).sum()))
print(json.dumps(OUT, indent=1))
(Path(__file__).parent / "hits.json").write_text(json.dumps(OUT, indent=1))

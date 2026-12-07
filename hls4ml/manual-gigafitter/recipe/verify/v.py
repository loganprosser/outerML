"""independent verification of study E (writes only to recipe/verify/). Run: bash run.sh verify/v.py PART"""
import json, sys, os, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
import field as FL, fits_upgrade as FU, gfu as G

HERE = Path(__file__).resolve().parent
UP = G.HERE
f64 = torch.float64
_D = {}
TAB = {}


def corr(b, p, s, m, mode):
    h = b["h"]
    if mode == "zero":
        return h
    t = TAB["f"]
    if mode == "closed":
        d = FL.delta_closed(p, s * m, t)
    else:
        d = FL.delta_quad(p, s * m, lambda z: FL.interp(z, t[0], t[1]))
    hh = h.clone()
    hh[..., :2] = hh[..., :2] - d * m[..., None]
    return hh


def myfit(b, sel, steps, rem, always, mode):
    mk = b["mk"] * (1 - b["sens"]) if sel == "lower" else b["mk"].clone()
    p, _ = G.seed(*G.lower_view(b["h"], b["mk"], b["sens"]))
    s = G.chords(p, b["h"], mk)
    W = G.wmat(b["U"], b["lam"])
    for _ in range(steps):
        p, s = G.gn(p, s, corr(b, p, s, mk, mode), W, mk, None)
    rm = torch.zeros(len(p), dtype=torch.bool)
    if rem:
        hh = corr(b, p, s, mk, mode)
        r = (hh - G.helix(p, s)[0]) * mk[..., None]
        ch = torch.einsum("bni,bnij,bnj->bn", r, W, r) * mk
        i = ch.argmax(1)
        rm = (ch.max(1).values > 11.0) & (mk.sum(1) >= 5)
        mk2 = mk.clone()
        mk2[torch.arange(len(p))[rm], i[rm]] = 0
        p2, s2 = G.gn(p, s, corr(b, p, s, mk2, mode), W, mk2, None)
        if always:
            p, s = p2, s2
        else:
            p, s = torch.where(rm[:, None], p2, p), torch.where(rm[:, None], s2, s)
        mk = mk2
    return p, s, mk, rm


V = dict(U2F=("both", 2, True, True, "closed"), U2Fq=("both", 2, True, True, "quad"), U2F0=("both", 2, True, True, "zero"),
         U0F=("lower", 2, False, True, "closed"), U2LFd=("lower", 2, True, False, "closed"), U2LF=("lower", 2, True, True, "closed"))


def run(task):
    i, j, v = task
    torch.set_num_threads(1)
    b = FU.batch(_D["D"], _D["O"], i, j)
    with torch.no_grad():
        p, s, mk, rm = myfit(b, *V[v])
        e = G.errors(p, b).numpy()
        extra = None
        if v == "U2F":  # upper-hit diagnostics: |delta| per hit, helix z - hit z per hit, sens
            d = FL.delta_closed(p, s * mk, TAB["f"]).norm(dim=-1) * 1e4
            dz = (G.helix(p, s)[0][..., 2] - b["h"][..., 2]).abs()
            m = mk > 0
            sens = b["sens"]
            extra = dict(d_up=d[m & (sens > 0)].numpy(), d_lo=d[m & (sens == 0)].numpy(), dz_up=dz[m & (sens > 0)].numpy(), dz_lo=dz[m & (sens == 0)].numpy(),
                         zh_up=b["h"][..., 2][m & (sens > 0)].abs().numpy())
        return e, (-p[:, 0] / G.K_FF).numpy(), torch.asinh(p[:, 4]).numpy(), rm.numpy(), extra


def fits(D, O, v, procs=28, size=4096):
    _D.update(D=D, O=O)
    n = len(D["mk"])
    with Pool(procs) as pool:
        out = pool.map(run, [(i, min(i + size, n), v) for i in range(0, n, size)], chunksize=1)
    return [np.concatenate([o[k] for o in out]) for k in range(4)], [o[4] for o in out]


def s68(e):
    return G.s68(e)


def part_test():
    TAB["f"] = FL.tables(FL.load_table())
    R = np.load(HERE.parent / "recipe_fits.npz")
    fu = np.load(UP / "fits.npz")
    out = {}
    for name in ("test_prompt", "test_disp"):
        O = dict(np.load(G.OLD / f"{name}.npz")); D = dict(np.load(UP / "data" / f"{name}.npz"))
        G.NL[0] = int((D["mk"] * (1 - D["sens"])).sum(1).max())
        fd = np.load(UP.parent / "bias" / "data" / f"fix_{name}_reco.npz")
        mine = {}
        for v in V:
            (e, c, eta, rm), ex = fits(D, O, v)
            mine[v] = e
            r = dict(s68=[s68(e[:, i]) for i in range(5)], removed=float(rm.mean()), nonfinite=int((~np.isfinite(e)).sum()))
            ref = {"U2F": R[f"{name}|U2F|e"], "U2Fq": R[f"{name}|U2F|e"], "U2F0": fu[f"{name}|U2|e"], "U0F": fd["e_fix"], "U2LFd": fd["e_fixrm"], "U2LF": R[f"{name}|U2LF|e"]}[v]
            dd = np.abs(e - ref)
            r["max_abs_diff_vs_ref"] = np.nanmax(dd, 0).tolist()
            r["ref_s68"] = [s68(ref[:, i]) for i in range(5)]
            r["n_tracks_diff_gt_1e-3_sigma"] = [int((dd[:, i] > 1e-3 * s68(ref[:, i])).sum()) for i in range(5)]
            if v in ("U0F", "U2LFd"):
                rr = R[f"{name}|{v}|e"]; r["recipe_vs_D_max_abs"] = np.nanmax(np.abs(rr - ref), 0).tolist()
            if v == "U2F":
                r["removed_recipe"] = float(R[f"{name}|U2F|drop"].mean()); r["removal_flag_differs"] = int((rm != R[f"{name}|U2F|drop"].astype(bool)).sum())
                cat = {k: np.concatenate([x[k] for x in ex]) for k in ex[0]}
                q = lambda a: [float(np.quantile(a, x)) for x in (0.5, 0.9, 0.99, 1.0)]
                r["upper_hits"] = dict(n_up=len(cat["d_up"]), n_lo=len(cat["d_lo"]), frac_up_delta_zero=float((cat["d_up"] == 0).mean()), delta_um_up_q=q(cat["d_up"]), delta_um_lo_q=q(cat["d_lo"]),
                                       dz_cm_up_q=q(cat["dz_up"]), dz_cm_lo_q=q(cat["dz_lo"]), frac_up_hits_abs_z_gt_225=float((cat["zh_up"] > 225).mean()))
                # U3F recompute from lut_f.json
                L = json.load(open(HERE.parent / "lut_f.json"))
                u3 = np.stack([FU.apply_lut(L[t], R[f"{name}|U2F|e"][:, i], R[f"{name}|U2F|c"], R[f"{name}|U2F|eta"], t) for i, t in enumerate(G.PAR)], 1)
                r["U3F_from_lut_vs_stored_max"] = np.nanmax(np.abs(u3 - R[f"{name}|U3F|e"]), 0).tolist()
                r["c_eta_mine_vs_recipe_max"] = [float(np.nanmax(np.abs(c - R[f"{name}|U2F|c"]))), float(np.nanmax(np.abs(eta - R[f"{name}|U2F|eta"])))]
            out[f"{name}|{v}"] = r
            print(name, v, json.dumps(r)[:600], flush=True)
        np.savez(HERE / f"mine_{name}.npz", **mine)
    json.dump(out, open(HERE / "v_test.json", "w"), indent=1)


def part_train():
    TAB["f"] = FL.tables(FL.load_table())
    O = dict(np.load(G.OLD / "train_disp.npz")); D = dict(np.load(UP / "data" / "train_disp.npz"))
    G.NL[0] = int((D["mk"] * (1 - D["sens"])).sum(1).max())
    (e, c, eta, rm), _ = fits(D, O, "U2F")
    mirror = O["mirror"].astype(bool)
    L = {t: FU.fit_lut(e[:, i], c, eta, ~mirror if t == "z0" else np.ones(len(e), bool)) for i, t in enumerate(G.PAR)}
    Lr = json.load(open(HERE.parent / "lut_f.json"))
    res = dict(n=len(e), nonfinite=int((~np.isfinite(e)).any(1).sum()), removed=float(rm.mean()), lut_n={t: L[t]["n"] for t in L})
    res["lut_max_abs_diff_table"] = {t: max(abs(L[t]["table"][k] - Lr[t]["table"][str(k)]) for k in L[t]["table"]) for t in L}
    res["lut_same_keys"] = {t: sorted(map(int, Lr[t]["table"])) == sorted(L[t]["table"]) for t in L}
    res["lut_max_abs_diff_edges"] = {t: float(np.max(np.abs(np.array(L[t]["edges"]) - np.array(Lr[t]["edges"])))) for t in L}
    # train/test overlap on truth
    ov = {}
    for name in ("test_disp", "test_prompt"):
        T = np.load(G.OLD / f"{name}.npz")
        key = lambda X, n: set(map(tuple, np.round(np.stack([X["c_t"][:n] if n else X["c_t"], X["eta_t"][:n] if n else X["eta_t"], X["phi_t"][:n] if n else X["phi_t"]], 1), 7)))
        tr = set(map(tuple, np.round(np.stack([O["c_t"], O["eta_t"], O["phi_t"]], 1), 7)))
        te = key(T, 0)
        ov[name] = dict(n_test_unique=len(te), n_overlap_with_train=len(te & tr))
    res["truth_overlap_c_eta_phi"] = ov
    json.dump(res, open(HERE / "v_train.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


def part_rows():
    import evaluate as EV, evaluate_upgrade as EU
    EV.NB = 2000
    rec = json.load(open(HERE / "recipe.json"))
    raw = json.load(open(HERE.parent / "recipe_raw.json"))
    D = {n: dict(np.load(EV.HERE / "data" / f"{n}.npz")) for n in ("test_prompt", "test_disp")}
    D = {n: dict(pt=d["pt"], eta=d["eta"]) for n, d in D.items()}
    E, r = EU.load_rows()
    R = np.load(HERE.parent / "recipe_fits.npz")
    for v in ("U2F", "U3F", "U3Fnopt", "U0F", "U2LF", "U2LFd"):
        E[v] = {0: {t: R[f"{EV.SET[t]}|{v}|e"][:, i].astype(float) for i, t in enumerate(EV.PAR)}}
    out = {"n_tracks": {n: len(D[n]["pt"]) for n in D}}
    import fits_upgrade as FU2
    L = json.load(open(HERE.parent / "lut_f.json"))
    for t in L:
        L[t]["table"] = {int(k): v for k, v in L[t]["table"].items()}
    for name in ("test_prompt", "test_disp"):
        u3 = np.stack([FU2.apply_lut(L[t], R[f"{name}|U2F|e"][:, i], R[f"{name}|U2F|c"], R[f"{name}|U2F|eta"], t) for i, t in enumerate(EV.PAR)], 1)
        out[f"U3F_recomputed_max_abs_{name}"] = np.nanmax(np.abs(u3 - R[f"{name}|U3F|e"]), 0).tolist()
        nopt = np.concatenate([u3[:, :3], R[f"{name}|U2F|e"][:, 3:4], u3[:, 4:]], 1)
        out[f"U3Fnopt_recomputed_max_abs_{name}"] = np.nanmax(np.abs(nopt - R[f"{name}|U3Fnopt|e"]), 0).tolist()
    # 1 sigma all cells recomputed, max relative diff vs recipe.json
    md = {}
    for v in ("U0", "U2", "U3", "U2F", "U3F", "U3Fnopt", "U0F", "U2LF", "U2LFd"):
        c = EU.cell_s68(E[v][0], D)
        md[v] = max(abs(c[k] - rec["s68"][v][k]) / max(abs(rec["s68"][v][k]), 1e-12) for k in c if np.isfinite(c[k]))
        out.setdefault("all_all", {})[v] = [c[f"{t}|all|all"] for t in EV.PAR]
        out.setdefault("lengths", {})[v] = [len(E[v][0][t]) for t in EV.PAR]
    out["max_rel_diff_cells_vs_recipe"] = md
    # NN2 per seed
    nn = [[EV.s68(E["NN2"][s][t]) for t in EV.PAR] for s in EU.SEEDS]
    out["NN2_mean_sd"] = [np.mean(nn, 0).tolist(), np.std(nn, 0, ddof=1).tolist()]
    out["limit_all"] = [rec["s68"]["limit"][f"{t}|all|all"] for t in EV.PAR]
    # empty cells
    out["empty_cells"] = int(sum(EV.cell_mask(D[EV.SET[t]], g, b).sum() < 20 for t, g, b in EU.CELLS))
    # median pT by |eta|
    ae = np.abs(D["test_disp"]["eta"]); ETA = [0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4]
    out["median_pt"] = {v: [float(np.median(E[v][0]["pt"][(ae >= ETA[i]) & (ae < ETA[i + 1])])) for i in range(7)] for v in ("U0", "U2", "U2F", "U3F")}
    # bootstrap subset: same salt (reproduce) and a new salt
    EU._G.update(E=E, D=D)
    jobs = [((a, 0), (b, 0)) for a, b in (("U2F", "U3"), ("U3F", "U3"), ("U2F", "U2"), ("U3F", "U2F"), ("U3Fnopt", "U2F"), ("U2LF", "U0"))]
    jobs += [((a, 0), ("NN2", s)) for a in ("U3F", "U2LF") for s in EU.SEEDS]
    res = {}
    for salt in ("", "verifyA", "verifyB"):
        os.environ["RI_SALT"] = salt
        with Pool(24) as p:
            rr = p.map(EU.task, jobs, chunksize=1)
        for (a, b), w in rr:
            res.setdefault(f"{a[0]}|vs|{b[0]}", {}).setdefault(salt or "orig", []).append([w["all"][k] for k in "WTL"] + [w["per"]["pt"][k] for k in "WTL"])
    out["boot"] = {k: {s: np.mean(v, 0).tolist() for s, v in d.items()} for k, d in res.items()}
    out["recipe_wtl"] = {k: rec["wtl_mean"][k]["all"] for k in res if k in rec["wtl_mean"]}
    json.dump(out, open(HERE / "v_rows.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    dict(test=part_test, train=part_train, rows=part_rows)[sys.argv[1]]()

"""Problem 4 of the verifier: how many fit hits lie beyond |z| = 225 cm (no calibration hits there in study D), and does the field correction help or hurt on those tracks?
Per track: U2 (plain), U2F (study D table, extrapolated beyond 225 cm as built), U2Fc (same fit, the table frozen at its |z| = 225 cm value beyond that: beta(min(|z|, 225 cm))).
Groups: tracks with at least one fit hit beyond 225 cm vs none.  Test tracks only, nothing fitted.  Run: bash run.sh zlarge.py [--procs 28] -> zlarge.json"""
import argparse, json
from multiprocessing import Pool
import numpy as np, torch
import field as FL, fits_upgrade as FU, gfu as G, rfit as R

ZC = 225.0
_D = {}


def run(task):
    i, j = task
    torch.set_num_threads(1)
    b = FU.batch(_D["D"], _D["O"], i, j)
    with torch.no_grad():
        out = {}
        p, C, chi, s, mk = G.plain(b, "U2"); out["U2"] = G.errors(p, b).numpy()
        for n, t in (("U2F", R.TABS["field"]), ("U2Fc", R.TABS["cap"])):
            p, C, chi, s, mk = R.fit_field(b, "U2", t, True); out[n] = G.errors(p, b).numpy()
        m = G.fit_mask(b, G.SPEC["U2"][0]) > 0
        z = b["h"][..., 2].abs()
        up = b["sens"] > 0
        out["zmax"] = torch.where(m, z, torch.zeros_like(z)).amax(1).numpy()
        out["n_hits"] = np.array([m.sum().item(), (m & up).sum().item(), (m & ~up).sum().item()])
        out["n_far"] = np.array([(m & (z > ZC)).sum().item(), (m & up & (z > ZC)).sum().item(), (m & ~up & (z > ZC)).sum().item()])
        out["eta"] = torch.asinh(p[:, 4]).numpy()
    return out


def boot(e1, e2, n=1000, seed=7):
    rng = np.random.default_rng(seed); N = len(e1); d = []
    for _ in range(n):
        k = rng.integers(0, N, N); d.append(G.s68(e1[k]) - G.s68(e2[k]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=28); a = ap.parse_args()
    coef = FL.load_table()
    R.TABS.update(field=FL.tables(coef))
    zg = np.arange(0, 400.5, 0.5); be = FL.beta_poly(coef, np.minimum(zg, ZC))
    F = np.concatenate([[0], np.cumsum(0.5 * (be[1:] + be[:-1]) * 0.5)]); Gm = np.concatenate([[0], np.cumsum(0.5 * (F[1:] + F[:-1]) * 0.5)])
    R.TABS["cap"] = [torch.tensor(x, dtype=torch.float64) for x in (zg, be, F, Gm)]
    res = {}
    for name in ("test_prompt", "test_disp"):
        O = dict(np.load(G.OLD / f"{name}.npz")); D = dict(np.load(G.HERE / "data" / f"{name}.npz"))
        G.NL[0] = int((D["mk"] * (1 - D["sens"])).sum(1).max()); _D.update(D=D, O=O); n = len(D["mk"])
        with Pool(a.procs) as pool:
            o = pool.map(run, [(i, min(i + 4096, n)) for i in range(0, n, 4096)], chunksize=1)
        c = {k: np.concatenate([x[k] for x in o]) for k in ("U2", "U2F", "U2Fc", "zmax", "eta")}
        nh = sum(x["n_hits"] for x in o); nf = sum(x["n_far"] for x in o)
        far = c["zmax"] > ZC
        r = dict(tracks=n, tracks_far=int(far.sum()), frac_tracks_far=float(far.mean()), hits=nh.tolist(), hits_far=nf.tolist(),
                 frac_hits_far=(nf / nh).tolist(), frac_upper_hits_far=float(nf[1] / nh[1]), frac_lower_hits_far=float(nf[2] / nh[2]),
                 abs_eta_far_quantiles=np.quantile(np.abs(c["eta"][far]), [0, .25, .5, .75, 1]).tolist() if far.any() else None,
                 nonfinite={k: int((~np.isfinite(c[k])).any(1).sum()) for k in ("U2", "U2F", "U2Fc")})
        for gname, sel in (("far", far), ("near", ~far)):
            g = {}
            for pi, par in enumerate(G.PAR):
                e = {k: c[k][sel][:, pi] for k in ("U2", "U2F", "U2Fc")}
                g[par] = dict(U2=G.s68(e["U2"]), U2F=G.s68(e["U2F"]), U2Fc=G.s68(e["U2Fc"]),
                              median_U2=float(np.median(e["U2"])), median_U2F=float(np.median(e["U2F"])), median_U2Fc=float(np.median(e["U2Fc"])),
                              U2F_minus_U2_ci95=boot(e["U2F"], e["U2"]), U2F_minus_U2Fc_ci95=boot(e["U2F"], e["U2Fc"]))
            r[gname] = g
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k not in ("far", "near")}), flush=True)
    json.dump(res, open(R.HERE / "zlarge.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

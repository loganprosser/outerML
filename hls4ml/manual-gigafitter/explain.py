"""manual-gigafitter: what each net learned (best-seed 16x16 run of NN1 alone, NN2 alone, NN3 alone per target; test tracks) -> explain.json
  hits: per class (PS / 2S x barrel flat / barrel tilted / disk) measured / stated error = 1 sigma of (reco - sim hit) along each axis / stated sigma (test_prompt,
        reco_hits.npz sim positions)
  NN1: per class median error scale across / along the strips, median offset [um]
  NN2: per pT group: median error scale per hit position along the track (1st .. 6th hit) and per class; weight of its own estimate per parameter
  NN3: share of its correction that a table on (charge, |eta| 0.2, |c| octile) reproduces (in-sample, as an explanation only), R^2 of a linear fit on its inputs,
       1 sigma increase when one input group is shuffled (permutation importance, all tracks); the net is rebuilt with the run's saved scalers
Run through run.sh on a GPU."""
import json
from pathlib import Path

import numpy as np
import torch

import evaluate as EV
import gf as G

HERE = Path(__file__).resolve().parent
O = HERE.parents[1]
GROUPS3 = dict(params=range(0, 5), sigmas=range(5, 10), residuals=range(10, 22), pattern=list(range(22, 28)) + list(range(40, 46)) + [58],
               hit_rz=range(28, 40), hit_errors=range(46, 58), correlations=range(59, 69), chi2=range(69, 70))  # gf.track_feats with chi2


def best(cfg, t, h="16x16"):
    c = [r for r in EV.runs() if r["cfg"] == cfg and r["t"] == t and r["h"] == h and r["lr"] == "0.003"]
    return min(c, key=lambda r: r["hold_loss"]) if c else None


def classes(D):
    """per hit: PS / 2S (along-strip sigma) + barrel flat / barrel tilted / disk (direction of the module normal)"""
    U, lam = D["U"], D["lam"]
    h = D["h"]
    phi = np.arctan2(h[..., 1], h[..., 0])
    nr = np.abs(U[..., 0, 0] * np.cos(phi) + U[..., 1, 0] * np.sin(phi))
    ps = np.where(np.sqrt(lam[..., 2]) > 0.2, "2S", "PS")
    geo = np.where(np.abs(U[..., 2, 0]) > 0.9, "disk", np.where(nr > 0.995, "barrel flat", "barrel tilted"))
    return np.char.add(np.char.add(ps, "|"), geo)


def measured(D):
    """test_prompt: (reco - sim) along the across- / along-strip axes over the stated sigma, 1 sigma per class"""
    import fits as FT
    snn = FT.D.module("snn_train", O / "small-NN" / "z0d0_64x64" / "train.py")
    va = snn.load("direct", "ff_only", cols=[3])[2]
    R = np.load(O / "hls4ml" / "reco" / "reco-hits" / "reco_hits.npz")
    nh = (R["reco"][:, :, 0] != -999).sum(1)
    reco, sim = R["reco"][nh >= 3][va], R["sim"][nh >= 3][va]
    pu = np.full(D["mk"].shape + (2,), np.nan)
    for i in range(len(reco)):
        v = reco[i, :, 0] != -999
        o = np.argsort(np.linalg.norm(reco[i][v], axis=1))
        n = v.sum()
        assert np.allclose(reco[i][v][o], D["h"][i, :n]), i
        d = reco[i][v][o] - sim[i][v][o]
        U, lam = D["U"][i, :n], D["lam"][i, :n]
        pu[i, :n] = np.stack([np.einsum("nk,nk->n", d, U[:, :, 1]) / np.sqrt(lam[:, 1]), np.einsum("nk,nk->n", d, U[:, :, 2]) / np.sqrt(lam[:, 2])], 1)
    cl, mk = classes(D), D["mk"] > 0
    cl = np.where(mk, cl, "")
    out = {c: dict(n=int((cl == c).sum()), across=EV.s68(pu[..., 0][cl == c]), along=EV.s68(pu[..., 1][cl == c])) for c in np.unique(cl[mk])}
    return out | {"all": dict(n=int(mk.sum()), across=EV.s68(pu[..., 0][mk]), along=EV.s68(pu[..., 1][mk]))}


def nn1(t, D):
    r = best("1", t)
    if r is None:
        return None
    z = np.load(r["path"] + ".npz")["test_nn1"]  # [N, NS, 4] = offset across um, offset along um, log scale across, log scale along
    cl, mk = classes(D), D["mk"] > 0
    return {c: dict(n=int((mk & (cl == c)).sum()), scale_across=float(np.median(np.exp(z[..., 2][mk & (cl == c)]))),
                    scale_along=float(np.median(np.exp(z[..., 3][mk & (cl == c)]))), off_across_med=float(np.median(z[..., 0][mk & (cl == c)])),
                    off_across_s68=EV.s68(z[..., 0][mk & (cl == c)]), off_along_med=float(np.median(z[..., 1][mk & (cl == c)]))) for c in np.unique(cl[mk])} | {
        "all": dict(n=int(mk.sum()), scale_across=float(np.median(np.exp(z[..., 2][mk]))), scale_along=float(np.median(np.exp(z[..., 3][mk]))))}


def nn2(t, D, cfg="2"):
    r = best(cfg, t)
    if r is None:
        return None
    z = np.load(r["path"] + ".npz")
    g, cl, mk, pt = z["test_nn2_scale"], classes(D), D["mk"] > 0, D["pt"]
    out = dict(by_hit={}, by_class={}, weight={})
    for b, lab in enumerate(EV.BINS):
        m = (pt >= EV.PT[b]) & (pt < EV.PT[b + 1])
        out["by_hit"][lab] = [dict(across=float(np.median(np.exp(g[m, k, 0][mk[m, k]]))), along=float(np.median(np.exp(g[m, k, 1][mk[m, k]])))) for k in range(G.NS)]
        out["by_class"][lab] = {c: float(np.median(np.exp(g[m][..., 0][(mk & (cl == c))[m]]))) for c in np.unique(cl[mk])}
        if "test_nn2_weight" in z:
            out["weight"][lab] = {p: float(np.median(z["test_nn2_weight"][m, i])) for i, p in enumerate(("kappa", "phi0", "d", "z0", "tanl"))}
    return out


def table_share(corr, p):
    """share of corr reproduced by its median per (charge, |eta| 0.2, |c| octile) cell, in-sample"""
    c, eta = -p[:, 0] / G.K_FF, np.abs(np.arcsinh(p[:, 4]))
    key = (c > 0) * 1000 + np.minimum(eta // 0.2, 20).astype(int) * 10 + np.searchsorted(np.quantile(np.abs(c), np.linspace(0, 1, 9)[1:-1]), np.abs(c))
    tab = np.zeros_like(corr)
    for k in np.unique(key):
        tab[key == k] = np.median(corr[key == k])
    return float(1 - np.var(corr - tab) / np.var(corr))


def nn3(t, dev):
    r = best("3", t)
    if r is None:
        return None
    z = np.load(r["path"] + ".npz")
    ti = G.PAR.index(t)
    te, _ = G.load(HERE / "data" / f"{EV.SET[t]}.npz", dev)
    G.cache(te, ti, True)
    sc = {}
    for k, (med, s) in torch.load(r["path"] + ".sc.pt", map_location=dev).items():
        sc[k] = G.Scaler.__new__(G.Scaler)
        sc[k].med, sc[k].s = med, s
    with torch.no_grad():
        net = G.Pipe("3", [16, 16], t, sc).to(dev)
        net.load_state_dict(torch.load(r["path"] + ".pt", map_location=dev))
        b = G.sub(te, slice(None))
        e0 = net(b)[0].cpu().numpy()
        assert np.allclose(e0, z["test_e"], rtol=0, atol=1e-6 * np.abs(z["test_e"]).max()), "reloaded net differs"
        corr = z["test_nn3"].astype(float)
        pp = G.plain(b)[0].cpu().numpy()
        out = dict(table_share=table_share(corr, pp))
        X = sc["t2"](b["t2c"]).cpu().numpy().astype(np.float64)
        A = np.c_[X, np.ones(len(X))]
        coef = np.linalg.lstsq(A, corr, rcond=None)[0]
        out["linear_r2"] = float(1 - np.var(corr - A @ coef) / np.var(corr))
        base = EV.s68(e0)
        out["s68_all"], out["s68_plain"], out["permute"] = base, EV.s68(b["e_base"].cpu().numpy()), {}
        rng = np.random.default_rng(3)
        for g, cols in GROUPS3.items():
            bb = dict(b)
            t2 = b["t2c"].clone()
            perm = torch.tensor(rng.permutation(len(t2)), device=dev)
            t2[:, list(cols)] = t2[perm][:, list(cols)]
            bb["t2c"] = t2
            out["permute"][g] = float(EV.s68(net(bb)[0].cpu().numpy()) / base - 1)
    return out


def main():
    dev = torch.device("cuda")
    res = {}
    for n in ("test_prompt", "test_disp"):
        Dn = np.load(HERE / "data" / f"{n}.npz")
        D = {k: Dn[k].astype(np.float64) for k in ("h", "U", "lam", "mk", "pt", "eta")}
        if n == "test_prompt":
            res["hits_measured_over_stated"] = measured(D)
            print("measured", json.dumps(res["hits_measured_over_stated"]), flush=True)
        for t in G.PAR:
            if EV.SET[t] == n:
                res[t] = dict(nn1=nn1(t, D), nn2=nn2(t, D), nn2w=nn2(t, D, "2w"), nn3=nn3(t, dev))
                print(t, json.dumps(res[t]["nn3"]), flush=True)
    Path(HERE / "explain.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

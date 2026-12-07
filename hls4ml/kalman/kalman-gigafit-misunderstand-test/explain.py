"""manual-gigafitter: what each net learned (best-seed 16x16 run of NN1 alone, NN2 alone, NN3 alone per target; gun17 test) -> explain.json
  NN1: per stub class (PS/2S x barrel flat / barrel tilted / disk, lower hit vs bend hit): median error scale along x (precise) and v (strip), median offset [um];
       reference: kf-limit measured / stated error across the strips
  NN2: scattering scale and weight of its own estimate per pT bin; error scale per stub class
  NN3: share of its correction that a LUT (charge, |eta| 0.2, |c| octile) of the correction reproduces, R^2 of a linear fit on its inputs,
       1 sigma increase when one input group is shuffled (permutation importance, all tracks)
Run through run.sh (CPU)."""
import json
from pathlib import Path

import numpy as np
import torch

import evaluate as EV
import gf as G
import report as HR

HERE = Path(__file__).resolve().parent
LIMIT_RATIO = {"PS|barrel flat": 18.8 / 28.9, "PS|barrel tilted": 22.4 / 28.9, "PS|disk": 27.4 / 28.9, "2S|barrel flat": 17.5 / 26.0, "2S|disk": 25.8 / 26.0}  # kf-limit report.md
F = {k: i for i, k in enumerate(__import__("dump").FEAT1)}


def best(cfg, t, h="16x16"):
    c = [r for r in EV.runs() if r["cfg"] == cfg and r["t"] == t and r["h"] == h and r["lr"] == "0.003"]
    return min(c, key=lambda r: r["hold_loss"]) if c else None


def classes(f1):
    """stub class per measurement: PS/2S + barrel flat / barrel tilted / disk"""
    ps = np.where(f1[..., F["ps"]] > 0.5, "PS", "2S")
    geo = np.where(f1[..., F["barrel"]] < 0.5, "disk", np.where(np.abs(f1[..., F["nz"]]) > 0.05, "barrel tilted", "barrel flat"))
    return np.char.add(np.char.add(ps, "|"), geo)


def nn1(t, D):
    r = best("1", t)
    if r is None:
        return None
    z = np.load(r["path"] + ".npz")["test_nn1"]  # [N, NS, 2, 4] = du um, dv um, log scale u, log scale v
    cl, mk = classes(D["f1"]), D["mk"] > 0
    out = {}
    for k, kn in ((0, "lower"), (1, "bend")):
        for c in np.unique(cl[:, :, k][mk[:, :, k]]):
            m = mk[:, :, k] & (cl[:, :, k] == c)
            v = z[:, :, k][m]
            out[f"{kn}|{c}"] = dict(n=int(m.sum()), scale_u=float(np.median(np.exp(v[:, 2]))), scale_v=float(np.median(np.exp(v[:, 3]))) if k == 0 else None,
                                   du_med=float(np.median(v[:, 0])), du_s68=float(HR.s68(v[:, 0])), dv_med=float(np.median(v[:, 1])) if k == 0 else None,
                                   measured_over_stated=LIMIT_RATIO.get(c) if k == 0 else None)
    return out


def nn2(t, D, cfg="2"):
    r = best(cfg, t)
    if r is None:
        return None
    z = np.load(r["path"] + ".npz")
    pt = D["pt"]
    out = dict(scat={}, weight={}, scale={})
    for b in range(len(EV.BINS)):
        m = (pt >= EV.PT[b]) & (pt < EV.PT[b + 1])
        out["scat"][EV.BINS[b]] = float(np.median(z["test_nn2_scat"][m]))
        if "test_nn2_weight" in z:
            out["weight"][EV.BINS[b]] = {p: float(np.median(z["test_nn2_weight"][m, i])) for i, p in enumerate(("kappa", "phi0", "d", "z0", "tanl"))}
    ls, cl, mk = z["test_nn2_scale"], classes(D["f1"]), D["mk"] > 0  # ls [N, NS, 3] = lower u, lower v, bend u
    for c in np.unique(cl[:, :, 0][mk[:, :, 0]]):
        m = mk[:, :, 0] & (cl[:, :, 0] == c)
        out["scale"][c] = dict(u=float(np.median(np.exp(ls[..., 0][m]))), v=float(np.median(np.exp(ls[..., 1][m]))), measured_over_stated=LIMIT_RATIO.get(c))
    return out


def nn3(t, D, tr, te, mode):
    r = best("3", t)
    if r is None:
        return None
    z = np.load(r["path"] + ".npz")
    corr = z["test_nn3"].astype(float)
    p = D["p_kf"]
    lut = HR.lut(corr, p, p)
    out = dict(lut_share=float(1 - np.var(corr - lut) / np.var(corr)))
    beam, ti = t != "d0", G.PAR.index(t)
    # rebuild the net (scalers as in gf.main) and the cached NN3 inputs
    hold = torch.tensor((tr["meta"]["evt"] // 7) % 10 == 0)
    itr = torch.nonzero(~hold)[:, 0]
    with torch.no_grad():
        bs = G.sub(tr["b"], itr[:20000])
        R = G.Rmat(bs, bs["var"])
        dm0, z2 = torch.zeros_like(bs["m"]), torch.zeros_like(bs["th2"])
        x1, C1, c1 = G.gls(bs, R, dm0, z2, z2[:, 0], beam)
        x2, C2, c2 = G.gls(bs, R, dm0, bs["th2"], bs["th2pre"], beam)
        sc = dict(f1=G.Scaler(bs["f1"].reshape(-1, bs["f1"].shape[-1]), bs["mk"].reshape(-1)), t1=G.Scaler(G.track_feats(bs, x1, C1, c1, dm0, False)),
                  t2=G.Scaler(G.track_feats(bs, x2, C2, c2, dm0, True)))
        net = G.Pipe("3", [16, 16], t, beam, sc)
        net.load_state_dict(torch.load(r["path"] + ".pt", map_location="cpu"))
        b = dict(te["b"])
        G.cache(b, ti, beam)
        e0 = net(b)[0].numpy()
        assert np.allclose(e0, z["test_e"], atol=1e-6 * np.abs(z["test_e"]).max()), "reloaded net differs"
        X = sc["t2"](b["t2c"]).numpy()
        A = np.c_[X, np.ones(len(X))]
        coef = np.linalg.lstsq(A, corr, rcond=None)[0]
        out["linear_r2"] = float(1 - np.var(corr - A @ coef) / np.var(corr))
        groups = dict(params=range(0, 5), sigmas=range(5, 10), correlations=range(10, 20), chi2=range(20, 22), n_stubs=range(22, 23), pattern=range(23, 34),
                      residuals=range(34, 66), masks=range(66, 82), stub_rz=range(82, 98))
        base = HR.s68(e0)
        out["s68_all"] = float(base)
        out["permute"] = {}
        rng = np.random.default_rng(3)
        for g, cols in groups.items():
            bb = dict(b)
            t2 = b["t2c"].clone()
            perm = torch.tensor(rng.permutation(len(t2)))
            t2[:, list(cols)] = t2[perm][:, list(cols)]
            bb["t2c"] = t2
            out["permute"][g] = float(HR.s68(net(bb)[0].numpy()) / base - 1)
    return out


def main():
    torch.set_num_threads(16)
    res = {}
    for mode, te_f, tr_f, ts in (("beam", "g17_0", "tr_0", ("z0", "phi", "pt", "eta")), ("free", "g17_1", "w_1", ("d0",))):
        Dn = np.load(HERE / "data" / f"{te_f}.npz")
        D = {k: Dn[k] for k in ("f1", "mk", "pt", "eta", "p_kf")}
        te = dict(zip(("b", "meta"), G.load(HERE / "data" / f"{te_f}.npz", "cpu")))
        tr = dict(zip(("b", "meta"), G.load(HERE / "data" / f"{tr_f}.npz", "cpu")))
        for t in ts:
            res[t] = dict(nn1=nn1(t, D), nn2=nn2(t, D), nn2w=nn2(t, D, "2w"), nn3=nn3(t, D, tr, te, mode))
            print(t, json.dumps(res[t]["nn3"]), flush=True)
    Path(HERE / "explain.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

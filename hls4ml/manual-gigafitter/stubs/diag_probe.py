"""diag_probe.py: how often does an NN1 net (cfg 1) produce non-finite / diverged fits, by dataset x fit mode?  nets: states saved by diag_nn1_skips.py (--pt diag/d0_s1.pt: bad-step states + final)
and trained beam-mode runs (runs/1_z0..).  Output diag/probe.json.  Usage: diag_probe.py"""
import json, sys
import numpy as np, torch
import gfs
from diag_nn1_skips import stages, first_stage, cond

G = gfs.G
dev = torch.device("cuda")
gfs.set_ns(gfs.ns_all())


class Sc(G.Scaler):
    def __init__(self, med, s):
        self.med, self.s = med, s


def mknet(target, state, sc):
    net = G.Pipe("1", [16, 16], target, {k: Sc(*v) for k, v in sc.items()}).to(dev)
    net.load_state_dict(state)
    return net.eval()


def probe(net, data, mode, t):
    gfs.set_beam(mode == "beam")
    b, m = DATA[data]
    G.cache(b, t, False)
    ix = torch.nonzero(b["ok"])[:, 0]
    b2 = G.sub(b, ix)
    keep = ("nst", "pt")

    def one(c):
        with torch.no_grad():
            D = stages(net, c, backward=False)
        st = first_stage(D)
        return dict(st=st, R=D["R_seed_nn1"].cpu().numpy(), d1=D["p1_absd"].cpu().numpy(), nst=c["mk"].sum(1).cpu().numpy(), cond=D["N1_cond"].cpu().numpy())
    out = G.chunks(b2, len(ix), one)
    cat = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    ixn = ix.cpu().numpy()
    pt, eta = m["pt"][ixn], m["eta"][ixn]
    bad = cat["st"] != "none"
    r = dict(n=int(len(ix)), n_nonfinite=int(bad.sum()), stages={s: int((cat["st"] == s).sum()) for s in set(cat["st"][bad])},
             n_R_seed_lt_100cm=int((cat["R"] < 100).sum()), n_absd_gt_3cm=int((cat["d1"] > 3).sum()), n_absd_gt_100cm=int((cat["d1"] > 100).sum()),
             n_cond_gt_1e6=int((cat["cond"] > 1e6).sum()))
    if bad.any():
        r["bad_pt"], r["bad_nst"], r["bad_eta"] = pt[bad].tolist(), cat["nst"][bad].tolist(), eta[bad].tolist()
    r["frac_pt_gt_50"], r["frac_nst_le_6"] = float((pt > 50).mean()), float((cat["nst"] <= 6).mean())
    r["frac_pt_gt_50_and_nst_le_6"] = float(((pt > 50) & (cat["nst"] <= 6)).mean())
    bs = (pt > 50) & (cat["nst"] <= 6)
    r["n_pt_gt_50_nst_le_6"] = int(bs.sum())
    r["nonfinite_in_pt_gt_50_nst_le_6"] = int((bad & bs).sum())
    return r


DATA = {}
for name in ("w_1", "tr_0"):
    b, m = gfs.load(name, "hl", dev=dev)
    hold = (m["evt"] // 7) % 10 == 0
    b = G.sub(b, torch.tensor(~hold, device=dev))
    m = {k: v[~hold] for k, v in m.items()}
    DATA[name] = (b, m)
res = {}
P = torch.load("diag/d0_s1.pt", map_location=dev)
tests = [("d0 s1 final (free-trained)", "d0", P["final"], P["sc"]), ("d0 s1 first bad step", "d0", P["states"][0], P["sc"])]
for sd in (1, 2):
    sc = torch.load(f"runs/1_z0_16x16_lr0.003_s{sd}.sc.pt", map_location=dev)
    tests.append((f"z0 s{sd} (beam-trained, final)", "z0", torch.load(f"runs/1_z0_16x16_lr0.003_s{sd}.pt", map_location=dev), sc))
for nm, tgt, state, sc in tests:
    net = mknet(tgt, state, sc)
    t = G.PAR.index(tgt)
    for data in ("w_1", "tr_0"):
        for mode in ("free", "beam"):
            res[f"{nm} | {data} | {mode}"] = r = probe(net, data, mode, t)
            print(nm, data, mode, {k: v for k, v in r.items() if not k.startswith("bad_")}, flush=True)
json.dump(res, open("diag/probe.json", "w"))

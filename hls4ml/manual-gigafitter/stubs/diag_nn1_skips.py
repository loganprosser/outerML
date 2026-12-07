"""diag_nn1_skips.py: train_nets.py's NN1-alone training loop (cfg 1) with instrumentation. At every step whose loss or gradient is non-finite it saves the batch indices, the
per-track stage at which non-finite values first appear, and track properties; saves the net state at that step (for diag_probe.py).
  diag_nn1_skips.py --target d0 --seed 1 --out diag/d0_s1     (same arguments / defaults as train_nets.py; no checkpointing of results, no evaluation)"""
import argparse, json, math, time
import numpy as np, torch
import gfs

G = gfs.G
PAR = G.PAR
f64 = torch.float64


def cond(N):
    d = 1 / torch.sqrt(torch.diagonal(N, dim1=1, dim2=2))
    return torch.linalg.cond(d[:, :, None] * N * d[:, None, :])


def stages(net, bb, backward=True):
    """NN1-alone forward of Pipe, written out; per-track flags for the first stage that is non-finite + diagnostics (all tensors [B])"""
    B, NS = len(bb["h"]), G.NS
    h, lam, U, mk = bb["h"], bb["lam"], bb["U"], bb["mk"]
    o = net.nn1(net.sc["f1"](bb["f1"].reshape(B * NS, -1))).double().reshape(B, NS, 4)
    o.retain_grad() if o.requires_grad else None
    oc = o.clamp(-3, 3)
    sd = torch.sqrt(lam)
    h1 = h + (U[..., :, 1] * (oc[..., :1] * sd[..., 1:2]) + U[..., :, 2] * (oc[..., 1:2] * sd[..., 2:3])) * mk[..., None]
    lam1 = lam * torch.exp(2 * torch.cat([torch.zeros(B, NS, 1, dtype=f64, device=h.device), oc[..., 2:]], -1))
    D = {}
    D["o_fin"] = torch.isfinite(o).all(-1).all(-1)
    D["o_absmax"] = (oc * mk[..., None]).abs().amax((1, 2))
    D["o_sat"] = ((oc.abs() >= 3 - 1e-9) & (mk[..., None] > 0)).sum((1, 2))
    # seed of the moved hits
    x, y = h1[..., 0], h1[..., 1]
    A = torch.stack([x, y, torch.ones_like(x)], -1) * mk[..., None]
    sol = torch.linalg.solve_ex(A.transpose(1, 2) @ A, -(A.transpose(1, 2) @ ((x * x + y * y) * mk)[..., None]))
    D["seed_solve_info"] = sol[1]
    abc = sol[0][..., 0]
    R2 = (abc[:, 0] / 2) ** 2 + (abc[:, 1] / 2) ** 2 - abc[:, 2]
    D["R2"] = R2
    p, s = G.seed(h1, mk)
    D["seed_fin"] = torch.isfinite(p).all(1) & torch.isfinite(s).all(1)
    D["R_seed_nn1"] = 1 / p[:, 0].abs()
    W = G.wmat(U, lam1)
    D["W_fin"] = torch.isfinite(W).all(-1).all(-1).all(-1)
    first = {}
    for k in range(G.N_GN):
        Np = G.normal(p, s, h1, W, mk, None)[0]
        D[f"N{k}_fin"] = torch.isfinite(Np).all(-1).all(-1)
        Nc = torch.where(torch.isfinite(Np), Np, torch.eye(5, dtype=f64, device=h.device))
        dg = torch.diagonal(Np, dim1=1, dim2=2)
        D[f"N{k}_mindiag"] = dg.min(1).values
        d = 1 / torch.sqrt(dg)
        L, info = torch.linalg.cholesky_ex(d[:, :, None] * Np * d[:, None, :])
        D[f"N{k}_chol_info"] = info
        D[f"N{k}_cond"] = cond(Nc)
        p, s = G.gn(p, s, h1, W, mk, None)
        D[f"p{k}_fin"] = torch.isfinite(p).all(1) & torch.isfinite(s).all(1)
        D[f"p{k}_absd"] = p[:, 2].abs()
    Np, _, _, _, _, chi = G.normal(p, s, h1, W, mk, None)
    dgf = torch.diagonal(Np, dim1=1, dim2=2)
    D["Nf_mindiag"] = dgf.min(1).values
    dd = 1 / torch.sqrt(dgf)
    D["Nf_chol_info"] = torch.linalg.cholesky_ex(dd[:, :, None] * Np * dd[:, None, :])[1]
    D["Nf_cond"] = cond(torch.where(torch.isfinite(Np), Np, torch.eye(5, dtype=f64, device=h.device)))
    C2 = G.solve(Np, torch.zeros_like(p))[1]
    D["C_fin"] = torch.isfinite(C2).all(-1).all(-1)
    e = G.errors(p, bb)[:, net.t]
    f2 = net.sc["t2"](G.track_feats(bb, p, C2, G.frame_res(p, s, h1, mk), chi))
    D["f2_fin"] = torch.isfinite(f2).all(1)
    sig = bb["s_ref"] * torch.exp(net.sh(f2)[:, 0].double().clamp(-5, 5))
    D["e_fin"], D["sig_fin"] = torch.isfinite(e), torch.isfinite(sig)
    D["e"], D["sig"] = e.detach(), sig.detach()
    ok = bb["ok"] & torch.isfinite(e) & torch.isfinite(sig)
    loss = (torch.log(sig / bb["s_ref"]) + 0.5 * (e.clamp(-G.CLIPW * bb["s_ref"], G.CLIPW * bb["s_ref"]) / sig) ** 2).mean()
    D["loss"] = loss
    if backward and o.requires_grad:
        net.zero_grad()
        if torch.isfinite(loss):
            loss.backward()
            D["grad_o_fin"] = torch.isfinite(o.grad).all(-1).all(-1)
    for k in list(D):
        if isinstance(D[k], torch.Tensor) and k != "loss":
            D[k] = D[k].detach()
    return D


def first_stage(D):
    names = ["o_fin", "W_fin", "seed_fin", "N0_fin", "p0_fin", "N1_fin", "p1_fin", "C_fin", "f2_fin", "e_fin", "sig_fin"]
    st = np.full(len(D["o_fin"]), "none", dtype=object)
    for n in reversed(names):
        st[(~D[n]).cpu().numpy()] = n
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="d0")
    ap.add_argument("--hidden", type=int, nargs="+", default=[16, 16])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = "1"
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    t = PAR.index(a.target)
    beam = a.target != "d0"
    gfs.set_ns(gfs.ns_all()); gfs.set_beam(beam)
    tra, mtra = gfs.load("tr_0" if beam else "w_1", "hl", dev=dev)
    hold = torch.tensor((mtra["evt"] // 7) % 10 == 0, device=dev)
    tr, ho = G.sub(tra, ~hold), G.sub(tra, hold)
    hn = hold.cpu().numpy()
    mtr = {k: v[~hn] for k, v in mtra.items()}
    del tra
    for bb in (tr, ho):
        G.cache(bb, t, False)
    itr = torch.nonzero(tr["ok"])[:, 0]
    with torch.no_grad():
        bs = G.sub(tr, itr[torch.randperm(len(itr), device=dev)[:20000]])
        p1, s1 = G.seed(bs["h"], bs["mk"])
        W = G.wmat(bs["U"], bs["lam"])
        C1 = G.solve(G.normal(p1, s1, bs["h"], W, bs["mk"], None)[0], torch.zeros_like(p1))[1]
        p, C, chi, s = G.plain(bs)
        sc = dict(f1=G.Scaler(bs["f1"].reshape(-1, bs["f1"].shape[-1]), bs["mk"].reshape(-1)),
                  t1=G.Scaler(G.track_feats(bs, p1, C1, G.frame_res(p1, s1, bs["h"], bs["mk"]))),
                  t2=G.Scaler(G.track_feats(bs, p, C, G.frame_res(p, s, bs["h"], bs["mk"]), chi)))
        del bs
    net = G.Pipe(cfg, a.hidden, a.target, sc).to(dev)
    print("n_train", len(itr), "of", len(tr["h"]), flush=True)
    # plain-fit properties of every training track (for the comparison population)
    with torch.no_grad():
        def plainprops(c):
            p0, s0 = G.seed(c["h"], c["mk"])
            p, C, chi, s = G.plain(c)
            Np = G.normal(p, s, c["h"], G.wmat(c["U"], c["lam"]), c["mk"], None)[0]
            return torch.stack([1 / p0[:, 0].abs(), cond(Np), p[:, 2].abs(), p[:, 3].abs()], 1)
        pp = torch.cat(G.chunks(tr, len(tr["h"]), plainprops)).cpu().numpy()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    g = torch.Generator(device=dev).manual_seed(a.seed)
    ev, states, skipped = [], [], 0
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ix = itr[torch.randint(len(itr), (a.batch,), device=dev, generator=g)]
        bb = G.sub(tr, ix)
        e_, sg_ = net(bb)[:2]
        loss = (torch.log(sg_ / bb["s_ref"]) + 0.5 * (e_.clamp(-G.CLIPW * bb["s_ref"], G.CLIPW * bb["s_ref"]) / sg_) ** 2).mean()
        opt.zero_grad()
        if torch.isfinite(loss):
            loss.backward()
        gn_ = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        bad_loss, bad_grad = not bool(torch.isfinite(loss)), not bool(torch.isfinite(gn_))
        if bad_loss or bad_grad:
            skipped += 1
            state = {k: v.clone() for k, v in net.state_dict().items()}
            D = stages(net, bb)
            st = first_stage(D)
            nf = np.flatnonzero(st != "none")
            if "grad_o_fin" in D:
                nf_g = np.flatnonzero(~D["grad_o_fin"].cpu().numpy())
            else:
                nf_g = np.array([], int)
            ixc = ix.cpu().numpy()
            rec = dict(step=step, bad_loss=bad_loss, bad_grad=bad_grad, lr=float(sch.get_last_lr()[0]), n_bad_tracks=int(len(nf)), n_bad_grad_tracks=int(len(nf_g)),
                       batch_idx=ixc.tolist(), bad_pos=nf.tolist(), bad_stage=[st[i] for i in nf], bad_grad_pos=nf_g.tolist(), bad_idx=ixc[nf].tolist())
            tracks = []
            for i in list(nf) + [j for j in nf_g if j not in set(nf)]:
                gi = int(ixc[i])
                def v(k):
                    x = D[k][i]; return float(x) if x.dtype.is_floating_point else int(x)
                tracks.append(dict(pos=int(i), idx=gi, evt=int(mtr["evt"][gi]), tp=int(mtr["tp"][gi]), pt=float(mtr["pt"][gi]), eta=float(mtr["eta"][gi]), d0h=float(mtr["d0h"][gi]),
                                   nst=int(tr["mk"][gi].sum()), stage=str(st[i]), R_plain_seed=float(pp[gi, 0]), cond_plain=float(pp[gi, 1]), d_plain=float(pp[gi, 2]), z0_plain=float(pp[gi, 3]),
                                   R_seed_nn1=v("R_seed_nn1"), R2=v("R2"), seed_info=v("seed_solve_info"), N0_cond=v("N0_cond"), N1_cond=v("N1_cond"), N0_info=v("N0_chol_info"), N1_info=v("N1_chol_info"),
                                   N0_mindiag=v("N0_mindiag"), N1_mindiag=v("N1_mindiag"), o_absmax=v("o_absmax"), o_sat=v("o_sat"), absd1=v("p1_absd"), ok=bool(tr["ok"][gi]),
                                   grad_bad=bool(i in set(nf_g.tolist()))))
            rec["tracks"] = tracks
            ev.append(rec); states.append(state)
            print("BAD step", step, "loss" if bad_loss else "", "grad" if bad_grad else "", "n_tracks", len(nf), "grad tracks", len(nf_g), set(st[nf]), flush=True)
            opt.zero_grad()
        else:
            opt.step()
        sch.step()
        if step % 1000 == 0:
            print(step, float(loss.detach()), f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(target=a.target, seed=a.seed, skipped=skipped, events=ev, n_train=len(itr)), open(a.out + ".json", "w"))
    torch.save(dict(states=states, steps=[e["step"] for e in ev], final=net.state_dict(), sc={k: (v.med, v.s) for k, v in sc.items()}), a.out + ".pt")
    np.save(a.out + "_plainprops.npy", pp[itr.cpu().numpy()])
    print("skipped", skipped)


if __name__ == "__main__":
    main()

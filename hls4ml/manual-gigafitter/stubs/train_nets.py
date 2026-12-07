"""manual-gigafitter/stubs: ../gf.py's training (main(), same pipeline Pipe, loss, optimiser, schedule, checkpoint rule) on the official-stub hits (gfs.py: kf-holistic error conventions, beam line in beam mode).
Base = the Lorentz-shifted hits.  Targets z0, phi, pt, eta: beam mode, train = trA+trB (kf-nn holdout split: hold = (evt // 7) % 10 == 0), test = gun17 prompt; d0: free mode, wA+wB, test = gun17 extended.
Also evaluates the PU200 muons (nothing refitted).  Outputs runs/NAME.{json,npz,pt,sc.pt}: test_e / test_sig, hold_e, pu_e (errors of the target parameter, report units) in the order of data/g17_{0,1}.npz, data/pu_{0,1}.npz.
  train_nets.py --cfg 123 --target z0 --hidden 16 16 --seed 1 --out runs/x   [--steps 8000 --lr 3e-3 --batch 2048]"""
import argparse
import json
import math
import time

import numpy as np
import torch

import gfs

G = gfs.G
PAR = G.PAR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="")
    ap.add_argument("--target", required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[16, 16])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None, help="first N training tracks only (debug)")
    a = ap.parse_args()
    a.hidden = [h for h in a.hidden if h > 0]
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    t = PAR.index(a.target)
    beam = a.target != "d0"
    c = 0 if beam else 1
    gfs.set_ns(gfs.ns_all())
    gfs.set_beam(beam)
    tra, mtra = gfs.load("tr_0" if beam else "w_1", "hl", dev=dev, limit=a.limit)
    hold = torch.tensor((mtra["evt"] // 7) % 10 == 0, device=dev)
    tr, ho = G.sub(tra, ~hold), G.sub(tra, hold)
    del tra
    te, mte = gfs.load(f"g17_{c}", "hl", dev=dev)
    pu = gfs.load(f"pu_{c}", "hl", dev=dev)[0] if (gfs.DATA / f"pu_{c}.npz").exists() else None
    keep = "1" not in a.cfg and "2" not in a.cfg
    for bb in (tr, ho, te) + ((pu,) if pu is not None else ()):
        G.cache(bb, t, keep)
    itr = torch.nonzero(tr["ok"])[:, 0]
    with torch.no_grad():  # input scalers from the plain chain on 20k training tracks
        bs = G.sub(tr, itr[torch.randperm(len(itr), device=dev)[:20000]])
        p1, s1 = G.seed(bs["h"], bs["mk"])
        W = G.wmat(bs["U"], bs["lam"])
        C1 = G.solve(G.normal(p1, s1, bs["h"], W, bs["mk"], None)[0], torch.zeros_like(p1))[1]
        p, C, chi, s = G.plain(bs)
        sc = dict(f1=G.Scaler(bs["f1"].reshape(-1, bs["f1"].shape[-1]), bs["mk"].reshape(-1)),
                  t1=G.Scaler(G.track_feats(bs, p1, C1, G.frame_res(p1, s1, bs["h"], bs["mk"]))),
                  t2=G.Scaler(G.track_feats(bs, p, C, G.frame_res(p, s, bs["h"], bs["mk"]), chi)))
        del bs
    torch.save({k: (v.med, v.s) for k, v in sc.items()}, a.out + ".sc.pt")
    net = G.Pipe(a.cfg, a.hidden, a.target, sc).to(dev)
    nm = {k: G.mults(m.n_in, a.hidden, m.head.out_features) for k, m in (("nn1", getattr(net, "nn1", None)), ("nn2", getattr(net, "nn2", None)), ("nn3", getattr(net, "nn3", None))) if m is not None}

    def lossf(e, sig, s):
        return (torch.log(sig / s) + 0.5 * (e.clamp(-G.CLIPW * s, G.CLIPW * s) / sig) ** 2).mean()

    def evalset(bb):
        o = G.chunks(bb, len(bb["h"]), lambda c_: net(c_)[:2])
        return torch.cat([x[0] for x in o]).detach(), torch.cat([x[1] for x in o]).detach()

    def okloss(bb, e, sg):
        m = bb["ok"] & torch.isfinite(e) & torch.isfinite(sg)
        return float(lossf(e[m], sg[m], bb["s_ref"][m])), int((~m).sum())

    res = dict(cfg=a.cfg, target=a.target, hidden=a.hidden, seed=a.seed, lr=a.lr, steps=a.steps, mults=nm, curve=[], nhits=float(tr["mk"].sum(1).mean()), n_train=len(itr), skipped=0, mode="beam" if beam else "free",
               n_hold=int(len(ho["h"])), NS=G.NS)
    t0 = time.time()
    if a.cfg:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
        g = torch.Generator(device=dev).manual_seed(a.seed)
        best, best_state = math.inf, None
        t_eval = 0.0
        for step in range(1, a.steps + 1):
            bb = G.sub(tr, itr[torch.randint(len(itr), (a.batch,), device=dev, generator=g)])
            loss = lossf(*net(bb)[:2], bb["s_ref"])
            opt.zero_grad()
            if torch.isfinite(loss):
                loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)):
                res["skipped"] += 1
                opt.zero_grad()
            else:
                opt.step()
            sch.step()
            if step % a.eval_every == 0 or step == a.steps:
                te0 = time.time()
                with torch.no_grad():
                    eh, sh = evalset(ho)
                    lh, _ = okloss(ho, eh, sh)
                res["curve"].append((step, float(loss.detach()), lh, G.s68(eh.cpu().numpy())))
                if lh < best:
                    best, best_state = lh, {k: v.clone() for k, v in net.state_dict().items()}
                t_eval += time.time() - te0
                print(step, f"train {float(loss.detach()):.4f} hold {lh:.4f} hold s68 {res['curve'][-1][3]:.4g}  {time.time() - t0:.0f}s", flush=True)
        net.load_state_dict(best_state)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        res["train_loop_s"] = time.time() - t0 - t_eval
        res["s_per_1000_steps"] = 1000 * res["train_loop_s"] / a.steps
        if dev.type == "cuda":
            res["gpu_max_allocated_MB"] = torch.cuda.max_memory_allocated() / 1e6
            res["gpu_max_reserved_MB"] = torch.cuda.max_memory_reserved() / 1e6
    net.eval()
    with torch.no_grad():
        out = {}
        for name, bb in (("train", G.sub(tr, itr[:200000])), ("hold", ho), ("test", te)) + ((("pu", pu),) if pu is not None else ()):
            e, sg = evalset(bb)
            res[f"{name}_loss"], res[f"{name}_bad"] = okloss(bb, e, sg)
            if name != "train":
                out[f"{name}_e"], out[f"{name}_sig"] = e.cpu().numpy(), sg.float().cpu().numpy()
                res[f"{name}_s68"] = G.s68(out[f"{name}_e"])
            if name == "test":
                ex = G.chunks(bb, len(bb["h"]), lambda c_: net(c_, extra=True)[2])
                for k in ex[0]:
                    out[f"test_{k}"] = torch.cat([q[k] for q in ex]).float().cpu().numpy()
    res["time_s"] = time.time() - t0
    np.savez_compressed(a.out + ".npz", **out)
    torch.save(net.state_dict(), a.out + ".pt")
    json.dump(res, open(a.out + ".json", "w"))
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main()

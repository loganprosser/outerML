"""diag_repro.py: replay the saved bad tracks of diag/d0_s1.json with the saved net state: whole batch of 2048, the track alone, chunks of 8192; which tracks fail in beam mode."""
import json
import numpy as np, torch
import gfs
from diag_nn1_skips import stages, first_stage
G = gfs.G
dev = torch.device("cuda")
gfs.set_ns(gfs.ns_all())
gfs.set_beam(False)
tra, mtra = gfs.load("w_1", "hl", dev=dev)
hold = torch.tensor((mtra["evt"] // 7) % 10 == 0, device=dev)
tr = G.sub(tra, ~hold)
G.cache(tr, 0, False)
ev = json.load(open("diag/d0_s1.json"))["events"]
P = torch.load("diag/d0_s1.pt", map_location=dev)


class Sc(G.Scaler):
    def __init__(self, med, s):
        self.med, self.s = med, s


net = G.Pipe("1", [16, 16], "d0", {k: Sc(*v) for k, v in P["sc"].items()}).to(dev)
out = []
for e, st in zip(ev, P["states"]):
    net.load_state_dict(st)
    net.eval()
    ix = torch.tensor(e["batch_idx"], device=dev)
    bad = [t["pos"] for t in e["tracks"]]
    r = dict(step=e["step"], idx=[t["idx"] for t in e["tracks"]])
    for mode in ("free", "beam"):
        gfs.set_beam(mode == "beam")
        G.cache(tr, 0, False)  # s_ref depends on the mode
        for how in ("batch2048", "alone", "chunk8192"):
            with torch.no_grad():
                if how == "batch2048":
                    D = stages(net, G.sub(tr, ix), backward=False); pos = bad
                elif how == "alone":
                    D = stages(net, G.sub(tr, ix[bad]), backward=False); pos = list(range(len(bad)))
                else:
                    j = int(bad[0]); ch = ix[(j // 8192) * 0: 0] if False else ix
                    D = stages(net, G.sub(tr, torch.cat([ix, ix[:6000]])), backward=False); pos = bad
            st_ = first_stage(D)
            r[f"{mode}_{how}"] = dict(stage=[str(st_[i]) for i in pos], info_final=[int(D["Nf_chol_info"][i]) for i in pos], cond_final=[float(D["Nf_cond"][i]) for i in pos],
                                      absd1=[float(D["p1_absd"][i]) for i in pos], mindiag_final=[float(D["Nf_mindiag"][i]) for i in pos])
    out.append(r)
    print(json.dumps(r), flush=True)
json.dump(out, open("diag/repro.json", "w"))

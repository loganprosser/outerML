"""verifier: exact-projection official model vs plain fit, first 3000 test_disp tracks (re-run of the builder's unsaved t_exact check)"""
import numpy as np, torch, gf, kfr
b, _ = gf.load("/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/data/test_disp.npz", "cpu"); b = gf.sub(b, slice(0, 3000))
torch.set_num_threads(8)
with torch.no_grad():
    gf.N_GN = 2; p, C, _, _ = gf.plain(b); ep = gf.errors(p, b).numpy()
    s = {k: gf.s68(ep[:, i]) for i, k in enumerate(gf.PAR)}; print("plain", {k: round(v, 4) for k, v in s.items()})
    for a in (dict(model="official", n_lin=2, exact=True), dict(model="official", n_lin=2)):
        p, C = kfr.filt(b, **a); e = gf.errors(p, b).numpy()
        print(a, {k: (round(gf.s68(e[:, i]), 4), round(gf.s68(e[:, i]) / s[k] - 1, 4)) for i, k in enumerate(gf.PAR)})

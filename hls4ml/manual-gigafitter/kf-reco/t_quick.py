import sys, time, numpy as np, torch
import gf, kfr
from rows import ROWS
torch.set_num_threads(1)
name, n = sys.argv[1], int(sys.argv[2])
b, meta = gf.load(f"/nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/manual-gigafitter/data/{name}.npz", "cpu")
b = gf.sub(b, slice(0, n))
with torch.no_grad():
    p, C, chi, s = gf.plain(b)
    print("plain fit s68", {k: round(gf.s68(gf.errors(p, b)[:, i].numpy()), 4) for i, k in enumerate(gf.PAR)})
    for r, a in ROWS.items():
        t0 = time.time()
        p, C = kfr.filt(b, **a)
        e = gf.errors(p, b).numpy()
        print(r, "s68", {k: round(gf.s68(e[:, i]), 4) for i, k in enumerate(gf.PAR)}, "nonfinite", int((~np.isfinite(e)).any(1).sum()), f"{time.time()-t0:.1f}s")

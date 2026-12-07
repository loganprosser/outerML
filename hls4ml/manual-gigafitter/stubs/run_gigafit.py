"""manual-gigafitter/stubs: the gigafit on the stub dumps -> rows_{SET}_{raw|lor}.npz (perigee p, params (c, eta, phi, d0, z0), errors, predicted sigmas, keys).
  run_gigafit.py --ns                  NS = largest stub count over data/*_[01].npz -> ns.json
  run_gigafit.py SET [SET ...]          SET in g17_0 g17_1 pu_0 pu_1 tr_0 w_1 (suffix 0 = beam mode, 1 = free); raw + Lorentz hits for the test sets, Lorentz only for the training sets (LUT)
OMP_NUM_THREADS sets the torch threads (run.sh default 1: pass OMP_NUM_THREADS=16)."""
import json
import sys
import time

import numpy as np
import torch

import gfs

torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 1)))


def main():
    a = sys.argv[1:]
    if a[0] == "--ns":
        ns = max(int(np.load(p)["mk"].shape[1]) for p in gfs.DATA.glob("*_[01].npz"))
        json.dump(dict(NS=ns), open(gfs.HERE / "ns.json", "w"))
        print("NS", ns)
        return
    gfs.set_ns(gfs.ns_all())
    for name in a:
        beam = name.endswith("_0")
        for ver, tag in (("hr", "raw"), ("hl", "lor")):
            if name.startswith(("tr_", "w_")) and tag == "raw":
                continue
            t0 = time.time()
            b, meta = gfs.load(name, ver)
            r = gfs.run_fit(b, beam)
            np.savez(gfs.HERE / "data" / f"rows_{name}_{tag}.npz", **r, **{k: meta[k] for k in ("evt", "tp", "pt", "eta", "phi", "nst")})
            ok = np.isfinite(r["par"]).all(1) & np.isfinite(r["sig"]).all(1)
            print(name, tag, "beam" if beam else "free", len(ok), "tracks, finite", int(ok.sum()), f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

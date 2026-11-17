"""d0 at 8x8, all four input sets (test_disp, 3-seed mean), for the comparison with the G-based 8x8 d0 net. Same env/run as eval_w.py."""
import eval_w as W
E_, T = W.E, W.T
E_.SIZE["d0"] = "8x8"
d = dict(__import__("numpy").load(T.DATA / "test_disp.npz"))
import numpy as np
for s in E_.SETS:
    _, lr, nll, _ = E_.pick("d0", s)
    q = np.mean([np.load(E_.RUNS / "8x8" / f"d0_{s}_lr{lr}_seed{sd}.npz")["disp_fixq_pred_um"] for sd in E_.SEEDS], 0) - 1e4 * d["X"][:, 3]
    r = W.sc(W.err("d0", d, q), d)
    print("d0 8x8", s, lr, round(r["all"], 3), round(r["barrel"], 3))

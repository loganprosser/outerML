"""pT: as-trained (+c in % of true pT) vs realizable (pT_fit / (1 - c/100)) comparisons, all 12,126 test_disp tracks, 2000 bootstrap resamples (rng 5)"""
import numpy as np
from fn_verify import rp, s68
R = {}
for b in ("plain", "fix", "fixrm"):
    base = rp(b, 0, "pt", 1)["test_e"].astype(float)
    c = np.stack([rp(b, 3, "pt", s)["test_nn3"].astype(float) for s in range(1, 6)]).mean(0)
    R[b], R[b + "+M"], R[b + "+Mr"] = base, base + c, 100 * ((1 + base / 100) / (1 - c / 100) - 1)
ix = np.random.default_rng(5).integers(0, 12126, (2000, 12126))
bs = {k: s68(v[ix]) for k, v in R.items()}
for X, Y in [("fix", "plain+M"), ("fix", "plain+Mr"), ("fix+M", "plain+M"), ("fix+Mr", "plain+Mr"), ("fixrm+M", "plain+M"), ("fixrm+Mr", "plain+Mr"), ("plain", "plain+Mr"), ("fix", "fix+Mr"), ("fixrm", "fixrm+Mr"), ("fixrm", "plain+Mr")]:
    d = bs[X] - bs[Y]
    print(f"{X:9s} - {Y:9s} {s68(R[X]) - s68(R[Y]):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] % of pT")

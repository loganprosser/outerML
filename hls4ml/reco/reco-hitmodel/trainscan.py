"""raw (no LUT) R2-chosen 1 sigma on the 48k training-row fits for option selection (statistical error ~0.3%): usage trainscan.py model ..."""
import sys
import numpy as np
import hmfit as HF, evaluate as EV, finaleval as FE
d = dict(np.load(FE.FC / "data_reco" / "train_disp.npz"))
for m in sys.argv[1:]:
    f = FE.load(m, "train_disp")
    dd = {k: v[f["rows"]] for k, v in d.items()}
    E = EV.mu_errors(f, dd)["R2 chosen"]
    print(f"{m:14s}", " ".join(f"{t} {EV.s68(E[t]):.4g}" for t in EV.TARGETS))

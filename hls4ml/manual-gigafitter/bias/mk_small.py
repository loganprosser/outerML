"""smoke-test data for gf_fixed.py: the first 4,000 rows of each data set -> data_small/ (cluster only)"""
from pathlib import Path
import numpy as np
M = Path(__file__).resolve().parent.parent
out = Path(__file__).resolve().parent / "data_small"
out.mkdir(exist_ok=True)
for n in ("train_disp", "hold_disp", "test_prompt", "test_disp"):
    d = np.load(M / "data" / f"{n}.npz")
    N = len(d["h"])
    np.savez(out / f"{n}.npz", **{k: (d[k][:4000] if d[k].shape[:1] == (N,) else d[k]) for k in d.files})
print("ok")

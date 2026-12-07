"""verifier: per-track alignment of the net outputs with U2 (rank correlation, clipped Pearson); control U0 vs manual-gigafitter NN2 on U0."""
import numpy as np
from scipy.stats import spearmanr
PAR = ("d0", "z0", "phi", "pt", "eta")
SET = {t: "test_prompt" if t == "z0" else "test_disp" for t in PAR}
F = np.load("fits.npz")
def ref(v, t, i): return F[f"{SET[t]}|{v}|e"][:, i].astype(float)
for i, t in enumerate(PAR):
    u2, u0 = ref("U2", t, i), ref("U0", t, i)
    a = np.load(f"runs/2_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(float)
    b = np.load(f"runs/123_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(float)
    c = np.load(f"../runs/2_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(float)
    s = np.diff(np.percentile(u2, [15.87, 84.13]))[0] / 2
    m = (np.abs(u2) < 3 * s) & (np.abs(a) < 3 * s)
    print(t, "spearman U2~NN2s1 %.3f U2~A3s1 %.3f NN2s1~A3s1 %.3f | U0~U0NN2s1 %.3f | clipped pearson U2~NN2s1 %.3f | max|U2| %.3g max|NN2| %.3g | shuffled U2~NN2 %.3f" % (
        spearmanr(u2, a)[0], spearmanr(u2, b)[0], spearmanr(a, b)[0], spearmanr(u0, c)[0], np.corrcoef(u2[m], a[m])[0, 1], np.abs(u2).max(), np.abs(a).max(),
        spearmanr(u2, np.random.default_rng(1).permutation(a))[0]), flush=True)

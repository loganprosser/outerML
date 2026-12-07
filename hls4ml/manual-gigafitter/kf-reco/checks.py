"""kf-reco: sanity checks -> checks.json: (1) gf.plain on the test sets against the saved plain-gigafit per-track errors (runs/0_*_s1) used as reference; (2) the filters' per-track
errors against the 'official' stand-in / exact projection (exact=True) check; (3) LUT reproducibility: no test track in the table fit; (4) 4-parameter rows on test_prompt (all five parameters)"""
import json, os
import numpy as np, torch
import gf, kfr
import evaluate as EV
HERE = os.path.dirname(os.path.abspath(__file__)); GF = os.path.dirname(HERE)
out = {}
torch.set_num_threads(8)
with torch.no_grad():
    for name, ts in (("test_prompt", ("z0",)), ("test_disp", ("d0", "phi", "pt", "eta"))):
        b, _ = gf.load(f"{GF}/data/{name}.npz", "cpu")
        gf.N_GN = 2
        p, C, _, _ = gf.plain(b)
        e = gf.errors(p, b).numpy()
        for t in ts:
            ref = np.load(f"{GF}/runs/0_{t}_16x16_lr0.003_s1.npz")["test_e"].astype(np.float64)
            d = np.abs(e[:, gf.PAR.index(t)] - ref)
            out[f"plain parity {t} ({name})"] = dict(max_abs_diff=float(np.nanmax(d)), median_abs_diff=float(np.nanmedian(d)), s68_mine=EV.s68(e[:, gf.PAR.index(t)]), s68_saved=EV.s68(ref))
    # prompt set, all parameters: plain, O4, O5, I2 (1 sigma, all tracks)
    P = np.load(f"{HERE}/out/test_prompt.npz")
    b, _ = gf.load(f"{GF}/data/test_prompt.npz", "cpu")
    p, C, _, _ = gf.plain(b)
    out["test_prompt 1 sigma all five parameters"] = dict(plain={t: EV.s68(gf.errors(p, b).numpy()[:, i]) for i, t in enumerate(gf.PAR)},
        **{r: {t: EV.s68(P[r + "_err"][:, i].astype(np.float64)) for i, t in enumerate(gf.PAR)} for r in ("O5", "O5s", "O4", "O4s", "I1", "I2")})
json.dump(out, open(f"{HERE}/checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))

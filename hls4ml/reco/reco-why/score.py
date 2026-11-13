"""Scores of the ladder (ladder.npz) and of reco-improve's R2 first / oracle / chosen fits (fits_test_*.npz) on the same 12,126 test tracks.
1 sigma resolution = (P84.13 - P15.87)/2 of the error, as reco-improve/evaluate.py (imported); d0, phi, pT, eta on test_disp, z0 on test_prompt.
Writes ladder.json: res[variant][param][region] (+ n failed fits, + 95% half-width P97.5-P2.5 over 2 for 'all', + subset rows: tracks without / with an ambiguous slot).
Run on lnx4555 via reco-why/run.sh score.py"""
import json
from pathlib import Path
import numpy as np

import evaluate as EV

HERE = Path(__file__).resolve().parent
FC = EV.FC
NAMES = {"A0": "a0 exact simhits, incl. slots without a cluster", "A": "a exact simhits", "B": "b Gaussian smear (stated cov)", "C1": "c1 half-strip grid",
         "C2": "c2 full-strip grid", "R2 first": "d first linked cluster", "DL": "d lower sensor only", "R2 oracle": "d' cluster nearest the simhit (oracle)",
         "R2 chosen": "e cluster chosen by chi2", "EL": "e lower sensor only"}
SETS = dict(test_disp="test_disp", test_prompt="test_prompt")
half95 = lambda e: float(np.diff(np.percentile(e[np.isfinite(e)], [2.5, 97.5]))[0] / 2)


def main():
    L = np.load(HERE / "ladder.npz")
    VAR = list(L["variants"])
    ref = json.loads((EV.HERE / "results.json").read_text())["mu"]
    res, per = {}, {}
    for k in ("test_disp", "test_prompt"):
        d = dict(np.load(FC / "data_reco" / f"{k}.npz"))
        f = np.load(EV.HERE / f"fits_{k}.npz")
        V = list(f["variants"])
        names, cols = [], []
        for v in ("A0", "A", "B", "C1", "C2", "DL", "EL"):
            names.append(v); cols.append(L[k][:, VAR.index(v)])
        for v in ("R2 first", "R2 oracle", "R2 chosen"):
            names.append(v); cols.append(f["out"][:, V.index(v), 5:10])
        out = np.full((len(d["pt"]), len(names), 18), np.nan)
        for i, c in enumerate(cols):
            out[:, i, 5:10] = c
        E = EV.mu_errors(dict(out=out, V=names), d)
        reg = EV.regions(d["eta"], d["pt"])
        amb = f["info"][:, f["info_names"].tolist().index("ambiguous")] > 0
        reg |= {"no ambiguous slot": ~amb, "an ambiguous slot": amb}
        res[k] = {n: {t: EV.scores(e[t], reg) for t in EV.TARGETS} for n, e in E.items()}
        per[k] = {n: {t: dict(failed=int((~np.isfinite(e[t])).sum()), half95=half95(e[t])) for t in EV.TARGETS} for n, e in E.items()}
        for n in ("R2 first", "R2 chosen"):  # reproduction of reco-improve's numbers
            for t in EV.TARGETS:
                assert abs(res[k][n][t]["all"] / ref[k][n][t]["all"] - 1) < 1e-9, (k, n, t)
        res[k]["_counts"] = {c: int(m.sum()) for c, m in reg.items()}
        # DC check
        dc = L[k][:300, VAR.index("DC")]
        assert np.nanmax(np.abs(dc - f["out"][:300, V.index("R2 first"), 5:10])) < 1e-9
    use = dict(d0="test_disp", z0="test_prompt", phi="test_disp", pt="test_disp", eta="test_disp")
    J = dict(names=NAMES, test=res, tail=per, use=use, tracks=res["test_disp"]["_counts"]["all"])
    (HERE / "ladder.json").write_text(json.dumps(J, indent=1))
    for t in EV.TARGETS:
        print(t, use[t])
        for n in NAMES:
            if n not in res[use[t]]: continue
            r = res[use[t]][n][t]
            print(f"  {n:10s} all {r['all']:9.4g} barrel {r['barrel']:9.4g} " + " ".join(f"{r[c]:8.3g}" for c in r if c.startswith("pT")) + f"  failed {per[use[t]][n][t]['failed']}  half95 {per[use[t]][n][t]['half95']:.4g}")


if __name__ == "__main__":
    main()

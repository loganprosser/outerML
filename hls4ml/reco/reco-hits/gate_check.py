"""What drives the garbage gate on reco hits (two-gauss/gate.py)? For the FPGA nets (ff_local_cl, fixed point, 3-seed mean):
garbage = error beyond 3 of the pT/|eta| table's 68% half-widths (as gate.py) or beyond 3 of the net's own sigma (the net already
knows the hit pattern), and the gate's features split into the hit pattern (number of hits, slot radii) and the residuals.
Writes reco-hits/gate_check.json.

Run from outerML on lnx4555:  FC_DATA=data_reco FC_RUNS=runs_reco GATE_SET=ff_local_cl ../venv/bin/python hls4ml/reco/reco-hits/gate_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "two-gauss"))
import gate as G  # noqa: E402
import kernel as K  # noqa: E402

mp = G.mp


def main():
    Td, Tp = G.test("disp"), G.test("prompt")
    pt, eta = Tp["pt"] * np.abs(Tp["c_t"] / Tp["X"][:, 0]), np.abs(Tp["X"][:, 1])
    P = json.loads((G.HERE / "tables" / f"gate{G.SUFFIX}.json").read_text())
    net = lambda size, t, tag: [np.mean([r[1][f"{tag}_fixq_{q}_um"] for r in mp.runs(lambda lr, sd: G.RUNS / size / f"{t}_{G.NET_SET}_lr{lr}_seed{sd}")], 0)
                                for q in ("pred", "sigma")]
    out = {}
    for key, (p, s), T, e_of in (("d0_fpga", net("16x16", "d0", "disp"), Td, lambda p: p - Td["d0"]),
                                 ("z0_fpga", net("8x8", "z0", "prompt"), Tp, lambda p: Tp["ff_z0"] + p - Tp["z0"])):
        e = e_of(p)
        mu, sn, sw, w = K.widths(np.array(P[key]["params"]), pt, eta)
        H = G.hit_features(T["X"])  # n hits, rms/max circle and z residuals (4), per-slot residuals (12), slot radii (6)
        base = np.column_stack([np.log(pt), eta])
        feats = {"pT, |η|": base, "+ hit pattern": np.column_stack([base, H[:, :1], H[:, -6:]]),
                 "+ residuals": np.column_stack([base, H[:, 1:-6]]), "+ both": np.column_stack([base, H])}
        out[key] = {}
        for lab, y in (("vs table", np.abs(e - mu) > 3 * G.half_width(sn, sw, w, 0.6827)), ("vs net sigma", np.abs(e) > 3 * s)):
            out[key][lab] = dict(rate=float(y.mean()), **{f: G.gate(X, y)[1] for f, X in feats.items()})
            print(key, lab, json.dumps(out[key][lab], default=lambda v: round(float(v), 3)), flush=True)
    (HERE / "gate_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

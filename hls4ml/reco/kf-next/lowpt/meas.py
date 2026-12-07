"""kf-next/lowpt: stub measurement errors against Geant4 truth, by pT (the fit's model was validated only at pT >= 30 GeV, kf-limit section 1).
For every stub of the official prompt track (jobs off[0]) of a muon: the muon's simhit on the stub's lower sensor (same detId; the nearest one if several) and the
nearest muon simhit on an upper sensor (< 1 cm from the lower one).  Truth point = (entry + exit) / 2.
  lower   across-strip residual (Lorentz-corrected Pin - truth) . x   vs the model sigma pitch / sqrt12
  bend    across-strip residual of the bend pseudo-hit (kf-holistic stub_hits) - upper truth   vs the model sqrt(pitch^2/12 + bend-code quantisation)
Per class (PS / 2S x barrel / disk) and true-pT bin: median [um], 1 sigma [um], 1 sigma / model.  -> meas.md, meas.json.  Run: bash run.sh meas.py"""
import json
import pickle
from pathlib import Path

import numpy as np
import uproot

import common as K

HERE = Path(__file__).resolve().parent
HOL = HERE.parents[1] / "kf-holistic"
G17 = HERE.parents[1] / "l1-vs-offline" / "gun17" / "fits"
T = pickle.load(open(HOL / "modtab.pkl", "rb"))
PT = (2, 5, 10, 30, 100, np.inf)


def main():
    rows = []
    for name in "AB":
        h = uproot.open(HERE / f"musim_{name}.root")["simhits"].arrays(library="np")
        m = (np.abs(h["pdg"]) == 13) & (h["process"] == 0) & (h["isLower"] >= 0)
        h = {k: v[m] for k, v in h.items()}
        key = h["evt"] * 1000 + h["tpIdx"]
        o = np.lexsort((h["tof"], key))
        h = {k: v[o] for k, v in h.items()}
        key = key[o]
        mid = np.stack([(h["ex"] + h["xx"]) / 2, (h["ey"] + h["xy"]) / 2, (h["ez"] + h["xz"]) / 2], 1)
        ks, st = np.unique(key, return_index=True)
        en = np.r_[st[1:], len(key)]
        span = dict(zip(ks.tolist(), zip(st.tolist(), en.tolist())))
        for j in pickle.load(open(G17 / f"jobs_{name}.pkl", "rb")):
            if 0 not in j["off"]:
                continue
            sp = span.get(j["evt"] * 1000 + j["tp"])
            if sp is None:
                continue
            a, b = sp
            M, low, det = mid[a:b], h["isLower"][a:b], h["detId"][a:b]
            for s in j["off"][0]["stubs"]:
                t = T.get(s["detId"])
                if t is None:
                    continue
                hs = K.stub_hits(s, T, lorentz=True, bend=True)
                P = hs[0][0]
                d = np.linalg.norm(M - P, axis=1)
                d[(low != 1) | (det != s["detId"])] = np.inf  # the muon's simhit on the stub's own lower sensor
                il = int(np.argmin(d))
                if not np.isfinite(d[il]):
                    continue
                r = dict(pt=j["pt"], eta=j["eta"], ps=int(t["ps"]), barrel=int(t["barrel"]), lower=1e4 * float((P - M[il]) @ t["x"]), su=1e4 * np.sqrt(hs[0][1] @ t["x"] @ t["x"]),
                         bend=np.nan, sb=np.nan, bfe=s["bendFE"])
                if len(hs) > 1:
                    du = np.linalg.norm(M - M[il], axis=1)
                    du[low != 0] = np.inf
                    iu = int(np.argmin(du))
                    if du[iu] < 1.0:
                        r["bend"] = 1e4 * float((hs[1][0] - M[iu]) @ t["x"])
                        r["sb"] = 1e4 * np.sqrt(hs[1][1] @ t["x"] @ t["x"])
                rows.append(r)
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    md, js = ["| class | pT [GeV] | stubs | lower median [um] | lower 1 sigma [um] | model [um] | ratio | bend median [um] | bend 1 sigma [um] | model (median) [um] | ratio |",
              "|---|---|---|---|---|---|---|---|---|---|---|"], {}
    for ps in (1, 0):
        for br in (1, 0):
            for lo, hi in zip(PT[:-1], PT[1:]):
                c = (R["ps"] == ps) & (R["barrel"] == br) & (R["pt"] >= lo) & (R["pt"] < hi)
                if c.sum() < 50:
                    continue
                lw, bd = R["lower"][c], R["bend"][c & np.isfinite(R["bend"])]
                v = (K.s68(lw), np.median(R["su"][c]), K.s68(bd), np.median(R["sb"][c & np.isfinite(R["bend"])]))
                nm = f"{'PS' if ps else '2S'} {'barrel' if br else 'disk'}"
                js[f"{nm}|{lo}-{hi}"] = dict(n=int(c.sum()), lower_med=float(np.median(lw)), lower=v[0], su=v[1], bend_med=float(np.median(bd)), bend=v[2], sb=v[3])
                md.append(f"| {nm} | {lo:g}-{hi:g} | {c.sum()} | {np.median(lw):+.1f} | {v[0]:.1f} | {v[1]:.1f} | {v[0] / v[1]:.2f} | {np.median(bd):+.1f} | {v[2]:.1f} | {v[3]:.1f} | {v[2] / v[3]:.2f} |")
    Path(HERE / "meas.md").write_text("\n".join(md) + "\n")
    Path(HERE / "meas.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()

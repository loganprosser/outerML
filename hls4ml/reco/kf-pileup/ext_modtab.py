"""Extend the kf-holistic per-module table (modtab.pkl, built from gun17) by modules that gun17 never hit, from the offline rechits of the ttbar PU200 'ttrech' dump (stubs=all, rechits=-1).
Same construction as kf-holistic/common.build_module_table (n, x, v axes, separation, Lorentz shift = median(offline rechit - raw stub position), window).
Usage: ext_modtab.py RECHDUMP.root OUT.pkl"""
import pickle
import sys
from pathlib import Path

import numpy as np
import uproot

import common as K

HK = Path(__file__).resolve().parent.parent / "kf-holistic"


def cov3(r, j):
    return np.array([[r["gxx"][j], r["gxy"][j], r["gzx"][j]], [r["gxy"][j], r["gyy"][j], r["gyz"][j]], [r["gzx"][j], r["gyz"][j], r["gzz"][j]]], float)


def main(fn, out):
    T0 = pickle.load(open(HK / "modtab.pkl", "rb"))
    f = uproot.open(fn)
    st, rh = f["stubs"].arrays(library="np"), f["rechits"].arrays(library="np")
    m = (st["accepted"] == 1) & ~np.isin(st["in_detId"], list(T0))
    print("accepted stubs in modules missing from gun17 table:", int(m.sum()), "modules:", len(np.unique(st["in_detId"][m])))
    jobs = []
    for i in np.flatnonzero(m):
        e, det = st["evt"][i], st["in_detId"][i]
        rows = np.flatnonzero((rh["evt"] == e) & (rh["detId"] == det))
        up = np.flatnonzero((rh["evt"] == e) & (rh["detId"] == st["out_detId"][i]))
        if len(rows) == 0 or len(up) == 0:
            continue
        Pin = np.array([st["in_gx"][i], st["in_gy"][i], st["in_gz"][i]], float)
        Q = np.array([st["out_gx"][i], st["out_gy"][i], st["out_gz"][i]], float)
        j = rows[np.argmin(np.linalg.norm(np.stack([rh["gx"][rows], rh["gy"][rows], rh["gz"][rows]], 1) - Pin, axis=1))]
        jobs.append(dict(Pin=Pin, Prh=np.array([rh["gx"][j], rh["gy"][j], rh["gz"][j]], float), Crh=cov3(rh, j), detId=int(det), ps=bool(st["isPS"][i]), barrel=bool(st["isBarrel"][i]), layer=int(st["layer"][i]), Qout=Q,
                         dlx=float(st["out_lx"][i] - st["in_lx"][i])))
    T1 = K.build_module_table([dict(off={0: dict(stubs=jobs)})]) if jobs else {}
    T = dict(T0)
    T.update({k: v for k, v in T1.items() if k not in T0})
    print("modules before", len(T0), "added", len(T) - len(T0))
    pickle.dump(T, open(out, "wb"))


if __name__ == "__main__":
    main(*sys.argv[1:3])

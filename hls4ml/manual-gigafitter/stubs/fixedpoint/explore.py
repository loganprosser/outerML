import sys, time, json
sys.path.insert(0, "fixedpoint")
import lib, fx
mode = sys.argv[1]
C = lib.Ctx(mode)
W = lambda v: {k: v for k in fx.CLASSES if k != "out"}
def run(name, w, lut=None, inp=fx.CMS_IN, guard=0, out=None):
    fx.GUARD = guard
    cfg = lib.widths_cfg(w, lut, inp, out)
    prof = C.profile(cfg)
    r = C.evaluate(cfg, prof)
    a = r["acc"]
    print(f"{name:40s} worst {r['worst']:+.4f} failed {r['failed']:4d} sat_trk {a['trk']:5d}", {k: round(v, 4) for k, v in r["maxratio"].items()}, {k: v for k, v in a["cls"].items() if v}, flush=True)
    return r
fine = dict(A_trig=16, F_trig=40, A_rcp=16, F_rcp=40, nr=2, interp=True)
none = {k: None for k in fx.CLASSES if k != "out"}
run("float widths, LUT default", none)
run("float widths, LUT fine", none, fine)
run("float widths, LUT fine, in exact", none, fine, inp=None)
run("W40 LUT fine guard0", W(40), fine)
run("W40 LUT fine guard2", W(40), fine, guard=2)
run("W40 LUT default guard2", W(40), None, guard=2)
run("W60 LUT fine guard2", W(60), fine, guard=2)

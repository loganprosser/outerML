import sys, time, json
sys.path.insert(0, "fixedpoint")
import lib, fx
mode = sys.argv[1]
C = lib.Ctx(mode)
none = {k: None for k in fx.CLASSES if k != "out"}
def run(name, w=none, lut=None, inp=None, lor=14, out=None):
    cfg = lib.widths_cfg(w, lut, inp, out)
    cfg["lor_F"] = lor
    prof = C.profile(cfg)
    r = C.evaluate(cfg, prof)
    a = r["acc"]
    print(f"{name:44s} worst {r['worst']:+.4f} failed {r['failed']:4d} sat_trk {a['trk']:5d}", r["where"], flush=True)
    return r
fine = dict(A_trig=16, F_trig=40, A_rcp=16, F_rcp=40, nr=2, interp=True)
run("exact (no LUT, no in, no lor)", lut=False, lor=None)
run("LUT fine, no in, lor none", lut=fine, lor=None)
run("LUT fine, no in, lor 14", lut=fine)
run("LUT fine, no in, lor 20", lut=fine, lor=20)
run("LUT fine, no in, lor 10", lut=fine, lor=10)
run("LUT default, no in, lor none", lor=None)
for inp in [(12,15,14),(14,17,16),(16,19,18),(18,21,20),(20,23,22),(24,27,26),(12,24,24),(24,15,24),(24,24,14)]:
    run(f"LUT fine in {inp}", lut=fine, inp=inp, lor=None)

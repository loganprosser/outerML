import modules as M
import kgain as KG

COMBINE = 68
# name: (form, scatter, passes, removal, eta_w, npt, use_bx, use_type)
SPECS = {}
for form in ("stub", "ideal", "hits"):
    for passes in (1, 2):
        SPECS[f"d {form}, K, {passes} pass, removal"] = (form, False, passes, True, 0.1, 8, False, True)
    SPECS[f"d {form}, K, 2 pass, no removal"] = (form, False, 2, False, 0.1, 8, False, True)
SPECS["d stub, K+scattering, 2 pass, no removal"] = ("stub", True, 2, False, 0.1, 8, False, True)
SPECS["d stub, K+scattering, 2 pass, removal (K^-j tables)"] = ("stub", True, 2, True, 0.1, 8, False, True)
SPECS["d stub, K, 2 pass, removal, bend flags in key"] = ("stub", False, 2, True, 0.1, 8, True, True)
for ew in (0.1, 0.4, 1.0):
    for npt in (1, 4, 8):
        for ut in (False, True):
            SPECS[f"scan stub K 2 pass removal eta {ew} pt {npt} type {ut}"] = ("stub", False, 2, True, ew, npt, False, ut)


def prep(form, D):
    return M.hit_slots(D) if form == "hits" else M.modules(D, form)


def make(spec):
    form, sc, passes, rem, ew, npt, ubx, ut = spec
    state = {}

    def fn(tr, D):
        if "tab" not in state:
            state["tab"] = KG.Table(prep(form, tr), sc, rem, ew, npt, ubx, use_type=ut)
        p, miss = KG.apply(state["tab"], prep(form, D), passes, rem)
        state["entries"], state["miss"] = state["tab"].entries, state["tab"].entries_by_level
        return p
    fn.state = state
    return fn


def mults(spec):
    form, sc, passes, rem, ew, npt, ubx, ut = spec
    m = 12 if form == "hits" else 6
    return KG.cost_mults(m, passes, rem, sc, 6 * COMBINE if form != "hits" else 0)

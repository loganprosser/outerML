import engine as E
import cost as CO
import modules as M

SPECS = {  # name: (mode, nmain, removal, frozen, tail)
    "c1 ideal modules (both sensors combined), 2 steps + removal": ("ideal", 2, True, False, "rebuild"),
    "c2 stub modules (lower + exact bend), 2 steps + removal": ("stub", 2, True, False, "rebuild"),
    "c2 stub, 1 step + removal": ("stub", 1, True, False, "rebuild"),
    "c2 stub, 2 steps frozen H + removal downdate": ("stub", 2, True, True, "downdate"),
    "c2 stub, 3 steps frozen H + removal downdate": ("stub", 3, True, True, "downdate"),
    "c2 stub, 2 steps, no removal": ("stub", 2, False, False, "rebuild"),
    "c1 ideal, 3 steps frozen H + removal downdate": ("ideal", 3, True, True, "downdate"),
}
COMBINE = 68  # per module, see cost.py notes in the report


def make(spec):
    mode, nm, rem, fr, tail = spec

    def fn(tr, D):
        X = M.modules(D, mode)
        return E.fit(X["H"], X["W"], X["valid"], X["p0"], X["s0"], nmain=nm, removal=rem, frozen=fr, tail=tail)[0]
    return fn


def mults(spec):
    mode, nm, rem, fr, tail = spec
    return CO.gn(6, nm, rem, fr, tail) + 6 * COMBINE

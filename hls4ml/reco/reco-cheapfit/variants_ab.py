"""Variants a (fewer steps) and b (frozen normal matrix, downdate)."""
import engine as E
import cost as CO

N = 12
SPECS = {  # name: (nmain, removal, frozen, tail)
    "base: 2 steps + removal (rebuild) + 1 step": (2, True, False, "rebuild"),
    "a1: 1 step + removal + 1 step": (1, True, False, "rebuild"),
    "a2: 3 steps + removal + 1 step": (3, True, False, "rebuild"),
    "a3: 2 steps, no removal": (2, False, False, "rebuild"),
    "a4: 1 step, no removal": (1, False, False, "rebuild"),
    "a5: 3 steps, no removal": (3, False, False, "rebuild"),
    "b1: 2 steps frozen H + removal (rebuild)": (2, True, True, "rebuild"),
    "b2: 2 steps frozen H + removal downdate": (2, True, True, "downdate"),
    "b3: 2 steps rebuilt + removal downdate": (2, True, False, "downdate"),
    "b4: 1 build, 1 step + removal downdate": (1, True, False, "downdate"),
    "b5: 3 steps frozen H + removal downdate": (3, True, True, "downdate"),
}


def make(spec):
    nm, rem, fr, tail = spec

    def fn(tr, D):
        return E.fit(D["H"], D["W"], D["valid"], D["p0"], D["s0"], nmain=nm, removal=rem, frozen=fr, tail=tail)[0]
    return fn


def mults(spec):
    nm, rem, fr, tail = spec
    return CO.gn(N, nm, rem, fr, tail)

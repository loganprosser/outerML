"""configuration factory: group widths -> per-class cfg"""
GROUPS = {
    "in": ["m", "Hm", "R", "isv", "sv", "sv2"],
    "proc": ["GG", "PGG", "th2", "Q"],
    "state": ["x", "dx", "xs", "dxs"],
    "cov": ["C", "Cp"],
    "S": ["W", "S", "det", "res", "Wb", "Sb", "resb"],
    "inv": ["rdet", "Sinv", "rdetb"],
    "gain": ["K", "KW", "Kb"],
    "smo": ["Cpinv", "A"],
    "ep": ["resE", "zres", "cav", "icav", "isg", "zc", "zz", "beta", "e", "ifr", "tqi", "trhoi", "mt", "ln", "lsn", "sn", "iln", "ilam", "mp", "Rp", "tq", "trho"],
}
CLASSES = [c for g in GROUPS.values() for c in g]


def mk(spec):
    """spec: {group: None | ('fx', W) | ('fl', M)}  (groups not listed = float) -> cfg"""
    cfg = {}
    for g, s in spec.items():
        for c in GROUPS[g]:
            cfg[c] = s
    return cfg

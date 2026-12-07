"""evaluation helpers: context per mode (test dump, float LUT rows, training rows for the LUT, profile sample), per-cell 1 sigma ratio fixed / float (scan proxy), W/T/L via evaluate_stubs."""
import os
import sys
from pathlib import Path

import numpy as np

import evaluate_stubs as ES
import fx

HERE = Path(__file__).resolve().parent
DATA = ES.DATA
HR = ES.HR
LUT0 = dict(A_trig=14, F_trig=34, A_rcp=14, F_rcp=34, nr=1, interp=True)


_W = None


def _wtl_cell(t):
    self, E, com, B, seed = _W
    p, i = t
    HR.NB = B
    g, b, m = self.cells[i]
    mm = com & m
    d = HR.boot(E[p][mm], self.Efl[p][mm], np.random.default_rng(seed + 1000 * i + ord(p[0])))
    return HR.verdict(d) if np.isfinite(d[0]) else "T"


class Ctx:
    def __init__(self, mode, nprof=100000, seed=1):
        self.mode, self.beam = mode, mode == "beam"
        c = 0 if self.beam else 1
        self.c, self.pars = c, (ES.PB if self.beam else ES.PF)
        self.name = f"g17_{c}"
        Dz = np.load(DATA / f"{self.name}.npz")
        self.D = {k: Dz[k] for k in ("pt", "eta", "phi", "d0h", "z0h", "evt")}
        self.T = fx.prepare(Dz)
        R = ES.load_rows(self.name, "lor")
        self.Pfl = R["par"]
        trn = "tr_0" if self.beam else "w_1"
        tr = np.load(DATA / f"{trn}.npz")
        rt = ES.load_rows(trn, "lor")
        train = ((tr["evt"] // 7) % 10 != 0) & np.isfinite(rt["par"]).all(1)
        self.Dtr = {k: tr[k][train] for k in ("pt", "eta", "phi", "d0h", "z0h")}
        self.Ptr = rt["par"][train]
        ix = np.sort(np.random.default_rng(seed).choice(len(tr["mk"]), nprof, replace=False))
        self.Tprof = fx.prepare({k: tr[k][ix] for k in ("hr", "hl", "U", "lam", "mk")})
        self.Efl = ES.my_lut(self.Dtr, self.Ptr, self.D, self.Pfl, self.pars)
        self.cells = [(g, b, HR.cell_mask(self.D, g, b)) for g in ES.REG for b in range(len(ES.BINS))]
        self.sig_fl = self._sig(self.Efl, np.ones(len(self.D["pt"]), bool))

    def _common(self, E):
        m = np.ones(len(self.D["pt"]), bool)
        for p in self.pars:
            m &= np.isfinite(E[p]) & np.isfinite(self.Efl[p])
        return m

    def _sig(self, E, common):
        return {(p, g, b): (ES.s68(E[p][common & m]) if (common & m).sum() >= 20 else np.nan) for p in self.pars for g, b, m in self.cells}

    def profile(self, cfg):
        return fx.profile(cfg, self.Tprof, self.beam)

    def wtl(self, E, com, B=100, seed=7):
        """paired-bootstrap better / tie / worse of the fixed row against the float row on the dump muons (evaluate_stubs wtl_task logic; B resamples, 95 %, cells < 20 muons = tie); cells in a process pool (WTL_PROCS, default 1)"""
        global _W
        _W = (self, E, com, B, seed)
        tasks = [(p, i) for p in self.pars for i in range(len(self.cells))]
        n = int(os.environ.get("WTL_PROCS", 1))
        if n > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(n) as pool:
                res = pool.map(_wtl_cell, tasks, chunksize=4)
        else:
            res = [_wtl_cell(t) for t in tasks]
        cnt = {"W": 0, "T": 0, "L": 0}
        for v in res:
            cnt[v] += 1
        return cnt

    def evaluate(self, cfg, prof, nmin=100, B=0):
        """-> dict: max cell ratio fixed / float - 1 per parameter (cells with >= nmin muons), number of cells with ratio > 1 + 0.001, failed tracks, saturation counters"""
        par, acc = fx.run(cfg, self.T, self.beam, prof)
        E = ES.my_lut(self.Dtr, self.Ptr, self.D, par, self.pars)
        com = self._common(E)
        sf, sb = self._sig(E, com), self._sig(self.Efl, com)
        r, where = {}, {}
        for p in self.pars:
            v = [(sf[(p, g, b)] / sb[(p, g, b)] - 1, f"{p}|{g}|{ES.BINS[b]}") for g, b, m in self.cells if (com & m).sum() >= nmin and np.isfinite(sf[(p, g, b)])]
            r[p], where[p] = max(v)
        return dict(maxratio=r, where=where, worst=max(r.values()), failed=int((~com).sum()), acc=acc, par=par, E=E, wtl=(self.wtl(E, com, B) if B else None))


IN = ("in_r", "in_phi", "in_z")
EXTRA = IN + ("lor",)


def widths_cfg(w, lut=None, inp="w", out=None, fmt="fixed"):
    """w: class -> width (None = float); in_r / in_phi / in_z = stub input widths (ranges as the CMS DTC format, base = range / 2^width); inp 'w' = from w, else a tuple / None"""
    c = {k: v for k, v in w.items() if k not in EXTRA}
    c["lut"], c["out"], c["lor_F"] = (dict(LUT0) if lut is None else lut), out, w.get("lor", 14)
    c["in"] = tuple(w[k] for k in IN) if inp == "w" else inp
    c["fmt"] = fmt
    return c

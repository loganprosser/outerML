"""Local frames of the OT modules (geo_dump.txt, from geodump/) and the per-candidate local coordinates of reco-improve/hits_mu.npz."""
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
RI = HERE.parent / "reco-improve"
COLS = "detId subdet px py pz rxx rxy rxz ryx ryy ryz rzx rzy rzz nrows ncols pitchx pitchy thick halfx halfy lx0 ly0".split()


def load_geo():
    a = np.loadtxt(HERE / "geo_dump.txt", comments="#")
    return {c: a[:, i] for i, c in enumerate(COLS)}


def to_local(G, row, xyz):
    """xyz [n,3] global (cm) -> local x, y, z (cm) in module row `row` (index into G arrays)"""
    R = np.stack([G[c][row] for c in COLS[5:14]], -1).reshape(-1, 3, 3)
    p = np.stack([G["px"][row], G["py"][row], G["pz"][row]], -1)
    return np.einsum("nij,nj->ni", R, xyz - p)


LA_PER_T, BZ = 0.07, 3.8  # Phase2StripCPE: tan(Lorentz angle) = 0.07 / T x B; B = 3.8 T along z


def drift_shift(G, row):
    """expected shift (in pitches) of the CPE position from the strip grid: half the Lorentz drift across the sensor, tan(LA) x thickness / 2 / pitch,
    with the local component of B along the strip axis (local y) setting the drift along x: B_local = BZ x (rxz, ryz, rzz) -> shift = LA_PER_T BZ ryz t / (2 pitch)"""
    return LA_PER_T * BZ * G["ryz"][row] * G["thick"][row] / (2 * G["pitchx"][row])


def parity(G, row, frac):
    """1 if the cluster centre lies on a strip centre (odd width), 0 on a strip boundary (even width); also the circular distance [pitches] of the
    grid phase to the prediction (checks the shift formula, should be ~0): strip centres sit at 0.5 + shift (mod 1), boundaries at shift"""
    s = drift_shift(G, row)
    d = (frac - s) % 1
    return ((d > 0.25) & (d < 0.75)).astype(np.int8), s

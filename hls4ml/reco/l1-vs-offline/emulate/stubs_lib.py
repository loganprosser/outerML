"""Stub emulation for the L1-vs-offline experiment: windows, bend encoding and pseudo-hits (see README in the brief; pure numpy).
Official sources (CMSSW_17_0_0/src), each used below:
  L1Trigger/TrackTrigger/python/TTStubAlgorithmRegister_cfi.py:16-31  window tables (BarrelCut, TiltedBarrelCutSet, EndcapCutSet)
  L1Trigger/TrackTrigger/src/TTStubAlgorithm_official.cc:87-127       disp / offset in half-strips (truncated), window cut |disp - offset| <= 2*cut
  L1Trigger/TrackTrigger/src/TTStubAlgorithm_official.cc:131-211      degradeBend: 3 bit (PS) / 4 bit (2S) bend compression (encode); decoded value = group centre
  L1Trigger/TrackTrigger/src/Setup.cc:303-308                         encodeBend: the set of degradeBend values is the code book (index = code)
  L1Trigger/TrackFindingTracklet/interface/Settings.h:790-806         Tracklet decode LUT (code -> mean bend in strips), per layer/disk and PS/2S
"""
import os

import numpy as np

SNAP = os.environ.get("L1_SNAP", "0") == "1"  # cluster positions are multiples of a half-strip: snap disp to the grid, no cell-centre shift

# TTStubAlgorithmRegister_cfi.py:16-31 (index 0 is a placeholder; entries are window half-widths in strips)
BARREL = (0, 2.0, 2.5, 3.5, 4.0, 5.5, 6.5)                      # :17 BarrelCut, by layer
NTILT = (0., 12., 12., 12., 0., 0., 0.)                         # :16 NTiltedRings, by layer
TILTED = {1: (0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.5, 1.5, 1.0, 1.0),      # :19-22 by layer 1..3, then by (corrected) ring
          2: (0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.5, 2.5, 3.0, 3.0, 2.5, 2.5, 2.5),
          3: (0, 4.0, 4.0, 4.0, 3.5, 3.5, 3.5, 3.0, 3.0, 2.5, 2.5, 2.5, 2.5)}
ENDCAP = {1: (0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.5, 2.5, 3.0, 4.0, 4.0, 2.5, 3.0, 3.5, 4.0, 5.0),   # :25-30 by disk (wheel) 1..5, then by ring
          2: (0, 0.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.5, 2.5, 3.0, 3.5, 2.0, 2.5, 3.0, 4.0, 4.0),
          3: (0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.5, 3.0, 3.5, 2.5, 2.5, 3.0, 3.5),
          4: (0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 3.0, 3.0),
          5: (0, 1.0, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 2.5, 3.0, 2.0, 2.0, 2.5)}


def window(subdet, layer, side, rod, ring):
    """window in HALF-strips (TTStubAlgorithm_official.cc:98-117); ntuple fields: subdet 5 = TOB (layer, side = tobSide, rod = tobRod),
    4 = TID (layer = wheel, ring = tidRing). -1 if the module is not covered."""
    if subdet == 5:
        typ = 2 * side - 3  # -1 tilted z-, 1 tilted z+, 3 flat (:101)
        if typ < 3:
            corr = (NTILT[layer] + 1) / 2.0
            ladder = int(corr - (corr - rod) * typ)  # int conversion of a double, as in C++ (:108)
            return int(2 * TILTED[layer][ladder])
        return int(2 * BARREL[layer])
    if subdet == 4:
        return int(2 * ENDCAP[layer][ring])
    return -1


def degrade(ps, w, bend):
    """TTStubAlgorithm_official.cc:131-211 verbatim: bend [half-strips] -> decoded bend [half-strips] (the C++ returns strips = this / 2)"""
    n_bends = 2 * w + 1
    n_allowed = (8 if ps else 16) - 1  # 3 / 4 bits, minus the odd-count constraint (:150)
    if n_bends <= n_allowed:
        return float(bend)
    small, n_large = n_bends // n_allowed, n_bends % n_allowed
    large, n_small = small + 1, n_allowed - n_large
    groups = [large] * (n_large // 2) + [small] * (n_small // 2)
    if n_large % 2 == 1 and large % 2 == 1:
        groups.append(large)
    elif n_small % 2 == 1 and small % 2 == 1:
        groups.append(small)
    else:
        raise ValueError("DegradeBend: logic error with odd numbers")
    groups += [small] * (n_small // 2) + [large] * (n_large // 2)
    up, out = -w - 1, None
    for g in groups:
        up += g
        down = up - g + 1
        if down <= bend <= up:
            out = 0.5 * (up + down)
    assert out is not None and sum(groups) == n_bends
    return out


def code_book(ps, w):
    """Setup.cc:303-308: sorted set of non-negative decoded values for window w (index = code magnitude)"""
    return sorted({degrade(ps, w, b) for b in range(w + 1)})


# Settings.h:790-806 (rows: L1..L6, D1..D5 PS, D1..D5 2S; columns: 3/4-bit two's-complement code); entries >= 89 are unused codes
BENDDECODE = np.array([
    [0.0, 0.5, 0.7, 0.8, 89.9, -1.0, -0.9, -0.8] + [99.9] * 8, [0.0, 0.7, 1.0, 1.5, 89.9, -1.5, -1.0, -0.7] + [99.9] * 8,
    [0.0, 1.0, 1.8, 2.2, 89.9, -2.2, -1.8, -1.0] + [99.9] * 8, [0.0, 0.7, 1.2, 1.8, 2.1, 2.6, 3.2, 3.5, 89.9, -3.5, -3.2, -2.6, -2.1, -1.8, -1.2, -0.7],
    [0.0, 0.8, 1.2, 1.8, 2.2, 3.2, 4.1, 4.4, 89.9, -4.4, -4.1, -3.2, -2.2, -1.8, -1.2, -0.8],
    [0.0, 0.9, 1.8, 2.8, 3.8, 4.5, 5.3, 5.9, 89.9, -5.9, -5.3, -4.5, -3.8, -2.8, -1.8, -0.9],
    [0.0, 0.8, 1.2, 2.0, 89.9, -2.0, -1.2, -0.8] + [99.9] * 8, [0.0, 1.5, 1.8, 2.4, 89.9, -2.4, -1.8, -1.4] + [99.9] * 8,
    [0.0, 1.7, 2.0, 2.2, 89.9, -2.2, -2.0, -1.7] + [99.9] * 8, [0.0, 1.8, 2.0, 2.4, 89.9, -2.4, -2.0, -1.8] + [99.9] * 8,
    [0.0, 2.0, 2.2, 2.4, 89.9, -2.4, -2.0, -1.8] + [99.9] * 8,
    [0.0, 1.8, 2.3, 2.5, 3.0, 3.9, 4.5, 5.2, 89.9, -5.2, -4.5, -3.9, -3.0, -2.5, -2.3, -1.8],
    [0.0, 2.0, 2.4, 2.9, 3.2, 4.0, 4.8, 5.2, 89.9, -5.2, -4.8, -4.0, -3.2, -2.9, -2.4, -2.0],
    [0.0, 2.0, 2.4, 2.7, 3.6, 3.7, 4.4, 4.6, 89.9, -4.6, -4.4, -3.7, -3.6, -2.7, -2.4, -2.0],
    [0.0, 2.0, 2.6, 3.2, 3.8, 4.0, 4.4, 4.4, 89.9, -4.4, -4.4, -4.0, -3.8, -3.2, -2.6, -2.0],
    [0.0, 2.0, 3.2, 3.4, 3.9, 3.9, 4.4, 4.4, 89.9, -4.4, -4.4, -3.9, -3.9, -3.4, -3.2, -2.0]])


def tracklet_decode(subdet, layer, ps, w, bend):
    """bend [half-strips] -> code (signed index in the code book, two's complement in 3/4 bits) -> Settings.h benddecode_ [strips] -> half-strips.
    Returns nan for a code the table does not use."""
    mag = code_book(ps, w).index(degrade(ps, w, abs(bend)))
    code = (mag if bend >= 0 else -mag) % (8 if ps else 16)
    row = layer - 1 if subdet == 5 else (4 + layer if ps else 9 + layer)
    v = BENDDECODE[row, code]
    return 2 * v if v < 80 else np.nan


def axes(C):
    """sensor normal (smallest), measuring (middle) and along-strip (largest) axes of a 3x3 error matrix (as stubs/build.py)"""
    _, V = np.linalg.eigh(C)
    return V[:, 0], V[:, 1], V[:, 2]


def pitch(C):
    """PS 100 um, 2S 90 um from the long axis of the error ellipse (stubs/build.py:pitch); cm, is_ps"""
    ps = np.sqrt(max(np.linalg.eigvalsh(C)[-1], 0)) <= 0.2
    return (1e-2 if ps else 0.9e-2), ps


def stub(P, Cl, Q, geo, mode, decode="centre"):
    """lower cluster P (cov Cl) paired with upper cluster Q -> dict(ok, in_window, bend [half-strips as the stub carries it], pseudo [3], cov [3,3]).
    modes: 'half' = bend at half-strip precision, no window, no code compression (disp - offset, TTStubAlgorithm_official.cc:87-96);
           'code' = the same, window-cut (:120) and compressed to 3/4 bits (degrade, :131-211), decoded as `decode`.
    Pseudo-hit = E + b_dec * (pitch/2) * u, E = the point where the straight line from the origin through P crosses the upper sensor's plane;
    its error matrix = the upper cluster's + the quantisation + no information along the strip (that coordinate is the lower's)."""
    n, u, v = axes(Cl)
    p, ps = pitch(Cl)
    hs = p / 2
    E = P * (Q @ n) / (P @ n)
    disp_d, off_d = (Q - P) @ u / hs, (E - P) @ u / hs        # half-strips, floats (:87, :95)
    if SNAP:
        disp_d = float(np.round(disp_d))
    disp_i, off_i = int(np.trunc(disp_d)), int(np.trunc(off_d))  # truncated towards zero (:88, :96)
    bend = disp_i - off_i
    w = window(*geo[1:])
    out = dict(bend=bend, window=w, in_window=True, ps=ps)
    if mode == "code":
        out["in_window"] = w >= 0 and abs(bend) <= w
        if not out["in_window"]:
            return out
        b = degrade(ps, w, bend) if decode == "centre" else tracklet_decode(geo[1], geo[2], ps, w, bend)
        if np.isnan(b):
            out["in_window"] = False
            return out
    else:
        b = float(bend)
    # receiver: displacement = decoded bend + integer offset; the truncation toward zero of the displacement is undone by +-1/2 (cell centre)
    d_hat = b + off_i
    if not SNAP:
        d_hat += 0.5 * np.sign(d_hat) if mode == "half" or decode == "centre" else 0.0
    pseudo = E + (d_hat - off_d) * hs * u
    out["pseudo"], out["u"], out["v"], out["hs"] = pseudo, u, v, hs
    return out


def self_test():
    for ps in (True, False):
        for w in range(0, 14):
            cb = code_book(ps, w)
            assert len(cb) <= (4 if ps else 8), (ps, w, cb)
            for b in range(-w, w + 1):
                assert degrade(ps, w, b) == -degrade(ps, w, -b)
    assert [degrade(True, 4, b) for b in range(-4, 5)] == [-3.5, -3.5, -2, -1, 0, 1, 2, 3.5, 3.5]
    assert window(5, 1, 3, 1, 0) == 4 and window(5, 6, 3, 1, 0) == 13 and window(4, 1, 1, 0, 3) == 3
    assert window(5, 1, 1, 1, 0) == window(5, 1, 2, 12, 0) == 2  # mirror image: side swapped, rod -> 13 - rod
    assert window(5, 3, 1, 3, 0) == window(5, 3, 2, 10, 0)
    print("stubs_lib self-test ok; code book PS w=4:", code_book(True, 4), " 2S w=13:", code_book(False, 13))


if __name__ == "__main__":
    self_test()

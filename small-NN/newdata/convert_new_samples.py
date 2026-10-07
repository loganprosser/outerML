"""Convert the new outputCSVs (6pion gun, ttbar PU200) into the exact wide
`filtered_particles_noEta.csv` format the pipeline consumes, using the SAME
recipe as the original rootToCSV.py extraction:

  - hits resolved via per-event `hit_index` from the particles' sim_simHitIdx
  - OT silicon only: hitType list contains 4 (use per-hit first type; the
    hits file row IS the simhit, shared hits have lists)
  - lower sensors only (isLower == 1)
  - 6 radius bins: [0,30,45,60,80,100,120) cm, first hit per bin wins
  - sentinel -999, r = sqrt(x^2+y^2), mask 0/1
  - targets: pca_c = q/pca_pt, pca_eta/phi/dxy/dz from sim_pca_*
  - selection: q != 0, pt >= 1.9 (matching the muon file's cut)

The ttbar particles file is 7.3 GB — processed in chunks. Hits file is
loaded once per event-group via usecols to keep memory sane.

Run under the codex venv (has pandas): ../d0-recovery/codex/.venv/bin/python
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "outputCSVs"
OUT_DIR = HERE / "converted"
OUT_DIR.mkdir(exist_ok=True)

N_LAYERS = 6
SENTINEL = -999.0
PT_CUT = 1.9
RBINS = [30.0, 45.0, 60.0, 80.0, 100.0, 120.0]   # same as rootToCSV barrel_layer

HIT_USECOLS = ["event_index", "hit_index", "r", "simhit_hitType",
               "simhit_isLower", "simhit_x", "simhit_y", "simhit_z"]
PART_USECOLS = ["event_index", "particle_index", "sim_q", "sim_pca_pt",
                "sim_pca_eta", "sim_pca_phi", "sim_pca_dxy", "sim_pca_dz",
                "sim_simHitIdx"]


def layer_of(r: float) -> int:
    for j, edge in enumerate(RBINS):
        if r < edge:
            return j
    return -1


def hit_type_ok(ht) -> bool:
    """hitType cell is a list like '[4]' or '[4,4]' (shared hit). OT silicon
    = 4 anywhere in the list, matching the original 'hit_type != 4: skip'
    semantics applied to the first element — here per-hit rows carry lists
    of the SHARING particles' views; the hit is OT if any entry is 4."""
    if isinstance(ht, str):
        vals = ast.literal_eval(ht)
        return 4 in vals
    return ht == 4


def is_lower_ok(il) -> bool:
    if isinstance(il, str):
        vals = ast.literal_eval(il)
        return (np.array(vals) == 1).any() if len(vals) else False
    return il == 1


def convert(name: str, pt_cut: float = PT_CUT, max_events: int | None = None):
    hits_path = DATA / f"trackingNtuple_{name}_hits.csv"
    part_path = DATA / f"trackingNtuple_{name}_particles.csv"

    print(f"[{name}] loading hits (usecols only)...", flush=True)
    hits = pd.read_csv(hits_path, usecols=HIT_USECOLS)
    hits = hits[hits.r < 130.0]  # bin edges end at 120; drop runaway rows early
    print(f"[{name}] hits loaded: {len(hits):,}", flush=True)

    # pre-filter OT lower hits once
    ht_mask = hits.simhit_hitType.map(hit_type_ok)
    il_mask = hits.simhit_isLower.map(is_lower_ok)
    ot = hits[ht_mask & il_mask]
    print(f"[{name}] OT lower hits: {len(ot):,}", flush=True)

    # index: event -> {hit_index: (x,y,z,r)}
    ot_groups = {evt: g for evt, g in ot.groupby("event_index")}
    hit_cache = {}

    rows = []
    n_skipped_nohit = 0
    reader = pd.read_csv(part_path, usecols=PART_USECOLS, chunksize=100_000)
    n_part = 0
    for chunk in reader:
        n_part += len(chunk)
        for row in chunk.itertuples(index=False):
            if row.sim_q == 0 or row.sim_pca_pt < pt_cut:
                continue
            idxs = row.sim_simHitIdx
            if isinstance(idxs, str):
                idxs = ast.literal_eval(idxs)
            evt = row.event_index
            if evt not in hit_cache:
                g = ot_groups.get(evt)
                if g is None:
                    hit_cache[evt] = {}
                else:
                    hit_cache[evt] = dict(zip(g.hit_index,
                                              zip(g.simhit_x, g.simhit_y,
                                                  g.simhit_z, g.r)))
                if len(hit_cache) > 4000:      # keep memory bounded
                    hit_cache.pop(next(iter(hit_cache)))
            hmap = hit_cache[evt]
            if not hmap:
                n_skipped_nohit += 1
                continue
            hit_x = np.full(N_LAYERS, SENTINEL)
            hit_y = np.full(N_LAYERS, SENTINEL)
            hit_z = np.full(N_LAYERS, SENTINEL)
            mask = np.zeros(N_LAYERS)
            seen = [False] * N_LAYERS
            for h in idxs:
                pos = hmap.get(int(h))
                if pos is None:
                    continue
                x, y, z, r = pos
                layer = layer_of(r)
                if 0 <= layer < N_LAYERS and not seen[layer]:
                    hit_x[layer] = x
                    hit_y[layer] = y
                    hit_z[layer] = z
                    mask[layer] = 1.0
                    seen[layer] = True
                if all(seen):
                    break
            if not any(seen):
                n_skipped_nohit += 1
                continue
            out = {
                "pca_c": row.sim_q / row.sim_pca_pt,
                "pca_eta": row.sim_pca_eta,
                "pca_phi": row.sim_pca_phi,
                "pca_dxy": row.sim_pca_dxy,
                "pca_dz": row.sim_pca_dz,
            }
            for j in range(N_LAYERS):
                out[f"hit_{j+1}_x"] = hit_x[j]
                out[f"hit_{j+1}_y"] = hit_y[j]
                out[f"hit_{j+1}_z"] = hit_z[j]
                out[f"hit_{j+1}_r"] = (np.sqrt(hit_x[j]**2 + hit_y[j]**2)
                                       if mask[j] else SENTINEL)
                out[f"hit_{j+1}_mask"] = mask[j]
            rows.append(out)
        if max_events is not None and n_part >= max_events:
            break
        print(f"[{name}] processed {n_part:,} particles, kept {len(rows):,}",
              flush=True)

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / f"filtered_particles_{name}.csv"
    df.to_csv(out_path, index=False)
    print(f"[{name}] DONE: {len(df):,} tracks (of {n_part:,} particles; "
          f"{n_skipped_nohit:,} skipped with no OT hits) -> {out_path}",
          flush=True)
    return df


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "6pion"
    if which == "6pion":
        convert("6pion_1k_pt_0p5_50")
    elif which == "ttbar":
        convert("ttbar_PU200")
    else:
        raise SystemExit(f"unknown sample {which}")

"""Streaming conversion of the 13 GB ttbar PU200 hits file.

Two passes:
  1. stream the particles CSV (7.3 GB), apply selection (q!=0, pt>=1.9),
     collect (event, particle_index) -> sim_simHitIdx list; also store the
     truth targets. Build per-event sets of needed hit_index values.
  2. stream the hits CSV in chunks, keep only rows whose (event, hit_index)
     is needed AND is OT-lower; accumulate into per-event hit maps.

Then build the wide rows exactly like convert_new_samples.py.

Memory: pass 1 stores hit-index lists for ~74k selected particles and the
per-event needed-index sets; pass 2 keeps only matched hits (~ a few 100k).

Run under the codex venv: ../d0-recovery/codex/.venv/bin/python convert_ttbar.py
"""

from __future__ import annotations

import ast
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
RBINS = [30.0, 45.0, 60.0, 80.0, 100.0, 120.0]

HIT_USECOLS = ["event_index", "hit_index", "r", "simhit_hitType",
               "simhit_isLower", "simhit_x", "simhit_y", "simhit_z"]
PART_USECOLS = ["event_index", "particle_index", "sim_q", "sim_pca_pt",
                "sim_pca_eta", "sim_pca_phi", "sim_pca_dxy", "sim_pca_dz",
                "sim_simHitIdx"]


def is_ot(ht) -> bool:
    v = ast.literal_eval(ht) if isinstance(ht, str) else [ht]
    return any(x == 4 for x in v)


def is_lower(v) -> bool:
    if isinstance(v, str):
        vals = ast.literal_eval(v)
        return len(vals) > 0 and all(x == 1 for x in vals)
    return v == 1


def layer_of(r: float) -> int:
    for j, edge in enumerate(RBINS):
        if r < edge:
            return j
    return -1


def main():
    part_path = DATA / "trackingNtuple_ttbar_PU200_particles.csv"
    hits_path = DATA / "trackingNtuple_ttbar_PU200_hits.csv"

    # ---- pass 1: selection + needed hit indices ----
    print("pass 1: streaming particles...", flush=True)
    selected = {}     # (evt, pidx) -> dict(targets..., idxs)
    needed = {}       # evt -> set(hit_index)
    n_seen = 0
    for chunk in pd.read_csv(part_path, usecols=PART_USECOLS, chunksize=200_000):
        n_seen += len(chunk)
        for row in chunk.itertuples(index=False):
            if row.sim_q == 0 or row.sim_pca_pt < PT_CUT:
                continue
            idxs = row.sim_simHitIdx
            if isinstance(idxs, str):
                idxs = ast.literal_eval(idxs)
            if not isinstance(idxs, (list, np.ndarray)) or len(idxs) == 0:
                continue
            evt, pidx = int(row.event_index), int(row.particle_index)
            selected[(evt, pidx)] = {
                "c": row.sim_q / row.sim_pca_pt,
                "eta": row.sim_pca_eta, "phi": row.sim_pca_phi,
                "dxy": row.sim_pca_dxy, "dz": row.sim_pca_dz,
                "idxs": [int(i) for i in idxs],
            }
            s = needed.setdefault(evt, set())
            s.update(int(i) for i in idxs)
        if n_seen % 1_000_000 < 200_000:
            print(f"  {n_seen:,} particles seen, {len(selected):,} selected, "
                  f"{len(needed)} events", flush=True)
    n_needed_hits = sum(len(s) for s in needed.values())
    print(f"pass 1 done: {len(selected):,} particles selected, "
          f"{n_needed_hits:,} hit indices needed", flush=True)

    # ---- pass 2: stream hits, keep OT-lower needed rows ----
    print("pass 2: streaming hits (13 GB)...", flush=True)
    kept = {}         # evt -> {hit_index: (x,y,z,r)}
    n_hits_seen = 0
    n_ot_lower = 0
    for chunk in pd.read_csv(hits_path, usecols=HIT_USECOLS, chunksize=500_000):
        n_hits_seen += len(chunk)
        # fast pre-masks: hitType must contain a 4; isLower must be 1
        ht_str = chunk.simhit_hitType.astype(str)
        m_ot = ht_str.str.contains("4", regex=False)
        il = chunk.simhit_isLower
        m_low = (il == 1) | il.astype(str).str.match(r"^\[1(?:, 1)*\]$")
        m = m_ot & m_low
        if not m.any():
            continue
        sub = chunk[m]
        # restrict to events we care about
        sub = sub[sub.event_index.isin(needed)]
        if not len(sub):
            continue
        # needed hit_index?
        mask = sub.apply(lambda r: r.hit_index in needed.get(r.event_index, ()),
                         axis=1)
        sub = sub[mask]
        if not len(sub):
            continue
        for row in sub.itertuples(index=False):
            kept.setdefault(row.event_index, {})[int(row.hit_index)] = (
                row.simhit_x, row.simhit_y, row.simhit_z, row.r)
        n_ot_lower += len(sub)
        if n_hits_seen % 10_000_000 < 500_000:
            print(f"  {n_hits_seen:,} hits seen, {n_ot_lower:,} kept", flush=True)
    print(f"pass 2 done: {n_ot_lower:,} OT-lower needed hits kept", flush=True)

    # ---- build wide rows ----
    print("building rows...", flush=True)
    rows = []
    n_no_hits = 0
    for (evt, pidx), info in selected.items():
        hmap = kept.get(evt, {})
        hit_x = np.full(N_LAYERS, SENTINEL)
        hit_y = np.full(N_LAYERS, SENTINEL)
        hit_z = np.full(N_LAYERS, SENTINEL)
        mask = np.zeros(N_LAYERS)
        seen = [False] * N_LAYERS
        for h in info["idxs"]:
            pos = hmap.get(h)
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
            n_no_hits += 1
            continue
        out = {"pca_c": info["c"], "pca_eta": info["eta"],
               "pca_phi": info["phi"], "pca_dxy": info["dxy"],
               "pca_dz": info["dz"]}
        for j in range(N_LAYERS):
            out[f"hit_{j+1}_x"] = hit_x[j]
            out[f"hit_{j+1}_y"] = hit_y[j]
            out[f"hit_{j+1}_z"] = hit_z[j]
            out[f"hit_{j+1}_r"] = (np.sqrt(hit_x[j]**2 + hit_y[j]**2)
                                   if mask[j] else SENTINEL)
            out[f"hit_{j+1}_mask"] = mask[j]
        rows.append(out)

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "filtered_particles_ttbar_PU200.csv"
    df.to_csv(out_path, index=False)
    print(f"DONE: {len(df):,} tracks (skipped {n_no_hits:,} with no OT hits) "
          f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()

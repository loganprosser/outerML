"""Pull every attached hit (any hitType, no dedup) for selected muon tracks
from a CMSSW trackingNtuple ROOT file. Run this on the machine that has
/data2/segmentlinking/... and hand the output CSV back.

Usage:
    python3 extract_full_hits.py
    python3 extract_full_hits.py --input /data2/segmentlinking/.../other.root
"""
import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import uproot

INPUT_FILE = "/data2/segmentlinking/CMSSW_12_2_0_pre2/trackingNtuple_10mu_pt_0p5_50.root"
TREE_NAME = "trackingNtuple/tree"
OUTPUT_DIR = "full_hits_output"

ETACUT = 0.9
PTCUT = 1.9
MUON_ID = 13

REQUIRED_BRANCHES = [
    "sim_q", "sim_pt", "sim_pdgId", "sim_eta", "sim_simHitIdx",
    "sim_pca_pt", "sim_pca_eta", "sim_pca_phi", "sim_pca_dxy", "sim_pca_dz",
    "simhit_x", "simhit_y", "simhit_z", "simhit_hitType",
]
OPTIONAL_BRANCHES = [
    "simhit_isLower", "simhit_isUpper", "simhit_isStack",
    "simhit_subdet", "simhit_layer", "simhit_module", "simhit_moduleType",
]


def value_at(data, branch, evt, index, default=-1):
    if branch not in data:
        return default
    values = data[branch][evt]
    if index >= len(values):
        return default
    return values[index]


def first_value(value, default=-1):
    try:
        return value[0] if len(value) > 0 else default
    except TypeError:
        return value


def selected_particle(data, evt, sim_idx, args):
    eta = data["sim_eta"][evt][sim_idx]
    pt = data["sim_pt"][evt][sim_idx]
    pid = data["sim_pdgId"][evt][sim_idx]
    q = data["sim_q"][evt][sim_idx]
    return abs(eta) <= args.eta_cut and pt >= args.pt_cut and abs(pid) == args.pdg_id and q != 0


def process_chunk(task):
    hit_rows = []
    hit_type_counts = Counter()

    with uproot.open(task["input"]) as root_file:
        tree = root_file[task["tree"]]
        for start in range(task["start"], task["stop"], task["batch_size"]):
            stop = min(start + task["batch_size"], task["stop"])
            data = tree.arrays(task["branches"], entry_start=start, entry_stop=stop, library="np")

            for local_evt, evt in enumerate(range(start, stop)):
                n_particles = len(data["sim_pdgId"][local_evt])
                for sim_idx in range(n_particles):
                    if not selected_particle(data, local_evt, sim_idx, task["args"]):
                        continue

                    q = data["sim_q"][local_evt][sim_idx]
                    pca_pt = data["sim_pca_pt"][local_evt][sim_idx]
                    base = {
                        "event": evt,
                        "sim_idx": sim_idx,
                        "sim_q": q,
                        "sim_pt": data["sim_pt"][local_evt][sim_idx],
                        "sim_eta": data["sim_eta"][local_evt][sim_idx],
                        "sim_pdgId": data["sim_pdgId"][local_evt][sim_idx],
                        "pca_c": q / pca_pt,
                        "pca_eta": data["sim_pca_eta"][local_evt][sim_idx],
                        "pca_phi": data["sim_pca_phi"][local_evt][sim_idx],
                        "pca_dxy": data["sim_pca_dxy"][local_evt][sim_idx],
                        "pca_dz": data["sim_pca_dz"][local_evt][sim_idx],
                    }

                    for hit_index in data["sim_simHitIdx"][local_evt][sim_idx]:
                        hit_index = int(hit_index)
                        x = float(value_at(data, "simhit_x", local_evt, hit_index, np.nan))
                        y = float(value_at(data, "simhit_y", local_evt, hit_index, np.nan))
                        z = float(value_at(data, "simhit_z", local_evt, hit_index, np.nan))
                        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                            continue
                        hit_type = int(first_value(value_at(data, "simhit_hitType", local_evt, hit_index, []), -1))
                        hit_type_counts[hit_type] += 1

                        row = dict(base)
                        row.update({
                            "hit_index": hit_index,
                            "hit_type": hit_type,
                            "x": x, "y": y, "z": z,
                            "r": float(np.hypot(x, y)),
                            "r_3d": float(np.sqrt(x * x + y * y + z * z)),
                            "phi": float(np.arctan2(y, x)),
                            "subdet": int(value_at(data, "simhit_subdet", local_evt, hit_index, -1)),
                            "layer": int(value_at(data, "simhit_layer", local_evt, hit_index, -1)),
                            "is_lower": int(value_at(data, "simhit_isLower", local_evt, hit_index, -1)),
                            "is_upper": int(value_at(data, "simhit_isUpper", local_evt, hit_index, -1)),
                            "is_stack": int(value_at(data, "simhit_isStack", local_evt, hit_index, -1)),
                            "module": int(value_at(data, "simhit_module", local_evt, hit_index, -1)),
                            "module_type": int(value_at(data, "simhit_moduleType", local_evt, hit_index, -1)),
                        })
                        hit_rows.append(row)

    return hit_rows, hit_type_counts


def load_available_branches(tree):
    available = set(tree.keys())
    missing = [b for b in REQUIRED_BRANCHES if b not in available]
    if missing:
        raise KeyError(f"Missing required branches: {missing}")
    return REQUIRED_BRANCHES + [b for b in OPTIONAL_BRANCHES if b in available]


def main():
    parser = argparse.ArgumentParser(description="Extract every attached hit (any hitType) for selected muon tracks.")
    parser.add_argument("--input", default=INPUT_FILE)
    parser.add_argument("--tree", default=TREE_NAME)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--eta-cut", type=float, default=ETACUT)
    parser.add_argument("--pt-cut", type=float, default=PTCUT)
    parser.add_argument("--pdg-id", type=int, default=MUON_ID)
    parser.add_argument("--max-events", type=int, default=0, help="0 = all entries")
    parser.add_argument("--batch-size", type=int, default=25, help="events per uproot read")
    parser.add_argument("--chunk-events", type=int, default=200, help="events per worker task")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    with uproot.open(args.input) as root_file:
        tree = root_file[args.tree]
        branches = load_available_branches(tree)
        n_events = tree.num_entries if args.max_events == 0 else min(tree.num_entries, args.max_events)

    tasks = []
    for start in range(0, n_events, args.chunk_events):
        stop = min(start + args.chunk_events, n_events)
        tasks.append({
            "input": args.input, "tree": args.tree, "branches": branches,
            "start": start, "stop": stop, "batch_size": args.batch_size, "args": args,
        })

    if args.workers <= 1 or len(tasks) <= 1:
        results = [process_chunk(t) for t in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_chunk, t) for t in tasks]
            for future in as_completed(futures):
                results.append(future.result())

    all_rows = []
    hit_type_counts = Counter()
    for rows, counts in results:
        all_rows.extend(rows)
        hit_type_counts.update(counts)

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(args.output_dir, "full_hits_long.csv")
    df.to_csv(csv_path, index=False)

    counts_path = os.path.join(args.output_dir, "hit_type_value_counts.txt")
    with open(counts_path, "w") as f:
        f.write("simhit_hitType value counts across all attached hits of selected tracks:\n")
        for hit_type, count in sorted(hit_type_counts.items()):
            f.write(f"  hitType {hit_type}: {count:,}\n")
        f.write(f"\nSelected tracks: {df[['event', 'sim_idx']].drop_duplicates().shape[0]:,}\n")
        f.write(f"Total hit rows: {len(df):,}\n")

    print(f"Processed {n_events:,} events, wrote {len(df):,} hit rows to {csv_path}")
    print(f"Hit type counts written to {counts_path}:")
    for hit_type, count in sorted(hit_type_counts.items()):
        print(f"  hitType {hit_type}: {count:,}")


if __name__ == "__main__":
    main()

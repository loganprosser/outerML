#!/usr/bin/env python3
"""Compare natural TTbar muon distributions and export all selected muon hits.

    python3 -m pip install uproot awkward numpy matplotlib
    python3 survey_and_extract.py --max-events-per-file 2
    python3 survey_and_extract.py  # all matching ROOT files, 1 event at a time

The full pT distribution includes every finite, charged simulated muon.
The hit CSVs use the same default cuts as the earlier extract_full_hits.py:
|eta| <= 0.9, pT >= 1.9 GeV, abs(PDG ID) == 13, q != 0.
All valid attached hits are kept, regardless of hitType, without deduplication.
"""
import argparse
import csv
import glob
from collections import Counter, defaultdict
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

ROOT_DIR = '/data2/segmentlinking/CMSSW_12_5_0/TTbar_14TeV_TuneCP5_PU200_Extended2026D88_v1'
SIM = ['sim_q', 'sim_pt', 'sim_pdgId', 'sim_eta', 'sim_simHitIdx',
       'sim_pca_pt', 'sim_pca_eta', 'sim_pca_phi', 'sim_pca_dxy', 'sim_pca_dz']
HITS = ['simhit_x', 'simhit_y', 'simhit_z', 'simhit_hitType']
OPTIONAL = ['simhit_isLower', 'simhit_isUpper', 'simhit_isStack',
            'simhit_subdet', 'simhit_layer', 'simhit_module', 'simhit_moduleType']
BASE = ['file', 'event', 'event_id', 'sim_idx', 'sim_q', 'sim_pt', 'sim_eta',
        'sim_pdgId', 'pca_c', 'pca_eta', 'pca_phi', 'pca_dxy', 'pca_dz']
HIT_COLS = BASE + ['hit_index', 'hit_type', 'x', 'y', 'z', 'r', 'r_3d', 'phi',
                   'subdet', 'layer', 'is_lower', 'is_upper', 'is_stack',
                   'module', 'module_type']
TRACK_COLS = BASE + ['n_hits', 'n_outer_hits', 'n_distinct_layers',
                     'r_min_cm', 'r_max_cm', 'r_span_cm', 'candidate']
EVENT_COLS = ['file', 'event', 'event_id', 'n_all_muons', 'n_selected_muons',
              'n_muons_with_hits', 'n_candidate_tracks', 'n_high_pt_candidates',
              'n_attached_hits', 'max_selected_pt', 'max_candidate_pt']
PT_BINS = np.array([0, 1.9, 5, 10, 20, 50, 100, 180, 500, np.inf])
R_BINS = np.array([0, 5, 10, 20, 50, 100, 200, np.inf])


def new_stats():
    return dict(events=0, all_muons=0, selected=0, with_hits=0, candidates=0,
                high_pt_candidates=0, attached_hits=0, all_pt=[], selected_pt=[],
                radius=[], hits_per_track=[], hit_types=Counter(),
                pt_bins=np.zeros(len(PT_BINS) - 1, dtype=int),
                r_bins=np.zeros(len(R_BINS) - 1, dtype=int))


def optional(hit, name, idx):
    return int(hit[name][0][idx]) if name in hit.fields else -1


def percent(a, b):
    return f'{100 * a / b:.1f}%' if b else 'n/a'


def quantiles(values):
    return ', '.join(f'{v:g}' for v in np.quantile(values, [.1, .5, .9, .99])) if values else 'none'


def write_report(f, title, s, a):
    f.write(f'\n{title}\n' + '=' * len(title) + '\n')
    f.write(f"Events: {s['events']:,}; charged simulated muons: {s['all_muons']:,}\n")
    f.write(f"Selected muons: {s['selected']:,} ({percent(s['selected'], s['all_muons'])} of all)\n")
    f.write(f"With at least one attached hit: {s['with_hits']:,} ({percent(s['with_hits'], s['selected'])} of selected)\n")
    f.write(f"Candidates: {s['candidates']:,} ({percent(s['candidates'], s['selected'])} of selected)\n")
    f.write(f"Candidates with pT >= {a.candidate_pt:g} GeV: {s['high_pt_candidates']:,}\n")
    f.write(f"Attached hit rows: {s['attached_hits']:,}\n")
    f.write('10th, 50th, 90th, 99th percentiles:\n')
    for label, key in [('all muon pT (GeV)', 'all_pt'),
                       ('selected muon pT (GeV)', 'selected_pt'),
                       ('hits per selected track', 'hits_per_track'),
                       ('selected attached hit radius (cm)', 'radius')]:
        f.write(f'  {label}: {quantiles(s[key])}\n')
    f.write('All charged muon pT bins (GeV):\n')
    for lo, hi, count in zip(PT_BINS[:-1], PT_BINS[1:], s['pt_bins']):
        f.write(f'  [{lo:g}, {hi:g}): {count:,} ({percent(count, s["all_muons"])})\n')
    f.write('Attached selected-hit radius bins (cm):\n')
    for lo, hi, count in zip(R_BINS[:-1], R_BINS[1:], s['r_bins']):
        f.write(f'  [{lo:g}, {hi:g}): {count:,} ({percent(count, s["attached_hits"])})\n')
    f.write('First simhit_hitType (empty list = -1):\n')
    for kind, n in sorted(s['hit_types'].items()):
        f.write(f'  {kind}: {n:,}\n')


def plot(s, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Install matplotlib to get the PNG; CSVs and report are complete')
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    positive = [x for x in s['all_pt'] if x > 0]
    if positive:
        lo, hi = min(positive), max(positive)
        bins = np.geomspace(max(lo, 1e-4), max(hi * 1.01, lo * 1.01), 65)
        ax[0].hist(s['all_pt'], bins=bins, histtype='step', linewidth=2,
                   label='All charged simulated muons')
        ax[0].hist(s['selected_pt'], bins=bins, histtype='step', linewidth=2,
                   label='Selected for CSV')
        ax[0].set_xscale('log')
        ax[0].legend(fontsize=8)
    ax[0].set(xlabel='Simulated pT (GeV), log scale', ylabel='Tracks',
              title='Muon pT before and after cuts')
    if s['radius']:
        ax[1].hist(s['radius'], bins=70)
    ax[1].set(xlabel='r = sqrt(x²+y²) (cm)', ylabel='Attached hit occurrences',
              title='Selected muon hit radii')
    if s['hits_per_track']:
        cap = max(2, int(np.quantile(s['hits_per_track'], .99)) + 2)
        ax[2].hist(s['hits_per_track'], bins=np.arange(cap + 1))
    ax[2].set(xlabel='Hits per selected track', ylabel='Tracks',
              title='Track hit coverage')
    fig.tight_layout()
    fig.savefig(out / 'pt_and_hit_radius.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input-dir', default=ROOT_DIR)
    p.add_argument('--pattern', default='trackingNtuple_*.root')
    p.add_argument('--tree', default='trackingNtuple/tree')
    p.add_argument('--output-dir', default='ttbar_survey_output')
    p.add_argument('--pdg-id', type=int, default=13)
    p.add_argument('--pt-min', type=float, default=1.9)
    p.add_argument('--eta-cut', type=float, default=.9)
    p.add_argument('--candidate-pt', type=float, default=180)
    p.add_argument('--outer-radius', type=float, default=20, help='cm')
    p.add_argument('--min-outer-hits', type=int, default=3)
    p.add_argument('--min-layers', type=int, default=3)
    p.add_argument('--max-events-per-file', type=int, default=0, help='0 = all')
    a = p.parse_args()
    if (a.pdg_id == 0 or min(a.pt_min, a.eta_cut, a.outer_radius,
                             a.min_outer_hits, a.min_layers, a.max_events_per_file) < 0):
        p.error('Invalid negative cut or zero PDG ID')
    files = sorted(glob.glob(str(Path(a.input_dir) / a.pattern)))
    if not files:
        p.error('No matching ROOT files')
    out = Path(a.output_dir)
    hit_dir = out / 'full_hits_by_file'
    hit_dir.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(new_stats)
    event_rows = []
    with (out / 'tracks.csv').open('w', newline='') as tf:
        tw = csv.DictWriter(tf, fieldnames=TRACK_COLS)
        tw.writeheader()
        for path in files:
            name = Path(path).name
            print('Reading ' + name, flush=True)
            with uproot.open(path, array_cache=None) as root:
                tree = root[a.tree]
                missing = set(SIM + HITS) - set(tree.keys())
                if missing:
                    raise KeyError(f'{name} missing {sorted(missing)}')
                extra = [b for b in OPTIONAL if b in tree]
                count = min(tree.num_entries, a.max_events_per_file) if a.max_events_per_file else tree.num_entries
                hit_path = hit_dir / f'{Path(name).stem}_full_hits_long.csv'
                with hit_path.open('w', newline='') as hf:
                    hw = csv.DictWriter(hf, fieldnames=HIT_COLS)
                    hw.writeheader()
                    for event in range(count):
                        data = tree.arrays(SIM, entry_start=event, entry_stop=event + 1, library='ak')
                        pdg = ak.to_numpy(data['sim_pdgId'][0])
                        q = ak.to_numpy(data['sim_q'][0])
                        pt = ak.to_numpy(data['sim_pt'][0])
                        eta = ak.to_numpy(data['sim_eta'][0])
                        all_mask = ((np.abs(pdg) == abs(a.pdg_id)) & (q != 0)
                                    & np.isfinite(pt) & (pt >= 0) & np.isfinite(eta))
                        selected = all_mask & (pt >= a.pt_min) & (np.abs(eta) <= a.eta_cut)
                        chosen = np.flatnonzero(selected)
                        all_pt = pt[all_mask]
                        event_id = int(tree['event'].array(entry_start=event, entry_stop=event + 1,
                                                            library='np')[0]) if 'event' in tree else event
                        erow = dict(file=name, event=event, event_id=event_id,
                                    n_all_muons=len(all_pt), n_selected_muons=len(chosen),
                                    n_muons_with_hits=0, n_candidate_tracks=0,
                                    n_high_pt_candidates=0, n_attached_hits=0,
                                    max_selected_pt=float(np.max(pt[chosen])) if len(chosen) else '',
                                    max_candidate_pt='')
                        for s in (stats[name], stats['ALL FILES']):
                            s['events'] += 1
                            s['all_muons'] += len(all_pt)
                            s['selected'] += len(chosen)
                            s['all_pt'].extend(all_pt.tolist())
                            s['selected_pt'].extend(pt[chosen].tolist())
                            s['pt_bins'] += np.histogram(all_pt, bins=PT_BINS)[0]
                        if len(chosen):
                            h = tree.arrays(HITS + extra, entry_start=event,
                                            entry_stop=event + 1, library='ak')
                            x = ak.to_numpy(h['simhit_x'][0])
                            y = ak.to_numpy(h['simhit_y'][0])
                            z = ak.to_numpy(h['simhit_z'][0])
                            limit = min(len(x), len(y), len(z), len(h['simhit_hitType'][0]))
                            for sim_idx in chosen:
                                si = int(sim_idx)
                                linked = ak.to_numpy(data['sim_simHitIdx'][0][si])
                                linked = linked[(linked >= 0) & (linked < limit)]
                                linked = linked[np.isfinite(x[linked]) & np.isfinite(y[linked]) & np.isfinite(z[linked])]
                                rr = np.hypot(x[linked], y[linked])
                                outer = int(np.count_nonzero(rr >= a.outer_radius))
                                if 'simhit_subdet' in h.fields and 'simhit_layer' in h.fields:
                                    sd = ak.to_numpy(h['simhit_subdet'][0][linked]).tolist()
                                    ly = ak.to_numpy(h['simhit_layer'][0][linked]).tolist()
                                    layers = len(set(zip(sd, ly)))
                                else:
                                    layers = 0
                                candidate = outer >= a.min_outer_hits and layers >= a.min_layers
                                pca_pt = float(data['sim_pca_pt'][0][si])
                                base = dict(file=name, event=event, event_id=event_id,
                                            sim_idx=si, sim_q=int(q[si]), sim_pt=float(pt[si]),
                                            sim_eta=float(eta[si]), sim_pdgId=int(pdg[si]),
                                            pca_c=float(q[si] / pca_pt) if np.isfinite(pca_pt) and pca_pt else '',
                                            pca_eta=float(data['sim_pca_eta'][0][si]),
                                            pca_phi=float(data['sim_pca_phi'][0][si]),
                                            pca_dxy=float(data['sim_pca_dxy'][0][si]),
                                            pca_dz=float(data['sim_pca_dz'][0][si]))
                                tw.writerow(dict(**base, n_hits=len(linked), n_outer_hits=outer,
                                                 n_distinct_layers=layers,
                                                 r_min_cm=float(np.min(rr)) if len(rr) else '',
                                                 r_max_cm=float(np.max(rr)) if len(rr) else '',
                                                 r_span_cm=float(np.ptp(rr)) if len(rr) else '',
                                                 candidate=int(candidate)))
                                erow['n_muons_with_hits'] += int(len(linked) > 0)
                                erow['n_candidate_tracks'] += int(candidate)
                                erow['n_high_pt_candidates'] += int(candidate and pt[si] >= a.candidate_pt)
                                erow['n_attached_hits'] += len(linked)
                                if candidate:
                                    erow['max_candidate_pt'] = max(float(erow['max_candidate_pt'] or 0), float(pt[si]))
                                for s in (stats[name], stats['ALL FILES']):
                                    s['with_hits'] += int(len(linked) > 0)
                                    s['candidates'] += int(candidate)
                                    s['high_pt_candidates'] += int(candidate and pt[si] >= a.candidate_pt)
                                    s['attached_hits'] += len(linked)
                                    s['radius'].extend(rr.tolist())
                                    s['hits_per_track'].append(len(linked))
                                    s['r_bins'] += np.histogram(rr, bins=R_BINS)[0]
                                for hi, radius in zip(linked, rr):
                                    hi = int(hi)
                                    kinds = h['simhit_hitType'][0][hi]
                                    kind = int(kinds[0]) if len(kinds) else -1
                                    for s in (stats[name], stats['ALL FILES']):
                                        s['hit_types'][kind] += 1
                                    xx, yy, zz = float(x[hi]), float(y[hi]), float(z[hi])
                                    hw.writerow(dict(**base, hit_index=hi, hit_type=kind,
                                                     x=xx, y=yy, z=zz, r=float(radius),
                                                     r_3d=float(np.sqrt(xx*xx + yy*yy + zz*zz)),
                                                     phi=float(np.arctan2(yy, xx)),
                                                     subdet=optional(h, 'simhit_subdet', hi),
                                                     layer=optional(h, 'simhit_layer', hi),
                                                     is_lower=optional(h, 'simhit_isLower', hi),
                                                     is_upper=optional(h, 'simhit_isUpper', hi),
                                                     is_stack=optional(h, 'simhit_isStack', hi),
                                                     module=optional(h, 'simhit_module', hi),
                                                     module_type=optional(h, 'simhit_moduleType', hi)))
                        event_rows.append(erow)
                        if (event + 1) % 10 == 0 or event + 1 == count:
                            print(f'  {event + 1}/{count} events', flush=True)
    with (out / 'events.csv').open('w', newline='') as ef:
        ew = csv.DictWriter(ef, fieldnames=EVENT_COLS)
        ew.writeheader()
        ew.writerows(event_rows)
    with (out / 'distribution_report.txt').open('w') as report:
        report.write('All charged simulated muons versus selected/exported muons.\n')
        report.write(f'Selection: pT >= {a.pt_min:g} GeV; |eta| <= {a.eta_cut:g}.\n')
        report.write(f'Candidate screen: >= {a.min_outer_hits} hits with r >= {a.outer_radius:g} cm '
                     f'and >= {a.min_layers} distinct (subdet, layer) pairs.\n')
        report.write('Candidate screen is a configurable coverage rule, not a fit-quality test.\n')
        report.write('Hits are attached occurrences; repeated indices are counted repeatedly.\n')
        write_report(report, 'ALL FILES', stats['ALL FILES'], a)
        for path in files:
            write_report(report, Path(path).name, stats[Path(path).name], a)
    ranked = sorted(event_rows, key=lambda e: (e['n_high_pt_candidates'],
                                                e['n_candidate_tracks'],
                                                float(e['max_candidate_pt'] or 0)), reverse=True)
    with (out / 'candidate_events.txt').open('w') as f:
        f.write('Ranked by high-pT candidate count, candidate count, then highest candidate pT.\n')
        for e in ranked[:40]:
            f.write(f"{e['file']} entry={e['event']} event_id={e['event_id']} "
                    f"all_muons={e['n_all_muons']} selected={e['n_selected_muons']} "
                    f"candidates={e['n_candidate_tracks']} high_pt_candidates={e['n_high_pt_candidates']} "
                    f"max_candidate_pt={e['max_candidate_pt']}\n")
    plot(stats['ALL FILES'], out)
    s = stats['ALL FILES']
    print(f"Done: {s['events']} events, {s['all_muons']} muons, {s['selected']} "
          f"selected tracks, {s['attached_hits']} exported hit rows")
    print('Results: ' + str(out.resolve()))


if __name__ == '__main__':
    main()

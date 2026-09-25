#!/usr/bin/env python3
"""Inventory ROOT branches and preview data without scanning full datasets.

Install: python3 -m pip install uproot awkward
Run:     python3 inspect_root_files.py
         python3 inspect_root_files.py --sample-events 0  # metadata only
         python3 inspect_root_files.py --preview-pattern 'sim*'

Default: inspect metadata in every matching file, preview two entries from
the first readable tree. Each branch is read separately; ROOT may decompress
whole baskets even when only two entries are requested. Samples are not
dataset-wide distributions. Files are opened read-only.
"""
import argparse
import csv
import fnmatch
import glob
from pathlib import Path

import awkward as ak
import uproot

INPUT_DIR = '/data2/segmentlinking/CMSSW_12_5_0/TTbar_14TeV_TuneCP5_PU200_Extended2026D88_v1'


def preview(value, limit, depth=0):
    """Bound output before converting potentially huge nested arrays."""
    if isinstance(value, ak.Array):
        if depth >= 3:
            return '<{} items>'.format(len(value))
        parts = [preview(x, limit, depth + 1) for x in value[:limit]]
        if len(value) > limit:
            parts.append('... ({} total)'.format(len(value)))
        return '[' + ', '.join(parts) + ']'
    if isinstance(value, ak.Record):
        return '{' + ', '.join(k + ': ' + preview(value[k], limit, depth + 1)
                               for k in value.fields[:limit]) + '}'
    return repr(value)[:120]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', default=INPUT_DIR)
    parser.add_argument('--pattern', default='trackingNtuple_*.root')
    parser.add_argument('--input', nargs='+', help='Explicit files or quoted globs; overrides directory')
    parser.add_argument('--tree', default='trackingNtuple/tree')
    parser.add_argument('--output-dir', default='root_inspection')
    parser.add_argument('--sample-events', type=int, default=2)
    parser.add_argument('--entry-start', type=int, default=0)
    parser.add_argument('--sample-each-file', action='store_true')
    parser.add_argument('--preview-pattern', default='*', help="E.g. 'sim*' or '*cov*'")
    parser.add_argument('--preview-items', type=int, default=5)
    args = parser.parse_args()
    if min(args.sample_events, args.entry_start) < 0 or args.preview_items < 1:
        parser.error('Entry counts must be nonnegative and preview-items must be positive')
    patterns = args.input or [str(Path(args.input_dir) / args.pattern)]
    files = sorted({str(Path(f).resolve()) for p in patterns for f in glob.glob(p)})
    if not files:
        parser.error('No matching files: ' + ', '.join(patterns))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    schemas = []
    sampled = False
    failures = 0
    with (out / 'inspection_report.txt').open('w') as report, \
         (out / 'branches.csv').open('w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(['file', 'tree', 'events', 'group', 'branch', 'root_type', 'title'])

        def log(line=''):
            report.write(line + '\n')

        log('ROOT inventory: metadata from every file; previews from selected entries only.')
        log('Groups are branch-name prefixes, not verified physics definitions.')
        log('Index branches link collections; do not assume different collections align.')
        log('Integer category meanings and physical units require producer documentation.')
        for path in files:
            print('Inspecting ' + path, flush=True)
            log('\n' + '=' * 80 + '\nFILE: ' + path)
            try:
                with uproot.open(path, array_cache=None) as root:
                    log('ROOT objects:')
                    for name, classname in root.classnames(recursive=True).items():
                        log('  {}: {}'.format(name, classname))
                    if args.tree not in root:
                        raise KeyError('Requested tree is absent: ' + args.tree)
                    tree = root[args.tree]
                    schema = tree.typenames()
                    schemas.append((path, schema))
                    log('Events: {:,}; branches: {:,}'.format(tree.num_entries, len(schema)))
                    print('  {:,} events, {} branches'.format(tree.num_entries, len(schema)))
                    do_sample = args.sample_events > 0 and (args.sample_each_file or not sampled)
                    start = min(args.entry_start, tree.num_entries)
                    stop = min(start + args.sample_events, tree.num_entries)
                    if do_sample:
                        log('Preview entry range: [{}, {})'.format(start, stop))
                    group = None
                    for name, typename in sorted(schema.items()):
                        new_group = name.split('_', 1)[0]
                        if new_group != group:
                            group = new_group
                            log('\nGROUP: ' + group)
                        branch = tree[name]
                        title = getattr(branch, 'title', '')
                        writer.writerow([path, args.tree, tree.num_entries, group, name, typename, title])
                        log('  {} | {} | {}'.format(name, typename, title))
                        if do_sample and stop > start and fnmatch.fnmatchcase(name, args.preview_pattern):
                            try:
                                values = branch.array(entry_start=start, entry_stop=stop, library='ak')
                                log('    Awkward type: ' + str(ak.type(values)))
                                for index, value in enumerate(values, start):
                                    count = ' ({} items)'.format(len(value)) if isinstance(value, ak.Array) else ''
                                    log('    entry {}{}: {}'.format(index, count, preview(value, args.preview_items)))
                                del values
                            except Exception as exc:
                                log('    PREVIEW ERROR: {}: {}'.format(type(exc).__name__, exc))
                    if do_sample and stop > start:
                        sampled = True
            except Exception as exc:
                failures += 1
                message = 'FILE ERROR: {}: {}'.format(type(exc).__name__, exc)
                log(message)
                print('  ' + message)

        log('\n' + '=' * 80 + '\nSCHEMA COMPARISON')
        if schemas:
            reference_path, reference = schemas[0]
            log('Reference: ' + reference_path)
            for path, schema in schemas[1:]:
                missing = sorted(set(reference) - set(schema))
                extra = sorted(set(schema) - set(reference))
                changed = sorted(k for k in set(schema) & set(reference) if schema[k] != reference[k])
                log('\n' + path)
                log('  Same names and types: ' + str(not (missing or extra or changed)))
                log('  Missing: ' + repr(missing))
                log('  Extra: ' + repr(extra))
                for name in changed:
                    log('  Changed {}: {} -> {}'.format(name, reference[name], schema[name]))
        log('\nFiles with errors: {}'.format(failures))
    print('\nReport: ' + str(out / 'inspection_report.txt'))
    print('Branch table: ' + str(out / 'branches.csv'))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())

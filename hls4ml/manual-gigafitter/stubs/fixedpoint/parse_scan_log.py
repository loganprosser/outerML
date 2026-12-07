"""scan.py crashed when dumping its json (a numpy array in the saturation counters); the widths are in the last 'pass' line of its log -> scan_{mode}_{tag}.json (widths + LUT)
python parse_scan_log.py LOG MODE TAG [BOOT_B] [FX_PQ]"""
import ast
import json
import sys
from pathlib import Path

log, mode, tag = sys.argv[1:4]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 100
pq = float(sys.argv[5]) if len(sys.argv) > 5 else 100.0
last = [l for l in open(log, errors="ignore") if l.startswith("pass")][-1]
w = ast.literal_eval(last[last.index("{"):last.index("}") + 1])
LUT0 = dict(A_trig=14, F_trig=34, A_rcp=14, F_rcp=34, nr=1, interp=True)
json.dump(dict(mode=mode, tol=0, boot_B=B, FX_PQ=pq, widths=w, lut=LUT0, note="recovered from the log's last pass line (scan.py json dump failed on the saturation counters)"), open(Path(__file__).resolve().parent / f"scan_{mode}_{tag}.json", "w"), indent=1)
print(mode, w)

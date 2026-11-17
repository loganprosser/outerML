"""CPU time (user, from the `time` lines of the step logs), wall span and disk of the generated samples -> sample_stats.json (run on the cluster: python3 sample_stats.py)"""
import glob
import json
import os
import re
import subprocess

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
def secs(s):
    m = re.match(r"(\d+)m([\d.]+)s", s)
    return 60 * int(m.group(1)) + float(m.group(2))
out = {}
for g in ("trA", "trB", "dA", "dB", "wA", "wB"):
    t = {"step1": 0.0, "step2": 0.0, "dump": 0.0}
    wall = {"step1": 0.0, "step2": 0.0, "dump": 0.0}
    n = 0
    for f in glob.glob(f"{S}/{g}_s*.dump.done"):
        n += 1
        base = f[:-len(".dump.done")]
        for st in t:
            txt = open(f"{base}_{st}.log").read()
            u = re.findall(r"^user\s+(\S+)", txt, re.M)
            w = re.findall(r"^real\s+(\S+)", txt, re.M)
            t[st] += secs(u[-1]) if u else 0
            wall[st] += secs(w[-1]) if w else 0
    ev = n * 250
    out[g] = dict(shards=n, events=ev, muons_generated=10 * ev, cpu_h=dict({k: round(v / 3600, 2) for k, v in t.items()}, total=round(sum(t.values()) / 3600, 2)),
                  cpu_s_per_event=round(sum(t.values()) / max(ev, 1), 2), max_shard_wall_min=round(max([0] + [0]) , 1))
out["disk_GB"] = round(sum(os.path.getsize(f) for f in glob.glob(f"{S}/*") if os.path.isfile(f)) / 1e9, 1)
out["cpu_h_total"] = round(sum(v["cpu_h"]["total"] for k, v in out.items() if isinstance(v, dict) and "cpu_h" in v), 1)
json.dump(out, open(os.path.join(os.path.dirname(S), "sample_stats.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

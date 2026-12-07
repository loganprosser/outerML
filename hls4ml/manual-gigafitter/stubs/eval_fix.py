"""eval_fix.py: evaluate_nets.py with its output redirected to diag_eval/ (existing results_nets_*.json / tables_nets_*.md untouched).
  eval_fix.py g17 --runs RUNSDIR --cfgs 1      (RUNSDIR must hold all five targets of cfg 1; same arguments as evaluate_nets.py)"""
import shutil
import sys
from pathlib import Path

import evaluate_nets as EN

out = Path(__file__).resolve().parent / "diag_eval"
out.mkdir(exist_ok=True)
shutil.copy(EN.HERE / "cost_gf.json", out / "cost_gf.json")
EN.HERE = out
tag = sys.argv[sys.argv.index("--runs") + 1].rstrip("/").split("/")[-1]
EN.main()
for f in ("results_nets_g17.json", "tables_nets_g17.md"):
    if (out / f).exists():
        (out / f).rename(out / f.replace("nets_g17", f"nets_g17.{tag}"))

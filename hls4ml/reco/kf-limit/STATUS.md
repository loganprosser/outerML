# kf-limit STATUS (resume notes, 2026-11-17)

Dir (local mirror + cluster): .../outerML/hls4ml/reco/kf-limit ; cluster run: `bash run.sh script.py args` (RI_PROCS <= 24); `./sync.sh push|pull`.

All computing steps are DONE; the cluster holds lim_{A,B}.npz, pull_{A,B}.npz, val_hits.npz (large, not mirrored). Local: results.json, tables.md, report_tables.md, validate.md/json, meas.json, synth*.json, kf_limit.png, kf_limit_free.png.

- [x] lib.py, validate.py + validate_summary.py (task 1)
- [x] limit.py A,B (task 2/3/6; sets L0n..L4m, L4sl, Lmh, X*)
- [x] pulls.py A,B (task 5)
- [x] report_limit.py 300, make_tables.py, make_report.py (task 4)
- [x] synth.py 2000 [meas] (estimator closure)
- [ ] report.md: the write of report.md was refused by the sub-agent tool policy; the report text was returned in the final reply of the sub-agent and must be saved as report.md by the main session.

To resume: re-run the commands in the order above (see run.sh); order matters: validate -> validate_summary -> limit -> pulls -> report_limit -> make_tables -> make_report -> synth.

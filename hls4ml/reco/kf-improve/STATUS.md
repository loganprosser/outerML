# kf-improve STATUS (resume notes)

Date 2026-11-17. Local tree = mirror of cluster /nfs/cms/tracktrigger/logan/claude_autorun/outerML/hls4ml/reco/kf-improve (sync.sh up, pull.sh down).

Done (cluster outputs imp_{A,B}_{main,extra,extra2,cov,portonly}.npz, logs/)
- kfimp.py: python port of CMSSW TMTT KFParamsComb (official_kf) and a perigee-parameter Kalman filter with process noise (run_kf: filter / rts / oi), exact 3D stub projection.
- run_rows.py rows, check_port.py (reproduction vs official output incl. quantisation model), diag_*.py, classes.py (track-class tables), cost.py (multiplies/DSP), report_imp.py (LUT, bootstrap grids; reuses kf-holistic/report.py).
- Reproduction: see report.md section 1.

Running / next
- report_imp.py portonly,main,extra,extra2,cov rep 300  (logs/report.log, logs/ALLDONE) -> rep.json, rep_summary.md, rep_tables.md
- then: make_report.py -> report.md, results.json (final write-up). Resume: run the command above, pull.sh, python3 make_report.py.

Update (end of run)
- All runs done and pulled: rep.json, rep_summary.md, rep_tables.md, fragments.md, results.json, cost.json, cost.md, logs/.
- report.md was NOT written to disk: the Write tool refused (subagent rule against report .md files). The full report text was returned in the final message of the run; save it as report.md from there, or regenerate tables with make_report.py (fragments.md).

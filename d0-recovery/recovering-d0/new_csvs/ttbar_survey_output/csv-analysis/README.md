# TTbar survey distribution plots

These are the distribution plots from `recovering-d0/csv-analysis`, regenerated for the six TTbar survey CSV exports. Run from the repository root:

```bash
codex/.venv/bin/python recovering-d0/new_csvs/ttbar_survey_output/csv-analysis/run_analysis.py
```

The script writes the simulated muon energy histogram, six track parameter histograms, hit counts by detector layer, and hit counts by transverse and 3D radius. Track plots count each `(file, event, sim_idx)` once; hit plots count hit rows. Energy uses 5 GeV bins and total muon energy from `sim_pt` and `sim_eta`. The broad `d₀` range is retained because the TTbar sample includes displaced muons.

The original ROOT input location was `/data2/segmentlinking/CMSSW_12_5_0/TTbar_14TeV_TuneCP5_PU200_Extended2026D88_v1/trackingNtuple_*.root`, with files `trackingNtuple_{2,11,105,107,110,113}.root` (50 events each). The ROOT files are not copied into this workspace; the plot script uses the survey CSV exports in the parent directory.

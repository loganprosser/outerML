# recovering-d0

Running log for this project. Keep entries short.

## 2026-09-01 — old-project (SimToRecoDL)

Context from the prior repo, carried over before starting fresh here.

- Source data: CMSSW Phase-2 `trackingNtuple` ROOT files (10-muon gun samples),
  e.g. `trackingNtuple_10mu_pt_0p5_50.root`. Lived at `/data2/segmentlinking/...`
  on a remote CMS tracktrigger machine — not present on this machine, and not
  in this repo.
- Selection: muons only, `|eta| < 0.9`, `pt > 1.9`, `q != 0`.
- Hits: `hitType == 4` = Outer Tracker silicon (lower sensors only), `hitType == 0`
  = inner/pixel. `rootToCSV_multiHitTypes.py` pulled both into one wide CSV per
  track, one row per attached hit type slot.
- Targets predicted: `pca_c`, `pca_eta`, `pca_phi`, `pca_dxy` (d0), `pca_dz`.
- Derived CSVs got staged on NFS (`/nfs/cms/tracktrigger/logan/...`) and read
  from there by the training scripts (`helpers_data.py`).
- No raw ROOT file survives locally — only the filtered/flattened CSVs.

## 2026-09-01 — start

- New repo, fresh start. Goal: recover `d0` (`pca_dxy`) specifically.
- TBD: what's different this time / first experiment.

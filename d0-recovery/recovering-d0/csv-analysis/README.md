# Hit energy and radius view

Run `../../codex/.venv/bin/python plot_hit_energy.py` from this directory. It
adds `r_3d = sqrt(x² + y² + z²)` in cm to the source CSV if missing and saves
`hit_energy_histogram.png` here. The existing `r` is the 2D
transverse radius `sqrt(x² + y²)` in cm.

The CSV contains `sim_pt` and `sim_eta`, not energy deposited in a hit. The
plot calculates the associated simulated muon's total energy as
`sqrt((sim_pt * cosh(sim_eta))² + m_mu²)` with `m_mu = 0.1056583755 GeV`.
The histogram counts each `(event, sim_idx)` track once, matching the
transverse-momentum panel in `track_parameter_histograms.png`. It uses 10 GeV
bins.

`energy_calculation.md` is a short Markdown note showing the energy
formula used by the histogram.

Run `../../codex/.venv/bin/python plot_hits_by_radius.py` for
`hits_by_transverse_radius.png`: counts of all hit rows in 2 cm bins of the
existing 2D transverse radius `r`.

Run `../../codex/.venv/bin/python plot_hits_by_radius_2d_vs_3d.py` for
`hits_by_2d_and_3d_radius.svg`: overlaid hit-count histograms for `r` and
`r_3d`, using shared 2 cm bins.

Run `../../codex/.venv/bin/python plot_hits_by_layer.py` for
`hits_by_detector_layer.png`: one bar per `(subdet, layer)`, with all remaining
subdetector codes in an "Other" bar. Exact group counts are in
`hits_by_detector_layer.csv`.

Run `../../codex/.venv/bin/python plot_track_parameters.py` to create
`track_parameter_histograms.png`. This figure shows `sim_pt` and the five PCA
track parameters. It counts each `(event, sim_idx)` track once, rather than
weighting tracks by their number of hits. `pca_dxy` is converted from cm to
micrometers for readability; all other values retain their CSV units.

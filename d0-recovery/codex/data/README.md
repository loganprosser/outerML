# Data

The scripts intentionally do not duplicate the 81 MB source CSV. By default,
`prepare_dataset.py` reads:

`../../recovering-d0/full_hits_output/full_hits_long.csv`

It writes a compact, deduplicated `tracks.npz`, the inferred radial layer
cutoffs, and a deterministic train/validation split into this directory.
Those generated files are reproducible and can be deleted and rebuilt.


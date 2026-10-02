# Current Pearson correlations

All values use the held-out validation events. `r` is the Pearson correlation
between the per-track prediction and simulation truth; it is not radius.

## Outer-only cutoff (19.4994 cm)

| Quantity | Method | Pearson r |
|---|---|---:|
| d0 | raw Kasa | 0.0983 |
| d0 | learned calibration | **0.5397** |
| pT | derived from Kasa q/pT | 0.9998 |
| q/pT (`pca_c`) | raw Kasa | 1.0000 |
| eta | raw Kasa | 1.0000 |
| phi0 | raw Kasa | 1.0000 |
| z0 (`pca_dz`) | raw Kasa | 1.0000 |

The learned model currently calibrates only d0. All other entries are direct
outputs of the unweighted Kasa circle plus z-versus-arc fit.

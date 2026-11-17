# Kalman: the L1 track fit on the official stubs

All studies use CMS's own L1 stubs (CMSSW_17_0_0, geometry D121). The folders here are links into `../reco/`, so every script keeps
working with its original paths (and the cluster mirror under `claude_autorun/outerML/hls4ml/reco/`).

## The studies

| folder | question | answer |
|---|---|---|
| `kf-compare` | What does the default L1 Kalman filter do? Our plain fit against it | Floating-point TMTT filter: stub errors in separate φ and z terms, no scattering between layers, bend unused in the fit. Our plain fit wins at high pT, loses pT below 10 GeV |
| `kf-firmware` | The firmware (bit-accurate) filter | Weaker than the default: pT at ≥135 GeV 9.35 % against 4.93 % |
| `kf-holistic` | Our full fit on the stubs | Better than both filters in every bin or equal: 107 better / 5 equal / 0 worse (default), 112 / 0 / 0 (firmware) |
| `kf-improve` | The filter with our ingredients | Ties our fit in every bin, at 185-308 DSPs against 683 |
| `kf-pileup` | 200 pileup, ttbar, efficiency and fakes | Still no bin worse (200-pileup muons: 105 / 7 / 0); our χ² as track-quality cut: fake fraction 0.0008 against 0.0020 when keeping 95 % of the uncut efficiency (ttbar, pions) |
| `kf-limit` | How far from the best possible (Cramér-Rao limit) | At the limit for φ and for pT above 65 GeV; pT below 30 GeV up to 1.38× the limit, z0 and η 1.07-1.16× |
| `kf-nn` | Kalman filter + NN ("Frankenstein"), and our old FastFit + NN, on the same stubs | Frankenstein best, but only 3-6 % in z0 and η over the improved filter alone, for about 1,500 more DSPs; FastFit + NN worse than the default filter in 68 of 112 cells |

`gun17` links the sample everything is tested on: about 40,000 muons, no pileup, pT 2-200 GeV.

## Key numbers (beam mode, all |η|, 1σ resolution)

| fit | pT 2-5 GeV [%] | pT ≥135 GeV [%] | φ ≥135 GeV [mrad] | z0 2-5 GeV [mm] | z0 ≥135 GeV [mm] |
|---|---|---|---|---|---|
| default L1 Kalman filter | 1.41 | 4.93 | 0.125 | 1.93 | 1.73 |
| ours = improved Kalman filter (+ bias table) | 1.04 | 2.50 | 0.067 | 1.75 | 1.11 |
| limit (Cramér-Rao, measured stub errors) | 0.75 | 2.49 | 0.069 | 1.55 | 1.02 |

## Cost (multiply counts, DSP = multiplies × 22 / 108; no synthesis)

| fit | DSPs |
|---|---|
| default L1 Kalman filter | 79 (published state updater: 52) |
| improved Kalman filter | 185 (stubs already chosen), about 250-265 (keeping the inside-out pass for stub choice), 308 (with a smoother) |
| our Gauss-Newton fit with scattering kinks | 683 |

## How the Kalman filter compares with FastFit + NN

- FastFit + NN: all hits at once into one algebraic circle and line fit, then a small net corrects the parameters.
- Kalman filter: the hits one at a time. At each layer: carry the track to the next layer (adding the scattering noise), then update it with that layer's stub, weighted by the stub's error. After the last stub: the 5 parameters and their error matrix.
- Same input (the track's stubs), same output (5 parameters). The filter takes FastFit's place; a net can still sit after it (`kf-nn`).

## FastFit + NN vs Kalman vs both (`kf-nn`, 16x16 nets, gun17; better / equal / worse of 112 cells = 4 parameters × 7 pT bins × 4 |η| regions, beam mode)

| model | vs default filter | vs improved filter + bias table | same at 200 pileup, nothing retrained | DSPs |
|---|---|---|---|---|
| FastFit + net (old method) | 11 / 33 / 68 | 0 / 2 / 110 | 10 / 40 / 62 vs default | 846 + FastFit |
| official KF outputs + χ² + net | 27 / 85 / 0 | 0 / 8 / 104 | 22 / 90 / 0 vs default | 521 |
| improved filter + bias table | 108 / 4 / 0 | – | 105 / 7 / 0 vs default | 185-308 |
| Frankenstein: improved filter + error matrix, χ², layer pattern, per-stub residuals + net | 109 / 3 / 0 | 40 / 72 / 0 | 37 / 75 / 0 vs improved | 1,711-1,834 |

- Gain of the Frankenstein over the improved filter: z0 3.5-6.4 % and η 3.6-4.4 % above 10 GeV, pT up to 3.6 % (the version without residuals), almost nothing in φ (3 of 28 cells better). d0: 9 / 18 / 1 of 28.
- "vs default filter": the default filter as it is, without a bias table (with one: 21 / 91 / 0).
- Without per-stub residuals (34 inputs): 20 / 92 / 0 vs the improved filter, 1,087-1,210 DSPs.
- A net cannot rebuild the improved filter from the official filter's outputs (0 / 8 / 104).
- d0 nets need a displaced-vertex training sample (±1.4 cm); on prompt muons they learn d0 = 0.
- New samples, no pileup: 400k prompt muons for training (36.2 CPU-h), 300k displaced for d0 (700k in all, 64.5 CPU-h). Full report: `kf-nn/report.md`.

## Caveats

- No synthesis or fixed-point study of any fit; the improved filter's cheap (sparse) form is untested for the bend and scattering terms.
- Pileup samples reuse a local minimum-bias library (each event about 350 times).
- The limit's systematic uncertainty (measured stub errors) is not quantified.

## Videos

`video/kalman_explainer.mp4` (FastFit vs the Kalman filter, the improved filter, the Frankenstein; `kalman_video.py`),
`../reco-final/video/limit_explainer.mp4` (the Cramér-Rao limit), `../reco-final/video/stubs_explainer.mp4` (stubs and our fit).

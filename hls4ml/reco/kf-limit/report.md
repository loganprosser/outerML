# kf-limit: our fit and the L1 Kalman filters against the Cramer-Rao limit on the official stubs (gun17)

Written by the study agent (it could not write files itself); saved by the main session 2026-11-17. Main-session spot-checks against
`results.json`: beam, all |eta|, pT >= 135 GeV: ours + LUT / L4m pT 1.006, phi 0.961; official KF pT 1.984, phi 1.799; measured 1 sigma
ours pT 2.501 %, phi 0.0665 mrad, official pT 4.933 %, phi 0.1246 mrad (same as kf-holistic); pulls phi official 1.565, ours 0.839.
Other numbers not re-derived.

**Verdict.** The expectation (we cannot get much better) holds for phi above 10 GeV, pT above 65 GeV, and free-mode d0 at >= 135 GeV.
It does not hold for pT below 30 GeV, nor for z0 and eta, which sit 7-16 % above the limit at every pT. The ratios carry a bootstrap
uncertainty of 2.4 % (median half-width, max 5.5 %); the limit's systematic uncertainty (2S across errors, along-strip errors) is not
quantified.

## 1. Error-model validation

Truth helix extrapolated to every stub plane, B sample, 226,888 hits at pT >= 30 GeV. The residual (Lorentz-corrected stub minus true
crossing) contains real scattering, removed two ways: (M) maximum likelihood after subtracting the modelled scattering variance; (R)
s68^2 against 1/pT^2 over 30-200 GeV, intercept at infinite pT, per layer. The limit uses R, hit-weighted per class. Raw rms, mean and M
use pT >= 100 GeV.

| class | assumed across [um] | measured across [um] | raw rms [um] | mean [um] | along assumed / measured [um] | scatter slope measured / model |
|---|---|---|---|---|---|---|
| PS barrel flat | 28.9 | 18.8 | 22.3 | +0.7 | 423 / 407 | 1.25 |
| PS barrel tilted | 28.9 | 22.4 | 26.2 | +1.6 | 423 / 405 | 1.17 |
| PS disk | 28.9 | 27.4 | 36.1 | 0.0 | 423 / 397 | 1.05 |
| 2S barrel flat | 26.0 | 17.5 | 40.8 | +0.2 | 14506 / 13909 | 1.38 |
| 2S disk | 26.0 | 25.8 | 55.6 | +1.2 | 14506 / 12776 | 1.25 |

- Across the strips: the assumed pitch/sqrt12 is 1.29-1.54x the measured error in the barrel, about right in the disks (1.01-1.05x). 2S values carry 5-7 um uncertainty (M gives 22.7 for 2S flat, 31.1 for 2S disk). R is close to the offline `class_table.json` (0.9-5.6 um apart, hit-weighted core widths; the agent's 0.7-4 um was not reproduced).
- Along the strips: measured errors are 4-6 % below length/sqrt12 (PS disk 6 %), 2S disks 12 % below.
- Lorentz correction: residual mean <= 1.6 um (a bias, not information).
- Scattering: per-layer measured/model slopes range 0.89-1.45 (outer layers 1.05-1.45, inner about 0.9) against the two-value radiation-length model; may contain a 1/pT helix mismatch from the field map, not separated.
- Bend code: pseudo-hit width matches the lower-sensor width within 0.2-1.2 um after the assumed quantisation; fitted quantisation scale 0.5-0.7 (PS barrel), 1.0 (PS disks); assumed term kept.
- Cluster width (strip parity): not measurable from the dump; section 6 uses `reco-hitmodel/class_table.json`.

The full limit uses the measured errors (L4m). Relative to the assumed-error limit L4 (beam, all |eta|, 10-30 -> >= 135 GeV): z0 -6.4 -> -8.5 %, phi -3 -> -12 %, pT -3 -> -14 %, eta -5.6 -> -7.4 %.

## 2. Information sets

Model: the kf-holistic G fit (5 perigee parameters, one arc length per hit, Highland kinks as nuisances), 5x5 block of J^-1 at the true parameters. Scattering is in every set from L0 on; only the measurements vary. L0n, L1n, L2n: no scattering (optimistic, for the record). L0, L1, L2: with scattering. L0p, L1p: with the pre-first-stub kink. L4: exact covariance, bend, pre-first-stub kink, beam line. L4m: L4 with measured errors (the full limit). L4sl: L4m with per-layer measured scattering. Own information set: L0p for the official and firmware KF, L4 for ours and the improved KF. Beam mode keeps the beam line in every set.

Beam, all |eta|, limit 1 sigma at 10-30 GeV and >= 135 GeV:

| set | z0 10-30 | z0 >=135 [mm] | phi 10-30 | phi >=135 [mrad] | pT 10-30 | pT >=135 [%] |
|---|---|---|---|---|---|---|
| L0n | 1.615 | 1.623 | 0.0877 | 0.0878 | 0.375 | 3.225 |
| L1n | 1.235 | 1.247 | 0.0955 | 0.0946 | 0.424 | 3.549 |
| L2n | 1.104 | 1.116 | 0.0761 | 0.0751 | 0.328 | 2.720 |
| L0 | 1.622 | 1.623 | 0.1201 | 0.0884 | 0.930 | 3.352 |
| L2 | 1.186 | 1.118 | 0.1127 | 0.0758 | 0.903 | 2.871 |
| L0p | 1.623 | 1.623 | 0.2163 | 0.0910 | 0.948 | 3.359 |
| L4 | 1.192 | 1.117 | 0.2123 | 0.0790 | 0.919 | 2.878 |
| L4m | 1.115 | 1.022 | 0.2061 | 0.0693 | 0.890 | 2.486 |
| L4sl | 1.122 | 1.022 | 0.2079 | 0.0694 | 0.947 | 2.514 |

- Exact covariance vs the official diagonal model (L1 vs L0, with scattering), >= 135 GeV: z0 -23 %, eta -19.5 %; phi +7.7 %, pT +9.4 %.
- Bend (L2 vs L1, with scattering), >= 135 GeV: z0 -10.5 %, phi -20.4 %, pT -21.7 %.
- Pre-first-stub kink: raises the phi limit 1.88x at 10-30 GeV (0.113 -> 0.212 mrad); our fit + LUT is at 0.2225 mrad, consistent with it (not a test of the material value x/X0 = 0.08 cosh eta at 8 cm).
- Per-layer scattering (L4sl vs L4m): pT limit +6.4 % at 10-30 GeV, +7.3 % at 2-5 GeV (barrel +12.6 %).

## 3. Measured 1 sigma against the limit

Limit 1 sigma = mixture quantile of the per-muon Gaussians; bootstrap B = 300, same resample for numerator and denominator. Beam, all |eta|, ratio to L4m; L4m 1 sigma per bin (2-5 ... >= 135 GeV): z0 1.547 / 1.291 / 1.115 / 1.043 / 1.021 / 1.022 / 1.022 mm; phi 0.977 / 0.469 / 0.206 / 0.109 / 0.0814 / 0.0734 / 0.0693 mrad; pT 0.752 / 0.780 / 0.890 / 1.12 / 1.456 / 1.86 / 2.486 %; eta 26.7 / 18.7 / 14.9 / 13.6 / 13.5 / 13.5 / 13.4 (1e-4).

| par | fit | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|---|
| z0 | official KF | 1.24 | 1.40 | 1.55 | 1.68 | 1.68 | 1.64 | 1.69 |
| z0 | firmware KF | 1.67 | 1.82 | 2.11 | 2.24 | 2.27 | 2.24 | 2.28 |
| z0 | ours + LUT | 1.13 | 1.15 | 1.12 | 1.12 | 1.07 | 1.07 | 1.08 |
| z0 | improved KF + LUT | 1.14 | 1.15 | 1.12 | 1.12 | 1.07 | 1.07 | 1.08 |
| phi | official KF | 1.25 | 1.21 | 1.31 | 1.48 | 1.70 | 1.77 | 1.80 |
| phi | firmware KF | 1.25 | 1.24 | 1.53 | 2.16 | 2.65 | 2.87 | 3.08 |
| phi | ours + LUT | 1.05 | 1.06 | 1.08 | 1.07 | 1.03 | 1.01 | 0.96 |
| phi | improved KF + LUT | 1.05 | 1.05 | 1.08 | 1.07 | 1.03 | 1.01 | 0.96 |
| pT | official KF | 1.88 | 1.79 | 1.72 | 1.77 | 1.91 | 1.97 | 1.98 |
| pT | firmware KF | 2.06 | 1.95 | 2.09 | 2.62 | 3.16 | 3.37 | 3.76 |
| pT | ours + LUT | 1.38 | 1.27 | 1.19 | 1.13 | 1.09 | 1.05 | 1.01 |
| pT | improved KF + LUT | 1.38 | 1.28 | 1.19 | 1.14 | 1.08 | 1.06 | 1.01 |
| eta | official KF | 1.16 | 1.32 | 1.45 | 1.56 | 1.55 | 1.55 | 1.56 |
| eta | firmware KF | 1.39 | 1.58 | 1.83 | 1.94 | 1.96 | 1.97 | 2.01 |
| eta | ours + LUT | 1.10 | 1.16 | 1.13 | 1.10 | 1.10 | 1.09 | 1.09 |
| eta | improved KF + LUT | 1.09 | 1.16 | 1.13 | 1.10 | 1.10 | 1.09 | 1.09 |

Against each fit's own information set (beam, all |eta|, min-max over the 7 bins):

| fit | z0 | phi | pT | eta |
|---|---|---|---|---|
| official KF (vs L0p) | 1.04-1.09 | 1.19-1.38 | 1.47-1.91 | 1.06-1.10 |
| firmware KF (vs L0p) | 1.40-1.45 | 1.22-2.34 | 1.92-2.78 | 1.27-1.36 |
| ours (vs L4) | 0.98-1.10 | 0.84-1.05 | 0.87-1.37 | 1.01-1.12 |
| improved KF (vs L4) | 0.98-1.11 | 0.84-1.05 | 0.87-1.37 | 1.01-1.12 |

- Official KF: efficient in z0 and eta, inefficient in phi and pT (likely the missing scattering process noise; not isolated). At >= 135 GeV, information x efficiency: z0 1.69 = 1.59 x 1.07, phi 1.80 = 1.31 x 1.37, pT 1.98 = 1.35 x 1.47, eta 1.56 = 1.47 x 1.06.
- Firmware KF: own information set assumed equal to L0p (unverified; it uses fewer stubs, so its inefficiency is likely overstated).
- Free mode, ours + LUT / L4m (2-5 ... >= 135 GeV): d0 1.18 / 1.19 / 1.14 / 1.10 / 1.11 / 1.09 / 1.00; z0 1.09-1.15; phi 1.20 / 1.21 / 1.17 / 1.13 / 1.13 / 1.08 / 1.02; pT 1.39 / 1.26 / 1.22 / 1.10 / 1.12 / 1.13 / 1.01; eta 1.09-1.16. Official KF d0: 1.37-2.01.
- Ours vs improved KF: ratio median 1.000, range 0.970-1.019 (112 beam cells), 0.987-1.012 (140 free cells).
- Ours, beam, 28 cells per parameter (<= 1.05 / 1.05-1.10 / 1.10-1.20 / > 1.20): phi 15 / 13 / 0 / 0; z0 1 / 11 / 15 / 1; eta 2 / 12 / 14 / 0; pT 7 / 5 / 7 / 9. Above 1.20 (beam): pT at 2-10 GeV in all regions, barrel pT 10-30 GeV (1.23), endcap z0 2-5 GeV (1.23). Free: d0 barrel and transition 2-10 GeV (1.21-1.28), phi 2-10 GeV (and barrel 10-30 GeV, 1.21), pT 2-30 GeV, endcap z0 2-5 GeV.
- Region tables: `tables.md`. Figures: `kf_limit.png` (beam, barrel and endcap), `kf_limit_free.png` (free, with d0).

## 4. Pulls

Pull 1 sigma = s68 of (estimate - truth) / predicted sigma, all |eta|. Official sigma: final-state covariance of the Python port of the default KF (`chk_port.py` compares it with kf-improve's P0 row on 200 muons x 2 collections; its output was not saved). Ours: Gauss-Newton error matrix of the final fit at the fitted parameters.

| mode | par | fit | 2-5 | 5-10 | 10-30 | 30-65 | 65-100 | 100-135 | >=135 |
|---|---|---|---|---|---|---|---|---|---|
| beam | z0 | official | 1.20 | 1.13 | 1.09 | 1.09 | 1.09 | 1.07 | 1.07 |
| beam | z0 | ours | 1.13 | 1.10 | 1.06 | 1.02 | 1.02 | 0.99 | 1.00 |
| beam | phi | official | 4.34 | 3.70 | 2.71 | 1.93 | 1.73 | 1.65 | 1.56 |
| beam | phi | ours | 1.06 | 1.05 | 1.05 | 1.02 | 0.92 | 0.90 | 0.84 |
| beam | pT | official | 4.98 | 4.25 | 2.92 | 2.00 | 1.73 | 1.65 | 1.60 |
| beam | pT | ours | 1.42 | 1.26 | 1.15 | 1.06 | 0.96 | 0.91 | 0.84 |
| beam | eta | official | 1.55 | 1.26 | 1.11 | 1.08 | 1.07 | 1.06 | 1.07 |
| beam | eta | ours | 1.11 | 1.13 | 1.06 | 1.02 | 1.01 | 1.00 | 1.00 |
| free | d0 | official | 1.58 | 1.64 | 1.57 | 1.56 | 1.54 | 1.53 | 1.51 |
| free | d0 | ours | 1.18 | 1.16 | 1.03 | 0.92 | 0.90 | 0.86 | 0.80 |

- Official KF underestimates its errors 4.3x (phi) and 5.0x (pT) at 2-5 GeV (no process noise), 2.7x and 2.9x at 10-30 GeV; free phi and pT 2.2x at 2-5 GeV. Also at high pT (phi 1.56, pT 1.60, free d0 1.51), cause not isolated.
- Ours: pull widths 0.90-1.42 below 100 GeV (pT 1.42 and 1.26 at 2-10 GeV, the rest 0.90-1.18); 0.80-0.91 at >= 100 GeV (phi, pT 0.84 and free d0 0.80 at >= 135, barrel 0.71): errors overestimated there, plausibly because the weights use pitch/sqrt12, above the measured error (not isolated).
- Pull tail index, ours: 1.98-2.33 (phi, pT, d0), 1.82-2.10 (z0, eta); official z0 1.78-1.93. A few extreme endcap z0 outliers at 2-5 GeV.

## 5. Where the gap is

Cells above 1.05 (ours / L4m): 87 of 112 (beam), 122 of 140 (free); most are 1.05-1.15. Six cells sit below the limit at the 84.13th bootstrap percentile (down to 0.84; phi and pT at >= 135 GeV, and free d0 endcap >= 135 GeV at 0.93), possibly where the error model overestimates the true noise.

| suspect | test | result |
|---|---|---|
| estimator (LM, linearisation) | synthetic muons drawn from the L4 model on real stub geometry, 2000 per pT bin, final G fit, no LUT | d0 0.97-1.01, phi 0.98-1.03, pT 0.97-1.03, eta 0.99-1.03, z0 1.03-1.07 below 100 GeV (0.98 at >= 135) |
| stub weights | assumed errors in the estimator while the noise is measured (also with measured scattering) | <= 1.7 % in every cell (beam endcap z0 2-5 GeV); free <= 1.5 % |
| scattering | L4sl (per-layer measured scattering) | pT gap 2-5 GeV 1.38 -> 1.29, 5-10 GeV 1.27 -> 1.19, 10-30 GeV 1.19 -> 1.12; other changes up to 4.5 % (beam pT 30-65) and 7.7 % (free pT 2-5) |
| residual bias | smooth polynomial bias model instead of the LUT | median about 1 %; beam all-eta <= 1.6 %; free all-eta up to 7.2 % (pT 2-5); single regions up to 12 % |
| non-Gaussian tails | pull tail index (section 4) | tail index about 2; not tested further |
| bias with the LUT | median error / limit | below 0.07 in 90 % of cells; worst 0.21 (beam), 0.23 (free), barrel pT 2-5 GeV |
| bias without the LUT | median error / limit | up to 2.3-2.5 in endcap pT 2-5 GeV |

- pT at 2-30 GeV: per-layer measured scattering explains 24-37 % of the gap by bin; after it the ratio is still 1.29 (beam) and 1.28 (free) at 2-5 GeV. Candidate causes not tested: energy loss, field map, thick-scatterer model.
- z0 (1.07-1.15) and eta (1.09-1.16), flat in pT: estimator 0-6 % in z0; the remaining 5-10 % is not explained by the tests above (the along-strip measurement is a candidate, untested). Since the box-shaped along-strip error is non-regular, a likelihood or feasible-set estimator might beat the Gaussian bound (untested).
- phi below 65 GeV: 1.05-1.08, within the limit's uncertainty. Free d0: 1.19 -> 1.09, barrel worst (1.24-1.28 at 2-10 GeV), 1.00 at >= 135 GeV. Endcap z0 2-5 GeV 1.23 vs 1.09 barrel: not isolated.

## 6. What new information would buy (Fisher, no new fit)

| information | gain at >= 100 GeV | gain at 2-10 GeV |
|---|---|---|
| second stub of overlapping modules (upper bound) | beam all-eta: z0 -10 %, eta -12 % (endcap -14 to -17 %, free up to -19 %); phi -5 to -6 %, pT -6.5 to -7 % (endcap -9 to -11 %); barrel z0, eta -4 to -5 %, phi, pT -1.5 to -2 % | phi, pT -1 to -2 % at 2-5 GeV |
| cluster-width parity, both sensors | z0, eta up to -3.5 % in the endcap; barrel < 1 % | 0.1-0.9 % (z0 endcap 5-10 GeV 0.9 %) |
| per-module X0 (scenario only) | < 0.3 % above 65 GeV | pT -8.4 % at 2-5 GeV; others < 2.5 % |

- Second stub: 62 % of muons have at least one candidate (1.1 extra stubs per muon on average over all muons); upper bound (assumes the stub is formed and used with the true bend group).
- Parity from the offline class table, not this dump. Per-module X0: the dump has none; the scenario's lognormal spread (0.6 on x/X0) is an assumption, so the gain depends on it.
- Reading (interpretation, beyond the tables): above 30 GeV the fit is close to the limit without new information; further gains need extra stubs at track-finding level or an explanation of the low-pT noise.

## 7. Not checked

- The limit is a Gaussian-variance Fisher bound; the box-shaped along-strip error, discrete cluster centre and bend code are non-regular, so a likelihood estimator could beat it in z0 and eta.
- Energy loss, field map (3.8 vs 3.8112 T), thick-scatterer model, real per-module material not modelled; per-layer scattering ratios may include a 1/pT helix mismatch.
- No pileup (fakes, stub selection untested); beam mode uses the prompt collection with the beam line.
- Parity from the offline class table; second-stub bound from truth-associated offline hits and the true bend; firmware KF information set assumed L0p.
- Official output quantisation not removed (about 0.17 mm in quadrature on official z0, about 0.5 % of its 1 sigma).
- Measured errors: M and R differ by up to 6 um for 2S; bend quantisation term kept as assumed; no uncertainties on along-strip errors, second-stub hits or per-layer scattering ratios.
- The improved KF uses the same model as ours, so its efficiency against the limit equals ours by construction.

## Commands

Cluster (`bash run.sh <script> <args>`, at most 20 processes; load was 55-100): `validate.py`, `validate_summary.py`, `limit.py A,B`, `pulls.py A,B`, `report_limit.py 300`, `make_tables.py`, `make_report.py`, `synth.py 2000`, `synth.py 2000 meas`. kf-holistic, kf-improve, kf-compare, kf-firmware and gun17 outputs were only read.

Files: `lib.py`, `validate.py`, `validate_summary.py`, `limit.py`, `pulls.py`, `report_limit.py`, `make_tables.py`, `make_report.py`, `synth.py`, `chk_port.py`, `results.json`, `tables.md`, `report_tables.md`, `validate.md`, `validate.json`, `meas.json`, `synth.json`, `synth_meas.json`, `kf_limit.png`, `kf_limit_free.png`, `STATUS.md`. Large `lim_{A,B}.npz`, `pull_{A,B}.npz`, `val_hits.npz` stay on the cluster.

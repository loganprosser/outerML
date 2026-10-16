# d0 resolution from the algebraic circle fit

Transcription of the notebook definition, with the exact conventions used in
`plot_d0_resolution_vs_eta.py` / `plot_outer_only_d0_resolution_vs_eta.py`.

## Setup

For each track `i` in a bin, the signed residual (in µm; predictions and truth
share the ntuple's signed-cm convention, converted by ×10⁴):

$$r_i \;=\; d_0^{\,\mathrm{pred},i} - d_0^{\,\mathrm{true},i}$$

Mean residual over the `N` tracks in the bin — this is the **bias**:

$$\bar r \;=\; \frac{1}{N} \sum_i r_i$$

**Resolution** is the sample variance of the residuals (Bessel-corrected,
`ddof=1` in the code), and we plot its square root:

$$\hat\sigma_{d_0}^{\,2} \;=\; \frac{1}{N-1} \sum_{i=1}^{N} \left( r_i - \bar r \right)^2
\qquad\Longrightarrow\qquad \text{plot } \hat\sigma_{d_0} \;\text{ vs } \eta$$

## What each piece means

- $\hat\sigma_{d_0}$ is the *width* of the residual distribution — the y-axis
  of every resolution plot, matching the tkLayout axis label
  σ(d₀) [µm]. tkLayout fits a Gaussian to the same residual distribution and
  takes its σ; we use the empirical sample SD on simulated tracks.
- $\bar r$ (bias) is plotted separately in the `*_bias_vs_eta.png` panels.
  Width and center are different questions: a method can be narrow but
  offset, or centered but wide.
- Binning: tracks are grouped by true pT (one curve per slice) and
  true |η| (the x-axis); N ≥ 20 per bin. The `N−1` correction matters at
  these bin sizes — the naive `1/N` estimator is biased low by a factor
  ~√((N−1)/N), e.g. ≈2% at N = 50.
- Error bars: 1,000× bootstrap resample of the tracks per bin; 16th/84th
  percentiles of the resulting $\hat\sigma_{d_0}$ values. These describe
  sampling uncertainty *on the measured width*, not the resolution itself.

## Not this

- **Not a pull.** A pull plot would be $(r_i)/\sigma_{\mathrm{pred},i}$ —
  per-track residuals divided by a per-track predicted uncertainty — and is
  dimensionless. None of the plotted methods provide calibrated per-track
  σ, so nothing here is divided by anything.
- **Not an absolute error.** No |·| is taken before centering or squaring;
  $r_i$ keeps its sign so bias and width can disagree.

## Caveat inherited from the sample

True $d_0$ on this prompt-muon sample has spread ≈ 9 µm. The constant
predictor $d_0^{\,\mathrm{pred}} = 0$ therefore achieves
$\hat\sigma_{d_0} \approx 9\,\mu\mathrm{m}$ (its residuals are
$-d_0^{\,\mathrm{true}}$ up to sign). Resolution alone does not certify
displacement recovery; compare against the dotted "Predict d0=0" control
curve in the same panel.

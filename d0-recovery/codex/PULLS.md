# What the d0 pull plots show

The old scalar called “pull” was RMSE divided by the spread of **true d0** in
a bin. That spread is not a detector measurement uncertainty; the scalar is
now labeled **relative RMSE** in the scatter and comparison plots.

The plots named `*_pull_*.png` now show one value per evaluation track:

$$
u_i = \frac{\hat d_{0,i}-d_{0,i}^{\mathrm{true}}}
           {s_{\mathrm{cal}}}, \qquad
s_{\mathrm{cal}} = \operatorname{SD}_{\mathrm{calibration\ events}}
                 (\hat d_0-d_0^{\mathrm{true}}).
$$

Calibration and plotted events are disjoint. Each method and displayed bin
gets its own calibration scale. The dashed curve is the standard normal
$N(0,1)$ reference; check the center, width, and tails against it. Values
outside the displayed $[-5,5]$ range are included in coverage metrics in
`results/empirical_pull_metrics.csv`.

These are **empirically standardized residuals**, not physical per-track pulls:
the CSV has no per-hit covariance, and these fitters do not report a per-track
$\sigma_{d_0}$. Regenerate the distributions with
`python scripts/plot_empirical_pulls.py` from `codex/`.

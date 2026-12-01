# E12: equivalence check of the ridge stress effect (pmdata)

Methodological revision: refit-bootstrap uncertainty replaces the original fixed-model interval.

The estimate is the E5 out-of-fold predicted SE gain from one level less stress, averaged over nights with stress >= 2.

### Approximate bootstrap equivalence check (TOST-style; not exact TOST p-values)

Primary uncertainty: participant-cluster **refit bootstrap 90% CI**, 10 valid resamples. Every resample re-runs leave-one-participant-out fitting; all copies of each participant are held out together.

Estimate -0.026 SE points per stress level; **90% CI -0.525 to +0.009**; equivalence bounds +-1.00.

For E12/E14 these are simulation-derived detectability bounds, not smallest scientifically or clinically meaningful effects.

Approximate bootstrap equivalence is concluded: the 90% interval lies strictly inside the bounds.

Bootstrap tail fractions: lower 0.09091, upper 0.09091. These describe the bootstrap distribution and are not null-calibrated test p-values.

Secondary diagnostic only — fixed-model bootstrap 90% CI: -0.140 to +0.008. This omits fitting uncertainty and is not used for the conclusion.

Based on 343 valid effect nights from 6 participants.

E5 estimate supplied for comparison: -0.026.

## Limitations

- Percentile bootstrap coverage and equivalence decisions are approximate with few participants.
- The bounds represent simulated design sensitivity, not a clinically established smallest effect of interest.
- The estimate describes the model, not a causal effect of stress on sleep.

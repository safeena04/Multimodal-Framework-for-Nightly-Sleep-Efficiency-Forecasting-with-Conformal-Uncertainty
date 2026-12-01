# E14: LifeSnaps replication

**Revised LifeSnaps replication; current settings and execution provenance are recorded in the run manifest; associations, not causal effects.**

Methodological revision: primary uncertainty now uses refit bootstrap; permutation nulls use calendar circular shifts.

## Verdict (H1)

**H1 not supported: ridge with the previous day's tension share is not significantly better than the personal baseline (a tie; the simpler baseline is preferred).**

## Selection (participants and nights lost at every step)

| step | participants | nights | participants_lost | nights_lost |
|---|---|---|---|---|
| all daily rows | 71 | 7410 | 0 | 0 |
| rows with a sleep record | 69 | 3551 | 2 | 3859 |
| time in bed 180-960 min and minutesAsleep > 0 | 65 | 3452 | 4 | 99 |
| + tension share on day D-1 (09:00-20:59 answers) = eligible nights | 53 | 1670 | 12 | 1782 |
| participants with >= 20 eligible nights (primary analysis set) | 31 | 1447 | 22 | 223 |
| participants with >= 10 eligible nights (sensitivity) | 44 | 1637 | 9 | 33 |

De-duplication of the hourly file: 70 extra rows over 70 duplicated (id, date, hour) keys dropped (first row kept); 69 keys were identical in every column and 0 contained a SEMA answer, so no tension value is affected.

## Primary analysis (analysis set: participants with >= 20 eligible nights)

31 participants, 1447 nights, identical rows for every model. Leave-one-participant-out.

| model | pooled MAE | mean per-participant MAE | diff vs baseline | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|
| ridge (tension share on day D-1 + baseline) | 2.252 | 2.233 | +0.016 | -0.002 to +0.036 | 0.2639 |
| random forest (same inputs) | 2.268 | 2.247 | +0.029 | +0.001 to +0.062 | 0.1694 |
| personal baseline only | 2.235 | 2.218 | - | - | - |

Primary test: ridge vs the personal baseline, two-sided paired Wilcoxon over participants on per-participant MAE (negative difference = ridge better).

### Secondary (Holm over 2)

| test | raw p | Holm p |
|---|---|---|
| random forest vs personal baseline (Wilcoxon) | 0.1694 | 0.3388 |
| ridge stress effect, within-person circular-shift test (one-sided, 199 permutations) | 0.3750 | 0.3750 |

The ridge effect (predicted SE with tension share 0 minus predicted SE with share 1) is +0.032 SE points; the permutation null has mean -0.108 (SD 0.318).

### Approximate bootstrap equivalence check (TOST-style; not exact TOST p-values)

Primary uncertainty: participant-cluster **refit bootstrap 90% CI**, 2000 valid resamples. Every resample re-runs leave-one-participant-out fitting; all copies of each participant are held out together.

Estimate +0.032 SE points, tension share 0 vs 1; **90% CI -0.326 to +0.412**; equivalence bounds +-0.80.

For E12/E14 these are simulation-derived detectability bounds, not smallest scientifically or clinically meaningful effects.

Approximate bootstrap equivalence is concluded: the 90% interval lies strictly inside the bounds.

Bootstrap tail fractions: lower 0.0009995, upper 0.0009995. These describe the bootstrap distribution and are not null-calibrated test p-values.

Secondary diagnostic only — fixed-model bootstrap 90% CI: +0.017 to +0.048. This omits fitting uncertainty and is not used for the conclusion.

## Sensitivity analyses (reported, not part of the verdict)

| analysis | participants | nights | diff vs baseline | 95% CI | Wilcoxon p | effect | 90% CI lo | 90% CI hi | equivalent |
|---|---|---|---|---|---|---|---|---|---|
| primary (reference) | 31 | 1447 | +0.016 | -0.002 to +0.036 | 0.2639 | +0.032 | -0.326 | +0.412 | True |
| analysis set >= 10 nights | 44 | 1637 | +0.012 | -0.007 to +0.032 | 0.4695 | +0.020 | -0.318 | +0.370 | True |
| Fitbit sleep_efficiency as outcome | 31 | 1447 | -0.016 | -0.050 to +0.011 | 0.5814 | -0.545 | -1.093 | -0.030 | False |
| any tense answer (max) as input | 31 | 1447 | +0.014 | -0.004 to +0.034 | 0.2474 | +0.055 | -0.212 | +0.344 | True |
| same-day answers (AUDIT, after the night) | 33 | 1489 | +0.010 | -0.013 to +0.036 | 0.8462 | +0.019 | -0.463 | +0.444 | True |

The same-day run is labelled an audit: with the evidence that row D is the night ending on D, answers on day D come after that night.

## Limitations

- Circular shifts preserve cyclic serial structure on the observed calendar grid, including gaps; their null interpretation assumes sufficient stationarity.
- Without start times, long daytime sleeps inside the 180-960 minute window cannot be detected; the 18:00-06:00 rule of PMData cannot be applied.
- Tension is a binary SEMA flag aggregated to a share of 1-3 answers per day; the effect unit is 'share 0 vs 1', not comparable with PMData's 1-5 scale.
- Many days are missing (watch wear, prompt compliance); participants are very unbalanced; the sample is small and the TOST bound comes from a power simulation that does not simulate missing days.
- Associations in these data, not causal effects.

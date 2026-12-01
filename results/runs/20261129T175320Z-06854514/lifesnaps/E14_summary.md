# E14: LifeSnaps replication

**Revised LifeSnaps replication; current settings and execution provenance are recorded in the run manifest; associations, not causal effects.**

Methodological revision: primary uncertainty now uses refit bootstrap; permutation nulls use calendar circular shifts.

## Verdict (H1)

**H1 not supported: ridge with the previous day's tension share is not significantly better than the personal baseline (a tie; the simpler baseline is preferred).**

## Selection (participants and nights lost at every step)

| step | participants | nights | participants_lost | nights_lost |
|---|---|---|---|---|
| all daily rows | 6 | 763 | 0 | 0 |
| rows with a sleep record | 6 | 418 | 0 | 345 |
| time in bed 180-960 min and minutesAsleep > 0 | 6 | 410 | 0 | 8 |
| + tension share on day D-1 (09:00-20:59 answers) = eligible nights | 6 | 284 | 0 | 126 |
| participants with >= 20 eligible nights (primary analysis set) | 6 | 284 | 0 | 0 |
| participants with >= 10 eligible nights (sensitivity) | 6 | 284 | 0 | 0 |

De-duplication of the hourly file: 0 extra rows over 0 duplicated (id, date, hour) keys dropped (first row kept); 0 keys were identical in every column and 0 contained a SEMA answer, so no tension value is affected.

## Primary analysis (analysis set: participants with >= 20 eligible nights)

6 participants, 284 nights, identical rows for every model. Leave-one-participant-out.

| model | pooled MAE | mean per-participant MAE | diff vs baseline | 95% CI | Wilcoxon p |
|---|---|---|---|---|---|
| ridge (tension share on day D-1 + baseline) | 2.398 | 2.340 | +0.041 | +0.027 to +0.090 | 0.1562 |
| random forest (same inputs) | 2.447 | 2.388 | +0.089 | +0.067 to +0.177 | 0.0625 |
| personal baseline only | 2.359 | 2.299 | - | - | - |

Primary test: ridge vs the personal baseline, two-sided paired Wilcoxon over participants on per-participant MAE (negative difference = ridge better).

### Secondary (Holm over 2)

| test | raw p | Holm p |
|---|---|---|
| random forest vs personal baseline (Wilcoxon) | 0.0625 | 0.1250 |
| ridge stress effect, within-person circular-shift test (one-sided, 3 permutations) | 1.0000 | 1.0000 |

The ridge effect (predicted SE with tension share 0 minus predicted SE with share 1) is -0.413 SE points; the permutation null has mean +0.167 (SD 0.236).

### Approximate bootstrap equivalence check (TOST-style; not exact TOST p-values)

Primary uncertainty: participant-cluster **refit bootstrap 90% CI**, 10 valid resamples. Every resample re-runs leave-one-participant-out fitting; all copies of each participant are held out together.

Estimate -0.413 SE points, tension share 0 vs 1; **90% CI -1.116 to +0.126**; equivalence bounds +-1.00.

For E12/E14 these are simulation-derived detectability bounds, not smallest scientifically or clinically meaningful effects.

Approximate bootstrap equivalence is NOT shown: the 90% interval is not strictly inside the bounds.

Bootstrap tail fractions: lower 0.1818, upper 0.09091. These describe the bootstrap distribution and are not null-calibrated test p-values.

Secondary diagnostic only — fixed-model bootstrap 90% CI: -0.642 to -0.270. This omits fitting uncertainty and is not used for the conclusion.

## Sensitivity analyses (reported, not part of the verdict)

| analysis | participants | nights | diff vs baseline | 95% CI | Wilcoxon p | effect | 90% CI lo | 90% CI hi | equivalent |
|---|---|---|---|---|---|---|---|---|---|
| primary (reference) | 6 | 284 | +0.041 | +0.027 to +0.090 | 0.1562 | -0.413 | -1.116 | +0.126 | False |
| analysis set >= 10 nights | 6 | 284 | +0.041 | +0.027 to +0.090 | 0.1562 | -0.413 | -1.116 | +0.126 | False |
| Fitbit sleep_efficiency as outcome | 6 | 284 | +0.058 | -0.013 to +0.065 | 0.4375 | -0.861 | -1.223 | -0.358 | False |
| any tense answer (max) as input | 6 | 284 | +0.059 | +0.035 to +0.115 | 0.0938 | -0.339 | -0.845 | +0.010 | True |
| same-day answers (AUDIT, after the night) | 6 | 284 | +0.068 | +0.048 to +0.095 | 0.0938 | +0.069 | -1.676 | +0.276 | False |

The same-day run is labelled an audit: with the evidence that row D is the night ending on D, answers on day D come after that night.

## Limitations

- Circular shifts preserve cyclic serial structure on the observed calendar grid, including gaps; their null interpretation assumes sufficient stationarity.
- Without start times, long daytime sleeps inside the 180-960 minute window cannot be detected; the 18:00-06:00 rule of PMData cannot be applied.
- Tension is a binary SEMA flag aggregated to a share of 1-3 answers per day; the effect unit is 'share 0 vs 1', not comparable with PMData's 1-5 scale.
- Many days are missing (watch wear, prompt compliance); participants are very unbalanced; the sample is small and the TOST bound comes from a power simulation that does not simulate missing days.
- Associations in these data, not causal effects.

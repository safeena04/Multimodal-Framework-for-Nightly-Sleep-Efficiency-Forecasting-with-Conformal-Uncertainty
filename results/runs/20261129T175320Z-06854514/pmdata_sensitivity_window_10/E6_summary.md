# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 6 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, last_night, ridge, mixed_effects, random_forest, hgb_monotone, mlp, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.059 | 2.706 | 0.175 | -0.118 | 0.723 | 0.908 | 9.470 | 0.000 | 0.000 | 0.412 | 3.167 |
| last_night | 2.802 | 3.676 | -0.522 | -1.065 | 0.650 | 0.905 | 12.675 | 0.000 | 0.000 | 0.422 | 7.333 |
| ridge | 2.158 | 2.807 | 0.113 | -0.220 | 0.718 | 0.920 | 9.977 | 0.399 | -0.014 | 1.952 | 4.000 |
| mixed_effects | 3.449 | 4.125 | -0.917 | -1.620 | 0.253 | 0.908 | 14.044 | 0.514 | -0.068 | 10.628 | 6.667 |
| mixed_effects_anchored (post-hoc) | 2.077 | 2.743 | 0.153 | -0.151 | 0.718 | 0.902 | 9.694 | 0.523 | -0.075 | 11.405 |  |
| random_forest | 2.075 | 2.715 | 0.170 | -0.127 | 0.738 | 0.899 | 9.192 | 0.876 | -0.117 | 52.600 | 3.333 |
| hgb_monotone | 2.161 | 2.823 | 0.103 | -0.223 | 0.679 | 0.905 | 9.717 | 0.000 | 0.389 | 15.551 | 4.000 |
| mlp | 2.103 | 2.735 | 0.157 | -0.164 | 0.709 | 0.902 | 9.433 | 0.497 | 0.151 | 5.064 | 4.333 |
| ensemble | 2.112 | 2.766 | 0.138 | -0.179 | 0.732 | 0.908 | 9.338 | 0.716 | -0.017 | 410.392 | 3.167 |

Friedman test across the 8 pre-specified models over 6 participants: chi2 = 18.17, p = 0.0112. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.770 | 0.0312 | 0.2188 | 0.598 | 0.959 |
| ridge | 0.069 | 0.8438 | 1.0000 | -0.070 | 0.233 |
| mixed_effects | 1.152 | 0.0938 | 0.5625 | 0.334 | 2.051 |
| random_forest | -0.004 | 0.6875 | 1.0000 | -0.068 | 0.042 |
| hgb_monotone | 0.081 | 0.4375 | 1.0000 | -0.029 | 0.226 |
| mlp | 0.057 | 0.0938 | 0.5625 | 0.010 | 0.115 |
| ensemble | 0.029 | 0.8438 | 1.0000 | -0.066 | 0.150 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.770 | 0.0312 | 0.2188 |
| ridge | 0.069 | 0.8438 | 1.0000 |
| mixed_effects | 1.152 | 0.0938 | 0.5625 |
| random_forest | -0.004 | 0.6875 | 1.0000 |
| hgb_monotone | 0.081 | 0.4375 | 1.0000 |
| mlp | 0.057 | 0.0938 | 0.5625 |
| ensemble | 0.029 | 0.8438 | 1.0000 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 6 folds: mean -1.66 (range -2.09 to -1.33); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | 0.015 | 0.3125 | 0.3125 | -0.007 | 0.039 |
| mixed_effects | mixed_effects_anchored | -1.138 | 0.0938 | 0.1875 | -2.007 | -0.330 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 6 folds (slope = 6); random-slope SD on stress_dev averaged 0.378 SE points per stress level (range 0.261 to 0.585); intercept-slope correlation averaged 0.45.  
`mixed_effects_anchored`: structure used in 6 folds (slope = 6); random-slope SD on stress_dev averaged 0.016 SE points per stress level (range 0.000 to 0.094); intercept-slope correlation averaged 0.16.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Nested ensemble calibration.** The entire stack, including NNLS weights, is refitted inside each participant calibration fold. Calibration participants never enter weight fitting or synthetic calibration. Empirical 90% coverage: 0.908 (target 0.90). Dependent nights do not have an exact coverage guarantee.
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p <= 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).

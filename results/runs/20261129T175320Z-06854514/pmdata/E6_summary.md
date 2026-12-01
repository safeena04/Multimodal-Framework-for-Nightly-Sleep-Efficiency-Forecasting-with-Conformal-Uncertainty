# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 6 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, last_night, ridge, mixed_effects, random_forest, hgb_monotone, mlp, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.054 | 2.705 | 0.178 | -0.118 | 0.723 | 0.908 | 9.473 | 0.000 | 0.000 | 0.118 | 2.667 |
| last_night | 2.808 | 3.681 | -0.523 | -1.069 | 0.650 | 0.905 | 12.675 | 0.000 | 0.000 | 0.132 | 7.333 |
| ridge | 2.160 | 2.807 | 0.114 | -0.222 | 0.716 | 0.919 | 9.917 | 0.369 | -0.026 | 0.563 | 4.000 |
| mixed_effects | 3.620 | 4.305 | -1.083 | -1.863 | 0.256 | 0.896 | 14.190 | 0.553 | -0.055 | 2.668 | 6.667 |
| mixed_effects_anchored (post-hoc) | 2.079 | 2.745 | 0.153 | -0.155 | 0.716 | 0.902 | 9.639 | 0.545 | -0.091 | 2.686 |  |
| random_forest | 2.075 | 2.720 | 0.169 | -0.134 | 0.731 | 0.896 | 9.182 | 0.905 | -0.126 | 17.662 | 3.167 |
| hgb_monotone | 2.227 | 2.856 | 0.083 | -0.259 | 0.630 | 0.893 | 9.723 | 0.000 | 0.377 | 4.184 | 5.833 |
| mlp | 2.099 | 2.731 | 0.162 | -0.139 | 0.706 | 0.902 | 9.430 | 0.476 | 0.193 | 1.645 | 3.500 |
| ensemble | 2.111 | 2.760 | 0.144 | -0.169 | 0.722 | 0.899 | 9.240 | 0.738 | 0.014 | 136.649 | 2.833 |

Friedman test across the 8 pre-specified models over 6 participants: chi2 = 23.67, p = 0.0013. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.777 | 0.0312 | 0.2188 | 0.612 | 0.959 |
| ridge | 0.075 | 0.8438 | 1.0000 | -0.066 | 0.246 |
| mixed_effects | 1.308 | 0.0938 | 0.4688 | 0.398 | 2.277 |
| random_forest | 0.002 | 0.4375 | 1.0000 | -0.057 | 0.048 |
| hgb_monotone | 0.155 | 0.0312 | 0.2188 | 0.041 | 0.284 |
| mlp | 0.024 | 0.6875 | 1.0000 | -0.043 | 0.097 |
| ensemble | 0.034 | 0.6875 | 1.0000 | -0.053 | 0.114 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.777 | 0.0312 | 0.2188 |
| ridge | 0.075 | 0.8438 | 1.0000 |
| mixed_effects | 1.308 | 0.0938 | 0.4688 |
| random_forest | 0.002 | 0.4375 | 1.0000 |
| hgb_monotone | 0.155 | 0.0312 | 0.2188 |
| mlp | 0.024 | 0.6875 | 1.0000 |
| ensemble | 0.034 | 0.6875 | 1.0000 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 6 folds: mean -1.72 (range -2.09 to -1.39); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | 0.020 | 0.4375 | 0.4375 | -0.008 | 0.049 |
| mixed_effects | mixed_effects_anchored | -1.289 | 0.0938 | 0.1875 | -2.236 | -0.403 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 6 folds (slope = 6); random-slope SD on stress_dev averaged 0.316 SE points per stress level (range 0.206 to 0.496); intercept-slope correlation averaged 0.62.  
`mixed_effects_anchored`: structure used in 6 folds (slope = 6); random-slope SD on stress_dev averaged 0.029 SE points per stress level (range 0.000 to 0.176); intercept-slope correlation averaged 0.18.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Nested ensemble calibration.** The entire stack, including NNLS weights, is refitted inside each participant calibration fold. Calibration participants never enter weight fitting or synthetic calibration. Empirical 90% coverage: 0.899 (target 0.90). Dependent nights do not have an exact coverage guarantee.
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p <= 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).

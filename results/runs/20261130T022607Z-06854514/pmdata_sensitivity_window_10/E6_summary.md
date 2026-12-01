# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 16 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, ridge, mixed_effects, random_forest, hgb_monotone, mlp, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.135 | 2.805 | 0.289 | -0.042 | 0.791 | 0.897 | 8.814 | 0.000 | 0.000 | 0.354 | 3.469 |
| last_night | 2.830 | 3.714 | -0.246 | -0.836 | 0.716 | 0.899 | 12.003 | 0.000 | 0.000 | 0.277 | 7.844 |
| ridge | 2.139 | 2.815 | 0.284 | -0.053 | 0.789 | 0.900 | 8.969 | 0.470 | 0.072 | 1.064 | 3.688 |
| mixed_effects | 2.158 | 2.825 | 0.279 | -0.058 | 0.785 | 0.919 | 9.660 | 0.510 | 0.059 | 13.840 | 3.750 |
| mixed_effects_anchored (post-hoc) | 2.134 | 2.818 | 0.283 | -0.053 | 0.791 | 0.903 | 8.900 | 0.491 | 0.058 | 9.877 |  |
| random_forest | 2.155 | 2.822 | 0.281 | -0.062 | 0.791 | 0.902 | 9.018 | 0.925 | 0.074 | 22.500 | 3.875 |
| hgb_monotone | 2.205 | 2.898 | 0.241 | -0.104 | 0.758 | 0.899 | 9.323 | 0.000 | 0.530 | 11.042 | 5.625 |
| mlp | 2.147 | 2.821 | 0.281 | -0.059 | 0.788 | 0.901 | 8.958 | 0.771 | 0.031 | 5.894 | 4.250 |
| ensemble | 2.139 | 2.812 | 0.286 | -0.049 | 0.787 | 0.906 | 8.949 | 0.402 | 0.161 | 174.903 | 3.500 |

Friedman test across the 8 pre-specified models over 16 participants: chi2 = 43.19, p = 0.0000. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.646 | 0.0007 | 0.0046 | 0.517 | 0.758 |
| ridge | -0.001 | 0.9799 | 1.0000 | -0.015 | 0.011 |
| mixed_effects | 0.008 | 0.5619 | 1.0000 | -0.018 | 0.039 |
| random_forest | 0.004 | 0.4954 | 1.0000 | -0.041 | 0.041 |
| hgb_monotone | 0.080 | 0.0214 | 0.1284 | 0.031 | 0.133 |
| mlp | 0.008 | 0.5619 | 1.0000 | -0.007 | 0.024 |
| ensemble | 0.004 | 0.6322 | 1.0000 | -0.012 | 0.018 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.646 | 0.0007 | 0.0046 |
| ridge | -0.001 | 0.9799 | 1.0000 |
| mixed_effects | 0.008 | 0.5619 | 1.0000 |
| random_forest | 0.004 | 0.4954 | 1.0000 |
| hgb_monotone | 0.080 | 0.0214 | 0.1284 |
| mlp | 0.008 | 0.5619 | 1.0000 |
| ensemble | 0.004 | 0.6322 | 1.0000 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 16 folds: mean -0.16 (range -0.94 to -0.09); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | -0.010 | 0.7820 | 0.7820 | -0.031 | 0.005 |
| mixed_effects | mixed_effects_anchored | -0.018 | 0.1046 | 0.2092 | -0.043 | -0.001 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.248 SE points per stress level (range 0.012 to 0.611); intercept-slope correlation averaged -0.82.  
`mixed_effects_anchored`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.217 SE points per stress level (range 0.066 to 0.959); intercept-slope correlation averaged -0.83.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Nested ensemble calibration.** The entire stack, including NNLS weights, is refitted inside each participant calibration fold. Calibration participants never enter weight fitting or synthetic calibration. Empirical 90% coverage: 0.906 (target 0.90). Dependent nights do not have an exact coverage guarantee.
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p <= 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).

# E6: five-model comparison (pmdata)

Leave-one-participant-out evaluation on identical folds for every model; 16 held-out participants (1 dataset run(s), seeds [0]). Feature set `stress_baseline`, expanding personal baseline, no sample weights.

## Verdict

No model is significantly better than personal_baseline; the simplest of the tied models is personal_baseline.

Tied set (not significantly worse than personal_baseline): personal_baseline, ridge, mixed_effects, random_forest, hgb_monotone, mlp, ensemble. Simplicity order used to break ties: personal_baseline < last_night < ridge < mixed_effects < hgb_monotone < random_forest < mlp < ensemble.

The verdict, the Friedman test and the Holm families use the 8 pre-specified models only. Post-hoc model(s) (mixed_effects_anchored) are reported separately below.

## Results (mean over seeds)

| model | MAE | RMSE | R2 | within-person R2 | AUROC SE<85 | cov90 | width | mono. viol. | est. gain (-1 stress) | runtime s | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| personal_baseline | 2.144 | 2.817 | 0.295 | -0.046 | 0.797 | 0.897 | 8.809 | 0.000 | 0.000 | 0.403 | 3.656 |
| last_night | 2.845 | 3.727 | -0.234 | -0.813 | 0.719 | 0.901 | 12.050 | 0.000 | 0.000 | 0.284 | 7.844 |
| ridge | 2.150 | 2.829 | 0.289 | -0.060 | 0.794 | 0.902 | 8.981 | 0.644 | -0.026 | 1.017 | 3.438 |
| mixed_effects | 2.192 | 2.876 | 0.265 | -0.081 | 0.783 | 0.925 | 9.933 | 0.698 | -0.048 | 13.543 | 3.938 |
| mixed_effects_anchored (post-hoc) | 2.145 | 2.832 | 0.288 | -0.062 | 0.795 | 0.903 | 8.922 | 0.792 | -0.044 | 10.579 |  |
| random_forest | 2.167 | 2.833 | 0.287 | -0.069 | 0.798 | 0.903 | 9.012 | 0.919 | 0.035 | 25.156 | 4.250 |
| hgb_monotone | 2.219 | 2.908 | 0.249 | -0.125 | 0.770 | 0.903 | 9.228 | 0.000 | 0.515 | 12.337 | 5.062 |
| mlp | 2.166 | 2.835 | 0.286 | -0.065 | 0.793 | 0.901 | 8.971 | 0.521 | 0.171 | 8.523 | 4.188 |
| ensemble | 2.152 | 2.824 | 0.292 | -0.056 | 0.793 | 0.906 | 8.926 | 0.594 | 0.100 | 314.355 | 3.625 |

Friedman test across the 8 pre-specified models over 16 participants: chi2 = 38.91, p = 0.0000. Mean rank 1 = lowest per-participant MAE (not defined for post-hoc models).

## Each model vs the personal baseline

Difference = model MAE minus personal-baseline MAE per participant (negative = better than the baseline). Wilcoxon signed-rank, Holm-adjusted across these comparisons; 95% bootstrap CI (2,000 resamples of participants).

| model | MAE diff | Wilcoxon p | Holm p | CI lo | CI hi |
|---|---|---|---|---|---|
| last_night | 0.637 | 0.0007 | 0.0046 | 0.502 | 0.758 |
| ridge | 0.000 | 0.9399 | 1.0000 | -0.014 | 0.012 |
| mixed_effects | 0.034 | 0.4954 | 1.0000 | -0.013 | 0.095 |
| random_forest | 0.006 | 0.4037 | 1.0000 | -0.043 | 0.044 |
| hgb_monotone | 0.115 | 0.0443 | 0.2659 | 0.039 | 0.214 |
| mlp | 0.013 | 0.3225 | 1.0000 | -0.006 | 0.033 |
| ensemble | 0.009 | 0.3755 | 1.0000 | -0.009 | 0.026 |

## Each model vs the lowest-MAE model (personal_baseline)

Holm-adjusted across these comparisons. This family decides the verdict above.

| model | MAE diff | Wilcoxon p | Holm p |
|---|---|---|---|
| last_night | 0.637 | 0.0007 | 0.0046 |
| ridge | 0.000 | 0.9399 | 1.0000 |
| mixed_effects | 0.034 | 0.4954 | 1.0000 |
| random_forest | 0.006 | 0.4037 | 1.0000 |
| hgb_monotone | 0.115 | 0.0443 | 0.2659 |
| mlp | 0.013 | 0.3225 | 1.0000 |
| ensemble | 0.009 | 0.3755 | 1.0000 |

## mixed_effects: why a new person can get a poor prediction (pre-specified model, reported as specified)

`mixed_effects` was specified with the personal baseline as a fixed effect and a random intercept per participant. A held-out person has no random intercept, so their prediction uses the fixed effects only. Because the random intercept already explains how high or low each person sleeps overall, the baseline's fixed-effect coefficient is estimated mostly from how a person's own running baseline wobbles around their average (regression to the mean) and not from differences between people. On the anchored target (SE minus baseline) that pushes the coefficient toward -1, and a coefficient of -1 means the prediction ignores the baseline: a new person then gets roughly the population-average SE. This is a property of the specification, not a coding error, and the model is reported as specified.
Estimated fixed-effect coefficient on the personal baseline across the 16 folds: mean -0.22 (range -0.94 to -0.08); 0 would mean the baseline is used fully (as the personal-baseline model does), -1 means it is ignored.

## Post-hoc variant: mixed_effects_anchored (exploratory)

Added after the pre-specified `mixed_effects` had been run on PMData, so it is post-hoc and is not part of the pre-specified comparison, the verdict or the ensemble. It is motivated by the structural problem described above, not by its score: it keeps the same anchored target (SE minus the personal baseline) and the same random intercept + random slope on `stress_dev`, but leaves `se_baseline` out of the fixed effects, so the random intercept cannot turn the baseline coefficient into a regression-to-the-mean estimate. A held-out person is predicted as their own baseline plus the fixed effects. Before it was run on PMData it was checked on synthetic data, where it recovers the true average stress effect (and reports about zero on the null control).

| vs | model | MAE diff | Wilcoxon p | Holm p (2 comparisons) | CI lo | CI hi |
|---|---|---|---|---|---|---|
| personal_baseline | mixed_effects_anchored | -0.007 | 0.9399 | 0.9399 | -0.028 | 0.009 |
| mixed_effects | mixed_effects_anchored | -0.041 | 0.3484 | 0.6968 | -0.099 | 0.001 |

Difference = post-hoc model MAE minus the reference's MAE per participant (negative = better). Exploratory: even a significant result here would be a hypothesis for new data.

## Mixed-effects random slopes

`mixed_effects`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.247 SE points per stress level (range 0.065 to 0.874); intercept-slope correlation averaged -0.64.  
`mixed_effects_anchored`: structure used in 16 folds (slope = 16); random-slope SD on stress_dev averaged 0.311 SE points per stress level (range 0.000 to 0.955); intercept-slope correlation averaged -0.69.  
Per-fold values: `E6_mixed_effects_slopes.csv`.

## Limitations and notes

- **Nested ensemble calibration.** The entire stack, including NNLS weights, is refitted inside each participant calibration fold. Calibration participants never enter weight fitting or synthetic calibration. Empirical 90% coverage: 0.906 (target 0.90). Dependent nights do not have an exact coverage guarantee.
- The ensemble is a convex combination of the five models, so the monotone guarantee does not hold for it; its violation rate is reported in the table.
- The estimated stress gain and what-if curves describe what each model predicts, not a causal effect of stress on sleep.
- Holm correction is applied within each comparison family (vs personal baseline; vs the lowest-MAE model). The lowest-MAE model is chosen by the table's pooled MAE, then compared by per-participant MAE.
- 'Better' requires lower mean MAE and Holm-adjusted p <= 0.05; otherwise it is called a tie and the simpler model is preferred (the simplicity order is a judgement call, listed above).

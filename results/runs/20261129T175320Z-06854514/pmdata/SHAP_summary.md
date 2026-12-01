# SHAP explanation (PMData)

**Descriptive explanation: Describes the model, not causation.** SHAP shows how the fitted model uses its inputs on the rows it was fitted on; it does not say what would happen if someone's stress changed, and a large value does not mean the feature affects sleep.

- Models: random forest (lowest MAE of the five learners in E6, though not significantly better than the personal baseline there) with `TreeExplainer`, and ridge with `LinearExplainer`. Both fitted on all 6 PMData participants (347 labelled nights), E6 settings, and explained on the same rows (in-sample, descriptive).
- The models predict the anchored target (SE minus the personal baseline), so SHAP values are in SE points relative to the baseline. Missing-value indicators the pipeline adds appear as `missing: ...` rows.
- Figures: `results/figures/shap_beeswarm_*.png|pdf` (beeswarm) and `shap_bar_*.png|pdf` (mean |SHAP|); values in `results/figures/shap_mean_abs.csv`; block comparison in `results/pmdata/SHAP_block_comparison.csv`.

## Top features by mean |SHAP|

Random forest:

| rank | feature | mean |SHAP| | share |
|---|---|---|---|
| 1 | Personal SE baseline | 0.275 | 0.44 |
| 2 | Stress z-score (own history) | 0.166 | 0.26 |
| 3 | Stress vs own past average | 0.100 | 0.16 |
| 4 | Stress change vs yesterday | 0.037 | 0.06 |
| 5 | Stress, 3-day mean | 0.016 | 0.02 |

Ridge:

| rank | feature | mean |SHAP| | share |
|---|---|---|---|
| 1 | Personal SE baseline | 0.357 | 0.31 |
| 2 | Stress vs own past average | 0.297 | 0.26 |
| 3 | Stress today | 0.188 | 0.16 |
| 4 | Stress yesterday | 0.136 | 0.12 |
| 5 | Stress, 3-day mean | 0.078 | 0.07 |

## Comparison with the existing block permutation importance

| model | block | SHAP, learned part | SHAP, incl. baseline anchor | permutation MAE increase | rank SHAP (baseline incl. anchor) | rank permutation |
|---|---|---|---|---|---|---|
| Random forest | personal SE baseline | 0.275 | 1.241 | 0.581 | 1 | 1 |
| Random forest | today's stress features | 0.258 | - | 0.104 | 2 | 2 |
| Random forest | yesterday's stress | 0.014 | - | 0.003 | 3 | 3 |
| Ridge | personal SE baseline | 0.357 | 1.089 | 0.480 | 1 | 1 |
| Ridge | today's stress features | 0.201 | - | 0.028 | 2 | 2 |
| Ridge | yesterday's stress | 0.142 | - | 0.022 | 3 | 3 |

Permutation importance is the existing in-sample block importance (`app.pipeline.IMPORTANCE_BLOCKS`, 10 repeats): MAE increase when a block is shuffled. SHAP columns are the block's mean |summed SHAP|; the 'incl. baseline anchor' column adds the anchor's deviation from its mean, which is what the permutation importance of the baseline block implicitly shuffles.

At block level the two methods rank the inputs identically for both models (random forest: personal SE baseline > today's stress features > yesterday's stress; ridge: personal SE baseline > today's stress features > yesterday's stress). Within the stress features the models disagree on which single feature matters most (Random forest: stress z-score (own history); Ridge: stress vs own past average); the stress features overlap heavily (for example the z-score is the deviation from one's own average divided by a person-specific SD), so the credit is split differently by each model, feature-level ranks are unstable and the block-level comparison is the more trustworthy one.

# Stress2Sleep: current results

**SMOKE RUN: reduced simulation counts; not publication results.**

Run `20261129T175320Z-06854514`; source commit `0685451472c265490783fc889847477c5ebe1fed` plus the exact source snapshot and hashes in [run_manifest.json](run_manifest.json). The working tree contains methodological fixes; the commit hash alone does not identify this run.

This run incorporates strict pre-bedtime PMData filtering, complete sleep history, unified target/timing selection, nested participant calibration, calendar circular-shift nulls, and primary participant-cluster refit-bootstrap intervals.

Monte Carlo permutations: 3; refit bootstrap draws: 10; PMData power studies per effect: 2; LifeSnaps power studies per effect: 2. Decision threshold: p <= 0.05. Permutation p-values are Monte Carlo estimates; bootstrap tail fractions are not exact test p-values.

These are revised observational analyses. Model-based stress/tension contrasts are not causal effects. A non-significant comparison does not establish equality. Run timestamps document execution, not independent proof of historical preregistration.

## PMData

6 participants; 347 labelled prediction rows; 480 calendar rows; 405 retained sleep-history measurements. 343 nights are eligible for the stress-minus-one contrast. OOF MAEs reproduce the comparison table.

### E1 benchmark

| model | mae_mean | r2_mean | coverage90_mean | est_gain_minus1_mean |
|---|---|---|---|---|
| Population mean | 2.5704 | -0.1317 | 0.8963 | 0 |
| Personal baseline (past nights) | 2.0544 | 0.1776 | 0.9078 | 0 |
| Last night's SE | 2.8079 | -0.523 | 0.9049 | 0 |
| Ridge, stress + baseline | 2.16 | 0.1144 | 0.9193 | -0.0257 |
| Boosting, unconstrained | 2.3735 | -0.016 | 0.8905 | -0.5793 |
| Boosting, monotone, stress only | 2.605 | -0.1961 | 0.8905 | 0.8365 |
| Boosting, monotone, absolute target | 2.3568 | -0.0148 | 0.8934 | 0.4323 |
| Boosting, monotone (main) | 2.2271 | 0.083 | 0.8934 | 0.3769 |
| Boosting, monotone, full context | 2.3305 | 0.0002 | 0.9049 | 0.3375 |

Source: [pmdata/E1_benchmark.csv](pmdata/E1_benchmark.csv).

### E4 augmentation

| variant | model | mae_mean | r2_mean | est_gain_minus1_mean |
|---|---|---|---|---|
| Real only | Ridge | 2.16 | 0.1144 | -0.0257 |
| Real only | Boosting, monotone | 2.2271 | 0.083 | 0.3769 |
| Real + synthetic (1:1) | Ridge | 2.1374 | 0.126 | -0.0341 |
| Real + synthetic (1:1) | Boosting, monotone | 2.2588 | 0.0528 | 0.4707 |
| Real + synthetic (1:3) | Ridge | 2.0732 | 0.1681 | 0.084 |
| Real + synthetic (1:3) | Boosting, monotone | 2.4055 | -0.0625 | 0.3309 |
| Synthetic only, 3x (TSTR) | Ridge | 2.0639 | 0.171 | 0.1224 |
| Synthetic only, 3x (TSTR) | Boosting, monotone | 2.2495 | 0.0619 | 0.4292 |

Source: [pmdata/E4_augmentation.csv](pmdata/E4_augmentation.csv).

### E5 circular-shift stress contrast

| model | observed_gain | null_mean_gain | excess_gain | p_value | n_perm | permutation_method |
|---|---|---|---|---|---|---|
| Ridge | -0.0257 | 0.2949 | -0.3206 | 0.75 | 3 | within_participant_calendar_circular_shift |
| Boosting, monotone | 0.3769 | 0.7677 | -0.3908 | 1 | 3 | within_participant_calendar_circular_shift |

Source: [pmdata/E5_permutation_test.csv](pmdata/E5_permutation_test.csv).

### E6 model comparison

Pooled MAE weights nights equally. Mean participant MAE and paired tests weight participants equally; they can rank models differently.

| model | mae_mean | mean_participant_mae | r2_mean | coverage90_mean | post_hoc |
|---|---|---|---|---|---|
| personal_baseline | 2.0544 | 2.0961 | 0.1776 | 0.9078 | False |
| last_night | 2.8079 | 2.8736 | -0.523 | 0.9049 | False |
| ridge | 2.16 | 2.171 | 0.1144 | 0.9193 | False |
| mixed_effects | 3.6204 | 3.4044 | -1.0831 | 0.8963 | False |
| mixed_effects_anchored | 2.0785 | 2.1156 | 0.1529 | 0.902 | True |
| random_forest | 2.0753 | 2.098 | 0.1686 | 0.8963 | False |
| hgb_monotone | 2.2271 | 2.2507 | 0.083 | 0.8934 | False |
| mlp | 2.0985 | 2.1201 | 0.1618 | 0.902 | False |
| ensemble | 2.111 | 2.1296 | 0.1435 | 0.8991 | False |

Source: [pmdata/E6_model_comparison.csv](pmdata/E6_model_comparison.csv).

| model | mean_mae_diff | ci_lo | ci_hi | wilcoxon_p | p_holm |
|---|---|---|---|---|---|
| last_night | 0.7775 | 0.6119 | 0.9593 | 0.0312 | 0.2188 |
| ridge | 0.0749 | -0.0663 | 0.2458 | 0.8438 | 1 |
| mixed_effects | 1.3083 | 0.398 | 2.2767 | 0.0938 | 0.4688 |
| random_forest | 0.002 | -0.0572 | 0.048 | 0.4375 | 1 |
| hgb_monotone | 0.1547 | 0.0411 | 0.2845 | 0.0312 | 0.2188 |
| mlp | 0.024 | -0.0432 | 0.0975 | 0.6875 | 1 |
| ensemble | 0.0335 | -0.0532 | 0.1143 | 0.6875 | 1 |

Negative paired MAE difference favours the model. These paired OOF comparisons remain approximate with overlapping CV training sets. The anchored mixed-effects variant remains exploratory. Full comparisons: [E6_summary.md](pmdata/E6_summary.md).

### E7 weighting

| model | config | tier | mae | mean_participant_mae | mae_diff_vs_default | p_holm | ci_lo | ci_hi |
|---|---|---|---|---|---|---|---|---|
| ridge | default | reference | 2.16 | 2.171 | — | — | — | — |
| ridge | ewm_H7 | main | 2.1714 | 2.1931 | 0.0221 | 1 | -0.0172 | 0.0684 |
| ridge | shrunk_k7 | main | 2.1231 | 2.1322 | -0.0388 | 0.125 | -0.0763 | -0.0133 |
| ridge | balanced | main | 2.179 | 2.1876 | 0.0166 | 1 | -0.0066 | 0.0493 |
| ridge | poor_nights_lambda1 | main | 2.196 | 2.222 | 0.051 | 1 | -0.0618 | 0.1307 |
| hgb_monotone | default | reference | 2.2271 | 2.2507 | — | — | — | — |
| hgb_monotone | ewm_H7 | main | 2.2546 | 2.3085 | 0.0577 | 1 | -0.0327 | 0.1608 |
| hgb_monotone | shrunk_k7 | main | 2.2467 | 2.2676 | 0.0168 | 1 | -0.0787 | 0.1192 |
| hgb_monotone | balanced | main | 2.2346 | 2.2482 | -0.0025 | 1 | -0.0486 | 0.0516 |
| hgb_monotone | poor_nights_lambda1 | main | 2.2784 | 2.2847 | 0.0339 | 1 | -0.0947 | 0.1612 |
| random_forest | default | reference | 2.0753 | 2.098 | — | — | — | — |
| random_forest | ewm_H7 | main | 2.0798 | 2.1211 | 0.0231 | 1 | -0.0339 | 0.0948 |
| random_forest | shrunk_k7 | main | 2.095 | 2.0993 | 0.0013 | 1 | -0.0711 | 0.0819 |
| random_forest | balanced | main | 2.091 | 2.1172 | 0.0192 | 0.375 | 0.0006 | 0.0348 |
| random_forest | poor_nights_lambda1 | main | 2.1432 | 2.1772 | 0.0792 | 0.4688 | 0.0028 | 0.1488 |

Source: [pmdata/E7_weights.csv](pmdata/E7_weights.csv).

### E8–E11 follow-ups and timing

[Person sensitivity](pmdata/E8_summary.md), [directional associations](pmdata/E9_summary.md), [power simulation](pmdata/E10_summary.md), and [timing alignment audit](pmdata/E11_summary.md) were regenerated from this run's data.

| target_gain | n_sims | n_detected | power | ci_lo | ci_hi |
|---|---|---|---|---|---|
| 0 | 2 | 0 | 0 | 0 | 0.6576 |
| 0.25 | 2 | 0 | 0 | 0 | 0.6576 |
| 0.5 | 2 | 0 | 0 | 0 | 0.6576 |
| 1 | 2 | 0 | 0 | 0 | 0.6576 |
| 1.5 | 2 | 0 | 0 | 0 | 0.6576 |

Source: [pmdata/E10_power.csv](pmdata/E10_power.csv).

| model | n_rows | n_participants | pooled_mae | mean_participant_mae |
|---|---|---|---|---|
| personal_baseline | 222 | 6 | 1.8715 | 1.9647 |
| ridge_A | 222 | 6 | 2.1977 | 2.23 |
| ridge_B | 222 | 6 | 2.1848 | 2.2154 |
| ridge_C | 222 | 6 | 2.2597 | 2.2675 |
| random_forest_A | 222 | 6 | 1.9085 | 1.9604 |
| random_forest_B | 222 | 6 | 1.938 | 1.9896 |
| random_forest_C | 222 | 6 | 1.9512 | 2.0236 |

Source: [pmdata/E11_alignment_comparison.csv](pmdata/E11_alignment_comparison.csv).

### E12 approximate bootstrap equivalence

| estimate | ci90_lo | ci90_hi | bound | equivalent | n_nights | n_participants | n_boot | interval_method |
|---|---|---|---|---|---|---|---|---|
| -0.025704 | -0.52484 | 0.0093274 | 1 | True | 343 | 6 | 10 | refit_participant_bootstrap |

Source: [pmdata/E12_tost.csv](pmdata/E12_tost.csv).

The E12 bound is the first current-run E10 grid effect reaching 80% simulated detection power: a **simulation-derived detectability bound**. It is not a smallest scientifically meaningful or clinically meaningful effect. Interval containment supports only an approximate, model-conditional equivalence statement at that bound. Fixed-model intervals are secondary diagnostics in the [detailed report](pmdata/E12_summary.md).

### Night-window sensitivity and explanations

| model | observed_gain | p_value | n_perm |
|---|---|---|---|
| Ridge | -0.0138 | 0.75 | 3 |
| Boosting, monotone | 0.3885 | 1 | 3 |

Source: [pmdata_sensitivity_window_10/E5_permutation_test.csv](pmdata_sensitivity_window_10/E5_permutation_test.csv).

The 18:00–10:00 window is exploratory; 18:00–06:00 remains primary. [Window-10 comparison](pmdata_sensitivity_window_10/E6_summary.md). [In-sample SHAP](pmdata/SHAP_summary.md) describes fitted residual models; it is not held-out evidence or causation.

## LifeSnaps E14

Primary analysis: 6 participants and 284 eligible nights. Previous-day tension answers are used; actual sleep-start timestamps remain unavailable.

| model | n_participants | n_nights | pooled_mae_model | pooled_mae_baseline | mae_diff_model_minus_baseline | ci_lo | ci_hi | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|
| ridge | 6 | 284 | 2.3979 | 2.3592 | 0.04078 | 0.02678 | 0.09036 | 0.15625 |
| random_forest | 6 | 284 | 2.4468 | 2.3592 | 0.08906 | 0.06658 | 0.17661 | 0.0625 |

Source: [lifesnaps/E14_primary.csv](lifesnaps/E14_primary.csv).

| observed | null_mean | null_sd | p_one_sided | holm_p_perm | n_perm | permutation_method |
|---|---|---|---|---|---|---|
| -0.41279 | 0.16683 | 0.2361 | 1 | 1 | 3 | within_participant_calendar_circular_shift |

Source: [lifesnaps/E14_permutation.csv](lifesnaps/E14_permutation.csv).

| beta | n_sims | n_detected | power | ci_lo | ci_hi |
|---|---|---|---|---|---|
| 0 | 2 | 0 | 0 | 0 | 0.6576 |
| 0.5 | 2 | 0 | 0 | 0 | 0.6576 |
| 1 | 2 | 0 | 0 | 0 | 0.6576 |
| 2 | 2 | 0 | 0 | 0 | 0.6576 |
| 3 | 2 | 0 | 0 | 0 | 0.6576 |
| 4 | 2 | 0 | 0 | 0 | 0.6576 |
| 6 | 2 | 0 | 0 | 0 | 0.6576 |
| 8 | 2 | 0 | 0 | 0 | 0.6576 |
| 16 | 2 | 0 | 0 | 0 | 0.6576 |

Source: [lifesnaps/E14_power.csv](lifesnaps/E14_power.csv).

| estimate | ci90_lo | ci90_hi | bound | equivalent | n_nights | n_participants | n_boot | interval_method |
|---|---|---|---|---|---|---|---|---|
| -0.41279 | -1.1157 | 0.1258 | 1 | False | 284 | 6 | 10 | refit_participant_bootstrap |

Source: [lifesnaps/E14_tost.csv](lifesnaps/E14_tost.csv).

The automatically simulated bound is None SE points (tension share 0 versus 1): a **simulation-derived detectability bound**, not a smallest scientifically meaningful effect. It is conditional on the generator, missingness assumptions, power-grid interpolation, and finite simulation count. It is not directly comparable with PMData's per-stress-level contrast. [Full E14 report](lifesnaps/E14_summary.md), [power assumptions](lifesnaps/E14_power_summary.md), and [sensitivities](lifesnaps/E14_sensitivity.csv).

## Held-out explanation stability

| dataset | model | W | p_value | p_value_note |
|---|---|---|---|---|
| PMData | random_forest | 0.87698 | 5.0442e-06 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |
| PMData | ridge | 0.65212 | 0.00028361 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |
| LifeSnaps | random_forest | 0.65556 | 0.0081006 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |
| LifeSnaps | ridge | 0.23333 | 0.24066 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |

Source: [revision/shap_stability_kendall.csv](revision/shap_stability_kendall.csv).

W and ranking frequencies are descriptive: overlapping CV fits are dependent, and the reference p-values do not establish independent-rater significance.

## Reproducibility and scope

All inputs are hashed, exact package versions and seed rules are recorded, and the executed source is snapshotted. [Manifest](run_manifest.json), [source](source/), [stage logs](logs/), [row counts](row_counts.json).

Omissions (no old artifacts substituted): synthetic: not requested; mmash: raw data unavailable.


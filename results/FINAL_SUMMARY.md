# Stress2Sleep: current results

**Current post-fix analysis. Historical results are excluded from this report.**

Run `20261130T022607Z-06854514`; source commit `0685451472c265490783fc889847477c5ebe1fed` plus the exact source snapshot and hashes in [run_manifest.json](runs/20261130T022607Z-06854514/run_manifest.json). The working tree contains methodological fixes; the commit hash alone does not identify this run.

This run incorporates strict pre-bedtime PMData filtering, complete sleep history, unified target/timing selection, nested participant calibration, calendar circular-shift nulls, and primary participant-cluster refit-bootstrap intervals.

E5/E10/E14 Monte Carlo permutations: 199; refit bootstrap draws: 2000; PMData power studies per effect: 20; LifeSnaps power studies per effect: 40. E8 separately uses 10,000 shuffles and enumerates calendar shifts. Decision threshold: p <= 0.05. Monte Carlo permutation p-values are estimates; bootstrap tail fractions are not exact test p-values.

These are revised observational analyses. Model-based stress/tension contrasts are not causal effects. A non-significant comparison does not establish equality. Run timestamps document execution, not independent proof of historical preregistration.

## PMData

16 participants; 1406 labelled prediction rows; 2293 calendar rows; 1762 retained sleep-history measurements. 1394 nights are eligible for the stress-minus-one contrast. OOF MAEs reproduce the comparison table.

### E1 benchmark

| model | mae_mean | r2_mean | coverage90_mean | est_gain_minus1_mean |
|---|---|---|---|---|
| Population mean | 2.7059 | -0.0564 | 0.8947 | 0 |
| Personal baseline (past nights) | 2.1443 | 0.2953 | 0.8969 | 0 |
| Last night's SE | 2.8455 | -0.2338 | 0.9011 | 0 |
| Ridge, stress + baseline | 2.1501 | 0.2893 | 0.9018 | -0.0258 |
| Boosting, unconstrained | 2.2928 | 0.1994 | 0.909 | -0.0158 |
| Boosting, monotone, stress only | 2.784 | -0.1285 | 0.8919 | 0.5378 |
| Boosting, monotone, absolute target | 2.2178 | 0.2525 | 0.9047 | 0.5452 |
| Boosting, monotone (main) | 2.219 | 0.2489 | 0.9026 | 0.5148 |
| Boosting, monotone, full context | 2.336 | 0.1719 | 0.9011 | 0.3471 |

Source: [pmdata/E1_benchmark.csv](runs/20261130T022607Z-06854514/pmdata/E1_benchmark.csv).

### E4 augmentation

| variant | model | mae_mean | r2_mean | est_gain_minus1_mean |
|---|---|---|---|---|
| Real only | Ridge | 2.1501 | 0.2893 | -0.0258 |
| Real only | Boosting, monotone | 2.219 | 0.2489 | 0.5148 |
| Real + synthetic (1:1) | Ridge | 2.1569 | 0.2917 | -0.0401 |
| Real + synthetic (1:1) | Boosting, monotone | 2.1969 | 0.2656 | 0.4468 |
| Real + synthetic (1:3) | Ridge | 2.1636 | 0.2884 | -0.0121 |
| Real + synthetic (1:3) | Boosting, monotone | 2.2178 | 0.2357 | 0.403 |
| Synthetic only, 3x (TSTR) | Ridge | 2.1798 | 0.2802 | -0.1892 |
| Synthetic only, 3x (TSTR) | Boosting, monotone | 2.281 | 0.2045 | 0.4639 |

Source: [pmdata/E4_augmentation.csv](runs/20261130T022607Z-06854514/pmdata/E4_augmentation.csv).

### E5 circular-shift stress contrast

| model | observed_gain | null_mean_gain | excess_gain | p_value | n_perm | permutation_method |
|---|---|---|---|---|---|---|
| Ridge | -0.0258 | 0.0026 | -0.0284 | 0.56 | 199 | within_participant_calendar_circular_shift |
| Boosting, monotone | 0.5148 | 0.6233 | -0.1084 | 0.76 | 199 | within_participant_calendar_circular_shift |

Source: [pmdata/E5_permutation_test.csv](runs/20261130T022607Z-06854514/pmdata/E5_permutation_test.csv).

### E6 model comparison

Pooled MAE weights nights equally. Mean participant MAE and paired tests weight participants equally; they can rank models differently.

| model | mae_mean | mean_participant_mae | r2_mean | coverage90_mean | post_hoc |
|---|---|---|---|---|---|
| personal_baseline | 2.1443 | 2.095 | 0.2953 | 0.8969 | False |
| last_night | 2.8455 | 2.732 | -0.2338 | 0.9011 | False |
| ridge | 2.1501 | 2.0953 | 0.2893 | 0.9018 | False |
| mixed_effects | 2.1923 | 2.1288 | 0.2655 | 0.9253 | False |
| mixed_effects_anchored | 2.1454 | 2.0882 | 0.2876 | 0.9033 | True |
| random_forest | 2.1671 | 2.1012 | 0.2874 | 0.9026 | False |
| hgb_monotone | 2.219 | 2.2099 | 0.2489 | 0.9026 | False |
| mlp | 2.1663 | 2.1082 | 0.2861 | 0.9011 | False |
| ensemble | 2.1519 | 2.1044 | 0.2919 | 0.9061 | False |

Source: [pmdata/E6_model_comparison.csv](runs/20261130T022607Z-06854514/pmdata/E6_model_comparison.csv).

| model | mean_mae_diff | ci_lo | ci_hi | wilcoxon_p | p_holm |
|---|---|---|---|---|---|
| last_night | 0.637 | 0.5015 | 0.7583 | 0.0007 | 0.0046 |
| ridge | 0.0002 | -0.0135 | 0.0123 | 0.9399 | 1 |
| mixed_effects | 0.0338 | -0.0134 | 0.0948 | 0.4954 | 1 |
| random_forest | 0.0062 | -0.0433 | 0.0445 | 0.4037 | 1 |
| hgb_monotone | 0.1149 | 0.0395 | 0.2145 | 0.0443 | 0.2659 |
| mlp | 0.0132 | -0.0059 | 0.0331 | 0.3225 | 1 |
| ensemble | 0.0094 | -0.0087 | 0.0263 | 0.3755 | 1 |

Negative paired MAE difference favours the model. These paired OOF comparisons remain approximate with overlapping CV training sets. The anchored mixed-effects variant remains exploratory. Full comparisons: [E6_summary.md](runs/20261130T022607Z-06854514/pmdata/E6_summary.md).

### E7 weighting

| model | config | tier | mae | mean_participant_mae | mae_diff_vs_default | p_holm | ci_lo | ci_hi |
|---|---|---|---|---|---|---|---|---|
| ridge | default | reference | 2.1501 | 2.0953 | — | — | — | — |
| ridge | ewm_H7 | main | 2.1642 | 2.1169 | 0.0217 | 0.3892 | -0.0019 | 0.0454 |
| ridge | shrunk_k7 | main | 2.1551 | 2.0939 | -0.0014 | 0.9908 | -0.0288 | 0.0319 |
| ridge | balanced | main | 2.1439 | 2.0949 | -0.0004 | 0.9908 | -0.0113 | 0.0119 |
| ridge | poor_nights_lambda1 | main | 2.2449 | 2.2089 | 0.1137 | 0.0006 | 0.0635 | 0.1856 |
| ridge | poor_nights_lambda2 | main | 2.3661 | 2.3435 | 0.2483 | 0.0002 | 0.1697 | 0.3619 |
| ridge | ewm_H3 | sensitivity | 2.2089 | 2.154 | 0.0588 | 0.0134 | 0.0284 | 0.0923 |
| ridge | ewm_H14 | sensitivity | 2.1516 | 2.1053 | 0.01 | 1 | -0.0104 | 0.0323 |
| ridge | ewm_H30 | sensitivity | 2.1464 | 2.0966 | 0.0013 | 1 | -0.0148 | 0.0174 |
| ridge | shrunk_k3 | sensitivity | 2.1476 | 2.0888 | -0.0065 | 0.7712 | -0.0253 | 0.0143 |
| ridge | shrunk_k14 | sensitivity | 2.169 | 2.1051 | 0.0098 | 1 | -0.0277 | 0.0603 |
| hgb_monotone | default | reference | 2.219 | 2.2099 | — | — | — | — |
| hgb_monotone | ewm_H7 | main | 2.2243 | 2.1949 | -0.015 | 1 | -0.1141 | 0.0637 |
| hgb_monotone | shrunk_k7 | main | 2.2541 | 2.2086 | -0.0013 | 1 | -0.0851 | 0.0855 |
| hgb_monotone | balanced | main | 2.2168 | 2.2019 | -0.008 | 1 | -0.0461 | 0.0302 |
| hgb_monotone | poor_nights_lambda1 | main | 2.3334 | 2.3725 | 0.1625 | 0.004 | 0.0827 | 0.2729 |
| hgb_monotone | poor_nights_lambda2 | main | 2.4288 | 2.5324 | 0.3225 | 0.0003 | 0.1741 | 0.5521 |
| hgb_monotone | ewm_H3 | sensitivity | 2.3369 | 2.2932 | 0.0832 | 0.4672 | -0.0036 | 0.1633 |
| hgb_monotone | ewm_H14 | sensitivity | 2.2051 | 2.1955 | -0.0144 | 1 | -0.0756 | 0.0437 |
| hgb_monotone | ewm_H30 | sensitivity | 2.2401 | 2.2611 | 0.0512 | 1 | -0.006 | 0.1328 |
| hgb_monotone | shrunk_k3 | sensitivity | 2.2318 | 2.1864 | -0.0235 | 1 | -0.0965 | 0.0384 |
| hgb_monotone | shrunk_k14 | sensitivity | 2.2508 | 2.222 | 0.0121 | 1 | -0.0658 | 0.0922 |

Source: [pmdata/E7_weights.csv](runs/20261130T022607Z-06854514/pmdata/E7_weights.csv).

### E8–E11 follow-ups and timing

[Person sensitivity](runs/20261130T022607Z-06854514/pmdata/E8_summary.md), [directional associations](runs/20261130T022607Z-06854514/pmdata/E9_summary.md), [power simulation](runs/20261130T022607Z-06854514/pmdata/E10_summary.md), and [timing alignment audit](runs/20261130T022607Z-06854514/pmdata/E11_summary.md) were regenerated from this run's data.

| target_gain | n_sims | n_detected | power | ci_lo | ci_hi |
|---|---|---|---|---|---|
| 0 | 20 | 1 | 0.05 | 0.0089 | 0.2361 |
| 0.25 | 20 | 13 | 0.65 | 0.4329 | 0.8188 |
| 0.5 | 20 | 20 | 1 | 0.8389 | 1 |
| 1 | 20 | 20 | 1 | 0.8389 | 1 |
| 1.5 | 20 | 20 | 1 | 0.8389 | 1 |

Source: [pmdata/E10_power.csv](runs/20261130T022607Z-06854514/pmdata/E10_power.csv).

| model | n_rows | n_participants | pooled_mae | mean_participant_mae |
|---|---|---|---|---|
| personal_baseline | 878 | 15 | 1.9807 | 1.931 |
| ridge_A | 878 | 15 | 1.9827 | 1.943 |
| ridge_B | 878 | 15 | 1.9745 | 1.9121 |
| ridge_C | 878 | 15 | 1.9926 | 1.951 |
| random_forest_A | 878 | 15 | 2.0112 | 1.9637 |
| random_forest_B | 878 | 15 | 1.9887 | 1.919 |
| random_forest_C | 878 | 15 | 1.9805 | 1.9125 |

Source: [pmdata/E11_alignment_comparison.csv](runs/20261130T022607Z-06854514/pmdata/E11_alignment_comparison.csv).

### E12 approximate bootstrap equivalence

| estimate | ci90_lo | ci90_hi | bound | equivalent | n_nights | n_participants | n_boot | interval_method |
|---|---|---|---|---|---|---|---|---|
| -0.025845 | -0.24387 | 0.27508 | 0.5 | True | 1394 | 16 | 2000 | refit_participant_bootstrap |

Source: [pmdata/E12_tost.csv](runs/20261130T022607Z-06854514/pmdata/E12_tost.csv).

The E12 bound is the first current-run E10 grid effect reaching 80% simulated detection power: a **simulation-derived detectability bound**. It is not a smallest scientifically meaningful or clinically meaningful effect. Interval containment supports only an approximate, model-conditional equivalence statement at that bound. Fixed-model intervals are secondary diagnostics in the [detailed report](runs/20261130T022607Z-06854514/pmdata/E12_summary.md).

### Night-window sensitivity and explanations

| model | observed_gain | p_value | n_perm |
|---|---|---|---|
| Ridge | 0.0722 | 0.35 | 199 |
| Boosting, monotone | 0.5296 | 0.655 | 199 |

Source: [pmdata_sensitivity_window_10/E5_permutation_test.csv](runs/20261130T022607Z-06854514/pmdata_sensitivity_window_10/E5_permutation_test.csv).

The 18:00–10:00 window is exploratory; 18:00–06:00 remains primary. [Window-10 comparison](runs/20261130T022607Z-06854514/pmdata_sensitivity_window_10/E6_summary.md). [In-sample SHAP](runs/20261130T022607Z-06854514/pmdata/SHAP_summary.md) describes fitted residual models; it is not held-out evidence or causation.

## LifeSnaps E14

Primary analysis: 31 participants and 1447 eligible nights. Previous-day tension answers are used; actual sleep-start timestamps remain unavailable.

| model | n_participants | n_nights | pooled_mae_model | pooled_mae_baseline | mae_diff_model_minus_baseline | ci_lo | ci_hi | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|
| ridge | 31 | 1447 | 2.2522 | 2.2347 | 0.01559 | -0.00175 | 0.03557 | 0.26389 |
| random_forest | 31 | 1447 | 2.2678 | 2.2347 | 0.02922 | 0.00121 | 0.06166 | 0.16942 |

Source: [lifesnaps/E14_primary.csv](runs/20261130T022607Z-06854514/lifesnaps/E14_primary.csv).

| observed | null_mean | null_sd | p_one_sided | holm_p_perm | n_perm | permutation_method |
|---|---|---|---|---|---|---|
| 0.03194 | -0.10813 | 0.31827 | 0.375 | 0.375 | 199 | within_participant_calendar_circular_shift |

Source: [lifesnaps/E14_permutation.csv](runs/20261130T022607Z-06854514/lifesnaps/E14_permutation.csv).

| beta | n_sims | n_detected | power | ci_lo | ci_hi |
|---|---|---|---|---|---|
| 0 | 40 | 4 | 0.1 | 0.0396 | 0.2305 |
| 0.5 | 40 | 23 | 0.575 | 0.4219 | 0.7149 |
| 1 | 40 | 40 | 1 | 0.9124 | 1 |
| 2 | 40 | 40 | 1 | 0.9124 | 1 |
| 3 | 40 | 40 | 1 | 0.9124 | 1 |
| 4 | 40 | 40 | 1 | 0.9124 | 1 |
| 6 | 40 | 40 | 1 | 0.9124 | 1 |
| 8 | 40 | 40 | 1 | 0.9124 | 1 |

Source: [lifesnaps/E14_power.csv](runs/20261130T022607Z-06854514/lifesnaps/E14_power.csv).

| estimate | ci90_lo | ci90_hi | bound | equivalent | n_nights | n_participants | n_boot | interval_method |
|---|---|---|---|---|---|---|---|---|
| 0.03194 | -0.32611 | 0.41215 | 0.8 | True | 1447 | 31 | 2000 | refit_participant_bootstrap |

Source: [lifesnaps/E14_tost.csv](runs/20261130T022607Z-06854514/lifesnaps/E14_tost.csv).

The automatically simulated bound is 0.8 SE points (tension share 0 versus 1): a **simulation-derived detectability bound**, not a smallest scientifically meaningful effect. It is conditional on the generator, missingness assumptions, power-grid interpolation, and finite simulation count. It is not directly comparable with PMData's per-stress-level contrast. [Full E14 report](runs/20261130T022607Z-06854514/lifesnaps/E14_summary.md), [power assumptions](runs/20261130T022607Z-06854514/lifesnaps/E14_power_summary.md), and [sensitivities](runs/20261130T022607Z-06854514/lifesnaps/E14_sensitivity.csv).

## Held-out explanation stability

| dataset | model | W | p_value | p_value_note |
|---|---|---|---|---|
| PMData | random_forest | 0.72396 | 8.2811e-15 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |
| PMData | ridge | 0.49479 | 1.2327e-09 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |
| LifeSnaps | random_forest | 0.87347 | 1.6699e-17 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |
| LifeSnaps | ridge | 0.55463 | 3.6794e-11 | Approximate independent-rater reference; overlapping CV fits are dependent, so interpret W descriptively. |

Source: [revision/shap_stability_kendall.csv](runs/20261130T022607Z-06854514/revision/shap_stability_kendall.csv).

W and ranking frequencies are descriptive: overlapping CV fits are dependent, and the reference p-values do not establish independent-rater significance.

## Reproducibility and scope

All inputs are hashed, exact package versions and seed rules are recorded, and the executed source is snapshotted. [Manifest](runs/20261130T022607Z-06854514/run_manifest.json), [source](runs/20261130T022607Z-06854514/source/), [stage logs](runs/20261130T022607Z-06854514/logs/), [row counts](runs/20261130T022607Z-06854514/row_counts.json).

Omissions (no old artifacts substituted): synthetic: not requested; mmash: raw data unavailable.


Historical analyses: [ARCHIVE_HISTORICAL.md](ARCHIVE_HISTORICAL.md).

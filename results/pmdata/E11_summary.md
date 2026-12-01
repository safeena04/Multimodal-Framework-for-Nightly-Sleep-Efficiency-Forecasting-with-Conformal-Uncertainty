# E11: timing audit (pmdata)

**New pre-specified analysis (hypotheses and primary test written in NEXT_STEPS.md before any number was seen); describes associations in these data, not causal effects.**

## Hypothesis and rule (from NEXT_STEPS.md)

**H1.** Wellness inputs reported the morning AFTER a night make that night look more predictable than inputs reported the day BEFORE it. **Primary test:** ridge, paired Wilcoxon over participants of the per-participant MAE, B vs A and C vs A, Holm-adjusted over these two. H1 is supported only if at least one has Holm p <= 0.05 and the later alignment has the lower mean per-participant MAE.

## Verdict (H1)

**H1 not supported: no later alignment is significantly better than the strict one (a tie).**

## Design

The same night is predicted under three input alignments, scored on **identical rows**: 878 nights from 15 participants (nights for which the outcome and all three input sets exist; p12 and others with too few complete nights drop out). All alignments also get the personal baseline from earlier nights as a feature and as the anchor of the target; the personal baseline alone is the reference row. Leave-one-participant-out folds.

- **A strict:** day e-1 fatigue, mood, readiness, soreness, stress (reported before the night).
- **B morning-after:** day e items (reported after waking; sleep_quality and sleep_duration_h are NOT used).
- **C base-paper style:** days e-3 to e of the same items plus the previous night's SE.

**B and C use information that arrives after the night. They are audit models to measure how much the timing of the inputs matters; they are not forecasting models and must not be used to forecast.**

## Results on the common rows

| model | inputs | pooled MAE | mean per-participant MAE | pooled R2 |
|---|---|---|---|---|
| personal_baseline | personal baseline (no wellness inputs) | 1.9807 | 1.9310 | 0.3833 |
| ridge_A | A strict (day before) | 1.9827 | 1.9430 | 0.3827 |
| ridge_B | B morning-after (day of) | 1.9745 | 1.9121 | 0.3862 |
| ridge_C | C base-paper style (days e-3..e + previous SE) | 1.9926 | 1.9510 | 0.3802 |
| random_forest_A | A strict (day before) | 2.0112 | 1.9637 | 0.3718 |
| random_forest_B | B morning-after (day of) | 1.9887 | 1.9190 | 0.3789 |
| random_forest_C | C base-paper style (days e-3..e + previous SE) | 1.9805 | 1.9125 | 0.3862 |

### Primary test (ridge)

| ridge comparison | MAE diff (later - A) | CI lo | CI hi | Wilcoxon p | Holm p (2 tests) |
|---|---|---|---|---|---|
| B vs A | -0.0309 | -0.0695 | 0.0039 | 0.0946 | 0.1892 |
| C vs A | 0.0080 | -0.0269 | 0.0442 | 0.8904 | 0.8904 |

Negative = the later alignment predicts the night better than the strict one. 95% participant-bootstrap CIs (2,000 resamples).

### Secondary (not part of the verdict)

Random forest, same comparisons:

| model | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (2 tests) |
|---|---|---|---|---|---|---|
| random_forest | B vs A | -0.0446 | -0.0924 | -0.0071 | 0.0637 | 0.0637 |
| random_forest | C vs A | -0.0512 | -0.0930 | -0.0160 | 0.0125 | 0.0249 |

Each alignment against the personal baseline alone (negative = the wellness inputs help):

| model | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (3 tests per model) |
|---|---|---|---|---|---|---|
| ridge | A vs personal baseline | 0.0120 | -0.0103 | 0.0341 | 0.4887 | 0.9774 |
| ridge | B vs personal baseline | -0.0190 | -0.0503 | 0.0109 | 0.1354 | 0.4061 |
| ridge | C vs personal baseline | 0.0200 | -0.0231 | 0.0687 | 0.7197 | 0.9774 |
| random_forest | A vs personal baseline | 0.0326 | 0.0128 | 0.0529 | 0.0151 | 0.0452 |
| random_forest | B vs personal baseline | -0.0120 | -0.0516 | 0.0261 | 0.4543 | 0.9086 |
| random_forest | C vs personal baseline | -0.0185 | -0.0546 | 0.0155 | 0.5245 | 0.9086 |

Out-of-fold block permutation importance of each wellness item under B (MAE increase when the item is shuffled within the held-out participant's nights; larger = the model relies on it more):

| model | item shuffled (under B) | MAE increase | SD over 10 repeats |
|---|---|---|---|
| random_forest | fatigue | 0.0182 | 0.0073 |
| random_forest | stress | 0.0025 | 0.0027 |
| random_forest | soreness | 0.0014 | 0.0027 |
| random_forest | mood | -0.0019 | 0.0029 |
| random_forest | readiness | -0.0042 | 0.0027 |
| ridge | fatigue | 0.0217 | 0.0059 |
| ridge | stress | 0.0032 | 0.0034 |
| ridge | readiness | -0.0011 | 0.0007 |
| ridge | mood | -0.0016 | 0.0009 |
| ridge | soreness | -0.0026 | 0.0011 |

## Plain-language reading

- Ridge, B vs A: -0.031 SE points per participant (95% CI -0.070 to +0.004, Holm p = 0.189); C vs A: +0.008 (CI -0.027 to +0.044, Holm p = 0.890).
- Against the personal baseline alone, ridge with strict inputs (A) is +0.012 and with morning-after inputs (B) -0.019 SE points per participant (Holm-adjusted p-values in the reference table).
- The wellness item the ridge relies on most under B is **fatigue** (MAE increase 0.022 when shuffled); all other items matter less.

## Limitations

- Only nights with every input set present are used (878, fewer than the full data), so these MAEs are not comparable with E6; they are comparable across A, B, C and the baseline, which is the point.
- Differences are small compared with the person-to-person spread; with this number of participants a tie means not enough evidence, not equality. The test is two-sided, but H1 is only counted as supported if the later alignment is the better one.
- Item reports are single self-ratings; reports on day e are made after waking on about 95% of days (E9), so B mostly reflects how the person feels after the night, which is exactly what the audit is meant to expose.
- Associations in these data, not causal effects.

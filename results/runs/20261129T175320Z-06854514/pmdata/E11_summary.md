# E11: timing audit (pmdata)

**New pre-specified analysis (hypotheses and primary test written in NEXT_STEPS.md before any number was seen); describes associations in these data, not causal effects.**

## Hypothesis and rule (from NEXT_STEPS.md)

**H1.** Wellness inputs reported the morning AFTER a night make that night look more predictable than inputs reported the day BEFORE it. **Primary test:** ridge, paired Wilcoxon over participants of the per-participant MAE, B vs A and C vs A, Holm-adjusted over these two. H1 is supported only if at least one has Holm p <= 0.05 and the later alignment has the lower mean per-participant MAE.

## Verdict (H1)

**H1 not supported: no later alignment is significantly better than the strict one (a tie).**

## Design

The same night is predicted under three input alignments, scored on **identical rows**: 222 nights from 6 participants (nights for which the outcome and all three input sets exist; p12 and others with too few complete nights drop out). All alignments also get the personal baseline from earlier nights as a feature and as the anchor of the target; the personal baseline alone is the reference row. Leave-one-participant-out folds.

- **A strict:** day e-1 fatigue, mood, readiness, soreness, stress (reported before the night).
- **B morning-after:** day e items (reported after waking; sleep_quality and sleep_duration_h are NOT used).
- **C base-paper style:** days e-3 to e of the same items plus the previous night's SE.

**B and C use information that arrives after the night. They are audit models to measure how much the timing of the inputs matters; they are not forecasting models and must not be used to forecast.**

## Results on the common rows

| model | inputs | pooled MAE | mean per-participant MAE | pooled R2 |
|---|---|---|---|---|
| personal_baseline | personal baseline (no wellness inputs) | 1.8715 | 1.9647 | 0.2807 |
| ridge_A | A strict (day before) | 2.1977 | 2.2300 | 0.0572 |
| ridge_B | B morning-after (day of) | 2.1848 | 2.2154 | 0.0717 |
| ridge_C | C base-paper style (days e-3..e + previous SE) | 2.2597 | 2.2674 | -0.0297 |
| random_forest_A | A strict (day before) | 1.9085 | 1.9604 | 0.2618 |
| random_forest_B | B morning-after (day of) | 1.9380 | 1.9896 | 0.2376 |
| random_forest_C | C base-paper style (days e-3..e + previous SE) | 1.9513 | 2.0236 | 0.2362 |

### Primary test (ridge)

| ridge comparison | MAE diff (later - A) | CI lo | CI hi | Wilcoxon p | Holm p (2 tests) |
|---|---|---|---|---|---|
| B vs A | -0.0146 | -0.0699 | 0.0316 | 1.0000 | 1.0000 |
| C vs A | 0.0374 | -0.0381 | 0.1307 | 0.5625 | 1.0000 |

Negative = the later alignment predicts the night better than the strict one. 95% participant-bootstrap CIs (2,000 resamples).

### Secondary (not part of the verdict)

Random forest, same comparisons:

| model | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (2 tests) |
|---|---|---|---|---|---|---|
| random_forest | B vs A | 0.0292 | 0.0049 | 0.0594 | 0.0938 | 0.1250 |
| random_forest | C vs A | 0.0632 | 0.0208 | 0.1069 | 0.0625 | 0.1250 |

Each alignment against the personal baseline alone (negative = the wellness inputs help):

| model | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (3 tests per model) |
|---|---|---|---|---|---|---|
| ridge | A vs personal baseline | 0.2653 | 0.0214 | 0.6620 | 0.0625 | 0.1250 |
| ridge | B vs personal baseline | 0.2507 | 0.0534 | 0.6117 | 0.0312 | 0.0938 |
| ridge | C vs personal baseline | 0.3027 | 0.0277 | 0.6818 | 0.0938 | 0.1250 |
| random_forest | A vs personal baseline | -0.0043 | -0.0730 | 0.0749 | 1.0000 | 1.0000 |
| random_forest | B vs personal baseline | 0.0249 | -0.0570 | 0.1277 | 1.0000 | 1.0000 |
| random_forest | C vs personal baseline | 0.0589 | -0.0077 | 0.1305 | 0.3125 | 0.9375 |

Out-of-fold block permutation importance of each wellness item under B (MAE increase when the item is shuffled within the held-out participant's nights; larger = the model relies on it more):

| model | item shuffled (under B) | MAE increase | SD over 10 repeats |
|---|---|---|---|
| random_forest | mood | -0.0005 | 0.0005 |
| random_forest | stress | -0.0017 | 0.0010 |
| random_forest | readiness | -0.0045 | 0.0020 |
| random_forest | fatigue | -0.0046 | 0.0064 |
| random_forest | soreness | -0.0061 | 0.0070 |
| ridge | readiness | 0.0055 | 0.0056 |
| ridge | mood | 0.0039 | 0.0020 |
| ridge | soreness | -0.0078 | 0.0088 |
| ridge | fatigue | -0.0104 | 0.0056 |
| ridge | stress | -0.0251 | 0.0055 |

## Plain-language reading

- Ridge, B vs A: -0.015 SE points per participant (95% CI -0.070 to +0.032, Holm p = 1.000); C vs A: +0.037 (CI -0.038 to +0.131, Holm p = 1.000).
- Against the personal baseline alone, ridge with strict inputs (A) is +0.265 and with morning-after inputs (B) +0.251 SE points per participant (Holm-adjusted p-values in the reference table).
- The wellness item the ridge relies on most under B is **readiness** (MAE increase 0.005 when shuffled); all other items matter less.

## Limitations

- Only nights with every input set present are used (222, fewer than the full data), so these MAEs are not comparable with E6; they are comparable across A, B, C and the baseline, which is the point.
- Differences are small compared with the person-to-person spread; with this number of participants a tie means not enough evidence, not equality. The test is two-sided, but H1 is only counted as supported if the later alignment is the better one.
- Item reports are single self-ratings; reports on day e are made after waking on about 95% of days (E9), so B mostly reflects how the person feels after the night, which is exactly what the audit is meant to expose.
- Associations in these data, not causal effects.

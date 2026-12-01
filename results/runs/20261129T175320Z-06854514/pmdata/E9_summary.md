# E9: both directions (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).** Added after the main results were known; treat everything here as hypothesis-generating.

## 1. When is stress reported? (checked before running anything)

`effective_time_frame` in `wellness.csv`, converted to local time (Europe/Oslo); 1747 reports from 16 participants.

- Median report time 9.2 h; **75% of reports are between 05:00 and 12:00**, 14% between 12:00 and 18:00 and 11% in the evening or night (18:00 to 05:00).
- Busiest hours: 09:00 (29%), 08:00 (13%), 07:00 (13%).
- On 1412 days with both a report and a night that ended that morning, the earliest report was made **after** the wake-up time on 95.1% of days (median gap 1.3 h after waking; 5th percentile +0.0 h).
- On 1414 days with a report and that evening's night, the latest report was made before going to bed on 99.4% of days.

So stress is mostly a morning report. For direction B (last night's SE -> the next day's stress) the night has almost always ended before the report, so using it is not a look into the future; the exceptions are handled by the sensitivity runs below, which keep only days where the order demonstrably holds. Hour histogram: `E9_hours.csv`; per participant: `E9_hours_by_participant.csv`.

## 2. Design

Both directions use the same machinery: leave-one-participant-out folds (identical for all four models within a direction), the project's ridge (median imputation, standardisation, alpha = 1, fitted on the training participants only), per-participant MAE, paired Wilcoxon over participants and a 2,000-resample participant bootstrap. The question in each direction is whether the *other* variable adds anything beyond the person's own history.

- **A: today's stress -> tonight's SE.** Target: SE of the night day d -> d+1. Controls: SE baseline (past nights) and last night's SE. Predictor added: today's stress.
- **B: tonight's SE -> tomorrow's stress.** Target: stress reported on day d+1. Controls: the person's mean stress on days before d and today's stress. Predictor added: SE of the night d -> d+1 (which ends the morning of d+1).

Rows are participant-days with the target and the predictor present, so the analyses use different row sets:

| analysis | rows | participants |
|---|---|---|
| A: today's stress -> tonight's SE | 347 | 6 |
| B: tonight's SE -> tomorrow's stress | 346 | 6 |
| A (sensitivity: stress reported before bedtime) | 347 | 6 |
| B (sensitivity: next-day report after waking) | 329 | 6 |

## 3. Results

MAE is in SE points for A and in stress levels (1-5) for B, so it is not comparable across directions. 'Pooled' averages over all rows; 'mean over participants' averages each person's MAE (the unit of the tests), so the two can rank models differently when people contribute different numbers of days.

| direction | model | MAE (pooled) | MAE (mean over participants) |
|---|---|---|---|
| A: today's stress -> tonight's SE | population_mean | 2.570 | 2.508 |
| A: today's stress -> tonight's SE | personal_baseline | 2.054 | 2.096 |
| A: today's stress -> tonight's SE | ridge_controls_only | 2.136 | 2.164 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor | 2.143 | 2.171 |
| B: tonight's SE -> tomorrow's stress | population_mean | 0.532 | 0.489 |
| B: tonight's SE -> tomorrow's stress | personal_baseline | 0.505 | 0.456 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_only | 0.512 | 0.461 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor | 0.519 | 0.468 |
| A (sensitivity: stress reported before bedtime) | population_mean | 2.570 | 2.508 |
| A (sensitivity: stress reported before bedtime) | personal_baseline | 2.054 | 2.096 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_only | 2.136 | 2.164 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor | 2.143 | 2.171 |
| B (sensitivity: next-day report after waking) | population_mean | 0.527 | 0.492 |
| B (sensitivity: next-day report after waking) | personal_baseline | 0.495 | 0.456 |
| B (sensitivity: next-day report after waking) | ridge_controls_only | 0.491 | 0.452 |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor | 0.499 | 0.461 |

Paired tests over participants (negative MAE diff = the added variable helps). The primary comparison is 'vs ridge_controls_only', Holm-adjusted over the two main directions; the comparison with the personal baseline is secondary; sensitivity runs are not in the Holm family.

| direction | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (primary) |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs ridge_controls_only | 0.007 | -0.004 | 0.025 | 0.4375 | 0.4375 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs personal_baseline | 0.075 | -0.020 | 0.192 | 0.3125 |  |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs ridge_controls_only | 0.007 | 0.003 | 0.011 | 0.0625 | 0.1250 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs personal_baseline | 0.013 | -0.021 | 0.048 | 0.6875 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs ridge_controls_only | 0.007 | -0.004 | 0.025 | 0.4375 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs personal_baseline | 0.075 | -0.020 | 0.192 | 0.3125 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs ridge_controls_only | 0.009 | 0.002 | 0.016 | 0.1562 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs personal_baseline | 0.005 | -0.024 | 0.033 | 0.6875 |  |

Descriptive within-person association (each variable centred on the participant's own mean; OLS with the controls; participant bootstrap CI; complete cases only; units are target units per predictor unit: SE points per stress level for A, stress levels per SE point for B):

| direction | within-person slope | CI lo | CI hi | standardised | rows | participants |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | -0.114 | -0.331 | 0.076 | -0.030 | 328 | 6 |
| B: tonight's SE -> tomorrow's stress | 0.012 | -0.023 | 0.037 | 0.043 | 297 | 6 |
| A (sensitivity: stress reported before bedtime) | -0.114 | -0.331 | 0.076 | -0.030 | 328 | 6 |
| B (sensitivity: next-day report after waking) | 0.013 | -0.016 | 0.036 | 0.048 | 284 | 6 |

## 4. Plain-language reading

- **A: today's stress -> tonight's SE**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.007 (95% CI -0.004 to +0.025), Holm p = 0.438. Within-person association -0.114 SE points per stress level (95% CI -0.331 to +0.076; standardised -0.03); the interval includes zero.
- **B: tonight's SE -> tomorrow's stress**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.007 (95% CI +0.003 to +0.011), Holm p = 0.125. Within-person association +0.012 stress levels per SE point (95% CI -0.023 to +0.037; standardised +0.04); the interval includes zero.
- **A (sensitivity: stress reported before bedtime)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.007 (95% CI -0.004 to +0.025), Wilcoxon p = 0.438 (sensitivity run, not in the Holm family). Within-person association -0.114 SE points per stress level (95% CI -0.331 to +0.076; standardised -0.03); the interval includes zero.
- **B (sensitivity: next-day report after waking)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.009 (95% CI +0.002 to +0.016), Wilcoxon p = 0.156 (sensitivity run, not in the Holm family). Within-person association +0.013 stress levels per SE point (95% CI -0.016 to +0.036; standardised +0.05); the interval includes zero.

## 5. Limitations

- Exploratory and not pre-declared; two directions and two sensitivity runs were looked at, so a single small p-value would be a hint, not a finding.
- An association in either direction does not say which variable drives the other. Stress and SE are autocorrelated, and a shared third factor (illness, workload, weekday) can create both directions.
- Report times are timestamps of the app entry; the content may refer to the previous day or the whole day. Stress is a single self-rating on a 1-5 scale.
- 16 participants is a small number of units; ties mean 'not enough evidence', not 'no effect'.
- The what-if curves of the main model describe the model, not causation; nothing here changes that.

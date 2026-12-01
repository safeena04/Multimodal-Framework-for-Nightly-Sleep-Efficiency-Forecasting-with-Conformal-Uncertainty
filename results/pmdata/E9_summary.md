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
| A: today's stress -> tonight's SE | 1406 | 16 |
| B: tonight's SE -> tomorrow's stress | 1405 | 16 |
| A (sensitivity: stress reported before bedtime) | 1405 | 16 |
| B (sensitivity: next-day report after waking) | 1336 | 16 |

## 3. Results

MAE is in SE points for A and in stress levels (1-5) for B, so it is not comparable across directions. 'Pooled' averages over all rows; 'mean over participants' averages each person's MAE (the unit of the tests), so the two can rank models differently when people contribute different numbers of days.

| direction | model | MAE (pooled) | MAE (mean over participants) |
|---|---|---|---|
| A: today's stress -> tonight's SE | population_mean | 2.706 | 2.536 |
| A: today's stress -> tonight's SE | personal_baseline | 2.144 | 2.095 |
| A: today's stress -> tonight's SE | ridge_controls_only | 2.147 | 2.099 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor | 2.148 | 2.100 |
| B: tonight's SE -> tomorrow's stress | population_mean | 0.503 | 0.540 |
| B: tonight's SE -> tomorrow's stress | personal_baseline | 0.507 | 0.526 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_only | 0.473 | 0.499 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor | 0.472 | 0.498 |
| A (sensitivity: stress reported before bedtime) | population_mean | 2.707 | 2.537 |
| A (sensitivity: stress reported before bedtime) | personal_baseline | 2.146 | 2.096 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_only | 2.149 | 2.100 |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor | 2.150 | 2.101 |
| B (sensitivity: next-day report after waking) | population_mean | 0.494 | 0.535 |
| B (sensitivity: next-day report after waking) | personal_baseline | 0.496 | 0.520 |
| B (sensitivity: next-day report after waking) | ridge_controls_only | 0.459 | 0.491 |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor | 0.458 | 0.490 |

Paired tests over participants (negative MAE diff = the added variable helps). The primary comparison is 'vs ridge_controls_only', Holm-adjusted over the two main directions; the comparison with the personal baseline is secondary; sensitivity runs are not in the Holm family.

| direction | comparison | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p (primary) |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs ridge_controls_only | 0.001 | 0.000 | 0.002 | 0.0110 | 0.0220 |
| A: today's stress -> tonight's SE | ridge_controls_plus_predictor vs personal_baseline | 0.005 | -0.007 | 0.017 | 0.5619 |  |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs ridge_controls_only | -0.002 | -0.004 | 0.001 | 0.1439 | 0.1439 |
| B: tonight's SE -> tomorrow's stress | ridge_controls_plus_predictor vs personal_baseline | -0.029 | -0.054 | -0.005 | 0.0290 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs ridge_controls_only | 0.001 | 0.000 | 0.002 | 0.0110 |  |
| A (sensitivity: stress reported before bedtime) | ridge_controls_plus_predictor vs personal_baseline | 0.005 | -0.007 | 0.017 | 0.5619 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs ridge_controls_only | -0.001 | -0.003 | 0.001 | 0.1297 |  |
| B (sensitivity: next-day report after waking) | ridge_controls_plus_predictor vs personal_baseline | -0.030 | -0.055 | -0.007 | 0.0155 |  |

Descriptive within-person association (each variable centred on the participant's own mean; OLS with the controls; participant bootstrap CI; complete cases only; units are target units per predictor unit: SE points per stress level for A, stress levels per SE point for B):

| direction | within-person slope | CI lo | CI hi | standardised | rows | participants |
|---|---|---|---|---|---|---|
| A: today's stress -> tonight's SE | -0.072 | -0.215 | 0.076 | -0.017 | 1310 | 15 |
| B: tonight's SE -> tomorrow's stress | -0.015 | -0.027 | -0.001 | -0.060 | 1196 | 16 |
| A (sensitivity: stress reported before bedtime) | -0.072 | -0.215 | 0.076 | -0.017 | 1309 | 15 |
| B (sensitivity: next-day report after waking) | -0.013 | -0.026 | 0.000 | -0.056 | 1145 | 16 |

## 4. Plain-language reading

- **A: today's stress -> tonight's SE**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.001 (95% CI +0.000 to +0.002), Holm p = 0.022. Within-person association -0.072 SE points per stress level (95% CI -0.215 to +0.076; standardised -0.02); the interval includes zero.
- **B: tonight's SE -> tomorrow's stress**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference -0.002 (95% CI -0.004 to +0.001), Holm p = 0.144. Within-person association -0.015 stress levels per SE point (95% CI -0.027 to -0.001; standardised -0.06); the interval excludes zero. The in-sample association is distinguishable from zero but too small to improve out-of-sample prediction, so it is a weak hint at most.
- **A (sensitivity: stress reported before bedtime)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference +0.001 (95% CI +0.000 to +0.002), Wilcoxon p = 0.011 (sensitivity run, not in the Holm family). Within-person association -0.072 SE points per stress level (95% CI -0.215 to +0.076; standardised -0.02); the interval includes zero.
- **B (sensitivity: next-day report after waking)**: the other variable does not add detectable predictive value beyond the person's own history (a tie, so the simpler model is preferred): MAE difference -0.001 (95% CI -0.003 to +0.001), Wilcoxon p = 0.130 (sensitivity run, not in the Holm family). Within-person association -0.013 stress levels per SE point (95% CI -0.026 to +0.000; standardised -0.06); the interval includes zero.

## 5. Limitations

- Exploratory and not pre-declared; two directions and two sensitivity runs were looked at, so a single small p-value would be a hint, not a finding.
- An association in either direction does not say which variable drives the other. Stress and SE are autocorrelated, and a shared third factor (illness, workload, weekday) can create both directions.
- Report times are timestamps of the app entry; the content may refer to the previous day or the whole day. Stress is a single self-rating on a 1-5 scale.
- 16 participants is a small number of units; ties mean 'not enough evidence', not 'no effect'.
- The what-if curves of the main model describe the model, not causation; nothing here changes that.

# E10: calibrated power analysis (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).**

## Question

If stress really changed next-night sleep efficiency by a given amount in a study like PMData (same number of people, days, stress and SE variability), how often would the project's pipeline - ridge, leave-one-participant-out, within-person calendar circular-shift test - report an effect that beats the permutation null? Power = share of simulated studies with permutation p <= 0.05.

## Setup

- Synthetic structural model calibrated to **all** PMData participants (`calibrate_from_real`). This is a study-design calculation, not a held-out evaluation, so using all of PMData for calibration is intended. Calibrated values: 6 participants x 80 days, mean stress 3.13 (within-person SD 0.69, AR 0.22), mean SE 88.0 (between-person SD 1.64), night-noise SD 0.22.
- The stress effect is set separately for each effect size so that the model's own true gain (SE points gained if today's stress were one level lower, averaged over days with stress >= 2) equals the target. The 'realised true gain' column is the average actually obtained in the simulated studies.
- 2 simulated studies per effect size, ridge only, 3 within-person circular shifts, leave-one-participant-out. The same 2 data seeds are used for every effect size, so differences between rows are not simulation noise.

## Result

| target gain (SE pts per level) | effect_scale | realised true gain | sims | detected | power | CI lo | CI hi | mean est. gain (ridge) | mean null gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.000 | 0.000 | 0.000 | 2 | 0 | 0.00 | 0.00 | 0.66 | 0.150 | -0.020 |
| 0.250 | 0.138 | 0.259 | 2 | 0 | 0.00 | 0.00 | 0.66 | 0.410 | -0.020 |
| 0.500 | 0.279 | 0.518 | 2 | 0 | 0.00 | 0.00 | 0.66 | 0.675 | -0.020 |
| 1.000 | 0.567 | 1.034 | 2 | 0 | 0.00 | 0.00 | 0.66 | 1.222 | -0.021 |
| 1.500 | 0.865 | 1.548 | 2 | 0 | 0.00 | 0.00 | 0.66 | 1.792 | -0.021 |

CI = 95% Wilson interval for the power. With 2 simulations these intervals are wide (roughly +/- 0.2 around 50%), so read the table as a rough dose-response, not as exact power values.

**No effect size on the grid was detected in at least 80% of the simulated studies** (largest tested: 1.50 SE points per stress level, power 0.00).

False-positive rate at effect 0: 0 of 2 simulated studies (0.00); nominal alpha 0.05. The Monte Carlo p-value resolution is 0.2500 with 3 circular-shift permutations. Binomial upper-tail diagnostic at nominal alpha: 1.00. Few simulations cannot establish correct type-I error control.

For context: on the real PMData the ridge model's estimated gain was -0.026 SE points per level (permutation p = 0.75). In these simulations the ridge estimate is on average 1.31 times the true gain, so it is not systematically shrunk or inflated under this model, and an estimate of -0.03 is closest to the zero-effect row.

## How to read this

- A non-significant PMData result is only informative about effects the design could have detected. Effects smaller than the 80%-power point above cannot be ruled out by the PMData null result.
- Power depends on the model's assumptions (linear effect, the same effect for everyone, the calibrated stress and SE variability). A person-specific or non-linear effect would change it.
- The calibration uses PMData's marginal distributions only; the real within-person stress -> SE slope in PMData was close to zero, which is why the effect size is set by hand on a grid.
- Exploratory follow-up: the effect-size grid was fixed in NEXT_STEPS before results existed, but this analysis itself was not part of the pre-specified plan.

# E14 step 0: calibrated power simulation (run before any LifeSnaps model)

**Revised LifeSnaps replication; current settings and execution provenance are recorded in the run manifest; associations, not causal effects.**

## Setup

- Calibrated on marginals only (no quantity involving tension and SE together), from the primary analysis set of 6 participants (284 eligible nights; night counts per participant as observed): mean SE 87.4, between-person SD 1.93, within-person SD 3.20, lag-1 autocorrelation -0.03; person-level mean tension share resampled from the observed distribution (mean 0.14), answers per day as observed, day-level share lag-1 autocorrelation -0.01 and within-person SD 0.29 matched by the persistence parameters rho = 0.2, kappa = 0.50.
- Test: the pre-specified ridge effect with the one-sided within-person permutation test (alpha 0.05), 3 permutations, 2 simulated studies per beta, the same data seeds for every beta; beta = the SE gain from tension share 0 to 1.

## Result

| effect beta (SE points, share 0 vs 1) | simulated studies | detected | power | CI lo | CI hi | mean estimated effect |
|---|---|---|---|---|---|---|
| 0 | 2 | 0 | 0.00 | 0.00 | 0.66 | -0.664 |
| 0.5 | 2 | 0 | 0.00 | 0.00 | 0.66 | -0.163 |
| 1 | 2 | 0 | 0.00 | 0.00 | 0.66 | 0.339 |
| 2 | 2 | 0 | 0.00 | 0.00 | 0.66 | 1.342 |
| 3 | 2 | 0 | 0.00 | 0.00 | 0.66 | 2.345 |
| 4 | 2 | 0 | 0.00 | 0.00 | 0.66 | 3.349 |
| 6 | 2 | 0 | 0.00 | 0.00 | 0.66 | 5.359 |
| 8 | 2 | 0 | 0.00 | 0.00 | 0.66 | 7.371 |
| 16 | 2 | 0 | 0.00 | 0.00 | 0.66 | 15.426 |

False-positive rate at beta = 0: 0 of 2 (0.00); expected about 0.05 with only 2 studies this is a rough check.

**No effect up to 16 SE points reached 80% power; the bound cannot be set from this grid.**

## Limitations

- This simulation-derived detectability bound is not a smallest scientifically or clinically meaningful effect.
- Real missing days and unequal gaps are not simulated, so the true power is somewhat lower and the bound somewhat optimistic.
- The effect is assumed linear, the same for everyone and acting on the previous day's share only. Associations, not causal effects.

# E8: person-specific stress sensitivity (pmdata)

**Exploratory follow-up (not part of the pre-specified analysis plan).** Descriptive and in-sample (nothing is predicted, so there is no train/test split). It describes associations in these data, not a causal effect of stress on sleep.

## Design

- For each participant, the within-person OLS slope of next-night SE on today's stress (SE points per stress level; negative = more stress goes with lower SE, the expected direction). Days with both values only.
- **Within-person permutation test** (primary, as specified): the person's stress values are shuffled among their own days 10,000 times; two-sided p. **Circular-shift test** (robustness): the stress series is rotated along the calendar (every non-zero shift, exact), which keeps the day-to-day autocorrelation of both series; a plain shuffle ignores that and can be too optimistic when both series drift slowly.
- **Benjamini-Hochberg** across the 6 participants (false-discovery rate 0.05), separately for each test. A BH q below 0.05 is called significant.
- **Stress variation:** the person's SD of stress on the analysed days, the number of levels used and the share of days on the most common level. Participants with SD < 0.5 stress levels are flagged 'low stress variation' (a descriptive threshold fixed before looking at the slopes).
- **Minimum detectable slope:** 2.8 x the slope's standard error (about 80% power at the 5% level, assuming independent errors, so it is optimistic when nights are autocorrelated). Compare it with plausible effects of a few tenths of an SE point per level.

## How much does each person's stress vary?

| participant | days | mean stress | SD | levels used | share on most common level | min | max |
|---|---|---|---|---|---|---|---|
| p02 | 50 | 3.00 | 0.00 | 1 | 1.00 | 3 | 3 |
| p01 | 71 | 3.11 | 0.32 | 2 | 0.89 | 3 | 4 |
| p03 | 22 | 3.14 | 0.35 | 2 | 0.86 | 3 | 4 |
| p06 | 75 | 2.97 | 0.79 | 3 | 0.39 | 2 | 4 |
| p05 | 65 | 3.72 | 0.84 | 5 | 0.48 | 2 | 6 |
| p04 | 64 | 2.86 | 0.97 | 5 | 0.36 | 1 | 6 |

Across participants the stress SD ranges from 0.00 to 0.97 (median 0.57); 3 of 6 are flagged for low stress variation (p01, p02, p03). Their slopes are less precise: the minimum detectable slope ranges from 0.77 to 4.32 SE points per level (median 1.12).

## Results per participant

| participant | stress SD | slope | SE | min. detectable (80%) | p (shuffle) | BH q | p (circular shift) | BH q (circ.) | mixed-model slope | low stress variation |
|---|---|---|---|---|---|---|---|---|---|---|
| p01 | 0.318 | -0.353 | 0.811 | 2.272 | 0.6583 | 1.000 | 0.6750 | 1.000 | -0.012 | yes |
| p02 | 0.000 |  |  |  | 1.0000 | 1.000 | 1.0000 | 1.000 | -0.258 | yes |
| p03 | 0.351 | -0.714 | 1.541 | 4.316 | 0.6040 | 1.000 | 0.6429 | 1.000 | -0.081 | yes |
| p04 | 0.974 | -0.375 | 0.275 | 0.771 | 0.1722 | 1.000 | 0.2250 | 1.000 | -0.379 |  |
| p05 | 0.838 | 0.140 | 0.390 | 1.092 | 0.7137 | 1.000 | 0.6125 | 1.000 | 0.019 |  |
| p06 | 0.788 | -0.002 | 0.399 | 1.117 | 0.9959 | 1.000 | 1.0000 | 1.000 | 0.033 |  |

## Summary

- **Significant after BH (shuffle test): 0 of 6**. Nominal p <= 0.05 before correction: 0 of 6 (about 0.3 expected by chance alone).
- **Significant after BH (circular-shift test): 0 of 6**.
- **Direction:** 4 negative slopes and 1 positive slopes out of 5 (sign test p = 0.38). Among the significant ones: 0 negative, 0 positive.
- **Sensitivity: BH among the 3 participants with adequate stress variation only:** 0 significant.

## Comparison with the mixed model's random slopes

Descriptive random-intercept + random-slope model on all participants (`se_next ~ stress centred on the person's own mean`, in-sample):

- Average slope (fixed effect): -0.113 SE points per stress level.
- Random-slope SD: 0.171 SE points per stress level; the estimate is at the boundary (intercept-slope correlation +1.00 is degenerate): the model finds essentially no between-person spread in slopes.
- Spread of the per-person OLS slopes: SD 0.337, against a typical standard error of 0.827 per person. Heterogeneity test across the 5 people with a slope (Cochran's Q = 1.5, p = 0.82); DerSimonian-Laird estimate of the real between-person SD of slopes: 0.000. The two analyses agree: the person-to-person differences in OLS slopes are no larger than their sampling noise.
- The mixed model's person slopes have SD 0.168 (it shrinks every person towards the average); rank correlation with the OLS slopes 0.80.
- For reference, the pre-specified `mixed_effects` model in E6 (anchored target, random slope on `stress_dev`, refitted in each leave-one-participant-out fold) estimated a random-slope SD of 0.316 SE points per stress level on average (range 0.206 to 0.496). The two are not directly comparable (different target and per-fold refits) but are both small relative to the noise.

## Limitations

- Exploratory and not pre-declared. With 16 people and about 100 days each, a per-person test has little power for the effect sizes in E10 (see the minimum detectable slopes); 'not significant' means not enough evidence for that person, not 'no effect'.
- Naive standard errors and the shuffle test assume exchangeable days. The circular-shift test is the autocorrelation-aware check; where the two disagree, trust the circular-shift result.
- People with almost constant stress cannot show an effect whatever their true sensitivity; their non-significance says nothing about them.
- Slopes describe association in these data; they are not causal effects, and the what-if curves of the main model describe the model, not causation.

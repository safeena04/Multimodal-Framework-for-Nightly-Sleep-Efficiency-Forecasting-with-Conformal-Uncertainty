# E7: does weighting help? (pmdata)

Models: ridge, hgb_monotone, random_forest (ridge and hgb_monotone, plus the best learner from E6: random_forest). Each setting is compared with the same model's unweighted default (expanding personal baseline, no sample weights) on identical participant-held-out folds; 6 held-out participants (1 dataset run(s)). Calibration is off in E7, so AUROC ranks nights by predicted SE.

How to read this. **Main** = the pre-declared settings (half-life H = 7 days, shrinkage k = 7, balanced weights, poor-night lambda in [1.0]). **Sensitivity** = the other H / k values; they show how fragile the result is and are *not* pre-declared. No setting was chosen as a grid winner. MAE diff = setting minus default, negative = better. Holm-adjusted p is computed within each tier for each model (Wilcoxon signed-rank over participants).

## Main result (pre-declared settings)

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.160 |  |  |  |  |  | 0.715 |  | 0.114 | reference |
| ewm_H7 | 2.171 | 0.022 | -0.017 | 0.068 | 0.5625 | 1.0000 | 0.718 | 0.003 | 0.112 | no significant change |
| shrunk_k7 | 2.123 | -0.039 | -0.076 | -0.013 | 0.0312 | 0.1250 | 0.728 | 0.013 | 0.148 | no significant change |
| balanced | 2.179 | 0.017 | -0.007 | 0.049 | 0.5625 | 1.0000 | 0.708 | -0.007 | 0.101 | no significant change |
| poor_nights_lambda1 | 2.196 | 0.051 | -0.062 | 0.131 | 0.4375 | 1.0000 | 0.701 | -0.014 | 0.103 | no significant change |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.227 |  |  |  |  |  | 0.687 |  | 0.083 | reference |
| ewm_H7 | 2.255 | 0.058 | -0.033 | 0.161 | 0.3125 | 1.0000 | 0.690 | 0.003 | 0.064 | no significant change |
| shrunk_k7 | 2.247 | 0.017 | -0.079 | 0.119 | 0.8438 | 1.0000 | 0.721 | 0.034 | 0.073 | no significant change |
| balanced | 2.235 | -0.003 | -0.049 | 0.052 | 1.0000 | 1.0000 | 0.683 | -0.004 | 0.078 | no significant change |
| poor_nights_lambda1 | 2.278 | 0.034 | -0.095 | 0.161 | 0.6875 | 1.0000 | 0.672 | -0.015 | 0.055 | no significant change |

### random_forest

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.075 |  |  |  |  |  | 0.735 |  | 0.169 | reference |
| ewm_H7 | 2.080 | 0.023 | -0.034 | 0.095 | 1.0000 | 1.0000 | 0.748 | 0.013 | 0.164 | no significant change |
| shrunk_k7 | 2.095 | 0.001 | -0.071 | 0.082 | 1.0000 | 1.0000 | 0.756 | 0.021 | 0.191 | no significant change |
| balanced | 2.091 | 0.019 | 0.001 | 0.035 | 0.0938 | 0.3750 | 0.724 | -0.011 | 0.160 | no significant change |
| poor_nights_lambda1 | 2.143 | 0.079 | 0.003 | 0.149 | 0.1562 | 0.4688 | 0.746 | 0.011 | 0.149 | no significant change |

## Sensitivity grid

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.160 |  |  |  |  |  | 0.715 |  | 0.114 | reference |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.227 |  |  |  |  |  | 0.687 |  | 0.083 | reference |

### random_forest

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.075 |  |  |  |  |  | 0.735 |  | 0.169 | reference |

## In plain words

- Settings that significantly lowered MAE (main tier): none.
- Settings that significantly raised MAE (main tier): none.
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

## Limitations and notes

- Sensitivity-grid results must not be reported as pre-declared; if a grid value looks better than the main setting, that is a hypothesis for new data, not a finding.
- Calibration (conformal intervals) is off in E7 to keep the runtime reasonable; coverage is therefore not reported.
- Settings are varied one at a time against the default; combinations (e.g. EWM + poor-night weights) are not tested.
- What-if curves and importances describe the model, not a causal effect of stress on sleep.

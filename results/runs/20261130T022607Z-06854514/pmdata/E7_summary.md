# E7: does weighting help? (pmdata)

Models: ridge, hgb_monotone (ridge and hgb_monotone, plus the best learner from E6: ridge). Each setting is compared with the same model's unweighted default (expanding personal baseline, no sample weights) on identical participant-held-out folds; 16 held-out participants (1 dataset run(s)). Calibration is off in E7, so AUROC ranks nights by predicted SE.

How to read this. **Main** = the pre-declared settings (half-life H = 7 days, shrinkage k = 7, balanced weights, poor-night lambda in [1.0, 2.0]). **Sensitivity** = the other H / k values; they show how fragile the result is and are *not* pre-declared. No setting was chosen as a grid winner. MAE diff = setting minus default, negative = better. Holm-adjusted p is computed within each tier for each model (Wilcoxon signed-rank over participants).

## Main result (pre-declared settings)

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.150 |  |  |  |  |  | 0.795 |  | 0.289 | reference |
| ewm_H7 | 2.164 | 0.022 | -0.002 | 0.045 | 0.1297 | 0.3892 | 0.805 | 0.009 | 0.291 | no significant change |
| shrunk_k7 | 2.155 | -0.001 | -0.029 | 0.032 | 0.4954 | 0.9908 | 0.797 | 0.001 | 0.286 | no significant change |
| balanced | 2.144 | -0.000 | -0.011 | 0.012 | 0.7820 | 0.9908 | 0.796 | 0.001 | 0.291 | no significant change |
| poor_nights_lambda1 | 2.245 | 0.114 | 0.064 | 0.186 | 0.0002 | 0.0006 | 0.793 | -0.002 | 0.256 | hurt |
| poor_nights_lambda2 | 2.366 | 0.248 | 0.170 | 0.362 | 0.0000 | 0.0002 | 0.791 | -0.004 | 0.200 | hurt |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.219 |  |  |  |  |  | 0.774 |  | 0.249 | reference |
| ewm_H7 | 2.224 | -0.015 | -0.114 | 0.064 | 0.6685 | 1.0000 | 0.794 | 0.019 | 0.256 | no significant change |
| shrunk_k7 | 2.254 | -0.001 | -0.085 | 0.086 | 0.7057 | 1.0000 | 0.785 | 0.011 | 0.224 | no significant change |
| balanced | 2.217 | -0.008 | -0.046 | 0.030 | 0.8209 | 1.0000 | 0.771 | -0.003 | 0.247 | no significant change |
| poor_nights_lambda1 | 2.333 | 0.163 | 0.083 | 0.273 | 0.0010 | 0.0040 | 0.771 | -0.003 | 0.211 | hurt |
| poor_nights_lambda2 | 2.429 | 0.322 | 0.174 | 0.552 | 0.0001 | 0.0003 | 0.767 | -0.007 | 0.165 | hurt |

## Sensitivity grid

### ridge

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.150 |  |  |  |  |  | 0.795 |  | 0.289 | reference |
| ewm_H3 | 2.209 | 0.059 | 0.028 | 0.092 | 0.0027 | 0.0134 | 0.798 | 0.003 | 0.268 | hurt |
| ewm_H14 | 2.152 | 0.010 | -0.010 | 0.032 | 0.5966 | 1.0000 | 0.805 | 0.010 | 0.295 | no significant change |
| ewm_H30 | 2.146 | 0.001 | -0.015 | 0.017 | 0.7436 | 1.0000 | 0.803 | 0.008 | 0.295 | no significant change |
| shrunk_k3 | 2.148 | -0.007 | -0.025 | 0.014 | 0.1928 | 0.7712 | 0.796 | 0.001 | 0.292 | no significant change |
| shrunk_k14 | 2.169 | 0.010 | -0.028 | 0.060 | 0.8603 | 1.0000 | 0.794 | -0.001 | 0.277 | no significant change |

### hgb_monotone

| setting | MAE | MAE diff | CI lo | CI hi | Wilcoxon p | Holm p | AUROC SE<85 | AUROC diff | R2 | result |
|---|---|---|---|---|---|---|---|---|---|---|
| default | 2.219 |  |  |  |  |  | 0.774 |  | 0.249 | reference |
| ewm_H3 | 2.337 | 0.083 | -0.004 | 0.163 | 0.0934 | 0.4672 | 0.755 | -0.019 | 0.195 | no significant change |
| ewm_H14 | 2.205 | -0.014 | -0.076 | 0.044 | 0.7436 | 1.0000 | 0.793 | 0.019 | 0.261 | no significant change |
| ewm_H30 | 2.240 | 0.051 | -0.006 | 0.133 | 0.2522 | 1.0000 | 0.778 | 0.004 | 0.253 | no significant change |
| shrunk_k3 | 2.232 | -0.023 | -0.096 | 0.038 | 0.5282 | 1.0000 | 0.780 | 0.005 | 0.240 | no significant change |
| shrunk_k14 | 2.251 | 0.012 | -0.066 | 0.092 | 0.9799 | 1.0000 | 0.781 | 0.006 | 0.221 | no significant change |

## In plain words

- Settings that significantly lowered MAE (main tier): none.
- Settings that significantly raised MAE (main tier): ridge / poor_nights_lambda1 (+0.114, Holm p = 0.0006); ridge / poor_nights_lambda2 (+0.248, Holm p = 0.0002); hgb_monotone / poor_nights_lambda1 (+0.163, Holm p = 0.0040); hgb_monotone / poor_nights_lambda2 (+0.322, Holm p = 0.0003).
- Poor-night weights are expected to raise AUROC for SE < 85 and may cost MAE; both are in the tables. AUROC has no significance test here, so treat AUROC differences as descriptive.

## Limitations and notes

- Sensitivity-grid results must not be reported as pre-declared; if a grid value looks better than the main setting, that is a hypothesis for new data, not a finding.
- Calibration (conformal intervals) is off in E7 to keep the runtime reasonable; coverage is therefore not reported.
- Settings are varied one at a time against the default; combinations (e.g. EWM + poor-night weights) are not tested.
- What-if curves and importances describe the model, not a causal effect of stress on sleep.

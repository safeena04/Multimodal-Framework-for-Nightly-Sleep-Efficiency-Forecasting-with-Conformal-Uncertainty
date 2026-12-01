# Multi-Model Comparative Study (Frozen LifeSnaps 3-Modality Cohort)

## Executive Summary
- **Cohort:** 54 participants, 3,297 nights (identical LOPO folds).
- **Reference Anchor (`baseline`):** Equal-participant MAE = **2.4294** (± 0.6889), Pooled MAE = **2.3784**.
- **Best Overall `(model, feature_set)`:** `ensemble_diverse` on `baseline_only` with Equal-Participant MAE = **2.3935** ($\Delta$MAE = -0.0359, Win Rate = 64.8%, Holm $p$ = 0.02095).
- **Best on All 3 Modalities:** `ensemble_diverse` (Equal-Participant MAE = **2.4147**, 90% Conformal Coverage = 0.889, Poor-Night AUROC = 0.6774).

## Leaderboard on `all_3_modalities`

| Rank | Model | Eq. Part. MAE (± SD) | Pooled MAE | RMSE | $R^2$ | $\Delta$MAE vs Base | Win Rate | Holm $p$ | AUROC | 90% Cov (Width) | Fit (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `ensemble_diverse` | 2.4147 (±0.64) | 2.3710 | 3.2047 | 0.1265 | -0.0147 | 57.4% | 0.9623 | 0.6774 | 0.889 (9.46) | 907.0 |
| 2 | `hgb_l1` | 2.4187 (±0.64) | 2.3796 | 3.2201 | 0.1180 | -0.0107 | 57.4% | 1 | 0.6744 | 0.891 (9.64) | 438.2 |
| 3 | `elasticnet` | 2.4227 (±0.63) | 2.3769 | 3.2013 | 0.1283 | -0.0067 | 57.4% | 1 | 0.6778 | 0.896 (9.62) | 946.3 |
| 4 | `gbr_huber` | 2.4231 (±0.62) | 2.3861 | 3.2151 | 0.1208 | -0.0063 | 57.4% | 1 | 0.6734 | 0.891 (9.56) | 2118.7 |
| 5 | `huber` | 2.4291 (±0.62) | 2.3850 | 3.2159 | 0.1203 | -0.0003 | 46.3% | 1 | 0.6711 | 0.893 (9.68) | 154.4 |
| 6 | `baseline` | 2.4294 (±0.69) | 2.3784 | 3.2363 | 0.1091 | +0.0000 | 0.0% | 1 | 0.6775 | 0.887 (9.41) | 0.7 |
| 7 | `rf` | 2.4337 (±0.67) | 2.3861 | 3.2280 | 0.1137 | +0.0043 | 51.9% | 1 | 0.6749 | 0.887 (9.36) | 314.4 |
| 8 | `ridge` | 2.4473 (±0.60) | 2.4028 | 3.2161 | 0.1202 | +0.0179 | 44.4% | 1 | 0.6713 | 0.899 (9.77) | 43.1 |
| 9 | `mlp` | 2.4956 (±0.67) | 2.4424 | 3.2809 | 0.0844 | +0.0662 | 37.0% | 0.01527 | 0.6576 | 0.899 (9.98) | 1010.9 |

## Modality Ablation ($\Delta$ Equal-Participant MAE vs. Baseline)

| Model | `baseline_only` | `subjective` | `behavioral` | `physiological` | `all_3_modalities` |
|---|---:|---:|---:|---:|---:|
| `baseline` | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| `ridge` | -0.0114 | -0.0069 | -0.0010 | +0.0018 | +0.0179 |
| `huber` | -0.0193 | -0.0155 | -0.0114 | -0.0107 | -0.0003 |
| `elasticnet` | -0.0138 | -0.0107 | -0.0099 | -0.0075 | -0.0067 |
| `rf` | -0.0201 | -0.0197 | +0.0011 | -0.0130 | +0.0043 |
| `hgb_l1` | -0.0316 | -0.0257 | -0.0139 | -0.0207 | -0.0107 |
| `gbr_huber` | -0.0285 | -0.0291 | -0.0102 | -0.0128 | -0.0063 |
| `mlp` | -0.0222 | -0.0320 | +0.0259 | -0.0009 | +0.0662 |
| `ensemble_diverse` | -0.0359 | -0.0323 | -0.0200 | -0.0256 | -0.0147 |

## OOF SHAP Modality-Block Attribution (`all_3_modalities`)

| Model | Subjective | Behavioral | Physiological |
|---|---:|---:|---:|
| `hgb_l1` | 0.0454 | 0.1329 | 0.1846 |
| `huber` | 0.0805 | 0.1738 | 0.1964 |

## Figures
1. ![Model Leaderboard](figures/fig1_model_leaderboard.png)
2. ![Modality Ablation Heatmap](figures/fig2_modality_ablation_heatmap.png)
3. ![Participant Heterogeneity](figures/fig3_participant_heterogeneity.png)
4. ![Calibration and ROC](figures/fig4_calibration_and_roc.png)
5. ![SHAP Modality Blocks](figures/fig5_shap_modality_blocks.png)

## Methodological Note
All 9 models are evaluated on identical 54-fold leave-one-participant-out (LOPO) splits. Personal sleep-efficiency baselines (`se_baseline`) are computed strictly from past nights (`d-1` and earlier), and missing-baseline fallbacks use the training-fold mean `y`. Imputers, scalers, ElasticNetCV hyperparameters, conformal calibration quantiles (participant-split 5-fold inside each training fold), and SHAP backgrounds are fitted strictly within each training fold without touching the held-out participant.

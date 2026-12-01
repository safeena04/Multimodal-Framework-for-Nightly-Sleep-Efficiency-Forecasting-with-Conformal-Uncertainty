# Stress2Sleep

The persistent three-modality forecasting dashboard, API, upload formats, and Docker launch instructions are documented in [PRODUCTION_APP.md](PRODUCTION_APP.md). Research experiments retain their separate versioned outputs.

Forecast **tonight's sleep efficiency** (SE = minutes asleep ÷ time in bed × 100) from **today's stress**, using only what is known before bedtime.

- Base paper: Gan, Dao & Zettsu, *Monitoring and Improving Personalized Sleep Quality from Long-Term Lifelogs*, IEEE BigData 2022 ([arXiv:2211.12778](https://arxiv.org/abs/2211.12778)).
- Real data: **PMData** (16 people, ~5 months) — only `wellness.csv` + `sleep.json` per person are needed, not the full 3.25 GB.
- Synthetic data: a physiology-informed structural causal model with **known ground truth**.

## What is new compared with the base paper

| # | Contribution | Where in the code |
|---|---|---|
| C1 | Strict "today → tonight" timeline; target is never an input; leakage unit tests | `app/features.py`, `tests/test_features.py` |
| C2 | Person-relative stress (deviation from one's own past mean, z-score, 3-day load, high-stress streak) and a baseline-anchored target | `app/features.py`, `app/modeling.py` |
| C3 | Monotone gradient boosting: more stress can never raise predicted SE; monotonicity-violation rate as a metric | `app/modeling.py`, `app/evaluation.py` |
| C4 | Synthetic SCM (stress → arousal → latency/WASO → SE) for effect recovery, null control, power analysis, augmentation (calibrated on training folds only) and a permutation test | `app/data/synthetic.py`, `scripts/run_experiments.py` |
| C5 | 90% cross-conformal intervals, P(SE < 85%), and a what-if curve over stress levels | `app/modeling.py`, `app/explain.py` |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                         # 19 tests, ~10 s

# Synthetic experiments (no download needed), ~15-20 min on a laptop
python scripts/run_experiments.py           # or: --only E1 E2
# Results: results/synthetic/E1_benchmark.csv ... E5_permutation_test.csv

# API
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

## Real data (PMData)

```bash
python scripts/download_pmdata.py           # 32 small files -> data/raw/pmdata/pXX/...
python scripts/run_experiments.py --source pmdata
```

Then in the API: `POST /train` with `{"source": "pmdata"}`.

Layout expected (download by hand from https://datasets.simula.no/pmdata if the script cannot reach the mirror):

```
data/raw/pmdata/p01/pmsys/wellness.csv
data/raw/pmdata/p01/fitbit/sleep.json
...
```

**Check the stress direction.** PMSys follows the McLean wellness scale (1 = highly stressed, 5 = very relaxed); the loader flips it so that internally 5 = highly stressed. It logs the correlation between raw stress and mood as a check. If your copy already uses 5 = highly stressed, set `S2S_PMDATA_STRESS_HIGHER_IS_RELAXED=false`.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status and loaded-model summary |
| GET | `/dataset/info` | Whether PMData files are present, with counts and SE statistics |
| POST | `/synthetic/generate` | Generate an SCM dataset (set `effect_scale: 0` for a null control) |
| POST | `/train` | Train + evaluate (leave-one-participant-out, temporal split, baselines) and save the model |
| GET | `/metrics` | Last training report (includes `ensemble_weights` when `kind` is `ensemble`) |
| GET | `/models/compare?source=synthetic\|pmdata` | Saved E6 five-model comparison table and verdict; 404 until `python scripts/run_experiments.py [--source pmdata] --only E6` has been run |
| POST | `/predict` | Tonight's SE, 90% interval, P(SE < 85%) from a short daily history |
| POST | `/what-if` | Predicted SE for stress 1–5 today, gain if stress were one level lower |

Example:

```bash
curl -X POST localhost:8000/train -H "Content-Type: application/json" \
     -d '{"source":"synthetic","kind":"hgb_monotone","feature_set":"stress_baseline"}'

curl -X POST localhost:8000/what-if -H "Content-Type: application/json" -d '{
  "history": [
    {"date": "2024-03-01", "stress": 2, "se_last_night": 91},
    {"date": "2024-03-02", "stress": 3, "se_last_night": 90},
    {"date": "2024-03-03", "stress": 4, "se_last_night": 88}
  ]}'
```

`stress` is 1 (very relaxed) … 5 (highly stressed). The last entry is today.

`/train` options: `kind` is one of `ridge`, `mixed_effects`, `random_forest`, `hgb_monotone` (default), `mlp`, `ensemble` (stacks those five; slow with `evaluate: true`), plus `hgb` (unconstrained ablation) and `mixed_effects_anchored` (post-hoc variant of `mixed_effects`). `baseline_mode` (`expanding`, `ewm`, `shrunk`) chooses the personal-baseline weighting, and `sample_weighting` (`none`, `balanced`, `poor_nights` with `poor_weight`) the training-row weights; weights are not applied to the mixed-effects models. What-if curves and importances describe the model, not a causal effect of stress on sleep.

## Evaluation protocol

- **Participant-held-out**: true leave-one-participant-out (one fold per person, `GroupKFold` with `n_splits` = number of participants); only the E3 sample-size sweep caps the folds at 8. Inner calibration/stacking folds are 5-fold over the training participants. Synthetic augmentation is generated from training folds only.
- **Temporal**: per person, first 70% of days train, last 30% test.
- Metrics: MAE, RMSE, R², AUROC for SE < 85%, 90% interval coverage and width, monotonicity-violation rate, and (synthetic only) error of the estimated stress effect against the true counterfactual effect.

## Important caveats

- Synthetic results show the pipeline behaves correctly; they are **not** evidence about real people. Report PMData results separately.
- A monotone model reports a small positive "stress effect" even when there is none (E2/E5). Judge the effect with the permutation test (E5), not with the what-if curve alone.
- The what-if curve describes the model, not a causal guarantee for a person.

## Project structure

```
app/
  config.py            settings (override with S2S_* environment variables)
  data/pmdata_loader.py  wellness.csv + sleep.json -> nightly table
  data/synthetic.py    structural causal model, calibration to real data
  features.py          leakage-safe features + what-if recomputation
  modeling.py          baselines, ridge, (monotone) boosting, conformal intervals
  evaluation.py        CV, metrics, permutation test, importances
  explain.py           what-if report
  pipeline.py          load -> features -> train -> report
  schemas.py, main.py  FastAPI
scripts/download_pmdata.py, scripts/run_experiments.py
tests/                 features/leakage, models/SCM, PMData loader (mock files), API
```


## Reproducible versioned runs (post-audit protocol)

Validated environment: **Python 3.11.9 on Windows**. `requirements.txt` pins the
exact tested runtime and transitive dependency versions. Install into a clean
virtual environment with `python -m pip install -r requirements.txt`.

```powershell
# Full pipeline for every requested available dataset, in dependency order:
.\venv\Scripts\python.exe -B scripts/run_all.py
# Regenerate the affected real-data analyses only:
.\venv\Scripts\python.exe -B scripts/run_all.py --sources pmdata lifesnaps
# Inspect the plan without running it:
.\venv\Scripts\python.exe -B scripts/run_all.py --dry-run --sources pmdata lifesnaps
# Resume an interrupted run, using its original source snapshot and settings:
.\venv\Scripts\python.exe -B scripts/run_all.py --resume results/runs/<run-id>
```

Each run writes under `results/runs/<UTC timestamp>-<commit>/`. Its manifest records
the commit **and dirty working-tree source hashes**, an executable source snapshot,
Python/package versions, seed rules, dataset SHA-256 hashes, row counts, commands,
settings, stage status, logs, and output hashes. Workers execute the snapshot,
not changing workspace files. Completed-stage outputs are verified before resume;
changed data, packages, or snapshot files require a new run. Only the requested
sources are used; missing MMASH data is explicitly recorded as an omission.
PMData and LifeSnaps inputs are required when requested. Set `S2S_PMDATA_DIR`,
`S2S_LIFESNAPS_DIR`, or `S2S_MMASH_DIR` to explicit raw-data locations.

Defaults: 199 circular shifts, 2,000 refit-bootstrap draws, 20 PMData power studies
per effect, 40 LifeSnaps power studies per effect, 6 compute workers and at most 2
independent stages at once. Full power simulations and nested ensemble calibration
are computationally expensive. `--n-perm`, `--n-boot`, `--pm-sims`, `--life-sims`,
`--jobs`, and `--stage-workers` make these choices explicit and recorded.
`--profile smoke` uses reduced counts and labels outputs **not publication results**.
`--stages inventory` runs only input verification and row counts, marking the run
partial. Full defaults include fresh synthetic E1-E7 controls; selecting only real
data never substitutes historical synthetic or MMASH results into the summary.

LifeSnaps no longer reads `NEXT_STEPS.md` as configuration. The documented default
for `scripts/run_lifesnaps.py --stage models` is the simulation-derived `bound` in
`E14_power_bound.json` from the same output directory. `--bound FLOAT` (or the
runner's `--life-bound FLOAT`) explicitly overrides that value. E12 uses the current
E10 power grid. Both are **simulation-derived detectability bounds**, not smallest
scientifically or clinically meaningful effects. Current summaries are generated
only from the chosen run's artifacts; historical numbers belong in
`results/ARCHIVE_HISTORICAL.md` and archived result folders.

Add `--publish-current` to a complete full run (or its resume command) to publish
`results/FINAL_SUMMARY.md`, dataset aliases, and a matching API model/report.
Publication moves previous artifacts into `results/archive/<run-id>/` and preserves
the previous summary in `results/ARCHIVE_HISTORICAL.md`. Partial and smoke runs
cannot be published as current results.

Smoke runs also use deterministic six-person cohorts and placeholder bounds of
1.0 SE points when low permutation counts cannot identify a power bound. These
placeholders test orchestration only and cannot be published as evidence. The
ridge contrast engine uses array-based preprocessing validated numerically against
the original sklearn/DataFrame estimator; seeds, folds, ridge penalty, clipping,
and permutation transformations are unchanged.

Power stages checkpoint each completed simulation atomically. Resume reuses only
identical function inputs and source hashes, preserving original task order.
Non-ridge permutation fits run in parallel (`S2S_PERM_N_JOBS`, set by the runner's
`--jobs`); shifts are drawn serially in the original seed order. Effect-only CV
omits unused predictions and metrics, with numerical regression tests against the
full evaluator. Ridge power studies parallelize across studies, avoiding nested
permutation worker pools.
Independent outer CV folds also use the recorded worker count
(`S2S_CV_N_JOBS`), with results assembled in the original fold order; inner
calibration and augmentation remain inside their respective training folds.

## LifeSnaps three-modality forecasting benchmark

```powershell
.\venv\Scripts\python.exe -B scripts/run_multimodal_ablation.py --jobs 8
.\venv\Scripts\python.exe -B scripts/run_multimodal_ablation.py --profile smoke --jobs 2
.\venv\Scripts\python.exe -B scripts/run_multimodal_ablation.py --resume results/runs/<multimodal-run-id>
```

The full benchmark uses 2,000 paired participant-cluster refit draws and 199
calendar circular shifts per comparison. Each run has an immutable executed
source snapshot, dataset/package hashes, explicit settings/seeds, frozen LOPO
folds, quality counts, task checkpoints, and output hashes. It writes a new
versioned directory and does not replace the preceding paper summary or model.
Smoke runs use four participants and reduced counts and are labelled accordingly.

LifeSnaps feature sets are registered separately in
`app.features.MULTIMODAL_FEATURE_SETS`: `baseline_only`, `subjective`,
`behavioral`, `physiological`, and `all_3_modalities`. The frozen cohort requires
an eligible sleep outcome, at least one past eligible night, and at least 20
eligible prediction nights per participant; missing modality values never
change the cohort or outer folds. Complete calendars are constructed first.
For target night ending D, intraday inputs come from D-1 (activity hours 0–19;
HR and tension hours 9–19), and daily summaries from D-2. No minimum hourly
coverage filter is applied: partial observed sums retain their coverage features.
Hour-0 activity is valid; hour-0 daily HR-zone totals are excluded. Temperature,
SCL and Fitbit composite scores are excluded from primary inputs. Locked zero
physiology and non-wear sedentary rules are applied before lagging.

Point learners are Ridge (alpha=1), RF (64 trees, depth 6, minimum leaf 20,
max_features=sqrt, max_samples=min(1024, n_train)), and their **fixed 50/50 ensemble**, which differs from the
legacy five-member stress ensemble. All imputers/scalers are training-fold
local; no weights or hyperparameters are selected on held-out participants.
Forecasts are unbounded regressions anchored on personal sleep history.
The benchmark's tree factory bypasses generic estimator cloning overhead while
retaining stock sklearn tree construction, bootstrap indices and random seeds;
exact tree-array and prediction equivalence is checked against pinned sklearn.
Refit draws train both comparator and modality pipelines on participant
trajectory copies, holding all copies of a person out together; member and
baseline fits are reused exactly across related contrasts. Negative MAE delta
favours the modality. Both pooled and equal-participant deltas have 90% refit
intervals. Equal-participant improvement is the primary permutation statistic;
Holm adjustment covers nine primary single-modality tests; the three secondary
all-three omnibus tests form a separate family. At 199 permutations, pooling
all 12 would make Holm rejection impossible (minimum adjusted p=0.06).
Null blocks move
jointly on complete calendars; targets/history/folds stay fixed. The unchanged
baseline training data permit exact reuse of its original fits in null tests.

OOF SHAP explains every held-out row of the all-three model for all three
learners, with training-only backgrounds and an explicit history-offset
contribution. Signed feature SHAP is grouped before absolute aggregation;
ensemble signed contributions are averaged before taking magnitudes.
Attributions describe models, not causal effects. LifeSnaps' lack of actual
sleep-start timestamps limits timing claims to the operational forecast cutoff.
PMData retains its existing loading/downloads and contributes fresh
history/subjective point forecasts as a separate reference; the multimodal
2,000-draw/199-shift inference is LifeSnaps only.

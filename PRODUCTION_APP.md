# Personal forecasting application

Run from the repository root with Python 3.11 and the exact pinned dependencies:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The first forecast uses the configured population prior, explicitly labelled uncalibrated. Use **Profile & model settings → Train LifeSnaps model** to train from the local daily/hourly CSVs, or POST `{"source":"lifesnaps_multimodal","kind":"ridge"}` to `/train`. Ridge, random_forest and ensemble and all five modality feature sets are supported. Existing synthetic and PMData training/inference remain available. There is one active model, so switching to a legacy model makes multimodal forecasts use the labelled population prior until a multimodal model is activated again.

For Docker (requires a running daemon):

```powershell
Copy-Item .env.example .env
docker compose up --build -d
```

Named volumes persist SQLite, immutable models and application results. Local `data/raw` is mounted read-only. Existing research results and `results/runs` are neither mounted nor copied into the image. Container-local paths in `.env.example` apply inside Docker; set local filesystem paths in the shell for local runs. Compose maps its documented subset of variables explicitly; add other overrides under `environment` when needed. The runtime uses UID/GID 10001 and a standard-library health check.

## API

| Endpoint | Purpose |
|---|---|
| GET `/`, `/health` | Dashboard and active model/version health |
| POST `/train` | Train and atomically activate a versioned model/report bundle |
| GET `/metrics` | Report read from that same active bundle |
| POST `/predict` | Forecast from stored history plus optional observations; records an issued prediction |
| POST `/what-if` | Simulate stress/activity changes without saving observations or predictions |
| POST `/log/evening` | Save check-in and optional wearable values, then issue a forecast |
| POST `/log/morning` | Record actual SE against the **forecast evening date** |
| GET `/monitoring/{user_id}` | Latest issued-before-outcome forecasts: rolling MAE, coverage, drift |
| POST `/ingest/wearable` | Raw JSON/CSV upload, validated local-time aggregation and persistence |

Full schemas and legacy endpoints are in `/docs`. New inference uses `user_id`, `timezone` (IANA, immutable for each profile), and `date` (forecast evening, defaults to today in that timezone). Optional `subjective`, `behavioral`, `physiological` objects are accepted. `observed_at` and wearable `window_end` require explicit UTC offsets. Daily summary metrics require `summary_date` equal to the preceding day. Actual outcomes on forecast date d are excluded when predicting d; earlier completed outcomes build the expanding history.

The LifeSnaps serving model uses a dedicated participant-held-out calibration set, never refitted into the training set. Training medians, explicit missingness indicators, scaling and SHAP background come only from training participants. Missing-modality calibration residuals and conservative guard bands widen intervals; fewer than seven nights also widen intervals and blend toward the training population prior. These are nominal 90% split-calibration intervals: dependent repeated nights and questionnaire/domain transfer prevent a prospective guarantee. Reported calibration MAE is a calibration diagnostic, **not an independent test score**. The research LOPO benchmark remains separate and unchanged.

Prefer `tension_share` (0–1) matching LifeSnaps tense/anxious answers. Stress 1–5 maps to `(stress-1)/4` only as an explicit questionnaire proxy. Mood/fatigue are journal fields, not trained model inputs. Active minutes are lagged daily totals, not same-day totals. All-three-block local Shapley contributions use a training-only background with personal history fixed; they sum to the deployed prediction minus its expected value and are not causal effects. Poor-night risk is an empirical signed-residual estimate (or an explicitly configured normal assumption before training), not a separately validated probability model.

## Upload formats and timing

POST raw file bytes to `/ingest/wearable?user_id=me&date=2026-11-29&timezone=Europe/Oslo&format=json`. CSV uses the same canonical columns and `format=csv`:

```json
{"records":[
  {"kind":"steps","timestamp":"2026-11-29T19:00:00+01:00","value":1200},
  {"kind":"distance","timestamp":"2026-11-29T19:00:00+01:00","value":0.8,"unit":"km"},
  {"kind":"bpm","timestamp":"2026-11-29T19:00:00+01:00","value":72},
  {"kind":"daily_summary","date":"2026-11-28","resting_hr":58,"rmssd":32,"active_mins":75}
]}
```

Also accepts wide timestamp/steps/calories/distance/bpm CSVs, Fitbit intraday API response objects, Fitbit HR takeout arrays (`dateTime`, `value.bpm`), and Health Connect record arrays (`StepsRecord` count/startTime/endTime, `DistanceRecord` length.inMeters, `TotalCaloriesBurnedRecord` energy.inKilocalories, `HeartRateRecord` samples). A single-metric Fitbit takeout array can specify `kind=steps` (or calories/distance/bpm). Local naive timestamps use the registered timezone; ambiguous/nonexistent DST times require an explicit offset. Different timestamps cannot conflict or overlap activity intervals. Exact duplicates collapse. Upload incremental non-overlapping samples together in one file: each upload replaces the included metric's daily aggregate, rather than accumulating across files, preventing replay double-counting.

Activity includes hours 0–19; BPM includes 9–19. Interval records must end strictly before 20:00 (the final interval ending exactly at 20:00 is conservatively excluded). Date-only and full-day activity values are rejected. Unknown types and post-cutoff samples are counted and excluded; an upload containing no eligible records returns 422. Daily summaries must be earlier than d; only d−1 is consumed as the lagged feature. rmssd/nremhr/breathing-rate zeros become missing; sedentary=1440 is missing when daily steps and BPM are both absent. Distance is stored in metres, calories in kcal. Fitbit intraday distance responses must be metric; the scaffold explicitly requests `en_GB`. Bare canonical distance values default to metres. HR statistics use per-hour means; coverage counts observed hours. HR-zone daily totals, temperature, skin conductance and Fitbit composite stress/sleep scores are excluded.

## Operations and limitations

`S2S_DB_PATH` controls SQLite (default `data/stress2sleep.db`). Each write uses a short transaction with WAL and foreign keys. Models and reports are written together to an immutable temp/rename bundle before one DB transaction activates that version. A failed write or activation leaves the previous version active. Readers open that exact bundle; research compatibility aliases are not used by the API. Back up SQLite using its online-backup mechanism (or stop writers before copying DB/WAL), together with `models/versions`. Model joblib files are trusted server artifacts; never accept untrusted model uploads.

This is a **single-owner deployment**, not multi-tenant account management. Set `S2S_API_KEY` to a long random secret and use HTTPS before exposing the API beyond localhost. The UI keeps that key in session storage. IDs are profile selectors, not authorization boundaries. Cross-origin writes are refused; default Compose publishing binds localhost. Encryption, federated login, rate limiting, retention/deletion policy and clinical validation are deployment-specific follow-up work.

Monitoring uses the latest prediction issued before the outcome's **first** recording time; subsequent uploads cannot retroactively qualify a prediction. With at least five scored nights, it flags coverage below 75% or MAE exceeding both 1.5× and +1 point over the preceding monitoring window. Coverage and drift currently aggregate issued model versions; consult stored `model_version` when investigating a model update.

Fitbit OAuth authorization-code/PKCE, state validation, token refresh and intraday fetching are scaffolded in `app/connectors/fitbit.py`; tokens stay with the integrating caller. The [official Fitbit notice](https://dev.fitbit.com/build/reference/web-api/developer-guide/authorization/) states that the legacy API shut down on October 30, 2026. Remote calls are disabled unless `FITBIT_ALLOW_LEGACY=true` for a compatible migration/test service. Working JSON/CSV uploads require no cloud credentials. A live [Google Health migration](https://developers.google.com/health/migration/data-access) connector is not implemented.

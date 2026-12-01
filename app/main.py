"""Stress2Sleep API: forecast tonight's sleep efficiency from today's stress.

Run:  uvicorn app.main:app --reload     then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
from typing import Literal
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import re
import secrets
from urllib.parse import urlsplit

import pandas as pd
from fastapi import FastAPI, APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config, registry
from app.data import pmdata_loader
from app.data.synthetic import SCMConfig, generate
from app.explain import what_if_report
from app.features import build_features
from app.pipeline import load_daily, train_and_report
from app.schemas import PredictRequest, PredictResponse, SyntheticRequest, TrainRequest, WhatIfRequest, EveningLog, MorningLog
from app import api_runtime as runtime
from app.serving import ServingModel, monitoring
from app.connectors.fitbit import parse_export

logging.basicConfig(level=logging.INFO)

router = APIRouter()


def _active(request):
    return registry.load_active(runtime.database(request.app))


def _require_model(request):
    active = _active(request)
    if active is None:
        raise HTTPException(409, "No trained model yet. POST /train first.")
    return active[0]


def _history_to_features(req: PredictRequest) -> pd.DataFrame:
    rows = [
        {
            "participant_id": "api_user",
            "date": pd.Timestamp(d.date),
            "stress": d.stress,
            "mood": d.mood,
            "fatigue": d.fatigue,
            "soreness": d.soreness,
            "readiness": d.readiness,
            "se_prev": d.se_last_night,
            "se_next": None,
        }
        for d in req.history
    ]
    daily = pd.DataFrame(rows)
    for c in ["mood", "fatigue", "soreness", "readiness", "se_prev", "se_next"]:
        daily[c] = pd.to_numeric(daily[c], errors="coerce")
    feats = build_features(daily)
    return feats[feats["date"] == feats["date"].max()].reset_index(drop=True)


@router.get("/health")
def health(request: Request):
    active = _active(request)
    return {"status": "ok", "model_loaded": active is not None,
            "model": active[0].summary() if active else None,
            "model_version": active[2] if active else None}


@router.get("/dataset/info")
def dataset_info():
    """Summary of the PMData files found on disk (if any)."""
    try:
        daily = pmdata_loader.load_pmdata()
    except FileNotFoundError as e:
        return {"pmdata_available": False, "detail": str(e), "expected_dir": str(config.RAW_PMDATA_DIR)}
    return {"pmdata_available": True, **pmdata_loader.describe(daily)}


@router.post("/synthetic/generate")
def synthetic_generate(req: SyntheticRequest):
    cfg = SCMConfig(n_participants=req.n_participants, n_days=req.n_days, effect_scale=req.effect_scale,
                    effect_shape=req.effect_shape, seed=req.seed)
    daily = generate(cfg)
    out = {"config": cfg.to_dict(), **pmdata_loader.describe(daily),
           "true_mean_gain_if_stress_minus1": round(float(daily["true_gain_minus1"].mean()), 3),
           "preview": json.loads(daily.head(5).round(dict.fromkeys(daily.select_dtypes("number").columns, 2))
                                 .to_json(orient="records", date_format="iso"))}
    if req.save_csv:
        path = config.PROCESSED_DIR / f"synthetic_seed{req.seed}.csv"
        daily.to_csv(path, index=False)
        out["saved_to"] = str(path)
    return out


@router.post("/train")
def train(req: TrainRequest, request: Request):
    scm = None
    if req.source == "synthetic":
        s = req.synthetic or SyntheticRequest()
        scm = SCMConfig(n_participants=s.n_participants, n_days=s.n_days, effect_scale=s.effect_scale,
                        effect_shape=s.effect_shape, seed=s.seed)
    try:
        daily = load_daily(req.source, scm)
        model, report = train_and_report(daily, req.kind, req.feature_set, req.evaluate,
                                         req.augment_ratio, req.source, req.baseline_mode,
                                         req.sample_weighting, req.poor_weight)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return registry.save(model, report, database=runtime.database(request.app),
                         models_dir=request.app.state.models_dir, compatibility=False)


@router.get("/metrics")
def metrics(request: Request):
    active = _active(request)
    rep = active[1] if active else None
    if rep is None:
        raise HTTPException(404, "No training report yet. POST /train first.")
    return rep


def _verdict_line(summary_md: str) -> str | None:
    """The sentence under '## Verdict' in E6_summary.md."""
    lines = summary_md.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "## Verdict":
            return next((ln.strip() for ln in lines[i + 1:] if ln.strip()), None)
    return None


@router.get("/models/compare")
def models_compare(source: Literal["synthetic", "pmdata"] = Query("synthetic")):
    """Saved result of experiment E6 (five-model comparison) for one data source.

    Returns the comparison table and the written verdict. 404 until
    ``python scripts/run_experiments.py [--source pmdata] --only E6`` has been run."""
    out_dir = config.RESULTS_DIR / source
    csv_path, md_path = out_dir / "E6_model_comparison.csv", out_dir / "E6_summary.md"
    if not (csv_path.exists() and md_path.exists()):
        flag = "" if source == "synthetic" else " --source pmdata"
        raise HTTPException(404, f"E6 has not been run for source '{source}'. "
                                 f"Run: python scripts/run_experiments.py{flag} --only E6")
    table = pd.read_csv(csv_path)
    summary = md_path.read_text(encoding="utf-8")
    return {"source": source, "verdict": _verdict_line(summary),
            "comparison": json.loads(table.to_json(orient="records")), "summary_md": summary}


def _multimodal_prediction(req, request, persist=False):
    db = runtime.database(request.app)
    day, frame = runtime.frame_for_request(req, db, persist)
    result = runtime.forecast(frame, _active(request), day, req.include_drivers)
    result['prediction_id'] = db.save_prediction(req.user_id, day, result)
    return result


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    if req.user_id:
        return _multimodal_prediction(req, request)
    active = _active(request)
    if active is None:
        raise HTTPException(409, 'No trained model yet. POST /train first.')
    model = active[0]
    if isinstance(model, ServingModel):
        raise HTTPException(422, 'Active model requires user_id and multimodal inputs')
    today = _history_to_features(req)
    p, lo, hi = model.predict_interval(today)
    return PredictResponse(date=today["date"].iloc[0].date(), predicted_se=round(float(p[0]), 2),
        interval90=[round(float(lo[0]), 2), round(float(hi[0]), 2)],
        prob_se_below_threshold=round(float(model.prob_poor(today)[0]), 3),
        threshold=config.SE_GOOD_THRESHOLD, model=f"{model.kind}/{model.feature_set}",
        model_version=active[2])


@router.post("/what-if")
def what_if(req: WhatIfRequest, request: Request):
    if req.user_id:
        db = runtime.database(request.app)
        day, frame = runtime.frame_for_request(req, db)
        return runtime.what_if(req, frame, _active(request), day, db.logs(req.user_id, day))
    model = _require_model(request)
    if isinstance(model, ServingModel):
        raise HTTPException(422, 'Active model requires user_id')
    return what_if_report(model, _history_to_features(req))


@router.post('/log/evening', response_model=PredictResponse)
def evening(req: EveningLog, request: Request):
    return _multimodal_prediction(req, request, persist=True)


@router.post('/log/morning')
def morning(req: MorningLog, request: Request):
    db = runtime.database(request.app)
    user = db.user(req.user_id, req.timezone)
    if req.date >= datetime.now(ZoneInfo(user['timezone'])).date():
        raise ValueError('Outcome date is the forecast evening date, before today')
    db.upsert_log(req.user_id, req.date, {'sleep_efficiency': req.sleep_efficiency})
    return monitoring(db, req.user_id)


@router.get('/monitoring/{user_id}')
def user_monitoring(user_id: str, request: Request):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', user_id):
        raise ValueError('Invalid user_id')
    return monitoring(runtime.database(request.app), user_id)


@router.post('/ingest/wearable')
async def ingest_wearable(request: Request, user_id: str = Query(pattern=r'^[A-Za-z0-9_-]{1,100}$'),
                          date: date = Query(), timezone: str = 'UTC',
                          format: Literal['json','csv'] = 'json', kind: str | None = None):
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Wearable export exceeds upload limit')
    try:
        current, summaries, metadata = parse_export(body.decode('utf-8-sig'), date, timezone, format, kind)
    except (UnicodeError, KeyError, TypeError) as exc:
        raise ValueError('Malformed wearable export') from exc
    db = runtime.database(request.app)
    db.user(user_id, timezone)
    if current:
        db.upsert_log(user_id, date, {**current, 'wearable_metadata_json': json.dumps(metadata)})
    for day, values in summaries:
        db.upsert_log(user_id, day, values)
    return {'user_id': user_id, 'date': date, 'aggregates': current,
            'daily_summary_dates': [d for d, _ in summaries], **metadata}


def create_app(db_path=None, models_dir=None):
    @asynccontextmanager
    async def lifespan(application):
        db = runtime.database(application)
        registry.load_active(db)  # Fail startup on an inconsistent persisted bundle.
        yield

    application = FastAPI(title='Stress2Sleep', version='2.0.0', lifespan=lifespan,
                          description='Personal sleep forecasting with three optional modalities.')
    application.state.database_path = db_path
    application.state.models_dir = models_dir

    @application.middleware('http')
    async def owner_access(request, call_next):
        private = request.url.path not in {'/', '/health', '/docs', '/openapi.json', '/redoc'} and not request.url.path.startswith('/static/')
        if config.API_KEY and private:
            token = request.headers.get('authorization', '').removeprefix('Bearer ')
            if not secrets.compare_digest(token, config.API_KEY):
                return JSONResponse({'detail': 'A valid owner API key is required'}, status_code=401)
        origin = request.headers.get('origin')
        if origin and request.method not in {'GET', 'HEAD', 'OPTIONS'} and urlsplit(origin).netloc != request.headers.get('host'):
            return JSONResponse({'detail': 'Cross-origin writes are forbidden'}, status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        if request.url.path == '/':
            response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
        return response

    @application.exception_handler(ValueError)
    async def invalid_value(request, exc):
        return JSONResponse({'detail': str(exc)}, status_code=422)

    @application.exception_handler(ZoneInfoNotFoundError)
    async def invalid_timezone(request, exc):
        return JSONResponse({'detail': 'Unknown IANA timezone'}, status_code=422)

    application.include_router(router)
    static = Path(__file__).parent / 'static'
    application.mount('/static', StaticFiles(directory=static, check_dir=False), name='static')

    @application.get('/', include_in_schema=False)
    def dashboard():
        return FileResponse(static / 'index.html')

    return application


app = create_app()

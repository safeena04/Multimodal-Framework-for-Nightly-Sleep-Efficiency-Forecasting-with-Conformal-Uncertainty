"""Request-scoped serving orchestration and persistent user feature assembly."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

from app import config,registry
from app.db import Database
from app.serving import ServingModel,live_features,prior_forecast,monitoring


def database(app):
    path=app.state.database_path or registry.database_path()
    db=getattr(app.state,'database',None)
    if db is None or db.path!=Path(path):
        db=Database(path);db.initialize();app.state.database=db
    return db


def context(req,db):
    user=db.user(req.user_id,req.timezone);zone=ZoneInfo(user['timezone'])
    day=req.date or datetime.now(zone).date()
    return day,zone


def check_time(stamp,day,zone,start_hour=0):
    if stamp is None:raise ValueError('A timestamp is required for pre-aggregated intraday values')
    if stamp.tzinfo is None:raise ValueError('Provide an explicit timezone offset for observation timestamps')
    local=stamp.astimezone(zone)
    if local.date()!=day or not start_hour<=local.hour<20:
        raise ValueError(f'Observation must be on forecast day, local hours {start_hour}–19 (strictly before 20:00)')


def payload_logs(req,day,zone):
    """Validated current-day observations and separately dated prior-day summaries."""
    today={};past={}
    if req.subjective:
        today.update(req.subjective.model_dump(exclude_none=True))
        if today:
            stamp=req.observed_at or datetime.now(timezone.utc)
            check_time(stamp,day,zone)
            today['subjective_at']=stamp.isoformat()
    for name in ['behavioral','physiological']:
        obj=getattr(req,name)
        if obj is None:continue
        values=obj.model_dump(exclude_none=True)
        summary_day=values.pop('summary_date',None);window=values.pop('window_end',None)
        lag_names={'active_mins','lightly_active_minutes','moderately_active_minutes','very_active_minutes','sedentary_minutes','resting_hr','rmssd'}
        lag={k:values.pop(k) for k in list(values) if k in lag_names}
        if lag:
            if summary_day!=day-timedelta(days=1):raise ValueError('Daily summary fields require summary_date=d-1; same-day totals are forbidden')
            if lag.get('rmssd')==0:lag['rmssd']=None
            if lag.get('sedentary_minutes')==1440:
                # Direct aggregate payload has no daily wear evidence; omit
                # sentinel sedentary values. Verified exports apply exact rule.
                lag['sedentary_minutes']=None
            past.update(lag)
        if values:
            check_time(window or req.observed_at,day,zone,9 if name=='physiological' else 0)
            today.update(values)
    return today,past


def frame_for_request(req,db,persist=False):
    day,zone=context(req,db)
    today,past=payload_logs(req,day,zone)
    if persist:
        if today:db.upsert_log(req.user_id,day,today)
        if past:db.upsert_log(req.user_id,day-timedelta(days=1),past)
        logs=db.logs(req.user_id,day)
        frame=live_features(logs,day)
    else:
        logs=db.logs(req.user_id,day)
        if past:
            previous=day-timedelta(days=1)
            logs=[{**r,**past} if r['date']==str(previous) else r for r in logs]
            if not any(r['date']==str(previous) for r in logs):logs.append({'date':str(previous),**past})
        frame=live_features(logs,day,today)
    return day,frame


def forecast(frame,active,day,include_drivers=True):
    if active is not None and isinstance(active[0],ServingModel):
        model,report,version=active
        result=model.forecast(frame);name=f'{model.kind}/{model.feature_set}'
        drivers=model.drivers(frame) if include_drivers else None
    else:
        result=prior_forecast(frame);version='population-prior';name='population_prior'
        drivers={'method':'population_prior','expected_se':result['predicted_se'],
                 'contributions':dict.fromkeys(['subjective','behavioral','physiological'],0.),
                 'predicted_se':result['predicted_se'],'note':'No trained multimodal model is active.'} if include_drivers else None
    result.update(date=day,threshold=config.SE_GOOD_THRESHOLD,model=name,model_version=version,drivers=drivers)
    return result


def what_if(req,frame,active,day,logs=()):
    from app.serving import stress_share
    def altered(changes):
        f=frame.copy()
        if 'stress' in changes or 'tension_share' in changes:
            value=changes.get('tension_share',(changes.get('stress',1)-1)/4)
            # Track known log-day shares to recompute rolling mean exactly.
            bydate={str(r['date']):r for r in logs}
            other=[stress_share(bydate.get(str(day-timedelta(days=i)),{})) for i in (1,2)]
            other=[v for v in other if np.isfinite(v)]
            past=[stress_share(r) for r in logs if str(r['date'])<str(day)]
            past=[v for v in past if np.isfinite(v)]
            f['subj_t1']=value;f['subj_t3']=float(np.mean([value]+other))
            f['subj_tdev']=value-float(np.mean(past)) if past else np.nan
            f['subj_n_answers']=1.
        for key in ['steps','calories','distance']:
            if key in changes:f['act_'+key+'_sum']=changes[key]
        if 'bpm' in changes:f['cardio_bpm_mean']=changes['bpm']
        return f
    base=forecast(frame,active,day,False)
    curve=[{'stress':v,'predicted_se':forecast(altered({'stress':v}),active,day,False)['predicted_se']} for v in req.stress_levels]
    scenario=forecast(altered(req.scenario),active,day,False)
    return {'current_stress':None if not np.isfinite(frame.subj_t1.iloc[0]) else 1+4*float(frame.subj_t1.iloc[0]),
            'predicted_se':base['predicted_se'],'interval90':base['interval90'],'curve':curve,
            'scenario_forecast':scenario,'delta_se':round(scenario['predicted_se']-base['predicted_se'],2),
            'modalities_used':base['modalities_used'],'cold_start':base['cold_start'],'nights_logged':base['nights_logged'],
            'model_version':base['model_version'],'note':'Model-based simulation, not a causal intervention or treatment recommendation.'}

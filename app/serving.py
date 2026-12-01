"""Production feature assembly, participant-held-out calibration and local drivers.

Serving uses the same D-1 intraday / D-2 daily-summary alignment as research.
Logs are indexed by forecast evening d, so completed outcomes on rows < d
are the only outcomes available to its personal-history features.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date,timedelta
import math

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from app import config
from app.features import MULTIMODAL_BLOCKS,MULTIMODAL_FEATURE_SETS
from app.modeling import BenchmarkRandomForestRegressor

BLOCKS={k:list(v) for k,v in MULTIMODAL_BLOCKS.items()}
BLOCKS['behavioral'].append('act_lag_active_mins')
FEATURE_SETS={k:list(v)+(['act_lag_active_mins'] if k in {'behavioral','all_3_modalities'} else [])
              for k,v in MULTIMODAL_FEATURE_SETS.items()}
MODALITIES=['subjective','behavioral','physiological']


def stress_share(row):
    if row.get('tension_share') is not None:return float(row['tension_share'])
    return (float(row['stress'])-1)/4 if row.get('stress') is not None else np.nan


def live_features(logs,forecast_date,overrides=None):
    """No learned preprocessing here. Missing calendar days remain missing."""
    d=pd.Timestamp(forecast_date).date()
    bydate={pd.Timestamp(r['date']).date():dict(r) for r in logs if pd.Timestamp(r['date']).date()<=d}
    today={**bydate.get(d,{}),**(overrides or {})}
    past=[r for dt,r in sorted(bydate.items()) if dt<d and r.get('sleep_efficiency') is not None]
    n=len(past)
    y=[float(r['sleep_efficiency']) for r in past]
    yesterday=bydate.get(d-timedelta(days=1),{})
    recent=[bydate.get(d-timedelta(days=i),{}).get('sleep_efficiency') for i in (1,2,3)]
    shares=[stress_share(today)]+[stress_share(bydate.get(d-timedelta(days=i),{})) for i in (1,2)]
    older=[stress_share(r) for dt,r in bydate.items() if dt<d]
    observed=lambda xs:[float(x) for x in xs if x is not None and np.isfinite(x)]
    mean=lambda xs:float(np.mean(observed(xs))) if observed(xs) else np.nan
    row={c:np.nan for c in sum(BLOCKS.values(),[])}
    row.update(participant_id='live',date=pd.Timestamp(d)+pd.Timedelta(days=1),se_baseline=mean(y),
               se_prev=yesterday.get('sleep_efficiency',np.nan),se_prev_roll3=mean(recent),se_n_past=n,
               subj_t1=shares[0],subj_t3=mean(shares),subj_tdev=shares[0]-mean(older),
               subj_n_answers=1. if np.isfinite(shares[0]) else 0.)
    for c in ['steps','calories','distance']:
        row['act_'+c+'_sum']=today.get(c,np.nan)
        row['act_'+c+'_coverage']=today.get(c+'_coverage',1. if today.get(c) is not None else 0.)
    for c in ['lightly_active_minutes','moderately_active_minutes','very_active_minutes','sedentary_minutes']:
        row['act_lag_'+c]=yesterday.get(c,np.nan)
    total=yesterday.get('active_mins')
    if total is None:
        values=[yesterday.get(c) for c in ['lightly_active_minutes','moderately_active_minutes','very_active_minutes']]
        total=sum(values) if all(v is not None for v in values) else np.nan
    row['act_lag_active_mins']=total
    for name,field in [('mean','bpm'),('std','bpm_std'),('max','bpm_max')]:row['cardio_bpm_'+name]=today.get(field,np.nan)
    row['cardio_bpm_coverage']=today.get('bpm_coverage',1. if today.get('bpm') is not None else 0.)
    for c in ['resting_hr','rmssd']:
        value=yesterday.get(c,np.nan)
        if c=='rmssd' and value==0:value=np.nan
        row['cardio_lag_'+c]=value
        row['cardio_lag_'+c+'_missing']=float(value is None or not np.isfinite(value))
    return pd.DataFrame([row]).replace({None:np.nan})


def presence(frame):
    result=np.zeros(len(frame),dtype=int)
    for i,name in enumerate(MODALITIES):
        cols=[c for c in BLOCKS[name] if not c.endswith(('_coverage','_missing','n_answers'))]
        result|=frame[cols].notna().any(axis=1).to_numpy(dtype=int)<<i
    return result


def mask_modalities(frame,mask):
    out=frame.copy()
    for i,name in enumerate(MODALITIES):
        if not mask&(1<<i):
            out[BLOCKS[name]]=np.nan
            for c in BLOCKS[name]:
                if c.endswith('_coverage') or c=='subj_n_answers':out[c]=0.
                if c.endswith('_missing'):out[c]=1.
    return out


def radius(residuals):
    values=np.sort(np.abs(np.asarray(residuals,float)))
    if not len(values):raise ValueError('No calibration residuals')
    rank=min(len(values),math.ceil((len(values)+1)*.9))
    return max(float(values[rank-1]),.1)


@dataclass
class ServingModel:
    kind:str='ridge'
    feature_set:str='all_3_modalities'
    seed:int=42
    source:str='lifesnaps_multimodal'

    def _baseline(self,f):
        n=f.se_n_past.fillna(0).to_numpy(float)
        w=np.minimum(n/7,1)
        return (1-w)*self.train_mean+w*f.se_baseline.fillna(self.train_mean).to_numpy(float)

    def _raw_design(self,f):
        return f[self.features].assign(se_baseline=self._baseline(f)).to_numpy(float)

    def _transform(self,f):
        raw=self._raw_design(f)
        return np.c_[self.imputer.transform(raw),np.isnan(raw).astype(float)]

    def fit(self,train):
        if self.kind not in {'ridge','random_forest','ensemble'}:raise ValueError('Multimodal serving supports ridge, random_forest or ensemble')
        self.features=list(FEATURE_SETS[self.feature_set]);self.train_mean=float(train.y.mean())
        self.train_ids=sorted(train.participant_id.unique())
        raw=self._raw_design(train)
        self.imputer=SimpleImputer(strategy='median',keep_empty_features=True).fit(raw)
        X=self._transform(train);self.scaler=StandardScaler().fit(X)
        residual=train.y.to_numpy(float)-self._baseline(train)
        self.ridge=Ridge(alpha=1.).fit(self.scaler.transform(X),residual) if self.kind in {'ridge','ensemble'} else None
        self.forest=BenchmarkRandomForestRegressor(n_estimators=64,max_depth=6,min_samples_leaf=20,max_features='sqrt',
                    max_samples=min(1024,len(train)),random_state=self.seed,n_jobs=1).fit(X,residual) if self.kind in {'random_forest','ensemble'} else None
        self.background=train.sample(n=min(16,len(train)),random_state=self.seed).copy()
        return self

    def point(self,f):
        X=self._transform(f);pred=[]
        if self.ridge is not None:pred.append(self.ridge.predict(self.scaler.transform(X)))
        if self.forest is not None:pred.append(self.forest.predict(X))
        w=np.minimum(f.se_n_past.fillna(0).to_numpy(float)/7,1)
        return np.clip(self._baseline(f)+w*np.mean(pred,axis=0),0,100)

    def calibrate(self,calibration):
        if set(calibration.participant_id)&set(self.train_ids):raise ValueError('Calibration participants overlap training')
        self.calibration_ids=sorted(calibration.participant_id.unique())
        self.residuals={};seen=set()
        for requested in range(8):
            masked=mask_modalities(calibration,requested)
            residual=masked.y.to_numpy(float)-self.point(masked)
            for i,(key,r) in enumerate(zip(presence(masked),residual)):
                token=(i,int(key))
                if token not in seen:self.residuals.setdefault(str(int(key)),[]).append(float(r));seen.add(token)
        self.cold_residuals=(calibration.y.to_numpy(float)-self.train_mean).tolist()
        self.radii={k:radius(v) for k,v in self.residuals.items()}
        self.full_radius=radius(calibration.y.to_numpy(float)-self.point(calibration))
        return self

    def forecast(self,frame):
        value=float(self.point(frame)[0]);key=int(presence(frame)[0])
        supported={i for i,b in enumerate(MODALITIES) if set(BLOCKS[b])&set(self.features)}
        used=[MODALITIES[i] for i in supported if key&(1<<i)]
        missing=len(supported)-len(used)
        residuals=self.residuals.get(str(key),self.cold_residuals)
        q=max(self.radii.get(str(key),radius(self.cold_residuals)),self.full_radius*(1+.15*missing))
        n=int(frame.se_n_past.iloc[0]);cold=n<7
        if cold:q=max(q,radius(self.cold_residuals))*(1+(7-n)/14)
        signed=np.asarray(residuals,float)*q/max(radius(residuals),.1)
        poor=float(np.mean(value+signed<config.SE_GOOD_THRESHOLD))
        return {'predicted_se':round(value,2),'interval90':[round(max(0,value-q),2),round(min(100,value+q),2)],
                'prob_se_below_threshold':round(poor,4),'modalities_used':used,'cold_start':cold,'nights_logged':n,
                'calibration_status':'held_out_participant_split_conformal_nominal_90',
                'risk_method':'empirical_signed_calibration_residuals'}

    def drivers(self,frame):
        # Exact interventional Shapley values for THREE blocks, holding this
        # user's history fixed. Eight coalitions, training-only background.
        values={};background=self.background
        for mask in range(8):
            x=pd.concat([frame]*len(background),ignore_index=True)
            for i,name in enumerate(MODALITIES):
                if not mask&(1<<i):x[BLOCKS[name]]=background[BLOCKS[name]].to_numpy()
            values[mask]=float(self.point(x).mean())
        contributions={}
        for i,name in enumerate(MODALITIES):
            value=0.
            for mask in range(8):
                if mask&(1<<i):continue
                size=mask.bit_count();weight=math.factorial(size)*math.factorial(2-size)/math.factorial(3)
                value+=weight*(values[mask|(1<<i)]-values[mask])
            contributions[name]=value
        return {'method':'exact_three_block_interventional_shapley','expected_se':values[0],
                'contributions':contributions,'predicted_se':float(self.point(frame)[0]),
                'note':'Training-only background; personal history held fixed. Model contributions are not causal effects.'}

    def summary(self):return {'kind':self.kind,'feature_set':self.feature_set,'source':self.source,
                             'train_mean_se':self.train_mean,'training_participants':len(self.train_ids),
                             'calibration_participants':len(self.calibration_ids)}


def train_serving(frame,kind='ridge',feature_set='all_3_modalities',seed=42):
    frame=frame.copy()
    if 'act_lag_active_mins' not in frame:
        frame['act_lag_active_mins']=frame[[f'act_lag_{c}' for c in ['lightly_active_minutes','moderately_active_minutes','very_active_minutes']]].sum(axis=1,min_count=3)
    ids=np.array(sorted(frame.participant_id.unique()))
    if len(ids)<3:raise ValueError('At least three participants are required for participant-separated calibration')
    count=max(1,math.ceil(.2*len(ids)))
    calibration_ids=set(np.random.default_rng(seed).choice(ids,size=count,replace=False))
    train=frame[~frame.participant_id.isin(calibration_ids)];cal=frame[frame.participant_id.isin(calibration_ids)]
    model=ServingModel(kind,feature_set,seed).fit(train).calibrate(cal)
    errors=np.abs(cal.y.to_numpy(float)-model.point(cal))
    report={'source':model.source,'model':model.summary(),'data':{'participants':len(ids),'labelled_nights':len(frame)},
            'validation':{'method':'dedicated_held_out_participants','train_ids':model.train_ids,'calibration_ids':model.calibration_ids,
                          'calibration_rows':len(cal),'mae':float(errors.mean())},
            'calibration':{'nominal_coverage':.9,'mask_radii':model.radii,'full_radius':model.full_radius,
                           'missing_guard':'max(mask radius, full radius*(1+0.15*missing modalities))',
                           'cold_guard':'population-prior calibration radius, expanded for <7 nights',
                           'limitation':'Dependent nights and dataset-to-app transfer preclude a prospective coverage guarantee.'},
            'subjective_encoding':'tension_share preferred; stress 1..5 is an explicit normalized proxy (stress-1)/4',
            'timing':'forecast d: activity 0..19, BPM/tension 9..19; daily summaries d-1',
            'deployment':'Personal app forecasts require prospective validation; what-if and SHAP are not causal.'}
    return model,report


def prior_forecast(frame):
    n=int(frame.se_n_past.iloc[0]);w=min(n/7,1)
    person=frame.se_baseline.iloc[0]
    point=(1-w)*config.POPULATION_SE_PRIOR+w*(float(person) if pd.notna(person) else config.POPULATION_SE_PRIOR)
    q=config.PRIOR_INTERVAL_RADIUS*(1+.15*3+(7-min(n,7))/14)
    return {'predicted_se':round(point,2),'interval90':[max(0,round(point-q,2)),min(100,round(point+q,2))],
            'prob_se_below_threshold':float(norm.cdf((config.SE_GOOD_THRESHOLD-point)/(q/1.644854))),
            'modalities_used':[],'cold_start':n<7,'nights_logged':n,'calibration_status':'untrained_population_prior_not_conformal',
            'risk_method':'configured_normal_population_prior'}


def monitoring(db,user_id):
    scored=db.scored_predictions(user_id)
    if not scored:return {'user_id':user_id,'n_scored':0,'rolling_mae':None,'coverage90':None,'drift':False,'drift_reasons':[]}
    window=config.MONITORING_WINDOW;recent=scored[-window:];prior=scored[-2*window:-window]
    mae=lambda rows:float(np.mean([abs(r['predicted_se']-r['sleep_efficiency']) for r in rows]))
    coverage=float(np.mean([r['interval_low']<=r['sleep_efficiency']<=r['interval_high'] for r in recent]))
    current=mae(recent);baseline=mae(prior) if len(prior)>=config.MONITORING_MIN_NIGHTS else None
    reasons=[]
    if len(recent)>=config.MONITORING_MIN_NIGHTS:
        if coverage<.75:reasons.append('recent_coverage_below_75_percent')
        if baseline is not None and current>max(1.5*baseline,baseline+1):reasons.append('mae_spike')
    return {'user_id':user_id,'n_scored':len(scored),'window_n':len(recent),'rolling_mae':current,'coverage90':coverage,
            'previous_mae':baseline,'drift':bool(reasons),'drift_reasons':reasons}

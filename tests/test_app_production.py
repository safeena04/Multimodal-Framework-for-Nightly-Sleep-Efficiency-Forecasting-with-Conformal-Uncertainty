"""Serving integration tests use isolated SQLite and immutable model directories."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, timedelta
import json

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import config, registry, lifesnaps
from app.db import Database
from app.main import create_app
from app.serving import live_features, train_serving
from app.connectors.fitbit import FitbitClient, parse_export
from tests.test_multimodal import raw_fixture


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path/'app.db', tmp_path/'models')) as c:
        yield c


@pytest.fixture(scope='module')
def trained():
    d,h=raw_fixture(people=5,days=30)
    f,_=lifesnaps.build_multimodal_features(d,h)
    return train_serving(lifesnaps.multimodal_analysis_frame(f,min_nights=2))


def activate(client,trained):
    model,report=trained
    return registry.save(model,report,database=client.app.state.database,
                         models_dir=client.app.state.models_dir,compatibility=False)


DAY=date(2025,1,15)
BASE={'user_id':'alice','timezone':'UTC','date':str(DAY),'source':'lifesnaps_multimodal'}


def add_history(client,n=7):
    for i in range(n):
        r=client.post('/log/morning',json={**{k:v for k,v in BASE.items() if k not in {'source','date'}},
            'date':str(DAY-timedelta(days=n-i)), 'sleep_efficiency':80+i})
        assert r.status_code==200,r.text


def test_dashboard_health_and_no_import_model_state(client):
    assert client.get('/').status_code==200
    assert client.get('/static/app.js').status_code==200
    assert client.get('/health').json()=={'status':'ok','model_loaded':False,'model':None,'model_version':None}
    assert client.get('/metrics').status_code==404
    import app.main
    assert not hasattr(app.main,'_state')


def test_sqlite_persistence_across_app_instances(client):
    assert client.post('/log/morning',json={'user_id':'alice','date':'2025-01-01','sleep_efficiency':82}).status_code==200
    path=client.app.state.database.path
    with TestClient(create_app(path,client.app.state.models_dir)) as second:
        f=second.post('/predict',json=BASE).json()
        assert f['nights_logged']==1 and f['cold_start']
        assert f['calibration_status']=='untrained_population_prior_not_conformal'


def test_registry_pair_swap_and_restart(client,trained):
    first=activate(client,trained)
    second=activate(client,trained)
    assert first['model_version']!=second['model_version']
    assert client.get('/metrics').json()==second
    assert client.get('/health').json()['model_version']==second['model_version']
    assert client.post('/predict',json=BASE).json()['model_version']==second['model_version']
    with TestClient(create_app(client.app.state.database.path,client.app.state.models_dir)) as restarted:
        assert restarted.get('/metrics').json()==second
    with client.app.state.database.connection() as c:
        assert c.execute('SELECT SUM(is_active),COUNT(*) FROM model_registry').fetchone()[:]==(1,2)


def test_failed_bundle_write_retains_active(client,trained,monkeypatch):
    original=activate(client,trained)
    def fail(*a):raise OSError('injected disk failure')
    monkeypatch.setattr(registry.os,'replace',fail)
    with pytest.raises(OSError,match='disk failure'):activate(client,trained)
    assert client.get('/metrics').json()==original


def test_failed_transaction_rolls_back_active(client,trained):
    original=activate(client,trained)
    db=client.app.state.database
    class FailingDB(Database):
        @contextmanager
        def connection(self,write=False):
            with super().connection(write) as c:
                yield c
                if write:raise RuntimeError('injected activation failure')
    with pytest.raises(RuntimeError,match='activation failure'):
        registry.save(*trained,database=FailingDB(db.path),models_dir=client.app.state.models_dir,compatibility=False)
    assert client.get('/metrics').json()==original


def test_concurrent_registry_writers_keep_one_consistent_active(client,trained):
    with ThreadPoolExecutor(2) as pool:
        versions=list(pool.map(lambda _:activate(client,trained)['model_version'],range(2)))
    active=registry.load_active(client.app.state.database)
    assert active[2] in versions and active[1]['model_version']==active[2]
    with client.app.state.database.connection() as c:
        assert c.execute('SELECT SUM(is_active) FROM model_registry').fetchone()[0]==1


def test_cold_start_zero_to_seven_and_train_separation(client,trained):
    activate(client,trained)
    zero=client.post('/predict',json=BASE).json()
    assert zero['cold_start'] and zero['nights_logged']==0
    assert zero['predicted_se']==round(trained[0].train_mean,2)
    for n in range(1,8):
        client.post('/log/morning',json={'user_id':'alice','date':str(DAY-timedelta(days=8-n)),'sleep_efficiency':80})
        out=client.post('/predict',json=BASE).json()
        assert out['nights_logged']==n and out['cold_start']==(n<7)
    model,report=trained
    assert not set(report['validation']['train_ids'])&set(report['validation']['calibration_ids'])
    assert set(model.background.participant_id)<=set(model.train_ids)
    assert model.imputer.statistics_.shape[0]==len(model.features)
    # A future outcome, even if already present in the DB, cannot enter history.
    client.app.state.database.upsert_log('alice',DAY,{'sleep_efficiency':0})
    assert client.post('/predict',json=BASE).json()['nights_logged']==7


def full_payload():
    return {**BASE,'observed_at':f'{DAY}T19:00:00Z','subjective':{'tension_share':.4},
            'behavioral':{'steps':5000,'calories':1500,'distance':3500,'active_mins':100,
                          'summary_date':str(DAY-timedelta(days=1))},
            'physiological':{'bpm':70,'bpm_std':4,'bpm_max':90,'resting_hr':55,'rmssd':30,
                             'summary_date':str(DAY-timedelta(days=1))}}


def test_partial_modalities_guard_bands_and_shap_additivity(client,trained):
    activate(client,trained);add_history(client)
    f=client.post('/predict',json=full_payload())
    assert f.status_code==200,f.text
    f=f.json();assert set(f['modalities_used'])=={'subjective','behavioral','physiological'}
    d=f['drivers'];assert d['expected_se']+sum(d['contributions'].values())==pytest.approx(d['predicted_se'],abs=1e-8)
    partial={**BASE,'observed_at':f'{DAY}T19:00:00Z','subjective':{'tension_share':.4}}
    p=client.post('/predict',json=partial).json()
    assert p['modalities_used']==['subjective']
    # Compare radii before clipping at physiological limits.
    model=trained[0];db=client.app.state.database
    from app.api_runtime import frame_for_request
    from app.schemas import PredictRequest
    _,fp=frame_for_request(PredictRequest(**partial),db)
    key=str(1);assert max(model.radii.get(key,0),model.full_radius*1.3)>=model.full_radius
    assert np.isfinite(model.point(fp)).all()
    missing=client.post('/predict',json=BASE).json()
    assert missing['modalities_used']==[]


def test_evening_saves_and_what_if_does_not_change_logs_or_predictions(client,trained):
    activate(client,trained);add_history(client)
    e=client.post('/log/evening',json=full_payload())
    assert e.status_code==200,e.text
    db=client.app.state.database
    assert db.logs('alice')[-1]['steps']==5000
    before=db.logs('alice')
    with db.connection() as c:count=c.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
    w=client.post('/what-if',json={**BASE,'scenario':{'stress':2,'steps':9000}})
    assert w.status_code==200,w.text
    assert w.json()['model_version']==e.json()['model_version']
    assert db.logs('alice')==before
    with db.connection() as c:assert c.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==count


@pytest.mark.parametrize('stamp',['2025-01-15T20:00:00Z','2025-01-15T23:00:00Z','2025-01-15T19:00:00'])
def test_direct_observation_cutoff_and_naive_time_rejected(client,stamp):
    r=client.post('/log/evening',json={**BASE,'observed_at':stamp,'subjective':{'stress':3}})
    assert r.status_code==422


def upload(client,records,**kwargs):
    return client.post('/ingest/wearable',params={'user_id':'alice','date':str(DAY),'timezone':'UTC',**kwargs},
                       content=json.dumps({'records':records}),headers={'Content-Type':'application/json'})


def test_wearable_json_windows_dedup_and_quality_masking(client):
    records=[{'kind':'steps','timestamp':f'{DAY}T{h:02}:00:00Z','value':h+1} for h in (0,9,19,20,23)]
    records +=[records[0],{'kind':'bpm','timestamp':f'{DAY}T00:00:00Z','value':200},
              {'kind':'bpm','timestamp':f'{DAY}T09:00:00Z','value':60},
              {'kind':'bpm','timestamp':f'{DAY}T19:00:00Z','value':80},
              {'kind':'minutes_in_default_zone_1','timestamp':f'{DAY}T00:00:00Z','value':1440},
              {'kind':'daily_summary','date':'2025-01-14','rmssd':0,'nremhr':0,'full_sleep_breathing_rate':0,'sedentary_minutes':1440}]
    r=upload(client,records);assert r.status_code==200,r.text
    out=r.json();assert out['aggregates']['steps']==31 and out['aggregates']['bpm']==70
    assert out['aggregates']['steps_coverage']==3/20 and out['aggregates']['bpm_coverage']==2/11
    assert out['duplicates_dropped']==1 and out['rejected_samples']==4
    logs=client.app.state.database.logs('alice')
    assert all(logs[0][key] is None for key in ['rmssd','nremhr','full_sleep_breathing_rate','sedentary_minutes'])
    assert logs[-1]['bpm_max']==80


def test_upload_postcutoff_only_same_day_summary_and_overlap_rejected(client):
    for records in [[{'kind':'steps','timestamp':f'{DAY}T20:00:00Z','value':9000}],
                    [{'kind':'daily_summary','date':str(DAY),'resting_hr':55}],
                    [{'kind':'steps','timestamp':f'{DAY}T18:00:00Z','end_time':f'{DAY}T19:00:00Z','value':10},
                     {'kind':'steps','timestamp':f'{DAY}T18:30:00Z','end_time':f'{DAY}T19:30:00Z','value':20}]]:
        assert upload(client,records).status_code==422
    assert client.app.state.database.logs('alice')==[]


def test_upload_csv_health_connect_units_dst_and_nonwear_observed_zero(client):
    r=client.post('/ingest/wearable',params={'user_id':'alice','date':str(DAY),'format':'csv'},
                  content=f'timestamp,steps,bpm\n{DAY}T00:00:00Z,100,200\n{DAY}T19:00:00Z,200,70\n{DAY}T20:00:00Z,9999,220\n')
    assert r.status_code==200,r.text
    assert r.json()['aggregates']['steps']==300 and r.json()['aggregates']['bpm']==70
    r=upload(client,[{'recordType':'DistanceRecord','startTime':f'{DAY}T19:00:00Z','endTime':f'{DAY}T19:15:00Z','length':{'inMeters':800}},
                     {'recordType':'HeartRateRecord','samples':[{'time':f'{DAY}T09:00:00Z','beatsPerMinute':65}]},
                     {'kind':'daily_summary','date':'2025-01-14','steps':0,'sedentary_minutes':1440}])
    assert r.status_code==200,r.text
    assert r.json()['aggregates']['distance']==800
    assert client.app.state.database.logs('alice')[0]['sedentary_minutes']==1440
    current,_,_=parse_export([{'kind':'steps','timestamp':f'{DAY}T21:00:00Z','value':20}],DAY,'America/New_York')
    assert current['steps']==20
    with pytest.raises(ValueError,match='Ambiguous'):
        parse_export([{'kind':'steps','timestamp':'2025-11-02T01:30:00','value':1}],date(2025,11,2),'America/New_York')


def test_monitoring_issued_before_first_outcome_and_drift(client):
    db=client.app.state.database;db.user('alice','UTC')
    snapshot={'model_version':'v1','predicted_se':85,'interval90':[80,90],'prob_se_below_threshold':.5,'modalities_used':[]}
    for i in range(5):
        day=DAY-timedelta(days=i)
        db.save_prediction('alice',day,snapshot)
        r=client.post('/log/morning',json={'user_id':'alice','date':str(day),'sleep_efficiency':0})
        assert r.status_code==200,r.text
    m=client.get('/monitoring/alice').json()
    assert m['n_scored']==5 and m['rolling_mae']==85 and m['coverage90']==0 and m['drift']
    first=db.logs('alice')[-1]['outcome_recorded_at']
    db.save_prediction('alice',DAY,{**snapshot,'predicted_se':0,'interval90':[0,10]})
    db.upsert_log('alice',DAY,{'steps':999})
    assert db.logs('alice')[-1]['outcome_recorded_at']==first
    assert client.get('/monitoring/alice').json()['rolling_mae']==85
    client.post('/log/morning',json={'user_id':'bob','date':str(DAY),'sleep_efficiency':80})
    db.save_prediction('bob',DAY,snapshot)
    assert client.get('/monitoring/bob').json()['n_scored']==0


def test_api_key_and_cross_origin_writes(client,monkeypatch):
    monkeypatch.setattr(config,'API_KEY','test-secret')
    assert client.get('/health').status_code==200 and client.get('/').status_code==200
    assert client.post('/predict',json=BASE).status_code==401
    assert client.post('/predict',json=BASE,headers={'Authorization':'Bearer test-secret'}).status_code==200
    assert client.post('/predict',json=BASE,headers={'Authorization':'Bearer test-secret','Origin':'https://elsewhere.invalid'}).status_code==403


def test_oauth_skeleton_pkce_refresh_state_and_remote_cutoff():
    requests=[]
    def handler(req):
        requests.append(req)
        if req.url.path.endswith('/token'):return httpx.Response(200,json={'access_token':'rotated','refresh_token':'next'})
        resource=req.url.path.split('/activities/')[1].split('/')[0]
        key=f'activities-{resource}-intraday'
        return httpx.Response(200,json={key:{'datasetInterval':1,'dataset':[{'time':'19:00:00','value':60 if resource=='heart' else 1},
                                                                          {'time':'20:00:00','value':99999}]}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        c=FitbitClient('id','secret',http,allow_legacy=True)
        auth=c.authorization('http://localhost/callback')
        assert 'code_challenge_method=S256' in auth['url']
        with pytest.raises(ValueError,match='state'):
            c.exchange('code','url',auth['code_verifier'],'wrong',auth['state'])
        assert c.refresh('old')['refresh_token']=='next'
        values,_,meta=c.fetch_intraday(DAY,'UTC','token')
        assert values['steps']==1 and values['bpm']==60 and values['distance']==1000
        assert meta['rejected_samples']==4
        assert all(r.headers['accept-language']=='en_GB' for r in requests[1:])
        with pytest.raises(ValueError,match='retired'):FitbitClient('id','secret',http,False).refresh('old')


@pytest.mark.parametrize('kind',['ridge','random_forest','ensemble'])
def test_lifesnaps_training_endpoint_keeps_calibration_subjects_separate(client,monkeypatch,kind):
    import app.main
    d,h=raw_fixture(people=4,days=10)
    frame,_=lifesnaps.build_multimodal_features(d,h)
    eligible=lifesnaps.multimodal_analysis_frame(frame,min_nights=2)
    monkeypatch.setattr(app.main,'load_daily',lambda source,scm:eligible)
    r=client.post('/train',json={'source':'lifesnaps_multimodal','kind':kind,'evaluate':False})
    assert r.status_code==200,r.text
    v=r.json()['validation']
    assert set(v['train_ids']).isdisjoint(v['calibration_ids'])
    assert r.json()['model']['kind']==kind
    assert client.get('/metrics').json()['model_version']==r.json()['model_version']


def test_monitoring_flags_mae_spike_even_with_full_coverage(client):
    db=client.app.state.database;db.user('alice','UTC')
    for i in range(28):
        day=DAY-timedelta(days=28-i)
        db.save_prediction('alice',day,{'model_version':'v1','predicted_se':85,'interval90':[0,100],
                                      'prob_se_below_threshold':.5,'modalities_used':[]})
        db.upsert_log('alice',day,{'sleep_efficiency':84 if i<14 else 75})
    out=client.get('/monitoring/alice').json()
    assert out['coverage90']==1 and out['previous_mae']==1 and out['rolling_mae']==10
    assert out['drift_reasons']==['mae_spike']

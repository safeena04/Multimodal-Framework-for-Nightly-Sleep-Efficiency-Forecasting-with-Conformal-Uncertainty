"""Fitbit OAuth scaffold and validated local Fitbit/Health Connect exports.

Legacy Fitbit cloud endpoints were retired 2026-10-30. Remote calls require an
explicit legacy opt-in (e.g. an existing test/migration proxy). File ingestion
is operational and independent of cloud API availability.
"""
from __future__ import annotations

import base64
import csv
from datetime import date,datetime,time,timedelta
import hashlib
import io
import json
import math
import os
import secrets
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
import httpx

MIGRATION_URL='https://developers.google.com/health/migration/data-access'
KINDS={'steps':'steps','Steps':'steps','StepsRecord':'steps','calories':'calories','CaloriesBurned':'calories',
       'TotalCaloriesBurnedRecord':'calories','distance':'distance','DistanceRecord':'distance',
       'bpm':'bpm','heart_rate':'bpm','HeartRate':'bpm','HeartRateRecord':'bpm'}


class FitbitClient:
    def __init__(self,client_id=None,client_secret=None,client=None,allow_legacy=None):
        self.client_id=client_id or os.getenv('FITBIT_CLIENT_ID','')
        self.client_secret=client_secret or os.getenv('FITBIT_CLIENT_SECRET','')
        self.client=client or httpx.Client(timeout=20)
        self._owns_client=client is None
        self.allow_legacy=(os.getenv('FITBIT_ALLOW_LEGACY','false').lower()=='true') if allow_legacy is None else allow_legacy

    def close(self):
        if self._owns_client:self.client.close()

    def _enabled(self):
        if not self.allow_legacy:raise ValueError('Legacy Fitbit API is retired; use uploads or migrate: '+MIGRATION_URL)
        if not self.client_id or not self.client_secret:raise ValueError('FITBIT_CLIENT_ID and FITBIT_CLIENT_SECRET are required')

    def authorization(self,redirect_uri):
        self._enabled();verifier=secrets.token_urlsafe(48);state=secrets.token_urlsafe(32)
        challenge=base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
        return {'url':'https://www.fitbit.com/oauth2/authorize?'+urlencode(dict(response_type='code',client_id=self.client_id,
                redirect_uri=redirect_uri,scope='activity heartrate',state=state,code_challenge=challenge,code_challenge_method='S256')),
                'state':state,'code_verifier':verifier}

    def exchange(self,code,redirect_uri,verifier,state,expected_state):
        if not secrets.compare_digest(state,expected_state):raise ValueError('OAuth state mismatch')
        return self._token(dict(grant_type='authorization_code',code=code,redirect_uri=redirect_uri,code_verifier=verifier))

    def _token(self,data):
        self._enabled()
        response=self.client.post('https://api.fitbit.com/oauth2/token',data=data,auth=(self.client_id,self.client_secret))
        response.raise_for_status();return response.json()

    def refresh(self,refresh_token):return self._token(dict(grant_type='refresh_token',refresh_token=refresh_token))

    def fetch_intraday(self,day,timezone,access_token):
        self._enabled();day=date.fromisoformat(str(day));raw={}
        for resource in ['steps','calories','distance','heart']:
            response=self.client.get(f'https://api.fitbit.com/1/user/-/activities/{resource}/date/{day}/1d/1min.json',
                                     headers={'Authorization':'Bearer '+access_token,'Accept-Language':'en_GB'})
            response.raise_for_status();raw.update(response.json())
        # Never trust endpoint time parameters alone; reapply local cutoff rules.
        return parse_export(raw,day,timezone)


def timestamp(value,day,zone):
    raw=str(value)
    if ':' not in raw:raise ValueError('Intraday measurements need a timestamp with a time, not a daily date')
    if len(raw)<=8 and ':' in raw:raw=f'{day}T{raw}'
    stamp=datetime.fromisoformat(raw.replace('Z','+00:00'))
    if stamp.tzinfo is None:
        a=stamp.replace(tzinfo=zone,fold=0);b=stamp.replace(tzinfo=zone,fold=1)
        if a.utcoffset()!=b.utcoffset():raise ValueError('Ambiguous/nonexistent local time; provide an explicit UTC offset')
        stamp=a
    return stamp.astimezone(zone)


def _number(value):
    if isinstance(value,bool):raise ValueError('Boolean is not a measurement')
    if isinstance(value,dict):
        for key in ['value','inKilocalories','inMeters','beatsPerMinute','count']:
            if key in value:return _number(value[key])
        raise ValueError('Unsupported measurement unit/value object')
    value=float(value)
    if not math.isfinite(value) or value<0:raise ValueError('Measurements must be finite and nonnegative')
    return value


def _records(payload,day,default_kind=None):
    """Canonical rows, Fitbit intraday response/takeout arrays, Health Connect records."""
    if isinstance(payload,list):
        for row in payload:
            if not isinstance(row,dict):raise ValueError('Export records must be objects')
            if 'samples' in row: # Health Connect HeartRateRecord
                for sample in row['samples']:
                    yield {'kind':'bpm','timestamp':sample.get('time'),'value':sample.get('beatsPerMinute')}
            elif 'dateTime' in row and isinstance(row.get('value'),dict) and 'bpm' in row['value']:
                yield {'kind':'bpm','timestamp':row['dateTime'],'value':row['value']['bpm']}
            elif not any(k in row for k in ['kind','type','recordType']) and any(k in row for k in ['steps','calories','distance','bpm']):
                for kind in ['steps','calories','distance','bpm']:
                    if row.get(kind) not in (None,''):
                        yield {'kind':kind,'timestamp':row.get('timestamp',row.get('dateTime',row.get('startTime'))),
                               'end_time':row.get('end_time',row.get('endTime')),'value':row[kind]}
            else:yield {**({'kind':default_kind} if default_kind else {}),**row}
    elif isinstance(payload,dict):
        matched=False
        for resource in ['steps','calories','distance','heart']:
            key=f'activities-{resource}-intraday'
            if key in payload:
                matched=True;block=payload[key];minutes=float(block.get('datasetInterval',1))
                for row in block.get('dataset',[]):
                    stamp=f"{day}T{row['time']}"
                    yield {'kind':'bpm' if resource=='heart' else resource,'timestamp':stamp,'value':row['value'],
                           'unit':'km' if resource=='distance' else None,
                           'end_time':(datetime.fromisoformat(stamp)+timedelta(minutes=minutes)).isoformat()}
        if not matched:
            if 'records' not in payload:raise ValueError('Expected records or Fitbit intraday response; full-day summaries are not intraday data')
            yield from _records(payload['records'],day,default_kind)
    else:raise ValueError('Unsupported export structure')


def parse_export(payload,day,timezone,format='json',default_kind=None):
    """Return current-day aggregates, dated daily summaries and explicit rejections.

    Activity accepts local hours 0..19, BPM 9..19. Intervals ending at or after
    20:00 are conservatively excluded. Midnight daily HR-zone totals and unknown
    types are excluded, never mistaken for intraday samples. Daily summaries are
    accepted only for a completed date strictly before the forecast day.
    """
    day=date.fromisoformat(str(day));zone=ZoneInfo(timezone)
    if isinstance(payload,str):
        payload=list(csv.DictReader(io.StringIO(payload))) if format=='csv' else json.loads(payload)
    rows=list(_records(payload,day,default_kind));values={k:{} for k in ['steps','calories','distance','bpm']}
    summaries=[];rejected=0;duplicates=0;seen={};intervals={k:[] for k in values}
    for row in rows:
        if row.get('type')=='daily_summary' or row.get('kind')=='daily_summary':
            summary_day=date.fromisoformat(str(row['date']))
            if summary_day>=day:raise ValueError('Daily summaries must precede the forecast day (d-1 or earlier)')
            allowed={'resting_hr','rmssd','nremhr','full_sleep_breathing_rate','active_mins','lightly_active_minutes',
                     'moderately_active_minutes','very_active_minutes','sedentary_minutes','steps','bpm'}
            fields={k:_number(row[k]) for k in allowed if row.get(k) not in (None,'')}
            for key in ['rmssd','nremhr','full_sleep_breathing_rate']:
                if fields.get(key)==0:fields[key]=None
            if fields.get('sedentary_minutes')==1440 and fields.get('steps') is None and fields.get('bpm') is None:fields['sedentary_minutes']=None
            for k in ['steps','bpm']:fields.pop(k,None) # daily totals never replace pre-cutoff intraday values
            summaries.append((summary_day,fields));continue
        kind=KINDS.get(row.get('kind',row.get('type',row.get('recordType'))))
        if kind is None:rejected+=1;continue
        start=timestamp(row.get('timestamp',row.get('startTime',row.get('time',row.get('dateTime')))),day,zone)
        end_value=row.get('end_time',row.get('endTime'))
        end=timestamp(end_value,day,zone) if end_value else start
        if end<start:raise ValueError('Interval ends before it starts')
        if start.date()!=day or end.date()!=day or start.hour>=20 or end.time()>=time(20) or (kind=='bpm' and start.hour<9):
            rejected+=1;continue
        value=_number(row.get('value',row.get('count',row.get('energy',row.get('length',row.get('beatsPerMinute'))))))
        unit=row.get('unit')
        if kind=='distance':
            factors={None:1,'m':1,'meters':1,'km':1000,'mi':1609.344}
            if unit not in factors:raise ValueError('Unsupported distance unit')
            value*=factors[unit]
        elif kind=='calories' and unit not in (None,'kcal','kilocalories'):raise ValueError('Calories must be in kcal')
        if kind=='bpm' and not 0<value<=250:raise ValueError('Invalid heart rate')
        key=(kind,start.isoformat(),end.isoformat())
        if key in seen:
            if seen[key]!=value:raise ValueError('Conflicting duplicate wearable measurement')
            duplicates+=1;continue
        if kind!='bpm' and end>start:
            if any(start<b and end>a for a,b in intervals[kind]):raise ValueError('Overlapping activity intervals would double-count data')
            intervals[kind].append((start,end))
        seen[key]=value
        values[kind].setdefault(start.hour,[]).append(value)
    current={}
    for kind in ['steps','calories','distance']:
        hours=values[kind]
        if hours:current[kind]=sum(sum(x) for x in hours.values());current[kind+'_coverage']=len(hours)/20
    hours=values['bpm']
    if hours:
        import numpy as np
        hourly=np.array([np.mean(x) for x in hours.values()])
        current.update(bpm=float(hourly.mean()),bpm_std=float(hourly.std(ddof=0)),bpm_max=float(hourly.max()),bpm_coverage=len(hours)/11)
    metadata={'accepted_samples':len(seen),'rejected_samples':rejected,'duplicates_dropped':duplicates,
              'timezone':timezone,'forecast_date':str(day),'activity_hours':[0,19],'bpm_hours':[9,19],
              'aggregation':'activity observed sums; BPM statistics of hourly means; intervals must end before 20:00'}
    metadata['units']={'steps':'count','calories':'kcal','distance':'m','bpm':'beats/min'}
    if not current and not summaries:raise ValueError('No eligible pre-cutoff samples or prior-day summaries')
    return current,summaries,metadata

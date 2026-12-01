import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from app import lifesnaps as L, multimodal as M
from app.features import MULTIMODAL_BLOCKS, MULTIMODAL_FEATURE_SETS
from app.modeling import MultimodalModel


def raw_fixture(people=4,days=8):
    daily=[];hourly=[]
    for j in range(people):
        for day,date in enumerate(pd.date_range('2021-01-01',periods=days)):
            daily.append(dict(id=f'p{j}',date=date,minutesAsleep=350+day+3*j,minutesAwake=40+day%3,
                              sleep_efficiency=90.,steps=100.,bpm=60.,resting_hr=55.+j,rmssd=25.+day,
                              nremhr=50.,full_sleep_breathing_rate=15.,lightly_active_minutes=10.+day,
                              moderately_active_minutes=20.+day,very_active_minutes=30.+day,sedentary_minutes=900.+day))
            for hour in [0,8,9,19,20,21,23]:
                hourly.append(dict(id=f'p{j}',date=date,hour=float(hour),steps=hour+1.,calories=hour+2.,
                                   distance=hour+3.,bpm=60.+hour+j,**{'TENSE/ANXIOUS':float(day%2)},
                                   temperature=999.,scl_avg=999.,minutes_in_default_zone_1=1440.,
                                   stress_score=999.,sleep_points_percentage=999.))
    return pd.DataFrame(daily),pd.DataFrame(hourly)


def frame_fixture():
    d,h=raw_fixture()
    frame,_=L.build_multimodal_features(d,h)
    return L.multimodal_analysis_frame(frame,min_nights=2)


def test_strict_windows_midnight_activity_allowed_zone_totals_and_hour20_excluded():
    d,h=raw_fixture()
    full,audit=L.build_multimodal_features(d,h)
    row=full[full.participant_id.eq('p0')&full.date.eq(pd.Timestamp('2021-01-04'))].iloc[0]
    assert row.act_steps_sum==sum([1,9,10,20])
    assert row.act_steps_coverage==4/20
    assert row.cardio_bpm_mean==74 and row.cardio_bpm_std==5 and row.cardio_bpm_max==79
    assert row.cardio_bpm_coverage==2/11
    assert row.act_lag_lightly_active_minutes==11  # D-2, January 2
    assert row.cardio_lag_rmssd==26
    changed=h.copy()
    changed.loc[changed.hour.ge(20),['steps','calories','distance','bpm','TENSE/ANXIOUS']]=1e8
    changed['minutes_in_default_zone_1']=1e9
    changed['temperature']=-1e9;changed['scl_avg']=1e9
    after,_=L.build_multimodal_features(d,changed)
    pd.testing.assert_frame_equal(full,after)
    cols=sum(MULTIMODAL_BLOCKS.values(),[])
    assert not any(c in cols for c in ['temperature','scl_avg','stress_score','sleep_points_percentage']+L.ZONE_TOTALS)


def test_deduplication_exact_and_unused_zone_conflicts_do_not_double_count():
    d,h=raw_fixture()
    duplicate=h.iloc[[0]].copy()
    conflict=h.iloc[[1]].copy();conflict['minutes_in_default_zone_1']=111
    combined=pd.concat([h,duplicate,conflict],ignore_index=True)
    clean,audit=L.dedupe_modality_hourly(combined)
    assert len(clean)==len(h)
    assert audit['exact_duplicate_rows_dropped']==1
    assert audit['additional_duplicate_keys_collapsed']==1
    pd.testing.assert_frame_equal(L.build_multimodal_features(d,h)[0],L.build_multimodal_features(d,combined)[0])
    conflict['steps']=999
    with pytest.raises(ValueError,match='Conflicting hourly modality'):
        L.dedupe_modality_hourly(pd.concat([h,conflict]))


def test_invalid_zeros_nonwear_and_missing_indicators_before_daily_lags():
    d,h=raw_fixture()
    mark=d.id.eq('p0')&d.date.eq(pd.Timestamp('2021-01-02'))
    d.loc[mark,['rmssd','nremhr','full_sleep_breathing_rate']]=0
    d.loc[mark,['steps','bpm','resting_hr']]=np.nan;d.loc[mark,'sedentary_minutes']=1440
    clean,audit=L.quality_filter_daily(d)
    assert clean.loc[mark,['rmssd','nremhr','full_sleep_breathing_rate','sedentary_minutes']].isna().all().all()
    assert audit['nonwear_sedentary_masked']==1
    frame,_=L.build_multimodal_features(d,h)
    row=frame[frame.participant_id.eq('p0')&frame.date.eq(pd.Timestamp('2021-01-04'))].iloc[0]
    assert pd.isna(row.act_lag_sedentary_minutes) and pd.isna(row.cardio_lag_rmssd)
    assert row.cardio_lag_rmssd_missing==1 and row.cardio_lag_resting_hr_missing==1
    d.loc[mark,'steps']=0  # observed zero is different from no observation
    clean,_=L.quality_filter_daily(d)
    assert clean.loc[mark,'sedentary_minutes'].iloc[0]==1440


def test_calendar_gaps_are_not_compressed_and_future_sleep_never_enters_features():
    d,h=raw_fixture();d=d[~d.date.eq(pd.Timestamp('2021-01-02'))]
    frame,_=L.build_multimodal_features(d,h)
    p=frame[frame.participant_id.eq('p0')].set_index('date')
    assert len(p)==8 and pd.isna(p.loc['2021-01-04','act_lag_lightly_active_minutes'])
    assert pd.isna(p.loc['2021-01-03','se_prev'])
    changed=d.copy();changed.loc[changed.date.ge(pd.Timestamp('2021-01-04')),'minutesAsleep']=100
    after,_=L.build_multimodal_features(changed,h)
    cols=sum(MULTIMODAL_BLOCKS.values(),[])
    pd.testing.assert_frame_equal(frame.loc[frame.date.le(pd.Timestamp('2021-01-04')),cols],
                                  after.loc[after.date.le(pd.Timestamp('2021-01-04')),cols])


def test_frozen_cohort_never_depends_on_stress_or_sensor_completeness():
    d,h=raw_fixture();frame,_=L.build_multimodal_features(d,h)
    first=L.multimodal_analysis_frame(frame,2)
    h[['steps','calories','distance','bpm','TENSE/ANXIOUS']]=np.nan
    changed,_=L.build_multimodal_features(d,h)
    second=L.multimodal_analysis_frame(changed,2)
    pd.testing.assert_frame_equal(first[['participant_id','date','y']],second[['participant_id','date','y']])
    assert list(MULTIMODAL_FEATURE_SETS)==['baseline_only','subjective','behavioral','physiological','all_3_modalities']
    assert len(M.frozen_splits(first))==4


def test_preprocessing_is_training_local_and_ensemble_weights_are_fixed():
    frame=frame_fixture();train=frame[frame.participant_id.ne('p0')];test=frame[frame.participant_id.eq('p0')].copy()
    model=MultimodalModel('all_3_modalities',trees=4).fit(train)
    assert model.forest.max_features=='sqrt' and model.forest.max_samples==min(1024,len(train))
    statistics=model.imputer.statistics_.copy();means=model.scaler.mean_.copy()
    test['act_steps_sum']=1e9;test['cardio_lag_rmssd']=np.nan
    pred=model.predict_all(test)
    assert np.array_equal(statistics,model.imputer.statistics_,equal_nan=True)
    assert np.array_equal(means,model.scaler.mean_)
    assert np.array_equal(pred['ensemble'],.5*(pred['ridge']+pred['random_forest']))
    assert model.train_ids.isdisjoint(set(test.participant_id))
    with pytest.raises(ValueError,match='overlap'):
        M.fit_fold(train,train.iloc[:1],trees=2)


def test_fast_forest_factory_preserves_stock_sklearn_trees_and_predictions():
    from sklearn.ensemble import RandomForestRegressor
    from app.modeling import BenchmarkRandomForestRegressor
    rng=np.random.default_rng(17)
    X=rng.normal(size=(1100,26));y=rng.normal(size=1100)
    params=dict(n_estimators=8,max_depth=6,min_samples_leaf=20,max_features='sqrt',max_samples=1024,random_state=42,n_jobs=1)
    stock=RandomForestRegressor(**params).fit(X,y)
    fast=BenchmarkRandomForestRegressor(**params).fit(X,y)
    assert np.array_equal(stock.predict(X),fast.predict(X))
    for a,b in zip(stock.estimators_,fast.estimators_):
        assert a.random_state==b.random_state
        assert np.array_equal(a.tree_.feature,b.tree_.feature)
        assert np.array_equal(a.tree_.threshold,b.tree_.threshold)
        assert np.array_equal(a.tree_.value,b.tree_.value)


def test_refit_bootstrap_holds_out_all_copies_and_refits_paired_models(monkeypatch):
    frame=frame_fixture();calls=[]
    original=M.fit_fold
    def spy(train,test,*args,**kwargs):
        assert set(train.participant_id).isdisjoint(test.participant_id)
        calls.append((len(train),tuple(sorted(train.participant_id.unique()))))
        return original(train,test,*args,**kwargs)
    monkeypatch.setattr(M,'fit_fold',spy)
    trace=[];result=M.refit_draw(frame,0,trees=2,record=trace)
    assert result['valid'] and len(result['deltas'])==12
    assert sum(result['draw_counts'])==4 and len(calls)==result['n_unique']
    assert all(r['held_out'] not in r['train_ids'] and r['train_rows']==r['expected_train_rows'] for r in trace)
    assert len(set(n for n,_ in calls))>1 or len(result['draw_counts'])==result['n_unique']


def test_permutations_shift_whole_chosen_block_on_calendar_without_history_or_target(monkeypatch):
    import app.permutation as P
    frame=frame_fixture();cohort=frame[frame.date.dt.day.ne(4)].reset_index(drop=True)
    observed=[];original=P.circular_shift_columns
    def spy(data,cols,rng):
        shifted=original(data,cols,rng)
        pd.testing.assert_frame_equal(data[['y']+MULTIMODAL_BLOCKS['history']],shifted[['y']+MULTIMODAL_BLOCKS['history']])
        observed.append(cols)
        return shifted
    monkeypatch.setattr(P,'circular_shift_columns',spy)
    first=M.permutation_draw(frame,cohort,'physiological',0,trees=2)
    second=M.permutation_draw(frame,cohort,'physiological',0,trees=2)
    assert first==second and observed[0]==MULTIMODAL_BLOCKS['physiological']
    M.permutation_draw(frame,cohort,'all_3_modalities',0,trees=2)
    assert observed[-1]==sum([MULTIMODAL_BLOCKS[b] for b in ['subjective','behavioral','physiological']],[])


def test_heldout_shap_includes_offset_and_ensemble_additivity():
    frame=frame_fixture();train=frame[frame.participant_id.ne('p0')];test=frame[frame.participant_id.eq('p0')]
    result=pd.DataFrame(M.explain_fold(train,test,trees=4,background=4))
    assert result.additivity_error.abs().max()<1e-5
    for block in MULTIMODAL_BLOCKS:
        pivot=result.pivot(index='date',columns='model',values=block)
        assert np.allclose(pivot.ensemble,.5*(pivot.ridge+pivot.random_forest),atol=1e-10)
    with pytest.raises(ValueError,match='overlap'):
        M.explain_fold(train,train.iloc[:1],trees=2)


def test_permutation_families_have_resolution_for_locked_199_shifts():
    point=pd.DataFrame([{'feature_set':name,'model':model,'participant_mae':2. if name=='baseline_only' else 1.}
                        for name in M.SETS for model in M.MODELS])
    null=[{'feature_set':name,'permutation':b,**{model:2. for model in M.MODELS}}
          for name in M.SETS[1:] for b in range(199)]
    table=M.summarise_permutations(null,point,199)
    assert table.family.value_counts().to_dict()=={'primary_single_modalities':9,'secondary_all_three':3}
    assert (table.p_holm<=.05).all() and table.p_value.eq(.005).all()


def test_smoke_runner_is_versioned_resumable_and_does_not_publish(tmp_path):
    root=Path(__file__).resolve().parents[1]
    if not (root/'data/raw/lifesnaps/daily_fitbit_sema_df_unprocessed.csv').exists():
        pytest.skip('Local raw datasets required')
    out=tmp_path/'multimodal'
    pointer=(root/'results/current_run.json').read_bytes()
    command=[sys.executable,'-B',str(root/'scripts/run_multimodal_ablation.py'),'--profile','smoke','--jobs','2','--output',str(out)]
    result=subprocess.run(command,cwd=root,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr+str([p.read_text() for p in (out/'logs').glob('*.txt')])
    m=json.loads((out/'run_manifest.json').read_text())
    assert m['status']=='complete' and m['settings']['profile']=='smoke'
    assert m['datasets']['lifesnaps']['files'] and m['row_counts']['lifesnaps']['cohort_participants']==4
    assert 'SMOKE' in (out/'SUMMARY.md').read_text(encoding='utf-8')
    intervals=pd.read_csv(out/'lifesnaps/refit_ci90.csv')
    assert (intervals.n_boot+intervals.n_boot_invalid).eq(3).all()
    assert pd.read_csv(out/'lifesnaps/permutation_tests.csv').n_perm.eq(3).all()
    assert pd.read_csv(out/'lifesnaps/metrics.csv').shape[0]==15
    assert (root/'results/current_run.json').read_bytes()==pointer
    before=(out/'run_manifest.json').read_bytes()
    subprocess.run([sys.executable,'-B',str(root/'scripts/run_multimodal_ablation.py'),'--resume',str(out)],cwd=root,check=True,capture_output=True)
    assert before==(out/'run_manifest.json').read_bytes()

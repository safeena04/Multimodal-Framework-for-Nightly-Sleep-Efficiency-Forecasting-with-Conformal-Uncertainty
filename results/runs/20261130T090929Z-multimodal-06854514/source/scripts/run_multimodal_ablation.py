"""Versioned LifeSnaps three-modality benchmark; PMData remains a reference.

Full defaults: 2,000 participant refit draws and 199 joint calendar shifts per
feature-set comparison. --profile smoke tests orchestration on a small cohort
and cannot claim publication results. Interrupted tasks are checkpointed.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_all as R


def _csv(frame,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False)


def _point_outputs(frame,predictions,folder):
    import pandas as pd
    from app.multimodal import metrics_table
    table=metrics_table(frame,predictions)
    _csv(table,folder/'metrics.csv')
    rows=[]
    for (name,model),pred in predictions.items():
        rows.append(frame[['participant_id','date','y']].assign(feature_set=name,model=model,prediction=pred))
    _csv(pd.concat(rows,ignore_index=True),folder/'oof_predictions.csv')
    return table


def prepare(output,settings):
    import pandas as pd
    from app import config,lifesnaps as L
    from app.features import build_features,labelled
    from app.data.pmdata_loader import load_pmdata
    d,h=L.load_raw(config.LIFESNAPS_DIR)
    frame,audit=L.build_multimodal_features(d,h)
    cohort=L.multimodal_analysis_frame(frame,settings['min_nights'])
    if settings['profile']=='smoke':
        ids=sorted(cohort.participant_id.unique())[:4]
        cohort=cohort[cohort.participant_id.isin(ids)].groupby('participant_id',group_keys=False).head(24).reset_index(drop=True)
    if cohort.participant_id.nunique()<3:
        raise ValueError('At least three LifeSnaps participants are required')
    frame=frame[frame.participant_id.isin(cohort.participant_id.unique())].reset_index(drop=True)
    _csv(frame,output/'lifesnaps/calendar.csv');_csv(cohort,output/'lifesnaps/cohort.csv')
    audit.update(cohort_rows=len(cohort),cohort_participants=int(cohort.participant_id.nunique()),min_nights=settings['min_nights'],
                 cohort_rule='eligible sleep outcome, >=1 prior sleep and minimum nights; no modality-completeness restriction')
    R.write_json(output/'lifesnaps/data_audit.json',audit)
    _csv(cohort.groupby('participant_id').agg(nights=('y','size'),first_date=('date','min'),last_date=('date','max')).reset_index(),output/'lifesnaps/cohort_counts.csv')
    coverage=frame.groupby('participant_id')[[c for c in frame if c not in ['participant_id','date','y']]].agg(lambda s:s.isna().mean()).reset_index()
    _csv(coverage,output/'lifesnaps/feature_missingness.csv')
    # PMData loading/selection/downloads remain unchanged. Reference-only point
    # forecasts use its existing labelled cohort; no behavioral/cardio values
    # are invented or borrowed from LifeSnaps.
    pm=labelled(build_features(load_pmdata())).copy()
    pm['y']=pm.se_next
    pm['subj_t1']=pm.stress;pm['subj_t3']=pm.stress_roll3;pm['subj_tdev']=pm.stress_dev
    pm['subj_n_answers']=pm.stress.notna().astype(float)
    if settings['profile']=='smoke':
        pm=pm[pm.participant_id.isin(sorted(pm.participant_id.unique())[:4])].groupby('participant_id',group_keys=False).head(24).reset_index(drop=True)
    cols=['participant_id','date','y','se_baseline','se_prev','se_prev_roll3','se_n_past','subj_t1','subj_t3','subj_tdev','subj_n_answers']
    _csv(pm[cols],output/'pmdata_reference/cohort.csv')
    folds=[]
    for dataset,f in [('lifesnaps',cohort),('pmdata_reference',pm)]:
        ids=sorted(f.participant_id.unique())
        for pid in ids:
            folds.append({'dataset':dataset,'held_out':pid,'train_ids':[p for p in ids if p!=pid],
                          'test_rows':int(f.participant_id.eq(pid).sum())})
    R.write_json(output/'folds.json',folds)
    R.write_json(output/'row_counts.json',{'lifesnaps':audit,'pmdata_reference':{'rows':len(pm),'participants':int(pm.participant_id.nunique())}})


def stage(name,output,settings):
    import pandas as pd
    from app import multimodal as M
    from app.checkpoints import checkpointed_map
    args=settings['trees'],settings['depth'],settings['seed']
    jobs=settings['jobs']
    cohort_path=str(output/'lifesnaps/cohort.csv');calendar_path=str(output/'lifesnaps/calendar.csv')
    def tasks(fn,arguments):
        return checkpointed_map(fn,arguments,directory=output/'checkpoints'/name,n_jobs=jobs,verbose=True)
    if name=='prepare':
        prepare(output,settings)
    elif name in ['point','pmdata_reference']:
        folder=output/('lifesnaps' if name=='point' else 'pmdata_reference')
        path=str(folder/'cohort.csv');frame=M.read_frame(path)
        sets=M.SETS if name=='point' else ['baseline_only','subjective']
        result=tasks(M.point_task,[(path,pid,*args,sets) for pid in sorted(frame.participant_id.unique())])
        predictions=M.combine_point_tasks(frame,result,sets)
        _point_outputs(frame,predictions,folder)
    elif name=='bootstrap':
        result=tasks(M.refit_task,[(cohort_path,b,*args) for b in range(settings['n_boot'])])
        point=pd.read_csv(output/'lifesnaps/metrics.csv')
        summary,draws=M.summarise_refits(result,point)
        _csv(summary,output/'lifesnaps/refit_ci90.csv');_csv(draws,output/'lifesnaps/refit_draws.csv')
    elif name=='permutations':
        result=tasks(M.permutation_task,[(calendar_path,cohort_path,key,b,*args) for key in M.SETS[1:] for b in range(settings['n_perm'])])
        point=pd.read_csv(output/'lifesnaps/metrics.csv')
        _csv(M.summarise_permutations(result,point,settings['n_perm']),output/'lifesnaps/permutation_tests.csv')
        _csv(pd.DataFrame(result),output/'lifesnaps/permutation_nulls.csv')
    elif name=='shap':
        frame=M.read_frame(cohort_path)
        result=tasks(M.shap_task,[(cohort_path,pid,*args,settings['background']) for pid in sorted(frame.participant_id.unique())])
        rows=pd.DataFrame([r for fold in result for r in fold])
        _csv(rows,output/'lifesnaps/oof_shap_blocks.csv')
        long=rows.melt(id_vars=['participant_id','date','model'],value_vars=list(M.MULTIMODAL_BLOCKS),var_name='block',value_name='signed_shap')
        long['abs_shap']=long.signed_shap.abs()
        pooled=long.groupby(['model','block']).abs_shap.mean().rename('pooled_mean_abs_block_shap')
        equal=long.groupby(['model','block','participant_id']).abs_shap.mean().groupby(['model','block']).mean().rename('equal_participant_mean_abs_block_shap')
        _csv(pd.concat([pooled,equal],axis=1).reset_index(),output/'lifesnaps/shap_block_contributions.csv')
    elif name=='summary':
        point=pd.read_csv(output/'lifesnaps/metrics.csv');ci=pd.read_csv(output/'lifesnaps/refit_ci90.csv')
        perm=pd.read_csv(output/'lifesnaps/permutation_tests.csv');shap=pd.read_csv(output/'lifesnaps/shap_block_contributions.csv')
        oof=pd.read_csv(output/'lifesnaps/oof_predictions.csv')
        expected=pd.read_csv(cohort_path)
        keys=['participant_id','date']
        for _,g in oof.groupby(['feature_set','model']):
            if len(g)!=len(expected) or g.duplicated(keys).any() or set(map(tuple,g[keys].values))!=set(map(tuple,expected[keys].values)):
                raise ValueError('Feature sets do not share identical frozen OOF keys')
            saved=point[point.feature_set.eq(g.feature_set.iloc[0])&point.model.eq(g.model.iloc[0])].iloc[0]
            error=(g.y-g.prediction).abs()
            if abs(float(error.mean())-saved.pooled_mae)>1e-10 or abs(float(error.groupby(g.participant_id).mean().mean())-saved.participant_mae)>1e-10:
                raise ValueError('Saved metrics do not reproduce OOF errors')
        explanations=pd.read_csv(output/'lifesnaps/oof_shap_blocks.csv')
        linked=explanations.merge(oof[oof.feature_set.eq('all_3_modalities')],on=keys+['model'],suffixes=('_shap','_oof'),validate='one_to_one')
        if len(linked)!=len(expected)*3 or (linked.prediction_shap-linked.prediction_oof).abs().max()>1e-8:
            raise ValueError('SHAP predictions differ from the saved held-out forecasts')
        from app.run_report import _table
        text=['# LifeSnaps three-modality forecasting benchmark','',
              '**SMOKE: orchestration only; not publication results.**' if settings['profile']=='smoke' else '**Full post-fix multimodal benchmark.**','',
              f"Run {output.name}; {len(expected)} nights, {expected.participant_id.nunique()} participants; identical LOPO folds for all five feature sets.",'',
              'Models: Ridge (alpha=1), RF and a fixed 50/50 Ridge/RF ensemble. This ensemble differs from the legacy five-member stress ensemble. '
              f"RF: {settings['trees']} trees, depth {settings['depth']}, min leaf 20, max_features=sqrt, max_samples=min(1024,n_train); seed {settings['seed']}. "
              'Point forecasts are unbounded, personal-history-anchored regression predictions. Preprocessing is fitted inside each training fold.','',
              'Target date D is the night ending that morning. Intraday inputs use D-1: activity hours 0–19; HR and tension hours 9–19. '
              'Daily activity minutes, resting HR and RMSSD use D-2. Hour 20, midnight daily HR-zone totals, temperature, SCL and Fitbit composites are excluded. '
              'No missing modality is filled globally or used to choose a different comparison cohort. Hourly coverage accompanies partial observed sums; no minimum coverage filter is imposed.','',
              'Actual sleep-start timestamps and timezone offsets are unavailable in LifeSnaps: this enforces the operational forecast cutoff, not verified bedtime. '
              'Hourly BPM SD measures variation of hourly means and is not HRV.','',
              '## LOPO forecasts','',_table(point),'',
              '## Paired participant-cluster refit-bootstrap 90% intervals','',
              f"{settings['n_boot']} draws. Negative delta favours the modality over that learner's baseline_only. Each draw refits both models on trajectory copies; all copies of the held-out person are excluded together. "
              'Equal-participant MAE is primary; pooled MAE is also reported. Ensemble reuses the same refitted member predictions; baseline fits are shared across contrasts. '
              'Percentile intervals describe repeated-participant sampling under this model protocol, not causal effects.','',_table(ci),'',
              '## Circular-shift tests','',
              f"{settings['n_perm']} permutations per comparison. Each chosen modality block moves jointly on the full participant calendar, including gaps and coverage. "
              'All-three shifts all three blocks together. Targets, sleep history, cohort keys and folds stay fixed. Null models and preprocessing are refitted; the unshifted baseline data are identical and its exact fits are reused. '
              'P=(1+count(null gain >= observed gain))/(B+1); Holm adjustment over nine primary single-modality tests; the three secondary all-three omnibus tests form a separate family, alpha<=0.05. '
              'Circular shifts require approximate stationarity; they are not arbitrary-trend or causal tests.','',_table(perm),'',
              '## Held-out SHAP block contributions','',
              'All-three models only, every held-out row. Background rows come exclusively from outer training participants. '
              'Signed feature contributions (including missing indicators) are summed within each block before taking magnitudes. '
              'The direct personal-history offset is included in the history block. Ensemble signed SHAP is the 50/50 mean before absolute aggregation. '
              'These are interventional model explanations, not causal modality effects.','',_table(shap),'',
              '## PMData reference','',
              'Existing PMData loading, downloads and strict pre-bedtime selection are unchanged. Only history and subjective stress inputs are available. '
              'Fresh reference-only point forecasts use the same learner definitions; stress scale/questionnaire and cohort differ from LifeSnaps. '
              'The 2,000-draw/199-shift multimodal inferential analysis above is LifeSnaps only.','',
              _table(pd.read_csv(output/'pmdata_reference/metrics.csv')),'',
              'Provenance: [run_manifest.json](run_manifest.json), [folds](folds.json), [data quality audit](lifesnaps/data_audit.json), '
              '[OOF predictions](lifesnaps/oof_predictions.csv), [refit draws](lifesnaps/refit_draws.csv), [SHAP rows](lifesnaps/oof_shap_blocks.csv).','']
        (output/'SUMMARY.md').write_text('\n'.join(text),encoding='utf-8')
    else:
        raise ValueError(name)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile',choices=['full','smoke'],default='full')
    ap.add_argument('--jobs',type=int,default=8)
    ap.add_argument('--n-boot',type=int,default=2000)
    ap.add_argument('--n-perm',type=int,default=199)
    ap.add_argument('--trees',type=int,default=64)
    ap.add_argument('--depth',type=int,default=6)
    ap.add_argument('--min-nights',type=int,default=20)
    ap.add_argument('--background',type=int,default=32)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--supersedes',type=Path,help='Preserved earlier attempt replaced for documented computational/protocol reasons')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--worker',help=argparse.SUPPRESS)
    args=ap.parse_args()
    if args.worker:
        output=args.output.resolve()
        stage(args.worker,output,json.loads((output/'settings.json').read_text()))
        return
    if args.resume:
        output=args.resume.resolve();m=json.loads((output/'run_manifest.json').read_text());settings=m['settings']
        if R.package_versions()!=m['packages'] or R.dataset_inventory(m['dataset_paths'])!=m['datasets']:
            raise ValueError('Dataset hashes or package versions changed')
        for p,v in m['source_hashes'].items():
            if R.sha256(output/'source'/p)!=v:
                raise ValueError('Executed source snapshot changed: '+p)
    else:
        settings={k:getattr(args,k) for k in ['profile','jobs','n_boot','n_perm','trees','depth','min_nights','background','seed']}
        settings.update(forest_max_features='sqrt',forest_max_samples='min(1024,n_train)',
                        permutation_families='primary single modalities (9); secondary all-three omnibus (3)')
        if args.profile=='smoke':settings.update(n_boot=3,n_perm=3,trees=4,background=4)
        if min(settings[k] for k in ['jobs','n_boot','n_perm','trees','depth','min_nights','background'])<1:
            raise ValueError('Counts and hyperparameters must be positive')
        if args.profile=='full' and (args.n_boot<2000 or args.n_perm<199):
            raise ValueError('Full runs require >=2000 refit draws and >=199 permutations')
        git,patch=R.git_info()
        output=(args.output or ROOT/'results/runs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-multimodal-'+git['commit'][:8])).resolve()
        output.mkdir(parents=True,exist_ok=False);(output/'logs').mkdir();(output/'source').mkdir()
        paths={name:str(Path(os.environ.get(env,ROOT/'data/raw'/name)).resolve()) for name,env in [('pmdata','S2S_PMDATA_DIR'),('lifesnaps','S2S_LIFESNAPS_DIR')]}
        datasets=R.dataset_inventory(paths)
        if not all(v['available'] for v in datasets.values()):raise ValueError('LifeSnaps and PMData reference inputs are required')
        env={k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PYTHONDONTWRITEBYTECODE','PYTHONUNBUFFERED']}
        env.update(S2S_PMDATA_DIR=paths['pmdata'],S2S_LIFESNAPS_DIR=paths['lifesnaps'],
                   S2S_RESULTS_DIR=str(output),S2S_MODELS_DIR=str(output/'models'),S2S_PROCESSED_DIR=str(output/'processed'),
                   LOKY_MAX_CPU_COUNT=str(settings['jobs']),S2S_PMDATA_NIGHT_FILTER='true',S2S_NIGHT_START_HOUR='18',S2S_NIGHT_END_HOUR='6',
                   S2S_MIN_TIME_IN_BED_MIN='180',S2S_PMDATA_TIMEZONE='Europe/Oslo',S2S_PMDATA_STRESS_HIGHER_IS_RELAXED='true',
                   S2S_HIGH_STRESS_LEVEL='4',S2S_BASELINE_HALFLIFE_DAYS='7',S2S_SHRINK_K='7',S2S_RANDOM_STATE=str(settings['seed']))
        m={'schema_version':1,'run_id':output.name,'created_at':R.utc_now(),'status':'pending','settings':settings,'git':git,
           'python':sys.version,'packages':R.package_versions(),'dataset_paths':paths,'datasets':datasets,
           'source_hashes':R.snapshot_source(output/'source'),'execution_environment':env,
           'seeds':{'model':settings['seed'],'refit':'20240601 + replicate','permutation':'20240601 + 100000 + replicate','SHAP_background':20240601},
           'ensemble':'fixed 0.5 Ridge + 0.5 RF; no learned weights',
           'stages':{name:{'status':'pending'} for name in ['prepare','point','pmdata_reference','bootstrap','permutations','shap','summary']}}
        if args.supersedes:
            previous=args.supersedes.resolve()
            prior=json.loads((previous/'run_manifest.json').read_text())
            m['supersedes']={'run_id':prior['run_id'],'manifest_sha256':R.sha256(previous/'run_manifest.json'),
                             'reason':'Bounded RF sampling after measured compute cost; same cohort, features and inference counts. '
                                      'Nine primary modality and three secondary omnibus tests declared before permutation evaluation.'}
        (output/'source.patch').write_bytes(patch)
        R.write_json(output/'settings.json',settings);R.write_json(output/'run_manifest.json',m)
    print('RUN DIRECTORY',output,flush=True)
    with R.run_lock(output):
        for rec in m['stages'].values():
            if rec['status']=='complete':
                for path,v in rec['artifacts'].items():
                    if R.sha256(output/path)!=v:raise ValueError('Completed artifact changed: '+path)
        if m['status']=='complete':
            print('Completed run verified; no changes',flush=True);return
        m['status']='running';R.write_json(output/'run_manifest.json',m)
        for name,rec in m['stages'].items():
            if rec['status']=='complete':continue
            rec.update(status='running',started_at=R.utc_now())
            command=[sys.executable,'-B',str(output/'source/scripts/run_multimodal_ablation.py'),'--worker',name,'--output',str(output)]
            rec.update(command=command,log='logs/'+name+'.txt')
            R.write_json(output/'run_manifest.json',m);print('START',name,flush=True)
            with (output/'logs'/f'{name}.txt').open('ab') as log:
                p=subprocess.run(command,cwd=output/'source',env={**os.environ,**m['execution_environment']},stdout=log,stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if p.returncode:
                rec.update(status='failed',completed_at=R.utc_now());m['status']='failed';R.write_json(output/'run_manifest.json',m)
                raise RuntimeError(name+' failed; see '+rec['log'])
            patterns={'prepare':['lifesnaps/calendar.csv','lifesnaps/cohort.csv','lifesnaps/cohort_counts.csv','lifesnaps/feature_missingness.csv','lifesnaps/data_audit.json','pmdata_reference/cohort.csv','folds.json','row_counts.json'],
                      'point':['lifesnaps/metrics.csv','lifesnaps/oof_predictions.csv'], 'pmdata_reference':['pmdata_reference/metrics.csv','pmdata_reference/oof_predictions.csv'],
                      'bootstrap':['lifesnaps/refit_ci90.csv','lifesnaps/refit_draws.csv'], 'permutations':['lifesnaps/permutation_tests.csv','lifesnaps/permutation_nulls.csv'],
                      'shap':['lifesnaps/oof_shap_blocks.csv','lifesnaps/shap_block_contributions.csv'],'summary':['SUMMARY.md']}[name]
            rec.update(status='complete',completed_at=R.utc_now(),artifacts={f:R.sha256(output/f) for f in patterns})
            if name=='prepare':m['row_counts']=json.loads((output/'row_counts.json').read_text())
            R.write_json(output/'run_manifest.json',m);print('DONE',name,flush=True)
        m.update(status='complete',completed_at=R.utc_now());R.write_json(output/'run_manifest.json',m)
        print('COMPLETE',output,flush=True)


if __name__=='__main__':main()

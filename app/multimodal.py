"""Frozen-cohort multimodal forecasting, paired refits, calendar nulls and OOF SHAP.

All deltas are model MAE minus that learner's baseline_only MAE (negative
favours the modality). The primary permutation statistic is the opposite sign,
equal-participant MAE improvement. No causal interpretation is implied.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from app.features import MULTIMODAL_BLOCKS, MULTIMODAL_FEATURE_SETS
from app.modeling import MultimodalModel

MODELS = ['ridge', 'random_forest', 'ensemble']
SETS = list(MULTIMODAL_FEATURE_SETS)
SEED = 20240601


def frozen_splits(frame):
    ids = sorted(frame.participant_id.unique())
    if len(ids) < 3:
        raise ValueError('Multimodal LOPO needs at least three participants')
    return [(np.flatnonzero(frame.participant_id.ne(pid)), np.flatnonzero(frame.participant_id.eq(pid))) for pid in ids]


def fit_fold(train, test, feature_sets=SETS, *, trees=64, depth=6, seed=42):
    if set(train.participant_id) & set(test.participant_id):
        raise ValueError('Training/test participants overlap, including resampled copies')
    result = {}
    for name in feature_sets:
        model = MultimodalModel(name, seed, trees, depth).fit(train)
        result[name] = model.predict_all(test)
    return result


def crossfit(frame, feature_sets=SETS, *, trees=64, depth=6, seed=42):
    predictions = {(name, model): np.full(len(frame), np.nan) for name in feature_sets for model in MODELS}
    for tr, te in frozen_splits(frame):
        fitted = fit_fold(frame.iloc[tr], frame.iloc[te], feature_sets, trees=trees, depth=depth, seed=seed)
        for name in feature_sets:
            for model in MODELS:
                predictions[name, model][te] = fitted[name][model]
    return predictions


def metrics_table(frame, predictions):
    y, rows = frame.y.to_numpy(float), []
    for (name, model), pred in predictions.items():
        error = np.abs(y-pred)
        rows.append({'feature_set': name, 'model': model, 'n_rows': len(frame),
                     'n_participants': int(frame.participant_id.nunique()), 'pooled_mae': float(error.mean()),
                     'rmse': float(np.sqrt(mean_squared_error(y,pred))), 'r2': float(r2_score(y,pred)),
                     'participant_mae': float(pd.Series(error).groupby(frame.participant_id.to_numpy()).mean().mean())})
    table = pd.DataFrame(rows)
    for metric in ['pooled_mae','participant_mae']:
        base = table[table.feature_set.eq('baseline_only')].set_index('model')[metric]
        table['delta_'+metric] = table[metric]-table.model.map(base)
    return table


def refit_draw(frame, replicate, *, trees=64, depth=6, seed=42, record=None):
    """Draw whole participants; rerun LOPO with every copy held out together.

    Train rows are actual trajectory copies, not merely reweighted fixed OOF
    errors. Ridge/RF fits are shared with their fixed-weight ensemble; baseline
    fits are shared across the four paired modality contrasts.
    """
    ids = sorted(frame.participant_id.unique())
    draw = np.random.default_rng(SEED+replicate).choice(len(ids),len(ids),replace=True)
    counts = Counter(ids[i] for i in draw)
    if len(counts)<2:
        return {'replicate':replicate, 'valid':False, 'reason':'fewer than two unique participants', 'deltas':[]}
    index = {pid: np.flatnonzero(frame.participant_id.eq(pid)) for pid in counts}
    total = {(name,model): [0.,0.] for name in SETS for model in MODELS}
    denominator = sum(counts[pid]*len(index[pid]) for pid in counts)
    for held_out in sorted(counts):
        tr = np.concatenate([index[pid] for pid in sorted(counts) if pid!=held_out for _ in range(counts[pid])])
        te = index[held_out]
        train, test = frame.iloc[tr], frame.iloc[te]
        if record is not None:
            record.append({'held_out':held_out,'train_ids':set(train.participant_id),'train_rows':len(train),
                           'expected_train_rows':sum(counts[p]*len(index[p]) for p in counts if p!=held_out)})
        fitted = fit_fold(train,test,trees=trees,depth=depth,seed=seed)
        for name in SETS:
            for model in MODELS:
                error = np.abs(test.y.to_numpy(float)-fitted[name][model])
                total[name,model][0] += counts[held_out]*error.sum()/denominator
                total[name,model][1] += counts[held_out]*error.mean()/len(ids)
    rows=[]
    for name in SETS[1:]:
        for model in MODELS:
            rows.append({'feature_set':name,'model':model,
                         'delta_pooled_mae':float(total[name,model][0]-total['baseline_only',model][0]),
                         'delta_participant_mae':float(total[name,model][1]-total['baseline_only',model][1])})
    return {'replicate':replicate,'valid':True,'n_unique':len(counts),
            'min_train_participants':len(counts)-1,'draw_counts':[int(counts.get(pid,0)) for pid in ids], 'deltas':rows}


def summarise_refits(draws, point):
    valid = [d for d in draws if d['valid']]
    if not valid:
        raise ValueError('No valid participant refit draws')
    table = pd.DataFrame([dict(r,replicate=d['replicate']) for d in valid for r in d['deltas']])
    rows=[]
    for (name,model), g in table.groupby(['feature_set','model'],sort=False):
        p=point[point.feature_set.eq(name)&point.model.eq(model)].iloc[0]
        for metric in ['delta_pooled_mae','delta_participant_mae']:
            lo,hi=np.quantile(g[metric],[.05,.95])
            rows.append({'feature_set':name,'model':model,'metric':metric,'estimate':float(p[metric]),
                         'ci90_lo':float(lo),'ci90_hi':float(hi),'n_boot':len(valid),
                         'bootstrap_mean':float(g[metric].mean()),'bootstrap_sd':float(g[metric].std(ddof=1)),
                         'bootstrap_bias':float(g[metric].mean()-p[metric]),
                         'n_boot_invalid':len(draws)-len(valid),'interval_method':'paired_participant_cluster_refit_percentile'})
    return pd.DataFrame(rows),table


@lru_cache(maxsize=4)
def read_frame(path):
    return pd.read_csv(path,parse_dates=['date'])


def refit_task(path,replicate,trees,depth,seed):
    return refit_draw(read_frame(path),replicate,trees=trees,depth=depth,seed=seed)


def point_task(path,pid,trees,depth,seed,feature_sets=SETS):
    frame=read_frame(path)
    fitted=fit_fold(frame[frame.participant_id.ne(pid)],frame[frame.participant_id.eq(pid)],feature_sets,
                    trees=trees,depth=depth,seed=seed)
    return {'participant_id':pid,'predictions':{name:{model:v.tolist() for model,v in values.items()} for name,values in fitted.items()}}


def combine_point_tasks(frame,results,feature_sets=SETS):
    predictions={(name,model):np.full(len(frame),np.nan) for name in feature_sets for model in MODELS}
    seen=set()
    for result in results:
        pid=result['participant_id']
        if pid in seen:
            raise ValueError('Duplicate outer fold result')
        seen.add(pid)
        idx=np.flatnonzero(frame.participant_id.eq(pid))
        for name in feature_sets:
            for model in MODELS:
                predictions[name,model][idx]=result['predictions'][name][model]
    if seen!=set(frame.participant_id) or not all(np.isfinite(v).all() for v in predictions.values()):
        raise ValueError('Incomplete outer-fold predictions')
    return predictions


def permutation_draw(calendar, cohort, name, replicate, *, trees=64,depth=6,seed=42):
    from app.permutation import circular_shift_columns
    cols = sum([MULTIMODAL_BLOCKS[b] for b in ['subjective','behavioral','physiological']],[]) if name=='all_3_modalities' else MULTIMODAL_BLOCKS[name]
    # One shift per person moves the entire chosen block jointly, including
    # missingness/coverage and lagged fields. The target and history never move.
    shifted = circular_shift_columns(calendar,cols,np.random.default_rng(SEED+100000+replicate))
    keys = pd.MultiIndex.from_frame(shifted[['participant_id','date']])
    locations = keys.get_indexer(pd.MultiIndex.from_frame(cohort[['participant_id','date']]))
    if (locations<0).any():
        raise ValueError('Frozen cohort key absent from calendar')
    null = shifted.iloc[locations].reset_index(drop=True)
    predictions = crossfit(null,[name],trees=trees,depth=depth,seed=seed)
    y = cohort.y.to_numpy(float)
    return {'feature_set':name,'permutation':replicate,
            **{model:float(pd.Series(np.abs(y-predictions[name,model])).groupby(cohort.participant_id.to_numpy()).mean().mean())
               for model in MODELS}}


def permutation_task(calendar_path,cohort_path,name,replicate,trees,depth,seed):
    return permutation_draw(read_frame(calendar_path),read_frame(cohort_path),name,replicate,trees=trees,depth=depth,seed=seed)


def summarise_permutations(draws,point,n_perm):
    from app.comparison import holm_adjust
    nulls=pd.DataFrame(draws); rows=[]
    for name in SETS[1:]:
        for model in MODELS:
            p=point[point.model.eq(model)].set_index('feature_set').participant_mae
            obs=float(p.baseline_only-p[name])
            null=p.baseline_only-nulls.loc[nulls.feature_set.eq(name),model].to_numpy(float)
            if len(null)!=n_perm or not np.isfinite(null).all():
                raise ValueError('Incomplete or nonfinite permutation null')
            rows.append({'feature_set':name,'model':model,'observed_participant_mae_gain':obs,
                         'null_mean_gain':float(null.mean()),'p_value':float((1+(null>=obs).sum())/(n_perm+1)),
                         'n_perm':n_perm,'method':'within_participant_joint_calendar_circular_shift',
                         'baseline_reuse':'identical unshifted training data and history; cached exact baseline fits'})
    out=pd.DataFrame(rows)
    # 199 shifts give minimum raw p=.005. Pooling all 12 tests would make
    # Holm rejection impossible (minimum adjusted p=.06). Primary modality
    # contrasts form one family of nine; all-three omnibus tests are a separate
    # secondary family of three. This grouping is fixed before null evaluation.
    out['family']=np.where(out.feature_set.eq('all_3_modalities'),'secondary_all_three','primary_single_modalities')
    out['p_holm']=np.nan
    for _,idx in out.groupby('family').groups.items():
        out.loc[idx,'p_holm']=holm_adjust(out.loc[idx,'p_value'])
    return out


def explain_fold(train,test,*,trees=64,depth=6,seed=42,background=32):
    """Explain every held-out row; train-only backgrounds, with additive anchor.

    Group missing indicators into their source features, sum signed feature SHAP
    within blocks, THEN take absolute values for block contribution summaries.
    The fixed-weight ensemble's signed values are the mean of member values.
    """
    import shap
    if set(train.participant_id)&set(test.participant_id):
        raise ValueError('SHAP training and held-out participants overlap')
    model=MultimodalModel('all_3_modalities',seed,trees,depth).fit(train)
    rng=np.random.default_rng(SEED)
    bg=train.iloc[rng.choice(len(train),size=min(background,len(train)),replace=False)]
    bg_imp=model.imputer.transform(model.design(bg));te_imp=model.imputer.transform(model.design(test))
    names=list(model.imputer.get_feature_names_out(model.features))
    linear=shap.LinearExplainer(model.ridge,shap.maskers.Independent(model.scaler.transform(bg_imp),max_samples=len(bg)))
    tree=shap.TreeExplainer(model.forest,data=shap.maskers.Independent(bg_imp,max_samples=len(bg)),feature_perturbation='interventional')
    values={'ridge':np.asarray(linear.shap_values(model.scaler.transform(te_imp))),
            'random_forest':np.asarray(tree.shap_values(te_imp,check_additivity=True))}
    expected={'ridge':float(np.ravel(linear.expected_value)[0]),'random_forest':float(np.ravel(tree.expected_value)[0])}
    values['ensemble']=.5*(values['ridge']+values['random_forest'])
    expected['ensemble']=.5*(expected['ridge']+expected['random_forest'])
    anchor_mean=float(model.anchor(bg).mean())
    predictions=model.predict_all(test);rows=[]
    for kind in MODELS:
        blocks={block:np.zeros(len(test)) for block in MULTIMODAL_BLOCKS}
        for j,name in enumerate(names):
            base=str(name).removeprefix('missingindicator_')
            block=next(b for b,cols in MULTIMODAL_BLOCKS.items() if base in cols)
            blocks[block]+=values[kind][:,j]
        blocks['history']+=model.anchor(test)-anchor_mean
        expected_value=expected[kind]+anchor_mean
        reconstructed=expected_value+sum(blocks.values())
        if not np.allclose(reconstructed,predictions[kind],atol=1e-5,rtol=0):
            raise ValueError('Block SHAP does not reconstruct held-out predictions')
        for i,row in enumerate(test.itertuples()):
            rows.append({'participant_id':row.participant_id,'date':str(pd.Timestamp(row.date).date()),'model':kind,
                         'expected':expected_value,'prediction':float(predictions[kind][i]),
                         'additivity_error':float(reconstructed[i]-predictions[kind][i]),
                         **{block:float(v[i]) for block,v in blocks.items()}})
    return rows


def shap_task(path,pid,trees,depth,seed,background):
    frame=read_frame(path)
    return explain_fold(frame[frame.participant_id.ne(pid)],frame[frame.participant_id.eq(pid)],
                        trees=trees,depth=depth,seed=seed,background=background)

"""Array-based evaluation of the existing median/indicator/scaled ridge contrast.

No hyperparameters or inferential rules change. Training medians, missingness
indicators, scaling, and ridge are refitted independently in every supplied fold.
The ordinary sklearn/DataFrame implementations remain regression-test oracles.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler

from app import config


def ridge_predictions(train, target, *tests):
    """Match SimpleImputer(median, add_indicator=True), StandardScaler, Ridge(1)."""
    train = np.asarray(train, dtype=float)
    missing = np.isnan(train)
    keep = ~missing.all(axis=0)
    indicators = missing.any(axis=0)
    medians = np.nanmedian(train[:, keep], axis=0)
    def impute(values):
        values = np.asarray(values, dtype=float)
        selected = values[:, keep]
        selected = np.where(np.isnan(selected), medians, selected)
        return np.column_stack([selected, np.isnan(values[:, indicators]).astype(float)])
    scaler = StandardScaler()
    fitted = scaler.fit_transform(impute(train))
    # Same centred dense ridge normal equations used by sklearn's Cholesky solver.
    x_mean = fitted.mean(axis=0)
    target = np.asarray(target, float)
    y_mean = target.mean()
    centred = fitted - x_mean
    gram = centred.T @ centred
    gram.flat[::len(gram) + 1] += 1.0
    coefficients = solve(gram, centred.T @ (target - y_mean), assume_a="pos")
    intercept = y_mean - x_mean @ coefficients
    return [scaler.transform(impute(test)) @ coefficients + intercept for test in tests]


def lifesnaps_effects(frame, splits):
    """Exactly the unclipped E14 ridge contrast, without unrelated predictions/metrics."""
    y = frame["y"].to_numpy(float)
    baseline = frame["baseline"].to_numpy(float)
    x = frame[["t1", "t3", "tdev"]].to_numpy(float)
    others, count, mean = (frame[c].to_numpy(float) for c in ["_o_sum", "_o_n", "_past_mean"])
    zero = np.column_stack([np.zeros(len(frame)), others / (count + 1), -mean])
    one = np.column_stack([np.ones(len(frame)), (others + 1) / (count + 1), 1 - mean])
    effect = np.full(len(frame), np.nan)
    for tr, te in splits:
        btr = np.where(np.isnan(baseline[tr]), y[tr].mean(), baseline[tr])
        bte = np.where(np.isnan(baseline[te]), y[tr].mean(), baseline[te])
        p0, p1 = ridge_predictions(np.column_stack([x[tr], btr]), y[tr] - btr,
                                  np.column_stack([zero[te], bte]), np.column_stack([one[te], bte]))
        effect[te] = p0 - p1
    return effect


def pmdata_gains(frame, splits):
    """Exactly the default stress_baseline/expanding/unweighted ridge gain (with clipping)."""
    columns = ["stress", "stress_roll3", "stress_delta", "stress_dev", "stress_z", "stress_streak", "stress_lag1", "se_baseline"]
    raw = frame[columns].to_numpy(float)
    y = frame.se_next.to_numpy(float)
    stress = raw[:, 0]
    s = np.maximum(stress - 1, 1)
    counterfactual = raw.copy()
    counterfactual[:, 0] = s
    counterfactual[:, 1] = (frame._roll3_sum_others.to_numpy(float) + s) / (frame._roll3_n.to_numpy(float) + 1)
    counterfactual[:, 2] = s - raw[:, 6]
    counterfactual[:, 3] = s - frame._past_mean.to_numpy(float)
    sd = frame._past_std.to_numpy(float)
    counterfactual[:, 4] = counterfactual[:, 3] / np.where(sd > 0, sd, np.nan)
    counterfactual[:, 5] = np.where(s >= config.HIGH_STRESS_LEVEL, frame._prev_streak.to_numpy(float) + 1, 0.)
    _, ids = np.unique(frame.participant_id.to_numpy(), return_inverse=True)
    gain = np.full(len(frame), np.nan)
    for tr, te in splits:
        mean_y = y[tr].mean()
        mean_s = np.nanmean(stress[tr])
        valid = ~np.isnan(stress[tr])
        n = np.bincount(ids[tr][valid], minlength=ids.max()+1)
        sums = np.bincount(ids[tr][valid], weights=stress[tr][valid], minlength=len(n))
        person_means = sums / np.maximum(n, 1)
        within = stress[tr] - person_means[ids[tr]]
        within_sd = float(np.nanstd(within, ddof=1)) or 1.
        def prepare(values, rows):
            values = values[rows].copy()
            values[:, 3] = np.where(np.isnan(values[:, 3]), values[:, 0] - mean_s, values[:, 3])
            values[:, 4] = np.where(np.isnan(values[:, 4]), values[:, 3] / within_sd, values[:, 4])
            values[:, 7] = np.where(np.isnan(values[:, 7]), mean_y, values[:, 7])
            return values
        xtr, xte, xcf = prepare(raw, tr), prepare(raw, te), prepare(counterfactual, te)
        original, changed = ridge_predictions(xtr, y[tr] - xtr[:, 7], xte, xcf)
        gain[te] = np.clip(xcf[:, 7] + changed, 0, 100) - np.clip(xte[:, 7] + original, 0, 100)
    return np.where(stress >= 2, gain, np.nan)

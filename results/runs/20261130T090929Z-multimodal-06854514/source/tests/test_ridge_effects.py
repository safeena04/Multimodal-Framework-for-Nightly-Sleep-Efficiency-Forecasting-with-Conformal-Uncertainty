"""Acceleration must reproduce the established sklearn/DataFrame estimator."""
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import evaluation as E, lifesnaps as L
from app.data.synthetic import SCMConfig, generate
from app.features import build_features, labelled
from app.ridge_effects import ridge_predictions, pmdata_gains, lifesnaps_effects


def test_effect_only_boosting_cv_and_parallel_permutations_match_original_calculation():
    frame = labelled(build_features(generate(SCMConfig(n_participants=4, n_days=22, seed=52))))
    kw = {"kind": "hgb_monotone"}
    splits = E.participant_splits(frame)
    oracle = E.participant_cv(frame, kw, splits=splits, calibrate=False)["gain"]
    assert np.array_equal(E.crossfit_stress_gains(frame, kw, splits), oracle, equal_nan=True)
    serial = E.stress_permutation_test(frame, kw, n_perm=3, seed=11, n_jobs=1)
    parallel = E.stress_permutation_test(frame, kw, n_perm=3, seed=11, n_jobs=2)
    assert serial == parallel


def test_parallel_outer_folds_preserve_calibrated_predictions_and_order():
    frame = labelled(build_features(generate(SCMConfig(n_participants=4, n_days=22, seed=53))))
    serial = E.participant_cv(frame, {"kind": "ridge"}, n_jobs=1)
    parallel = E.participant_cv(frame, {"kind": "ridge"}, n_jobs=2)
    for key in ["pred", "curves", "gain"]:
        assert np.array_equal(serial[key], parallel[key], equal_nan=True)
    assert serial["fold_info"] == parallel["fold_info"]
    assert serial["metrics"] == parallel["metrics"]


def test_array_preprocessing_matches_sklearn_including_dropped_empty_features():
    rng = np.random.default_rng(42)
    train, test = rng.normal(size=(80, 8)), rng.normal(size=(15, 8))
    train[::3, 0] = np.nan; test[::4, 0] = np.nan
    train[:, 3] = np.nan; test[:, 3] = np.nan
    train[:, 5] = 0.; test[:, 5] = 0.
    y = rng.normal(size=80)
    oracle = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.)).fit(train, y)
    assert np.allclose(ridge_predictions(train, y, test)[0], oracle.predict(test), atol=1e-12, rtol=0)


@pytest.mark.parametrize("shift", [False, True])
def test_pmdata_contrasts_match_full_cv_with_missing_history_and_clipping(shift):
    frame = labelled(build_features(generate(SCMConfig(n_participants=5, n_days=45, seed=52))))
    if shift:
        from app.permutation import circular_shift_columns
        from app.features import STRESS_FEATURES, LAG_FEATURES, _HELPERS
        frame = circular_shift_columns(frame, STRESS_FEATURES+LAG_FEATURES+_HELPERS, np.random.default_rng(17))
    splits = E.participant_splits(frame)
    oracle = E.participant_cv(frame, {"kind": "ridge"}, splits=splits, calibrate=False)["gain"]
    fast = pmdata_gains(frame, splits)
    assert np.allclose(fast, oracle, atol=1e-10, rtol=0, equal_nan=True)
    clipped = frame.copy(); clipped["se_next"] *= 5
    oracle = E.participant_cv(clipped, {"kind": "ridge"}, splits=splits, calibrate=False)["gain"]
    assert np.allclose(pmdata_gains(clipped, splits), oracle, atol=1e-10, rtol=0, equal_nan=True)


@pytest.mark.parametrize("shift", [False, True])
def test_lifesnaps_contrasts_match_full_cv(shift):
    from tests.test_lifesnaps import _synthetic_study
    _, panel = _synthetic_study(n_people=5, n_nights=45, beta=3., seed=44)
    frame = L.analysis_frame(L.features_from_panel(panel), 20)
    frame.loc[frame.index[::7], "baseline"] = np.nan
    if shift:
        frame = L.shuffled_within_participant(frame, np.random.default_rng(5))
    splits = E.participant_splits(frame)
    oracle = L.fit_predict(frame, "ridge", splits)["effect"]
    assert np.allclose(lifesnaps_effects(frame, splits), oracle, atol=1e-10, rtol=0, equal_nan=True)

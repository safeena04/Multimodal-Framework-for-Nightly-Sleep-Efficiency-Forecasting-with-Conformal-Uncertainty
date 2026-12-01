"""Subject isolation, longitudinal null transformations, and revised inference outputs."""
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import config, evaluation as E, lifesnaps as L, modeling as M, refit_bootstrap as RB, shap_stability as S
from app.data.synthetic import SCMConfig, generate
from app.features import build_features, labelled
from app.permutation import circular_shift_columns


def features(n=5):
    return labelled(build_features(generate(SCMConfig(n_participants=n, n_days=25, seed=17))))


@pytest.mark.parametrize("kind", ["ridge", "ensemble"])
@pytest.mark.parametrize("extra_only", [False, True])
def test_every_stack_calibration_and_augmentation_stage_excludes_held_out_subjects(monkeypatch, kind, extra_only):
    monkeypatch.setattr(M, "ENSEMBLE_MEMBERS", ["ridge", "personal_baseline"])
    calls, predictions = [], []
    original_core, original_predict = M.S2SModel._fit_core, M.S2SModel.predict

    def augment(train):
        sources = set(train.participant_id)
        calls.append(sources)
        extra = train.copy()
        extra["participant_id"] = "aug_" + extra["participant_id"]
        return extra

    def core(model, train, augment_fn=None, train_only_extra=False):
        model.audit_real_ids = set(train.participant_id)
        start = len(calls)
        result = original_core(model, train, augment_fn, train_only_extra)
        model.audit_augmentation_sources = set().union(*calls[start:])
        return result

    def predict(model, test):
        test_ids = set(test.participant_id)
        assert test_ids.isdisjoint(model.audit_real_ids)
        assert test_ids.isdisjoint(model.audit_augmentation_sources)
        predictions.append((model.kind, len(model.audit_real_ids), test_ids))
        return original_predict(model, test)

    monkeypatch.setattr(M.S2SModel, "_fit_core", core)
    monkeypatch.setattr(M.S2SModel, "predict", predict)
    data = features()
    result = E.participant_cv(data, {"kind": kind}, augment_fn=augment, train_only_extra=extra_only)
    assert result["metrics"]["n_folds"] == 5 and np.isfinite(result["pred"]).all()
    assert calls and predictions
    # Augmenters see original subjects only and are refitted on strictly smaller inner folds.
    assert all(not any(pid.startswith("aug_") for pid in ids) for ids in calls)
    assert {3, 4} <= {len(ids) for ids in calls}
    if kind == "ensemble" and not extra_only:
        assert 2 in {len(ids) for ids in calls}


def test_calibration_residuals_do_not_reuse_weight_training_oof(monkeypatch):
    monkeypatch.setattr(M, "ENSEMBLE_MEMBERS", ["ridge", "personal_baseline"])
    data = features(4)
    model = M.S2SModel(kind="ensemble").fit(data, calibrate=False)
    # Corrupting the weight-training OOF cache cannot change freshly nested calibration.
    model._oof[:] = np.nan
    model._calibrate(data)
    expected = np.empty(len(data))
    for tr, te in E.participant_splits(data):
        fold = M.S2SModel(kind="ensemble").fit(data.iloc[tr], calibrate=False)
        expected[te] = data.se_next.to_numpy()[te] - fold.predict(data.iloc[te])
    assert np.allclose(model.cal_residuals, expected)
    assert len(model.cal_residuals) == len(data)


def test_synthetic_only_ensemble_weights_use_only_synthetic_targets(monkeypatch):
    monkeypatch.setattr(M, "ENSEMBLE_MEMBERS", ["ridge", "personal_baseline"])
    seen = []
    original = M.nnls
    def nnls(predictions, targets):
        seen.append(targets.copy())
        return original(predictions, targets)
    def augment(train):
        return train.assign(participant_id="aug_" + train.participant_id, se_next=50.)
    monkeypatch.setattr(M, "nnls", nnls)
    model = M.S2SModel(kind="ensemble").fit(features(4), augment_fn=augment, train_only_extra=True)
    assert seen and all(np.all(targets == 50.) for targets in seen)
    assert len(model.cal_residuals) == len(features(4))


def test_pipeline_passes_unaugmented_real_rows_and_calibrates_scm_per_inner_fold(monkeypatch):
    from app import pipeline
    data = features(4)
    sources, fit_inputs = [], []
    original_calibrate = pipeline.calibrate_from_real
    original_fit = M.S2SModel.fit
    def calibrate(train):
        sources.append(set(train.participant_id))
        return original_calibrate(train)
    def fit(model, frame, *args, **kwargs):
        fit_inputs.append((set(frame.participant_id), kwargs.get("augment_fn")))
        return original_fit(model, frame, *args, **kwargs)
    monkeypatch.setattr(pipeline, "calibrate_from_real", calibrate)
    monkeypatch.setattr(M.S2SModel, "fit", fit)
    monkeypatch.setattr(pipeline, "block_permutation_importance", lambda *args: {})
    # Already engineered data is supplied so this check isolates training orchestration.
    monkeypatch.setattr(pipeline, "build_features", lambda frame: frame)
    model, _ = pipeline.train_and_report(data, "ridge", "stress_baseline", evaluate=False,
                                         augment_ratio=.5, source="pmdata")
    assert len(fit_inputs) == 1 and fit_inputs[0][0] == set(data.participant_id)
    assert callable(fit_inputs[0][1])
    assert len(sources) == 5 and sorted(map(len, sources)) == [3, 3, 3, 3, 4]
    assert all(ids <= set(data.participant_id) for ids in sources)
    assert len(model.cal_residuals) == len(data)


@pytest.mark.parametrize("n", [1, 2])
def test_insufficient_calibration_subjects_raise_before_fitting(n):
    with pytest.raises(ValueError, match="at least 3 participants"):
        M.S2SModel(kind="ridge").fit(features(n))
    with pytest.raises(ValueError, match="at least 3 participants"):
        M.S2SModel(kind="ensemble")._calibrate(features(n))


def test_invalid_outer_splits_are_rejected():
    data = features(4)
    with pytest.raises(ValueError, match="disjoint"):
        E.participant_cv(data, {"kind": "ridge"}, splits=[(np.arange(len(data)-1), np.array([len(data)-1]))])


def test_circular_shift_preserves_order_and_joint_features_not_arbitrary_shuffle():
    frame = pd.DataFrame({"participant_id": np.repeat(["a", "b"], 8),
                          "date": list(pd.date_range("2021-01-01", periods=8))*2,
                          "x": np.r_[np.arange(8), np.arange(8)+10], "y": np.arange(16)})
    frame["helper"] = frame.x * 3
    # Deliberately unsorted rows and non-default index.
    frame = frame.sample(frac=1, random_state=2).set_axis(np.arange(100, 116))
    shifted = circular_shift_columns(frame, ["x", "helper"], np.random.default_rng(5))
    pd.testing.assert_series_equal(frame.y, shifted.y)
    pd.testing.assert_series_equal(frame.date, shifted.date)
    assert np.array_equal(shifted.helper, shifted.x*3)
    for pid in ["a", "b"]:
        before = frame[frame.participant_id == pid].sort_values("date").x.to_numpy()
        after = shifted[shifted.participant_id == pid].sort_values("date").x.to_numpy()
        assert any(np.array_equal(after, np.roll(before, k)) for k in range(1, 8))
        assert np.dot(before, np.roll(before, 1)) == np.dot(after, np.roll(after, 1))


def test_calendar_gaps_are_rotated_not_compressed():
    frame = pd.DataFrame({"participant_id": ["a", "a"], "date": pd.to_datetime(["2021-01-01", "2021-01-03"]), "x": [1., 3.]})
    class OneDay:
        def integers(self, low, high):
            assert (low, high) == (1, 3)
            return 1
    shifted = circular_shift_columns(frame, ["x"], OneDay())
    assert shifted.x.iloc[0] == 3 and pd.isna(shifted.x.iloc[1])


def test_pmdata_and_lifesnaps_tests_call_circular_shift_with_deterministic_seeds(monkeypatch):
    import app.permutation as P
    calls = []
    original = P.circular_shift_columns
    def spy(frame, columns, rng, **kwargs):
        result = original(frame, columns, rng, **kwargs)
        calls.append((columns, result.copy()))
        return result
    monkeypatch.setattr(P, "circular_shift_columns", spy)
    data = features(4)
    first = E.stress_permutation_test(data, {"kind": "ridge"}, n_perm=3, seed=7)
    second = E.stress_permutation_test(data, {"kind": "ridge"}, n_perm=3, seed=7)
    assert first == second and len(calls) == 6
    fr = pd.DataFrame({"participant_id": ["a"]*4, "date": pd.date_range("2021-01-01", periods=4),
                       "t1": [0., 1., .5, 1.], "_o_sum": [0., 0., 1., 1.5], "_o_n": [0., 1., 2., 2.], "_past_mean": [0., 0., .5, .5]})
    import app.ridge_effects as effects
    monkeypatch.setattr(effects, "lifesnaps_effects", lambda frame, splits: np.ones(len(frame)))
    result = L.permutation_test(fr, [], observed=1., n_perm=3, seed=7)
    assert len(calls) == 9 and result["p_one_sided"] == 1.
    assert first["permutation_method"] == result["permutation_method"]
    assert inspect.signature(E.stress_permutation_test).parameters["n_perm"].default >= 199
    assert L.N_PERM >= 199


def test_equal_alpha_is_significant_and_bootstrap_containment_is_strict():
    assert L.h1_verdict(pd.Series([1., 1.]), pd.Series([2., 2.]), config.SIGNIFICANCE_ALPHA)["supported"]
    from app import comparison
    pairs = pd.DataFrame({"model": ["ridge"], "p_holm": [config.SIGNIFICANCE_ALPHA], "mean_mae_diff": [1.]})
    assert comparison.verdict("personal_baseline", pairs)["best_is_clear"]
    result = RB.summarise(np.ones(50), 1., 1.)
    assert not result["equivalent"] and not result["inside_bounds"]


def test_primary_reporting_requires_refit_and_uses_refit_interval():
    from app.timing_report import e12_summary
    result = RB.summarise(np.linspace(-.4, .4, 50), 0., .5)
    result.update(n_nights=12, n_participants=4, fixed_model_ci90_lo=-.001, fixed_model_ci90_hi=.001)
    text = e12_summary(result)
    assert "refit bootstrap 90% CI" in text and "Secondary diagnostic only" in text
    assert "not exact TOST p-values" in text and "tail fractions" in text
    with pytest.raises(ValueError, match="refit-bootstrap"):
        e12_summary({**result, "interval_method": "fixed_model_diagnostic"})


def test_kendall_small_p_values_survive_csv_export(tmp_path):
    result = S.kendalls_w(np.tile(np.arange(8), (1000, 1)))
    assert result["p_value"] > 0 and result["p_value_underflow"]
    path = tmp_path / "kendall.csv"
    S.kendall_export_table(pd.DataFrame([result, {**result, "p_value": 1e-14}])).to_csv(path, index=False)
    loaded = pd.read_csv(path)
    assert (loaded.p_value > 0).all() and loaded.p_value.iloc[1] == pytest.approx(1e-14, rel=1e-8, abs=0)


def test_refit_export_counts_only_finite_effects(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/run_refit_bootstrap.py"
    spec = importlib.util.spec_from_file_location("refit_count_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = features(4)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    monkeypatch.setattr(mod.pmdata_loader, "load_pmdata", lambda: data)
    monkeypatch.setattr(mod, "build_features", lambda d: d)
    gain = np.ones(len(data)); gain[::3] = np.nan
    monkeypatch.setattr(mod, "participant_cv", lambda *a, **kw: {"gain": gain})
    monkeypatch.setattr(RB, "pooled_effect_original", lambda *a: 1.)
    monkeypatch.setattr(RB, "refit_bootstrap", lambda *a: np.linspace(.9, 1.1, 10))
    monkeypatch.setattr(mod, "stress_permutation_test", lambda *a, **kw: {"null_sd_gain": .1, "null_mean_gain": 0., "observed_gain": 1., "p_value": .005, "n_perm": 199})
    result = mod.run_e12(1, 10)
    assert result["n_nights"] == int(np.isfinite(gain).sum()) < len(data)

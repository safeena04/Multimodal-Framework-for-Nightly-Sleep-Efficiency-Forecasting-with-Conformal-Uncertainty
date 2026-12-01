"""Smoke tests for the multi-model comparative study."""
from __future__ import annotations

import pandas as pd

from app.comparative_study import (
    FEATURE_SETS,
    MODEL_NAMES,
    ComparativeFoldModel,
    compute_oof_shap_blocks,
    generate_figures,
    run_benchmark,
    write_comparative_report,
)
from tests.test_multimodal import frame_fixture


def test_all_models_fit_and_predict_with_native_nans():
    frame = frame_fixture()
    train = frame[frame["participant_id"] != "p0"].copy()
    test = frame[frame["participant_id"] == "p0"].copy()
    # Inject NaNs to verify both imputed models and native-NaN hgb_l1 handle missing values
    test.loc[test.index[0], "act_steps_sum"] = float("nan")
    test.loc[test.index[0], "cardio_bpm_mean"] = float("nan")

    for mname in MODEL_NAMES:
        m = ComparativeFoldModel(mname, "all_3_modalities").fit(train)
        pred = m.predict(test)
        assert len(pred) == len(test)
        assert pd.Series(pred).notna().all(), f"Non-finite prediction for {mname}"


def test_benchmark_figures_and_report_smoke(tmp_path):
    frame = frame_fixture()
    fsets = ["baseline_only", "all_3_modalities"]
    metrics_df, oof_df = run_benchmark(frame, models=MODEL_NAMES, feature_sets=fsets)

    assert len(metrics_df) == len(MODEL_NAMES) * len(fsets)
    base_rows = metrics_df[metrics_df["model"] == "baseline"]
    assert (base_rows["delta_mae_vs_baseline"] == 0.0).all()
    assert metrics_df["equal_participant_mae"].notna().all()
    assert metrics_df["wilcoxon_p_holm"].between(0.0, 1.0).all()

    shap_df = compute_oof_shap_blocks(frame, linear_model_name="huber", tree_model_name="hgb_l1", background=8)
    assert set(shap_df["block"]) == {"subjective", "behavioral", "physiological"}
    assert shap_df["mean_abs_shap"].ge(0.0).all()

    fig_dir = tmp_path / "figures"
    saved = generate_figures(metrics_df, oof_df, shap_df, fig_dir)
    expected_stems = [
        "fig1_model_leaderboard",
        "fig2_modality_ablation_heatmap",
        "fig3_participant_heterogeneity",
        "fig4_calibration_and_roc",
        "fig5_shap_modality_blocks",
    ]
    for stem in expected_stems:
        assert (fig_dir / f"{stem}.png").stat().st_size > 0
        assert (fig_dir / f"{stem}.pdf").stat().st_size > 0
    assert len(saved) == 10

    report = write_comparative_report(metrics_df, shap_df, tmp_path / "COMPARATIVE_STUDY.md")
    assert report.exists() and "Executive Summary" in report.read_text(encoding="utf-8")

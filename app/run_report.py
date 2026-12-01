"""Build a current-only summary from one versioned run's own artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _table(frame: pd.DataFrame, columns=None) -> str:
    if columns is not None:
        frame = frame[[c for c in columns if c in frame]]
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.5g}"
        return str(value).replace("|", "/")
    return "\n".join(["| " + " | ".join(frame.columns) + " |", "|" + "---|"*len(frame.columns)] +
                     ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)])


def validate_oof(directory: Path) -> dict:
    path = directory / "E6_oof_predictions.csv"
    frame = pd.read_csv(path)
    table = pd.read_csv(directory / "E6_model_comparison.csv").set_index("model")
    if frame.duplicated(["model", "seed", "participant_id", "date"]).any():
        raise ValueError("duplicate OOF prediction keys")
    errors = (frame.se_next - frame.oof_pred).abs()
    per_seed = frame.assign(error=errors).groupby(["model", "seed"]).error.mean().groupby("model").mean()
    if not np.allclose(per_seed.reindex(table.index), table.mae_mean, atol=0.00006, rtol=0):
        raise ValueError("OOF predictions do not reproduce the saved model-comparison table")
    return {"rows_per_model": frame.groupby("model").size().to_dict(), "mae_reproduced": True}


def build_current_summary(output: Path, settings: dict) -> str:
    output = Path(output)
    counts = json.loads((output / "row_counts.json").read_text())
    manifest = json.loads((output / "run_manifest.json").read_text())
    if settings["profile"] != "full":
        banner = "**SMOKE RUN: reduced simulation counts; not publication results.**"
    else:
        banner = "**Current post-fix analysis. Historical results are excluded from this report.**"
    lines = ["# Stress2Sleep: current results", "", banner, "",
             f"Run `{output.name}`; source commit `{manifest['git']['commit']}` plus the exact source snapshot and hashes in "
             "[run_manifest.json](run_manifest.json). The working tree contains methodological fixes; the commit hash alone does not identify this run.", "",
             "This run incorporates strict pre-bedtime PMData filtering, complete sleep history, unified target/timing selection, "
             "nested participant calibration, calendar circular-shift nulls, and primary participant-cluster refit-bootstrap intervals.", "",
             f"E5/E10/E14 Monte Carlo permutations: {settings['n_perm']}; refit bootstrap draws: {settings['n_boot']}; "
             f"PMData power studies per effect: {settings['pm_sims']}; LifeSnaps power studies per effect: {settings['life_sims']}. "
             "E8 separately uses 10,000 shuffles and enumerates calendar shifts. "
             "Decision threshold: p <= 0.05. Monte Carlo permutation p-values are estimates; bootstrap tail fractions are not exact test p-values.", "",
             "These are revised observational analyses. Model-based stress/tension contrasts are not causal effects. "
             "A non-significant comparison does not establish equality. Run timestamps document execution, not independent proof of historical preregistration.", ""]
    def table(relative, columns=None):
        path = output / relative
        lines.extend([_table(pd.read_csv(path), columns), "", f"Source: [{relative}]({relative}).", ""])
    if "pmdata" in settings["sources"]:
        check = validate_oof(output / "pmdata")
        c = counts["pmdata"]
        lines += ["## PMData", "", f"{c['participants']} participants; {c['labelled_rows']} labelled prediction rows; "
                  f"{c['daily_calendar_rows']} calendar rows; {c['sleep_history_rows']} retained sleep-history measurements. "
                  f"{c['effect_eligible_rows']} nights are eligible for the stress-minus-one contrast. OOF MAEs reproduce the comparison table.", "",
                  "### E1 benchmark", ""]
        table("pmdata/E1_benchmark.csv", ["model", "mae_mean", "r2_mean", "coverage90_mean", "est_gain_minus1_mean"])
        lines += ["### E4 augmentation", ""]
        table("pmdata/E4_augmentation.csv", ["variant", "model", "mae_mean", "r2_mean", "est_gain_minus1_mean"])
        lines += ["### E5 circular-shift stress contrast", ""]
        table("pmdata/E5_permutation_test.csv", ["model", "observed_gain", "null_mean_gain", "excess_gain", "p_value", "n_perm", "permutation_method"])
        lines += ["### E6 model comparison", "", "Pooled MAE weights nights equally. Mean participant MAE and paired tests weight participants equally; they can rank models differently.", ""]
        table("pmdata/E6_model_comparison.csv", ["model", "mae_mean", "mean_participant_mae", "r2_mean", "coverage90_mean", "post_hoc"])
        tests = pd.read_csv(output / "pmdata/E6_pairwise_tests.csv")
        tests = tests[tests.family == "pre-specified: vs personal_baseline"]
        lines += [_table(tests, ["model", "mean_mae_diff", "ci_lo", "ci_hi", "wilcoxon_p", "p_holm"]), "",
                  "Negative paired MAE difference favours the model. These paired OOF comparisons remain approximate with overlapping CV training sets. "
                  "The anchored mixed-effects variant remains exploratory. Full comparisons: [E6_summary.md](pmdata/E6_summary.md).", "",
                  "### E7 weighting", ""]
        table("pmdata/E7_weights.csv", ["model", "config", "tier", "mae", "mean_participant_mae", "mae_diff_vs_default", "p_holm", "ci_lo", "ci_hi"])
        lines += ["### E8–E11 follow-ups and timing", "",
                  "[Person sensitivity](pmdata/E8_summary.md), [directional associations](pmdata/E9_summary.md), "
                  "[power simulation](pmdata/E10_summary.md), and [timing alignment audit](pmdata/E11_summary.md) were regenerated from this run's data.", ""]
        table("pmdata/E10_power.csv", ["target_gain", "n_sims", "n_detected", "power", "ci_lo", "ci_hi"])
        table("pmdata/E11_alignment_comparison.csv", ["model", "n_rows", "n_participants", "pooled_mae", "mean_participant_mae"])
        lines += ["### E12 approximate bootstrap equivalence", ""]
        table("pmdata/E12_tost.csv", ["estimate", "ci90_lo", "ci90_hi", "bound", "equivalent", "n_nights", "n_participants", "n_boot", "interval_method"])
        lines += [("Smoke-only placeholder bound: reduced permutation counts cannot identify detection power. " if settings["profile"] == "smoke" else
                   "The E12 bound is the first current-run E10 grid effect reaching 80% simulated detection power: a **simulation-derived detectability bound**. ") + 
                  "It is not a smallest scientifically meaningful or clinically meaningful effect. Interval containment supports only an approximate, "
                  "model-conditional equivalence statement at that bound. Fixed-model intervals are secondary diagnostics in the [detailed report](pmdata/E12_summary.md).", "",
                  "### Night-window sensitivity and explanations", ""]
        table("pmdata_sensitivity_window_10/E5_permutation_test.csv", ["model", "observed_gain", "p_value", "n_perm"])
        lines += ["The 18:00–10:00 window is exploratory; 18:00–06:00 remains primary. [Window-10 comparison](pmdata_sensitivity_window_10/E6_summary.md). "
                  "[In-sample SHAP](pmdata/SHAP_summary.md) describes fitted residual models; it is not held-out evidence or causation.", ""]
    if "lifesnaps" in settings["sources"]:
        c = counts["lifesnaps"]
        bound = json.loads((output / "lifesnaps/E14_power_bound.json").read_text())
        lines += ["## LifeSnaps E14", "", f"Primary analysis: {c['participants']} participants and {c['labelled_rows']} eligible nights. "
                  "Previous-day tension answers are used; actual sleep-start timestamps remain unavailable.", ""]
        table("lifesnaps/E14_primary.csv", ["model", "n_participants", "n_nights", "pooled_mae_model", "pooled_mae_baseline", "mae_diff_model_minus_baseline", "ci_lo", "ci_hi", "wilcoxon_p"])
        table("lifesnaps/E14_permutation.csv", ["observed", "null_mean", "null_sd", "p_one_sided", "holm_p_perm", "n_perm", "permutation_method"])
        table("lifesnaps/E14_power.csv", ["beta", "n_sims", "n_detected", "power", "ci_lo", "ci_hi"])
        table("lifesnaps/E14_tost.csv", ["estimate", "ci90_lo", "ci90_hi", "bound", "equivalent", "n_nights", "n_participants", "n_boot", "interval_method"])
        actual_bound = float(pd.read_csv(output / "lifesnaps/E14_tost.csv").iloc[0]["bound"])
        bound_description = (f"Explicit bound override: {actual_bound:g} SE points; the automatic simulation bound was {bound['bound']}. This override is "
                             if settings.get("life_bound") is not None else
                             f"The automatically simulated bound is {actual_bound:g} SE points (tension share 0 versus 1): a **simulation-derived detectability bound**, ")
        lines += [bound_description + 
                  "not a smallest scientifically meaningful effect. It is conditional on the generator, missingness assumptions, power-grid interpolation, "
                  "and finite simulation count. It is not directly comparable with PMData's per-stress-level contrast. "
                  "[Full E14 report](lifesnaps/E14_summary.md), [power assumptions](lifesnaps/E14_power_summary.md), "
                  "and [sensitivities](lifesnaps/E14_sensitivity.csv).", ""]
    if "synthetic" in settings["sources"]:
        lines += ["## Synthetic controls", "", "Fresh synthetic controls are separate from evidence about real participants.", ""]
        table("synthetic/E1_benchmark.csv", ["model", "mae_mean", "est_gain_minus1_mean", "true_gain_minus1_mean"])
        lines += ["[Model comparison](synthetic/E6_summary.md), [null controls](synthetic/E2_null_control.csv), [permutation tests](synthetic/E5_permutation_test.csv).", ""]
    if (output / "revision/shap_stability_kendall.csv").exists():
        lines += ["## Held-out explanation stability", ""]
        table("revision/shap_stability_kendall.csv", ["dataset", "model", "W", "p_value", "p_value_note"])
        lines += ["W and ranking frequencies are descriptive: overlapping CV fits are dependent, and the reference p-values do not establish independent-rater significance.", ""]
    lines += ["## Reproducibility and scope", "", "All inputs are hashed, exact package versions and seed rules are recorded, and the executed source is snapshotted. "
              "[Manifest](run_manifest.json), [source](source/), [stage logs](logs/), [row counts](row_counts.json).", ""]
    if manifest.get("omissions"):
        lines += ["Omissions (no old artifacts substituted): " + "; ".join(f"{k}: {v}" for k, v in manifest["omissions"].items()) + ".", ""]
    return "\n".join(lines) + "\n"

"""Refit cluster bootstrap (revised primary uncertainty method) for the E12 and E14 TOST intervals, plus the permutation-null cross-check for E12.

    python scripts/run_refit_bootstrap.py                 # E12 then E14: 500 resamples each, seed 20240601
    python scripts/run_refit_bootstrap.py --only E14

Writes only new files under results/refit_bootstrap/. The pre-specified E12 / E14 results are not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from app import config, lifesnaps as L, refit_bootstrap as RB  # noqa: E402
from app.data import pmdata_loader  # noqa: E402
from app.evaluation import stress_permutation_test, participant_cv
from app.timing_audit import cluster_bootstrap_mean, tost_from_bootstrap  # noqa: E402
from app.features import build_features, labelled  # noqa: E402

LABEL = "Refit participant-bootstrap uncertainty (methodological revision)"
OUT = config.RESULTS_DIR / "refit_bootstrap"


def run_e12(n_jobs: int, n_boot: int) -> dict:
    t0 = time.time()
    real = labelled(build_features(pmdata_loader.load_pmdata()))
    units = RB.split_units(real)
    est = RB.pooled_effect_original(units, RB.fit_effect_e12)
    gain = participant_cv(real, {"kind": "ridge"}, calibrate=False)["gain"]
    valid = np.isfinite(gain)
    saved = tost_from_bootstrap(cluster_bootstrap_mean(gain, real["participant_id"].to_numpy(), n_boot, RB.SEED), est, 0.5)
    boot = RB.refit_bootstrap(units, RB.fit_effect_e12, n_boot, RB.SEED, n_jobs)
    s = RB.summarise(boot, est, bound=0.5)
    pd.DataFrame({"resample": np.arange(n_boot), "effect": boot}).to_csv(OUT / "E12_refit_bootstrap.csv", index=False)
    perm = stress_permutation_test(real, {"kind": "ridge"}, n_perm=config.N_PERM, seed=0)
    s.update({"analysis": "E12", "n_participants": int(real.loc[valid, "participant_id"].nunique()), "n_nights": int(valid.sum()), "fixed_model_estimate": float(saved["estimate"]),
              "fixed_model_ci90_lo": float(saved["ci90_lo"]), "fixed_model_ci90_hi": float(saved["ci90_hi"]),
              "perm_null_sd": float(perm["null_sd_gain"]), "perm_null_mean": float(perm["null_mean_gain"]), "perm_observed": float(perm["observed_gain"]),
              "perm_p": float(perm["p_value"]), "perm_n": int(perm["n_perm"]), "runtime_sec": round(time.time() - t0, 1)})
    return s


def run_e14(n_jobs: int, n_boot: int) -> dict:
    t0 = time.time()
    d, h = L.load_raw(config.LIFESNAPS_DIR)
    feats = L.features_from_panel(L.build_panel(d, h))
    frame = L.analysis_frame(feats, 20)
    units = RB.split_units(frame)
    est = RB.pooled_effect_original(units, RB.fit_effect_e14)
    bound = float(json.loads((config.RESULTS_DIR / "lifesnaps" / "E14_power_bound.json").read_text())["bound"])
    effects = L.fit_predict(frame, "ridge", L.participant_splits(frame))["effect"]
    valid = np.isfinite(effects)
    saved = tost_from_bootstrap(cluster_bootstrap_mean(effects, frame["participant_id"].to_numpy(), n_boot, RB.SEED), est, bound)
    boot = RB.refit_bootstrap(units, RB.fit_effect_e14, n_boot, RB.SEED, n_jobs)
    s = RB.summarise(boot, est, bound=bound)
    pd.DataFrame({"resample": np.arange(n_boot), "effect": boot}).to_csv(OUT / "E14_refit_bootstrap.csv", index=False)
    perm = L.permutation_test(frame, L.participant_splits(frame), est, n_perm=config.N_PERM, seed=0)
    s.update({"analysis": "E14", "n_participants": int(frame.loc[valid, "participant_id"].nunique()), "n_nights": int(valid.sum()), "fixed_model_estimate": float(saved["estimate"]),
              "fixed_model_ci90_lo": float(saved["ci90_lo"]), "fixed_model_ci90_hi": float(saved["ci90_hi"]),
              "perm_null_sd": float(perm["null_sd"]), "perm_null_mean": float(perm["null_mean"]), "perm_observed": float(perm["observed"]),
              "perm_p": float(perm["p_one_sided"]), "perm_n": int(perm["n_perm"]), "runtime_sec": round(time.time() - t0, 1)})
    return s


def summary_text(rows: list[dict]) -> str:
    from app.refit_bootstrap import equivalence_report_lines
    lines = [f"# {LABEL}", "", "This revised estimator refits every model and all copies of a participant are held out together.", ""]
    for s in rows:
        lines += [f"## {s['analysis']}: {s['n_nights']} valid effect nights, {s['n_participants']} participants", ""]
        lines += equivalence_report_lines(s, "SE points")
    lines += ["Limitations: approximate percentile-bootstrap inference with few participants; model-based association, not causation."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["E12", "E14"])
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=RB.N_BOOT)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fn in [("E12", run_e12), ("E14", run_e14)]:
        if name in [x.upper() for x in args.only]:
            rows.append(fn(args.n_jobs, args.n_boot))
            print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).round(5).to_csv(OUT / "refit_summary.csv", index=False)
    text = summary_text(rows)
    (OUT / "REFIT_SUMMARY.md").write_text(text, encoding="utf-8")
    (OUT / "meta.json").write_text(json.dumps({"label": LABEL, "n_boot": args.n_boot, "seed": RB.SEED}, indent=2))
    print(text)


if __name__ == "__main__":
    main()

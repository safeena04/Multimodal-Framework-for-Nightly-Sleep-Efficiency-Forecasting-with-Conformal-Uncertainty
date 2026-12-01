"""Run LifeSnaps power and models without parsing project prose.

Default model bound: simulation-derived value from E14_power_bound.json in the
same output directory. Override explicitly with --bound FLOAT (SE points,
tension share 0 vs 1). This is a detectability bound, not a scientific/clinical
smallest effect of interest. Example: --stage models --bound 0.8.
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

from app import config, lifesnaps as L, lifesnaps_power as P, lifesnaps_report as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
def resolve_bound(out: Path, bound: float | None = None) -> tuple[float, str]:
    if bound is not None:
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("--bound must be a positive finite number")
        return float(bound), "explicit CLI/config override; not a smallest scientifically meaningful effect"
    path = out / "E14_power_bound.json"
    if not path.exists():
        raise ValueError("Run --stage power first, or specify --bound explicitly")
    value = json.loads(path.read_text())["bound"]
    if value is None or not np.isfinite(value) or value <= 0:
        raise ValueError("Power simulation did not identify a finite detectability bound; extend the grid or specify --bound")
    return float(value), "simulation-derived 80% detectability bound"


def load_data(root: Path):
    d, h = L.load_raw(root)
    panel = L.build_panel(d, h)
    return d, h, panel, L.features_from_panel(panel)


def stage_power(out: Path, root: Path, n_jobs: int, n_sims: int = P.N_SIMS, n_perm: int = P.N_PERM_POWER) -> None:
    t0 = time.time()
    d, h, panel, feats = load_data(root)
    analysis = L.analysis_frame(feats, 20)
    cal = P.calibrate(panel, analysis)
    res = P.run_power(cal, n_jobs=n_jobs, n_sims=n_sims, n_perm=n_perm, checkpoint_dir=out / "checkpoints/power")
    res["sims"].round(5).to_csv(out / "E14_power_simulations.csv", index=False)
    res["power"].round(4).to_csv(out / "E14_power.csv", index=False)
    b = res["bound"]
    (out / "E14_power_bound.json").write_text(json.dumps({"bound": b["bound"], "beta_exact": b["beta_exact"], "rho": res["rho"], "kappa": res["kappa"],
                                                          "n_perm": res["n_perm"], "n_sims": res["n_sims"],
                                                          "runtime_sec": round(time.time() - t0, 1)}, indent=2))
    text = R.power_summary(res, cal)
    (out / "E14_power_summary.md").write_text(text, encoding="utf-8")
    print(text)
    print("BOUND =", b["bound"])


def stage_models(out: Path, root: Path, bound: float | None = None, n_perm: int = L.N_PERM,
                 n_boot: int = L.N_BOOT) -> None:
    bound_doc, bound_source = resolve_bound(out, bound)
    t0 = time.time()
    d, h, panel, feats = load_data(root)
    _, dedupe = L.dedupe_hourly(h)
    steps = L.selection_steps(d, panel, feats)
    steps.to_csv(out / "E14_selection_steps.csv", index=False)
    res = L.run_primary(feats, bound_doc, n_perm=n_perm, n_boot=n_boot, min_nights=20)
    # sensitivity analyses (ridge vs baseline + effect/TOST only)
    variants = [("primary (reference)", feats, 20), ("analysis set >= 10 nights", feats, 10)]
    variants.append(("Fitbit sleep_efficiency as outcome", L.features_from_panel(panel, outcome="fitbit"), 20))
    variants.append(("any tense answer (max) as input", L.features_from_panel(panel, tension="any"), 20))
    variants.append(("same-day answers (AUDIT, after the night)", L.features_from_panel(panel, alignment="same_day"), 20))
    rows = []
    for label, ft, mn in variants:
        v = L.run_variant(ft, label, mn, bound_doc, n_boot=n_boot)
        c, t = v["cmp"], v["tost"]
        rows.append({"analysis": label, "participants": c["n_participants"], "nights": c["n_nights"],
                     "diff vs baseline": c["mae_diff_model_minus_baseline"], "95% CI": f"{c['ci_lo']:+.3f} to {c['ci_hi']:+.3f}",
                     "Wilcoxon p": c["wilcoxon_p"], "effect": t["estimate"], "90% CI lo": t["ci90_lo"], "90% CI hi": t["ci90_hi"],
                     "equivalent": bool(t["equivalent"])})
        print("sensitivity done:", label, flush=True)
    sens = pd.DataFrame(rows)
    sens.round(5).to_csv(out / "E14_sensitivity.csv", index=False)
    res["oof"].round(5).to_csv(out / "E14_oof_predictions.csv", index=False)
    pd.DataFrame([{**{k: v for k, v in res["cmp_ridge"].items() if not k.startswith("_")}, "model": "ridge"},
                  {**{k: v for k, v in res["cmp_rf"].items() if not k.startswith("_")}, "model": "random_forest"}]).round(5).to_csv(
        out / "E14_primary.csv", index=False)
    pd.DataFrame([{**res["tost"], "bound": bound_doc}]).round(5).to_csv(out / "E14_tost.csv", index=False)
    pd.DataFrame([{**res["perm"], "holm_p_perm": res["holm"][1], "holm_p_rf": res["holm"][0]}]).round(5).to_csv(out / "E14_permutation.csv", index=False)
    res["cmp_ridge"]["_mae"].round(5).rename_axis("participant_id").reset_index().to_csv(out / "E14_per_participant_mae.csv", index=False)
    text = R.e14_summary(res, steps, dedupe, sens, bound_doc)
    (out / "E14_summary.md").write_text(text, encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({"label": R.LABEL, "bound": bound_doc, "verdict": res["verdict"], "dedupe": dedupe,
                                               "n_perm": n_perm, "n_boot": n_boot, "bound_source": bound_source, "runtime_sec": round(time.time() - t0, 1)}, indent=2, default=str))
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["power", "models"], required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--bound", type=float, default=None, help="Default: adjacent power JSON; optional explicit positive detectability bound")
    ap.add_argument("--n-sims", type=int, default=P.N_SIMS)
    ap.add_argument("--n-perm", type=int, default=L.N_PERM)
    ap.add_argument("--n-boot", type=int, default=L.N_BOOT)
    args = ap.parse_args()
    root = config.LIFESNAPS_DIR
    if not root.exists():
        raise SystemExit(f"LifeSnaps folder not found: {root}")
    out = config.RESULTS_DIR / "lifesnaps"
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "power":
        stage_power(out, root, args.n_jobs, args.n_sims, args.n_perm)
    else:
        stage_models(out, root, args.bound, args.n_perm, args.n_boot)


if __name__ == "__main__":
    main()

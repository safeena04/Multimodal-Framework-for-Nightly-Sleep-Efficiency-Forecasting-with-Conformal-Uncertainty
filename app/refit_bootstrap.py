"""Participant-cluster refit bootstrap, now the primary E12/E14 uncertainty procedure.

The pre-specified E12 / E14 TOST intervals resample participants but keep the out-of-fold models fixed, so they understate the uncertainty.
Here, for every resample: participants are drawn with replacement; leave-one-participant-out is re-run on the resample, with every copy of a drawn
participant held out TOGETHER in the same fold (so no person is ever in both training and test); the stress / tension effect is recomputed.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np
import pandas as pd

SEED = 20240601
N_BOOT = 500


def split_units(df: pd.DataFrame) -> dict:
    """{participant_id: that participant's rows} (index reset)."""
    return {pid: g.reset_index(drop=True) for pid, g in df.groupby("participant_id", sort=True)}


def pooled_effect_original(units: dict, fit_effect: Callable) -> float:
    """The estimate on the original sample (every participant once): ordinary leave-one-participant-out."""
    num = den = 0.0
    for k, test in units.items():
        train = pd.concat([u for j, u in units.items() if j != k], ignore_index=True)
        e = np.asarray(fit_effect(train, test), float)
        num += np.nansum(e)
        den += np.sum(~np.isnan(e))
    if den == 0:
        raise ValueError("no finite effect rows are available for the original estimate")
    return float(num / den)


def one_resample(units: dict, fit_effect: Callable, seed: int, record: list | None = None) -> float:
    """One bootstrap replicate. ``fit_effect(train_df, test_df)`` returns the per-row effect of the test rows (NaN where undefined).

    The draw is n participants with replacement. For every UNIQUE drawn participant k the fold holds out k (all copies at once, i.e. the test rows are k's
    rows, counted ``copies[k]`` times in the pooled mean) and trains on the other drawn participants with their multiplicities. The statistic is the pooled
    mean of the effect over all drawn (copy-weighted) test rows."""
    rng = np.random.default_rng(seed)
    ids = list(units)
    drawn = rng.choice(len(ids), size=len(ids), replace=True)
    copies = Counter(ids[i] for i in drawn)
    if len(copies) < 2:
        return float("nan")  # no training participant remains; excluded explicitly by summarise
    num = den = 0.0
    for k, m_k in copies.items():
        train = pd.concat([units[j] for j, m in copies.items() if j != k for _ in range(m)], ignore_index=True)
        test = units[k]
        if record is not None:
            record.append({"held_out": k, "copies_held_out": m_k, "train_ids": set(train["participant_id"]), "train_rows": len(train),
                           "expected_train_rows": int(sum(len(units[j]) * m for j, m in copies.items() if j != k))})
        e = np.asarray(fit_effect(train, test), float)
        num += m_k * np.nansum(e)
        den += m_k * np.sum(~np.isnan(e))
    return float(num / den) if den else float("nan")


def refit_bootstrap(units: dict, fit_effect: Callable, n_boot: int = N_BOOT, seed: int = SEED, n_jobs: int = 1) -> np.ndarray:
    """``n_boot`` replicates (resample b uses seed + b, so the result does not depend on ``n_jobs``)."""
    if n_jobs == 1:
        return np.array([one_resample(units, fit_effect, seed + b) for b in range(n_boot)])
    from joblib import Parallel, delayed
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one_resample)(units, fit_effect, seed + b) for b in range(n_boot)))


def summarise(boot: np.ndarray, estimate: float, bound: float, alpha: float = 0.05) -> dict:
    """Percentile interval and approximate equivalence check, not exact TOST p-values.

    Tail fractions describe this fitted bootstrap distribution, not null-calibrated
    test p-values.
    Equivalence is determined by strict containment of the interval in the bounds.
    """
    boot = np.asarray(boot, float)
    n_invalid = int((~np.isfinite(boot)).sum())
    boot = boot[np.isfinite(boot)]
    if not len(boot) or bound <= 0 or not 0 < alpha < 0.5:
        raise ValueError("need finite bootstrap effects, a positive bound, and 0 < alpha < 0.5")
    lo, hi = float(np.percentile(boot, 100 * alpha)), float(np.percentile(boot, 100 * (1 - alpha)))
    b = len(boot)
    p_lower, p_upper = (1 + int(np.sum(boot <= -bound))) / (b + 1), (1 + int(np.sum(boot >= bound))) / (b + 1)
    return {"estimate": float(estimate), "boot_mean": float(boot.mean()), "boot_sd": float(boot.std()), "ci90_lo": lo, "ci90_hi": hi,
            "bound": float(bound), "inside_bounds": bool(lo > -bound and hi < bound),
            "n_boot": int(b), "n_boot_invalid": n_invalid,
            "tail_fraction_lower": p_lower, "tail_fraction_upper": p_upper, "tail_fraction_max": max(p_lower, p_upper),
            "equivalent": bool(lo > -bound and hi < bound), "interval_method": "refit_participant_bootstrap",
            "equivalence_method": "approximate_percentile_bootstrap_check"}


def equivalence_report_lines(result: dict, unit: str) -> list[str]:
    """Render only current refit intervals as primary; never substitute stale saved intervals."""
    if result.get("interval_method") != "refit_participant_bootstrap":
        raise ValueError("primary equivalence reporting requires a freshly computed refit-bootstrap interval")
    r = result
    lines = ["### Approximate bootstrap equivalence check (TOST-style; not exact TOST p-values)", "",
             f"Primary uncertainty: participant-cluster **refit bootstrap 90% CI**, {r['n_boot']} valid resamples. "
             "Every resample re-runs leave-one-participant-out fitting; all copies of each participant are held out together.", "",
             f"Estimate {r['estimate']:+.3f} {unit}; **90% CI {r['ci90_lo']:+.3f} to {r['ci90_hi']:+.3f}**; "
             f"equivalence bounds +-{r['bound']:.2f}.", "",
             "For E12/E14 these are simulation-derived detectability bounds, not smallest scientifically or clinically meaningful effects.", "",
             ("Approximate bootstrap equivalence is concluded: the 90% interval lies strictly inside the bounds."
              if r['equivalent'] else "Approximate bootstrap equivalence is NOT shown: the 90% interval is not strictly inside the bounds."), "",
             f"Bootstrap tail fractions: lower {r['tail_fraction_lower']:.4g}, upper {r['tail_fraction_upper']:.4g}. "
             "These describe the bootstrap distribution and are not null-calibrated test p-values.", ""]
    if "fixed_model_ci90_lo" in r:
        lines += [f"Secondary diagnostic only — fixed-model bootstrap 90% CI: {r['fixed_model_ci90_lo']:+.3f} "
                  f"to {r['fixed_model_ci90_hi']:+.3f}. This omits fitting uncertainty and is not used for the conclusion.", ""]
    if r.get("n_boot_invalid", 0):
        lines += [f"Excluded {r['n_boot_invalid']} undefined resamples (for example, only one distinct participant drawn).", ""]
    return lines


# ------------------------------------------------------------------------------------------------ the two effects (top level: picklable)
def fit_effect_e12(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """E12 / E5 quantity for one fold: ridge (stress_baseline) fitted on ``train``; predicted SE gain if today's stress were one level lower,
    NaN for nights with stress < 2."""
    from app.ridge_effects import pmdata_gains
    combined = pd.concat([train, test], ignore_index=True)
    split = [(np.arange(len(train)), np.arange(len(train), len(combined)))]
    return pmdata_gains(combined, split)[len(train):]


def fit_effect_e14(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    from app.ridge_effects import lifesnaps_effects
    combined = pd.concat([train, test], ignore_index=True)
    split = [(np.arange(len(train)), np.arange(len(train), len(combined)))]
    return lifesnaps_effects(combined, split)[len(train):]

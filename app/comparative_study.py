"""Multi-model comparative study on the frozen LifeSnaps 3-modality cohort.

Evaluates 9 fold-local, residual-anchored models (baseline + 8 distinct families)
across 5 feature sets using identical LOPO folds, fold-local split-conformal
calibration, paired participant Wilcoxon + Holm-Bonferroni tests, and OOF SHAP
modality-block attribution.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, HuberRegressor, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from app import config
from app.comparison import holm_adjust, wilcoxon_p
from app.features import MULTIMODAL_BLOCKS, MULTIMODAL_FEATURE_SETS
from app.modeling import BenchmarkRandomForestRegressor
from app.multimodal import frozen_splits

DEFAULT_COHORT_PATH = Path("results/runs/20261130T090929Z-multimodal-06854514/lifesnaps/cohort.csv")

MODEL_NAMES = [
    "baseline",
    "ridge",
    "huber",
    "elasticnet",
    "rf",
    "hgb_l1",
    "gbr_huber",
    "mlp",
    "ensemble_diverse",
]

MODEL_LABELS = {
    "baseline": "Personal Baseline",
    "ridge": "Ridge (L2)",
    "huber": "Huber Linear",
    "elasticnet": "ElasticNet (CV)",
    "rf": "Random Forest",
    "hgb_l1": "HGB (L1, Native NaN)",
    "gbr_huber": "GBR (Huber)",
    "mlp": "MLP Neural Net",
    "ensemble_diverse": "Diverse Ensemble",
}

FEATURE_SETS = list(MULTIMODAL_FEATURE_SETS)

FEATURE_SET_LABELS = {
    "baseline_only": "Baseline Only",
    "subjective": "Subjective",
    "behavioral": "Behavioral",
    "physiological": "Physiological",
    "all_3_modalities": "All 3 Modalities",
}

SEED = 20240601


def _feature_list(feature_set: str) -> list[str]:
    feats = list(MULTIMODAL_FEATURE_SETS[feature_set])
    if "se_baseline" not in feats:
        feats = feats + ["se_baseline"]
    return feats


@dataclass
class ComparativeFoldModel:
    """Fold-local, residual-anchored model for a single (model_name, feature_set)."""

    model_name: str
    feature_set: str
    seed: int = SEED
    features: list[str] = field(default_factory=list)
    train_mean: float = 85.0
    imputer: SimpleImputer | None = None
    scaler: StandardScaler | None = None
    estimator: Any = None
    members: dict[str, "ComparativeFoldModel"] = field(default_factory=dict)

    def _anchor(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["se_baseline"].fillna(self.train_mean).to_numpy(dtype=float)

    def _design(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[self.features].assign(se_baseline=self._anchor(frame))

    def fit(self, train: pd.DataFrame) -> "ComparativeFoldModel":
        self.features = _feature_list(self.feature_set)
        self.train_mean = float(train["y"].mean())
        if self.model_name == "baseline":
            return self

        if self.model_name == "ensemble_diverse":
            for name in ("huber", "hgb_l1", "rf"):
                self.members[name] = ComparativeFoldModel(name, self.feature_set, self.seed).fit(train)
            return self

        design = self._design(train)
        residual = train["y"].to_numpy(dtype=float) - self._anchor(train)
        n_rows = len(train)
        n_users = int(train["participant_id"].nunique())

        if self.model_name == "hgb_l1":
            # Native NaN handling without median imputation.
            self.estimator = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_depth=3,
                min_samples_leaf=min(30, max(1, n_rows // 4)),
                l2_regularization=1.0,
                random_state=self.seed,
            ).fit(design.to_numpy(dtype=float), residual)
            return self

        self.imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        X = self.imputer.fit_transform(design)

        if self.model_name == "rf":
            self.estimator = BenchmarkRandomForestRegressor(
                n_estimators=64,
                max_depth=6,
                min_samples_leaf=min(20, max(1, n_rows // 4)),
                max_features="sqrt",
                max_samples=min(1024, n_rows),
                random_state=self.seed,
                n_jobs=1,
            ).fit(X, residual)
            return self

        if self.model_name == "gbr_huber":
            self.estimator = GradientBoostingRegressor(
                loss="huber",
                max_depth=3,
                min_samples_leaf=min(20, max(1, n_rows // 4)),
                learning_rate=0.08,
                n_estimators=60,
                subsample=0.8,
                random_state=self.seed,
            ).fit(X, residual)
            return self

        self.scaler = StandardScaler()
        Xs = self.scaler.fit_transform(X)

        if self.model_name == "ridge":
            self.estimator = Ridge(alpha=1.0).fit(Xs, residual)
        elif self.model_name == "huber":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.estimator = HuberRegressor(max_iter=1000).fit(Xs, residual)
        elif self.model_name == "elasticnet":
            cv = (
                list(GroupKFold(n_splits=min(5, n_users)).split(Xs, residual, train["participant_id"]))
                if n_users >= 3
                else min(3, n_rows)
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.estimator = ElasticNetCV(
                    l1_ratio=[0.1, 0.5, 0.9],
                    cv=cv,
                    random_state=self.seed,
                    max_iter=2000,
                ).fit(Xs, residual)
        elif self.model_name == "mlp":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.estimator = MLPRegressor(
                    hidden_layer_sizes=(32, 16),
                    alpha=1.0,
                    max_iter=150,
                    tol=1e-3,
                    early_stopping=n_rows >= 50,
                    random_state=self.seed,
                ).fit(Xs, residual)
        else:
            raise ValueError(f"Unknown model_name: {self.model_name!r}")
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        anchor = self._anchor(frame)
        if self.model_name == "baseline":
            return anchor
        if self.model_name == "ensemble_diverse":
            preds = [self.members[m].predict(frame) for m in ("huber", "hgb_l1", "rf")]
            return np.mean(preds, axis=0)
        design = self._design(frame)
        if self.model_name == "hgb_l1":
            return anchor + self.estimator.predict(design.to_numpy(dtype=float))
        X = self.imputer.transform(design)
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return anchor + self.estimator.predict(X)


def _split_conformal_preds(
    train: pd.DataFrame,
    model_name: str,
    feature_set: str,
    seed: int,
    cal_cache: dict[str, np.ndarray] | None = None,
    alpha: float = config.CONFORMAL_ALPHA,
) -> float:
    """Fold-local participant-split conformal quantile q90 (leakage-free)."""
    n_users = int(train["participant_id"].nunique())
    if n_users < 2:
        return 10.0
    n_splits = min(5, n_users)
    tr_idx, cal_idx = next(GroupKFold(n_splits=n_splits).split(train, train["y"], train["participant_id"]))
    proper_train = train.iloc[tr_idx]
    cal = train.iloc[cal_idx]
    if model_name == "ensemble_diverse" and cal_cache is not None and all(
        k in cal_cache for k in ("huber", "hgb_l1", "rf")
    ):
        pred_cal = np.mean([cal_cache[k] for k in ("huber", "hgb_l1", "rf")], axis=0)
    else:
        cal_model = ComparativeFoldModel(model_name, feature_set, seed).fit(proper_train)
        pred_cal = cal_model.predict(cal)
        if cal_cache is not None:
            cal_cache[model_name] = pred_cal
    res = np.abs(cal["y"].to_numpy(dtype=float) - pred_cal)
    n = len(res)
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(res, q_level))


def run_benchmark(
    cohort: pd.DataFrame,
    models: list[str] = MODEL_NAMES,
    feature_sets: list[str] = FEATURE_SETS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run identical LOPO evaluation across all (model, feature_set) pairs.

    Returns (metrics_all_df, oof_predictions_df).
    """
    splits = frozen_splits(cohort)
    n_rows = len(cohort)
    y_all = cohort["y"].to_numpy(dtype=float)
    pids = cohort["participant_id"].to_numpy()
    dates = cohort["date"].astype(str).to_numpy()

    oof_preds: dict[tuple[str, str], np.ndarray] = {}
    oof_q90: dict[tuple[str, str], np.ndarray] = {}
    fit_times_ms: dict[tuple[str, str], list[float]] = {}
    infer_times_s: dict[tuple[str, str], float] = {}

    for fset in feature_sets:
        for mname in models:
            oof_preds[(mname, fset)] = np.full(n_rows, np.nan)
            oof_q90[(mname, fset)] = np.full(n_rows, np.nan)
            fit_times_ms[(mname, fset)] = []
            infer_times_s[(mname, fset)] = 0.0

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        if (fold_idx + 1) % 10 == 0 or fold_idx == 0:
            print(f"  LOPO fold {fold_idx + 1}/{len(splits)}...", flush=True)
        train_df = cohort.iloc[tr_idx]
        test_df = cohort.iloc[te_idx]
        for fset in feature_sets:
            fitted_fold: dict[str, ComparativeFoldModel] = {}
            cal_cache: dict[str, np.ndarray] = {}

            for mname in models:
                if mname == "ensemble_diverse":
                    # Reuses huber, hgb_l1, rf already fitted for this fold
                    m = ComparativeFoldModel(mname, fset, seed)
                    m.features = _feature_list(fset)
                    m.train_mean = float(train_df["y"].mean())
                    m.members = {k: fitted_fold[k] for k in ("huber", "hgb_l1", "rf")}
                    fit_ms = sum(fit_times_ms[(k, fset)][-1] for k in ("huber", "hgb_l1", "rf"))
                else:
                    t0 = time.perf_counter()
                    m = ComparativeFoldModel(mname, fset, seed).fit(train_df)
                    fit_ms = (time.perf_counter() - t0) * 1000.0

                fitted_fold[mname] = m
                fit_times_ms[(mname, fset)].append(fit_ms)

                ti0 = time.perf_counter()
                pred = m.predict(test_df)
                infer_times_s[(mname, fset)] += time.perf_counter() - ti0
                oof_preds[(mname, fset)][te_idx] = pred

                q90 = _split_conformal_preds(train_df, mname, fset, seed, cal_cache=cal_cache)
                oof_q90[(mname, fset)][te_idx] = q90

    # Assemble OOF table
    oof_frames = []
    metric_rows = []
    poor_target = (y_all < config.SE_GOOD_THRESHOLD).astype(int)

    for fset in feature_sets:
        base_pred = oof_preds[("baseline", fset)]
        base_err = np.abs(y_all - base_pred)
        base_pmae = pd.Series(base_err).groupby(pids).mean()
        base_eq_mae = float(base_pmae.mean())
        base_pooled_mae = float(base_err.mean())

        raw_pvals = []
        fset_rows = []

        for mname in models:
            pred = oof_preds[(mname, fset)]
            q90 = oof_q90[(mname, fset)]
            lo = pred - q90
            hi = pred + q90

            err = np.abs(y_all - pred)
            pmae_series = pd.Series(err).groupby(pids).mean()
            eq_mae = float(pmae_series.mean())
            pmae_sd = float(pmae_series.std(ddof=1)) if len(pmae_series) > 1 else 0.0
            pooled_mae = float(err.mean())
            rmse = float(np.sqrt(mean_squared_error(y_all, pred)))
            r2 = float(r2_score(y_all, pred))

            auroc = (
                float(roc_auc_score(poor_target, -pred))
                if len(np.unique(poor_target)) == 2
                else float("nan")
            )
            coverage = float(np.mean((y_all >= lo) & (y_all <= hi)))
            mean_width = float(np.mean(hi - lo))

            if mname == "baseline":
                win_rate = 0.0
                wp = 1.0
            else:
                aligned = pd.concat([pmae_series, base_pmae], axis=1)
                win_rate = float(100.0 * np.mean(aligned.iloc[:, 0] < aligned.iloc[:, 1]))
                wp = wilcoxon_p(aligned.iloc[:, 0], aligned.iloc[:, 1])
                raw_pvals.append((len(fset_rows), wp))

            fset_rows.append(
                {
                    "feature_set": fset,
                    "model": mname,
                    "n_rows": int(n_rows),
                    "n_participants": int(cohort["participant_id"].nunique()),
                    "pooled_mae": round(pooled_mae, 4),
                    "equal_participant_mae": round(eq_mae, 4),
                    "participant_mae_sd": round(pmae_sd, 4),
                    "rmse": round(rmse, 4),
                    "pooled_r2": round(r2, 4),
                    "delta_mae_vs_baseline": round(eq_mae - base_eq_mae, 4),
                    "delta_pooled_mae_vs_baseline": round(pooled_mae - base_pooled_mae, 4),
                    "poor_night_auroc": round(auroc, 4) if np.isfinite(auroc) else None,
                    "conformal_coverage_90": round(coverage, 4),
                    "mean_interval_width": round(mean_width, 4),
                    "win_rate_pct": round(win_rate, 2),
                    "wilcoxon_p": wp,
                    "wilcoxon_p_holm": 1.0 if mname == "baseline" else np.nan,
                    "mean_fit_time_ms": round(float(np.mean(fit_times_ms[(mname, fset)])), 3),
                    "per_sample_infer_time_ms": round(1000.0 * infer_times_s[(mname, fset)] / n_rows, 5),
                }
            )

            oof_frames.append(
                pd.DataFrame(
                    {
                        "participant_id": pids,
                        "date": dates,
                        "y": y_all,
                        "feature_set": fset,
                        "model": mname,
                        "prediction": pred,
                        "interval_low": lo,
                        "interval_high": hi,
                    }
                )
            )

        if raw_pvals:
            adj = holm_adjust([p for _, p in raw_pvals])
            for (row_idx, _), p_adj in zip(raw_pvals, adj):
                fset_rows[row_idx]["wilcoxon_p_holm"] = float(p_adj)

        metric_rows.extend(fset_rows)

    return pd.DataFrame(metric_rows), pd.concat(oof_frames, ignore_index=True)


def compute_oof_shap_blocks(
    cohort: pd.DataFrame,
    linear_model_name: str = "huber",
    tree_model_name: str = "hgb_l1",
    seed: int = SEED,
    background: int = 32,
) -> pd.DataFrame:
    """Compute OOF SHAP attribution grouped by modality block for top linear vs tree model."""
    import shap

    splits = frozen_splits(cohort)
    blocks_of_interest = ["subjective", "behavioral", "physiological"]
    rng = np.random.default_rng(seed)

    records: list[dict[str, Any]] = []
    for tr_idx, te_idx in splits:
        train_df = cohort.iloc[tr_idx]
        test_df = cohort.iloc[te_idx]
        bg_idx = rng.choice(len(train_df), size=min(background, len(train_df)), replace=False)
        bg_df = train_df.iloc[bg_idx]

        # 1. Linear model
        lin_m = ComparativeFoldModel(linear_model_name, "all_3_modalities", seed).fit(train_df)
        bg_imp = lin_m.imputer.transform(lin_m._design(bg_df))
        te_imp = lin_m.imputer.transform(lin_m._design(test_df))
        names_imp = list(lin_m.imputer.get_feature_names_out(lin_m.features))
        lin_exp = shap.LinearExplainer(
            lin_m.estimator,
            shap.maskers.Independent(lin_m.scaler.transform(bg_imp), max_samples=len(bg_df)),
        )
        sv_lin = np.asarray(lin_exp.shap_values(lin_m.scaler.transform(te_imp)))
        b_lin = {b: np.zeros(len(test_df)) for b in blocks_of_interest}
        for j, name in enumerate(names_imp):
            base = str(name).removeprefix("missingindicator_")
            for b in blocks_of_interest:
                if base in MULTIMODAL_BLOCKS[b]:
                    b_lin[b] += sv_lin[:, j]
                    break
        for i in range(len(test_df)):
            records.append(
                {
                    "model": linear_model_name,
                    "participant_id": test_df["participant_id"].iloc[i],
                    **{b: float(b_lin[b][i]) for b in blocks_of_interest},
                }
            )

        # 2. Tree model
        tree_m = ComparativeFoldModel(tree_model_name, "all_3_modalities", seed).fit(train_df)
        if tree_model_name == "hgb_l1":
            te_raw = tree_m._design(test_df).to_numpy(dtype=float)
            names_tree = list(tree_m.features)
            tree_exp = shap.TreeExplainer(tree_m.estimator)
            sv_tree = np.asarray(tree_exp.shap_values(te_raw))
        else:
            bg_t = tree_m.imputer.transform(tree_m._design(bg_df))
            te_t = tree_m.imputer.transform(tree_m._design(test_df))
            names_tree = list(tree_m.imputer.get_feature_names_out(tree_m.features))
            tree_exp = shap.TreeExplainer(
                tree_m.estimator,
                data=shap.maskers.Independent(bg_t, max_samples=len(bg_df)),
                feature_perturbation="interventional",
            )
            sv_tree = np.asarray(tree_exp.shap_values(te_t, check_additivity=True))

        b_tree = {b: np.zeros(len(test_df)) for b in blocks_of_interest}
        for j, name in enumerate(names_tree):
            base = str(name).removeprefix("missingindicator_")
            for b in blocks_of_interest:
                if base in MULTIMODAL_BLOCKS[b]:
                    b_tree[b] += sv_tree[:, j]
                    break
        for i in range(len(test_df)):
            records.append(
                {
                    "model": tree_model_name,
                    "participant_id": test_df["participant_id"].iloc[i],
                    **{b: float(b_tree[b][i]) for b in blocks_of_interest},
                }
            )

    raw_df = pd.DataFrame(records)
    summary_rows = []
    for mname, g in raw_df.groupby("model", sort=False):
        for b in blocks_of_interest:
            summary_rows.append(
                {
                    "model": mname,
                    "block": b,
                    "mean_abs_shap": float(np.mean(np.abs(g[b].to_numpy(dtype=float)))),
                }
            )
    return pd.DataFrame(summary_rows)


def generate_figures(
    metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    shap_blocks_df: pd.DataFrame,
    fig_dir: Path,
    seed: int = SEED,
) -> list[Path]:
    """Generate 5 clean IEEE-style 300 DPI PNG + PDF figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    saved: list[Path] = []

    def _save(fig, stem: str):
        for ext in ("png", "pdf"):
            out = fig_dir / f"{stem}.{ext}"
            fig.savefig(out, dpi=300, bbox_inches="tight")
            saved.append(out)
        plt.close(fig)

    # Per-participant MAE on all_3_modalities
    oof_all3 = oof_df[oof_df["feature_set"] == "all_3_modalities"].copy()
    oof_all3["abs_err"] = np.abs(oof_all3["y"] - oof_all3["prediction"])
    pmae_tbl = oof_all3.groupby(["model", "participant_id"])["abs_err"].mean().unstack(0)

    # --- Fig 1: Model Leaderboard (Forest plot with 90% participant bootstrap CIs) ---
    m_all3 = metrics_df[metrics_df["feature_set"] == "all_3_modalities"].sort_values("equal_participant_mae")
    rng = np.random.default_rng(seed)
    n_p = len(pmae_tbl)
    boot_idx = rng.integers(0, n_p, size=(2000, n_p))

    ordered_models = list(m_all3["model"])
    means, lo_err, hi_err = [], [], []
    for m in ordered_models:
        vals = pmae_tbl[m].to_numpy(dtype=float)
        mu = float(vals.mean())
        b_means = vals[boot_idx].mean(axis=1)
        q05, q95 = np.quantile(b_means, [0.05, 0.95])
        means.append(mu)
        lo_err.append(max(0.0, mu - q05))
        hi_err.append(max(0.0, q95 - mu))

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y_pos = np.arange(len(ordered_models))
    base_val = float(pmae_tbl["baseline"].mean())
    colors = ["#64748b" if m == "baseline" else "#2563eb" for m in ordered_models]
    ax.axvline(base_val, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Baseline ({base_val:.3f})")
    ax.errorbar(
        means,
        y_pos,
        xerr=[lo_err, hi_err],
        fmt="o",
        color="#1e293b",
        ecolor="#94a3b8",
        elinewidth=1.8,
        capsize=3,
        markersize=6,
        zorder=3,
    )
    for yp, mu, c in zip(y_pos, means, colors):
        ax.scatter([mu], [yp], color=c, s=45, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in ordered_models])
    ax.invert_yaxis()
    ax.set_xlabel("Equal-Participant MAE (SE %, 90% Bootstrap CI)")
    ax.set_title("Model Leaderboard on All 3 Modalities (54 Participants)")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "fig1_model_leaderboard")

    # --- Fig 2: Modality Ablation Heatmap (Delta MAE vs Baseline) ---
    piv = metrics_df.pivot(index="model", columns="feature_set", values="delta_mae_vs_baseline")
    piv = piv.reindex(index=MODEL_NAMES, columns=FEATURE_SETS)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    vmax = max(0.25, float(np.nanmax(np.abs(piv.to_numpy()))))
    im = ax.imshow(piv.to_numpy(dtype=float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(FEATURE_SETS)))
    ax.set_xticklabels([FEATURE_SET_LABELS[f] for f in FEATURE_SETS], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(MODEL_NAMES)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODEL_NAMES])
    for i in range(len(MODEL_NAMES)):
        for j in range(len(FEATURE_SETS)):
            val = piv.iloc[i, j]
            txt = f"{val:+.3f}" if np.isfinite(val) else "—"
            txt_color = "white" if abs(val) > 0.55 * vmax else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color=txt_color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(r"$\Delta$ MAE vs. Baseline (negative = better)")
    ax.set_title("Modality Ablation Heatmap Across Models & Feature Sets")
    _save(fig, "fig2_modality_ablation_heatmap")

    # --- Fig 3: Participant Heterogeneity (Top 5 models + Baseline) ---
    non_base = [m for m in ordered_models if m != "baseline"][:5]
    top_models = non_base + ["baseline"]
    win_map = dict(zip(m_all3["model"], m_all3["win_rate_pct"]))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    data_box = [pmae_tbl[m].to_numpy(dtype=float) for m in top_models]
    bp = ax.boxplot(data_box, patch_artist=True, widths=0.45, showfliers=False)
    for patch, m in zip(bp["boxes"], top_models):
        patch.set_facecolor("#cbd5e1" if m == "baseline" else "#bfdbfe")
        patch.set_edgecolor("#334155")
    for median in bp["medians"]:
        median.set_color("#0f172a")
        median.set_linewidth(1.5)
    for idx, vals in enumerate(data_box, start=1):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, s=14, alpha=0.55, color="#1d4ed8", zorder=3)
    labels = []
    for m in top_models:
        if m == "baseline":
            labels.append(f"{MODEL_LABELS[m]}\n(ref)")
        else:
            labels.append(f"{MODEL_LABELS[m]}\n(Win: {win_map[m]:.1f}%)")
    ax.set_xticks(np.arange(1, len(top_models) + 1))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Per-Participant MAE (SE %)")
    ax.set_title("Participant-Level Error Distribution & Win Rates (All 3 Modalities)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    _save(fig, "fig3_participant_heterogeneity")

    # --- Fig 4: Calibration & ROC (2-panel) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    for _, row in m_all3.iterrows():
        m = row["model"]
        color = "#64748b" if m == "baseline" else None
        ax1.scatter(row["mean_interval_width"], row["conformal_coverage_90"], s=65, label=MODEL_LABELS[m], color=color)
        ax1.annotate(
            MODEL_LABELS[m].split(" ")[0],
            (row["mean_interval_width"], row["conformal_coverage_90"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    ax1.axhline(0.90, color="#dc2626", linestyle="--", linewidth=1.2, label="90% Target")
    ax1.set_xlabel("Mean 90% Conformal Interval Width (SE %)")
    ax1.set_ylabel("Empirical Coverage")
    ax1.set_title("Conformal Calibration vs. Sharpness")
    ax1.grid(True, linestyle=":", alpha=0.5)

    poor_y = (oof_all3.groupby("model").get_group("baseline")["y"].to_numpy(dtype=float) < config.SE_GOOD_THRESHOLD).astype(int)
    if len(np.unique(poor_y)) == 2:
        for _, row in m_all3.head(6).iterrows():
            m = row["model"]
            sub = oof_all3[oof_all3["model"] == m]
            y_bin = (sub["y"].to_numpy(dtype=float) < config.SE_GOOD_THRESHOLD).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, -sub["prediction"].to_numpy(dtype=float))
            ax2.plot(fpr, tpr, linewidth=1.6, label=f"{MODEL_LABELS[m]} ({row['poor_night_auroc']:.3f})")
    ax2.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.0)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title(f"Poor-Night ROC (SE < {config.SE_GOOD_THRESHOLD:.0f}%)")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    ax2.grid(True, linestyle=":", alpha=0.5)
    _save(fig, "fig4_calibration_and_roc")

    # --- Fig 5: OOF SHAP Modality Blocks (Top Linear vs Top Tree) ---
    blocks = ["subjective", "behavioral", "physiological"]
    block_labels = ["Subjective", "Behavioral", "Physiological"]
    models_shap = list(shap_blocks_df["model"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y_b = np.arange(len(blocks))
    height = 0.34
    for idx, mname in enumerate(models_shap[:2]):
        sub = shap_blocks_df[shap_blocks_df["model"] == mname].set_index("block")
        vals = [float(sub.loc[b, "mean_abs_shap"]) for b in blocks]
        offset = (idx - 0.5) * height
        ax.barh(y_b + offset, vals, height=height, label=MODEL_LABELS.get(mname, mname))
    ax.set_yticks(y_b)
    ax.set_yticklabels(block_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |OOF Block SHAP| (SE percentage points)")
    ax.set_title("Out-of-Fold SHAP Attribution by Modality Block")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    _save(fig, "fig5_shap_modality_blocks")

    return saved


def write_comparative_report(
    metrics_df: pd.DataFrame,
    shap_blocks_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Write results/comparative_study/COMPARATIVE_STUDY.md."""
    all3 = metrics_df[metrics_df["feature_set"] == "all_3_modalities"].sort_values("equal_participant_mae")
    best_overall = metrics_df[metrics_df["model"] != "baseline"].sort_values("equal_participant_mae").iloc[0]
    best_all3 = all3[all3["model"] != "baseline"].iloc[0]
    base_all3 = all3[all3["model"] == "baseline"].iloc[0]

    best_auroc_s = f"{best_all3['poor_night_auroc']:.4f}" if pd.notna(best_all3["poor_night_auroc"]) else "—"
    lines = [
        "# Multi-Model Comparative Study (Frozen LifeSnaps 3-Modality Cohort)",
        "",
        "## Executive Summary",
        f"- **Cohort:** {int(base_all3['n_participants'])} participants, {int(base_all3['n_rows']):,} nights (identical LOPO folds).",
        f"- **Reference Anchor (`baseline`):** Equal-participant MAE = **{base_all3['equal_participant_mae']:.4f}** "
        f"(± {base_all3['participant_mae_sd']:.4f}), Pooled MAE = **{base_all3['pooled_mae']:.4f}**.",
        f"- **Best Overall `(model, feature_set)`:** `{best_overall['model']}` on `{best_overall['feature_set']}` "
        f"with Equal-Participant MAE = **{best_overall['equal_participant_mae']:.4f}** "
        f"($\\Delta$MAE = {best_overall['delta_mae_vs_baseline']:+.4f}, Win Rate = {best_overall['win_rate_pct']:.1f}%, "
        f"Holm $p$ = {best_overall['wilcoxon_p_holm']:.4g}).",
        f"- **Best on All 3 Modalities:** `{best_all3['model']}` "
        f"(Equal-Participant MAE = **{best_all3['equal_participant_mae']:.4f}**, "
        f"90% Conformal Coverage = {best_all3['conformal_coverage_90']:.3f}, "
        f"Poor-Night AUROC = {best_auroc_s}).",
        "",
        "## Leaderboard on `all_3_modalities`",
        "",
        "| Rank | Model | Eq. Part. MAE (± SD) | Pooled MAE | RMSE | $R^2$ | $\\Delta$MAE vs Base | Win Rate | Holm $p$ | AUROC | 90% Cov (Width) | Fit (ms) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, (_, r) in enumerate(all3.iterrows(), start=1):
        auroc_s = f"{r['poor_night_auroc']:.4f}" if pd.notna(r["poor_night_auroc"]) else "—"
        lines.append(
            f"| {rank} | `{r['model']}` | {r['equal_participant_mae']:.4f} (±{r['participant_mae_sd']:.2f}) | "
            f"{r['pooled_mae']:.4f} | {r['rmse']:.4f} | {r['pooled_r2']:.4f} | "
            f"{r['delta_mae_vs_baseline']:+.4f} | {r['win_rate_pct']:.1f}% | {r['wilcoxon_p_holm']:.4g} | "
            f"{auroc_s} | {r['conformal_coverage_90']:.3f} ({r['mean_interval_width']:.2f}) | {r['mean_fit_time_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## Modality Ablation ($\\Delta$ Equal-Participant MAE vs. Baseline)",
        "",
        "| Model | `baseline_only` | `subjective` | `behavioral` | `physiological` | `all_3_modalities` |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    piv = metrics_df.pivot(index="model", columns="feature_set", values="delta_mae_vs_baseline").reindex(
        index=MODEL_NAMES, columns=FEATURE_SETS
    )
    for m in MODEL_NAMES:
        vals = " | ".join(
            f"{piv.loc[m, f]:+.4f}" if pd.notna(piv.loc[m, f]) else "—" for f in FEATURE_SETS
        )
        lines.append(f"| `{m}` | {vals} |")

    lines.extend([
        "",
        "## OOF SHAP Modality-Block Attribution (`all_3_modalities`)",
        "",
        "| Model | Subjective | Behavioral | Physiological |",
        "|---|---:|---:|---:|",
    ])
    spiv = shap_blocks_df.pivot(index="model", columns="block", values="mean_abs_shap")
    for m in spiv.index:
        lines.append(
            f"| `{m}` | {spiv.loc[m, 'subjective']:.4f} | {spiv.loc[m, 'behavioral']:.4f} | "
            f"{spiv.loc[m, 'physiological']:.4f} |"
        )

    lines.extend([
        "",
        "## Figures",
        "1. ![Model Leaderboard](figures/fig1_model_leaderboard.png)",
        "2. ![Modality Ablation Heatmap](figures/fig2_modality_ablation_heatmap.png)",
        "3. ![Participant Heterogeneity](figures/fig3_participant_heterogeneity.png)",
        "4. ![Calibration and ROC](figures/fig4_calibration_and_roc.png)",
        "5. ![SHAP Modality Blocks](figures/fig5_shap_modality_blocks.png)",
        "",
        "## Methodological Note",
        "All 9 models are evaluated on identical 54-fold leave-one-participant-out (LOPO) splits. "
        "Personal sleep-efficiency baselines (`se_baseline`) are computed strictly from past nights (`d-1` and earlier), "
        "and missing-baseline fallbacks use the training-fold mean `y`. Imputers, scalers, ElasticNetCV hyperparameters, "
        "conformal calibration quantiles (participant-split 5-fold inside each training fold), and SHAP backgrounds are "
        "fitted strictly within each training fold without touching the held-out participant.",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

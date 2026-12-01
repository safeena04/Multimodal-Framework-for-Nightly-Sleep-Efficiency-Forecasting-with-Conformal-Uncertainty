"""Run the Multi-Model Comparative Study on the frozen LifeSnaps 3-modality cohort.

Usage:
    python scripts/run_comparative_study.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.comparative_study import (
    DEFAULT_COHORT_PATH,
    SEED,
    compute_oof_shap_blocks,
    generate_figures,
    run_benchmark,
    write_comparative_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-model comparative study on frozen LifeSnaps cohort.")
    parser.add_argument("--cohort", type=Path, default=ROOT / DEFAULT_COHORT_PATH)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "comparative_study")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    cohort = pd.read_csv(args.cohort, parse_dates=["date"])
    print(f"Loaded frozen cohort: {len(cohort)} rows, {cohort['participant_id'].nunique()} participants")

    metrics_df, oof_df = run_benchmark(cohort, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics_all.csv"
    metrics_df.to_csv(metrics_path, index=False)
    oof_df.to_csv(args.out_dir / "oof_predictions.csv", index=False)
    print(f"Saved metrics to {metrics_path}")

    all3 = metrics_df[metrics_df["feature_set"] == "all_3_modalities"].set_index("model")["equal_participant_mae"]
    top_linear = min(["huber", "ridge"], key=lambda m: float(all3[m]))
    top_tree = min(["hgb_l1", "rf"], key=lambda m: float(all3[m]))
    print(f"Computing OOF SHAP modality blocks for {top_linear} vs {top_tree}...")
    shap_blocks_df = compute_oof_shap_blocks(cohort, linear_model_name=top_linear, tree_model_name=top_tree, seed=args.seed)
    shap_blocks_df.to_csv(args.out_dir / "shap_modality_blocks.csv", index=False)

    fig_dir = args.out_dir / "figures"
    saved_figs = generate_figures(metrics_df, oof_df, shap_blocks_df, fig_dir, seed=args.seed)
    print(f"Generated {len(saved_figs)} figure files in {fig_dir}")

    report_path = write_comparative_report(metrics_df, shap_blocks_df, args.out_dir / "COMPARATIVE_STUDY.md")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()

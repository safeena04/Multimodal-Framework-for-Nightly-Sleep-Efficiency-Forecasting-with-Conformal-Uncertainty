"""Calendar-aware within-participant circular shifts for longitudinal null tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def circular_shift_columns(frame: pd.DataFrame, columns: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Rotate each person's input block by a nonzero number of calendar days.

    Outcomes, baselines, row order, and participant membership stay fixed. Gaps
    are NaN on the daily grid and move with the inputs, as in the E8 shift test;
    they must not be compressed into adjacent observations. Missing shifted
    inputs are handled by each model's training-fold imputer. Circular shifts
    assume a sufficiently stationary process and are not exact for arbitrary trends.
    """
    out = frame.copy()
    for _, idx in frame.groupby("participant_id", sort=True).indices.items():
        g = frame.iloc[idx].copy()
        g["date"] = pd.to_datetime(g["date"]).dt.normalize()
        if g["date"].duplicated().any():
            raise ValueError("circular shifts need unique participant-day rows")
        calendar = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        grid = g.set_index("date")[columns].reindex(calendar)
        shift = int(rng.integers(1, len(grid))) if len(grid) > 1 else 0
        rotated = pd.DataFrame(np.roll(grid.to_numpy(), shift, axis=0), index=calendar, columns=columns)
        out.iloc[idx, out.columns.get_indexer(columns)] = rotated.reindex(g["date"]).to_numpy()
    return out

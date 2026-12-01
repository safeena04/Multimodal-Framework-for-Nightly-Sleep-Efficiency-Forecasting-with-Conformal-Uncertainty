"""Calendar-aware within-participant circular shifts for longitudinal null tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


class CircularShiftPlan:
    """Precompute calendar locations; each draw still samples the same nonzero shifts."""
    def __init__(self, frame, columns):
        self.columns = list(columns)
        self.groups = []
        for _, idx in frame.groupby("participant_id", sort=True).indices.items():
            g = frame.iloc[idx].copy()
            g["date"] = pd.to_datetime(g["date"]).dt.normalize()
            if g["date"].duplicated().any():
                raise ValueError("circular shifts need unique participant-day rows")
            calendar = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
            grid = g.set_index("date")[self.columns].reindex(calendar).to_numpy()
            self.groups.append((idx, grid, calendar.get_indexer(g["date"])))

    def apply(self, frame, rng):
        out = frame.copy()
        values = np.empty((len(frame), len(self.columns)))
        for idx, grid, positions in self.groups:
            shift = int(rng.integers(1, len(grid))) if len(grid) > 1 else 0
            values[idx] = np.roll(grid, shift, axis=0)[positions]
        out[self.columns] = values
        return out


def circular_shift_columns(frame: pd.DataFrame, columns: list[str], rng: np.random.Generator, *, plan=None) -> pd.DataFrame:
    """Rotate each person's input block on its daily calendar, including NaN gaps.

    Outcomes, baselines and row order remain fixed. A prepared plan avoids
    rebuilding the same calendars for every draw without changing the RNG stream.
    Circular shifts assume sufficient stationarity, not arbitrary trend invariance.
    """
    return (plan if plan is not None else CircularShiftPlan(frame, columns)).apply(frame, rng)

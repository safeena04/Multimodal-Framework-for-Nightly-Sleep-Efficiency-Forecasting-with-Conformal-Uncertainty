"""Load the two PMData files we need into one nightly table.

Expected layout (only these files are needed)::

    data/raw/pmdata/
        p01/pmsys/wellness.csv
        p01/fitbit/sleep.json
        p02/...

Output: one row per participant-day ``d`` with

* ``stress``  - today's stress, 1 (very relaxed) .. 5 (highly stressed)
* ``mood``, ``fatigue``, ``soreness``, ``readiness`` - PMSys values as given
* ``se_prev`` - SE of the night that ENDED on the morning of day d
* ``se_next`` - SE of the night that STARTS on the evening of day d (target)

SE is computed as 100 * minutesAsleep / timeInBed (the base paper's
definition); Fitbit's own ``efficiency`` field is undocumented and not used.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from app import config

log = logging.getLogger(__name__)

WELLNESS_COLS = ["stress", "mood", "fatigue", "soreness", "readiness"]


def _participant_dirs(root: Path) -> list[Path]:
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower().startswith("p"))
    if not dirs:
        raise FileNotFoundError(
            f"No participant folders (p01, p02, ...) found in {root}. "
            "Run scripts/download_pmdata.py first."
        )
    return dirs


def _timezone(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid PMData timezone: {tz!r}") from exc


def read_wellness(path: Path, tz: str = config.PMDATA_TIMEZONE,
                  sleep: pd.DataFrame | None = None) -> pd.DataFrame:
    """Average daily reports only after applying the selected target sleep's strict cutoff.

    PMSys timestamps are UTC. Fitbit's timezone-naive sleep clocks are local.
    Without a selected target sleep a report remains available as history; when
    a target exists but its start is unknown, no report can pass the cutoff.
    Dates whose reports are all excluded remain present with missing wellness.
    """
    zone = _timezone(tz)
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "stress" not in df.columns:
        raise ValueError(f"{path} has no 'stress' column; columns are {list(df.columns)}")
    time_col = next((c for c in ("effective_time_frame", "date", "timestamp") if c in df.columns), None)
    if time_col is None:
        raise ValueError(f"{path} has no timestamp column")
    ts = pd.to_datetime(df[time_col], errors="coerce", utc=True, format="mixed")
    if ts.isna().any():
        raise ValueError(f"{path} has {int(ts.isna().sum())} missing or invalid wellness timestamps")
    df["report_time"] = ts.dt.tz_convert(zone).dt.tz_localize(None)
    df["date"] = df["report_time"].dt.normalize()
    dates = pd.DatetimeIndex(df["date"].unique(), name="date")
    keep = ["date"] + [c for c in WELLNESS_COLS if c in df.columns]
    for c in keep[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if sleep is not None:
        targets = sleep[["night_end", "sleep_start"]].assign(
            date=sleep["night_end"] - pd.Timedelta(days=1), has_target=True)
        df = df.merge(targets[["date", "sleep_start", "has_target"]], on="date", how="left", validate="many_to_one")
        allowed = df["has_target"].isna() | (df["report_time"] < df["sleep_start"])
        log.info("%s: excluded %d reports at/after target bedtime or with unknown target start", path, int((~allowed).sum()))
        df = df[allowed]
    # Filter individual reports BEFORE averaging; retain excluded dates for the calendar.
    return df[keep].groupby("date").mean(numeric_only=True).reindex(dates).sort_index().reset_index()


def is_night_start(start, start_hour: int = config.NIGHT_START_HOUR, end_hour: int = config.NIGHT_END_HOUR) -> bool:
    """True if a local start time lies in [start_hour:00, 24:00) or [00:00, end_hour:00) (default 18:00 to 06:00).
    A missing or unparseable start time cannot be shown to be a night, so it is not one."""
    ts = pd.to_datetime(start, errors="coerce")
    if pd.isna(ts):
        return False
    return bool(ts.hour >= start_hour or ts.hour < end_hour)


def select_sleep_logs(path: Path, min_tib: float = config.MIN_TIME_IN_BED_MIN,
                      night_filter: bool | None = None, tz: str = config.PMDATA_TIMEZONE) -> pd.DataFrame:
    """Nightly SE table of one participant. With the night filter (default ``config.PMDATA_NIGHT_FILTER``) only logs that
    start between 18:00 and 06:00 local time are nights; the others (daytime naps Fitbit marked as main sleep) are dropped.
    ``df.attrs['night_filter']`` holds the counts: logs_total, eligible (passed the main-sleep / time-in-bed / date checks),
    dropped_not_night, kept_logs."""
    zone = _timezone(tz)
    night_filter = config.PMDATA_NIGHT_FILTER if night_filter is None else night_filter

    def local_time(value):
        stamp = pd.to_datetime(value, errors="coerce")
        if pd.isna(stamp):
            return pd.NaT
        return stamp.tz_convert(zone).tz_localize(None) if stamp.tzinfo is not None else stamp
    with open(path, "r", encoding="utf-8") as fh:
        logs = json.load(fh)
    if isinstance(logs, dict):  # some exports wrap the list
        logs = logs.get("sleep", [])
    rows, eligible, dropped = [], 0, 0
    for item in logs:
        main = item.get("mainSleep", item.get("isMainSleep", True))
        if main is False:
            continue
        tib = item.get("timeInBed")
        asleep = item.get("minutesAsleep")
        date = item.get("dateOfSleep")
        if tib is None or asleep is None or date is None or tib < min_tib:
            continue
        eligible += 1
        start = local_time(item.get("startTime"))
        if night_filter and not is_night_start(start):
            dropped += 1
            continue
        rows.append(
            {
                "night_end": pd.to_datetime(date).normalize(),
                "sleep_start": start,
                "sleep_end": local_time(item.get("endTime")),
                "time_in_bed": float(tib),
                "minutes_asleep": float(asleep),
                "minutes_awake": float(item.get("minutesAwake", np.nan)),
                "minutes_to_fall_asleep": float(item.get("minutesToFallAsleep", np.nan)),
            }
        )
    counts = {"logs_total": int(len(logs)), "eligible": int(eligible), "dropped_not_night": int(dropped),
              "kept_logs": int(len(rows))}
    sl = pd.DataFrame(rows)
    if sl.empty:
        out = pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c in {"night_end", "sleep_start", "sleep_end"} else float)
                            for c in ["night_end", "sleep_start", "sleep_end", "se", "time_in_bed",
                                      "minutes_asleep", "minutes_awake", "minutes_to_fall_asleep"]})
        out.attrs["night_filter"] = counts
        return out
    # Two main sleeps ending on the same date -> keep the longest.
    # Keep an intact record, including missing timestamps (groupby.last can mix records).
    sl = sl.sort_values("time_in_bed", kind="stable").drop_duplicates("night_end", keep="last")
    sl["se"] = 100.0 * sl["minutes_asleep"] / sl["time_in_bed"]
    out = sl[(sl["se"] > 0) & (sl["se"] <= 100)].sort_values("night_end").reset_index(drop=True)
    out.attrs["night_filter"] = counts
    return out


def read_sleep(path: Path, min_tib: float = config.MIN_TIME_IN_BED_MIN, night_filter: bool | None = None) -> pd.DataFrame:
    """Selected nightly SE and local sleep timestamps; shared with the timing audit."""
    return select_sleep_logs(path, min_tib=min_tib, night_filter=night_filter)


def night_filter_report(root: Path | str = config.RAW_PMDATA_DIR) -> pd.DataFrame:
    """Per participant: how many sleep logs the night filter drops (computed with the filter ON, whatever the flag)."""
    rows = []
    for pdir in _participant_dirs(Path(root)):
        spath = pdir / "fitbit" / "sleep.json"
        if not spath.exists():
            continue
        c = read_sleep(spath, night_filter=True).attrs["night_filter"]
        rows.append({"participant_id": pdir.name, **c})
    return pd.DataFrame(rows)


def load_pmdata(
    root: Path | str = config.RAW_PMDATA_DIR,
    stress_higher_is_relaxed: bool = config.PMDATA_STRESS_HIGHER_IS_RELAXED,
) -> pd.DataFrame:
    root = Path(root)
    frames = []
    for pdir in _participant_dirs(root):
        wpath = pdir / "pmsys" / "wellness.csv"
        spath = pdir / "fitbit" / "sleep.json"
        if not (wpath.exists() and spath.exists()):
            log.warning("Skipping %s: missing wellness.csv or sleep.json", pdir.name)
            continue
        sl_all = read_sleep(spath)
        w = read_wellness(wpath, sleep=sl_all)
        c = sl_all.attrs.get("night_filter", {})
        log.info("%s: %d sleep logs, %d eligible, %d dropped by the night filter (start not 18:00-06:00), %d kept",
                 pdir.name, c.get("logs_total", 0), c.get("eligible", 0), c.get("dropped_not_night", 0),
                 c.get("kept_logs", 0))
        s = sl_all[["night_end", "se", "sleep_start", "sleep_end"]]
        # se_next: the night d -> d+1 ends on d+1. se_prev: the night ending on d.
        nxt = s.assign(date=s["night_end"] - pd.Timedelta(days=1)).rename(columns={"se": "se_next"})
        prv = s.rename(columns={"night_end": "date", "se": "se_prev"})
        # Include sleep-only dates (and their target dates) before features are built.
        dates = pd.concat([w["date"], nxt["date"], prv["date"]], ignore_index=True).dropna()
        if dates.empty:
            continue
        df = pd.DataFrame({"date": pd.date_range(dates.min(), dates.max(), freq="D")})
        df = df.merge(w, on="date", how="left", validate="one_to_one")
        df = df.merge(nxt[["date", "se_next", "sleep_start", "sleep_end"]], on="date", how="left", validate="one_to_one")
        df = df.merge(prv[["date", "se_prev"]], on="date", how="left", validate="one_to_one")
        df.insert(0, "participant_id", pdir.name)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No usable participant data under {root}")
    out = pd.concat(frames, ignore_index=True)

    if stress_higher_is_relaxed:
        # Sanity check before flipping: on the McLean scale stress and mood
        # both run "higher = better", so they should correlate positively.
        if {"stress", "mood"} <= set(out.columns):
            rho = out[["stress", "mood"]].corr(method="spearman").iloc[0, 1]
            log.info("Spearman(raw stress, mood) = %.2f (positive expected if 5 = relaxed)", rho)
            if rho < 0:
                log.warning(
                    "Raw stress correlates NEGATIVELY with mood (%.2f). Your copy may already use "
                    "5 = highly stressed; set S2S_PMDATA_STRESS_HIGHER_IS_RELAXED=false.", rho
                )
        out["stress"] = 6.0 - out["stress"]
    out = out.sort_values(["participant_id", "date"]).reset_index(drop=True)
    return out


def describe(df: pd.DataFrame) -> dict:
    labelled = df.dropna(subset=["stress", "se_next"])
    return {
        "participants": int(df["participant_id"].nunique()),
        "days": int(len(df)),
        "labelled_nights": int(len(labelled)),
        "se_mean": round(float(labelled["se_next"].mean()), 2) if len(labelled) else None,
        "se_sd": round(float(labelled["se_next"].std()), 2) if len(labelled) else None,
        "stress_mean": round(float(labelled["stress"].mean()), 2) if len(labelled) else None,
        "poor_se_rate": round(float((labelled["se_next"] < config.SE_GOOD_THRESHOLD).mean()), 3)
        if len(labelled) else None,
    }

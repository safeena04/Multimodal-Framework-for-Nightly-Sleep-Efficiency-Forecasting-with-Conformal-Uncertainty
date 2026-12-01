"""Regression coverage for shared sleep selection and strict prediction-time inputs."""
import json
from pathlib import Path

import pandas as pd
import pytest

from app.data.pmdata_loader import load_pmdata, read_sleep, read_wellness, select_sleep_logs
from app.features import build_features, labelled
from app.followups import _read_sleep_ends, report_time_check


def sleep_log(date, start, end, tib=480, asleep=432):
    return {"dateOfSleep": date, "startTime": start, "endTime": end,
            "timeInBed": tib, "minutesAsleep": asleep, "mainSleep": True}


def write_participant(root, reports, sleeps, pid="p01"):
    p = root / pid
    (p / "pmsys").mkdir(parents=True)
    (p / "fitbit").mkdir()
    pd.DataFrame(reports).to_csv(p / "pmsys/wellness.csv", index=False)
    (p / "fitbit/sleep.json").write_text(json.dumps(sleeps))
    return p


@pytest.mark.parametrize("pid,date,report,start", [
    ("p03", "2020-01-05", "2020-01-05T21:48:08.753Z", "2020-01-05T22:46:30"),
    ("p04", "2020-01-20", "2020-01-20T19:51:26.279Z", "2020-01-20T19:30:00"),
])
def test_exact_audited_post_bedtime_reports_are_excluded(tmp_path, pid, date, report, start):
    end_date = str((pd.Timestamp(date) + pd.Timedelta(days=1)).date())
    p = write_participant(tmp_path, [{"effective_time_frame": report, "stress": 3, "mood": 4}],
                          [sleep_log(end_date, start, end_date + "T07:00:00")], pid)
    daily = load_pmdata(tmp_path)
    row = daily.set_index("date").loc[pd.Timestamp(date)]
    assert pd.isna(row["stress"]) and pd.isna(row["mood"])
    assert row["se_next"] == pytest.approx(90)
    assert row["sleep_start"] == pd.Timestamp(start)
    assert labelled(build_features(daily)).empty
    assert report_time_check(tmp_path)["days"].set_index("date").loc[pd.Timestamp(date), "before_bed"] == 0
    assert read_wellness(p / "pmsys/wellness.csv", sleep=read_sleep(p / "fitbit/sleep.json"))["stress"].isna().all()


@pytest.mark.parametrize("date,utc_hour", [("2020-01-05", 20), ("2020-07-05", 19)])
def test_cutoff_is_strict_and_precedes_aggregation_in_winter_and_summer(tmp_path, date, utc_hour):
    # Bedtime is 21:30 local (UTC+1 in winter, UTC+2 in summer).
    reports = [{"effective_time_frame": f"{date}T{utc_hour:02d}:{minute}:00Z", "stress": stress, "mood": stress}
               for minute, stress in [("29", 1), ("30", 3), ("31", 5)]]
    end_date = str((pd.Timestamp(date) + pd.Timedelta(days=1)).date())
    write_participant(tmp_path, reports, [sleep_log(end_date, date + "T21:30:00", end_date + "T07:00:00")])
    row = load_pmdata(tmp_path, stress_higher_is_relaxed=False).set_index("date").loc[pd.Timestamp(date)]
    assert row["stress"] == 1 and row["mood"] == 1


def test_report_exactly_at_bedtime_is_not_before_bed(tmp_path):
    write_participant(tmp_path, [{"effective_time_frame": "2020-01-01T21:00:00Z", "stress": 3}],
                      [sleep_log("2020-01-02", "2020-01-01T22:00:00", "2020-01-02T06:00:00")])
    assert load_pmdata(tmp_path)["stress"].isna().all()
    days = report_time_check(tmp_path)["days"].set_index("date")
    assert days.loc[pd.Timestamp("2020-01-01"), "before_bed"] == 0


def test_sleep_only_dates_contribute_to_expanding_history_before_labelling(tmp_path):
    # Jan 2 has no wellness report, but its SE must contribute to Jan 3's baseline.
    reports = [{"effective_time_frame": d + "T08:00:00Z", "stress": 3} for d in ["2020-01-01", "2020-01-03"]]
    sleeps = [sleep_log("2020-01-01", "2019-12-31T22:00:00", "2020-01-01T06:00:00", asleep=384),
              sleep_log("2020-01-02", "2020-01-01T22:00:00", "2020-01-02T06:00:00", asleep=432),
              sleep_log("2020-01-04", "2020-01-03T22:00:00", "2020-01-04T06:00:00", asleep=456)]
    write_participant(tmp_path, reports, sleeps)
    daily = load_pmdata(tmp_path)
    indexed = daily.set_index("date")
    assert indexed.index.equals(pd.date_range("2019-12-31", "2020-01-04", name="date"))
    assert pd.isna(indexed.loc["2020-01-02", "stress"])
    assert indexed.loc["2020-01-02", "se_prev"] == 90
    feats = labelled(build_features(daily)).set_index("date")
    assert list(feats.index) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-03")]
    assert feats.loc["2020-01-03", "se_baseline"] == 85
    assert feats.loc["2020-01-03", "se_n_past"] == 2
    assert pd.isna(feats.loc["2020-01-03", "stress_lag1"])


def test_timing_flags_use_longest_eligible_target_not_latest_wake(tmp_path):
    sleeps = [sleep_log("2020-01-02", "2020-01-01T22:00:00", "2020-01-02T06:00:00"),
              sleep_log("2020-01-02", "2020-01-02T03:00:00", "2020-01-02T07:00:00", tib=240, asleep=200),
              sleep_log("2020-01-02", "2020-01-02T05:00:00", "2020-01-02T09:00:00", tib=120, asleep=100)]
    p = write_participant(tmp_path, [{"effective_time_frame": "2020-01-01T22:00:00Z", "stress": 3}], sleeps)
    path = p / "fitbit/sleep.json"
    selected = read_sleep(path)
    timing = _read_sleep_ends(path)
    assert len(selected) == len(timing) == 1
    assert selected.iloc[0]["sleep_start"] == timing.iloc[0]["bed_time"] == pd.Timestamp("2020-01-01T22:00:00")
    assert selected.iloc[0]["sleep_end"] == timing.iloc[0]["wake_time"] == pd.Timestamp("2020-01-02T06:00:00")
    daily = load_pmdata(tmp_path).set_index("date")
    assert daily.loc["2020-01-01", "sleep_start"] == timing.iloc[0]["bed_time"]
    assert daily.loc["2020-01-01", "se_next"] == 90
    assert pd.isna(daily.loc["2020-01-01", "stress"])
    assert report_time_check(tmp_path)["days"].set_index("date").loc[pd.Timestamp("2020-01-01"), "before_bed"] == 0


@pytest.mark.parametrize("logs", [[], [sleep_log("2020-01-02", "2020-01-01T22:00:00", "2020-01-02T06:00:00", tib=60, asleep=50)]])
def test_empty_sleep_selection_has_mergeable_timestamp_schema(tmp_path, logs):
    p = write_participant(tmp_path, [{"effective_time_frame": "2020-01-01T08:00:00Z", "stress": 3}], logs)
    timing = _read_sleep_ends(p / "fitbit/sleep.json")
    assert timing.empty and list(timing.columns) == ["night_end_date", "wake_time", "bed_time"]
    assert all(pd.api.types.is_datetime64_any_dtype(timing[c]) for c in timing)
    assert len(load_pmdata(tmp_path)) == 1
    assert report_time_check(tmp_path)["days"]["before_bed"].isna().all()


def test_selected_record_does_not_borrow_missing_end_from_another_sleep(tmp_path):
    p = write_participant(tmp_path, [{"effective_time_frame": "2020-01-01T08:00:00Z", "stress": 3}],
                          [sleep_log("2020-01-02", "2020-01-01T22:00:00", None),
                           sleep_log("2020-01-02", "2020-01-02T03:00:00", "2020-01-02T07:00:00", tib=240, asleep=200)])
    selected = read_sleep(p / "fitbit/sleep.json")
    timing = _read_sleep_ends(p / "fitbit/sleep.json")
    assert pd.isna(selected.iloc[0]["sleep_end"]) and pd.isna(timing.iloc[0]["wake_time"])


def test_timezone_aware_sleep_clocks_are_converted_before_cutoff(tmp_path):
    p = write_participant(tmp_path, [{"effective_time_frame": "2020-01-01T21:30:00Z", "stress": 3}],
                          [sleep_log("2020-01-02", "2020-01-01T21:00:00Z", "2020-01-02T05:00:00Z")])
    selected = select_sleep_logs(p / "fitbit/sleep.json")
    assert selected.iloc[0]["sleep_start"] == pd.Timestamp("2020-01-01T22:00:00")
    assert load_pmdata(tmp_path)["stress"].isna().all()


def test_invalid_timezone_and_report_timestamp_fail_explicitly(tmp_path):
    p = write_participant(tmp_path, [{"effective_time_frame": "not-a-timestamp", "stress": 3}], [])
    with pytest.raises(ValueError, match="Invalid PMData timezone"):
        read_wellness(p / "pmsys/wellness.csv", tz="Invalid/Timezone")
    with pytest.raises(ValueError, match="invalid wellness timestamps"):
        load_pmdata(tmp_path)


def test_bundled_pmdata_excludes_audited_rows():
    root = Path(__file__).resolve().parents[1] / "data/raw/pmdata"
    if not (root / "p03/pmsys/wellness.csv").exists():
        pytest.skip("PMData raw files are not installed")
    daily = load_pmdata(root).set_index(["participant_id", "date"])
    for pid, date in [("p03", "2020-01-05"), ("p04", "2020-01-20")]:
        row = daily.loc[(pid, pd.Timestamp(date))]
        assert pd.isna(row["stress"]) and pd.notna(row["se_next"])

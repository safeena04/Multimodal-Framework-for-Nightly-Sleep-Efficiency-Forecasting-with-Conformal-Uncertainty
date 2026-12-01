"""Versioned execution plans, input provenance, and current-only reporting."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_all_test", ROOT / "scripts/run_all.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_is_acyclic_and_declares_power_before_equivalence(runner):
    stages = runner.plan(["pmdata", "lifesnaps", "mmash"], {"mmash": {"available": False}})
    done = set()
    while len(done) < len(stages):
        ready = {n for n, s in stages.items() if set(s["depends"]) <= done}
        assert ready - done
        done |= ready
    assert "mmash" not in stages
    assert stages["lifesnaps_models"]["depends"] == ["lifesnaps_power"]
    assert stages["pmdata_timing"]["depends"] == ["pmdata_followups"]
    assert "figures" in stages["summary"]["depends"]


def test_dataset_inventory_hashes_contents_and_reports_absent_data(runner, tmp_path):
    folder = tmp_path / "pmdata/p01/pmsys"
    folder.mkdir(parents=True)
    path = folder / "wellness.csv"
    path.write_text("stress\n3\n")
    paths = {"pmdata": tmp_path / "pmdata", "lifesnaps": tmp_path / "missing", "mmash": tmp_path / "missing"}
    first = runner.dataset_inventory(paths)
    path.write_text("stress\n4\n")
    second = runner.dataset_inventory(paths)
    assert first["pmdata"]["combined_sha256"] != second["pmdata"]["combined_sha256"]
    assert not first["lifesnaps"]["available"] and not first["mmash"]["available"]


def test_partial_inventory_run_is_isolated_resumable_and_detects_tampering(tmp_path):
    if not (ROOT / "data/raw/pmdata/p01/pmsys/wellness.csv").exists():
        pytest.skip("local PMData required for integration test")
    out = tmp_path / "versioned"
    command = [sys.executable, "-B", str(ROOT / "scripts/run_all.py"), "--sources", "pmdata", "--stages", "inventory", "--output", str(out)]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["status"] == "partial" and manifest["stages"]["inventory"]["status"] == "complete"
    assert manifest["row_counts"]["pmdata"]["labelled_rows"] > 0
    assert manifest["git"]["commit"] and manifest["source_hashes"]["scripts/run_all.py"]
    assert manifest["packages"]["numpy"] and manifest["datasets"]["pmdata"]["files"]
    assert manifest["stages"]["inventory"]["command"]
    resume = [sys.executable, "-B", str(ROOT / "scripts/run_all.py"), "--resume", str(out), "--stages", "inventory"]
    subprocess.run(resume, cwd=ROOT, check=True, capture_output=True, text=True)
    (out / "row_counts.json").write_text("{}")
    result = subprocess.run(resume, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "artifact changed" in result.stderr


def test_oof_validation_rejects_inconsistent_summary(tmp_path):
    from app.run_report import validate_oof
    frame = pd.DataFrame({"model": ["ridge"], "seed": [0], "participant_id": ["p01"], "date": ["2020-01-01"], "se_next": [90.], "oof_pred": [88.]})
    frame.to_csv(tmp_path / "E6_oof_predictions.csv", index=False)
    pd.DataFrame({"model": ["ridge"], "mae_mean": [2.]}).to_csv(tmp_path / "E6_model_comparison.csv", index=False)
    assert validate_oof(tmp_path)["mae_reproduced"]
    pd.DataFrame({"model": ["ridge"], "mae_mean": [1.]}).to_csv(tmp_path / "E6_model_comparison.csv", index=False)
    with pytest.raises(ValueError, match="do not reproduce"):
        validate_oof(tmp_path)


def test_requirements_are_exact_pins():
    entries = [s for s in (ROOT / "requirements.txt").read_text().splitlines() if s and not s.startswith("#")]
    assert len(entries) > 20 and all("==" in s and ">=" not in s for s in entries)


def test_completed_resume_preserves_manifest_and_detects_artifact_tampering(runner, tmp_path):
    path = tmp_path / "artifact.csv"
    path.write_text("current\n")
    manifest = {"status": "complete", "completed_at": "original execution timestamp", "execution_environment": {},
                "stages": {"inventory": {"status": "complete", "artifacts": {"artifact.csv": runner.sha256(path)}}}}
    runner.write_json(tmp_path / "run_manifest.json", manifest)
    before = (tmp_path / "run_manifest.json").read_bytes()
    runner.run(tmp_path, manifest, {"stage_workers": 1})
    assert (tmp_path / "run_manifest.json").read_bytes() == before
    path.write_text("changed\n")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.run(tmp_path, manifest, {"stage_workers": 1})


def test_publication_preserves_history_and_rejects_partial_or_smoke(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    results = tmp_path / "results"
    version = results / "runs/current-version"
    (version / "pmdata").mkdir(parents=True)
    (version / "pmdata/new.csv").write_text("current\n")
    (version / "FINAL_SUMMARY.md").write_text("current results [data](pmdata/new.csv)\n")
    (version / "run_manifest.json").write_text('{}')
    (results / "pmdata").mkdir()
    (results / "pmdata/old.csv").write_text("old\n")
    (results / "FINAL_SUMMARY.md").write_text("historical MAE 99\n")
    with pytest.raises(ValueError, match="complete full-profile"):
        runner.publish_current(version, {"status": "partial", "settings": {"profile": "full"}})
    with pytest.raises(ValueError, match="complete full-profile"):
        runner.publish_current(version, {"status": "complete", "settings": {"profile": "smoke"}})
    manifest = {"status": "complete", "settings": {"profile": "full"}}
    runner.publish_current(version, manifest)
    assert "historical MAE 99" in (results / "ARCHIVE_HISTORICAL.md").read_text()
    assert "historical MAE 99" not in (results / "FINAL_SUMMARY.md").read_text()
    assert "runs/current-version/pmdata/new.csv" in (results / "FINAL_SUMMARY.md").read_text()
    assert (results / "archive/current-version/pmdata/old.csv").exists()
    assert (results / "pmdata/new.csv").exists() and not (results / "pmdata/old.csv").exists()
    runner.publish_current(version, manifest)  # idempotent

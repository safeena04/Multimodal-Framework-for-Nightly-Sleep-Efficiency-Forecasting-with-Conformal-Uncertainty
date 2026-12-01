"""Versioned, resumable research runner. See README.md for defaults and examples."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def package_versions():
    return dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))


@contextmanager
def run_lock(output):
    """OS-managed lock releases automatically after a crash; no manual lock cleanup."""
    with (output / ".run.lock").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("This run is already active; do not resume it concurrently") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def git_info():
    def git(*args):
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True)
        return p.stdout
    patch = git("diff", "--binary", "--", "app", "scripts", "tests", "requirements.txt", "README.md")
    return {"commit": git("rev-parse", "HEAD").decode().strip(),
            "status": git("status", "--porcelain", "--untracked-files=normal").decode(errors="replace").splitlines(),
            "source_patch_sha256": hashlib.sha256(patch).hexdigest()}, patch


def dataset_inventory(paths):
    result = {}
    for name, root in paths.items():
        root = Path(root)
        if name == "pmdata":
            files = sorted(p for p in root.glob("p*/**/*") if p.is_file() and p.name in {"wellness.csv", "sleep.json"})
        elif name == "lifesnaps":
            files = [root / n for n in ["daily_fitbit_sema_df_unprocessed.csv", "hourly_fitbit_sema_df_unprocessed.csv"]]
            files = [p for p in files if p.is_file()]
        else:
            files = sorted(root.glob("user_*/*.csv")) if root.exists() else []
        entries = {p.relative_to(root).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}
        result[name] = {"root": str(root.resolve()), "available": bool(entries), "files": entries,
                        "combined_sha256": hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}
    return result


def snapshot_source(destination):
    entries = {}
    files = sorted(p for d in ["app", "scripts", "tests"] for p in (ROOT / d).rglob("*.py"))
    files += [ROOT / p for p in ["requirements.txt", "README.md", "pytest.ini", "NEXT_STEPS.md", "CLAUDE.md"] if (ROOT / p).exists()]
    for path in files:
        relative = path.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        entries[relative.as_posix()] = sha256(target)
    return entries


def load_script(name):
    spec = importlib.util.spec_from_file_location("research_" + name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan(sources, available):
    stages = {"inventory": {"depends": [], "patterns": ["row_counts.json", "environment_details.json"]}}
    def add(name, depends, patterns):
        stages[name] = {"depends": depends, "patterns": patterns}
    if "lifesnaps" in sources:
        add("lifesnaps_power", ["inventory"], ["lifesnaps/E14_power*"])
        add("lifesnaps_models", ["lifesnaps_power"], ["lifesnaps/*"])
    if "pmdata" in sources:
        add("pmdata_experiments", ["inventory"], [f"pmdata/E{n}_*" for n in [1, 4, 5, 6, 7]] + ["pmdata/meta*.json"])
        add("pmdata_followups", ["pmdata_experiments"], [f"pmdata/E{n}_*" for n in [8, 9, 10]] + ["pmdata/meta_followups.json"])
        add("pmdata_timing", ["pmdata_followups"], ["pmdata/E11_*", "pmdata/E12_*", "pmdata/meta_timing_audit.json"])
        add("pmdata_explain", ["pmdata_experiments"], ["pmdata/SHAP*", "pmdata/whatif_curves.csv", "figures/shap_bar*", "figures/shap_beeswarm*", "figures/shap_mean_abs.csv"])
        add("pmdata_window10", ["pmdata_experiments"], ["pmdata_sensitivity_window_10/*"])
        add("pmdata_night_log", ["pmdata_experiments"], ["pmdata/night_filter_log.csv"])
        add("api_model", ["pmdata_experiments"], ["models/*", "last_train_report.json"])
    if "synthetic" in sources:
        add("synthetic", ["inventory"], ["synthetic/*"])
    if "mmash" in sources and available.get("mmash", {}).get("available"):
        add("mmash", ["inventory"], ["mmash/*"])
    if {"pmdata", "lifesnaps"} <= set(sources):
        add("shap_stability", ["pmdata_experiments", "lifesnaps_models"], ["revision/*", "figures/shap_stability*"])
    if "pmdata" in sources:
        add("figures", [n for n in stages if n != "inventory"], ["figures/fig*"])
    add("summary", [n for n in stages], ["FINAL_SUMMARY.md"])
    return stages


def execute_worker(stage, output, settings):
    import numpy as np
    import pandas as pd
    from app import config, lifesnaps as L, timing_audit as T, refit_bootstrap as RB
    from app.data import pmdata_loader
    from app.features import build_features, labelled
    if settings["profile"] == "smoke":
        # Explicitly small deterministic cohorts; full runs never enter this branch.
        original_pm = pmdata_loader.load_pmdata
        def smoke_pm(*args, **kwargs):
            daily = original_pm(*args, **kwargs)
            ids = sorted(daily.participant_id.unique())[:6]
            return daily[daily.participant_id.isin(ids)].groupby("participant_id", group_keys=False).head(80).reset_index(drop=True)
        pmdata_loader.load_pmdata = smoke_pm
        original_life = L.load_raw
        def smoke_life(*args, **kwargs):
            daily, hourly = original_life(*args, **kwargs)
            primary = L.analysis_frame(L.features_from_panel(L.build_panel(daily, hourly)), 20)
            ids = sorted(primary.participant_id.unique())[:6]
            return daily[daily.id.isin(ids)].copy(), hourly[hourly.id.isin(ids)].copy()
        L.load_raw = smoke_life
    def csv(frame, relative):
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    for name in settings["sources"]:
        (output / name).mkdir(exist_ok=True)
    n_boot, n_perm, jobs = settings["n_boot"], settings["n_perm"], settings["jobs"]
    if stage == "inventory":
        counts = {}
        if "pmdata" in settings["sources"]:
            daily = pmdata_loader.load_pmdata()
            features = build_features(daily)
            real = labelled(features)
            counts["pmdata"] = {"daily_calendar_rows": len(daily), "feature_rows": len(features), "labelled_rows": len(real),
                                "participants": int(real.participant_id.nunique()), "sleep_history_rows": int(daily.se_prev.notna().sum()),
                                "effect_eligible_rows": int((real.stress >= 2).sum()),
                                "rows_per_participant": {str(k): int(v) for k, v in real.groupby("participant_id").size().items()}}
        if "lifesnaps" in settings["sources"]:
            d, h = L.load_raw(config.LIFESNAPS_DIR)
            frame = L.analysis_frame(L.features_from_panel(L.build_panel(d, h)), 20)
            counts["lifesnaps"] = {"raw_daily_rows": len(d), "raw_hourly_rows": len(h), "participants": int(frame.participant_id.nunique()), "labelled_rows": len(frame)}
        write_json(output / "row_counts.json", counts)
        from threadpoolctl import threadpool_info
        from app.data.synthetic import SCMConfig
        write_json(output / "environment_details.json", {"threadpools": threadpool_info(), "scm_defaults": SCMConfig().to_dict()})
    elif stage in {"pmdata_experiments", "synthetic"}:
        module = load_script("run_experiments")
        source = "pmdata" if stage == "pmdata_experiments" else "synthetic"
        sys.argv = ["run_experiments.py", "--source", source, "--only"] + (["E1", "E4", "E5", "E6", "E7"] if source == "pmdata" else ["E1", "E2", "E3", "E4", "E5", "E6", "E7"])
        if settings["profile"] == "smoke":
            module.SEEDS = [42]
            original_e7 = module.e7
            module.e7 = lambda daily, best, **kw: original_e7(daily, best, h_grid=[7], k_grid=[7], lambdas=[1], **kw)
        module.main()
    elif stage == "lifesnaps_power":
        load_script("run_lifesnaps").stage_power(output / "lifesnaps", config.LIFESNAPS_DIR, jobs, settings["life_sims"], n_perm)
    elif stage == "lifesnaps_models":
        load_script("run_lifesnaps").stage_models(output / "lifesnaps", config.LIFESNAPS_DIR, settings["life_bound"], n_perm, n_boot)
    elif stage == "pmdata_followups":
        module = load_script("run_followups")
        daily = pmdata_loader.load_pmdata()
        module.run_e8(output / "pmdata", daily)
        module.run_e9(output / "pmdata", daily)
        module.run_e10(output / "pmdata", daily, settings["pm_sims"], n_perm, jobs)
    elif stage == "pmdata_timing":
        module = load_script("run_timing_audit")
        daily = pmdata_loader.load_pmdata()
        module.run_e11(output / "pmdata", daily)
        from app.followups import smallest_effect_at_power
        bound = smallest_effect_at_power(pd.read_csv(output / "pmdata/E10_power.csv"))["grid"]
        if bound is None and settings["profile"] == "smoke":
            bound = 1.0  # explicit integration-test placeholder, never published
        if bound is None:
            raise ValueError("PMData power grid did not identify an 80% detectability bound")
        result = T.run_equivalence(labelled(build_features(daily)), bound=bound, n_boot=n_boot)
        result["bound_source"] = ("smoke-test placeholder, not an inferential bound" if settings["profile"] == "smoke" else
                                  "current-run E10 simulated 80% detectability grid; not scientific/clinical meaningfulness")
        csv(pd.DataFrame([result]), "pmdata/E12_tost.csv")
        from app.timing_report import e12_summary
        e5 = pd.read_csv(output / "pmdata/E5_permutation_test.csv")
        (output / "pmdata/E12_summary.md").write_text(e12_summary(result, float(e5.loc[e5.model == "Ridge", "observed_gain"].iloc[0])), encoding="utf-8")
        module._meta(output / "pmdata", "E12", result)
    elif stage == "pmdata_explain":
        load_script("run_shap").main()
        module = load_script("export_whatif_curves")
        real = labelled(build_features(pmdata_loader.load_pmdata()))
        csv(module.whatif_table(real, module.default_participant(real)), "pmdata/whatif_curves.csv")
    elif stage == "pmdata_window10":
        module = load_script("run_sensitivity_window")
        module.main(10)
    elif stage == "pmdata_night_log":
        load_script("pmdata_night_filter_log").main()
    elif stage == "api_model":
        from app.pipeline import train_and_report
        from app import registry
        model, report = train_and_report(pmdata_loader.load_pmdata(), "ridge", "stress_baseline", evaluate=True, source="pmdata")
        report.update(run_directory=str(output), run_id=output.name)
        registry.save(model, report)
    elif stage == "shap_stability":
        load_script("run_shap_stability").main()
    elif stage == "mmash":
        from app import mmash, mmash_report
        result = mmash.run_e13(mmash.build_table(config.MMASH_DIR))
        csv(result["all_users"], "mmash/E13_participants.csv")
        csv(result["correlations"], "mmash/E13_correlations.csv")
        (output / "mmash/E13_summary.md").write_text(mmash_report.e13_summary(result, str(config.MMASH_DIR)), encoding="utf-8")
    elif stage == "figures":
        module = load_script("make_figures")
        module._style()
        import matplotlib.pyplot as plt
        for name, builder in module.BUILDERS.items():
            if name.startswith("fig8_") and "synthetic" not in settings["sources"]:
                continue
            if name.startswith("fig10_") and not (output / "mmash/E13_participants.csv").exists():
                continue
            fig = builder(output)
            for ext in ["png", "pdf"]:
                fig.savefig(output / "figures" / f"{name}.{ext}", dpi=300, bbox_inches="tight")
            plt.close(fig)
    elif stage == "summary":
        from app.run_report import build_current_summary
        (output / "FINAL_SUMMARY.md").write_text(build_current_summary(output, settings), encoding="utf-8")
    else:
        raise ValueError(f"unknown stage {stage}")


def launch_stage(name, record, output, settings, environment):
    log = output / "logs" / (name + ".txt")
    command = record["command"]
    env = dict(environment)
    if name == "pmdata_window10":
        env["S2S_NIGHT_END_HOUR"] = "10"
    with log.open("ab") as stream:
        process = subprocess.run(command, cwd=output / "source", env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if process.returncode:
        raise RuntimeError(f"{name} exited {process.returncode}; see {log}")
    files = sorted({p for pattern in record["patterns"] for p in output.glob(pattern) if p.is_file()})
    return {p.relative_to(output).as_posix(): sha256(p) for p in files}


def run(output, manifest, settings, selected=None):
    stages = manifest["stages"]
    if selected:
        wanted = set()
        def include(name):
            if name not in stages:
                raise ValueError(f"unknown stage {name}")
            if name in wanted:
                return
            wanted.add(name)
            for dependency in stages[name]["depends"]:
                include(dependency)
        for name in selected:
            include(name)
    else:
        wanted = set(stages)
    environment = {**os.environ, **manifest["execution_environment"]}
    for name, record in stages.items():
        if record.get("status") == "complete":
            for relative, expected in record.get("artifacts", {}).items():
                if not (output / relative).exists() or sha256(output / relative) != expected:
                    raise ValueError(f"completed-stage artifact changed: {relative}; start a fresh run")
        elif record.get("status") == "running":
            record["status"] = "pending"
    if manifest.get("status") == "complete" and all(r["status"] == "complete" for r in stages.values()):
        print("Completed run verified; manifest and artifacts unchanged", flush=True)
        return
    manifest["status"] = "running"
    write_json(output / "run_manifest.json", manifest)

    running = {}
    with ThreadPoolExecutor(max_workers=settings["stage_workers"]) as pool:
        last_heartbeat = time.monotonic()
        while True:
            for name, record in stages.items():
                if len(running) >= settings["stage_workers"]:
                    break
                if name not in wanted or record["status"] == "complete" or name in running.values():
                    continue
                if not all(stages[d]["status"] == "complete" for d in record["depends"]):
                    continue
                record.update(status="running", started_at=utc_now(), log=f"logs/{name}.txt",
                              command=[sys.executable, "-B", str(output / "source/scripts/run_all.py"), "--worker", name,
                                       "--output", str(output), "--settings", str(output / "settings.json")],
                              cwd=str(output / "source"))
                future = pool.submit(launch_stage, name, record, output, settings, environment)
                running[future] = name
                print(f"START {name}", flush=True)
                write_json(output / "run_manifest.json", manifest)
            if not running:
                break
            finished, _ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
            for future in finished:
                name = running.pop(future)
                record = stages[name]
                try:
                    record.update(artifacts=future.result(), status="complete", completed_at=utc_now())
                    if name == "inventory":
                        manifest["row_counts"] = json.loads((output / "row_counts.json").read_text())
                    print(f"DONE  {name}", flush=True)
                except Exception as exc:
                    record.update(status="failed", error=str(exc), completed_at=utc_now())
                    manifest.update(status="failed", error=str(exc))
                    write_json(output / "run_manifest.json", manifest)
                    raise
                write_json(output / "run_manifest.json", manifest)
            if time.monotonic() - last_heartbeat >= 30:
                print("RUNNING " + ", ".join(running.values()), flush=True)
                last_heartbeat = time.monotonic()
    manifest.update(status="complete" if wanted == set(stages) else "partial", completed_at=utc_now())
    write_json(output / "run_manifest.json", manifest)



def publish_current(output, manifest):
    """Publish verified full-run aliases, moving previous artifacts to an archive."""
    if manifest["status"] != "complete" or manifest["settings"]["profile"] != "full":
        raise ValueError("Only a complete full-profile run can become current")
    results = (ROOT / "results").resolve()
    output = output.resolve()
    if not output.is_relative_to(results / "runs"):
        raise ValueError("Published runs must reside under this repository's results/runs")
    pointer = results / "current_run.json"
    if pointer.exists() and json.loads(pointer.read_text()).get("run_id") == output.name:
        print("Current aliases already published for this run", flush=True)
        return
    archive = results / "archive" / output.name
    archive.mkdir(parents=True, exist_ok=False)
    def move(source, destination):
        source, destination = source.resolve(), destination.resolve()
        if not source.is_relative_to(ROOT.resolve()) or not destination.is_relative_to(archive):
            raise ValueError("Archive move escaped the intended repository directories")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    old_summary = (results / "FINAL_SUMMARY.md").read_text(encoding="utf-8") if (results / "FINAL_SUMMARY.md").exists() else ""
    historical = results / "ARCHIVE_HISTORICAL.md"
    intro = "# Historical Stress2Sleep results\n\nThese are superseded analyses, retained for provenance. They are not the current paper results.\n\n"
    existing = historical.read_text(encoding="utf-8") if historical.exists() else intro
    historical.write_text(existing + f"\n## Snapshot before publication of {output.name}\n\nArtifacts: `archive/{output.name}/`.\n\n" + old_summary + "\n", encoding="utf-8")
    names = ["pmdata", "lifesnaps", "synthetic", "mmash", "figures", "revision", "pmdata_sensitivity_window_10",
             "pmdata_before_night_filter", "figures_before_night_filter", "posthoc_refit_bootstrap", "refit_bootstrap",
             "FINAL_SUMMARY.md", "FINAL_SUMMARY_before_night_filter.md", "last_train_report.json", "current_run.json"]
    names += [p.name for p in results.glob("run_log*.txt")]
    for name in names:
        if (results / name).exists():
            move(results / name, archive / name)
    for name in ["pmdata", "lifesnaps", "synthetic", "mmash", "figures", "revision", "pmdata_sensitivity_window_10"]:
        if (output / name).exists():
            shutil.copytree(output / name, results / name)
    if (output / "last_train_report.json").exists():
        shutil.copy2(output / "last_train_report.json", results / "last_train_report.json")
        model = ROOT / "models/current_model.joblib"
        if model.exists():
            move(model, archive / "models/current_model.joblib")
        model.parent.mkdir(exist_ok=True)
        shutil.copy2(output / "models/current_model.joblib", model)
    text = (output / "FINAL_SUMMARY.md").read_text(encoding="utf-8")
    text = re.sub(r"\]\((?!https?://|#|/)([^)]+)\)", lambda m: f"](runs/{output.name}/{m.group(1)})", text)
    text += "\nHistorical analyses: [ARCHIVE_HISTORICAL.md](ARCHIVE_HISTORICAL.md).\n"
    (results / "FINAL_SUMMARY.md").write_text(text, encoding="utf-8")
    write_json(pointer, {"run_id": output.name, "manifest": f"runs/{output.name}/run_manifest.json",
                         "manifest_sha256": sha256(output / "run_manifest.json"), "published_at": utc_now()})
    print(f"PUBLISHED {output.name}; previous artifacts preserved at {archive}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", nargs="+", choices=["pmdata", "lifesnaps", "synthetic", "mmash"], default=["pmdata", "lifesnaps", "synthetic", "mmash"])
    ap.add_argument("--profile", choices=["full", "smoke"], default="full")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--stage-workers", type=int, default=2)
    ap.add_argument("--n-perm", type=int, default=199)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pm-sims", type=int, default=20)
    ap.add_argument("--life-sims", type=int, default=40)
    ap.add_argument("--life-bound", type=float, default=None, help="Default: current-run simulation-derived detectability bound")
    ap.add_argument("--stages", nargs="+", help="Run selected stages and their dependencies; result is marked partial")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--publish-current", action="store_true", help="After a successful full run, archive previous results and publish current aliases")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--settings", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        execute_worker(args.worker, args.output.resolve(), json.loads(args.settings.read_text()))
        return
    if args.resume:
        output = args.resume.resolve()
        manifest = json.loads((output / "run_manifest.json").read_text())
        settings = json.loads((output / "settings.json").read_text())
        if package_versions() != manifest["packages"]:
            raise ValueError("Package versions differ from the recorded run; create a fresh environment/run")
        current = dataset_inventory(manifest["dataset_paths"])
        if current != manifest["datasets"]:
            raise ValueError("Dataset hashes changed; start a fresh run")
        for relative, expected in manifest["source_hashes"].items():
            if sha256(output / "source" / relative) != expected:
                raise ValueError(f"Source snapshot changed: {relative}")
    else:
        git, patch = git_info()
        paths = {name: str(Path(os.environ.get(env, str(ROOT / "data/raw" / name))).resolve())
                 for name, env in [("pmdata", "S2S_PMDATA_DIR"), ("lifesnaps", "S2S_LIFESNAPS_DIR"), ("mmash", "S2S_MMASH_DIR")]}
        datasets = dataset_inventory(paths)
        for name in args.sources:
            if name in {"pmdata", "lifesnaps"} and not datasets[name]["available"]:
                raise ValueError(f"Required dataset missing: {name} ({paths[name]})")
        settings = {key: getattr(args, key) for key in ["sources", "profile", "jobs", "stage_workers", "n_perm", "n_boot", "pm_sims", "life_sims", "life_bound"]}
        if args.profile == "smoke":
            settings.update(n_perm=3, n_boot=10, pm_sims=2, life_sims=2)
            if settings["life_bound"] is None:
                settings["life_bound"] = 1.0  # smoke placeholder; three permutations cannot detect at alpha .05
        if min(settings[k] for k in ["jobs", "stage_workers", "n_perm", "n_boot", "pm_sims", "life_sims"]) < 1:
            raise ValueError("Jobs and simulation/permutation/bootstrap counts must be positive")
        if settings["profile"] == "full" and settings["n_perm"] < 199:
            raise ValueError("Full runs require at least 199 permutations; use --profile smoke for testing")
        stages = plan(settings["sources"], datasets)
        if args.dry_run:
            print(json.dumps({"settings": settings, "datasets": datasets, "stages": stages}, indent=2))
            return
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + git["commit"][:8]
        output = (args.output or ROOT / "results/runs" / version).resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "logs").mkdir()
        (output / "source").mkdir()
        hashes = snapshot_source(output / "source")
        (output / "source.patch").write_bytes(patch)
        environment = {"MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "LOKY_MAX_CPU_COUNT": str(settings["jobs"]), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
                       "S2S_RESULTS_DIR": str(output), "S2S_MODELS_DIR": str(output / "models"), "S2S_PROCESSED_DIR": str(output / "processed"),
                       "S2S_PMDATA_DIR": paths["pmdata"], "S2S_LIFESNAPS_DIR": paths["lifesnaps"], "S2S_MMASH_DIR": paths["mmash"],
                       "S2S_N_PERM": str(settings["n_perm"]), "S2S_REFIT_N_JOBS": str(settings["jobs"]),
                       "S2S_PERM_N_JOBS": str(settings["jobs"]),
                       "S2S_CV_N_JOBS": str(settings["jobs"]),
                       "S2S_NIGHT_END_HOUR": "6", "S2S_NIGHT_START_HOUR": "18", "S2S_PMDATA_NIGHT_FILTER": "true",
                       "S2S_RANDOM_STATE": "42", "S2S_SE_GOOD_THRESHOLD": "85", "S2S_CONFORMAL_ALPHA": "0.10",
                       "S2S_SIGNIFICANCE_ALPHA": "0.05", "S2S_PMDATA_TIMEZONE": "Europe/Oslo", "S2S_PMDATA_STRESS_HIGHER_IS_RELAXED": "true"}
        environment.update(S2S_MIN_TIME_IN_BED_MIN="180", S2S_HIGH_STRESS_LEVEL="4", S2S_BASELINE_HALFLIFE_DAYS="7", S2S_SHRINK_K="7")
        manifest = {"schema_version": 1, "run_id": output.name, "created_at": utc_now(), "status": "pending", "git": git,
                    "python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": package_versions(),
                    "source_hashes": hashes, "dataset_paths": paths, "datasets": datasets, "settings": settings,
                    "seeds": {"model": 42, "synthetic": [42, 43, 44], "bootstrap": 20240601, "permutation": 0,
                              "pm_power_sim": "1000 + simulation_index", "life_power_sim": "20240601 + 1000 + simulation_index",
                              "power_permutation": "simulation_index", "E8_shuffle": "20240601 + participant_index", "augmentation": "100 + dataset_seed"},
                    "execution_environment": environment,
                    "omissions": {name: ("raw data unavailable" if name in datasets and not datasets[name]["available"] else "not requested")
                                  for name in ["pmdata", "lifesnaps", "synthetic", "mmash"] if name not in settings["sources"] or (name == "mmash" and not datasets[name]["available"])},
                    "stages": {name: {**stage, "status": "pending"} for name, stage in stages.items()}}
        write_json(output / "settings.json", settings)
        write_json(output / "run_manifest.json", manifest)
    print(f"RUN DIRECTORY {output}", flush=True)
    with run_lock(output):
        run(output, manifest, settings, args.stages)
        if args.publish_current:
            publish_current(output, manifest)


if __name__ == "__main__":
    main()

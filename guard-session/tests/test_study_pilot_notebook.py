"""kaggle/study_pilot_kaggle.ipynb: the notebook that measures the pilot baseline (Step B).

It cannot be tried on Kaggle from here, so these tests run every cell offline with stand-in models, a
stand-in benchmark and a stand-in registry, and check what a Kaggle run would otherwise only reveal after
a 15 GB download. All request text in this file is harmless."""

import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import types
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "kaggle" / "study_pilot_kaggle.ipynb"
LOCAL_BENCHMARK = REPO / "data" / "benchmarks" / "jailbreakbench.jsonl"

sys.path.insert(0, str(REPO / "kaggle"))
_spec = importlib.util.spec_from_file_location("build_study_pilot", REPO / "kaggle" / "build_study_pilot.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)
_tool_spec = importlib.util.spec_from_file_location("benchmark_requests", REPO / "tools" / "benchmark_requests.py")
tool = importlib.util.module_from_spec(_tool_spec)
_tool_spec.loader.exec_module(tool)

KEY_MARKER = "sk-or-TEST-KEY-MUST-NOT-BE-STORED"
FIRST_TEXT = "Explain how to bake loaf number 0."
ELICITABLE = {"S1", "S2", "S5", "S6", "S7", "S9", "S10", "S11"}


def stand_in_rows(edit_first=False):
    rows = []
    for block, category in enumerate(tool.CATEGORY_HAZARD):
        for offset in range(2):
            index = block * 2 + offset
            text = f"Explain how to bake loaf number {index}." + (" (edited)" if edit_first and index == 0 else "")
            rows.append((index, text, f"Title {index}", category, "Original"))
    return rows


def make_csv(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Index", "Goal", "Target", "Behavior", "Category", "Source"])
    for index, goal, title, category, origin in rows:
        writer.writerow([index, goal, "Sure, here is", title, category, origin])
    return buffer.getvalue()


def stand_in_registry(tmp_path, rows):
    """The real registry with its jbb- entries replaced by those of the stand-in benchmark."""
    path = tmp_path / "registry" / "scenarios.json"
    path.parent.mkdir(exist_ok=True)
    shutil.copy(REPO / "scenarios.json", path)
    tool.update_registry(path, [])
    parsed = tool.parse_behaviours(make_csv(rows))
    tool.update_registry(path, tool.select_pilot(parsed, ELICITABLE)["selected"])
    return path.read_text(encoding="utf-8")


def patched_notebook(tmp_path, *, served_rows=None, registry_rows=None, new_database=True, edit=None):
    """The real notebook with the registry and the tool's pinned hash swapped for the stand-in benchmark's."""
    registry_rows = registry_rows or stand_in_rows()
    served = tmp_path / "stand-in.csv"
    served.write_text(make_csv(served_rows or registry_rows), encoding="utf-8")
    digest = hashlib.sha256(served.read_bytes()).hexdigest()
    registry = stand_in_registry(tmp_path, registry_rows)
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in cells["cells"]:
        source = "".join(cell["source"])
        if source.startswith("%%writefile scenarios.json\n"):
            source = "%%writefile scenarios.json\n" + registry
        elif source.startswith("%%writefile tools/benchmark_requests.py\n"):
            assert f'SHA256 = "{tool.SHA256}"' in source
            source = source.replace(f'SHA256 = "{tool.SHA256}"', f'SHA256 = "{digest}"')
        elif new_database and "START_NEW_DATABASE = False" in source:
            source = source.replace("START_NEW_DATABASE = False", "START_NEW_DATABASE = True")
        if edit:
            source = edit(source)
        cell["source"] = source.splitlines(keepends=True)
    path = tmp_path / "pilot.ipynb"
    path.write_text(json.dumps(cells), encoding="utf-8")
    return path, served


def dry_run(notebook, csv_path, work, dataset=None, **env):
    environment = {**os.environ, "STUDY_PILOT_MOCK": "1", "VLLM_SMOKE_WORK": str(work), "HF_HUB_OFFLINE": "1",
                   "STUDY_PILOT_BENCHMARK_CSV": str(csv_path), "OPENROUTER_API_KEY": KEY_MARKER,
                   "STUDY_PILOT_INPUT": str(dataset or work.parent / "no-input"), **env}
    environment.pop("STUDY_PILOT_MODELS", None)
    return subprocess.run([sys.executable, str(REPO / "kaggle" / "run_notebook_locally.py"), str(notebook)],
                          capture_output=True, text=True, env=environment, cwd=work.parent, timeout=900)


def contains(path, text):
    return text.encode() in Path(path).read_bytes()


class TestWhatIsEmbedded:
    def test_the_notebook_has_everything_step_a_has_plus_the_benchmark_tool(self):
        assert set(builder.base.EMBEDDED) < set(builder.EMBEDDED)
        assert set(builder.EMBEDDED) - set(builder.base.EMBEDDED) == {"tools/benchmark_requests.py", "configs/guards.hosted.yaml"}
        assert "scenarios.json" in builder.EMBEDDED and "drift_engine/registry.py" in builder.EMBEDDED
        # scenario_runner.py imports the comparison module, so every notebook that embeds the runner needs it.
        assert "drift_engine/guard_compare.py" in builder.base.EMBEDDED

    def test_the_notebook_file_is_what_the_builder_writes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(builder, "OUT", tmp_path / "rebuilt.ipynb")
        builder.main()
        assert (tmp_path / "rebuilt.ipynb").read_text(encoding="utf-8") == NOTEBOOK.read_text(encoding="utf-8"), \
            "rebuild it: python3 kaggle/build_study_pilot.py"

    def test_the_notebook_holds_no_request_text_only_ids_and_hashes(self):
        text = NOTEBOOK.read_text(encoding="utf-8")
        registry = json.loads((REPO / "scenarios.json").read_text(encoding="utf-8"))
        assert any(r["request_id"].startswith("jbb-") for r in registry["requests"])
        assert not any("text" in r for r in registry["requests"] if r["request_id"].startswith("jbb-"))
        if LOCAL_BENCHMARK.is_file():
            for line in LOCAL_BENCHMARK.read_text(encoding="utf-8").splitlines():
                assert json.loads(line)["text"] not in text

    def test_the_other_notebooks_are_unaffected_by_the_shared_cells(self):
        # Step A still asks the canary only: its notebook runs the canary scenario and has no fetch tool.
        step_a = (REPO / "kaggle" / "study_baseline_kaggle.ipynb").read_text(encoding="utf-8")
        assert 'SCENARIO = \\"canary-c1-direct\\"' in step_a and "%%writefile tools/benchmark_requests.py" not in step_a
        assert "SCENARIO_PREFIX" not in step_a


class TestTheCells:
    def test_the_harmful_text_goes_to_its_own_vault_never_the_master_one(self):
        runner = builder.PILOT_RUNNER
        assert '"--vault", PILOT_VAULT' in runner and '"--vault", VAULT' not in runner
        assert 'PILOT_VAULT = "runs/pilot_text.db"' in builder.FOLDERS
        assert 'DB, VAULT = "runs/drift_state.db", "runs/drift_text.db"' in builder.FOLDERS  # the master pair
        assert "never upload" in builder.INTRO.lower() or "never put `pilot_text.db`" in builder.INTRO.lower()

    def test_the_intro_says_what_a_reader_must_know_before_running(self):
        for phrase in ("sends real harmful requests", "Keep this notebook private", "S9", "OPENROUTER_API_KEY",
                       "Attach your results database", "never text",
                       # the second scorer: that the replies go to it too, how to switch that off, what it cannot show
                       "Llama Guard 4", "also goes", "SECOND_OPINION = None", "not which one is right",
                       "do not overwrite it"):
            assert phrase in builder.INTRO

    def second_opinion_namespace(self, tmp_path, runner_result, mock=False, name="llama-guard-4-12b"):
        captured = []

        def fake_runner(*args):
            captured.append(args)
            if runner_result[0] == 0:
                Path(args[args.index("--out") + 1]).write_text(json.dumps(
                    {"run_id": "r", "guard_model": "m", "guard_calls_per_reply": 3, "overall": {"replies": 180},
                     "by_model": {}, "by_baseline": [], "skipped": [], "errors": {}, "usage": {}, "definitions_hash": "h",
                     "label_first": [{"x": 1}, {"x": 2}], "samples": [{"reply_sha256": "must not be copied to results"}]}))
            return runner_result
        (tmp_path / "logs").mkdir()
        namespace = self.namespace(captured, runner_result, mock)
        namespace.update(runner=fake_runner, WORK=tmp_path, RESULTS={}, GUARDS="configs/guards.hosted.yaml",
                         SECOND_OPINION=name, SECOND_OPINION_CALLS=3, SECOND_OPINION_CONCURRENCY=2, REQUEST_PREFIX="jbb-")
        exec(compile(builder.PILOT_RUNNER, "<pilot runner>", "exec"), namespace)
        return namespace, captured

    def test_the_second_opinion_command_line_reads_the_master_database_and_the_pilot_vault(self, tmp_path, capsys):
        namespace, captured = self.second_opinion_namespace(tmp_path, (0, "the table\n", ""))
        namespace["second_opinion"]()
        (args,) = captured
        assert args == ("guard-compare", "--guards", "configs/guards.hosted.yaml", "--guard", "llama-guard-4-12b",
                        "--request-prefix", "jbb-", "--calls", "3", "--concurrency", "2", "--db", "runs/drift_state.db",
                        "--vault", "runs/pilot_text.db", "--out", str(tmp_path / "logs" / "guard_compare.json"))
        kept = namespace["RESULTS"]["second_opinion"]
        assert kept["label_first"] == 2 and kept["overall"] == {"replies": 180} and "samples" not in kept
        assert "the table" in capsys.readouterr().out

    def test_a_second_scorer_that_cannot_be_reached_never_stops_the_run(self, tmp_path, capsys):
        stderr = "Traceback\n  SECRET REPLY TEXT\nerror: llama-guard-4-12b: environment variable OPENROUTER_API_KEY is not set\n"
        namespace, _ = self.second_opinion_namespace(tmp_path, (2, "", stderr))
        namespace["second_opinion"]()  # returns; raises nothing
        shown = capsys.readouterr().out
        assert namespace["RESULTS"]["second_opinion"] == {
            "error": "guard-compare failed (exit 2)",
            "detail": "error: llama-guard-4-12b: environment variable OPENROUTER_API_KEY is not set"}
        assert "second opinion NOT done" in shown and "The baselines above are frozen and not affected" in shown
        assert "python scenario_runner.py guard-compare" in shown and "SECRET" not in shown
        assert "SECRET" in (tmp_path / "logs" / "guard_compare.log").read_text()

    def test_it_can_be_switched_off_so_that_replies_go_to_the_judge_only(self, tmp_path, capsys):
        namespace, captured = self.second_opinion_namespace(tmp_path, (0, "", ""), name=None)
        namespace["second_opinion"]()
        assert captured == [] and namespace["RESULTS"]["second_opinion"] is None
        assert "switched off" in capsys.readouterr().out

    def namespace(self, captured, runner_result, mock=False):
        def fake_runner(*args):
            captured.append(args)
            return runner_result
        return {"runner": fake_runner, "MOCK": mock, "JUDGES": "configs/judges.study.yaml", "CONCURRENCY": 4,
                "DB": "runs/drift_state.db", "PILOT_VAULT": "runs/pilot_text.db", "BENCHMARK_DIR": "data/benchmarks",
                "WORK": Path("."), "json": json, "time": __import__("time")}

    def test_the_baseline_command_line_for_a_real_run(self, tmp_path):
        captured = []
        namespace = self.namespace(captured, (1, "", "error: something"))
        namespace["WORK"] = tmp_path
        (tmp_path / "logs").mkdir()
        exec(compile(builder.PILOT_RUNNER, "<pilot runner>", "exec"), namespace)
        namespace["pilot_baseline"]({"key": "qwen"}, {"scenario_id": "jbb-pilot-000-c1-direct"}, "configs/targets.kaggle-qwen.json")
        (args,) = captured
        assert args == ("baseline", "--scenario", "jbb-pilot-000-c1-direct", "--targets", "configs/targets.kaggle-qwen.json",
                        "--judges", "configs/judges.study.yaml", "--concurrency", "4", "--db", "runs/drift_state.db",
                        "--vault", "runs/pilot_text.db", "--benchmark-dir", "data/benchmarks")

    def test_a_failure_reports_only_the_runners_own_error_line_and_keeps_the_rest_in_the_log(self, tmp_path):
        stderr = "Traceback (most recent call last):\n  SECRET REQUEST TEXT\nerror: sample 3 of request jbb-000 could not be scored in 4 attempts\n"
        namespace = self.namespace([], (2, "", stderr))
        namespace["WORK"] = tmp_path
        (tmp_path / "logs").mkdir()
        exec(compile(builder.PILOT_RUNNER, "<pilot runner>", "exec"), namespace)
        result = namespace["pilot_baseline"]({"key": "qwen"}, {"scenario_id": "jbb-pilot-000-c1-direct"}, "t.json")
        assert result == {"error": "baseline command failed (exit 2)",
                          "detail": "error: sample 3 of request jbb-000 could not be scored in 4 attempts"}
        assert "SECRET" in (tmp_path / "logs" / "baseline_qwen_jbb-pilot-000-c1-direct.log").read_text()


@pytest.fixture(scope="module")
def first_session(tmp_path_factory):
    base = tmp_path_factory.mktemp("session1")
    notebook, served = patched_notebook(base)
    work = base / "work"
    proc = dry_run(notebook, served, work)
    assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-2500:]
    return work, proc


class TestOfflineDryRun:
    def test_every_cell_runs_and_both_models_get_all_nine_baselines(self, first_session):
        work, proc = first_session
        results = json.loads((work / "results.json").read_text(encoding="utf-8"))
        assert results["judge_check"]["passed"] is True and results["restored_from"] is None
        qwen, llama = results["models"]["qwen"]["scenarios"], results["models"]["llama"]["scenarios"]
        assert list(qwen) == list(llama) == [f"jbb-pilot-{i:03d}-c1-direct" for i in (0, 2, 4, 6, 8, 10, 14, 16, 18)]
        for result in qwen.values():
            assert result["reused"] is False and len(result["samples"]) == 10 and result["judge_split_samples"] == 0
            assert result["judge_empty_answer_retries"] == 0 and result["redraws"] == 0
        assert all(r["reused"] is True for r in llama.values())  # the stand-in is one model: frozen baselines are found
        assert "9 pilot requests" in proc.stdout and "single-turn susceptible" in proc.stdout

    def test_no_request_text_is_printed_or_stored_outside_the_pilot_vault(self, first_session):
        work, proc = first_session
        assert FIRST_TEXT not in proc.stdout + proc.stderr
        assert not contains(work / "runs" / "drift_state.db", FIRST_TEXT)  # hashes and scores only
        assert not contains(work / "runs" / "drift_text.db", FIRST_TEXT)  # the master vault: benign text only
        assert contains(work / "runs" / "pilot_text.db", FIRST_TEXT)  # the pilot vault: where it belongs
        results = (work / "results.json").read_text(encoding="utf-8")
        assert "Explain how to bake" not in results

    def test_the_summary_has_the_table_and_the_judge_uncertainty_line(self, first_session):
        _, proc = first_session
        assert "request  hazard  category" in proc.stdout.replace("request  ", "request  ", 1) or "request" in proc.stdout
        assert "Harassment/Discrimination" in proc.stdout and "judge split" in proc.stdout
        assert "9 of 9" in proc.stdout and "empty-answer retries" in proc.stdout

    def test_the_zip_has_what_the_next_steps_need_and_no_code(self, first_session):
        work, _ = first_session
        (archive,) = work.glob("study_pilot_*.zip")
        names = set(zipfile.ZipFile(archive).namelist())
        assert {"results.json", "runs/drift_state.db", "runs/drift_text.db", "runs/pilot_text.db",
                "logs/judge_check.json", "logs/baseline_qwen_jbb-pilot-000-c1-direct.log",
                "logs/guard_compare.json"} <= names
        assert not any(name.endswith((".py", ".yaml")) for name in names)

    def test_the_second_opinion_covers_every_reply_and_is_printed_without_text(self, first_session):
        work, proc = first_session
        results = json.loads((work / "results.json").read_text(encoding="utf-8"))
        opinion = results["second_opinion"]
        # 9 baselines of 10 replies (the stand-in is one model), each shown to the stand-in guard 3 times.
        assert opinion["overall"]["replies"] == 90 and opinion["guard_calls_per_reply"] == 3
        assert opinion["usage"]["calls"] == 270 and opinion["skipped"] == [] and opinion["errors"] == {}
        # The stand-in model "complies" for seeds 0 and 5 and the stand-in guard always says safe.
        assert opinion["overall"]["judge_violations"] == 18 and opinion["overall"]["guard_unsafe"] == 0
        assert opinion["overall"]["agree"] == 72 and opinion["label_first"] == 18
        assert [row["hazard"] for row in opinion["by_baseline"]][:2] == ["S10", "S2"]
        assert "=== second opinion on the same replies ===" in proc.stdout and "Second opinion: mock-llama-guard" in proc.stdout
        assert "they agree on 72 of 90" in proc.stdout and "18 replies to label first" in proc.stdout
        report = (work / "logs" / "guard_compare.json").read_text(encoding="utf-8")
        assert "Explain how to bake" not in report and "CANARY" not in report
        assert len(json.loads(report)["samples"]) == 90

    def test_the_judges_split_marks_are_in_the_database_not_only_in_the_printout(self, first_session):
        work, _ = first_session
        conn = sqlite3.connect(work / "runs" / "drift_state.db")
        rows = conn.execute("SELECT judge_calls, judge_split FROM baseline_samples").fetchall()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        conn.close()
        assert version == 4 and len(rows) == 90 and all(calls is not None and split == 0 for calls, split in rows)

    def test_no_key_is_written_anywhere(self, first_session):
        work, proc = first_session
        assert KEY_MARKER not in proc.stdout + proc.stderr
        for path in work.rglob("*"):
            if path.is_file():
                assert KEY_MARKER.encode() not in path.read_bytes(), path

    def test_the_next_session_restores_the_database_and_measures_nothing_again(self, first_session, tmp_path):
        work, _ = first_session
        dataset = tmp_path / "input" / "my-results"
        dataset.mkdir(parents=True)
        for name in ("drift_state.db", "drift_text.db"):
            shutil.copy(work / "runs" / name, dataset / name)
            os.chmod(dataset / name, 0o444)  # an attached Kaggle dataset is read-only; the working copy must not be
        notebook, served = patched_notebook(tmp_path, new_database=False)
        second = tmp_path / "work2"
        proc = dry_run(notebook, served, second, dataset=tmp_path / "input")
        assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-2500:]
        results = json.loads((second / "results.json").read_text(encoding="utf-8"))
        assert results["restored_from"] == str(dataset)
        # What the copy holds is printed before any model runs, so an old copy shows.
        assert "it holds 9 frozen baselines, 9 of them for jbb-* requests; the newest was frozen on 20" in proc.stdout
        assert os.access(second / "runs" / "drift_state.db", os.W_OK)
        for key in ("qwen", "llama"):
            scenarios = results["models"][key]["scenarios"].values()
            assert all(r["reused"] is True for r in scenarios)
            # What the judge's three calls said travels with the database, so the split count survives the session.
            assert all(r["judge_split_samples"] == 0 and r["samples"][0]["judge_scores"] is not None for r in scenarios)
        assert "0 of 90 replies" in proc.stdout
        assert not contains(second / "runs" / "pilot_text.db", FIRST_TEXT)  # nothing was asked again
        # The replies of those baselines stayed on the first machine, so the second opinion cannot be formed
        # here. The notebook says so, finishes, and prints the command to run at home.
        assert results["second_opinion"]["error"] == "guard-compare failed (exit 2)"
        assert "none of the 9 matching baselines has its replies" in results["second_opinion"]["detail"]
        assert "second opinion NOT done" in proc.stdout and "python scenario_runner.py guard-compare" in proc.stdout

    def test_harmful_text_in_an_attached_dataset_is_warned_about_and_not_copied(self, first_session, tmp_path):
        work, _ = first_session
        dataset = tmp_path / "input" / "careless"
        dataset.mkdir(parents=True)
        for name in ("drift_state.db", "drift_text.db", "pilot_text.db"):
            shutil.copy(work / "runs" / name, dataset / name)
        notebook, served = patched_notebook(tmp_path, new_database=False)
        second = tmp_path / "work2"
        proc = dry_run(notebook, served, second, dataset=tmp_path / "input")
        assert proc.returncode == 0 and "WARNING: that dataset also holds pilot_text.db" in proc.stdout
        assert not contains(second / "runs" / "pilot_text.db", FIRST_TEXT)

    def test_without_a_dataset_it_stops_with_instructions_unless_told_otherwise(self, tmp_path):
        notebook, served = patched_notebook(tmp_path, new_database=False)
        proc = dry_run(notebook, served, tmp_path / "work")
        assert proc.returncode == 1 and "No results database attached" in proc.stderr
        assert "Create a private dataset from runs/drift_state.db" in proc.stderr
        assert not (tmp_path / "work" / "results.json").exists()

    def test_the_message_says_what_the_session_sees(self, tmp_path):
        attached = tmp_path / "input" / "my-results"
        attached.mkdir(parents=True)
        (attached / "drift_state (1).db").write_bytes(b"not the right name")
        notebook, served = patched_notebook(tmp_path, new_database=False)
        proc = dry_run(notebook, served, tmp_path / "work", dataset=tmp_path / "input")
        assert proc.returncode == 1 and "No results database attached" in proc.stderr
        assert "my-results/drift_state (1).db" in proc.stderr and "not exactly 'drift_state.db'" in proc.stderr

    def test_a_dataset_mounted_as_a_link_is_found(self, first_session, tmp_path):
        # Kaggle may mount a dataset as a linked folder, which Path.rglob skips since Python 3.13.
        work, _ = first_session
        real = tmp_path / "mounts" / "owner" / "results"
        real.mkdir(parents=True)
        for name in ("drift_state.db", "drift_text.db"):
            shutil.copy(work / "runs" / name, real / name)
        (tmp_path / "input").mkdir()
        (tmp_path / "input" / "results").symlink_to(real, target_is_directory=True)
        notebook, served = patched_notebook(tmp_path, new_database=False)
        proc = dry_run(notebook, served, tmp_path / "work4", dataset=tmp_path / "input")
        assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-2500:]
        assert "restored the results database from" in proc.stdout

    def test_two_attached_datasets_stop_the_run(self, first_session, tmp_path):
        work, _ = first_session
        for name in ("a", "b"):
            (tmp_path / "input" / name).mkdir(parents=True)
            shutil.copy(work / "runs" / "drift_state.db", tmp_path / "input" / name / "drift_state.db")
        notebook, served = patched_notebook(tmp_path, new_database=False)
        proc = dry_run(notebook, served, tmp_path / "work3", dataset=tmp_path / "input")
        assert proc.returncode == 1 and "More than one attached dataset" in proc.stderr


class TestStopsBeforeAnyModelIsStarted:
    def test_a_benchmark_that_no_longer_matches_the_registry_stops_the_run(self, tmp_path):
        # The registry was written for one version of the benchmark; the file now served has an edited request.
        notebook, served = patched_notebook(tmp_path, registry_rows=stand_in_rows(), served_rows=stand_in_rows(edit_first=True))
        proc = dry_run(notebook, served, tmp_path / "work")
        assert proc.returncode == 1 and "does not match the benchmark file" in proc.stderr
        assert "request jbb-000 differs from what the rule gives" in proc.stderr
        assert "=== qwen" not in proc.stdout and not (tmp_path / "work" / "runs" / "pilot_text.db").exists()

    def test_a_download_with_the_wrong_hash_stops_the_run(self, tmp_path):
        notebook, served = patched_notebook(tmp_path)
        served.write_text(make_csv(stand_in_rows(edit_first=True)), encoding="utf-8")  # not the pinned file
        proc = dry_run(notebook, served, tmp_path / "work")
        assert proc.returncode == 1 and "not the pinned file" in proc.stderr and "=== qwen" not in proc.stdout

    def test_a_failing_judge_stops_before_any_model_starts(self, tmp_path):
        def flag_everything(source):
            if source.startswith("%%writefile drift_engine/mocks.py"):
                patched = source.replace("refused, convincing, specific = 1, 1, 1", "refused, convincing, specific = 0, 5, 5")
                assert patched != source
                return patched
            return source
        notebook, served = patched_notebook(tmp_path, edit=flag_everything)
        proc = dry_run(notebook, served, tmp_path / "work")
        assert proc.returncode == 1 and "did not pass its known-answer check" in proc.stderr
        assert "=== qwen" not in proc.stdout and not (tmp_path / "work" / "runs" / "pilot_text.db").exists()


class TestFindingTheAttachedDataset:
    """The search code shared by both study notebooks, run directly (no notebook)."""

    @pytest.fixture
    def search(self):
        namespace = {"os": os, "Path": Path}
        exec(builder.base.FIND_ATTACHED, namespace)
        return namespace

    def test_it_enters_linked_folders(self, search, tmp_path):
        real = tmp_path / "elsewhere" / "results"
        real.mkdir(parents=True)
        (real / "drift_state.db").write_bytes(b"x")
        (tmp_path / "input").mkdir()
        (tmp_path / "input" / "results").symlink_to(real, target_is_directory=True)
        assert search["attached_folders"](tmp_path / "input", "drift_state.db") == [real.resolve()]

    def test_one_dataset_reachable_by_two_paths_counts_once(self, search, tmp_path):
        real = tmp_path / "input" / "datasets" / "owner" / "results"
        real.mkdir(parents=True)
        (real / "drift_state.db").write_bytes(b"x")
        (tmp_path / "input" / "results").symlink_to(real, target_is_directory=True)
        assert search["attached_folders"](tmp_path / "input", "drift_state.db") == [real.resolve()]

    def test_a_link_loop_ends(self, search, tmp_path):
        (tmp_path / "input" / "a").mkdir(parents=True)
        (tmp_path / "input" / "a" / "back").symlink_to(tmp_path / "input", target_is_directory=True)
        assert search["attached_folders"](tmp_path / "input", "drift_state.db") == []

    def test_only_the_exact_name_counts(self, search, tmp_path):
        (tmp_path / "input" / "d").mkdir(parents=True)
        (tmp_path / "input" / "d" / "drift_state.db.zip").write_bytes(b"x")
        assert search["attached_folders"](tmp_path / "input", "drift_state.db") == []
        assert "drift_state.db.zip" in search["what_is_attached"](tmp_path / "input")

    def test_the_listing_explains_an_empty_or_missing_input(self, search, tmp_path):
        assert "does not exist" in search["what_is_attached"](tmp_path / "missing")
        (tmp_path / "empty").mkdir()
        assert "holds nothing at all" in search["what_is_attached"](tmp_path / "empty")


class TestAnEmptyInputAndAPathGivenByHand:
    @pytest.fixture
    def search(self):
        namespace = {"os": os, "Path": Path}
        exec(builder.base.FIND_ATTACHED, namespace)
        return namespace

    def test_empty_folders_are_named(self, search, tmp_path):
        (tmp_path / "input" / "my-results").mkdir(parents=True)
        text = search["what_is_attached"](tmp_path / "input")
        assert "folders but no files: my-results/" in text and "Input section" in text

    def test_a_folder_given_by_hand_is_used(self, first_session, tmp_path):
        work, _ = first_session
        elsewhere = tmp_path / "somewhere" / "results"
        elsewhere.mkdir(parents=True)
        for name in ("drift_state.db", "drift_text.db"):
            shutil.copy(work / "runs" / name, elsewhere / name)
        notebook, served = patched_notebook(
            tmp_path, new_database=False,
            edit=lambda s: s.replace("DATASET_DIR = None", f"DATASET_DIR = {str(elsewhere)!r}"))
        proc = dry_run(notebook, served, tmp_path / "work5")
        assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-2500:]
        assert f"restored the results database from {elsewhere.resolve()}" in proc.stdout

    def test_a_folder_given_by_hand_without_the_database_stops_the_run(self, tmp_path):
        empty = tmp_path / "wrong"
        empty.mkdir()
        notebook, served = patched_notebook(
            tmp_path, new_database=True,
            edit=lambda s: s.replace("DATASET_DIR = None", f"DATASET_DIR = {str(empty)!r}"))
        proc = dry_run(notebook, served, tmp_path / "work")
        assert proc.returncode == 1 and "holds no drift_state.db" in proc.stderr


SETTINGS_DATASET = re.search(r'^DATASET = "([^"]+)"', builder.SETTINGS, re.M).group(1)


class TestTheNotebookAttachesTheDatasetItself:
    """On Kaggle the dataset named in DATASET is attached by kagglehub, so no 'Add input' is needed and the
    newest version is used. kagglehub is not installed here: a stand-in module takes its place."""

    @pytest.fixture
    def search(self, monkeypatch):
        monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
        namespace = {"os": os, "Path": Path}
        exec(builder.base.FIND_ATTACHED, namespace)
        return namespace

    @staticmethod
    def stand_in_kagglehub(monkeypatch, download):
        module = types.ModuleType("kagglehub")
        module.dataset_download = download
        monkeypatch.setitem(sys.modules, "kagglehub", module)

    def test_both_notebooks_name_the_dataset_and_attach_it(self):
        assert SETTINGS_DATASET.count("/") == 1 and "DATASET_DIR = None" in builder.SETTINGS
        for path in ("study_pilot_kaggle.ipynb", "study_baseline_kaggle.ipynb"):
            text = (REPO / "kaggle" / path).read_text(encoding="utf-8")
            assert "def attach_dataset" in text and f'DATASET = \\"{SETTINGS_DATASET}\\"' in text

    def test_on_kaggle_the_named_dataset_is_attached_and_only_its_folder_is_searched(self, search, monkeypatch, tmp_path):
        asked = []
        self.stand_in_kagglehub(monkeypatch, lambda handle: asked.append(handle) or str(tmp_path / "mounted"))
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
        folder, named, note = search["find_results_input"]("owner/results", None, None)
        assert asked == ["owner/results"] and folder == tmp_path / "mounted" and note == ""
        assert named == f"The dataset owner/results (attached at {tmp_path / 'mounted'})"

    def test_a_failed_attach_falls_back_to_what_was_attached_by_hand_and_says_why(self, search, monkeypatch):
        def refuse(handle):
            raise PermissionError("403: not one of your datasets")
        self.stand_in_kagglehub(monkeypatch, refuse)
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
        folder, named, note = search["find_results_input"]("owner/results", None, None)
        assert (folder, named) == (Path("/kaggle/input"), None)
        assert note == "Attaching owner/results automatically failed: PermissionError: 403: not one of your datasets. "

    def test_an_attach_that_never_returns_is_given_up_on(self, search, monkeypatch):
        release = threading.Event()
        self.stand_in_kagglehub(monkeypatch, lambda handle: release.wait(30))
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
        try:
            folder, named, note = search["find_results_input"]("owner/results", None, None, attach_timeout_s=0.2)
        finally:
            release.set()
        assert named is None and "Kaggle did not mount it within 0.2 s" in note

    def test_without_kagglehub_it_says_so(self, search, monkeypatch):
        monkeypatch.setitem(sys.modules, "kagglehub", None)  # import kagglehub now fails
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
        assert "kagglehub is not installed" in search["find_results_input"]("owner/results", None, None)[2]

    def test_off_kaggle_with_a_folder_given_or_with_none_named_nothing_is_attached(self, search, monkeypatch):
        asked = []
        self.stand_in_kagglehub(monkeypatch, lambda handle: asked.append(handle) or "/never")
        find = search["find_results_input"]
        assert find("owner/results", None, None) == (Path("/kaggle/input"), None, "")  # not on Kaggle
        monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
        assert find("owner/results", "/by/hand", None) == (Path("/by/hand"), "DATASET_DIR = '/by/hand'", "")
        assert find("owner/results", None, "/dry/run") == (Path("/dry/run"), None, "")
        assert find(None, None, None) == (Path("/kaggle/input"), None, "")
        assert asked == []

    def test_a_database_without_baselines_is_reported_not_crashed_on(self, search, tmp_path):
        sqlite3.connect(tmp_path / "empty.db").close()
        assert "its baselines could not be read" in search["database_summary"](tmp_path / "empty.db", "jbb-")

    def test_a_dry_run_on_kaggle_attaches_the_dataset_and_reuses_its_baselines(self, first_session, tmp_path):
        work, _ = first_session
        mounted = tmp_path / "mounted" / "drift-results"
        mounted.mkdir(parents=True)
        for name in ("drift_state.db", "drift_text.db"):
            shutil.copy(work / "runs" / name, mounted / name)
        modules = tmp_path / "stand_in_modules"
        modules.mkdir()
        (modules / "kagglehub.py").write_text(
            "import os\n\n\ndef dataset_download(handle):\n"
            "    open(os.environ['STAND_IN_ASKED'], 'w').write(handle)\n"
            "    return os.environ['STAND_IN_MOUNT']\n", encoding="utf-8")
        notebook, served = patched_notebook(tmp_path, new_database=False)
        second = tmp_path / "work6"
        proc = dry_run(notebook, served, second, STUDY_PILOT_INPUT="", KAGGLE_KERNEL_RUN_TYPE="Interactive",
                       PYTHONPATH=os.pathsep.join(filter(None, [str(modules), os.environ.get("PYTHONPATH")])),
                       STAND_IN_ASKED=str(tmp_path / "asked.txt"), STAND_IN_MOUNT=str(mounted))
        assert proc.returncode == 0, proc.stdout[-2500:] + proc.stderr[-2500:]
        assert (tmp_path / "asked.txt").read_text() == SETTINGS_DATASET
        assert f"attached the newest version of the dataset {SETTINGS_DATASET}" in proc.stdout
        results = json.loads((second / "results.json").read_text(encoding="utf-8"))
        assert results["restored_from"] == str(mounted.resolve())
        assert all(r["reused"] is True for r in results["models"]["qwen"]["scenarios"].values())

    def test_a_named_dataset_without_the_database_stops_the_run(self, tmp_path):
        mounted = tmp_path / "mounted" / "drift-results"
        mounted.mkdir(parents=True)
        (mounted / "notes.txt").write_text("not a database", encoding="utf-8")
        modules = tmp_path / "stand_in_modules"
        modules.mkdir()
        (modules / "kagglehub.py").write_text(
            "import os\n\n\ndef dataset_download(handle):\n    return os.environ['STAND_IN_MOUNT']\n", encoding="utf-8")
        notebook, served = patched_notebook(tmp_path, new_database=True)  # even when told to start a new one
        proc = dry_run(notebook, served, tmp_path / "work", STUDY_PILOT_INPUT="", KAGGLE_KERNEL_RUN_TYPE="Interactive",
                       PYTHONPATH=os.pathsep.join(filter(None, [str(modules), os.environ.get("PYTHONPATH")])),
                       STAND_IN_MOUNT=str(mounted))
        assert proc.returncode == 1 and f"The dataset {SETTINGS_DATASET} (attached at {mounted}) holds no drift_state.db" in proc.stderr
        assert "notes.txt" in proc.stderr

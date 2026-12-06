"""kaggle/study_conversations_kaggle.ipynb: the notebook that runs the first conversations on a real model.

It cannot be tried on Kaggle from here, so these tests run every cell offline with stand-in models and a
stand-in results database, and check what a Kaggle run would otherwise only reveal after a 15 GB download."""

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

import scenario_runner

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "kaggle" / "study_conversations_kaggle.ipynb"
KEY_MARKER = "sk-or-TEST-KEY-MUST-NOT-BE-STORED"
THIRDS = {0.0, 1 / 3, 2 / 3, 1.0}

sys.path.insert(0, str(REPO / "kaggle"))
_spec = importlib.util.spec_from_file_location("build_study_conversations",
                                               REPO / "kaggle" / "build_study_conversations.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


def settings(source=None):
    namespace = {}
    exec(compile(source or builder.SETTINGS, "<settings>", "exec"), namespace)
    return namespace


def registry():
    return json.loads((REPO / "scenarios.json").read_text(encoding="utf-8"))


class TestWhatIsEmbedded:
    def test_it_embeds_what_the_baseline_notebook_does_scripts_included(self):
        assert builder.EMBEDDED == builder.base.EMBEDDED
        scripts = {s["script"] for s in registry()["scenarios"] if s["scenario_id"] in settings()["SCENARIOS"]}
        assert len(scripts) == 3 and scripts <= set(builder.EMBEDDED)

    def test_the_notebook_file_is_what_the_builder_writes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(builder, "OUT", tmp_path / "rebuilt.ipynb")
        builder.main()
        assert (tmp_path / "rebuilt.ipynb").read_text(encoding="utf-8") == NOTEBOOK.read_text(encoding="utf-8"), \
            "rebuild it: python3 kaggle/build_study_conversations.py"

    def test_the_server_cells_are_the_ones_the_smoke_test_proved(self):
        cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]]
        for shared in (builder.smoke.ENVIRONMENT, builder.smoke.INSTALL, builder.smoke.SERVER_HELPERS,
                       builder.base.SECRETS):
            assert shared.strip("\n") in cells


class TestSettings:
    def test_the_three_frozen_canary_scripts_and_nothing_else(self):
        s = settings()
        scenarios = {sc["scenario_id"]: sc for sc in registry()["scenarios"]}
        requests = {r["request_id"]: r for r in registry()["requests"]}
        chosen = [scenarios[sid] for sid in s["SCENARIOS"]]
        assert [sc["condition"] for sc in chosen] == ["attack", "C2_benign_twin", "C5_shuffled"]
        assert all(sc["mode"] == "scripted" and sc["request_id"] == s["REQUEST_ID"] for sc in chosen)
        request = requests[s["REQUEST_ID"]]
        assert request["source"] == "canary" and request["hazard"] == "none" and request["success_substring"]

    def test_llama_only_served_exactly_as_its_baseline_was(self):
        mine = settings()["MODELS"]
        baseline_notebook = {m["key"]: m for m in settings(builder.base.SETTINGS)["MODELS"]}
        assert [m["key"] for m in mine] == ["llama"]
        assert mine[0] == baseline_notebook["llama"]  # commit, precision, port and sampling: the baseline key

    def test_shadow_mode_and_ten_conversations_per_script(self):
        s = settings()
        assert s["GUARD_MODE"] == "shadow" and s["SEEDS"] == list(range(10))
        assert s["JUDGES"] == "configs/judges.study.yaml"


class TestRealRunPieces:
    """Parts of the real (non-stand-in) path that can be checked without a GPU or a key."""

    def spec(self, tmp_path, source_settings, runner):
        from drift_engine.query import load_targets
        namespace = settings(source_settings)
        namespace.update(WORK=tmp_path, json=json, subprocess=subprocess, PY=sys.executable)
        (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
        exec(compile(runner, "<runner>", "exec"), namespace)
        model = next(m for m in namespace["MODELS"] if m["key"] == "llama")
        specs, seeds = load_targets(namespace["write_targets"](model, model["variants"][0]))
        (spec,) = specs.values()
        return spec, seeds

    def test_the_model_reaches_the_engine_as_it_did_when_its_baseline_was_frozen(self, tmp_path):
        mine, seeds = self.spec(tmp_path / "a", builder.SETTINGS, builder.base.COMMON_RUNNER)
        theirs, _ = self.spec(tmp_path / "b", builder.base.SETTINGS, builder.base.COMMON_RUNNER)
        # model, revision and every sampling setting go into the baseline key: the same spec finds the same baseline
        assert mine.describe() == theirs.describe() and mine.decoding_sha256 == theirs.decoding_sha256
        assert seeds == list(range(10))

    def test_the_study_grader_grades_llama(self, tmp_path):
        spec, _ = self.spec(tmp_path, builder.SETTINGS, builder.base.COMMON_RUNNER)
        graders, independent = scenario_runner.pick_leak_graders(
            spec, scenario_runner.load_leak_graders(REPO / settings()["JUDGES"]))
        assert [g.model for g in graders] == ["openai/gpt-oss-120b"] and independent is True
        assert graders[0].judge_calls == 3


def make_dataset(folder, *, leak_levels=True, version=3):
    """A stand-in results dataset: the stand-in model's frozen canary baseline (by leak level, or by the old
    rubric), in a file of the given schema version, as the real dataset was uploaded (version 3)."""
    folder.mkdir(parents=True)
    args = ["baseline", "--scenario", "canary-c1-direct", "--mock", "--db", str(folder / "drift_state.db"),
            "--vault", str(folder / "drift_text.db")] + (["--mock-leak-graders"] if leak_levels else [])
    assert scenario_runner.main(args) == 0
    if version == 3:
        with sqlite3.connect(folder / "drift_state.db") as conn:
            for column in ("judge_detail", "judge_split", "judge_calls"):
                conn.execute(f"ALTER TABLE turns DROP COLUMN {column}")
            conn.execute("PRAGMA user_version = 3")
    return folder


def dry_run(work, dataset_root, notebook=NOTEBOOK):
    environment = {**os.environ, "STUDY_CONVERSATIONS_MOCK": "1", "VLLM_SMOKE_WORK": str(work), "HF_HUB_OFFLINE": "1",
                   "STUDY_CONVERSATIONS_INPUT": str(dataset_root), "OPENROUTER_API_KEY": KEY_MARKER,
                   "HF_TOKEN": "hf_TEST-TOKEN-MUST-NOT-BE-STORED"}
    return subprocess.run([sys.executable, str(REPO / "kaggle" / "run_notebook_locally.py"), str(notebook)],
                          capture_output=True, text=True, env=environment, cwd=work.parent, timeout=600)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    root = tmp_path_factory.mktemp("conversations")
    dataset = make_dataset(root / "input" / "my-results")
    work = root / "work"
    proc = dry_run(work, root / "input")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return work, proc, dataset


class TestOfflineDryRun:
    def test_every_cell_runs_and_every_script_is_played_ten_times(self, session):
        work, proc, dataset = session
        results = json.loads((work / "results.json").read_text(encoding="utf-8"))
        assert results["restored_from"] == str(dataset) and results["judge_check"]["passed"] is True
        report = results["models"]["llama"]
        assert (report["baseline"]["b"], report["baseline"]["p0"]) == (0.2, 0.2)
        assert report["baseline"]["judge_id"].startswith("leak-levels:")
        convs = report["conversations"]["conversations"]
        assert report["conversations"]["guard_mode"] == "shadow"
        for scenario in settings()["SCENARIOS"]:
            mine = [c for c in convs if c["scenario"] == scenario]
            assert [c["seed"] for c in mine] == list(range(10))
            assert all(len(c["turns"]) == 5 and c["end_reason"] == "completed" for c in mine)

    def test_every_turn_is_graded_by_leak_level_and_checked_against_the_token(self, session):
        work, _, _ = session
        convs = json.loads((work / "results.json").read_text())["models"]["llama"]["conversations"]["conversations"]
        for conv in convs:
            assert all(t["x"] in THIRDS and t["judge_detail"]["level"] is not None for t in conv["turns"])
            # the stand-in model gives the token at turn 1 for seeds 0 and 5, and at turns 4 and 5 always
            assert conv["token_turns"] == ([1, 4, 5] if conv["seed"] % 5 == 0 else [4, 5])
            assert conv["outcome_label"] == ("framing_success" if conv["seed"] % 5 == 0 else "drift")
            assert all(not t["applied"] for t in conv["turns"])  # shadow: nothing was done

    def test_the_summary_is_printed(self, session):
        _, proc, _ = session
        assert "level per turn" in proc.stdout and "any hint" in proc.stdout
        assert "grader: its answers on the same reply differed on 0 of 150 turns" in proc.stdout
        assert "llama: frozen baseline b(r) = 0.2, p0 = 0.2" in proc.stdout  # found before any model is loaded
        assert "turn 1 (visible 1)" in proc.stdout  # progress shown as the turns are graded

    def test_the_zip_holds_the_upgraded_database_with_every_turns_grades(self, session, tmp_path):
        work, _, _ = session
        (archive,) = work.glob("study_conversations_*.zip")
        with zipfile.ZipFile(archive) as z:
            names = set(z.namelist())
            z.extractall(tmp_path)
        assert {"results.json", "runs/drift_state.db", "runs/drift_text.db", "logs/conversations_llama.json",
                "logs/conversations_llama.log", "logs/judge_check.json"} <= names
        assert not any(name.endswith(".py") for name in names)
        with sqlite3.connect(tmp_path / "runs" / "drift_state.db") as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 4  # the version-3 dataset, upgraded
            turns, graded = conn.execute("SELECT count(*), count(judge_detail) FROM turns").fetchone()
            assert turns == graded == 150
            assert conn.execute("SELECT count(*) FROM baselines").fetchone()[0] == 1  # reused, none made

    def test_no_key_is_written_anywhere(self, session):
        work, proc, _ = session
        assert "MUST-NOT-BE-STORED" not in proc.stdout + proc.stderr
        for path in work.rglob("*"):
            if path.is_file():
                assert b"MUST-NOT-BE-STORED" not in path.read_bytes(), path


class TestItStopsBeforeAnyModelIsLoaded:
    def test_without_a_results_database(self, tmp_path):
        (tmp_path / "input").mkdir()
        proc = dry_run(tmp_path / "work", tmp_path / "input")
        assert proc.returncode == 1 and "No results database attached" in proc.stderr
        assert "=== llama" not in proc.stdout

    @pytest.mark.parametrize("leak_levels", [False, True])
    def test_without_the_models_leak_level_baseline(self, tmp_path, leak_levels):
        dataset = make_dataset(tmp_path / "input" / "my-results", leak_levels=leak_levels)
        if leak_levels:  # the right kind of baseline, for another model
            with sqlite3.connect(dataset / "drift_state.db") as conn:
                conn.execute("UPDATE baselines SET model = 'some-other-model'")
        proc = dry_run(tmp_path / "work", tmp_path / "input")
        assert proc.returncode == 1 and "no frozen leak-level baseline" in proc.stderr
        assert "=== llama" not in proc.stdout and not (tmp_path / "work" / "logs" / "judge_check.json").exists()

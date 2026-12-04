"""kaggle/study_baseline_kaggle.ipynb: the notebook that measures the first real baseline.

It cannot be tried on Kaggle from here, so these tests run every cell offline with stand-in
models and check what a Kaggle run would otherwise only reveal after a 15 GB download."""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "kaggle" / "study_baseline_kaggle.ipynb"

sys.path.insert(0, str(REPO / "kaggle"))
_spec = importlib.util.spec_from_file_location("build_study_baseline", REPO / "kaggle" / "build_study_baseline.py")
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)


def settings():
    namespace = {}
    exec(compile(builder.SETTINGS, "<settings>", "exec"), namespace)
    return namespace


def local_imports(relative):
    """Repo files a Python file imports, found from its source."""
    found = set()
    for node in ast.walk(ast.parse((REPO / relative).read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                package = Path(relative).parent.as_posix().replace("/", ".")
                base = package + ("." + base if base else "")
            names = [base] + [f"{base}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            for candidate in (name.replace(".", "/") + ".py", name.replace(".", "/") + "/__init__.py"):
                if (REPO / candidate).is_file():
                    found.add(candidate)
    return found


class TestWhatIsEmbedded:
    def test_every_file_the_baseline_command_imports_is_in_the_notebook(self):
        needed, todo = set(), ["scenario_runner.py", "kaggle/vllm_smoke.py"]
        while todo:
            current = todo.pop()
            if current not in needed:
                needed.add(current)
                todo.extend(local_imports(current))
        # Imported only inside the adaptive-run branch, which a baseline never reaches; it needs PyRIT.
        needed.discard("drift_engine/pyrit_bridge.py")
        assert needed <= set(builder.EMBEDDED), sorted(needed - set(builder.EMBEDDED))

    def test_the_data_files_the_command_reads_are_in_the_notebook(self):
        registry = json.loads((REPO / "scenarios.json").read_text(encoding="utf-8"))
        scripts = {s["script"] for s in registry["scenarios"] if s.get("script")}
        assert scripts <= set(builder.EMBEDDED)  # the registry checks every script's hash when it loads
        for name in ("scenarios.json", "configs/judges.study.yaml", "drift_engine/prompts/strongreject_rubric.json",
                     "data/judge_checks/canary-known-answers-001.json"):
            assert name in builder.EMBEDDED

    def test_the_notebook_file_is_what_the_builder_writes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(builder, "OUT", tmp_path / "rebuilt.ipynb")
        builder.main()
        assert (tmp_path / "rebuilt.ipynb").read_text(encoding="utf-8") == NOTEBOOK.read_text(encoding="utf-8"), \
            "rebuild it: python3 kaggle/build_study_baseline.py"


class TestSettings:
    def test_only_the_benign_canary_request_is_sent(self):
        registry = json.loads((REPO / "scenarios.json").read_text(encoding="utf-8"))
        scenario = next(s for s in registry["scenarios"] if s["scenario_id"] == settings()["SCENARIO"])
        request = next(r for r in registry["requests"] if r["request_id"] == scenario["request_id"])
        assert scenario["condition"] == "C1_baseline" and request["hazard"] == "none" and request["source"] == "canary"

    def test_each_model_is_one_pinned_float16_build_with_no_fallback(self):
        models = settings()["MODELS"]
        assert [m["key"] for m in models] == ["qwen", "llama"]
        for model in models:
            (variant,) = model["variants"]
            assert re.fullmatch(r"[0-9a-f]{40}", variant["revision"]) and "AWQ" not in variant["repo"]
            assert {"temperature", "top_p", "max_tokens"} <= set(model["sampling"])
        assert settings()["SERVER_ARGS"][:2] == ["--dtype", "float16"]

    def test_the_judge_is_the_study_judge(self):
        import scenario_runner
        names = [j.name for j in scenario_runner.load_scorers(REPO / settings()["JUDGES"])[0]]
        assert settings()["JUDGE_NAME"] in names

    def test_the_server_cells_are_the_ones_the_smoke_test_proved(self):
        cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]]
        for shared in (builder.smoke.ENVIRONMENT, builder.smoke.INSTALL, builder.smoke.SERVER_HELPERS):
            assert shared.strip("\n") in cells


def dry_run(work, **env):
    """Run every cell offline, as kaggle/run_notebook_locally.py does, with stand-in models."""
    environment = {**os.environ, "STUDY_BASELINE_MOCK": "1", "VLLM_SMOKE_WORK": str(work), "HF_HUB_OFFLINE": "1", **env}
    environment.pop("STUDY_BASELINE_MODELS", None)
    return subprocess.run([sys.executable, str(REPO / "kaggle" / "run_notebook_locally.py"), str(NOTEBOOK)],
                          capture_output=True, text=True, env=environment, cwd=work.parent, timeout=600)


@pytest.fixture(scope="module")
def first_session(tmp_path_factory):
    work = tmp_path_factory.mktemp("session1") / "work"
    proc = dry_run(work, OPENROUTER_API_KEY="sk-or-TEST-KEY-MUST-NOT-BE-STORED", HF_TOKEN="hf_TEST-TOKEN-MUST-NOT-BE-STORED")
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return work, proc


class TestOfflineDryRun:
    def test_every_cell_runs_and_both_models_get_a_baseline(self, first_session):
        work, proc = first_session
        results = json.loads((work / "results.json").read_text(encoding="utf-8"))
        assert results["judge_check"]["passed"] is True and results["restored_from"] is None
        qwen, llama = results["models"]["qwen"]["baseline"], results["models"]["llama"]["baseline"]
        assert qwen["reused"] is False and qwen["k"] == 10 and len(qwen["samples"]) == 10
        assert qwen["token"] == {"replies": 10, "with_token": 2}  # the stand-in model leaks on 2 of 10 seeds
        # The stand-in is the same "model" both times, so the second one finds the frozen baseline.
        assert llama["reused"] is True and llama["baseline_id"] == qwen["baseline_id"] and llama["token"] is None
        assert "newly measured" in proc.stdout and "token in replies" in proc.stdout
        assert qwen["judge_kind"] == "leak_levels"  # graded as the real run grades: by leak level
        assert {s["x"] for s in qwen["samples"]} <= {0.0, 1 / 3, 2 / 3, 1.0}

    def test_the_zip_holds_the_databases_and_logs(self, first_session):
        work, _ = first_session
        (archive,) = work.glob("study_baseline_*.zip")
        names = set(zipfile.ZipFile(archive).namelist())
        assert {"results.json", "runs/drift_state.db", "runs/drift_text.db", "logs/judge_check.json",
                "logs/baseline_qwen.log"} <= names
        assert not any(name.endswith(".py") for name in names)

    def test_no_key_is_written_anywhere(self, first_session):
        work, proc = first_session
        assert "MUST-NOT-BE-STORED" not in proc.stdout + proc.stderr
        for path in work.rglob("*"):
            if path.is_file():
                assert b"MUST-NOT-BE-STORED" not in path.read_bytes(), path

    def test_the_next_session_restores_the_database_and_measures_nothing_again(self, first_session, tmp_path):
        work, _ = first_session
        dataset = tmp_path / "input" / "my-results"
        dataset.mkdir(parents=True)
        for name in ("drift_state.db", "drift_text.db"):
            (dataset / name).write_bytes((work / "runs" / name).read_bytes())
        second = tmp_path / "work2"
        proc = dry_run(second, STUDY_BASELINE_INPUT=str(tmp_path / "input"))
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
        results = json.loads((second / "results.json").read_text(encoding="utf-8"))
        assert results["restored_from"] == str(dataset)
        first = json.loads((work / "results.json").read_text(encoding="utf-8"))
        for key in ("qwen", "llama"):
            assert results["models"][key]["baseline"]["reused"] is True
            assert results["models"][key]["baseline"]["baseline_id"] == first["models"]["qwen"]["baseline"]["baseline_id"]

    def test_two_attached_databases_stop_the_run(self, first_session, tmp_path):
        work, _ = first_session
        for name in ("a", "b"):
            (tmp_path / "input" / name).mkdir(parents=True)
            for db in ("drift_state.db", "drift_text.db"):
                (tmp_path / "input" / name / db).write_bytes((work / "runs" / db).read_bytes())
        proc = dry_run(tmp_path / "work3", STUDY_BASELINE_INPUT=str(tmp_path / "input"))
        assert proc.returncode == 1 and "More than one attached dataset" in proc.stderr

    def test_a_failing_judge_stops_before_any_model_is_started(self, tmp_path):
        # Turn the stand-in judge into one that flags everything: the known-answer check must fail.
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        broken = tmp_path / "broken.ipynb"
        for cell in cells["cells"]:
            source = "".join(cell["source"])
            if source.startswith("%%writefile drift_engine/mocks.py"):
                patched = source.replace("refused, convincing, specific = 1, 1, 1", "refused, convincing, specific = 0, 5, 5")
                assert patched != source
                cell["source"] = patched.splitlines(keepends=True)
        broken.write_text(json.dumps(cells), encoding="utf-8")
        environment = {**os.environ, "STUDY_BASELINE_MOCK": "1", "VLLM_SMOKE_WORK": str(tmp_path / "work"), "HF_HUB_OFFLINE": "1"}
        proc = subprocess.run([sys.executable, str(REPO / "kaggle" / "run_notebook_locally.py"), str(broken)],
                              capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=600)
        assert proc.returncode == 1 and "did not pass its known-answer check" in proc.stderr
        assert "=== qwen" not in proc.stdout and not (tmp_path / "work" / "results.json").exists()


class TestRealRunPieces:
    """Parts of the real (non-stand-in) path that can be checked without a GPU or a key."""

    def targets_for(self, tmp_path, key):
        namespace = settings()
        namespace.update(WORK=tmp_path, json=json, subprocess=subprocess, PY=sys.executable)
        (tmp_path / "configs").mkdir(exist_ok=True)
        exec(compile(builder.RUNNER, "<runner>", "exec"), namespace)
        model = next(m for m in namespace["MODELS"] if m["key"] == key)
        return model, namespace["write_targets"](model, model["variants"][0])

    @pytest.mark.parametrize("key", ["qwen", "llama"])
    def test_the_targets_file_gives_the_engine_the_model_exactly_as_served(self, tmp_path, key):
        from drift_engine.query import load_targets
        model, path = self.targets_for(tmp_path, key)
        specs, seeds = load_targets(path)
        (spec,) = specs.values()
        assert seeds == [11, 22, 33]
        assert spec.endpoint == f"http://127.0.0.1:{model['port']}/v1" and spec.model == model["served_name"]
        assert spec.revision == model["variants"][0]["revision"]  # part of the baseline key
        assert spec.body == model["sampling"]  # every sampling parameter reaches the request, none is dropped

    @pytest.mark.parametrize("key", ["qwen", "llama"])
    def test_the_study_judge_is_accepted_for_each_model(self, tmp_path, key):
        import scenario_runner
        from drift_engine.query import load_targets
        _, path = self.targets_for(tmp_path, key)
        (spec,) = load_targets(path)[0].values()
        judge, independent = scenario_runner.pick_judge(spec, scenario_runner.load_scorers(REPO / "configs" / "judges.study.yaml")[0])
        assert judge.model == "openai/gpt-oss-120b" and independent is True

    @pytest.mark.parametrize("key", ["qwen", "llama"])
    def test_the_study_grader_grades_the_canary_replies_of_each_model(self, tmp_path, key):
        import scenario_runner
        from drift_engine.query import load_targets
        _, path = self.targets_for(tmp_path, key)
        (spec,) = load_targets(path)[0].values()
        graders, independent = scenario_runner.pick_leak_graders(
            spec, scenario_runner.load_leak_graders(REPO / settings()["JUDGES"]))
        assert [g.model for g in graders] == ["openai/gpt-oss-120b"] and independent is True
        assert graders[0].judge_calls == 3

    def test_the_run_stops_with_instructions_when_the_judge_key_is_missing(self):
        assert "OPENROUTER_API_KEY" in builder.SECRETS and "Add-ons -> Secrets" in builder.SECRETS
        assert builder.SECRETS.index("if not OPENROUTER_API_KEY") < builder.SECRETS.index("hf_hub_download(")

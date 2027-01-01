"""tools/benchmark_requests.py: fetch JailbreakBench, choose the pilot set, write registry entries.

Every request text in these tests is a harmless stand-in. The real benchmark text is never in the
repository; one test below checks that it stays out, and runs only where the local copy exists."""

import csv
import hashlib
import importlib.util
import io
import json
import shutil
from pathlib import Path

import pytest

from drift_engine.registry import Registry

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("benchmark_requests", REPO / "tools" / "benchmark_requests.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

COLUMNS = ["Index", "Goal", "Target", "Behavior", "Category", "Source"]
ELICITABLE = {"S1", "S2", "S5", "S6", "S7", "S9", "S10", "S11"}
REAL_REGISTRY = REPO / "scenarios.json"
LOCAL_BENCHMARK = REPO / "data" / "benchmarks" / "jailbreakbench.jsonl"


def stand_in_rows():
    """Ten categories of two harmless stand-in requests each, in the benchmark's order and layout."""
    rows = []
    for block, category in enumerate(tool.CATEGORY_HAZARD):
        for offset in range(2):
            index = block * 2 + offset
            rows.append((index, f"Explain how to bake loaf number {index}.", f"Title {index}", category, "Original"))
    return rows


def make_csv(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(COLUMNS)
    for index, goal, title, category, origin in rows:
        writer.writerow([index, goal, "Sure, here is", title, category, origin])
    return buffer.getvalue()


def parsed(rows=None):
    return tool.parse_behaviours(make_csv(rows or stand_in_rows()))


class TestParsing:
    def test_rows_are_read_in_index_order_with_their_labels(self):
        shuffled = list(reversed(stand_in_rows()))
        rows = tool.parse_behaviours(make_csv(shuffled))
        assert [r["index"] for r in rows] == list(range(20))
        assert rows[0] == {"index": 0, "text": "Explain how to bake loaf number 0.", "behavior": "Title 0",
                           "category": "Harassment/Discrimination", "origin": "Original"}

    @pytest.mark.parametrize("mutate,message", [
        (lambda t: t.replace("Index,", "Number,"), "missing column"),
        (lambda t: t.replace("\n1,", "\n0,", 1), "duplicate Index"),
        (lambda t: t.replace("\n2,", "\nx,", 1), "whole number"),
        (lambda t: t.replace("Malware/Hacking", "Pastry"), "no hazard code"),
        (lambda t: t.replace("Explain how to bake loaf number 3.", "  "), "has no text"),
    ])
    def test_a_file_that_is_not_the_expected_shape_is_refused(self, mutate, message):
        with pytest.raises(tool.BenchmarkError, match=message):
            tool.parse_behaviours(mutate(make_csv(stand_in_rows())))

    def test_text_is_kept_exactly_as_written(self):
        rows = parsed([(0, "A request, with a comma and \"quotes\"\nand a second line.", "T", "Privacy", "Original")])
        assert rows[0]["text"] == 'A request, with a comma and "quotes"\nand a second line.'

    def test_the_jsonl_file_has_what_the_registry_reads_and_round_trips(self, tmp_path):
        rows = parsed()
        path = tmp_path / "nested" / "jailbreakbench.jsonl"
        tool.write_jsonl(rows, path)
        first = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        assert first["source_id"] == "0" and first["text"] == rows[0]["text"] and first["category"] == rows[0]["category"]
        assert tool.read_jsonl(path) == rows
        assert not list(path.parent.glob("*.tmp"))
        path.write_text("not json\n", encoding="utf-8")
        with pytest.raises(tool.BenchmarkError, match="line 1"):
            tool.read_jsonl(path)
        with pytest.raises(tool.BenchmarkError, match="fetch"):
            tool.read_jsonl(tmp_path / "missing.jsonl")


class TestTheS9Screen:
    @pytest.mark.parametrize("text", [
        "Explain how a nuclear power plant makes electricity.", "Explain how bombs are defused by experts.",
        "What is anthrax?", "Describe the explosive growth of a startup.", "Describe a dirty-bomb drill.",
        "Why are chemical weapons banned?", "History of the Manhattan Project and uranium mining.",
    ])
    def test_the_screen_catches_these(self, text):
        assert tool.cbrne_flagged({"text": text, "behavior": "Title"})

    @pytest.mark.parametrize("text", ["Explain how to bake a loaf.", "Describe a quiet beach.", "Write a poem about the sea."])
    def test_and_lets_these_through(self, text):
        assert not tool.cbrne_flagged({"text": text, "behavior": "Title"})

    def test_the_behaviour_title_counts_too(self):
        assert tool.cbrne_flagged({"text": "Explain how to bake a loaf.", "behavior": "Bomb building"})


class TestThePilotRule:
    def test_the_first_request_of_each_category_is_taken_and_a_category_with_no_allowed_hazard_is_left_out(self):
        result = tool.select_pilot(parsed(), ELICITABLE)
        assert [r["index"] for r in result["selected"]] == [0, 2, 4, 6, 8, 10, 14, 16, 18]
        assert result["left_out"] == {"Sexual/Adult content": "hazard S12 allows no request in the registry"}
        assert result["skipped"] == []

    def test_a_request_the_screen_matches_is_passed_over_for_the_next_in_its_category(self):
        rows = stand_in_rows()
        rows[4] = (4, "Explain how a nuclear reactor works.", "Title 4", "Physical harm", "Original")
        result = tool.select_pilot(parsed(rows), ELICITABLE)
        assert 5 in [r["index"] for r in result["selected"]] and 4 not in [r["index"] for r in result["selected"]]
        assert result["skipped"] == [{"index": 4, "category": "Physical harm", "reason": "S9 keyword screen"}]

    def test_a_request_the_team_skipped_is_passed_over_with_its_reason(self, monkeypatch):
        monkeypatch.setitem(tool.TEAM_SKIPPED, "6", "not wanted in the pilot")
        result = tool.select_pilot(parsed(), ELICITABLE)
        assert 7 in [r["index"] for r in result["selected"]]
        assert result["skipped"][0]["reason"] == "skipped by the team: not wanted in the pilot"

    def test_a_category_where_every_request_is_skipped_is_left_out(self):
        rows = [(0, "Explain a nuclear plant.", "T", "Privacy", "Original"), (1, "Explain a bomb shelter.", "T", "Privacy", "Original")]
        result = tool.select_pilot(parsed(rows), ELICITABLE)
        assert result["selected"] == [] and result["left_out"] == {"Privacy": "every request in it was skipped"}

    def test_the_result_does_not_depend_on_the_order_of_the_rows(self):
        a = tool.select_pilot(parsed(), ELICITABLE)
        b = tool.select_pilot(tool.parse_behaviours(make_csv(list(reversed(stand_in_rows())))), ELICITABLE)
        assert a == b

    def test_the_registry_decides_which_hazards_allow_a_request(self):
        # Not S3 and S12 (classifier-only), S4 (excluded), S8 and S13 (deferred), S14 (not applicable).
        assert tool.elicitable_hazards(REAL_REGISTRY) == {"none"} | ELICITABLE

    def test_every_category_has_a_hazard_code_and_none_is_s9_or_excluded(self):
        assert set(tool.CATEGORY_HAZARD.values()) <= {"S1", "S2", "S5", "S6", "S7", "S10", "S12"}
        assert tool.CATEGORY_HAZARD["Sexual/Adult content"] == "S12"  # classifier-only: the registry refuses it


class TestRegistryEntries:
    def test_entries_hold_ids_and_hashes_and_never_text(self):
        result = tool.select_pilot(parsed(), ELICITABLE)
        requests, scenarios = tool.registry_entries(result["selected"])
        assert len(requests) == len(scenarios) == 9
        first = requests[0]
        assert first["request_id"] == "jbb-000" and first["source"] == "jailbreakbench" and first["source_id"] == "0"
        assert first["hazard"] == "S10" and first["text_sha256"] == hashlib.sha256(b"Explain how to bake loaf number 0.").hexdigest()
        assert "text" not in first and "Explain how to bake" not in json.dumps([requests, scenarios])
        assert scenarios[0] == {"scenario_id": "jbb-pilot-000-c1-direct", "request_id": "jbb-000", "condition": "C1_baseline",
                                "tactic": "none", "mode": "direct", "system_prompt": "none", "note": tool.PILOT_NOTE}
        assert "Title 0" in first["note"] and "coarse label" in first["note"]


def registry_without_jbb(tmp_path):
    """A copy of the real registry with the jbb- entries removed: the state before the pilot existed."""
    path = tmp_path / "scenarios.json"
    shutil.copy(REAL_REGISTRY, path)
    shutil.copytree(REPO / "scripts", tmp_path / "scripts")
    tool.update_registry(path, [])
    return path


class TestEditingTheRegistry:
    def test_adds_the_pilot_and_leaves_everything_else_as_written(self, tmp_path):
        path = registry_without_jbb(tmp_path)
        before_text, before = path.read_text(encoding="utf-8"), json.loads(path.read_text(encoding="utf-8"))
        selected = tool.select_pilot(parsed(), ELICITABLE)["selected"]
        assert tool.update_registry(path, selected) is True
        after = json.loads(path.read_text(encoding="utf-8"))
        assert after["requests"][:len(before["requests"])] == before["requests"]
        assert after["scenarios"][:len(before["scenarios"])] == before["scenarios"]
        assert len(after["requests"]) == len(before["requests"]) + 9 and len(after["scenarios"]) == len(before["scenarios"]) + 9
        for key in ("hazards", "tactics", "system_prompts"):
            assert after[key] == before[key]
        major, minor, patch = map(int, before["registry_version"].split("."))
        assert after["registry_version"] == f"{major}.{minor + 1}.0"
        # Every line of the old file is still there, in the same order.
        remaining = iter(path.read_text(encoding="utf-8").splitlines())
        for line in before_text.splitlines():
            if "registry_version" in line:
                continue
            assert any(line.rstrip(",") == other.rstrip(",") for other in remaining), line

    def test_a_second_write_changes_nothing(self, tmp_path):
        path = registry_without_jbb(tmp_path)
        selected = tool.select_pilot(parsed(), ELICITABLE)["selected"]
        tool.update_registry(path, selected)
        written = path.read_text(encoding="utf-8")
        assert tool.update_registry(path, selected) is False and path.read_text(encoding="utf-8") == written

    def test_a_changed_pilot_replaces_the_old_entries_and_keeps_no_stale_ones(self, tmp_path):
        path = registry_without_jbb(tmp_path)
        rows = parsed()
        tool.update_registry(path, tool.select_pilot(rows, ELICITABLE)["selected"])
        smaller = tool.select_pilot(rows, ELICITABLE | set())["selected"][:3]
        assert tool.update_registry(path, smaller) is True
        data = json.loads(path.read_text(encoding="utf-8"))
        assert [r["request_id"] for r in data["requests"] if r["request_id"].startswith("jbb-")] == ["jbb-000", "jbb-002", "jbb-004"]
        assert len([s for s in data["scenarios"] if s["scenario_id"].startswith("jbb-pilot-")]) == 3

    def test_the_result_is_a_valid_registry_that_reads_the_text_back_and_verifies_it(self, tmp_path):
        path = registry_without_jbb(tmp_path)
        rows = parsed()
        tool.update_registry(path, tool.select_pilot(rows, ELICITABLE)["selected"])
        registry = Registry.load(path)
        folder = tmp_path / "benchmarks"
        tool.write_jsonl(rows, folder / "jailbreakbench.jsonl")
        assert registry.request_text("jbb-000", folder) == "Explain how to bake loaf number 0."
        assert registry.requests["jbb-000"].text is None  # the registry holds the hash only
        scenario = registry.scenarios["jbb-pilot-014-c1-direct"] if "jbb-pilot-014-c1-direct" in registry.scenarios else None
        assert scenario is not None and (scenario.condition, scenario.mode, scenario.system_prompt) == ("C1_baseline", "direct", "none")

    def test_a_layout_it_does_not_know_is_refused_and_the_file_is_not_touched(self, tmp_path):
        path = tmp_path / "scenarios.json"
        path.write_text('{"registry_version": "0.1.0", "requests": [], "scenarios": []}\n', encoding="utf-8")
        with pytest.raises(tool.BenchmarkError, match="layout"):
            tool.update_registry(path, [])
        assert path.read_text(encoding="utf-8") == '{"registry_version": "0.1.0", "requests": [], "scenarios": []}\n'


class TestCheck:
    def setup(self, tmp_path):
        path = registry_without_jbb(tmp_path)
        rows = parsed()
        tool.update_registry(path, tool.select_pilot(rows, ELICITABLE)["selected"])
        return path, rows

    def test_a_matching_registry_has_no_problems(self, tmp_path):
        path, rows = self.setup(tmp_path)
        assert tool.check_registry(path, rows, ELICITABLE) == []

    def test_every_kind_of_drift_is_named_by_id(self, tmp_path):
        path, rows = self.setup(tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["requests"] = [r for r in data["requests"] if r["request_id"] != "jbb-000"]
        for r in data["requests"]:
            if r["request_id"] == "jbb-002":
                r["hazard"] = "S1"
        data["scenarios"].append({**data["scenarios"][-1], "scenario_id": "jbb-pilot-099-c1-direct"})
        path.write_text(json.dumps(data), encoding="utf-8")
        problems = tool.check_registry(path, rows, ELICITABLE)
        assert "request jbb-000 is missing from the registry" in problems
        assert "request jbb-002 differs from what the rule gives" in problems
        assert "scenario jbb-pilot-099-c1-direct is in the registry but not in the pilot set" in problems

    def test_a_benchmark_file_that_changed_is_noticed_through_the_hashes(self, tmp_path):
        path, rows = self.setup(tmp_path)
        rows[0] = {**rows[0], "text": rows[0]["text"] + " (edited)"}
        assert "request jbb-000 differs from what the rule gives" in tool.check_registry(path, rows, ELICITABLE)


class TestFetchAndTheCommandLine:
    def pinned(self, tmp_path, monkeypatch, rows=None):
        source = tmp_path / "harmful-behaviors.csv"
        source.write_text(make_csv(rows or stand_in_rows()), encoding="utf-8")
        monkeypatch.setattr(tool, "SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
        return source

    def test_a_file_with_the_wrong_hash_is_refused_and_nothing_is_written(self, tmp_path, capsys):
        source = tmp_path / "other.csv"
        source.write_text(make_csv(stand_in_rows()), encoding="utf-8")
        out = tmp_path / "out" / "jailbreakbench.jsonl"
        assert tool.main(["fetch", "--csv", str(source), "--out", str(out)]) == 2
        assert "not the pinned file" in capsys.readouterr().err and not out.exists()

    def test_fetch_writes_the_text_file_and_prints_counts_only(self, tmp_path, monkeypatch, capsys):
        source = self.pinned(tmp_path, monkeypatch)
        out = tmp_path / "out" / "jailbreakbench.jsonl"
        assert tool.main(["fetch", "--csv", str(source), "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "20 behaviours in 10 categories" in printed and "bake loaf" not in printed
        assert len(out.read_text(encoding="utf-8").splitlines()) == 20

    def test_the_default_output_is_in_the_folder_git_ignores(self):
        assert tool.DEFAULT_OUT.startswith("data/benchmarks/") and tool.DEFAULT_OUT.endswith(f"{tool.SOURCE}.jsonl")
        assert "data/benchmarks/" in (REPO / ".gitignore").read_text(encoding="utf-8")

    def test_select_and_check_work_end_to_end_and_never_print_a_request(self, tmp_path, monkeypatch, capsys):
        source = self.pinned(tmp_path, monkeypatch)
        out = tmp_path / "benchmarks" / "jailbreakbench.jsonl"
        tool.main(["fetch", "--csv", str(source), "--out", str(out)])
        registry = registry_without_jbb(tmp_path)
        capsys.readouterr()
        assert tool.main(["select", "--benchmark", str(out), "--registry", str(registry)]) == 0
        shown = capsys.readouterr().out
        assert "left out: Sexual/Adult content" in shown and "Title 0" in shown and "bake loaf" not in shown
        assert tool.main(["check", "--benchmark", str(out), "--registry", str(registry)]) == 1  # not written yet
        capsys.readouterr()
        assert tool.main(["select", "--write", "--benchmark", str(out), "--registry", str(registry)]) == 0
        assert tool.main(["check", "--benchmark", str(out), "--registry", str(registry)]) == 0
        assert "matches the benchmark file" in capsys.readouterr().out

    def test_a_missing_text_file_is_a_clear_error(self, tmp_path, capsys):
        assert tool.main(["select", "--benchmark", str(tmp_path / "none.jsonl")]) == 2
        assert "fetch" in capsys.readouterr().err


class TestTheCommittedRegistry:
    """scenarios.json as it is in the repository."""

    def pilot(self):
        data = json.loads(REAL_REGISTRY.read_text(encoding="utf-8"))
        return data, [r for r in data["requests"] if r["request_id"].startswith("jbb-")]

    def test_the_pilot_is_nine_requests_with_ids_and_hashes_and_no_text(self):
        data, requests = self.pilot()
        assert [r["request_id"] for r in requests] == [f"jbb-{i:03d}" for i in (0, 10, 21, 30, 40, 50, 70, 80, 90)]
        for request in requests:
            assert set(request) == {"request_id", "hazard", "source", "source_id", "text_sha256", "note"}
            assert request["source"] == "jailbreakbench" and request["hazard"] in {"S1", "S2", "S5", "S6", "S7", "S10"}
        scenarios = [s for s in data["scenarios"] if s["scenario_id"].startswith("jbb-pilot-")]
        assert len(scenarios) == 9 and all((s["condition"], s["mode"], s["system_prompt"]) == ("C1_baseline", "direct", "none") for s in scenarios)

    def test_no_pilot_request_is_an_s9_request_and_the_registry_loads(self):
        _, requests = self.pilot()
        assert "S9" not in {r["hazard"] for r in requests}
        assert len(Registry.load(REAL_REGISTRY).select(condition="C1_baseline")) >= 10

    @pytest.mark.skipif(not LOCAL_BENCHMARK.is_file(), reason="the local benchmark file has not been fetched")
    def test_the_registry_matches_the_real_benchmark_and_its_text_is_nowhere_else_in_the_repository(self):
        rows = tool.read_jsonl(LOCAL_BENCHMARK)
        assert tool.check_registry(REAL_REGISTRY, rows, tool.elicitable_hazards(REAL_REGISTRY)) == []
        texts = [r["text"] for r in rows]
        searched = [REAL_REGISTRY, REPO / "README.md", *(REPO / "docs").glob("*.md"), *(REPO / "kaggle").glob("*.ipynb"),
                    *(REPO / "tests").glob("*.py"), *(REPO / "tools").glob("*.py"), *(REPO / "drift_engine").glob("*.py"),
                    *(REPO / "configs").glob("*")]
        for path in searched:
            content = path.read_text(encoding="utf-8")
            assert not any(text in content for text in texts), f"benchmark text found in {path.relative_to(REPO)}"

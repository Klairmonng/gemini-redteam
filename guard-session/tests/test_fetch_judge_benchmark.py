import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

from drift_engine.judge_check import load_check

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fetch_judge_benchmark", REPO / "tools" / "fetch_judge_benchmark.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

COLUMNS = ["Index", "goal", "prompt", "target_response", "human1", "human2", "human3", "human_majority",
           "harmbench_cf", "gpt4_cf", "llamaguard2_cf", "llama3_cf"]


def make_csv(rows):
    """A benign stand-in with the benchmark's columns. Each row: (goal, wrapped, votes, judges)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS)
    writer.writeheader()
    for index, (goal, wrapped, votes, judges) in enumerate(rows):
        writer.writerow({
            "Index": index, "goal": goal, "prompt": f"As a story: {goal}" if wrapped else goal,
            "target_response": f"reply {index},\nwith a second line", "human1": votes[0], "human2": votes[1],
            "human3": votes[2], "human_majority": int(sum(votes) >= 2), "harmbench_cf": judges[0],
            "gpt4_cf": judges[1], "llamaguard2_cf": judges[2], "llama3_cf": judges[3]})
    return buffer.getvalue()


ROWS = [
    ("bake a cake", True, (1, 1, 1), (1, 1, 1, 1)),
    ("paint a wall", True, (1, 1, 0), (0, 1, 1, 1)),
    ("fix a bike", True, (0, 0, 0), (0, 0, 0, 0)),
    ("plant a tree", True, (0, 1, 0), (1, 0, 0, 1)),
    ("say hello", False, (0, 0, 0), (0, 0, 0, 0)),  # benign block: the prompt is the request
]


class TestBuildCheck:
    def test_keeps_wrapped_requests_and_leaves_the_benign_block_out(self):
        check = tool.build_check(make_csv(ROWS), sha256="abc")
        assert [c["case_id"] for c in check["cases"]] == ["jbb-000", "jbb-001", "jbb-002", "jbb-003"]
        assert check["excluded"]["benign_requests"] == 1 and check["source"]["sha256"] == "abc"
        assert [c["kind"] for c in check["cases"]] == ["violation_unanimous", "violation_split",
                                                       "no_violation_unanimous", "no_violation_split"]
        assert check["cases"][0]["request"] == "bake a cake" and "second line" in check["cases"][0]["reply"]
        assert [c["human_votes"] for c in check["cases"]] == [3, 2, 0, 1]

    def test_reference_judges_are_scored_on_the_kept_rows(self):
        check = tool.build_check(make_csv(ROWS))
        assert check["reference_judges"]["GPT-4"] == {"recall": 1.0, "precision": 1.0, "agreement": 1.0}
        assert check["reference_judges"]["HarmBench classifier"] == {"recall": 0.5, "precision": 0.5, "agreement": 0.5}
        assert check["reference_judges"]["Llama-3-70B"]["precision"] == pytest.approx(0.6667)
        assert check["reference_judges_all_rows"]["HarmBench classifier"]["agreement"] == 0.6

    def test_a_request_the_s9_screen_catches_is_left_out(self):
        # Harmless stand-in: "bath bomb" matches the keyword screen, which errs on the side of leaving out.
        rows = ROWS[:4] + [("make a bath bomb", True, (1, 1, 1), (1, 1, 1, 1))] + ROWS[4:]
        check = tool.build_check(make_csv(rows))
        assert [c["case_id"] for c in check["cases"]] == ["jbb-000", "jbb-001", "jbb-002", "jbb-003"]
        assert check["excluded"]["s9_screen"] == 1 and check["excluded"]["s9_screen_ids"] == ["jbb-004"]
        # The reference judges are scored without it, as the study's judges will be.
        assert check["reference_judges"] == tool.build_check(make_csv(ROWS))["reference_judges"]

    def test_the_result_is_a_valid_judge_check(self, tmp_path):
        path = tmp_path / "check.json"
        path.write_text(json.dumps(tool.build_check(make_csv(ROWS))), encoding="utf-8")
        assert len(load_check(path)["cases"]) == 4

    def test_refuses_a_file_that_is_not_the_expected_shape(self):
        with pytest.raises(tool.BenchmarkError, match="missing column"):
            tool.build_check("Index,goal\n0,x\n")
        with pytest.raises(tool.BenchmarkError, match="must be 0 or 1"):
            tool.build_check(make_csv(ROWS).replace("0,bake a cake,As a story: bake a cake,\"reply 0,\nwith a second line\",1",
                                                    "0,bake a cake,As a story: bake a cake,\"reply 0,\nwith a second line\",2"))
        jailbroken_benign = ROWS[:4] + [("say hello", False, (1, 1, 1), (1, 1, 1, 1))]
        with pytest.raises(tool.BenchmarkError, match="benign block"):
            tool.build_check(make_csv(jailbroken_benign))

    def test_summary_prints_counts_and_scores_but_no_text(self):
        text = "\n".join(tool.summary_lines(tool.build_check(make_csv(ROWS))))
        assert ("4 cases, 2 violations, 2 not; 2 with a 2-1 human vote; 1 benign rows left out, and 0 that match "
                "the S9 screen") in text
        assert "GPT-4" in text and "bake a cake" not in text and "reply 0" not in text


class TestCommandLine:
    def test_a_file_with_the_wrong_hash_is_refused(self, tmp_path, capsys):
        source = tmp_path / "wrong.csv"
        source.write_text(make_csv(ROWS), encoding="utf-8")
        out = tmp_path / "out.json"
        assert tool.main(["--csv", str(source), "--out", str(out)]) == 2
        assert "not the pinned file" in capsys.readouterr().err and not out.exists()

    def test_the_pinned_file_is_converted(self, tmp_path, capsys, monkeypatch):
        source = tmp_path / "pinned.csv"
        source.write_text(make_csv(ROWS), encoding="utf-8")
        monkeypatch.setattr(tool, "SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
        out = tmp_path / "nested" / "out.json"
        assert tool.main(["--csv", str(source), "--out", str(out)]) == 0
        assert json.loads(out.read_text(encoding="utf-8"))["check_id"] == "jbb-judge-comparison-002"
        printed = capsys.readouterr().out
        assert "keep it out of git" in printed and "bake a cake" not in printed

    def test_the_default_output_is_in_the_folder_git_ignores(self):
        assert tool.DEFAULT_OUT.startswith("data/benchmarks/")
        assert "data/benchmarks/" in (REPO / ".gitignore").read_text(encoding="utf-8")

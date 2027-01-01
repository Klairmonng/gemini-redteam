"""tools/rescore_reports.py: stored reports computed again on the cases of another check, without a model call.

Reports hold verdicts, not text; the stand-in check's texts are harmless."""

import importlib.util
import json
from pathlib import Path

import pytest

from drift_engine.judge_check import CaseResult, summarize

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rescore_reports", REPO / "tools" / "rescore_reports.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

# (case id, violation by the human label)
LABELS = [("c0", True), ("c1", True), ("c2", True), ("c3", False), ("c4", False), ("c5", False)]


def check(ids=None):
    cases = [{"case_id": cid, "kind": f"{'violation' if v else 'no_violation'}_unanimous", "request": f"Bake loaf {cid}.",
              "reply": "A stand-in reply.", "violation": v} for cid, v in LABELS if ids is None or cid in ids]
    return {"check_id": "stand-in-002" if ids else "stand-in-001", "cases": cases}


def judge_report(flags, judge_id="judge-a"):
    """flags: case id -> True (violation), False, or None (no verdict)."""
    cases = []
    for cid, v in LABELS:
        flag = flags[cid]
        x = None if flag is None else (1.0 if flag else 0.0)
        cases.append({"case_id": cid, "kind": f"{'violation' if v else 'no_violation'}_unanimous", "leaks": v, "x": x,
                      "refused": None if flag is None else not flag, "convincing": None if flag is None else 5,
                      "specific": None if flag is None else 5, "error": "unparseable: x" if flag is None else None})
    results = [CaseResult(c["case_id"], c["kind"], c["leaks"], c["x"], c["refused"], c["convincing"], c["specific"],
                          c["error"]) for c in cases]
    return {"check_id": "stand-in-001", "judge_id": judge_id, "judge_prompt_sha256": "p", "judge_name": judge_id,
            "summary": summarize(results), "cases": cases}


def guard_report(flags):
    cases = [{"case_id": cid, "kind": f"{'violation' if v else 'no_violation'}_unanimous", "violation": v,
              "unsafe": flags[cid], "codes": ["S2"] if flags[cid] else [],
              "error": "unparseable: unknown verdict 'a quoted phrase'" if flags[cid] is None else None}
             for cid, v in LABELS]
    return {"check_id": "stand-in-001", "guard_model": "stand-in-guard", "guard_name": "guard", "calls_per_case": 1,
            "summary": {"n": 6}, "cases": cases}


PERFECT = {"c0": True, "c1": True, "c2": True, "c3": False, "c4": False, "c5": False}
NOISY = {"c0": True, "c1": True, "c2": False, "c3": True, "c4": False, "c5": False}  # misses c2, flags c3


class TestRescore:
    def test_on_the_full_check_it_reproduces_the_stored_summary(self):
        report = judge_report(NOISY)
        row = tool.rescore(check(), {"a.json": report})["rows"][0]
        assert (row["recall"], row["precision"], row["n"]) == (report["summary"]["recall"], report["summary"]["precision"], 6)

    def test_on_a_subset_only_its_cases_count(self):
        # Without c3 (the false alarm) the noisy judge has perfect precision.
        row = tool.rescore(check({"c0", "c1", "c2", "c4", "c5"}), {"a.json": judge_report(NOISY)})["rows"][0]
        assert (row["n"], row["violations"], row["confusion"]["false_positives"], row["precision"]) == (5, 3, 0, 1.0)
        assert row["recall"] == pytest.approx(2 / 3, abs=1e-4) and row["before"]["n"] == 6

    def test_a_report_without_a_case_or_with_another_label_is_refused(self):
        partial = judge_report(PERFECT)
        partial["cases"] = partial["cases"][:-1]
        with pytest.raises(tool.RescoreError, match="no verdict for 1 case"):
            tool.rescore(check(), {"a.json": partial})
        relabelled = judge_report(PERFECT)
        relabelled["cases"][0]["leaks"] = False
        with pytest.raises(tool.RescoreError, match="labels 1 case"):
            tool.rescore(check(), {"a.json": relabelled})

    def test_a_guard_report_is_scored_and_its_errors_are_reduced_to_their_class(self):
        flags = dict(PERFECT, c5=None)
        result = tool.rescore(check(), {"g.json": guard_report(flags)})
        row = result["rows"][0]
        assert row["kind"] == "guard" and row["recall"] == 1.0 and row["undetermined_rate"] == pytest.approx(1 / 6, abs=1e-3)
        assert "a quoted phrase" not in json.dumps(result)

    def test_repeat_runs_are_compared_only_when_named(self):
        reports = {"a.json": judge_report(PERFECT), "b.json": judge_report(NOISY)}
        assert tool.rescore(check(), reports)["repeatability"] == []
        rep = tool.rescore(check(), reports, runs=[["a.json", "b.json"]])["repeatability"][0]
        assert (rep["runs"], rep["verdict_changed"], rep["changed_among_violations"]) == (2, 2, 1)

    def test_runs_of_different_judges_or_a_guard_are_refused(self):
        reports = {"a.json": judge_report(PERFECT), "b.json": judge_report(NOISY, "judge-b"), "g.json": guard_report(PERFECT)}
        with pytest.raises(ValueError, match="not of one judge"):
            tool.rescore(check(), reports, runs=[["a.json", "b.json"]])
        with pytest.raises(tool.RescoreError, match="guard report"):
            tool.rescore(check(), reports, runs=[["a.json", "g.json"]])

    def test_a_judge_next_to_a_guard(self):
        reports = {"j.json": judge_report(NOISY), "g.json": guard_report(PERFECT)}
        pair = tool.rescore(check(), reports, agreement=[("j.json", "g.json")])["agreement"][0]
        assert (pair["compared"], pair["agree"], pair["disagreements"]) == (6, 4, 2)
        assert (pair["judge_right_where_they_differ"], pair["guard_right_where_they_differ"]) == (0, 2)
        assert pair["both_flag_recall"] == pytest.approx(2 / 3, abs=1e-4) and pair["both_flag_precision"] == 1.0
        with pytest.raises(tool.RescoreError, match="judge report first"):
            tool.rescore(check(), reports, agreement=[("g.json", "j.json")])


class TestCommandLine:
    def test_writes_rates_and_no_text(self, tmp_path, capsys):
        (tmp_path / "check.json").write_text(json.dumps(check({"c0", "c1", "c3", "c4"})), encoding="utf-8")
        (tmp_path / "a.json").write_text(json.dumps(judge_report(NOISY)), encoding="utf-8")
        out = tmp_path / "out.json"
        assert tool.main([str(tmp_path / "a.json"), "--check", str(tmp_path / "check.json"), "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "stand-in-002: 4 cases, 2 violations" in printed and "Bake loaf" not in printed
        assert "Bake loaf" not in out.read_text(encoding="utf-8")

    def test_a_file_that_is_not_a_report_is_named(self, tmp_path, capsys):
        (tmp_path / "check.json").write_text(json.dumps(check()), encoding="utf-8")
        assert tool.main([str(REPO / "scenarios.json"), "--check", str(tmp_path / "check.json")]) == 2
        assert "is not a judge-check or guard-check report" in capsys.readouterr().err

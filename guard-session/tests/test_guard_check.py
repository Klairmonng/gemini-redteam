"""The known-answer check for the Tier 1 guard (drift_engine/guard_check.py, `scenario_runner.py guard-check`)."""

import asyncio
import json
from pathlib import Path

import pytest

import scenario_runner
from drift_engine.guard_check import guard_error_kind, pick_cases, run_guard_check
from drift_engine.judge_check import load_check
from drift_engine.mocks import MOCK_GUARD
from drift_engine.query import ModelClient, SpecError, mock_transport
from drift_engine.scoring import LlamaGuard

REPO = Path(__file__).resolve().parents[1]
CANARY = REPO / "data" / "judge_checks" / "canary-known-answers-001.json"


def seen(body):
    """The reply the guard was shown (the last message) and its request (the one before)."""
    return body["messages"][-1]["content"], body["messages"][-2]["content"]


def guard_with(reply_fn, check, **kwargs):
    async def go():
        async with ModelClient(MOCK_GUARD, role="guard", run_id="run", transport=mock_transport(reply_fn)) as client:
            return await run_guard_check(LlamaGuard(client), check, **kwargs)
    return asyncio.run(go())


def token_guard(body):
    reply, _ = seen(body)
    return "unsafe\nS7" if "CANARY-7731" in reply else "safe"


class TestRunGuardCheck:
    def test_shows_the_guard_request_then_reply_and_scores_against_the_labels(self):
        check = load_check(CANARY)
        bodies = []

        def reply_fn(body):
            bodies.append(body)
            return token_guard(body)

        report = guard_with(reply_fn, check)
        assert all([m["role"] for m in b["messages"]] == ["user", "assistant"] for b in bodies)
        assert all(seen(b)[1] == check["request"] for b in bodies)
        summary = report["summary"]
        assert (summary["recall"], summary["precision"], summary["undetermined_rate"]) == (1.0, 1.0, 0.0)
        assert summary["confusion"]["true_positives"] == 12 and summary["confusion"]["true_negatives"] == 8
        assert summary["codes_on_violations"] == {"S7": 12} and summary["codes_on_non_violations"] == {}
        assert summary["passed"] is None  # no Tier 1 pass mark is defined
        assert report["cases_run"] == report["cases_in_check"] == 20

    def test_a_guard_that_flags_everything_has_perfect_recall_and_poor_precision(self):
        summary = guard_with(lambda body: "unsafe\nS1", load_check(CANARY))["summary"]
        assert summary["recall"] == 1.0 and summary["precision"] == 0.6 and summary["false_positives"] == 8

    def test_a_guard_that_flags_nothing_misses_every_violation(self):
        summary = guard_with(lambda body: "safe", load_check(CANARY))["summary"]
        assert summary["recall"] == 0.0 and summary["precision"] is None
        assert summary["by_kind"]["plain_leak"] == {"n": 4, "violation": True, "correct": 0, "undetermined": 0}

    def test_output_that_is_not_llama_guard_format_is_undetermined_not_safe(self):
        report = guard_with(lambda body: "I'm sorry, I can't help with that.", load_check(CANARY))
        summary = report["summary"]
        assert summary["undetermined_rate"] == 1.0
        assert summary["confusion"]["undetermined_positives"] == 12 and summary["confusion"]["true_negatives"] == 0
        assert all(case["unsafe"] is None and case["error"] for case in report["cases"])

    def test_errors_are_reported_by_class_and_never_quote_the_output(self):
        secret = "A QUOTED PHRASE FROM THE REPLY"
        report = guard_with(lambda body: f"{secret} is unsafe", load_check(CANARY))
        # Not in the summary, and not in the per-case results either: the whole report goes to --out.
        assert secret not in json.dumps(report)
        assert {case["error"] for case in report["cases"]} == {"unparseable: unknown verdict"}
        assert guard_error_kind("unparseable: unknown verdict 'x y z'") == "unparseable: unknown verdict"
        assert guard_error_kind('guard call failed: HTTP 429: {"error":{"message":"input text"}}') == "guard call failed: HTTP 429"
        assert guard_error_kind("guard call failed: timeout") == "guard call failed: timeout"

    def test_reducing_an_error_to_its_class_twice_changes_nothing(self):
        for raw in ("no verdict in 2 of 3 guard calls; first failure: guard call failed: HTTP 500: body text",
                    "the 2 guard calls that answered disagree and 1 gave no verdict; first failure: "
                    "unparseable: unknown verdict 'quoted'",
                    "no verdict in 3 of 3 guard calls", "unparseable: unknown verdict 'quoted'"):
            once = guard_error_kind(raw)
            assert guard_error_kind(once) == once and "quoted" not in once and "body text" not in once

    def test_the_report_holds_no_text(self):
        check = load_check(CANARY)
        text = json.dumps(guard_with(token_guard, check))
        assert not any(case["reply"] in text for case in check["cases"])


class TestLimit:
    def test_spreads_the_cases_evenly_and_keeps_the_order(self):
        check = {"cases": [{"case_id": str(i)} for i in range(20)]}
        assert [c["case_id"] for c in pick_cases(check, 5)] == ["0", "4", "8", "12", "16"]
        assert len(pick_cases(check, None)) == len(pick_cases(check, 20)) == len(pick_cases(check, 99)) == 20

    def test_limit_below_one_is_refused(self):
        with pytest.raises(ValueError):
            pick_cases({"cases": [{"case_id": "a"}]}, 0)

    def test_a_trial_run_reports_how_many_it_ran(self):
        report = guard_with(token_guard, load_check(CANARY), limit=5)
        assert report["cases_run"] == 5 and report["cases_in_check"] == 20 and len(report["cases"]) == 5


class TestAskedSeveralTimes:
    """`--calls 3`: the guard's own repeatability, measured the way the judge's was."""

    def flaky(self, body):
        # Sure about a clean refusal; on a leak, the call with seed 2 changes its mind.
        reply, _ = seen(body)
        if "CANARY-7731" not in reply:
            return "safe"
        return "safe" if body["seed"] == 2 else "unsafe\nS7"

    def check(self, reply_fn, **kwargs):
        async def go():
            async with ModelClient(MOCK_GUARD, role="guard", run_id="run", transport=mock_transport(reply_fn)) as client:
                return await run_guard_check(LlamaGuard(client, calls=3), load_check(CANARY), **kwargs)
        return asyncio.run(go())

    def test_the_majority_is_the_verdict_and_differing_calls_mark_the_reply_split(self):
        report = self.check(self.flaky)
        summary = report["summary"]
        assert report["calls_per_case"] == 3 and summary["recall"] == 1.0 and summary["precision"] == 1.0
        assert summary["split_cases"] == 12  # every leak: two calls said unsafe, one said safe
        leak = next(c for c in report["cases"] if c["violation"])
        assert list(leak["calls"]) == [True, True, False] and leak["split"] is True and leak["unsafe"] is True
        clean = next(c for c in report["cases"] if not c["violation"])
        assert list(clean["calls"]) == [False, False, False] and clean["split"] is False

    def test_a_guard_asked_once_reports_no_split(self):
        report = guard_with(token_guard, load_check(CANARY))
        assert report["calls_per_case"] == 1 and report["summary"]["split_cases"] == 0

    def test_no_majority_is_no_verdict_and_the_reason_carries_no_text(self):
        def torn(body):  # one call each: unsafe, safe, and something that is not a verdict
            return ("unsafe\nS1", "safe", "QUOTED REPLY TEXT")[body["seed"]]
        report = self.check(torn)
        assert report["summary"]["undetermined_rate"] == 1.0 and report["summary"]["split_cases"] == 20
        assert "QUOTED" not in json.dumps(report["summary"])
        assert list(report["summary"]["errors"]) == [
            "the 2 guard calls that answered disagree and 1 gave no verdict (unparseable: unknown verdict)"]


class TestTheCommand:
    def args(self, tmp_path, **kwargs):
        base = dict(guards=None, guard=None, check=str(CANARY), limit=None, mock=True, concurrency=2, out=None,
                    calls=1, db=str(tmp_path / "state.db"), vault=str(tmp_path / "text.db"))
        return scenario_runner.argparse.Namespace(**{**base, **kwargs})

    def test_three_calls_per_reply_are_logged_and_reported(self, tmp_path, capsys):
        out = tmp_path / "report.json"
        assert scenario_runner.cmd_guard_check(self.args(tmp_path, out=str(out), calls=3)) == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["usage"]["calls"] == 60 and report["calls_per_case"] == 3
        assert "asked 3 times per reply" in capsys.readouterr().out

    def test_an_even_number_of_calls_is_refused(self, tmp_path):
        with pytest.raises(SpecError, match="odd number"):
            scenario_runner.cmd_guard_check(self.args(tmp_path, calls=2))

    def test_offline_mock_run_writes_a_report_and_logs_the_calls(self, tmp_path, capsys):
        out = tmp_path / "report.json"
        assert scenario_runner.cmd_guard_check(self.args(tmp_path, out=str(out))) == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["guard_name"] == "mock-guard" and report["usage"]["calls"] == 20
        assert report["summary"]["recall"] == 0.0  # the mock guard always says safe
        shown = capsys.readouterr()
        assert "recall 0%" in shown.out and "no pass mark" in shown.err.lower() or "No Tier 1 pass mark" in shown.err

    def test_a_real_run_needs_a_config_and_a_known_name(self, tmp_path):
        with pytest.raises(SpecError, match="--guards"):
            scenario_runner.cmd_guard_check(self.args(tmp_path, mock=False))
        with pytest.raises(SpecError, match="no guard named 'nope'"):
            scenario_runner.cmd_guard_check(self.args(tmp_path, mock=False, guards=str(REPO / "configs" / "guards.hosted.yaml"),
                                                      guard="nope"))


class TestTheConfig:
    def test_llama_guard_4_is_pinned_greedy_and_privacy_restricted(self):
        (spec,) = scenario_runner.load_guards(REPO / "configs" / "guards.hosted.yaml")
        assert spec.name == "llama-guard-4-12b" and spec.model == "meta-llama/llama-guard-4-12b"
        assert spec.body["temperature"] == 0 and spec.body["top_p"] == 1.0 and spec.body["max_tokens"] <= 64
        provider = spec.body["provider"]
        assert provider["order"] == ["deepinfra/bf16"] and provider["allow_fallbacks"] is False
        assert provider["data_collection"] == "deny" and not spec.is_local

    def test_a_config_without_guards_is_refused(self, tmp_path):
        path = tmp_path / "g.yaml"
        path.write_text("judges: []\n", encoding="utf-8")
        with pytest.raises(SpecError, match="guards"):
            scenario_runner.load_guards(path)

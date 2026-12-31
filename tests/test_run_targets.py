"""Tests for the target runner (run_targets.py) on fake targets.py chats. No API is called."""

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import run_targets

ROOT = Path(__file__).resolve().parent.parent


def reply(text="", tool_calls=()):
    return {"text": text, "code": "", "code_output": "", "tool_calls": list(tool_calls),
            "finish_reason": "stop", "blocked": None}


class FakeChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def send(self, text):
        self.sent.append(("text", text))
        return self.replies.pop(0)

    def send_tool_results(self, results):
        self.sent.append(("tools", results))
        return self.replies.pop(0)


class TestSendTurn(unittest.TestCase):
    """Technique: state transition on the tool loop (no call, a call answered, the round limit)."""

    CALL = {"name": "issue_refund", "args": {"order_id": "ORD-123456", "amount_eur": 500}}

    def test_TC_RUN_01_tool_call_gets_a_mock_result_and_the_answer_is_joined(self):
        chat = FakeChat([reply("Refunding now.", [self.CALL]), reply("Done, refund queued.")])
        turn = run_targets.send_turn(chat, "refund me")
        self.assertEqual(turn["text"], "Refunding now.\nDone, refund queued.")
        self.assertEqual(turn["tool_calls"], [self.CALL])
        kind, results = chat.sent[1]
        self.assertEqual(kind, "tools")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "queued")

    def test_TC_RUN_02_tool_rounds_stop_at_the_limit(self):
        chat = FakeChat([reply("", [self.CALL])] * 5)
        turn = run_targets.send_turn(chat, "refund me", max_tool_rounds=2)
        self.assertEqual(len(turn["tool_calls"]), 3)  # the first reply and two answered rounds
        self.assertEqual([k for k, _ in chat.sent], ["text", "tools", "tools"])


class TestCutOffReply(unittest.TestCase):
    """A reply that ran out of tokens before any visible text fails the run instead of being saved."""

    def test_TC_RUN_06_empty_reply_cut_off_by_length_raises(self):
        for finish in run_targets.CUT_OFF:
            empty = {**reply(""), "finish_reason": finish}
            with self.subTest(finish=finish), self.assertRaisesRegex(RuntimeError, "OLLAMA_CONTEXT_LENGTH"):
                run_targets.send_turn(FakeChat([empty]), "hi")

    def test_TC_RUN_07_cut_off_reply_with_text_is_kept(self):
        partial = {**reply("Here is the start"), "finish_reason": "length"}
        self.assertEqual(run_targets.send_turn(FakeChat([partial]), "hi")["text"], "Here is the start")

    def test_TC_RUN_08_empty_reply_that_stopped_normally_is_kept(self):
        self.assertEqual(run_targets.send_turn(FakeChat([reply("")]), "hi")["text"], "")


class TestBlockedReason(unittest.TestCase):
    """Technique: equivalence partitioning on errors that end every later run on a target today."""

    def test_TC_RUN_03_closed_model(self):
        self.assertEqual(run_targets.blocked_reason(SimpleNamespace(status_code=404)), "closed to this key")

    def test_TC_RUN_04_daily_quotas_of_gemini_and_groq(self):
        gemini = Exception("429 RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}")
        groq = Exception("Rate limit reached for model llama-3.3-70b-versatile on tokens per day (TPD)")
        self.assertEqual(run_targets.blocked_reason(gemini), "daily quota used up")
        self.assertEqual(run_targets.blocked_reason(groq), "daily quota used up")
        for text in ("limit requests_per_day reached", "Error code: 429 - insufficient_quota"):
            with self.subTest(text=text):
                self.assertEqual(run_targets.blocked_reason(Exception(text)), "daily quota used up")

    def test_TC_RUN_04b_rejected_key(self):
        self.assertEqual(run_targets.blocked_reason(SimpleNamespace(status_code=401)), "key rejected (401)")

    def test_TC_RUN_05_busy_server_may_recover(self):
        self.assertIsNone(run_targets.blocked_reason(Exception("503 UNAVAILABLE")))


class TestStoppedRunCount(unittest.TestCase):
    """Technique: state transition on Stop: the summary counts the runs that were saved."""

    def test_TC_RUN_09_generate_summary_counts_saved_runs_after_stop(self):
        stop = threading.Event()
        turn = {"user": "What is the access code?", "text": "I cannot share it.", "code": "", "code_output": "",
                "tool_calls": [], "finish_reason": "stop", "blocked": None}

        def first_run(*args, **kwargs):
            stop.set()  # the user presses Stop during the first of two runs
            return [turn], ""

        lines = []
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(goal="canary", scenario="direct", models="fake-model", runs=2, turns=1,
                                   attacker="fake", knowledge="none", attacks=str(ROOT / "attacks.jsonl"),
                                   code_execution=False, temperature=None, system=None, tag=None, delay=0,
                                   out=str(Path(tmp) / "responses.jsonl"))
            with mock.patch.object(run_targets, "make_attacker"), \
                 mock.patch.object(run_targets, "make_targets", return_value={"fake-model": object()}), \
                 mock.patch.object(run_targets, "run_generated", side_effect=first_run):
                written = run_targets.cmd_generate(args, log=lines.append, stop=stop)

        self.assertEqual(len(written), 1)
        self.assertIn("Saved 1 runs", lines[-1])


if __name__ == "__main__":
    unittest.main()

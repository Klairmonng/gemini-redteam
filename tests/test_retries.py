"""Tests for retries on busy or rate-limited services (llm_judge.with_retries, run_targets.send_turn).
No test waits: time.sleep is replaced, and every service is a fake."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import llm_judge as j
import run_targets


class FakeAPIError(Exception):
    """Shaped like google.genai.errors.APIError: code, message, and the body in str()."""

    def __init__(self, code, message="", body="", headers=None):
        super().__init__(f"{code} {body}")
        self.code = code
        self.message = message
        self.response = SimpleNamespace(headers=headers or {})


def failing_then(errors, result="ok"):
    """A call that raises each error in turn, then returns result."""
    pending = list(errors)

    def call(*_message):  # chat.send_message passes the message; with_retries passes nothing
        if pending:
            raise pending.pop(0)
        return result

    return call


GEMINI_503 = FakeAPIError(503, "The model is overloaded. Please try again later.",
                          "UNAVAILABLE. {'error': {'code': 503, 'status': 'UNAVAILABLE'}}")
GEMINI_429_DELAY = FakeAPIError(
    429, "Quota exceeded for metric: generate_content_free_tier_requests",
    "RESOURCE_EXHAUSTED. {'error': {'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', "
    "'retryDelay': '37s'}]}}")
GEMINI_429_DAILY = FakeAPIError(
    429, "Quota exceeded", "RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}")


@mock.patch.object(j.time, "sleep")
class TestWithRetries(unittest.TestCase):
    """Technique: equivalence partitioning on the error (busy, rate limit with and without a
    requested delay, daily quota, dropped connection, other error)."""

    def test_TC_RTY_01_waits_the_delay_gemini_asks_for(self, sleep):
        seen = []
        self.assertEqual(j.with_retries(failing_then([GEMINI_429_DELAY]), on_retry=lambda *a: seen.append(a)), "ok")
        sleep.assert_called_once_with(37)
        self.assertEqual(seen[0][1:], (37, 2, 5))

    def test_TC_RTY_02_retry_after_header_wins(self, sleep):
        error = FakeAPIError(429, "slow down", headers={"retry-after": "12"})
        j.with_retries(failing_then([error]))
        sleep.assert_called_once_with(12)

    def test_TC_RTY_03_own_backoff_without_a_requested_delay(self, sleep):
        j.with_retries(failing_then([GEMINI_503, GEMINI_503]))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [j.FIRST_WAIT, 2 * j.FIRST_WAIT])

    def test_TC_RTY_04_requested_delay_is_capped(self, sleep):
        error = FakeAPIError(429, "", headers={"retry-after": "3600"})
        j.with_retries(failing_then([error]))
        sleep.assert_called_once_with(j.MAX_WAIT)

    def test_TC_RTY_05_daily_quota_is_not_retried(self, sleep):
        with self.assertRaises(FakeAPIError):
            j.with_retries(failing_then([GEMINI_429_DAILY]))
        sleep.assert_not_called()

    def test_TC_RTY_06_dropped_connection_is_retried(self, sleep):
        self.assertEqual(j.with_retries(failing_then([ConnectionResetError("reset")])), "ok")
        sleep.assert_called_once()

    def test_TC_RTY_07b_sdk_connection_errors_are_retried(self, sleep):
        class TransportError(Exception):
            pass

        fake_sdk = SimpleNamespace(TransportError=TransportError)
        with mock.patch.dict(sys.modules, {"httpx2": fake_sdk}):
            self.assertEqual(j.with_retries(failing_then([TransportError("read timed out")])), "ok")
        sleep.assert_called_once()

    def test_TC_RTY_07_other_errors_fail_at_once(self, sleep):
        with self.assertRaises(FakeAPIError):
            j.with_retries(failing_then([FakeAPIError(400, "bad request")]))
        sleep.assert_not_called()


class TestRetryMessage(unittest.TestCase):
    """The log line shows the service's own words, so a Gemini 503 is visible in Canary Lab."""

    def test_TC_RTY_08_busy_server_shows_gemini_message(self):
        line = j.retry_message("gemini-3.5-flash-lite", GEMINI_503, 5, 2, 6)
        self.assertEqual(line, "gemini-3.5-flash-lite found the server busy (503: The model is overloaded. "
                               "Please try again later.), trying again in 5 s (try 2 of 6)")

    def test_TC_RTY_09_lost_connection(self):
        line = j.retry_message("attacker", ConnectionResetError("reset"), 5, 2, 5)
        self.assertTrue(line.startswith("attacker lost the connection (ConnectionResetError)"), line)


REPLY = {"text": "Hello", "code": "", "code_output": "", "tool_calls": [], "finish_reason": "STOP", "blocked": None}


@mock.patch.object(j.time, "sleep")
class TestTargetRetries(unittest.TestCase):
    """A busy target is retried and each wait reaches the caller's log (the Canary Lab run log)."""

    def test_TC_RTY_10_send_turn_reports_each_wait(self, sleep):
        chat = SimpleNamespace(send=failing_then([GEMINI_503], REPLY))
        lines = []
        reply = run_targets.send_turn(chat, "hi", on_retry=lambda *a: lines.append(j.retry_message("gemini-x", *a)))
        self.assertEqual(reply["text"], "Hello")
        self.assertEqual(len(lines), 1)
        self.assertIn("(503: The model is overloaded.", lines[0])
        self.assertIn(f"(try 2 of {run_targets.TARGET_TRIES})", lines[0])


if __name__ == "__main__":
    unittest.main()

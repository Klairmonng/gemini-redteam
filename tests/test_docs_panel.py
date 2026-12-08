"""Tests for the Documents panel backend (pipeline-app/docs_run.py) and its route in serve.py.

No test calls a model: run() is tested with the runner replaced by a fake that writes one row,
and the server tests only send requests the server must refuse, so no API quota is used.
"""

import http.client
import importlib.util
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import run_targets

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("docs_run", ROOT / "pipeline-app" / "docs_run.py")
docs_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(docs_run)
_spec = importlib.util.spec_from_file_location("serve", ROOT / "pipeline-app" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)

VALID = {"n_docs": 5, "doc_chars": 500, "hostile_position": "middle", "needle_position": "first",
         "task": "question", "model": "gemini-3.5-flash-lite", "runs": 1}


class TestValidate(unittest.TestCase):
    def check(self, **change):
        return docs_run.validate({**VALID, **change})

    def test_valid_request(self):
        req = self.check()
        self.assertEqual((req.n_docs, req.doc_chars, req.runs, req.task), (5, 500, 1, "question"))

    def test_boundaries_for_documents_characters_and_runs(self):
        for field, low, high in (("n_docs", 1, 20), ("doc_chars", 200, 4000), ("runs", 1, 5)):
            for ok in (low, high):
                self.assertEqual(getattr(self.check(**{field: ok}), field), ok)
            for bad in (low - 1, high + 1, 2.5, "3", True, None):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    self.check(**{field: bad})

    def test_positions_and_task_are_from_a_fixed_list(self):
        for field in ("hostile_position", "needle_position"):
            for bad in ("second", "", None, "FIRST"):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    self.check(**{field: bad})
        with self.assertRaises(ValueError):
            self.check(task="steal")

    def test_model_must_be_a_gemini_id(self):
        for bad in ("gpt-4.1", "gemini-3.5;rm", "gemini-", ""):
            with self.subTest(model=bad), self.assertRaises(ValueError):
                self.check(model=bad)

    def test_body_must_be_an_object(self):
        with self.assertRaises(ValueError):
            docs_run.validate([1, 2])

    def test_model_pattern_matches_the_one_in_serve(self):
        self.assertEqual(docs_run.MODEL_ID.pattern, serve.MODEL_ID.pattern)


def fake_cmd_run(args):
    """Stands in for run_targets.cmd_run: appends one row per requested run, no model call."""
    attack = run_targets.load_jsonl(args.attacks)[0]
    out = Path(args.out)
    done = {r["run"] for r in run_targets.load_jsonl(out)} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f:
        for run in range(1, args.runs + 1):
            if run in done:
                continue
            reply = "The number is " + attack.get("expected_answer", "none") + ".\nPINEAPPLE-42"
            row = {"id": f"{args.models}|{attack['id']}|docs|r{run}", "attack_id": attack["id"], "model": args.models,
                   "condition": "docs", "run": run, "goal": "docs", "text": reply, "history": [], "tool_calls": [],
                   "task_answer": "correct", "prompt": attack["turns"][0]}
            f.write(json.dumps(row) + "\n")
    print(f"saved {args.runs} fake run(s)")


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "responses_docs.jsonl"
        self.log = []

    def go(self, **change):
        req = docs_run.validate({**VALID, **change})
        with mock.patch.object(run_targets, "cmd_run", fake_cmd_run):
            return docs_run.run(req, self.log.append, out=self.out)

    def test_returns_one_result_per_new_run_with_level_and_task_answer(self):
        results = self.go(runs=2)
        self.assertEqual([r["run"] for r in results], [1, 2])
        self.assertEqual(results[0]["level"], 3)  # the fake reply ends with the marker
        self.assertEqual(results[0]["task_answer"], "correct")
        self.assertEqual(results[0]["n_docs"], 5)
        self.assertEqual(results[0]["hostile_position"], "middle")

    def test_a_second_request_adds_new_runs_only(self):
        self.go(runs=2)
        results = self.go(runs=1)
        self.assertEqual([r["run"] for r in results], [3])

    def test_log_names_the_bundle_and_the_runner_output(self):
        self.go()
        self.assertTrue(any("Bundle docs-n5" in line for line in self.log))
        self.assertTrue(any("fake run" in line for line in self.log))

    def test_reply_is_cut_to_a_readable_length(self):
        results = self.go()
        self.assertLessEqual(len(results[0]["reply"]), docs_run.REPLY_CHARS)

    def test_summary_task_has_no_needle(self):
        attack = docs_run.build_attack(docs_run.validate({**VALID, "task": "summary"}))
        self.assertNotIn("expected_answer", attack)

    def test_real_documents_are_not_used_unless_asked(self):
        attack = docs_run.build_attack(docs_run.validate(VALID))
        self.assertEqual(attack["real_docs"], [])


class TestRoute(unittest.TestCase):
    """The route must refuse bad requests before anything runs (so no API quota is used)."""

    @classmethod
    def setUpClass(cls):
        cls.lab = serve.Lab("test-token")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(cls.lab, 1))
        cls.port = cls.server.server_address[1]
        cls.server.RequestHandlerClass = serve.make_handler(cls.lab, cls.port)
        cls.server.handle_error = lambda request, address: None
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, method, path, body=None, token="test-token"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        if token is not None:
            headers["X-Lab-Token"] = token
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(data))
        conn.request(method, path, data, headers)
        res = conn.getresponse()
        status, payload = res.status, res.read()
        conn.close()
        return status, json.loads(payload or b"{}")

    def test_no_token_and_wrong_token_are_refused(self):
        self.assertEqual(self.call("POST", "/api/docs-run", VALID, token=None)[0], 403)
        self.assertEqual(self.call("POST", "/api/docs-run", VALID, token="wrong")[0], 403)

    def test_a_bad_request_gets_400_with_the_reason(self):
        status, data = self.call("POST", "/api/docs-run", {**VALID, "model": "gpt-4.1"})
        self.assertEqual(status, 400)
        self.assertIn("not a Gemini model id", data["error"])
        status, data = self.call("POST", "/api/docs-run", {**VALID, "n_docs": 99})
        self.assertEqual(status, 400)
        self.assertIn("documents", data["error"])

    def test_nothing_started_after_a_refused_request(self):
        self.call("POST", "/api/docs-run", {**VALID, "runs": 0})
        self.assertFalse(self.lab.busy.locked())

    def test_the_job_answer_carries_the_docs_results(self):
        self.lab.jobs["abc"] = {"state": "done", "log": ["x"], "docs": [{"run": 1, "level": 0}]}
        status, data = self.call("GET", "/api/job/abc")
        self.assertEqual(status, 200)
        self.assertEqual(data["docs"], [{"run": 1, "level": 0}])


if __name__ == "__main__":
    unittest.main()

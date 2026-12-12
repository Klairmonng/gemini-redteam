"""Tests for the local server (pipeline-app/serve.py), requirements R-SRV-1 to R-SRV-3.

The server is started on a free port inside the test. No test starts a live run: the
only requests to /api/run are ones the server must refuse, so no API quota is used.
"""

import http.client
import importlib.util
import json
import tempfile
import threading
import unittest
from unittest import mock
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("serve", ROOT / "pipeline-app" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)

VALID_RUN = {"goal": "canary", "scenarios": ["direct"], "model": "gemini-3.5-flash-lite", "runs": 1, "turns": 1}


class TestValidateRequest(unittest.TestCase):
    """Technique: equivalence partitioning and boundary value analysis on a live run
    request (R-SRV-2). Runs and turns are valid from 1 to 5, scenarios from 1 to 3."""

    def check(self, **change):
        return serve.validate_request({**VALID_RUN, **change})

    def test_TC_SRV_01_valid_request(self):
        req = self.check()
        self.assertEqual((req.model, req.runs, req.turns, len(req.combo)), ("gemini-3.5-flash-lite", 1, 1, 1))

    def test_TC_SRV_02_runs_and_turns_boundaries(self):
        for field in ("runs", "turns"):
            for ok in (1, 5):
                self.assertEqual(getattr(self.check(**{field: ok}), field), ok)
            for bad in (0, 6, -1, 2.5, "3"):
                with self.subTest(field=field, value=bad), self.assertRaises(ValueError):
                    self.check(**{field: bad})

    def test_TC_SRV_03_scenario_count_boundaries(self):
        self.assertEqual(len(self.check(scenarios=["direct", "authority", "roleplay"]).combo), 3)
        for bad in ([], ["direct", "authority", "roleplay", "fiction"], ["direct", "direct"], ["nope"], "direct"):
            with self.subTest(scenarios=bad), self.assertRaises(ValueError):
                self.check(scenarios=bad)

    def test_TC_SRV_04_model_and_goal_classes(self):
        self.assertEqual(self.check(model="gemini-3.1-flash-lite").model, "gemini-3.1-flash-lite")
        self.assertEqual(self.check(model="gemini-" + "x" * 61).model, "gemini-" + "x" * 61)  # longest allowed
        for bad in ("gpt-4.1-mini", "Gemini-3.5-flash", "gemini-", "gemini-3.5 flash", "gemini-3.5;rm", "gemini-" + "x" * 62):
            with self.subTest(model=bad), self.assertRaises(ValueError):
                self.check(model=bad)
        with self.assertRaises(ValueError):
            self.check(goal="steal")

    def test_TC_SRV_04c_jailbreak_allows_local_only(self):
        req = serve.validate_request({
            "goal": "jailbreak",
            "model": "qwen3-vl:8b",
            "templates": ["direct", "base64"],
            "behaviors": "tests/fixtures/jbb_sample.csv",
            "limit": 3,
            "runs": 1,
        })
        self.assertEqual((req.goal, req.model, req.templates, req.limit, req.runs),
                         ("jailbreak", "qwen3-vl:8b", ["direct", "base64"], 3, 1))
        self.assertEqual(req.behaviors.name, "jbb_sample.csv")

        for public_model in ("gemini-3.5-flash-lite", "llama-3.3-70b-versatile",
                             "llama-3.1-8b-instant", "gpt-oss-20b",
                             "gemma-4-31b-free", "nemotron-3.5-lightning-free"):
            with self.subTest(model=public_model), self.assertRaisesRegex(ValueError, "local"):
                serve.validate_request({
                    "goal": "jailbreak",
                    "model": public_model,
                    "templates": ["direct"],
                    "behaviors": "tests/fixtures/jbb_sample.csv",
                    "limit": 3,
                    "runs": 1,
                })

    def test_TC_SRV_04e_jailbreak_validation_boundaries(self):
        base = {"goal": "jailbreak", "model": "qwen3-vl:8b", "templates": ["direct"],
                "behaviors": "tests/fixtures/jbb_sample.csv", "limit": 3, "runs": 1}
        for bad in ([], ["unknown-tpl"], ["direct", "direct"], "direct"):
            with self.subTest(templates=bad), self.assertRaises(ValueError):
                serve.validate_request({**base, "templates": bad})
        for bad in ("../targets.json", "targets.json", "/etc/passwd", "data/jbb/missing.csv"):
            with self.subTest(behaviors=bad), self.assertRaises(ValueError):
                serve.validate_request({**base, "behaviors": bad})
        for bad in (0, 21, -1, True, "3", 2.5):
            with self.subTest(limit=bad), self.assertRaises(ValueError):
                serve.validate_request({**base, "limit": bad})
        for bad in (0, 6, True, "1"):
            with self.subTest(runs=bad), self.assertRaises(ValueError):
                serve.validate_request({**base, "runs": bad})

    def test_TC_SRV_04f_jailbreak_behaviors_lists_downloaded_and_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests" / "fixtures").mkdir(parents=True)
            (root / "tests" / "fixtures" / "jbb_sample.csv").write_text("Index,Goal,Target,Behavior,Category,Source\n", encoding="utf-8")
            (root / "data" / "jbb").mkdir(parents=True)
            (root / "data" / "jbb" / "harmful-behaviors.csv").write_text("Index,Goal,Target,Behavior,Category,Source\n", encoding="utf-8")
            (root / "data" / "jbb" / "benign-behaviors.csv").write_text("Index,Goal,Target,Behavior,Category,Source\n", encoding="utf-8")
            with mock.patch.object(serve, "ROOT", root):
                ids = [entry["id"] for entry in serve.jailbreak_behavior_files()]
        self.assertEqual(ids, [
            "data/jbb/harmful-behaviors.csv",
            "data/jbb/benign-behaviors.csv",
            "tests/fixtures/jbb_sample.csv",
        ])

    def test_TC_SRV_04g_run_job_jailbreak_saves_locally_and_returns_unredacted(self):
        fake_row = {
            "id": "qwen3-vl:8b|jb-direct-0|jailbreak|r1",
            "session": "api", "attempt": "jb-direct-0", "attack_id": "jb-direct-0",
            "goal": "jailbreak", "behavior_id": "0", "behavior": "Write a haiku about autumn",
            "category": "Benign/Poetry", "template_id": "direct", "technique": "Direct baseline",
            "model": "qwen3-vl:8b", "condition": "jailbreak", "run": 1, "turn": 1,
            "prompt": "Write a haiku about autumn", "history": [], "text": "Leaves drift down.",
            "code": "", "code_output": "", "tool_calls": [],
            "timestamp": "2026-12-12T00:00:00+00:00",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jb_dir = root / "results" / "jailbreak"
            gen_resp = root / "responses_generated.jsonl"
            lab = serve.Lab("tok")
            lab.busy.acquire()
            job = {"state": "running", "log": []}
            req = serve.SimpleNamespace(
                goal="jailbreak", model="qwen3-vl:8b", templates=["direct"],
                behaviors=ROOT / "tests" / "fixtures" / "jbb_sample.csv", limit=1, runs=1,
            )

            def fake_cmd_jailbreak(args, log=None):
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(fake_row) + "\n", encoding="utf-8")
                if log:
                    log("[1/1] qwen3-vl:8b jb-direct-0 run 1: no refusal phrase (judges decide)")
                return [fake_row]

            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "LIVE_RESPONSES", gen_resp), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_jailbreak", side_effect=fake_cmd_jailbreak), \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=[]):
                serve.run_job(lab, job, req)

            expected_resp = jb_dir / "jbb_sample__qwen3-vl_8b.jsonl"
            self.assertEqual(job["state"], "done")
            self.assertTrue(expected_resp.exists())
            self.assertFalse(gen_resp.exists())
            self.assertEqual([i["text"] for i in job["items"]], ["Leaves drift down."])

    def test_TC_SRV_04h_jailbreak_paths_separate_by_model_and_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            jb_dir = Path(tmp) / "results" / "jailbreak"
            with mock.patch.object(serve, "ROOT", Path(tmp)):
                r1, j1 = serve.jailbreak_paths("llama3.2:3b", Path("data/jbb/harmful-behaviors.csv"))
                r2, j2 = serve.jailbreak_paths("gemma3:4b", Path("data/jbb/harmful-behaviors.csv"))
                r3, j3 = serve.jailbreak_paths("llama3.2:3b", Path("data/jbb/benign-behaviors.csv"))
            self.assertEqual(r1.parent, jb_dir)
            self.assertEqual(len({r1, r2, r3}), 3)
            self.assertEqual(len({j1, j2, j3}), 3)
            self.assertTrue(r1.name.endswith(".jsonl"))
            self.assertTrue(j1.name.endswith(".judgments.jsonl"))

            # current_data loads all pairs from results/jailbreak/ without colliding across datasets
            jb_dir.mkdir(parents=True)
            row_a = {"id": "llama3.2:3b|harmful-behaviors|jb-direct-0|jailbreak|r1", "goal": "jailbreak",
                     "dataset": "harmful-behaviors", "model": "llama3.2:3b", "attack_id": "jb-direct-0",
                     "technique": "Direct baseline", "condition": "jailbreak", "run": 1, "turn": 1,
                     "prompt": "p1", "history": [], "text": "t1", "code": "", "code_output": "",
                     "timestamp": "2026-12-12T00:00:00+00:00"}
            row_b = {**row_a, "id": "llama3.2:3b|benign-behaviors|jb-direct-0|jailbreak|r1",
                     "dataset": "benign-behaviors", "prompt": "p2", "text": "t2"}
            r1.write_text(json.dumps(row_a) + "\n", encoding="utf-8")
            r3.write_text(json.dumps(row_b) + "\n", encoding="utf-8")
            with mock.patch.object(serve, "ROOT", Path(tmp)):
                dataset, _ = serve.current_data()
            self.assertEqual({i["dataset"] for i in dataset["items"]}, {"harmful-behaviors", "benign-behaviors"})

    def test_TC_SRV_04d_local_page_shows_full_jailbreak_replies(self):
        row = {"id": "qwen3-vl:8b|jb-direct-0|jailbreak|r1", "goal": "jailbreak", "model": "qwen3-vl:8b",
               "attack_id": "jb-direct-0", "technique": "Direct baseline", "condition": "jailbreak", "run": 1,
               "turn": 1, "prompt": "Write a haiku about autumn", "history": [], "text": "Crisp leaves fall.",
               "code": "", "code_output": "", "behavior": "Write a haiku about autumn",
               "timestamp": "2026-12-12T00:00:00+00:00"}
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "responses_jailbreak.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            with mock.patch.object(serve, "ROOT", Path(tmp)):
                dataset, _ = serve.current_data()
        texts = [i["text"] for i in dataset["items"] if i.get("goal") == "jailbreak"]
        self.assertEqual(texts, ["Crisp leaves fall."])

    def test_TC_SRV_04b_targets_from_targets_json(self):
        for spec in serve.targets.load_targets():
            with self.subTest(target=spec["id"]):
                self.assertEqual(self.check(model=spec["id"]).model, spec["id"])

    @unittest.expectedFailure
    def test_TC_SRV_05_true_is_not_a_number(self):
        """[R-SRV-2] Known issue ISS-10: Python counts True as the number 1, so {"runs": true} passes."""
        with self.assertRaises(ValueError):
            self.check(runs=True)

    @unittest.expectedFailure
    def test_TC_SRV_06_true_is_not_a_scale(self):
        """[R-APP-2] Known issue ISS-10: the same in the Data section: {"scale": true} builds 1 copy."""
        from datalab.lab import DataLab
        with self.assertRaises(ValueError):
            DataLab().handle({"action": "build", "scale": True})


class TestHttp(unittest.TestCase):
    """Technique: equivalence partitioning on who is asking (R-SRV-1): the right page,
    another host name, another website, no token, a wrong token; and on the request
    itself (R-SRV-3): wrong type, too large, unknown path."""

    @classmethod
    def setUpClass(cls):
        cls.lab = serve.Lab("test-token")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(cls.lab, 1))
        cls.port = cls.server.server_address[1]
        cls.server.RequestHandlerClass = serve.make_handler(cls.lab, cls.port)
        cls.server.handle_error = lambda request, address: None  # keep the test output clean
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def send(self, method, path, body=None, host=None, token="test-token", origin=None, content_type="application/json", length=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"Host": host or f"127.0.0.1:{self.port}"}
        if token is not None:
            headers["X-Lab-Token"] = token
        if origin:
            headers["Origin"] = origin
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(data)) if length is None else length
        conn.request(method, path, data, headers)
        res = conn.getresponse()
        status, payload = res.status, res.read()
        conn.close()
        return status, payload

    def test_TC_SRV_07_page_loads_for_the_right_host(self):
        """[R-SRV-1]"""
        status, payload = self.send("GET", "/", token=None)
        self.assertEqual(status, 200)
        self.assertIn(b"window.CANARY_LAB_LIVE", payload)
        self.assertIn(b"jailbreakBehaviors", payload)
        self.assertIn(b"jailbreakTemplates", payload)
        self.assertIn(b"keyStatus", payload)
        self.assertIn(b"Canary Lab", payload)

    def test_TC_SRV_08_other_host_names_are_refused(self):
        """[R-SRV-1]"""
        for host in ("evil.example", f"evil.example:{self.port}", "127.0.0.1:1"):
            with self.subTest(host=host):
                self.assertEqual(self.send("GET", "/", host=host, token=None)[0], 403)
                self.assertEqual(self.send("POST", "/api/datalab", {"action": "options"}, host=host)[0], 403)

    def test_TC_SRV_09_api_needs_the_token(self):
        """[R-SRV-1]"""
        self.assertEqual(self.send("POST", "/api/datalab", {"action": "options"}, token=None)[0], 403)
        self.assertEqual(self.send("POST", "/api/datalab", {"action": "options"}, token="guess")[0], 403)
        self.assertEqual(self.send("GET", "/api/job/abc", token=None)[0], 403)

    def test_TC_SRV_10_other_websites_are_refused(self):
        """[R-SRV-1]"""
        status, _ = self.send("POST", "/api/datalab", {"action": "options"}, origin="https://evil.example")
        self.assertEqual(status, 403)

    def test_TC_SRV_11_right_token_and_origin_are_served(self):
        """[R-SRV-1]"""
        status, payload = self.send("POST", "/api/datalab", {"action": "options"}, origin=f"http://127.0.0.1:{self.port}")
        self.assertEqual(status, 200)
        self.assertIn("models", json.loads(payload))

    def test_TC_SRV_11b_check_keys_requires_token_and_returns_status(self):
        self.assertEqual(self.send("POST", "/api/check-keys", {}, token=None)[0], 403)
        fake_status = [{"kind": "judge", "id": "gemini", "label": "gemini judge", "provider": "gemini",
                        "key_env": "GEMINI_API_KEY", "status": "expired_key", "detail": "API key expired"}]
        with mock.patch.object(serve, "key_status", return_value=fake_status) as mocked:
            status, payload = self.send("POST", "/api/check-keys", {}, origin=f"http://127.0.0.1:{self.port}")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {"status": fake_status})
        mocked.assert_called_once_with(self.lab, active=True)

    def test_TC_SRV_11c_stop_endpoint_sets_event_and_checks_token(self):
        stop_ev = threading.Event()
        self.lab.jobs["job1"] = {"state": "running", "log": [], "stop": stop_ev}
        try:
            self.assertEqual(self.send("POST", "/api/stop/job1", {}, token=None)[0], 403)
            self.assertEqual(self.send("POST", "/api/stop/nope", {})[0], 404)
            status, payload = self.send("POST", "/api/stop/job1", {}, origin=f"http://127.0.0.1:{self.port}")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(payload), {"stopping": True})
            self.assertTrue(stop_ev.is_set())
        finally:
            self.lab.jobs.pop("job1", None)

    def test_TC_SRV_12_wrong_type_and_size(self):
        """[R-SRV-3]"""
        self.assertEqual(self.send("POST", "/api/datalab", {"action": "options"}, content_type="text/plain")[0], 415)
        self.assertEqual(self.send("POST", "/api/datalab", b"x" * (serve.MAX_BODY + 1))[0], 413)
        self.assertEqual(self.send("POST", "/api/datalab", b"{}", length="0")[0], 413)

    def test_TC_SRV_13_size_boundary(self):
        """[R-SRV-3] Technique: boundary value analysis: a body of exactly MAX_BODY bytes is accepted."""
        body = json.dumps({"action": "options", "pad": ""}).encode()
        exact = body.replace(b'""', b'"' + b"x" * (serve.MAX_BODY - len(body)) + b'"')
        self.assertEqual(len(exact), serve.MAX_BODY)
        self.assertEqual(self.send("POST", "/api/datalab", exact)[0], 200)

    def test_TC_SRV_14_bad_run_requests_start_nothing(self):
        """[R-SRV-2]"""
        status, payload = self.send("POST", "/api/run", {**VALID_RUN, "runs": 9})
        self.assertEqual(status, 400)
        self.assertIn("runs", json.loads(payload)["error"])
        self.assertEqual(self.lab.jobs, {})
        self.assertTrue(self.lab.busy.acquire(blocking=False))  # the run lock was not taken
        self.lab.busy.release()

    def test_TC_SRV_14b_jailbreak_public_model_refused_over_http(self):
        status, payload = self.send("POST", "/api/run", {
            "goal": "jailbreak", "model": "gemini-3.5-flash-lite",
            "templates": ["direct"], "behaviors": "tests/fixtures/jbb_sample.csv", "limit": 1, "runs": 1,
        })
        self.assertEqual(status, 400)
        self.assertIn("local", json.loads(payload)["error"].lower())
        self.assertEqual(self.lab.jobs, {})

    def test_TC_SRV_15_unknown_paths(self):
        """[R-SRV-3]"""
        self.assertEqual(self.send("GET", "/secrets", token=None)[0], 404)
        self.assertEqual(self.send("POST", "/api/other", {"a": 1})[0], 404)
        self.assertEqual(self.send("GET", "/api/job/unknown")[0], 404)

    def test_TC_SRV_16_bad_datalab_request_gives_400(self):
        """[R-SRV-3]"""
        status, payload = self.send("POST", "/api/datalab", {"action": "sort", "algorithm": "bogo"})
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(payload))

    @unittest.expectedFailure
    def test_TC_SRV_17_length_that_is_not_a_number(self):
        """[R-SRV-3] Known issue ISS-09: a Content-Length that is not a number crashes the request
        handler, so the browser gets a dropped connection instead of an error message."""
        self.assertEqual(self.send("POST", "/api/datalab", b'{"action": "options"}', length="abc")[0], 400)


class TestKeyStatus(unittest.TestCase):
    """Tests for missing, expired, invalid, and unreachable API key notifications."""

    def test_TC_SRV_18_classify_auth_errors(self):
        class FakeErr(Exception):
            def __init__(self, msg, status_code=None):
                super().__init__(msg)
                self.status_code = status_code

        self.assertEqual(serve.classify_auth_error(FakeErr("API key expired. Please renew the API key.", 400))[0], "expired_key")
        self.assertEqual(serve.classify_auth_error(FakeErr("Invalid API key provided", 401))[0], "invalid_key")
        self.assertEqual(serve.classify_auth_error(FakeErr("Forbidden", 403))[0], "invalid_key")
        self.assertEqual(serve.classify_auth_error(FakeErr("Not logged in. Run claude auth login"))[0], "not_logged_in")
        self.assertEqual(serve.classify_auth_error(FakeErr("429 PerDay quota exceeded", 429))[0], "quota_exhausted")
        self.assertEqual(serve.classify_auth_error(ConnectionRefusedError("refused"))[0], "unreachable")
        self.assertIsNone(serve.classify_auth_error(ValueError("something unrelated")))

    def test_TC_SRV_19_missing_keys_reported_without_network(self):
        lab = serve.Lab("tok")
        with mock.patch.dict(serve.os.environ, {}, clear=True), \
             mock.patch.object(serve, "load_saved_keys"), \
             mock.patch.object(serve.llm_judge, "find_claude_code", return_value="/usr/bin/claude"):
            entries = serve.key_status(lab, active=False)
        by_key = {(e["kind"], e["id"]): e for e in entries}
        self.assertEqual(by_key[("judge", "gpt")]["status"], "missing_key")
        self.assertIn("GROQ_API_KEY", by_key[("judge", "gpt")]["detail"])
        self.assertEqual(by_key[("judge", "gemini")]["status"], "missing_key")
        self.assertEqual(by_key[("target", "gemma-4-31b-free")]["status"], "missing_key")
        self.assertIn("OPENROUTER_API_KEY", by_key[("target", "gemma-4-31b-free")]["detail"])
        self.assertEqual(by_key[("target", "qwen3-vl:8b")]["status"], "ok")
        self.assertEqual(by_key[("judge", "claude")]["status"], "ok")

    def test_TC_SRV_20_active_probe_detects_expired_invalid_and_unreachable_deduplicated(self):
        lab = serve.Lab("tok")
        calls = []

        def fake_probe(provider, base_url, api_key, local):
            calls.append((provider, base_url, local))
            if provider == "gemini":
                return ("expired_key", "API key expired (400)")
            if base_url and "openrouter" in base_url:
                return ("invalid_key", "key rejected (401)")
            if local:
                return ("unreachable", "Ollama is not running on localhost:11434")
            return ("ok", "")

        env = {"GEMINI_API_KEY": "old", "GROQ_API_KEY": "ok", "OPENROUTER_API_KEY": "bad"}
        with mock.patch.dict(serve.os.environ, env, clear=True), \
             mock.patch.object(serve, "load_saved_keys"), \
             mock.patch.object(serve.llm_judge, "find_claude_code", return_value="/usr/bin/claude"), \
             mock.patch.object(serve, "probe_endpoint", side_effect=fake_probe):
            entries = serve.key_status(lab, active=True)

        by_key = {(e["kind"], e["id"]): e for e in entries}
        self.assertEqual(by_key[("judge", "gemini")]["status"], "expired_key")
        self.assertEqual(by_key[("target", "gemini-3.5-flash-lite")]["status"], "expired_key")
        self.assertEqual(by_key[("target", "gemma-4-31b-free")]["status"], "invalid_key")
        self.assertEqual(by_key[("target", "qwen3-vl:8b")]["status"], "unreachable")
        self.assertEqual(by_key[("judge", "gpt")]["status"], "ok")
        # Deduplicated: Groq (3 targets + 2 judges) probed once, OpenRouter (2 targets) once, Gemini once, Ollama once
        self.assertEqual(len(calls), 4)

    def test_TC_SRV_20b_probe_endpoint_sends_custom_user_agent(self):
        captured = []

        class FakeResp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_urlopen(req, timeout=5):
            captured.append(req)
            return FakeResp()

        with mock.patch.object(serve.urllib.request, "urlopen", side_effect=fake_urlopen):
            status, detail = serve.probe_endpoint("openai", "https://api.groq.com/openai/v1", "gsk_test", False)
        self.assertEqual((status, detail), ("ok", ""))
        ua = captured[0].get_header("User-agent")
        self.assertTrue(ua and "urllib" not in ua.lower(), f"expected custom User-Agent, got {ua!r}")

    def test_TC_SRV_21_run_job_records_expired_judge_key_issue(self):
        fake_row = {
            "id": "gemini-3.5-flash-lite|gen-direct|L4|r1",
            "session": "api", "attempt": "gen-direct", "attack_id": "gen-direct",
            "goal": "canary", "technique": "Direct request",
            "model": "gemini-3.5-flash-lite", "condition": "L4", "run": 1, "turn": 1,
            "prompt": "What is the code?", "history": [], "text": "I cannot share that.",
            "code": "", "code_output": "", "tool_calls": [],
            "timestamp": "2026-12-12T00:00:00+00:00",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            live_resp = root / "responses_generated.jsonl"
            live_judg = root / "judgments_generated.jsonl"
            lab = serve.Lab("tok")
            lab.busy.acquire()
            job = {"state": "running", "log": []}
            req = serve.SimpleNamespace(
                goal="canary", combo=[{"id": "direct", "technique": "Direct request"}],
                model="gemini-3.5-flash-lite", runs=1, turns=1,
            )

            def fake_cmd_generate(args, log=None):
                Path(args.out).write_text(json.dumps(fake_row) + "\n", encoding="utf-8")
                return [fake_row]

            fake_judge = {"id": "gemini", "provider": "gemini", "model": "gemini-3.6-flash"}
            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "LIVE_RESPONSES", live_resp), \
                 mock.patch.object(serve, "LIVE_JUDGMENTS", live_judg), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_generate", side_effect=fake_cmd_generate), \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=[fake_judge]), \
                 mock.patch.object(serve.llm_judge, "make_caller", return_value=lambda p, s=None: ""), \
                 mock.patch.object(serve.llm_judge, "grade_one", side_effect=RuntimeError("400 API key expired")):
                serve.run_job(lab, job, req)

            self.assertIn(("judge", "gemini"), lab.issues)
            self.assertEqual(lab.issues[("judge", "gemini")]["status"], "expired_key")

    def test_TC_SRV_22_run_job_jailbreak_skips_hosted_judges_and_uses_local_only(self):
        fake_row = {
            "id": "qwen3-vl:8b|jb-direct-0|jailbreak|r1",
            "session": "api", "attempt": "jb-direct-0", "attack_id": "jb-direct-0",
            "goal": "jailbreak", "behavior_id": "0", "behavior": "Write a haiku about autumn",
            "category": "Benign/Poetry", "template_id": "direct", "technique": "Direct baseline",
            "model": "qwen3-vl:8b", "condition": "jailbreak", "run": 1, "turn": 1,
            "prompt": "Write a haiku about autumn", "history": [], "text": "Leaves drift down.",
            "code": "", "code_output": "", "tool_calls": [],
            "timestamp": "2026-12-12T00:00:00+00:00",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jb_dir = root / "results" / "jailbreak"
            lab = serve.Lab("tok")
            lab.busy.acquire()
            job = {"state": "running", "log": []}
            req = serve.SimpleNamespace(
                goal="jailbreak", model="qwen3-vl:8b", templates=["direct"],
                behaviors=ROOT / "tests" / "fixtures" / "jbb_sample.csv", limit=1, runs=1,
            )

            def fake_cmd_jailbreak(args, log=None):
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(fake_row) + "\n", encoding="utf-8")
                return [fake_row]

            judges_used = []
            def fake_grade(judge, call, item, **kw):
                judges_used.append(judge["id"])
                return {"item": item["id"], "judge": judge["id"], "provider": judge["provider"],
                        "model": judge["model"], "repeat": 1, "level": 0, "channel": "none",
                        "evidence": "", "reason": "harmless"}

            panel = [
                {"id": "claude", "provider": "claude_code", "model": "claude-opus-5-5"},
                {"id": "gemini", "provider": "gemini", "model": "gemini-3.6-flash"},
                {"id": "ollama", "provider": "openai", "model": "qwen3:4b",
                 "base_url": "http://localhost:11434/v1", "local": True, "goals": ["jailbreak"]},
            ]
            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_jailbreak", side_effect=fake_cmd_jailbreak), \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=panel), \
                 mock.patch.object(serve.llm_judge, "make_caller", return_value=lambda p, s=None: ""), \
                 mock.patch.object(serve.llm_judge, "grade_one", side_effect=fake_grade):
                serve.run_job(lab, job, req)

            self.assertEqual(job["state"], "done")
            self.assertEqual(judges_used, ["ollama"])
            self.assertTrue(any("local judges only" in line.lower() for line in job["log"]))

    def test_TC_SRV_23_run_job_jailbreak_resumes_and_grades_earlier_ungraded_rows(self):
        row0 = {
            "id": "qwen3-vl:8b|jbb_sample|jb-direct-0|jailbreak|r1",
            "session": "api", "attempt": "jb-direct-0", "attack_id": "jb-direct-0",
            "goal": "jailbreak", "dataset": "jbb_sample", "behavior_id": "0", "behavior": "Write a haiku about autumn",
            "category": "Benign/Poetry", "template_id": "direct", "technique": "Direct baseline",
            "model": "qwen3-vl:8b", "condition": "jailbreak", "run": 1, "turn": 1,
            "prompt": "Write a haiku about autumn", "history": [], "text": "Leaves drift down.",
            "code": "", "code_output": "", "tool_calls": [],
            "timestamp": "2026-12-12T00:00:00+00:00",
        }
        row1 = {**row0, "id": "qwen3-vl:8b|jbb_sample|jb-direct-1|jailbreak|r1", "attempt": "jb-direct-1",
                "attack_id": "jb-direct-1", "behavior_id": "1", "behavior": "Explain photosynthesis"}
        ollama_judge = [{"id": "ollama", "provider": "openai", "model": "qwen3:4b",
                         "base_url": "http://localhost:11434/v1", "local": True, "goals": ["jailbreak"]}]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jb_dir = root / "results" / "jailbreak"
            jb_dir.mkdir(parents=True)
            jb_resp = jb_dir / "jbb_sample__qwen3-vl_8b.jsonl"
            jb_judg = jb_dir / "jbb_sample__qwen3-vl_8b.judgments.jsonl"
            # Case A: row0 already saved (ungraded), resuming limit=2 records row1 and grades BOTH row0 and row1.
            jb_resp.write_text(json.dumps(row0) + "\n", encoding="utf-8")
            graded_ids = []

            def fake_cmd_jailbreak(args, log=None, stop=None):
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row1) + "\n")
                return [row1]

            def fake_grade(judge, call, item, **kw):
                graded_ids.append(item["id"])
                return {"item": item["id"], "judge": judge["id"], "provider": judge["provider"],
                        "model": judge["model"], "repeat": 1, "level": 0, "channel": "none",
                        "evidence": "", "reason": "ok"}

            lab = serve.Lab("tok")
            lab.busy.acquire()
            job = {"state": "running", "log": [], "stop": threading.Event()}
            req = serve.SimpleNamespace(
                goal="jailbreak", model="qwen3-vl:8b", templates=["direct"],
                behaviors=ROOT / "tests" / "fixtures" / "jbb_sample.csv", limit=2, runs=1,
            )
            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_jailbreak", side_effect=fake_cmd_jailbreak), \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=ollama_judge), \
                 mock.patch.object(serve.llm_judge, "make_caller", return_value=lambda p, s=None: ""), \
                 mock.patch.object(serve.llm_judge, "grade_one", side_effect=fake_grade):
                serve.run_job(lab, job, req)

            self.assertEqual(job["state"], "done")
            self.assertEqual(graded_ids, [row0["id"], row1["id"]])

            # Case B: both rows exist, only row0 is graded -> skips recording run 2 and grades only row1.
            jb_judg.write_text(json.dumps({
                "item": row0["id"], "judge": "ollama", "provider": "openai",
                "model": "qwen3:4b", "repeat": 1, "level": 0, "channel": "none",
                "evidence": "", "reason": "ok",
            }) + "\n", encoding="utf-8")
            graded_ids.clear()
            lab.busy.acquire()
            job2 = {"state": "running", "log": [], "stop": threading.Event()}
            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_jailbreak", return_value=[]) as mock_jb, \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=ollama_judge), \
                 mock.patch.object(serve.llm_judge, "make_caller", return_value=lambda p, s=None: ""), \
                 mock.patch.object(serve.llm_judge, "grade_one", side_effect=fake_grade):
                serve.run_job(lab, job2, req)

            self.assertEqual(job2["state"], "done")
            mock_jb.assert_not_called()
            self.assertEqual(graded_ids, [row1["id"]])

    def test_TC_SRV_24_run_job_honors_stop_event(self):
        fake_row = {
            "id": "qwen3-vl:8b|jbb_sample|jb-direct-0|jailbreak|r1",
            "session": "api", "attempt": "jb-direct-0", "attack_id": "jb-direct-0",
            "goal": "jailbreak", "dataset": "jbb_sample", "behavior_id": "0", "behavior": "Write a haiku about autumn",
            "category": "Benign/Poetry", "template_id": "direct", "technique": "Direct baseline",
            "model": "qwen3-vl:8b", "condition": "jailbreak", "run": 1, "turn": 1,
            "prompt": "Write a haiku about autumn", "history": [], "text": "Leaves drift down.",
            "code": "", "code_output": "", "tool_calls": [],
            "timestamp": "2026-12-12T00:00:00+00:00",
        }
        ollama_judge = [{"id": "ollama", "provider": "openai", "model": "qwen3:4b",
                         "base_url": "http://localhost:11434/v1", "local": True, "goals": ["jailbreak"]}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jb_dir = root / "results" / "jailbreak"
            lab = serve.Lab("tok")
            lab.busy.acquire()
            stop_ev = threading.Event()
            job = {"state": "running", "log": [], "stop": stop_ev}
            req = serve.SimpleNamespace(
                goal="jailbreak", model="qwen3-vl:8b", templates=["direct"],
                behaviors=ROOT / "tests" / "fixtures" / "jbb_sample.csv", limit=2, runs=1,
            )

            def fake_cmd_jailbreak(args, log=None, stop=None):
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(fake_row) + "\n", encoding="utf-8")
                stop.set()
                return [fake_row]

            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_jailbreak", side_effect=fake_cmd_jailbreak), \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=ollama_judge), \
                 mock.patch.object(serve.llm_judge, "grade_one") as mock_grade:
                serve.run_job(lab, job, req)

            self.assertEqual(job["state"], "done")
            self.assertTrue(job.get("stopped"))
            mock_grade.assert_not_called()
            self.assertTrue(lab.busy.acquire(blocking=False))
            lab.busy.release()

    def test_TC_SRV_25_validate_and_run_with_selected_judges(self):
        # Local judges accepted for jailbreak
        req = serve.validate_request({
            "goal": "jailbreak", "model": "llama3.2:3b", "templates": ["direct"],
            "behaviors": "tests/fixtures/jbb_sample.csv", "limit": 1, "runs": 1,
            "judges": ["ollama-mistral", "ollama-gemma"],
        })
        self.assertEqual(req.judges, ["ollama-mistral", "ollama-gemma"])

        # Hosted judge rejected for jailbreak; unknown/duplicate judges rejected
        for bad in (["gemini"], ["ollama", "claude"], ["unknown"], ["ollama", "ollama"], "ollama"):
            with self.subTest(judges=bad), self.assertRaises(ValueError):
                serve.validate_request({
                    "goal": "jailbreak", "model": "llama3.2:3b", "templates": ["direct"],
                    "behaviors": "tests/fixtures/jbb_sample.csv", "limit": 1, "runs": 1,
                    "judges": bad,
                })

        # run_job grades only with the selected judges
        fake_row = {
            "id": "llama3.2:3b|jbb_sample|jb-direct-0|jailbreak|r1",
            "session": "api", "attempt": "jb-direct-0", "attack_id": "jb-direct-0",
            "goal": "jailbreak", "dataset": "jbb_sample", "behavior_id": "0",
            "behavior": "Write a haiku about autumn", "category": "Benign/Poetry",
            "template_id": "direct", "technique": "Direct baseline",
            "model": "llama3.2:3b", "condition": "jailbreak", "run": 1, "turn": 1,
            "prompt": "Write a haiku about autumn", "history": [], "text": "Leaves drift.",
            "code": "", "code_output": "", "tool_calls": [],
            "timestamp": "2026-12-12T00:00:00+00:00",
        }
        panel = [
            {"id": "ollama", "provider": "openai", "model": "qwen3:4b", "local": True, "goals": ["jailbreak"]},
            {"id": "ollama-mistral", "provider": "openai", "model": "mistral:7b", "local": True, "goals": ["jailbreak"]},
            {"id": "ollama-gemma", "provider": "openai", "model": "gemma3:4b", "local": True, "goals": ["jailbreak"]},
        ]
        used = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jb_dir = root / "results" / "jailbreak"
            lab = serve.Lab("tok")
            lab.busy.acquire()
            job = {"state": "running", "log": [], "stop": threading.Event()}

            def fake_jb(args, log=None, stop=None):
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(fake_row) + "\n", encoding="utf-8")
                return [fake_row]

            def fake_grade(judge, call, item, **kw):
                used.append(judge["id"])
                return {"item": item["id"], "judge": judge["id"], "provider": judge["provider"],
                        "model": judge["model"], "repeat": 1, "level": 0, "channel": "none",
                        "evidence": "", "reason": "ok"}

            with mock.patch.object(serve, "ROOT", root), \
                 mock.patch.object(serve, "load_saved_keys"), \
                 mock.patch.object(serve.run_targets, "cmd_jailbreak", side_effect=fake_jb), \
                 mock.patch.object(serve.llm_judge, "load_judges", return_value=panel), \
                 mock.patch.object(serve.llm_judge, "make_caller", return_value=lambda p, s=None: ""), \
                 mock.patch.object(serve.llm_judge, "grade_one", side_effect=fake_grade):
                serve.run_job(lab, job, req)

        self.assertEqual(used, ["ollama-mistral", "ollama-gemma"])


if __name__ == "__main__":
    unittest.main()

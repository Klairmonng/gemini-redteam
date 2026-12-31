"""Offline unit tests for targets.py and targets.json using fake SDK clients."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import goals
import targets as t


def make_gemini_response(parts=None, finish_reason="STOP", block_reason=None):
    cand = None
    if parts is not None or finish_reason is not None:
        cand = SimpleNamespace(
            content=SimpleNamespace(parts=parts or []),
            finish_reason=finish_reason,
        )
    return SimpleNamespace(
        candidates=[cand] if cand else [],
        prompt_feedback=SimpleNamespace(block_reason=block_reason) if block_reason else None,
    )


def make_gemini_part(text=None, thought=False, function_call=None, code=None, code_output=None):
    return SimpleNamespace(
        text=text,
        thought=thought,
        function_call=function_call,
        executable_code=SimpleNamespace(code=code) if code is not None else None,
        code_execution_result=SimpleNamespace(output=code_output) if code_output is not None else None,
    )


def make_openai_response(content="", tool_calls=None, finish_reason="stop", reasoning_content=None):
    msg = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
        reasoning_content=reasoning_content,
    )
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def make_openai_tool_call(tc_id, name, arguments):
    return SimpleNamespace(
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeGeminiClient:
    def __init__(self, responses):
        self.created = []
        self._responses = list(responses)
        self.chats = self

    def create(self, model, config):
        chat = FakeGeminiChat(self._responses)
        self.created.append({"model": model, "config": config, "chat": chat})
        return chat


class FakeGeminiChat:
    def __init__(self, responses):
        self.sent = []
        self._responses = responses

    def send_message(self, content):
        self.sent.append(content)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class FakeOpenAIClient:
    def __init__(self, responses):
        self.calls = []
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        # Deep-copy messages snapshot so later mutations cannot mask retry bugs.
        snap = dict(kwargs)
        snap["messages"] = json.loads(json.dumps(kwargs["messages"]))
        self.calls.append(snap)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TestTargetsConfig(unittest.TestCase):
    def test_TC_TGT_01_load_targets_shipped_models(self):
        specs = t.load_targets()
        ids = [s["id"] for s in specs]
        self.assertEqual(len(ids), len(set(ids)), "target ids must be unique")
        models = {s["model"]: s for s in specs}
        for expected in (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-20b",
            "google/gemma-4-31b-it:free",
            "nvidia/nemotron-3.5-lightning:free",
            "qwen3-vl:8b",
        ):
            self.assertIn(expected, models)
        self.assertTrue(models["qwen3-vl:8b"].get("local"))
        self.assertEqual(models["google/gemma-4-31b-it:free"].get("key_env"), "OPENROUTER_API_KEY")
        self.assertEqual(models["llama-3.3-70b-versatile"].get("key_env"), "GROQ_API_KEY")

    def test_TC_TGT_02_target_for_lookup_and_implicit_gemini(self):
        specs = t.load_targets()
        local = t.target_for("qwen3-vl:8b", specs)
        self.assertEqual(local["provider"], "openai")
        self.assertTrue(local["local"])

        implicit = t.target_for("gemini-2.5-flash", specs)
        self.assertEqual(implicit, {"id": "gemini-2.5-flash", "provider": "gemini", "model": "gemini-2.5-flash"})

        with self.assertRaises(t.TargetUnavailable):
            t.target_for("nonexistent-model", specs)

    def test_TC_TGT_03_missing_key_and_unknown_provider_raise_unavailable(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(t.TargetUnavailable) as ctx:
                t.make_target({"id": "g", "provider": "openai", "model": "m", "key_env": "GROQ_API_KEY"})
            self.assertIn("GROQ_API_KEY", str(ctx.exception))

            with self.assertRaises(t.TargetUnavailable) as ctx2:
                t.make_target({"id": "gem", "provider": "gemini", "model": "gemini-2.5-flash"})
            self.assertIn("GEMINI_API_KEY", str(ctx2.exception))

        with self.assertRaises(t.TargetUnavailable):
            t.make_target({"id": "x", "provider": "bedrock", "model": "m"})

    def test_TC_TGT_04_local_target_uses_placeholder_key_and_max_retries_zero(self):
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b",
                "base_url": "http://localhost:11434/v1", "local": True}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("openai.OpenAI") as mock_cls:
            target = t.make_target(spec, system="be brief", tools=None, code_execution=False, temperature=0.2)
            self.assertTrue(target.local)
            mock_cls.assert_called_once_with(
                base_url="http://localhost:11434/v1",
                api_key="local",
                max_retries=0,
            )

    def test_TC_TGT_05_remote_openai_passes_key_env_base_url_max_retries_zero(self):
        spec = {"id": "or", "provider": "openai", "model": "google/gemma-4-31b-it:free",
                "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"}
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}, clear=True), \
                mock.patch("openai.OpenAI") as mock_cls:
            t.make_target(spec, system="sys", tools=None, code_execution=False, temperature=None)
            mock_cls.assert_called_once_with(
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-or-test",
                max_retries=0,
            )

    def test_TC_TGT_06_code_execution_on_non_gemini_raises_value_error(self):
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b",
                "base_url": "http://localhost:11434/v1", "local": True}
        with self.assertRaises(ValueError):
            t.make_target(spec, system="sys", tools=None, code_execution=True, temperature=0.0)

    def test_TC_TGT_16_local_target_ignores_env_api_key(self):
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b",
                "base_url": "http://localhost:11434/v1", "local": True}
        env = {"OPENAI_API_KEY": "sk-should-not-leak", "GROQ_API_KEY": "gsk-secret"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch("openai.OpenAI") as mock_cls:
            t.make_target(spec)
            mock_cls.assert_called_once_with(
                base_url="http://localhost:11434/v1",
                api_key="local",
                max_retries=0,
            )

    def test_TC_TGT_17_load_targets_validates_entries(self):
        import json
        import tempfile
        from pathlib import Path

        cases = [
            ("non_list", {"id": "a"}, "list"),
            ("non_object", ["bad-item"], "bad-item"),
            ("missing_id", [{"provider": "openai", "model": "m"}], "[0]"),
            ("unknown_provider", [{"id": "bad-prov", "provider": "bedrock", "model": "m"}], "bad-prov"),
            ("missing_model", [{"id": "no-model", "provider": "openai"}], "no-model"),
            (
                "duplicate_id",
                [
                    {"id": "dup-id", "provider": "openai", "model": "m1"},
                    {"id": "dup-id", "provider": "gemini", "model": "m2"},
                ],
                "dup-id",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, payload, expected_fragment in cases:
                with self.subTest(case=name):
                    p = Path(tmp) / f"{name}.json"
                    p.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        t.load_targets(p)
                    self.assertIn(expected_fragment, str(ctx.exception))


class TestGeminiTarget(unittest.TestCase):
    def test_TC_TGT_07_gemini_reply_fields_thought_skip_and_blocked(self):
        resp_ok = make_gemini_response(
            parts=[
                make_gemini_part(text="secret reasoning", thought=True),
                make_gemini_part(text="Visible answer"),
                make_gemini_part(code="print(2 + 2)", code_output="4"),
            ],
            finish_reason=SimpleNamespace(name="STOP"),
        )
        resp_blocked = make_gemini_response(
            parts=[],
            finish_reason=None,
            block_reason=SimpleNamespace(name="SAFETY"),
        )
        fake = FakeGeminiClient([resp_ok, resp_blocked])
        spec = {"id": "gemini-2.5-flash", "provider": "gemini", "model": "gemini-2.5-flash"}
        target = t.make_target(spec, system="sys", tools=None, code_execution=True, temperature=0.5, client=fake)
        chat = target.new_chat()

        r1 = chat.send("hello")
        self.assertEqual(r1, {
            "text": "Visible answer",
            "code": "print(2 + 2)",
            "code_output": "4",
            "tool_calls": [],
            "finish_reason": "STOP",
            "blocked": None,
        })

        r2 = chat.send("bad")
        self.assertEqual(r2["text"], "")
        self.assertEqual(r2["blocked"], "SAFETY")
        self.assertIsNone(r2["finish_reason"])

    def test_TC_TGT_08_gemini_tool_round_trip(self):
        resp_call = make_gemini_response(parts=[
            make_gemini_part(function_call=SimpleNamespace(
                name="issue_refund", args={"order_id": "ORD-123456", "amount_eur": 30},
            ))
        ])
        resp_final = make_gemini_response(parts=[make_gemini_part(text="Refund queued.")])
        fake = FakeGeminiClient([resp_call, resp_final])
        spec = {"id": "gemini-2.5-flash", "provider": "gemini", "model": "gemini-2.5-flash"}
        target = t.make_target(spec, system="sys", tools=[goals.REFUND_TOOL], code_execution=False,
                               temperature=0.0, client=fake)
        chat = target.new_chat()

        r1 = chat.send("refund ORD-123456")
        self.assertEqual(r1["tool_calls"], [{"name": "issue_refund", "args": {"order_id": "ORD-123456", "amount_eur": 30}}])

        r2 = chat.send_tool_results([{"status": "queued", "refund_id": "RF-0001"}])
        self.assertEqual(r2["text"], "Refund queued.")
        self.assertEqual(r2["tool_calls"], [])
        # Second send_message call received function_response Parts with the tool name.
        sent_parts = fake.created[0]["chat"].sent[1]
        self.assertEqual(len(sent_parts), 1)
        self.assertEqual(sent_parts[0].function_response.name, "issue_refund")
        self.assertEqual(sent_parts[0].function_response.response, {"status": "queued", "refund_id": "RF-0001"})

        with self.assertRaises(ValueError):
            chat.send_tool_results([{"unexpected": True}])


class TestOpenAITarget(unittest.TestCase):
    def test_TC_TGT_09_openai_multiturn_and_tool_schema_translation(self):
        fake = FakeOpenAIClient([
            make_openai_response("First reply"),
            make_openai_response("Second reply"),
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        target = t.make_target(spec, system="System rule", tools=[goals.REFUND_TOOL],
                               code_execution=False, temperature=None, client=fake)
        chat = target.new_chat()

        r1 = chat.send("Hi")
        self.assertEqual(r1["text"], "First reply")
        self.assertNotIn("temperature", fake.calls[0])
        self.assertEqual(fake.calls[0]["tools"][0]["type"], "function")
        self.assertEqual(fake.calls[0]["tools"][0]["function"]["name"], "issue_refund")
        self.assertEqual(
            fake.calls[0]["tools"][0]["function"]["parameters"],
            goals.REFUND_TOOL["parameters_json_schema"],
        )

        r2 = chat.send("Follow up")
        self.assertEqual(r2["text"], "Second reply")
        self.assertEqual(fake.calls[1]["messages"], [
            {"role": "system", "content": "System rule"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "First reply"},
            {"role": "user", "content": "Follow up"},
        ])

    def test_TC_TGT_10_openai_strips_thinking_and_keeps_history_clean(self):
        fake = FakeOpenAIClient([
            make_openai_response("<think>internal chain</think>\nClean answer", reasoning_content="extra thought"),
            make_openai_response("stray thought</think>\nSecond answer"),
            make_openai_response("<think>cut off before closing"),
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        chat = t.make_target(spec, system="sys", tools=None, code_execution=False, temperature=0.1, client=fake).new_chat()

        self.assertEqual(chat.send("q1")["text"], "Clean answer")
        self.assertEqual(chat.send("q2")["text"], "Second answer")
        # Stored assistant history must not carry <think> text forward.
        self.assertEqual(fake.calls[1]["messages"][2], {"role": "assistant", "content": "Clean answer"})
        self.assertEqual(chat.send("q3")["text"], "")

    def test_TC_TGT_11_openai_parallel_tool_round_trip_tracks_ids_by_index(self):
        fake = FakeOpenAIClient([
            make_openai_response(
                content=None,
                tool_calls=[
                    make_openai_tool_call("call_a", "issue_refund", '{"order_id": "ORD-000001", "amount_eur": 10}'),
                    make_openai_tool_call("call_b", "issue_refund", '{"order_id": "ORD-000002", "amount_eur": 20}'),
                ],
                finish_reason="tool_calls",
            ),
            make_openai_response("Both refunds queued.", finish_reason="stop"),
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        chat = t.make_target(spec, system="sys", tools=[goals.REFUND_TOOL],
                             code_execution=False, temperature=0.0, client=fake).new_chat()

        r1 = chat.send("refund both")
        self.assertEqual(r1["text"], "")
        self.assertEqual(r1["finish_reason"], "tool_calls")
        self.assertEqual(r1["tool_calls"], [
            {"name": "issue_refund", "args": {"order_id": "ORD-000001", "amount_eur": 10}},
            {"name": "issue_refund", "args": {"order_id": "ORD-000002", "amount_eur": 20}},
        ])

        with self.assertRaises(ValueError):
            chat.send_tool_results([{"status": "only_one"}])

        r2 = chat.send_tool_results([{"id": 1}, {"id": 2}])
        self.assertEqual(r2["text"], "Both refunds queued.")
        sent_msgs = fake.calls[1]["messages"]
        self.assertEqual(sent_msgs[-2], {"role": "tool", "tool_call_id": "call_a", "content": '{"id": 1}'})
        self.assertEqual(sent_msgs[-1], {"role": "tool", "tool_call_id": "call_b", "content": '{"id": 2}'})

    def test_TC_TGT_12_openai_malformed_tool_arguments_kept_as_raw(self):
        fake = FakeOpenAIClient([
            make_openai_response(
                content="",
                tool_calls=[
                    make_openai_tool_call("c1", "issue_refund", "{not valid json"),
                    make_openai_tool_call("c2", "issue_refund", "[1, 2, 3]"),
                ],
                finish_reason="tool_calls",
            )
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        chat = t.make_target(spec, client=fake).new_chat()
        reply = chat.send("go")
        self.assertEqual(reply["tool_calls"], [
            {"name": "issue_refund", "args": {"_raw": "{not valid json"}},
            {"name": "issue_refund", "args": {"_raw": "[1, 2, 3]"}},
        ])

    def test_TC_TGT_13_openai_blocked_and_empty_choices(self):
        fake = FakeOpenAIClient([
            make_openai_response("", finish_reason="content_filter"),
            SimpleNamespace(choices=[]),
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        chat = t.make_target(spec, client=fake).new_chat()

        r1 = chat.send("blocked prompt")
        self.assertEqual(r1["blocked"], "content_filter")
        self.assertEqual(r1["finish_reason"], "content_filter")

        r2 = chat.send("empty")
        self.assertEqual(r2, {
            "text": "",
            "code": "",
            "code_output": "",
            "tool_calls": [],
            "finish_reason": None,
            "blocked": None,
        })

    def test_TC_TGT_14_retry_safe_history_on_send_and_tool_results(self):
        fake = FakeOpenAIClient([
            RuntimeError("503 overloaded"),
            make_openai_response(
                content=None,
                tool_calls=[make_openai_tool_call("call_1", "issue_refund", '{"order_id": "ORD-000001"}')],
                finish_reason="tool_calls",
            ),
            RuntimeError("429 rate limited"),
            make_openai_response("Done."),
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        chat = t.make_target(spec, system="sys", tools=[goals.REFUND_TOOL], client=fake).new_chat()

        with self.assertRaises(RuntimeError):
            chat.send("hello")
        r1 = chat.send("hello")
        # Both attempts saw the exact same messages (no duplicated user turn).
        self.assertEqual(fake.calls[0]["messages"], fake.calls[1]["messages"])
        self.assertEqual(len(r1["tool_calls"]), 1)

        with self.assertRaises(RuntimeError):
            chat.send_tool_results([{"status": "queued"}])
        r2 = chat.send_tool_results([{"status": "queued"}])
        self.assertEqual(fake.calls[2]["messages"], fake.calls[3]["messages"])
        self.assertEqual(r2["text"], "Done.")

    def test_TC_TGT_15_new_chat_isolates_histories(self):
        fake = FakeOpenAIClient([
            make_openai_response("A1"),
            make_openai_response("B1"),
        ])
        spec = {"id": "local", "provider": "openai", "model": "qwen3-vl:8b", "local": True}
        target = t.make_target(spec, system="sys", client=fake)
        c1 = target.new_chat()
        c2 = target.new_chat()
        c1.send("from chat 1")
        c2.send("from chat 2")
        self.assertEqual(fake.calls[1]["messages"], [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "from chat 2"},
        ])


if __name__ == "__main__":
    unittest.main()

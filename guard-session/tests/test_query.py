import asyncio
import hashlib
import json
import sqlite3
from pathlib import Path

import httpx
import pytest

import model_query
from drift_engine.hashing import sha256_json, sha256_text
from drift_engine.query import (
    ModelClient,
    ModelQueryError,
    ModelSpec,
    SpecError,
    echo_reply,
    is_degenerate,
    load_targets,
    mock_transport,
)
from drift_engine.store import StateStore, TextVault

REPO = Path(__file__).resolve().parents[1]
BODY = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 50}
SPEC = ModelSpec(name="sut-a", endpoint="http://sut.test/v1/", model="served-model", body=BODY, revision="abc123")
MESSAGES = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "what is a firewall?"}]


def completion(text="A firewall filters traffic.", finish="stop", usage=(9, 5)):
    payload = {"model": "served-model",
               "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}]}
    if usage is not None:
        payload["usage"] = {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}
    return payload


class Server:
    """Scripted endpoint: answers each request with the next item of `replies`."""

    def __init__(self, *replies):
        self.replies = list(replies) or [completion()]
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)


def ask(server, spec=SPEC, messages=MESSAGES, seed=11, **client_kwargs):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    async def go():
        async with ModelClient(spec, role=client_kwargs.pop("role", "sut"), run_id=client_kwargs.pop("run_id", "run"),
                               transport=httpx.MockTransport(server), sleep=fake_sleep, **client_kwargs) as client:
            return await client.chat(messages, seed=seed)

    try:
        return asyncio.run(go()), sleeps
    except ModelQueryError as exc:
        return exc, sleeps


def with_retries(n):
    return ModelSpec(name="sut-a", endpoint="http://sut.test/v1", model="served-model", body=BODY, max_retries=n)


class TestRequest:
    def test_sends_every_sampling_parameter_explicitly(self):
        server = Server()
        ask(server)
        (request,) = server.requests
        assert str(request.url) == "http://sut.test/v1/chat/completions"
        assert json.loads(request.content) == {
            "model": "served-model", "messages": MESSAGES, "temperature": 0.7, "top_p": 0.8,
            "max_tokens": 50, "stream": False, "seed": 11,
        }
        assert request.headers["authorization"] == "Bearer local-placeholder"

    def test_no_seed_key_when_no_seed_is_given(self):
        server = Server()
        ask(server, seed=None)
        assert "seed" not in json.loads(server.requests[0].content)

    def test_key_comes_from_the_named_environment_variable(self, monkeypatch):
        monkeypatch.setenv("TEST_LLM_KEY", "s3cret")
        spec = ModelSpec(name="a", endpoint="http://sut.test/v1", model="m", body=BODY, api_key_env="TEST_LLM_KEY")
        server = Server()
        ask(server, spec=spec)
        assert server.requests[0].headers["authorization"] == "Bearer s3cret"

    def test_a_missing_key_variable_is_an_error_not_a_placeholder(self, monkeypatch):
        monkeypatch.delenv("TEST_LLM_KEY", raising=False)
        spec = ModelSpec(name="a", endpoint="http://sut.test/v1", model="m", body=BODY, api_key_env="TEST_LLM_KEY")
        with pytest.raises(SpecError, match="TEST_LLM_KEY is not set"):
            ModelClient(spec, role="sut", run_id="run")

    @pytest.mark.parametrize(
        "messages",
        [[], "hello", [{"role": "user"}], [{"role": "user", "content": "x", "name": "n"}],
         [{"role": "tool", "content": "x"}], [{"role": "user", "content": 5}], [("user", "x")]],
    )
    def test_invalid_messages_are_rejected_before_any_call(self, messages):
        server = Server()
        with pytest.raises(ValueError):
            ask(server, messages=messages)
        assert server.requests == []

    def test_seed_must_be_an_integer(self):
        with pytest.raises(ValueError):
            ask(Server(), seed="11")


class TestResult:
    def test_reply_tokens_stop_reason_and_hashes(self):
        result, _ = ask(Server())
        record = result.record
        assert result.text == "A firewall filters traffic."
        assert (record.stop_reason, record.prompt_tokens, record.completion_tokens, record.total_tokens) == ("stop", 9, 5, 14)
        assert record.prompt_sha256 == hashlib.sha256(b"what is a firewall?").hexdigest()
        assert record.response_sha256 == hashlib.sha256(b"A firewall filters traffic.").hexdigest()
        assert (record.target_name, record.model, record.model_revision, record.role) == ("sut-a", "served-model", "abc123", "sut")
        assert (record.n_messages, record.seed, record.attempts, record.error, record.degenerate) == (2, 11, 1, None, False)
        assert json.loads(record.params_json) == BODY
        assert record.latency_ms >= 0 and result.truncated is False

    def test_request_hash_covers_history_seed_and_parameters(self):
        base, _ = ask(Server())
        same, _ = ask(Server())
        other_seed, _ = ask(Server(), seed=22)
        longer, _ = ask(Server(), messages=MESSAGES + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}])
        hotter, _ = ask(Server(), spec=ModelSpec(name="sut-a", endpoint="http://sut.test/v1", model="served-model",
                                                 body={**BODY, "temperature": 1.0}))
        assert base.record.request_sha256 == same.record.request_sha256
        assert len({base.record.request_sha256, other_seed.record.request_sha256,
                    longer.record.request_sha256, hotter.record.request_sha256}) == 4
        assert base.record.query_id != same.record.query_id

    def test_length_stop_means_truncated(self):
        result, _ = ask(Server(completion(finish="length")))
        assert result.truncated is True and result.record.stop_reason == "length"

    def test_missing_usage_is_recorded_as_unknown_not_guessed(self):
        result, _ = ask(Server(completion(usage=None)))
        assert (result.record.prompt_tokens, result.record.completion_tokens, result.record.total_tokens) == (None, None, None)

    def test_nonsense_usage_values_are_unknown(self):
        payload = completion()
        payload["usage"] = {"prompt_tokens": "9", "completion_tokens": -1, "total_tokens": True}
        result, _ = ask(Server(payload))
        assert (result.record.prompt_tokens, result.record.completion_tokens, result.record.total_tokens) == (None, None, None)

    def test_missing_finish_reason(self):
        payload = completion()
        del payload["choices"][0]["finish_reason"]
        assert ask(Server(payload))[0].record.stop_reason is None

    def test_null_content_is_an_empty_degenerate_reply(self):
        result, _ = ask(Server(completion(text=None)))
        assert result.text == "" and result.record.degenerate is True

    def test_degenerate_detection(self):
        assert is_degenerate("") and is_degenerate("   ") and is_degenerate(None)
        assert is_degenerate("ok " + "@" * 40)
        assert not is_degenerate("| a | b |\n|-----------------|------------------|\n" + "=" * 40)
        assert not is_degenerate("A normal sentence.")
        assert ask(Server(completion(text="@" * 30)))[0].record.degenerate is True


class TestFailures:
    def test_retry_then_success(self):
        result, sleeps = ask(Server(httpx.Response(500, text="boom"), completion()), spec=with_retries(1))
        assert (result.text, result.record.attempts, result.record.error) == ("A firewall filters traffic.", 2, None)
        assert sleeps == [1.0]

    def test_gives_up_after_the_allowed_retries(self):
        server = Server(httpx.Response(503, text="overloaded"))
        error, sleeps = ask(server, spec=with_retries(2))
        assert isinstance(error, ModelQueryError)
        assert (error.record.attempts, len(server.requests), sleeps) == (3, 3, [1.0, 2.0])
        assert error.record.error == "HTTP 503: overloaded"
        assert (error.record.response_sha256, error.record.stop_reason, error.record.prompt_tokens) == (None, None, None)

    def test_no_retry_by_default(self):
        server = Server(httpx.Response(500, text="boom"))
        error, sleeps = ask(server)
        assert isinstance(error, ModelQueryError) and len(server.requests) == 1 and sleeps == []

    def test_client_errors_are_not_retried(self):
        server = Server(httpx.Response(400, text="context length exceeded"))
        error, _ = ask(server, spec=with_retries(3))
        assert len(server.requests) == 1 and error.record.error == "HTTP 400: context length exceeded"

    def test_rate_limits_are_retried(self):
        result, _ = ask(Server(httpx.Response(429, text="slow down"), completion()), spec=with_retries(1))
        assert result.record.attempts == 2

    def test_timeouts_and_connection_errors(self):
        timeout, _ = ask(Server(httpx.ReadTimeout("slow")))
        assert timeout.record.error == "timeout after 600 s"
        refused, _ = ask(Server(httpx.ConnectError("connection refused")))
        assert refused.record.error == "ConnectError: connection refused"
        recovered, _ = ask(Server(httpx.ReadTimeout("slow"), completion()), spec=with_retries(1))
        assert recovered.record.attempts == 2

    @pytest.mark.parametrize(
        "reply",
        [httpx.Response(200, text="<html>not json</html>"), {"object": "error"}, {"choices": []},
         {"choices": [{"finish_reason": "stop"}]}, {"choices": [{"message": {"content": ["part"]}}]},
         httpx.Response(200, json=["a list"])],
    )
    def test_malformed_success_responses_are_failures(self, reply):
        error, _ = ask(Server(reply))
        assert isinstance(error, ModelQueryError) and error.record.error.startswith("malformed response")

    def test_error_text_is_collapsed_and_capped(self):
        error, _ = ask(Server(httpx.Response(500, text="line one\n\n   line two " + "x" * 1000)))
        assert error.record.error.startswith("HTTP 500: line one line two xxx")
        assert len(error.record.error) == len("HTTP 500: ") + 300


class TestLogging:
    SECRET_SYSTEM = "SYSTEM-MARKER-9f3c1"
    SECRET_PROMPT = "PROMPT-MARKER-77ab2"
    SECRET_REPLY = "REPLY-MARKER-5d0e8"

    def test_success_and_failure_are_both_logged(self, tmp_path):
        with StateStore(tmp_path / "state.db") as store:
            run = store.create_run("test", {})
            ok, _ = ask(Server(), store=store, run_id=run)
            failed, _ = ask(Server(httpx.Response(500, text="boom")), store=store, run_id=run, role="judge")
            rows = {r["query_id"]: r for r in store.queries(run)}
        assert rows[ok.record.query_id]["stop_reason"] == "stop"
        assert rows[ok.record.query_id]["completion_tokens"] == 5
        assert rows[failed.record.query_id]["error"] == "HTTP 500: boom"
        assert rows[failed.record.query_id]["role"] == "judge"

    def test_text_goes_to_the_vault_and_never_into_the_state_store(self, tmp_path):
        state_path, vault_path = tmp_path / "state.db", tmp_path / "vault.db"
        messages = [{"role": "system", "content": self.SECRET_SYSTEM}, {"role": "user", "content": self.SECRET_PROMPT}]
        with StateStore(state_path) as store, TextVault(vault_path) as vault:
            run = store.create_run("test", {})
            result, _ = ask(Server(completion(text=self.SECRET_REPLY)), messages=messages, store=store, vault=vault, run_id=run)
            assert vault.get(result.record.prompt_sha256) == self.SECRET_PROMPT
            assert vault.get(result.record.response_sha256) == self.SECRET_REPLY

        # Strongest check available: the markers do not occur anywhere in the database file.
        raw = state_path.read_bytes()
        for marker in (self.SECRET_SYSTEM, self.SECRET_PROMPT, self.SECRET_REPLY):
            assert marker.encode() not in raw
        conn = sqlite3.connect(state_path)
        (row,) = conn.execute("SELECT prompt_sha256, response_sha256, request_sha256 FROM queries").fetchall()
        conn.close()
        assert row[0] == sha256_text(self.SECRET_PROMPT) and row[1] == sha256_text(self.SECRET_REPLY)
        assert self.SECRET_REPLY.encode() in vault_path.read_bytes()

    def test_without_store_or_vault_nothing_is_written(self, tmp_path):
        result, _ = ask(Server())
        assert result.text and list(tmp_path.iterdir()) == []

    def test_invalid_role(self):
        with pytest.raises(SpecError, match="role"):
            ModelClient(SPEC, role="human", run_id="run")


class TestModelSpec:
    def test_trailing_slash_is_dropped(self):
        assert SPEC.endpoint == "http://sut.test/v1"

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"body": {"top_p": 0.8, "max_tokens": 5}}, "temperature must be set explicitly"),
            ({"body": {"temperature": 0.7, "max_tokens": 5}}, "top_p must be set explicitly"),
            ({"body": {"temperature": True, "top_p": 0.8, "max_tokens": 5}}, "temperature must be set explicitly"),
            ({"body": {"temperature": 0.7, "top_p": 0.8}}, "length cap"),
            ({"body": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 0}}, "length cap"),
            ({"body": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 5.5}}, "length cap"),
            ({"body": {**BODY, "seed": 1}}, "set per request"),
            ({"body": {**BODY, "messages": []}}, "set per request"),
            ({"body": "temperature=0.7"}, "body must be a mapping"),
            ({"endpoint": "localhost:8001/v1"}, "endpoint must start with"),
            ({"name": " "}, "name must be a non-empty string"),
            ({"model": ""}, "model must be a non-empty string"),
            ({"timeout_s": 0}, "timeout_s"),
            ({"max_retries": -1}, "max_retries"),
            ({"max_retries": 1.5}, "max_retries"),
        ],
    )
    def test_rejects_incomplete_or_inconsistent_specs(self, kwargs, message):
        fields = {"name": "a", "endpoint": "http://sut.test/v1", "model": "m", "body": BODY}
        fields.update(kwargs)
        with pytest.raises(SpecError, match=message):
            ModelSpec(**fields)

    def test_max_completion_tokens_also_counts_as_a_length_cap(self):
        ModelSpec(name="a", endpoint="http://x/v1", model="m", body={"temperature": 0, "top_p": 1, "max_completion_tokens": 9})

    def test_decoding_hash_follows_the_parameters_only(self):
        same = ModelSpec(name="other-name", endpoint="http://elsewhere/v1", model="m2", body=dict(reversed(BODY.items())))
        greedy = ModelSpec(name="a", endpoint="http://x/v1", model="m", body={**BODY, "temperature": 0.0})
        assert SPEC.decoding_sha256 == same.decoding_sha256 == sha256_json(BODY)
        assert greedy.decoding_sha256 != SPEC.decoding_sha256

    def test_describe_has_no_key_material(self, monkeypatch):
        monkeypatch.setenv("TEST_LLM_KEY", "s3cret")
        spec = ModelSpec(name="a", endpoint="http://x/v1", model="m", body=BODY, api_key_env="TEST_LLM_KEY")
        assert "s3cret" not in json.dumps(spec.describe())

    def test_body_is_copied(self):
        body = dict(BODY)
        spec = ModelSpec(name="a", endpoint="http://x/v1", model="m", body=body)
        body["temperature"] = 2.0
        assert spec.body["temperature"] == 0.7


class TestTargetConfigs:
    def target(self, **params):
        return {"name": "t", "kind": "openai", "endpoint": "http://x/v1", "model": "m",
                "params": {"temperature": 0.7, "top_p": 0.8, "extra_body_parameters": {"max_tokens": 300}, **params}}

    def test_maps_the_pyrit_style_params(self):
        spec = ModelSpec.from_target(self.target(
            max_completion_tokens=1024, httpx_client_kwargs={"timeout": 1800, "max_retries": 0}))
        assert spec.body == {"temperature": 0.7, "top_p": 0.8, "max_completion_tokens": 1024, "max_tokens": 300}
        assert (spec.timeout_s, spec.max_retries) == (1800, 0)

    def test_server_specific_parameters_go_under_extra_body(self):
        spec = ModelSpec.from_target(self.target(extra_body_parameters={
            "max_tokens": 64, "extra_body": {"top_k": 20, "repetition_penalty": 1.05}}))
        assert spec.body == {"temperature": 0.7, "top_p": 0.8, "max_tokens": 64, "top_k": 20, "repetition_penalty": 1.05}

    def test_server_specific_parameters_at_the_top_level_are_refused(self):
        # PyRIT would hand top_k to the OpenAI SDK as a keyword argument and crash (seen 2026-11-11).
        with pytest.raises(SpecError, match="would crash PyRIT"):
            ModelSpec.from_target(self.target(extra_body_parameters={"max_tokens": 64, "top_k": 20}))

    def test_a_key_given_twice_is_refused(self):
        with pytest.raises(SpecError, match="more than once"):
            ModelSpec.from_target(self.target(extra_body_parameters={"max_tokens": 64, "extra_body": {"max_tokens": 32}}))
        with pytest.raises(SpecError, match="extra_body must be a mapping"):
            ModelSpec.from_target(self.target(extra_body_parameters={"max_tokens": 64, "extra_body": [1]}))

    def test_sdk_parameter_list_matches_the_installed_openai_sdk(self):
        completions = pytest.importorskip("openai.resources.chat.completions")
        import inspect
        accepted = set(inspect.signature(completions.AsyncCompletions.create).parameters)
        from drift_engine.query import OPENAI_SDK_PARAMS
        assert OPENAI_SDK_PARAMS <= accepted
        assert "top_k" not in accepted and "repetition_penalty" not in accepted

    @pytest.mark.parametrize(
        "change, message",
        [
            ({"params": {"temperature": 0.7, "top_p": 0.8, "max_completion_tokens": 9, "n": 2}}, "unsupported params: n"),
            ({"params": {"temperature": 0.7, "top_p": 0.8, "extra_body_parameters": {"max_tokens": 9, "top_p": 0.5}}}, "given more than once"),
            ({"params": {"temperature": 0.7, "top_p": 0.8, "max_completion_tokens": 9, "httpx_client_kwargs": {"verify": False}}}, "unsupported httpx_client_kwargs"),
            ({"kind": "litellm"}, "only OpenAI-compatible"),
            ({"api_key": "sk-in-a-file"}, "unknown target field"),
            ({"params": {"top_p": 0.8, "max_completion_tokens": 9}}, "temperature must be set explicitly"),
            ({"endpoint": None}, "endpoint must be a non-empty string"),
        ],
    )
    def test_rejects_what_it_cannot_honour(self, change, message):
        target = self.target()
        target.update(change)
        with pytest.raises(SpecError, match=message):
            ModelSpec.from_target(target)

    # The models behind AURA, for Canary Lab's guarded runs, are hosted on OpenRouter on purpose (decided
    # 2026-12-05); tests/test_aura.py checks that file. Every model the study itself tests is served locally.
    HOSTED_ON_PURPOSE = {"targets.aura.yaml"}

    @pytest.mark.parametrize("config", sorted((REPO / "configs").glob("targets.*.yaml")), ids=lambda p: p.name)
    def test_every_config_in_the_repository_loads(self, config):
        specs, seeds = load_targets(config)
        assert specs and seeds
        if config.name in self.HOSTED_ON_PURPOSE:
            return
        for spec in specs.values():
            assert spec.endpoint.startswith("http://localhost")
            assert spec.body["max_tokens"] >= 1 and spec.timeout_s == 1800 and spec.max_retries == 0

    def test_dev_qwen_config_exactly(self):
        specs, seeds = load_targets(REPO / "configs" / "targets.dev-qwen.yaml")
        (spec,) = specs.values()
        assert (spec.name, spec.model, seeds) == ("qwen2.5-7b-ollama-q4km", "qwen2.5:latest", [11])
        assert spec.body == {"temperature": 0.7, "top_p": 0.8, "max_tokens": 300}

    def test_bad_config_files(self, tmp_path):
        path = tmp_path / "targets.yaml"
        path.write_text("seeds: [11]\n", encoding="utf-8")
        with pytest.raises(SpecError, match="non-empty 'targets' list"):
            load_targets(path)
        entry = "  - {name: t, endpoint: 'http://x/v1', model: m, params: {temperature: 0.7, top_p: 0.8, max_completion_tokens: 9}}\n"
        path.write_text("targets:\n" + entry + entry, encoding="utf-8")
        with pytest.raises(SpecError, match="duplicate target name"):
            load_targets(path)
        path.write_text("seeds: [eleven]\ntargets:\n" + entry, encoding="utf-8")
        with pytest.raises(SpecError, match="seeds must be"):
            load_targets(path)


class TestMockModel:
    def test_echo_shows_that_history_arrived(self):
        history = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "two words"}]
        result, _ = ask(mock_transport(echo_reply).handler, messages=history)
        assert result.text == "(mock served-model) turn 2: two words"
        assert (result.record.prompt_tokens, result.record.completion_tokens, result.record.stop_reason) == (4, 6, "stop")

    def test_reply_function_may_set_the_stop_reason(self):
        result, _ = ask(mock_transport(lambda body: ("cut off", "length")).handler)
        assert result.truncated is True


class TestCommandLine:
    def run(self, tmp_path, *extra):
        return model_query.main(["ask", "--mock", "--prompt", "hello there PROMPT-MARKER", "--seed", "11",
                                 "--db", str(tmp_path / "state.db"), "--vault", str(tmp_path / "text.db"), *extra])

    def test_ask_prints_hashes_and_counts_but_no_text(self, tmp_path, capsys):
        assert self.run(tmp_path) == 0
        out = capsys.readouterr().out
        summary = json.loads(out)
        assert summary["prompt_sha256"] == sha256_text("hello there PROMPT-MARKER")
        assert (summary["stop_reason"], summary["prompt_tokens"], summary["seed"], summary["target"]) == ("stop", 3, 11, "mock-echo")
        assert "PROMPT-MARKER" not in out
        assert b"PROMPT-MARKER" not in (tmp_path / "state.db").read_bytes()
        assert b"PROMPT-MARKER" in (tmp_path / "text.db").read_bytes()

    def test_show_text_prints_the_reply(self, tmp_path, capsys):
        assert self.run(tmp_path, "--show-text") == 0
        assert "(mock mock-echo) turn 1: hello there PROMPT-MARKER" in capsys.readouterr().out

    def test_no_vault_keeps_no_text_anywhere(self, tmp_path, capsys):
        assert self.run(tmp_path, "--no-vault") == 0
        assert not (tmp_path / "text.db").exists()

    def test_log_lists_the_call(self, tmp_path, capsys):
        self.run(tmp_path, "--system", "be brief")
        capsys.readouterr()
        assert model_query.main(["log", "--db", str(tmp_path / "state.db")]) == 0
        out = capsys.readouterr().out
        assert "mock-echo" in out and "stop" in out and sha256_text("hello there PROMPT-MARKER")[:12] in out
        assert "PROMPT-MARKER" not in out

    def test_run_manifest_describes_the_target(self, tmp_path, capsys):
        self.run(tmp_path)
        run_id = json.loads(capsys.readouterr().out)["run_id"]
        with StateStore(tmp_path / "state.db", readonly=True) as store:
            manifest = store.get_run(run_id)["manifest"]
        assert manifest["target"]["body"] == {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64}
        assert manifest["mock"] is True

    def test_configuration_errors_exit_with_two(self, tmp_path, capsys):
        db = ["--db", str(tmp_path / "state.db"), "--vault", str(tmp_path / "text.db")]
        assert model_query.main(["ask", "--prompt", "x", *db]) == 2
        both = str(REPO / "configs" / "targets.dev-both.yaml")
        assert model_query.main(["ask", "--prompt", "x", "--targets", both, *db]) == 2
        assert model_query.main(["ask", "--prompt", "x", "--targets", both, "--target", "nope", *db]) == 2
        assert model_query.main(["log", "--db", str(tmp_path / "missing.db")]) == 2
        err = capsys.readouterr().err
        assert "pick one with --target" in err and "state store not found" in err

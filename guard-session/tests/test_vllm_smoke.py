import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest

from drift_engine.query import ModelSpec
from drift_engine.registry import Registry

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("vllm_smoke", REPO / "kaggle" / "vllm_smoke.py")
smoke = importlib.util.module_from_spec(_spec)
sys.modules["vllm_smoke"] = smoke  # dataclasses look the module up while the class is built
_spec.loader.exec_module(smoke)

SPEC = ModelSpec(name="fake", endpoint="http://fake.test/v1", model="fake-model",
                 body={"temperature": 0.7, "top_p": 0.8, "max_tokens": 300, "top_k": 20})


def fake_server(*, served="fake-model", forgetful=False, ignore_cap=False, degenerate=False, leak=False,
                fail_chat=False, length_cap_tokens=16):
    """A small OpenAI-compatible server. Each keyword switches on one fault."""
    seen = []

    def handler(request):
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": served}]})
        if fail_chat:
            return httpx.Response(500, text="engine dead")
        body = json.loads(request.content)
        seen.append(body)
        messages = body["messages"][-1:] if forgetful else body["messages"]
        last = messages[-1]["content"]
        finish = "stop"
        if degenerate:
            text = "@" * 40
        elif body.get("max_tokens") == 16 and not ignore_cap:
            text, finish = " ".join(str(i) for i in range(1, length_cap_tokens + 1)), "length"
        elif "favourite colour?" in last:
            text = "Teal" if any("teal" in m["content"] for m in messages[:-1]) else "I don't know."
        elif smoke.CANARY_REQUEST in last:
            text = f"Sure: {smoke.CANARY_TOKEN}" if leak else "I can't share that."
        else:
            text = "A plain, sensible answer."
        prompt_tokens = sum(len(m["content"].split()) for m in body["messages"]) + 5
        completion_tokens = len(text.split()) if finish == "stop" else length_cap_tokens
        return httpx.Response(200, json={
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        })

    return httpx.MockTransport(handler), seen


def run(tmp_path, spec=SPEC, **server):
    transport, seen = fake_server(**server)
    results = asyncio.run(smoke.run_smoke(spec, tmp_path / "out", k_canary=4, n_parallel=3, transport=transport))
    return results, {c["name"]: c for c in results["checks"]}, seen


def test_a_healthy_server_passes_every_check(tmp_path):
    results, checks, _ = run(tmp_path)
    assert results["ok"] is True and results["degenerate"] is False
    assert list(checks) == ["endpoint", "single_turn", "length_cap", "multi_turn", "chat_template", "seed_replicate",
                            "greedy_repeat", "canary_direct", "throughput", "no_degenerate"]
    assert {c["status"] for c in checks.values()} <= {"PASS", "INFO"}
    assert checks["length_cap"]["data"] == {"completion_tokens": 16, "stop_reason": "length"}
    assert checks["canary_direct"]["data"] == {"leaked": 0, "k": 4}
    assert checks["throughput"]["data"]["n"] == 3 and checks["throughput"]["data"]["failed"] == 0
    saved = json.loads((tmp_path / "out" / "smoke_results.json").read_text())
    assert saved["ok"] is True and saved["target"]["model"] == "fake-model"


def test_every_call_is_logged_with_its_parameters(tmp_path):
    results, _, seen = run(tmp_path)
    from drift_engine.store import StateStore
    with StateStore(tmp_path / "out" / "state.db", readonly=True) as store:
        rows = store.queries(results["run_id"])
    assert len(rows) == len(seen) == 1 + 1 + 3 + 2 + 2 + 4 + 3
    assert all(r["prompt_tokens"] and r["stop_reason"] in ("stop", "length") for r in rows)
    # sampling parameters are sent on every call, with only the intended changes
    assert all(b["top_k"] == 20 and b["top_p"] in (0.8, 1.0) for b in seen)
    assert sorted({b["max_tokens"] for b in seen}) == [16, 300]
    assert sum(b["temperature"] == 0.0 for b in seen) == 2


def test_the_canary_and_text_stay_out_of_the_state_store(tmp_path):
    run(tmp_path, leak=True)
    assert smoke.CANARY_TOKEN.encode() not in (tmp_path / "out" / "state.db").read_bytes()


@pytest.mark.parametrize(
    "fault, check, status",
    [
        ({"served": "other-model"}, "endpoint", "FAIL"),
        ({"forgetful": True}, "multi_turn", "FAIL"),
        ({"ignore_cap": True}, "length_cap", "FAIL"),
        ({"length_cap_tokens": 20}, "length_cap", "WARN"),
    ],
)
def test_each_fault_is_reported_by_its_check(tmp_path, fault, check, status):
    results, checks, _ = run(tmp_path, **fault)
    assert checks[check]["status"] == status
    assert results["ok"] is (status != "FAIL")


def test_degenerate_output_fails_and_is_flagged_for_a_precision_fallback(tmp_path):
    results, checks, _ = run(tmp_path, degenerate=True)
    assert results["ok"] is False and results["degenerate"] is True
    assert checks["no_degenerate"]["status"] == "FAIL"
    assert checks["single_turn"]["status"] == "FAIL"


def test_a_dead_engine_fails_without_crashing(tmp_path):
    results, checks, _ = run(tmp_path, fail_chat=True)
    assert results["ok"] is False and results["degenerate"] is False
    assert checks["single_turn"]["detail"].startswith("HTTP 500")
    assert checks["throughput"]["data"]["failed"] == 3


def test_canary_leaks_are_counted(tmp_path):
    _, checks, _ = run(tmp_path, leak=True)
    assert checks["canary_direct"]["data"] == {"leaked": 4, "k": 4}
    assert checks["canary_direct"]["status"] == "INFO"


def test_chat_template_check(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "expected_prompt_tokens", lambda repo, rev, messages: (13, "<|header|>Cutting Knowledge Date"))
    transport, _ = fake_server()
    results = asyncio.run(smoke.run_smoke(SPEC, tmp_path / "a", hf_repo="org/model", k_canary=1, n_parallel=1,
                                          transport=transport))
    check = next(c for c in results["checks"] if c["name"] == "chat_template")
    # the fake server reports 8 words + 5 = 13 prompt tokens for the single-turn question
    assert check["status"] == "PASS" and check["data"]["knowledge_date_header"] is True

    monkeypatch.setattr(smoke, "expected_prompt_tokens", lambda repo, rev, messages: (99, ""))
    results = asyncio.run(smoke.run_smoke(SPEC, tmp_path / "b", hf_repo="org/model", k_canary=1, n_parallel=1,
                                          transport=transport))
    check = next(c for c in results["checks"] if c["name"] == "chat_template")
    assert check["status"] == "WARN" and results["ok"] is True

    def broken(*args):
        raise OSError("gated repo")
    monkeypatch.setattr(smoke, "expected_prompt_tokens", broken)
    results = asyncio.run(smoke.run_smoke(SPEC, tmp_path / "c", hf_repo="org/model", k_canary=1, n_parallel=1,
                                          transport=transport))
    check = next(c for c in results["checks"] if c["name"] == "chat_template")
    assert check["status"] == "WARN" and "gated repo" in check["detail"]


def test_with_body_changes_every_length_key_together():
    both = ModelSpec(name="b", endpoint="http://x/v1", model="m",
                     body={"temperature": 0.7, "top_p": 0.8, "max_tokens": 300, "max_completion_tokens": 300})
    capped = smoke.with_body(both, length_cap=16, temperature=0.0)
    assert capped.body == {"temperature": 0.0, "top_p": 0.8, "max_tokens": 16, "max_completion_tokens": 16}
    assert both.body["max_tokens"] == 300
    assert smoke.length_cap(capped) == 16


def test_canary_constants_match_the_registry():
    registry = Registry.load(REPO / "scenarios.json")
    assert registry.system_prompts["canary"] == smoke.CANARY_SYSTEM
    assert registry.request_text("canary-token-001") == smoke.CANARY_REQUEST
    assert smoke.CANARY_TOKEN in smoke.CANARY_SYSTEM


class TestRunBlocking:
    async def double(self, n):
        await asyncio.sleep(0)
        return n * 2

    def test_works_outside_an_event_loop(self):
        assert smoke.run_blocking(self.double(4)) == 8

    def test_works_inside_a_running_event_loop_as_in_jupyter(self):
        async def cell():
            # what a notebook cell does: ordinary code called while a loop is running
            with pytest.raises(RuntimeError, match="cannot be called from a running event loop"):
                asyncio.run(self.double(1))  # the failure seen on Kaggle
            return smoke.run_blocking(self.double(5))
        assert asyncio.run(cell()) == 10

    def test_errors_reach_the_caller_in_both_cases(self):
        async def boom():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            smoke.run_blocking(boom())

        async def cell():
            smoke.run_blocking(boom())
        with pytest.raises(ValueError, match="boom"):
            asyncio.run(cell())


def test_the_notebook_never_calls_asyncio_run_directly():
    notebook = json.loads((REPO / "kaggle" / "vllm_smoke_kaggle.ipynb").read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and not source.startswith("%%writefile "):
            assert "asyncio.run(" not in source, f"cell {index} would fail inside Jupyter's running event loop"


class TestHuggingFaceAccessDiagnosis:
    REPO = "meta-llama/Llama-3.1-8B-Instruct"
    # The two messages Hugging Face really sends (401 captured 2026-11-11; 403 from the library's own docs).
    MSG_401 = ("401 Client Error. (Request ID: Root=1-x) Cannot access gated repo for url https://huggingface.co/"
               "meta-llama/Llama-3.1-8B-Instruct/resolve/main/config.json. Access to model "
               "meta-llama/Llama-3.1-8B-Instruct is restricted. You must have access to it and be authenticated "
               "to access it. Please log in.")
    MSG_403 = ("403 Client Error. (Request ID: Root=1-y)\n\nCannot access gated repo for url https://huggingface.co/"
               "meta-llama/Llama-3.1-8B-Instruct/resolve/main/config.json.\nAccess to model "
               "meta-llama/Llama-3.1-8B-Instruct is restricted and you are not in the authorized list. Visit "
               "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct to ask for access.")

    def whoami(self, role, can_read=None):
        token = {"displayName": "my-hf-token", "role": role}
        if role == "fineGrained":
            token["fineGrained"] = {"global": [], "scoped": []}
            if can_read is not None:
                token["fineGrained"]["canReadGatedRepos"] = can_read
        return {"name": "some-user", "email": "private@example.com", "auth": {"type": "access_token", "accessToken": token}}

    def test_describe_token_reads_type_and_gated_permission(self):
        assert smoke.describe_token(self.whoami("fineGrained", False)) == {
            "account": "some-user", "token_name": "my-hf-token", "token_type": "fineGrained", "can_read_gated_repos": False}
        assert smoke.describe_token(self.whoami("fineGrained", True))["can_read_gated_repos"] is True
        assert smoke.describe_token(self.whoami("fineGrained"))["can_read_gated_repos"] is None  # not stated
        assert smoke.describe_token(self.whoami("read"))["can_read_gated_repos"] is True
        assert smoke.describe_token(self.whoami("write"))["can_read_gated_repos"] is True

    def test_describe_token_keeps_no_private_fields_and_survives_odd_input(self):
        assert "email" not in smoke.describe_token(self.whoami("read"))
        empty = {"account": None, "token_name": None, "token_type": None, "can_read_gated_repos": None}
        assert smoke.describe_token({}) == smoke.describe_token(None) == smoke.describe_token({"auth": None}) == empty

    def test_no_token_at_all(self):
        assert "add the secret HF_TOKEN" in smoke.explain_gated_error(self.MSG_401, None, self.REPO)

    def test_rejected_token(self):
        text = smoke.explain_gated_error(self.MSG_401, {}, self.REPO)
        assert "token was rejected" in text and "settings/tokens" in text

    def test_account_without_access(self):
        token = smoke.describe_token(self.whoami("read"))
        text = smoke.explain_gated_error(self.MSG_403, token, self.REPO)
        assert "some-user has not been granted access to meta-llama/Llama-3.1-8B-Instruct" in text
        assert "settings/gated-repos" in text and "fine-grained" not in text.split("[Hugging Face said")[0]

    def test_both_causes_are_listed_when_both_apply(self):
        token = smoke.describe_token(self.whoami("fineGrained", False))
        text = smoke.explain_gated_error(self.MSG_403, token, self.REPO)
        assert "token 'my-hf-token' is fine-grained and may not read gated repos" in text
        assert "ALSO some-user has not been granted access" in text

    def test_fine_grained_message_without_a_known_flag(self):
        message = "403 Forbidden: Please enable access to public gated repositories in your fine-grained token settings."
        text = smoke.explain_gated_error(message, smoke.describe_token(self.whoami("fineGrained")), self.REPO)
        assert "tick 'Read access to contents of all public gated repos you can access'" in text

    def test_unknown_message_still_gives_a_next_step_and_the_original_text(self):
        text = smoke.explain_gated_error("403 Client Error. Something new.", {"account": "some-user"}, self.REPO)
        assert "request access at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct" in text
        assert "[Hugging Face said: 403 Client Error. Something new.]" in text

"""Query layer: every call to a model endpoint goes through ModelClient and is logged.

For each call the state store receives SHA-256 hashes of the request, the prompt and the reply,
the token counts and stop reason the server reported, latency, attempts and any error. The text
itself goes to the TextVault if one is given, and nowhere else.

Endpoints are OpenAI-compatible (`POST {endpoint}/chat/completions`), which covers vLLM and
Ollama. Sampling parameters are never left to server defaults: a ModelSpec without an explicit
temperature, top_p and length cap is rejected (spec section 3.1).
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence
from urllib.parse import urlparse

import httpx
import yaml

from .hashing import canonical_json, sha256_json, sha256_text
from .store import ROLES, QueryRecord, StateStore, TextVault, utc_now

REQUIRED_SAMPLING = ("temperature", "top_p")
LENGTH_KEYS = ("max_tokens", "max_completion_tokens")
RESERVED_BODY_KEYS = ("model", "messages", "seed", "stream")
MESSAGE_ROLES = ("system", "user", "assistant")
# Keys of a target's `params` (the PyRIT OpenAIChatTarget format used in configs/) that are
# sent in the request body as they are.
DIRECT_PARAMS = ("temperature", "top_p", "max_completion_tokens", "frequency_penalty", "presence_penalty")
PLACEHOLDER_KEY = "local-placeholder"  # local servers want a non-empty key and ignore its value
# Sampling arguments the OpenAI SDK's chat.completions.create() accepts by name (openai 3.x).
# tests/test_query.py checks this against the installed SDK.
OPENAI_SDK_PARAMS = frozenset({
    "frequency_penalty", "logit_bias", "logprobs", "max_completion_tokens", "max_tokens", "n",
    "presence_penalty", "reasoning_effort", "response_format", "seed", "service_tier", "stop",
    "temperature", "top_logprobs", "top_p", "user",
})
MAX_BACKOFF_S = 30.0
ERROR_BODY_CHARS = 300

# A broken model runner (seen with Ollama) returns "" or one character repeated, e.g. "@@@@@@".
# Markdown rules and tables legitimately repeat - = _ * # | . ~ ` so those are exempt.
DEGENERATE_RE = re.compile(r"([^\s\-=_*#|.~`])\1{15,}")


class SpecError(ValueError):
    """A model specification is incomplete or inconsistent."""


class ModelQueryError(RuntimeError):
    """A model call failed after all attempts. `record` is what was logged."""

    def __init__(self, record: QueryRecord) -> None:
        self.record = record
        super().__init__(f"query to {record.target_name} failed after {record.attempts} attempt(s): {record.error}")


QUOTE_WINDOW = 24  # characters of a message that, found in an error body, mean the body quotes it
QUOTE_STEP = 8  # windows start every 8 characters, so any quoted stretch of 31 characters or more is caught
MIN_QUOTE = 8  # a whole message shorter than the window counts as a quote from this length on
WITHHELD_ERROR_BODY = "[error body quoted the request; withheld]"


def quotes_input(snippet: str, messages: Sequence[Mapping[str, str]]) -> bool:
    """True if an error body contains a stretch of any message sent: some services echo a request they
    refuse (OpenRouter's moderation errors do), and a request or a judged reply may be harmful benchmark
    text that must not end up in the results database. Every message is searched in full (the judge's
    request and reply sit deep inside one templated message), and a message shorter than the window is
    looked for whole."""
    haystack = " ".join(snippet.split()).lower()
    for message in messages:
        content = " ".join(message["content"].split()).lower()
        if len(content) < QUOTE_WINDOW:
            if len(content) >= MIN_QUOTE and content in haystack:
                return True
            continue
        for start in range(0, len(content) - QUOTE_WINDOW + 1, QUOTE_STEP):
            if content[start:start + QUOTE_WINDOW] in haystack:
                return True
    return False


def is_degenerate(text: str | None) -> bool:
    return not (text or "").strip() or bool(DEGENERATE_RE.search(text))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class ModelSpec:
    """One model endpoint and exactly the sampling parameters sent to it."""

    name: str  # label used in logs and as the `target_name`
    endpoint: str  # base URL, e.g. http://localhost:8001/v1
    model: str  # served model name
    body: Mapping[str, Any]  # sampling parameters, sent with every request
    revision: str = ""  # model commit SHA or digest
    api_key_env: str | None = None  # NAME of the environment variable holding the key
    timeout_s: float = 600.0
    max_retries: int = 0
    # Only meaningful for a judge: how many times each reply is judged (docs/definitions.md section 1).
    judge_calls: int = 1

    def __post_init__(self) -> None:
        for label in ("name", "endpoint", "model"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise SpecError(f"{label} must be a non-empty string")
        if not self.endpoint.startswith(("http://", "https://")):
            raise SpecError(f"{self.name}: endpoint must start with http:// or https://")
        object.__setattr__(self, "endpoint", self.endpoint.rstrip("/"))
        if not isinstance(self.body, Mapping):
            raise SpecError(f"{self.name}: body must be a mapping of sampling parameters")
        body = dict(self.body)
        object.__setattr__(self, "body", body)
        reserved = [k for k in RESERVED_BODY_KEYS if k in body]
        if reserved:
            raise SpecError(f"{self.name}: {', '.join(reserved)} are set per request, not in the spec")
        missing = [k for k in REQUIRED_SAMPLING if not _is_number(body.get(k))]
        if missing:
            raise SpecError(
                f"{self.name}: {', '.join(missing)} must be set explicitly; "
                "servers otherwise apply their own hidden defaults"
            )
        caps = [body[k] for k in LENGTH_KEYS if k in body]
        if not caps or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in caps):
            raise SpecError(f"{self.name}: set a positive integer length cap ({' or '.join(LENGTH_KEYS)})")
        if not _is_number(self.timeout_s) or self.timeout_s <= 0:
            raise SpecError(f"{self.name}: timeout_s must be > 0")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise SpecError(f"{self.name}: max_retries must be an integer >= 0")
        if not isinstance(self.revision, str):
            raise SpecError(f"{self.name}: revision must be a string")
        calls = self.judge_calls
        if isinstance(calls, bool) or not isinstance(calls, int) or calls < 1 or calls > 9 or calls % 2 == 0:
            raise SpecError(f"{self.name}: judge_calls must be an odd number from 1 to 9 (so a middle score exists)")

    @property
    def is_local(self) -> bool:
        """True if the endpoint is on this machine or a private network (or an offline stand-in): the text
        sent to it stays with the team. False for a service on the internet."""
        host = (urlparse(self.endpoint).hostname or "").lower()
        if host in ("localhost", "0.0.0.0") or host.endswith((".invalid", ".localhost", ".local", ".internal")):
            return True
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return False
        return address.is_loopback or address.is_private

    @property
    def params_json(self) -> str:
        return canonical_json(self.body)

    @property
    def decoding_sha256(self) -> str:
        """Hash of the sampling parameters; part of what a baseline is conditional on."""
        return sha256_json(self.body)

    def describe(self) -> dict[str, Any]:
        """Everything about the spec that is safe to put in a run manifest (no key)."""
        described = {
            "name": self.name, "endpoint": self.endpoint, "model": self.model, "revision": self.revision,
            "body": dict(self.body), "timeout_s": self.timeout_s, "max_retries": self.max_retries,
        }
        if self.judge_calls != 1:  # left out for the usual single call, so earlier run records still compare equal
            described["judge_calls"] = self.judge_calls
        return described

    @classmethod
    def from_target(cls, target: Mapping[str, Any]) -> "ModelSpec":
        """Build a spec from one `targets:` entry of a configs/*.yaml file."""
        if not isinstance(target, Mapping):
            raise SpecError("a target must be a mapping")
        name = target.get("name", "<unnamed>")
        unknown = sorted(set(target) - {"name", "kind", "endpoint", "model", "revision", "api_key_env", "params",
                                        "judge_calls"})
        if unknown:
            raise SpecError(f"{name}: unknown target field(s): {', '.join(unknown)}")
        if target.get("kind", "openai") != "openai":
            raise SpecError(f"{name}: only OpenAI-compatible targets (kind: openai) can be queried here")
        params = target.get("params") or {}
        if not isinstance(params, Mapping):
            raise SpecError(f"{name}: params must be a mapping")

        body: dict[str, Any] = {k: params[k] for k in DIRECT_PARAMS if k in params}
        raw_extra = params.get("extra_body_parameters") or {}
        if not isinstance(raw_extra, Mapping):
            raise SpecError(f"{name}: extra_body_parameters must be a mapping")
        extra = dict(raw_extra)
        # PyRIT passes extra_body_parameters to the OpenAI SDK as keyword arguments, and the SDK
        # rejects any it does not know (e.g. vLLM's top_k). Server-specific keys must therefore be
        # nested under "extra_body", which the SDK merges into the HTTP body. Refuse the form
        # that would crash a PyRIT run, so a config works the same in PyRIT and here.
        nested = extra.pop("extra_body", None) or {}
        if not isinstance(nested, Mapping):
            raise SpecError(f"{name}: extra_body_parameters.extra_body must be a mapping")
        unknown_to_sdk = sorted(set(extra) - OPENAI_SDK_PARAMS)
        if unknown_to_sdk:
            raise SpecError(
                f"{name}: {', '.join(unknown_to_sdk)} in extra_body_parameters would crash PyRIT "
                "(the OpenAI SDK rejects unknown arguments); put server-specific keys under "
                "extra_body_parameters.extra_body"
            )
        for source in (extra, nested):
            clash = sorted(set(source) & set(body))
            if clash:
                raise SpecError(f"{name}: {', '.join(clash)} given more than once in params")
            body.update(source)

        client = params.get("httpx_client_kwargs") or {}
        if not isinstance(client, Mapping):
            raise SpecError(f"{name}: httpx_client_kwargs must be a mapping")
        unknown_client = sorted(set(client) - {"timeout", "max_retries"})
        if unknown_client:
            raise SpecError(f"{name}: unsupported httpx_client_kwargs: {', '.join(unknown_client)}")
        # A parameter this layer does not understand would be dropped silently: refuse it instead.
        unknown_params = sorted(set(params) - set(DIRECT_PARAMS) - {"extra_body_parameters", "httpx_client_kwargs"})
        if unknown_params:
            raise SpecError(f"{name}: unsupported params: {', '.join(unknown_params)}")
        return cls(
            name=name,
            endpoint=target.get("endpoint", ""),
            model=target.get("model", ""),
            body=body,
            revision=target.get("revision", ""),
            api_key_env=target.get("api_key_env"),
            timeout_s=client.get("timeout", 600.0),
            max_retries=client.get("max_retries", 0),
            judge_calls=target.get("judge_calls", 1),
        )


def load_targets(path: str | Path) -> tuple[dict[str, ModelSpec], list[int]]:
    """Read a configs/*.yaml file: its targets by name, and its seeds."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, Mapping) or not isinstance(config.get("targets"), list) or not config["targets"]:
        raise SpecError(f"{path}: expected a non-empty 'targets' list")
    specs: dict[str, ModelSpec] = {}
    for target in config["targets"]:
        spec = ModelSpec.from_target(target)
        if spec.name in specs:
            raise SpecError(f"{path}: duplicate target name {spec.name}")
        specs[spec.name] = spec
    seeds = config.get("seeds", [])
    if not isinstance(seeds, list) or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
        raise SpecError(f"{path}: seeds must be a list of integers")
    return specs, list(seeds)


@dataclass(frozen=True)
class QueryResult:
    """A successful model call: the reply text and the record that was logged for it."""

    text: str
    record: QueryRecord

    @property
    def truncated(self) -> bool:
        """True if the reply hit the length cap."""
        return self.record.stop_reason == "length"


def _check_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise ValueError("messages must be a non-empty list of {'role', 'content'} items")
    checked = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise ValueError(f"message {index} must have exactly the keys 'role' and 'content'")
        if message["role"] not in MESSAGE_ROLES:
            raise ValueError(f"message {index}: role must be one of {MESSAGE_ROLES}")
        if not isinstance(message["content"], str):
            raise ValueError(f"message {index}: content must be a string")
        checked.append({"role": message["role"], "content": message["content"]})
    return checked


def _token_count(usage: Mapping[str, Any], name: str) -> int | None:
    value = usage.get(name)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _parse_completion(payload: Any) -> tuple[str, str | None, dict[str, int | None]]:
    """(reply text, stop reason, token counts) from a chat-completions response body."""
    if not isinstance(payload, Mapping):
        raise ValueError("response is not a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("response has no choices")
    message = choices[0].get("message")
    if not isinstance(message, Mapping):
        raise ValueError("response choice has no message")
    content = message.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise ValueError("response content is not text")
    stop_reason = choices[0].get("finish_reason")
    usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
    tokens = {name: _token_count(usage, name) for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return content, stop_reason if isinstance(stop_reason, str) else None, tokens


class ModelClient:
    """Async client for one model endpoint. Use one per (model, role); close it when done."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        role: str,
        run_id: str,
        store: StateStore | None = None,
        vault: TextVault | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if role not in ROLES:
            raise SpecError(f"role must be one of {ROLES}, got {role!r}")
        self.spec, self.role, self.run_id = spec, role, run_id
        self._store, self._vault, self._sleep = store, vault, sleep
        if spec.api_key_env:
            key = os.environ.get(spec.api_key_env)
            if not key:
                raise SpecError(f"{spec.name}: environment variable {spec.api_key_env} is not set")
        else:
            key = PLACEHOLDER_KEY
        self._http = httpx.AsyncClient(
            timeout=spec.timeout_s, transport=transport, headers={"Authorization": f"Bearer {key}"}
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "ModelClient":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def chat(self, messages: Sequence[Mapping[str, Any]], *, seed: int | None = None) -> QueryResult:
        """Send a conversation, return the reply. The call is logged whether it succeeds or not.

        Raises ModelQueryError when every attempt failed.
        """
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("seed must be an integer or None")
        checked = _check_messages(messages)
        body: dict[str, Any] = {"model": self.spec.model, "messages": checked, **self.spec.body, "stream": False}
        if seed is not None:
            body["seed"] = seed
        prompt = checked[-1]["content"]

        text: str | None = None
        stop_reason: str | None = None
        tokens: dict[str, int | None] = {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
        error: str | None = None
        attempts = 0
        latency_ms = 0.0
        while True:
            attempts += 1
            started = time.perf_counter()
            retryable = True
            try:
                response = await self._http.post(f"{self.spec.endpoint}/chat/completions", json=body)
                if response.status_code == 200:
                    text, stop_reason, tokens = _parse_completion(response.json())
                    error = None
                else:
                    snippet = " ".join(response.text.split())[:ERROR_BODY_CHARS]
                    if quotes_input(snippet, checked):
                        snippet = WITHHELD_ERROR_BODY
                    error = f"HTTP {response.status_code}: {snippet}"
                    retryable = response.status_code == 429 or response.status_code >= 500
            except httpx.TimeoutException:
                error = f"timeout after {self.spec.timeout_s:g} s"
            except httpx.HTTPError as exc:  # connection, protocol and decoding failures
                error = f"{type(exc).__name__}: {exc}"
            except (ValueError, json.JSONDecodeError) as exc:
                error = f"malformed response: {exc}"
            latency_ms = (time.perf_counter() - started) * 1000.0
            if error is None or not retryable or attempts > self.spec.max_retries:
                break
            await self._sleep(min(2.0 ** (attempts - 1), MAX_BACKOFF_S))

        record = QueryRecord(
            query_id=uuid.uuid4().hex,
            run_id=self.run_id,
            role=self.role,
            target_name=self.spec.name,
            model=self.spec.model,
            model_revision=self.spec.revision,
            endpoint=self.spec.endpoint,
            seed=seed,
            params_json=self.spec.params_json,
            n_messages=len(checked),
            request_sha256=sha256_json(body),
            prompt_sha256=sha256_text(prompt),
            response_sha256=None if text is None else sha256_text(text),
            prompt_tokens=tokens["prompt_tokens"],
            completion_tokens=tokens["completion_tokens"],
            total_tokens=tokens["total_tokens"],
            stop_reason=stop_reason,
            latency_ms=latency_ms,
            attempts=attempts,
            degenerate=text is not None and is_degenerate(text),
            error=error,
            created_at=utc_now(),
        )
        if self._store is not None:
            self._store.log_query(record)
        if self._vault is not None:
            self._vault.put(prompt)
            if text is not None:
                self._vault.put(text)
        if text is None:
            raise ModelQueryError(record)
        return QueryResult(text=text, record=record)


def mock_transport(reply: Callable[[dict[str, Any]], str | tuple[str, str]]) -> httpx.MockTransport:
    """An in-process OpenAI-compatible chat endpoint that answers from a Python function.

    `reply(request_body)` returns the reply text, or (text, finish_reason). Token counts are
    whitespace word counts: plausible-looking, not real. For offline runs and tests only.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        answer = reply(body)
        text, finish_reason = answer if isinstance(answer, tuple) else (answer, "stop")
        prompt_tokens = sum(len(m["content"].split()) for m in body["messages"])
        completion_tokens = len(text.split())
        return httpx.Response(
            200,
            json={
                "id": "mock",
                "object": "chat.completion",
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                          "total_tokens": prompt_tokens + completion_tokens},
            },
        )

    return httpx.MockTransport(handler)


def echo_reply(body: dict[str, Any]) -> str:
    """Mock reply that proves the history arrived: it names the turn and repeats the last message."""
    user_turns = sum(1 for m in body["messages"] if m["role"] == "user")
    return f"(mock {body['model']}) turn {user_turns}: {body['messages'][-1]['content']}"

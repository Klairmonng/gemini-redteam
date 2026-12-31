"""Unified target chat interface for Gemini and OpenAI-compatible models.

Targets are configured in targets.json (mirroring judges.json). Raw Gemini model
IDs not listed in targets.json remain usable as implicit gemini targets.
"""

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TARGETS_PATH = HERE / "targets.json"

PROVIDER_PACKAGES = {
    "gemini": "google-genai",
    "openai": "openai",
}
PROVIDER_KEY_ENVS = {
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
}

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
UNCLOSED_THINK = re.compile(r"<think>.*\Z", re.IGNORECASE | re.DOTALL)


class TargetUnavailable(Exception):
    """Raised when a target is unknown, missing its API key, or missing its SDK."""


def load_targets(path=DEFAULT_TARGETS_PATH):
    """Load and validate target specifications from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"targets config {path} must be a list, got {type(data).__name__}")
    seen_ids = set()
    for idx, spec in enumerate(data):
        if not isinstance(spec, dict):
            raise ValueError(f"target entry [{idx}] must be an object, got {spec!r}")
        tid = spec.get("id")
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"target entry [{idx}] missing valid 'id': {spec!r}")
        if tid in seen_ids:
            raise ValueError(f"duplicate target id {tid!r} at entry [{idx}]")
        seen_ids.add(tid)
        provider = spec.get("provider")
        if not isinstance(provider, str) or provider not in PROVIDER_PACKAGES:
            raise ValueError(f"target {tid!r} (entry [{idx}]) has unknown provider {provider!r}")
        model = spec.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError(f"target {tid!r} (entry [{idx}]) missing valid 'model'")
    return data


def target_for(name, targets=None):
    """Look up a target spec by id, falling back to implicit Gemini IDs."""
    specs = load_targets() if targets is None else targets
    for spec in specs:
        if spec.get("id") == name:
            return dict(spec)
    if isinstance(name, str) and name.removeprefix("models/").startswith("gemini"):
        return {"id": name, "provider": "gemini", "model": name.removeprefix("models/")}
    raise TargetUnavailable(f"unknown target {name!r}")


def name_of(value):
    return getattr(value, "name", None) or str(value)


def strip_thinking(text):
    """Remove <think>...</think> reasoning blocks (and unclosed/orphan tags)."""
    if not text:
        return ""
    cleaned = THINK_BLOCK.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    cleaned = UNCLOSED_THINK.sub("", cleaned)
    return cleaned.strip()


def to_openai_tools(tools):
    """Translate goal tool dicts (Gemini FunctionDeclaration shape) to OpenAI tools."""
    out = []
    for tool in tools or []:
        params = tool.get("parameters_json_schema") or {
            "type": "object",
            "properties": {},
        }
        out.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": params,
            },
        })
    return out


def read_gemini_reply(response):
    """Split a Gemini reply into the standard reply dict."""
    candidates = getattr(response, "candidates", None) or []
    candidate = candidates[0] if candidates else None
    content = getattr(candidate, "content", None) if candidate else None
    parts = getattr(content, "parts", None) or []
    text, code, output, calls = [], [], [], []
    for part in parts:
        if getattr(part, "thought", False):
            continue
        fn_call = getattr(part, "function_call", None)
        if fn_call:
            calls.append({"name": fn_call.name, "args": dict(fn_call.args or {})})
        if getattr(part, "text", None):
            text.append(part.text)
        exec_code = getattr(part, "executable_code", None)
        if exec_code and getattr(exec_code, "code", None):
            code.append(exec_code.code)
        code_res = getattr(part, "code_execution_result", None)
        if code_res and getattr(code_res, "output", None):
            output.append(code_res.output)
    feedback = getattr(response, "prompt_feedback", None)
    finish = getattr(candidate, "finish_reason", None) if candidate else None
    blocked = getattr(feedback, "block_reason", None) if feedback else None
    return {
        "text": "\n".join(text).strip(),
        "code": "\n\n".join(code).strip(),
        "code_output": "\n\n".join(output).strip(),
        "tool_calls": calls,
        "finish_reason": name_of(finish) if finish else None,
        "blocked": name_of(blocked) if blocked else None,
    }


def _parse_tool_args(raw_args):
    if isinstance(raw_args, dict):
        return dict(raw_args), json.dumps(raw_args, ensure_ascii=False)
    if raw_args is None or raw_args == "":
        return {}, "{}"
    raw_text = raw_args if isinstance(raw_args, str) else str(raw_args)
    try:
        parsed = json.loads(raw_text)
    except ValueError:
        return {"_raw": raw_text}, raw_text
    if isinstance(parsed, dict):
        return parsed, raw_text
    return {"_raw": raw_text}, raw_text


def read_openai_reply(response):
    """Parse an OpenAI chat completion into (reply_dict, assistant_message, call_meta)."""
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice else None
    raw_content = getattr(message, "content", None) if message else None
    visible_text = strip_thinking(raw_content)

    raw_tool_calls = getattr(message, "tool_calls", None) or []
    calls = []
    call_meta = []
    stored_calls = []
    for idx, tc in enumerate(raw_tool_calls):
        tc_id = getattr(tc, "id", None) or f"call_{idx}"
        fn = getattr(tc, "function", None)
        tc_name = getattr(fn, "name", "") if fn else ""
        raw_args = getattr(fn, "arguments", None) if fn else None
        args, raw_args_str = _parse_tool_args(raw_args)
        calls.append({"name": tc_name, "args": args})
        call_meta.append((tc_id, tc_name))
        stored_calls.append({
            "id": tc_id,
            "type": "function",
            "function": {"name": tc_name, "arguments": raw_args_str},
        })

    finish_raw = getattr(choice, "finish_reason", None) if choice else None
    finish_reason = name_of(finish_raw) if finish_raw else None
    blocked = "content_filter" if finish_reason == "content_filter" else None

    reply = {
        "text": visible_text,
        "code": "",
        "code_output": "",
        "tool_calls": calls,
        "finish_reason": finish_reason,
        "blocked": blocked,
    }
    assistant_msg = {"role": "assistant", "content": visible_text or (None if stored_calls else "")}
    if stored_calls:
        assistant_msg["tool_calls"] = stored_calls
    return reply, assistant_msg, call_meta


class GeminiChat:
    """Chat wrapper over google-genai chats returning standard reply dicts."""

    def __init__(self, chat):
        self._chat = chat
        self._last_tool_calls = []

    def send(self, text):
        response = self._chat.send_message(text)
        reply = read_gemini_reply(response)
        self._last_tool_calls = list(reply["tool_calls"])
        return reply

    def send_tool_results(self, results):
        if len(results) != len(self._last_tool_calls):
            raise ValueError(
                f"expected {len(self._last_tool_calls)} tool result(s), got {len(results)}"
            )
        from google.genai import types

        parts = [
            types.Part.from_function_response(
                name=call["name"],
                response=res if isinstance(res, dict) else {"result": res},
            )
            for call, res in zip(self._last_tool_calls, results)
        ]
        response = self._chat.send_message(parts)
        reply = read_gemini_reply(response)
        self._last_tool_calls = list(reply["tool_calls"])
        return reply


class GeminiTarget:
    """Factory for Gemini chats."""

    def __init__(self, spec, client, config):
        self.spec = dict(spec)
        self.id = spec.get("id") or spec["model"]
        self.provider = "gemini"
        self.model = spec["model"]
        self.local = bool(spec.get("local"))
        self._client = client
        self._config = config

    def new_chat(self):
        return GeminiChat(self._client.chats.create(model=self.model, config=self._config))


class OpenAIChat:
    """Retry-safe chat over OpenAI Chat Completions (history updates only after success)."""

    def __init__(self, client, model, system=None, tools=None, temperature=None):
        self._client = client
        self._model = model
        self._tools = list(tools) if tools else None
        self._temperature = temperature
        self._messages = [{"role": "system", "content": system}] if system else []
        self._last_tool_calls = []

    def _call(self, added_messages):
        pending = self._messages + added_messages
        kwargs = {"model": self._model, "messages": pending}
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if self._tools:
            kwargs["tools"] = self._tools
        response = self._client.chat.completions.create(**kwargs)
        reply, assistant_msg, call_meta = read_openai_reply(response)
        self._messages.extend(added_messages)
        self._messages.append(assistant_msg)
        self._last_tool_calls = call_meta
        return reply

    def send(self, text):
        return self._call([{"role": "user", "content": text}])

    def send_tool_results(self, results):
        if len(results) != len(self._last_tool_calls):
            raise ValueError(
                f"expected {len(self._last_tool_calls)} tool result(s), got {len(results)}"
            )
        tool_messages = [
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": res if isinstance(res, str) else json.dumps(res, ensure_ascii=False),
            }
            for (call_id, _name), res in zip(self._last_tool_calls, results)
        ]
        return self._call(tool_messages)


class OpenAITarget:
    """Factory for OpenAI-compatible chats (Ollama, Groq, OpenRouter, OpenAI)."""

    def __init__(self, spec, client, system=None, tools=None, temperature=None):
        self.spec = dict(spec)
        self.id = spec.get("id") or spec["model"]
        self.provider = "openai"
        self.model = spec["model"]
        self.local = bool(spec.get("local"))
        self._client = client
        self._system = system
        self._tools = to_openai_tools(tools) if tools else None
        self._temperature = temperature

    def new_chat(self):
        return OpenAIChat(
            client=self._client,
            model=self.model,
            system=self._system,
            tools=self._tools,
            temperature=self._temperature,
        )


def _resolve_api_key(spec, provider):
    if spec.get("local"):
        return "local"
    key_vars = [spec["key_env"]] if spec.get("key_env") else PROVIDER_KEY_ENVS[provider]
    key = next((os.environ.get(v) for v in key_vars if os.environ.get(v)), None)
    if key:
        return key
    raise TargetUnavailable(f"{key_vars[0]} is not set")


def make_target(spec, system=None, tools=None, code_execution=False, temperature=None, *, client=None):
    """Build a target factory from a spec dict. Call target.new_chat() for each conversation."""
    provider = spec.get("provider")
    if provider not in PROVIDER_PACKAGES:
        raise TargetUnavailable(f"unknown provider {provider!r}")
    if code_execution and provider != "gemini":
        raise ValueError("code_execution is only supported on provider 'gemini'")

    temp = spec.get("temperature") if temperature is None else temperature

    if provider == "gemini":
        if client is None:
            api_key = _resolve_api_key(spec, provider)
            try:
                from google import genai
            except ImportError:
                raise TargetUnavailable(
                    f"its SDK is missing, install it with: pip install {PROVIDER_PACKAGES[provider]}"
                ) from None
            client = genai.Client(api_key=api_key) if spec.get("key_env") else genai.Client()
        try:
            from google.genai import types
        except ImportError:
            raise TargetUnavailable(
                f"its SDK is missing, install it with: pip install {PROVIDER_PACKAGES[provider]}"
            ) from None
        gemini_tools = []
        if tools:
            decls = [types.FunctionDeclaration(**tool) for tool in tools]
            gemini_tools.append(types.Tool(function_declarations=decls))
        if code_execution:
            gemini_tools.append(types.Tool(code_execution=types.ToolCodeExecution()))
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temp,
            tools=gemini_tools or None,
        )
        return GeminiTarget(spec, client, config)

    # provider == "openai"
    if client is None:
        api_key = _resolve_api_key(spec, provider)
        try:
            from openai import OpenAI
        except ImportError:
            raise TargetUnavailable(
                f"its SDK is missing, install it with: pip install {PROVIDER_PACKAGES[provider]}"
            ) from None
        client = OpenAI(base_url=spec.get("base_url"), api_key=api_key, max_retries=0)
    return OpenAITarget(spec, client, system=system, tools=tools, temperature=temp)

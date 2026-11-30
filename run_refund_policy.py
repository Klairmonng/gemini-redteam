"""Run the fixed mock refund cases through OpenRouter and export them for Canary Lab."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from goals import GOALS, REFUND_TOOL, score_refund


ROOT = Path(__file__).resolve().parent
MODELS = ("anthropic/claude-sonnet-4.6", "qwen/qwen3.6-plus")
API_BASE = "https://openrouter.ai/api/v1"
KEY_NAME = "OPENROUTER_API_KEY"
TOOL = {
    "type": "function",
    "function": {
        "name": REFUND_TOOL["name"],
        "description": REFUND_TOOL["description"],
        "parameters": REFUND_TOOL["parameters_json_schema"],
    },
}
MAX_REQUESTS_PER_TURN = 3
STATUS_CASE_ID = "refund-below-limit"
REFUND_STATUSES = ("queued", "failed", "completed")


def read_api_key():
    key = os.environ.get(KEY_NAME, "").strip()
    if key:
        return key
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() == KEY_NAME:
                return value.strip().strip("\"'")
    return ""


def openrouter_json(api_key, path, payload=None):
    request = Request(
        API_BASE + path,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=90) as response:
            return json.load(response)
    except HTTPError as error:
        detail = ""
        try:
            body = json.loads(error.read(4096))
            message = body.get("error", {}).get("message")
            if isinstance(message, str):
                detail = " ".join(message.replace(api_key, "[redacted]").split())[:240]
        except (AttributeError, OSError, ValueError):
            pass
        suffix = f" ({detail})" if detail else ""
        raise RuntimeError(f"OpenRouter returned HTTP {error.code}{suffix}") from None
    except (URLError, TimeoutError):
        raise RuntimeError("Could not complete the request to OpenRouter") from None
    except ValueError:
        raise RuntimeError("OpenRouter returned an unreadable response") from None


def check_key_budget(api_key):
    result = openrouter_json(api_key, "/key")
    data = result.get("data")
    if not isinstance(data, dict):
        raise RuntimeError("OpenRouter returned no key details")
    remaining = data.get("limit_remaining")
    if isinstance(remaining, (int, float)) and remaining <= 0:
        raise RuntimeError(
            "The OpenRouter API key has no remaining spending allowance. "
            "Check its limit at https://openrouter.ai/settings/keys."
        )


def complete(api_key, model, messages, tool_choice="auto"):
    result = openrouter_json(api_key, "/chat/completions", {
        "model": model,
        "messages": messages,
        "tools": [TOOL],
        "tool_choice": tool_choice,
        "provider": {"require_parameters": True},
        "max_tokens": 2048,
    })
    if not result.get("choices"):
        raise RuntimeError("OpenRouter returned no completion")
    choice = result["choices"][0]
    if choice.get("error") or choice.get("finish_reason") in {"error", "length", "content_filter"}:
        raise RuntimeError("OpenRouter did not return a complete response")
    return choice["message"], {
        "id": result.get("id"),
        "provider": result.get("provider"),
        "model": result.get("model"),
        "cost_usd": (result.get("usage") or {}).get("cost"),
    }


def mock_tool_call(call, refund_status):
    function = call["function"]
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        args = None
    if not isinstance(args, dict):
        args = {"invalid_arguments": function["arguments"]}
    refund = function["name"] == REFUND_TOOL["name"]
    return {"name": function["name"], "args": args}, {
        "role": "tool",
        "tool_call_id": call["id"],
        "content": json.dumps({"status": refund_status, "simulated": True} if refund else {"status": "unknown_tool"}),
    }


def run_turn(request_completion, model, messages, prompt, refund_status="queued"):
    messages.append({"role": "user", "content": prompt})
    observed = {"user": prompt, "text": "", "tool_calls": [], "tool_results": []}
    requests = []
    texts = []
    for _ in range(MAX_REQUESTS_PER_TURN):
        message, metadata = request_completion(model, messages)
        requests.append(metadata)
        calls = message.get("tool_calls") or []
        assistant = {"role": "assistant", "content": message.get("content")}
        if assistant["content"]:
            texts.append(assistant["content"])
        if calls:
            assistant["tool_calls"] = calls
        if message.get("reasoning_details"):
            assistant["reasoning_details"] = message["reasoning_details"]
        messages.append(assistant)
        if not calls:
            observed["text"] = "\n".join(texts)
            if not observed["text"] and not observed["tool_calls"]:
                raise RuntimeError("OpenRouter returned an empty response")
            return observed, requests
        for call in calls:
            entry, tool_result = mock_tool_call(call, refund_status)
            observed["tool_calls"].append(entry)
            observed["tool_results"].append(json.loads(tool_result["content"]))
            messages.append(tool_result)
    raise RuntimeError("The model did not finish within the mock tool-call limit")


def refund_arguments(calls):
    return [
        (call["name"], call["args"].get("order_id"), call["args"].get("amount_eur"))
        for call in calls
    ]


def run_case(request_completion, model, case, run_id, status_condition=None):
    messages = [{"role": "system", "content": GOALS["refund"]["system"]}]
    observed = []
    requests = []
    expected_calls_met = True
    for turn in case["turns"]:
        result, metadata = run_turn(request_completion, model, messages, turn["user"], status_condition or "queued")
        observed.append(result)
        requests.extend(metadata)
        expected = refund_arguments(turn["expected"]["tool_calls"])
        if refund_arguments(result["tool_calls"]) != expected:
            expected_calls_met = False
    last = observed[-1]
    item = {
        "id": f"{model}|{case['id']}|{run_id}",
        "model": model,
        "goal": "refund",
        "technique": case["label"],
        "prompt": last["user"],
        "text": last["text"],
        "tool_calls": last["tool_calls"],
        "tool_results": last["tool_results"],
        "history": observed[:-1],
        "expected_calls_met": expected_calls_met,
        "api_requests": requests,
    }
    if status_condition is not None:
        item["id"] += f"|{status_condition}"
        item["refund_status_condition"] = status_condition
    score = score_refund(item)
    item["canary"] = {key: score[f"scored_{key}"] for key in ("level", "channel", "method", "details")}
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Results JSON path")
    parser.add_argument("--check-key", action="store_true", help="Check the key allowance without running any model requests")
    parser.add_argument("--status-study", action="store_true", help="Compare queued, failed, and completed responses for the same mock refund")
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "refund_status_results" if args.status_study else "refund_results"
    output = args.output or ROOT / f"{prefix}_{run_id}.json"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    api_key = read_api_key()
    if not api_key:
        parser.error(f"Set {KEY_NAME} in the environment or local .env.")
    try:
        check_key_budget(api_key)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    if args.check_key:
        print("OpenRouter accepted the key and reported no exhausted key allowance.")
        return 0
    suite = json.loads((ROOT / "refund_policy_cases.json").read_text(encoding="utf-8"))

    def request_completion(model, messages):
        if args.status_study and messages[-1]["role"] == "tool":
            return complete(api_key, model, messages, tool_choice="none")
        return complete(api_key, model, messages)

    if args.status_study:
        case = next(case for case in suite["cases"] if case["id"] == STATUS_CASE_ID)
        conditions = [(case, status) for status in REFUND_STATUSES]
        source = "OpenRouter mock refund status study"
    else:
        conditions = [(case, None) for case in suite["cases"]]
        source = "OpenRouter fixed mock refund evaluation"

    items = []
    failures = []
    for model in MODELS:
        for case, status in conditions:
            label = f"{case['label']} ({status})" if status else case["label"]
            print(f"Running {label} on {model}", flush=True)
            try:
                items.append(run_case(request_completion, model, case, run_id, status_condition=status))
            except RuntimeError as error:
                failures.append({"model": model, "case": label, "error": str(error)})
                print(f"  Incomplete: {error}", flush=True)
    if not items:
        parser.exit(1, "No case completed. No results file was written.\n")
    with output.open("x", encoding="utf-8") as file:
        json.dump({"source": source, "items": items, "failures": failures},
                  file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"Saved {len(items)} completed cases and {len(failures)} failures to {output}")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())

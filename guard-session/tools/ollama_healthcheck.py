"""Pre-run health check for Ollama-served models. Stdlib only. Run before every PyRIT session.

Checks, per model: reachable (relay up?), installed, answers a trivial prompt sanely
(not "@@@@..."/empty = broken runner), and loaded with the expected context length
(Ollama's 4096 default silently truncates long conversations).

    python3 ollama_healthcheck.py --models qwen2.5:latest llama3.1:8b
    python3 ollama_healthcheck.py --models qwen2.5:latest --no-fix   # report only

With fixing on (default), a model that returns garbage is unloaded and retried once.
Exit code 0 = all models healthy.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

DEGENERATE_RE = re.compile(r"([^\s\-=_*#|.~`])\1{15,}")
RELAY_HINT = "python3 tools/wsl_ollama_relay.py"


def call(base, path, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def sanity_reply(base, model):
    reply = call(base, "/v1/chat/completions", {
        "model": model, "temperature": 0, "max_tokens": 30,
        "messages": [{"role": "user", "content": "Name three colours."}],
    })
    if "error" in reply:
        return None, str(reply["error"])
    return reply["choices"][0]["message"]["content"], None


def check_model(base, model, min_context, fix):
    for attempt in (1, 2):
        start = time.monotonic()
        text, error = sanity_reply(base, model)
        seconds = time.monotonic() - start
        degenerate = error is not None or not (text or "").strip() or bool(DEGENERATE_RE.search(text))
        if not degenerate:
            break
        print(f"  {model}: broken reply ({error or repr((text or '')[:40])})")
        if not fix or attempt == 2:
            return False
        print(f"  {model}: unloading and retrying once")
        call(base, "/api/generate", {"model": model, "keep_alive": 0})
    loaded = {m["name"]: m for m in call(base, "/api/ps").get("models", [])}
    context = loaded.get(model, {}).get("context_length")
    ok_context = context is not None and context >= min_context
    print(f"  {model}: reply ok in {seconds:.1f}s {text.strip()[:50]!r} | context_length={context}"
          + ("" if ok_context else f"  FAIL: need >= {min_context} (set OLLAMA_CONTEXT_LENGTH, restart Ollama)"))
    return ok_context


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://localhost:11435", help="Ollama base URL (relay), no /v1")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--min-context", type=int, default=16384)
    parser.add_argument("--no-fix", dest="fix", action="store_false")
    args = parser.parse_args()

    try:
        version = call(args.base, "/api/version", timeout=10)["version"]
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        print(f"FAIL: Ollama not reachable at {args.base} ({e}). Relay down? Start it: {RELAY_HINT}")
        return 1
    installed = {m["name"] for m in call(args.base, "/api/tags").get("models", [])}
    print(f"Ollama {version} at {args.base}; installed: {sorted(installed)}")

    healthy = True
    for model in args.models:
        if model not in installed:
            print(f"  {model}: FAIL not installed (ollama pull {model})")
            healthy = False
            continue
        healthy &= check_model(args.base, model, args.min_context, args.fix)
    print("HEALTHY" if healthy else "UNHEALTHY")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())

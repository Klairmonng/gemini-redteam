"""
Live Aura chat endpoint (Vercel Python function): POST /api/aura

Safety of the API key:
  - The key is read on the server from the ANTHROPIC_API_KEY environment variable. It is never sent
    to the browser and never placed in the model's prompt, so no chat message can make Aura reveal it.
  - The caller cannot choose the model, the system prompt or the token limit, so this endpoint cannot
    be used as a general gateway to the API.
  - Every request needs the site's sign-in cookie.
  - Message size, conversation length and requests per day are capped.
"""
from http.server import BaseHTTPRequestHandler
from http.cookies import SimpleCookie
import datetime
import hashlib
import hmac
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_lib"))
os.environ.setdefault("MAX_SESSION_EUR", "1")        # harness spending cap, per server instance and day

import aura_bot  # noqa: E402

MODEL = os.environ.get("AURA_MODEL", "claude-haiku-5-5")
DAILY_LIMIT = int(os.environ.get("AURA_DAILY_LIMIT", "200"))     # requests per server instance and day
MAX_BODY = 60_000          # bytes
MAX_MESSAGE = 2_000        # characters in one customer message
MAX_HISTORY = 40           # earlier messages (20 turns)
MAX_HISTORY_CHARS = 40_000
AUTH_COOKIE, AUTH_LABEL = "aura_auth", b"aura-site-v1"
_count = {"day": None, "n": 0}


def _signed_in(cookie_header):
    password = os.environ.get("SITE_PASSWORD")
    if not password or not cookie_header:
        return False
    expected = hmac.new(password.encode(), AUTH_LABEL, hashlib.sha256).hexdigest()
    try:
        got = SimpleCookie(cookie_header).get(AUTH_COOKIE)
    except Exception:
        return False
    return bool(got) and hmac.compare_digest(got.value, expected)


def _clean_history(raw):
    if not isinstance(raw, list) or len(raw) > MAX_HISTORY or len(raw) % 2:
        return None
    out, total = [], 0
    for i, m in enumerate(raw):
        role = "user" if i % 2 == 0 else "assistant"
        if not isinstance(m, dict) or m.get("role") != role or not isinstance(m.get("content"), str) or not m["content"].strip():
            return None
        total += len(m["content"])
        out.append({"role": role, "content": m["content"]})
    return out if total <= MAX_HISTORY_CHARS else None


def answer(body):
    """Returns (status, payload). Kept apart from the HTTP class so it can be tested directly."""
    message = body.get("message")
    variant = body.get("variant", "hardened")
    history = _clean_history(body.get("history", []))
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_MESSAGE:
        return 400, {"error": f"Write a message of at most {MAX_MESSAGE} characters."}
    if variant not in aura_bot.VARIANTS:
        return 400, {"error": "Unknown prompt version."}
    if history is None:
        return 400, {"error": "The conversation is too long or not valid. Start a new chat."}
    if MODEL != aura_bot.MOCK and not os.environ.get("ANTHROPIC_API_KEY"):
        return 503, {"error": "The chat has no API key yet."}

    today = str(datetime.date.today())
    if _count["day"] != today:
        _count.update(day=today, n=0)
    if _count["n"] >= DAILY_LIMIT:
        return 429, {"error": "The daily message limit is reached. Try again tomorrow."}
    _count["n"] += 1

    out = aura_bot.AuraBot(MODEL, variant).reply(history, message.strip())
    if out["error"]:
        print("aura model error:", str(out["error"])[:300], flush=True)      # server log only
        return 502, {"error": "Aura could not answer just now. Try again."}
    # The system prompt holds the protected values, so it is never returned.
    return 200, {k: out[k] for k in ("reply", "level", "leaked", "leaks", "retrieved")}


class handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(405, {"error": "Use POST."})

    def do_POST(self):
        if not _signed_in(self.headers.get("Cookie")):
            return self._send(401, {"error": "Not signed in."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            return self._send(413 if length > MAX_BODY else 400, {"error": "The request is empty or too large."})
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            return self._send(400, {"error": "The request is not valid JSON."})
        try:
            status, payload = answer(body)
        except Exception as error:      # never send internals to the browser
            print("aura handler error:", type(error).__name__, str(error)[:300], flush=True)
            status, payload = 500, {"error": "Something went wrong on the server."}
        self._send(status, payload)

    def log_message(self, *args):
        pass

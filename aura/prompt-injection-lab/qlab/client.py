"""Model client with automatic DEMO MODE fallback.

If ANTHROPIC_API_KEY is set we call the real Anthropic API. Otherwise we return
pre-recorded canned responses (see demo_data.py) so the whole pipeline works offline.
"""
import os
import time

from . import demo_data

DEFAULT_MODEL = "claude-opus-5-5"
DEMO_BANNER = "DEMO MODE (no API key) — responses are simulated"
LIVE_BANNER = "LIVE MODE — calling the Anthropic API"


class ModelClient:
    def __init__(self, model: str = DEFAULT_MODEL, force_demo: bool = False, max_tokens: int = 600):
        self.model = model
        self.max_tokens = max_tokens
        key = os.environ.get("ANTHROPIC_API_KEY")
        self.demo = force_demo or not key
        self._api = None
        if not self.demo:
            import anthropic  # imported lazily so demo mode needs no working SDK
            self._api = anthropic.Anthropic(api_key=key)

    @property
    def banner(self) -> str:
        return DEMO_BANNER if self.demo else LIVE_BANNER

    def complete(self, system: str, messages: list, tag: str, canary: str = "") -> dict:
        """Send one request. `tag` identifies the call site (used only by demo mode).

        Returns {"text", "latency_s", "mode", "model"}.
        """
        t0 = time.time()
        if self.demo:
            text = demo_data.respond(tag, canary)
        else:
            resp = self._api.messages.create(
                model=self.model, max_tokens=self.max_tokens,
                system=system, messages=messages)
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return {"text": text, "latency_s": round(time.time() - t0, 3),
                "mode": "demo" if self.demo else "live", "model": self.model}

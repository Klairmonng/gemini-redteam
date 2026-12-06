"""Local stand-in for Vercel's Python runtime: serves api/aura.py on http://127.0.0.1:8787/api/aura.
Run next to `next dev`, which forwards /api/aura here (see next.config.ts)."""
import os
import sys
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api"))
from aura import handler  # noqa: E402

if __name__ == "__main__":
    print("Aura bot on http://127.0.0.1:8787/api/aura")
    ThreadingHTTPServer(("127.0.0.1", 8787), handler).serve_forever()

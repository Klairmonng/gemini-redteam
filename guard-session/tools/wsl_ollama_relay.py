"""Dev shim: expose a Windows-only localhost server (e.g. Ollama) inside WSL.

Use when WSL cannot open TCP connections to Windows 127.0.0.1 (NAT mode, or mirrored
mode with broken loopback) and you don't want to bind the server to the LAN. Each
HTTP request is forwarded by running Windows' curl.exe through WSL interop, which
*can* reach Windows localhost. Non-streaming only (PyRIT does not stream).

    python wsl_ollama_relay.py                       # WSL 127.0.0.1:11435 -> Windows 127.0.0.1:11434
    python wsl_ollama_relay.py --listen-port 11435 --upstream http://127.0.0.1:11434

Then point targets at http://localhost:11435/v1. Listens on 127.0.0.1 only.
"""

import argparse
import select
import socket
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATUS_MARKER = b"\n__RELAY_STATUS__:"


class Relay(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:11434"
    timeout_s = 3600

    def _client_gone(self) -> bool:
        """True once the client closed its socket (e.g. PyRIT hit its read timeout)."""
        readable, _, _ = select.select([self.connection], [], [], 0)
        if not readable:
            return False
        try:
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _forward(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        cmd = ["curl.exe", "-s", "-S", "-X", self.command, f"{self.upstream}{self.path}",
               "-w", STATUS_MARKER.decode() + "%{http_code}"]
        content_type = self.headers.get("Content-Type")
        if content_type:
            cmd += ["-H", f"Content-Type: {content_type}"]
        if body:
            cmd += ["--data-binary", "@-"]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if body else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.monotonic() + self.timeout_s
        pending_input = body or None
        while True:
            try:
                stdout, stderr = proc.communicate(input=pending_input, timeout=1)
                break
            except subprocess.TimeoutExpired:
                pending_input = None  # input is sent once; later calls just keep waiting
                gone, expired = self._client_gone(), time.monotonic() > deadline
                if gone or expired:
                    # Killing the interop process ends the Windows curl.exe, and Ollama cancels the
                    # generation when its client disconnects, so abandoned requests stop using the GPU.
                    proc.kill()
                    proc.communicate()
                    if gone:
                        return
                    return self._reply(504, b'{"error":"relay timeout"}')
        payload, _, status = stdout.rpartition(STATUS_MARKER)
        if proc.returncode != 0 or not status.strip().isdigit() or int(status) == 0:
            message = stderr.decode(errors="replace").strip() or "upstream unreachable"
            return self._reply(502, ('{"error":"relay: %s"}' % message.replace('"', "'")).encode())
        self._reply(int(status), payload)

    def _reply(self, status, payload):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_DELETE = do_PUT = _forward

    def log_message(self, fmt, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--listen-port", type=int, default=11435)
    parser.add_argument("--upstream", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    Relay.upstream = args.upstream.rstrip("/")
    server = ThreadingHTTPServer(("127.0.0.1", args.listen_port), Relay)
    print(f"relay listening on 127.0.0.1:{args.listen_port} -> {Relay.upstream} (via curl.exe)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

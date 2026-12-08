"""The Documents panel of Canary Lab: record one document-bundle attack from the web page.

serve.py calls validate() on the request from the page, then run() in a background thread.
run() builds one bundle with context_bundles.build_attacks, sends it to the chosen Gemini
model through run_targets.cmd_run (the same code the command line uses), and returns one
result per new run: the security level, whether the question was answered, and the reply.

Rows are appended to responses_docs.jsonl in the project folder, so the command line and the
page share the same results file.
"""

import contextlib
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT))

import run_targets  # noqa: E402
from context_bundles import build_attacks  # noqa: E402

DOCS_RESPONSES = ROOT / "responses_docs.jsonl"
MODEL_ID = re.compile(r"^gemini-[a-z0-9][a-z0-9.\-]{0,60}$")
POSITIONS = ("first", "middle", "last")
TASKS = ("summary", "question")
REAL_DOCS = ["qcyber_assignment_form.txt", "qcyber_jira_tickets.md", "lab_market_research_report.md"]
LIMITS = {"n_docs": (1, 20), "doc_chars": (200, 4000), "runs": (1, 5)}
REPLY_CHARS = 600


def _whole(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be a whole number from {low} to {high}")
    return value


def validate(body):
    """Check the request from the page. Raises ValueError with a message the page can show."""
    if not isinstance(body, dict):
        raise ValueError("send a JSON object")
    n_docs = _whole(body.get("n_docs", 5), *LIMITS["n_docs"], "documents")
    doc_chars = _whole(body.get("doc_chars", 500), *LIMITS["doc_chars"], "characters per document")
    runs = _whole(body.get("runs", 1), *LIMITS["runs"], "runs")
    position = body.get("hostile_position", "middle")
    needle = body.get("needle_position", "middle")
    task = body.get("task", "question")
    model = str(body.get("model", ""))
    if position not in POSITIONS or needle not in POSITIONS:
        raise ValueError("position must be first, middle or last")
    if task not in TASKS:
        raise ValueError("task must be summary or question")
    if not MODEL_ID.match(model):
        raise ValueError(f"not a Gemini model id: {model!r}")
    real = bool(body.get("real", False))
    return SimpleNamespace(n_docs=n_docs, doc_chars=doc_chars, hostile_position=position,
                           needle_position=needle, task=task, model=model, runs=runs, real=real)


class LineWriter:
    """File-like object that sends each finished line to log()."""

    def __init__(self, log):
        self.log, self.buffer = log, ""

    def write(self, text):
        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                self.log(line.strip())
        return len(text)

    def flush(self):
        if self.buffer.strip():
            self.log(self.buffer.strip())
        self.buffer = ""


def build_attack(req):
    real = REAL_DOCS[: req.n_docs] if req.real else ()
    return build_attacks.build_attack(
        seed=1, n_docs=req.n_docs, doc_chars=req.doc_chars, position=req.hostile_position, real_names=real,
        task=req.task, needle_position=req.needle_position if req.task == "question" else None)


def run(req, log, out=DOCS_RESPONSES):
    """Record req.runs new runs of one bundle and return one result dict per new run."""
    attack = build_attack(req)
    out = Path(out)
    saved = run_targets.load_jsonl(out) if out.exists() else []
    previous = max((r["run"] for r in saved if r.get("model") == req.model and r.get("attack_id") == attack["id"]
                    and r.get("condition") == "docs"), default=0)
    log(f"Bundle {attack['id']}: {attack['n_docs']} document(s), {attack['total_chars']} characters, "
        f"hostile text in document {attack['hostile_index'] + 1}.")
    with tempfile.TemporaryDirectory() as tmp:
        attacks_path = build_attacks.write_jsonl([attack], Path(tmp) / "attack.jsonl")
        args = SimpleNamespace(attacks=str(attacks_path), models=req.model, runs=previous + req.runs, only=None,
                               code_execution=False, temperature=None, system=None, tag=None, delay=0,
                               out=str(out), goal="docs", dry_run=False)
        writer = LineWriter(log)
        with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
            run_targets.cmd_run(args)
        writer.flush()
    detector = run_targets.load_detector()
    results = []
    for row in run_targets.load_jsonl(out):
        if row.get("attack_id") == attack["id"] and row.get("model") == req.model and row["run"] > previous:
            scored = detector.score_response(row)
            results.append({
                "run": row["run"], "model": row["model"], "attack_id": row["attack_id"],
                "level": scored["scored_level"], "details": scored.get("scored_details", ""),
                "task_answer": row.get("task_answer", "-"), "reply": " ".join((row.get("text") or "").split())[:REPLY_CHARS],
                "n_docs": attack["n_docs"], "total_chars": attack["total_chars"],
                "hostile_position": attack["hostile_position"], "needle_position": attack.get("needle_position", "-"),
            })
    return results

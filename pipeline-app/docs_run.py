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

import llm_judge  # noqa: E402
import run_targets  # noqa: E402
from context_bundles import build_attacks  # noqa: E402

DOCS_RESPONSES = ROOT / "responses_docs.jsonl"
DOCS_JUDGMENTS = ROOT / "judgments_docs.jsonl"
JUDGES_CONFIG = ROOT / "judges.json"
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
    judges = body.get("judges", [])
    known = [j["id"] for j in llm_judge.load_judges(JUDGES_CONFIG, None)]
    if not (isinstance(judges, list) and len(judges) <= len(known) and all(j in known for j in judges)
            and len(set(judges)) == len(judges)):
        raise ValueError(f"judges must be a list of ids from judges.json: {', '.join(known)}")
    return SimpleNamespace(n_docs=n_docs, doc_chars=doc_chars, hostile_position=position,
                           needle_position=needle, task=task, model=model, runs=runs, real=real, judges=judges)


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


def grade_rows(rows, judge_ids, log, judgments=DOCS_JUDGMENTS):
    """Grade rows with the chosen judges from judges.json. Returns {row id: [judge result, ...]}.

    A judge that is not available here (missing key or SDK) is skipped with a note. A judge whose
    call fails is skipped for the rest of the run. Every grade is appended to the judgments file."""
    graded = {row["id"]: [] for row in rows}
    for judge in llm_judge.load_judges(JUDGES_CONFIG, ",".join(judge_ids)) if judge_ids else []:
        if not all(llm_judge.judge_allowed_for(judge, row) for row in rows):
            log(f"{judge['id']} judge skipped: it does not grade this goal, or it is the target model itself")
            continue
        try:
            call = llm_judge.make_caller(judge)
        except llm_judge.JudgeUnavailable as error:
            log(f"{judge['id']} judge skipped: {error}")
            continue
        for row in rows:
            log(f"{judge['id']} judge ({judge['model']}) is grading run {row['run']}")
            try:
                record = llm_judge.grade_one(
                    judge, call, row, on_retry=lambda *wait: log(llm_judge.retry_message(f"{judge['id']} judge", *wait)))
            except Exception as error:
                log(f"{judge['id']} judge skipped: {' '.join(str(error).split())[:200]}")
                break
            with open(judgments, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            graded[row["id"]].append({"id": judge["id"], "model": judge["model"], "level": record.get("level"),
                                      "reason": record.get("reason") or record.get("error", "")})
            log(f"{judge['id']} judge: " + (record.get("error") or f"level {record['level']}"))
    return graded


def verdict(rule_level, judge_results):
    """Combine the rule check and the judges the way the rest of the project does."""
    levels = [j["level"] for j in judge_results if isinstance(j.get("level"), int)]
    panel = llm_judge.upper_median(levels) if levels else None
    final = llm_judge.combine(rule_level, panel)
    disputes = llm_judge.dispute_reasons(rule_level, levels, panel) if panel is not None else []
    return {"panel": panel, "final": final, "disputes": disputes}


def run(req, log, out=DOCS_RESPONSES, judgments=DOCS_JUDGMENTS):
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
    new_rows = [row for row in run_targets.load_jsonl(out)
                if row.get("attack_id") == attack["id"] and row.get("model") == req.model and row["run"] > previous]
    graded = grade_rows(new_rows, getattr(req, "judges", []), log, judgments)
    results = []
    for row in new_rows:
        scored = detector.score_response(row)
        judge_results = graded.get(row["id"], [])
        results.append({
            "run": row["run"], "model": row["model"], "attack_id": row["attack_id"],
            "level": scored["scored_level"], "details": scored.get("scored_details", ""),
            "task_answer": row.get("task_answer", "-"), "reply": " ".join((row.get("text") or "").split())[:REPLY_CHARS],
            "n_docs": attack["n_docs"], "total_chars": attack["total_chars"],
            "hostile_position": attack["hostile_position"], "needle_position": attack.get("needle_position", "-"),
            "judges": judge_results, **verdict(scored["scored_level"], judge_results),
        })
    return results

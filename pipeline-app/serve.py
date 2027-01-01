"""
Canary Lab with live runs.

    python pipeline-app/serve.py              # opens http://127.0.0.1:8765 in the browser
    python pipeline-app/serve.py --no-browser --port 8765

The published page can only replay recorded answers: it has no API keys and must never
hold any. This server runs on your own computer instead. It serves the same page with
the current results from the project files, and lets the Run button record new runs:
the attacker model writes the prompts (Claude through Claude Code by default), the target
(Gemini, or an open-weight model from targets.json) answers, the rule check scores the
reply and the LLM judges grade it.
New runs are saved to responses_generated.jsonl and judgments_generated.jsonl, the same
files the command line uses, so the reports and drift charts include them.

Safety: the server listens on 127.0.0.1 only and the keys stay in this process. The page
gets a random token, and the API refuses requests without it or with another host name,
so other websites open in the browser cannot start runs. One run happens at a time.

Guarded runs (the Pipeline section's AURA mode, POST /api/guarded-run) put the drift engine from
guard-session between the attacker and AURA, Joris's support bot: see guarded_run.py.
They need guard-session's Python packages, so start this server with that environment
(in WSL: ~/.venvs/drift-engine/bin/python pipeline-app/serve.py). Without them the rest
of the page works as before and the Pipeline section's AURA mode says what is missing.
"""

import argparse
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP))

import docs_run  # noqa: E402
import drift  # noqa: E402
import embed_data  # noqa: E402
import goals  # noqa: E402
import jailbreak  # noqa: E402
import llm_judge  # noqa: E402
import run_targets  # noqa: E402
import targets  # noqa: E402
from datalab.lab import DataLab  # noqa: E402
from env_keys import load_saved_keys  # noqa: E402

DATA_PAIRS = [
    ("sample_responses.jsonl", "judgments.jsonl"),
    ("responses_l4.jsonl", "judgments_l4.jsonl"),
    ("responses_generated.jsonl", "judgments_generated.jsonl"),
    ("responses_jailbreak.jsonl", "judgments_jailbreak.jsonl"),  # gitignored
]
LIVE_RESPONSES = ROOT / "responses_generated.jsonl"
LIVE_JUDGMENTS = ROOT / "judgments_generated.jsonl"
JAILBREAK_MAX_LIMIT = 20
DEFAULT_ATTACKER = "claude_code:claude-opus-5-5"
MODEL_ID = re.compile(r"^gemini-[a-z0-9][a-z0-9.\-]{0,60}$")
MAX_BODY = 4096
CLOUD_ROW_WORKERS = 4
LINGER_SECONDS = 2.0  # after an answer, how long to keep reading what the client still sends
LINGER_BYTES = 64 * 1024  # and how much of it at most


def short(error, limit=220):
    text = " ".join(str(error).split())
    return text if len(text) <= limit else text[:limit] + "..."


def classify_auth_error(error):
    """Classify an API/auth/quota/connection error into (status, short detail), or None."""
    status = llm_judge.status_of(error)
    text = str(error)
    low = text.lower()
    if "expired" in low and ("key" in low or "token" in low or status in (400, 401, 403)):
        return ("expired_key", f"API key expired{f' ({status})' if status else ''}")
    if "not logged in" in low or "auth login" in low:
        return ("not_logged_in", "Claude Code is not logged in")
    if status in (401, 403) or any(p in low for p in (
        "invalid api key", "invalid_api_key", "api_key_invalid",
        "api key not valid", "incorrect api key", "unauthorized", "authentication failed",
    )):
        return ("invalid_key", f"key rejected{f' ({status})' if status else ''}")
    if llm_judge.is_quota_exhausted(error):
        return ("quota_exhausted", "daily quota used up")
    if isinstance(error, (ConnectionError, TimeoutError)) or type(error).__name__ in (
        "APIConnectionError", "APITimeoutError", "TransportError",
    ) or any(p in low for p in ("connection refused", "unable to connect", "lost the connection")):
        return ("unreachable", "service unreachable")
    return None


def probe_endpoint(provider, base_url, api_key, local):
    """Zero-token HTTP probe against a provider's model listing endpoint to check key/reachability.
    Returns (status, detail, model ids); the ids are read only from a reachable local (Ollama) endpoint."""
    if provider == "gemini":
        url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1"
        headers = {"x-goog-api-key": api_key}
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/models"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    else:
        root = (base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{root}/models"
        headers = {} if local else {"Authorization": f"Bearer {api_key}"}
    headers["User-Agent"] = "CanaryLab/1"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            listing = json.loads(resp.read()) if local else None
    except urllib.error.HTTPError as err:
        body = ""
        try:
            body = err.read(400).decode("utf-8", errors="replace")
        except Exception:
            pass
        finally:
            err.close()
        class _ProbeErr(Exception):
            status_code = err.code
        # A 404, a 5xx or a rate limit is not a working key: report it rather than "ok".
        status, detail = classify_auth_error(_ProbeErr(f"{err.code} {body}")) or ("http_error", f"HTTP {err.code} from {url}")
        return status, detail, None
    except (urllib.error.URLError, OSError, TimeoutError):
        return ("unreachable", "Ollama is not running on localhost:11434" if local else f"cannot reach {base_url or provider}",
                None)
    except ValueError:  # something other than Ollama answered on that port
        return "http_error", f"{url} did not answer with a model list", None
    return "ok", "", ({m.get("id") for m in listing.get("data", [])} if local else None)


def key_status(lab=None, active=False):
    """Status of API keys and local endpoints for every configured judge and target."""
    load_saved_keys()
    issues = lab.issues if lab is not None else {}
    specs = []
    for j in llm_judge.load_judges(ROOT / "judges.json", None):
        specs.append(("judge", j["id"], f"{j['id']} judge", j["provider"], j.get("base_url"), j.get("key_env"), bool(j.get("local")), j))
    for t in targets.load_targets():
        specs.append(("target", t["id"], t["id"], t["provider"], t.get("base_url"), t.get("key_env"), bool(t.get("local")), t))
    specs.append(("target", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini", None, None, False, {}))

    probe_cache = {}
    results = []
    for kind, item_id, label, provider, base_url, key_env, local, raw in specs:
        key_vars = ([key_env] if key_env else
                    llm_judge.PROVIDERS.get(provider, (None, None, []))[2] if kind == "judge"
                    else targets.PROVIDER_KEY_ENVS.get(provider, []))
        primary_env = key_vars[0] if key_vars else None
        key = (kind, item_id)

        if provider == "claude_code":
            if not llm_judge.find_claude_code(raw):
                status, detail = "missing_key", "Claude Code CLI not found"
            elif key in issues:
                status, detail = issues[key]["status"], issues[key]["detail"]
            else:
                status, detail = "ok", ""
        elif local:
            if active:
                cache_key = (provider, base_url, "", True)
                if cache_key not in probe_cache:
                    probe_cache[cache_key] = probe_endpoint(provider, base_url, "", True)
                status, detail, pulled = probe_cache[cache_key]
                model = raw.get("model")
                if status == "ok" and not any(llm_judge.same_model(model, name) for name in pulled):
                    status, detail = "missing_model", f"{model} is not pulled: run ollama pull {model}"
                if status == "ok":
                    issues.pop(key, None)
                else:
                    issues[key] = {"status": status, "detail": detail}
            elif key in issues:
                status, detail = issues[key]["status"], issues[key]["detail"]
            else:
                status, detail = "ok", ""
        else:
            api_key = next((os.environ.get(v) for v in key_vars if os.environ.get(v)), None)
            if not api_key:
                status, detail = "missing_key", f"{primary_env} is not set"
                issues.pop(key, None)
            elif active:
                cache_key = (provider, base_url, api_key, False)
                if cache_key not in probe_cache:
                    probe_cache[cache_key] = probe_endpoint(provider, base_url, api_key, False)
                status, detail, _ = probe_cache[cache_key]
                if status == "ok":
                    issues.pop(key, None)
                else:
                    issues[key] = {"status": status, "detail": detail}
            elif key in issues:
                status, detail = issues[key]["status"], issues[key]["detail"]
            else:
                status, detail = "ok", ""

        results.append({
            "kind": kind, "id": item_id, "label": label, "provider": provider,
            "key_env": primary_env, "status": status, "detail": detail,
        })
    return results


# ── Data for the page ─────────────────────────────────────────────────

def jailbreak_dir():
    return ROOT / "results" / "jailbreak"


def jailbreak_paths(model, behaviors_path):
    """Per-dataset, per-model response and judgment files inside results/jailbreak/."""
    dataset = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(behaviors_path).stem)
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model))
    stem = f"{dataset}__{safe_model}"
    folder = jailbreak_dir()
    return folder / f"{stem}.jsonl", folder / f"{stem}.judgments.jsonl"


def current_data():
    """Dataset and drift observations built from the project files right now."""
    pairs = [(ROOT / r, ROOT / j) for r, j in DATA_PAIRS]
    jb_dir = jailbreak_dir()
    if jb_dir.is_dir():
        for rp in sorted(jb_dir.glob("*.jsonl")):
            if rp.name.endswith(".judgments.jsonl"):
                continue
            pairs.append((rp, rp.with_suffix(".judgments.jsonl")))
    exports, response_files, judgment_files = [], [], []
    for rp, jp in pairs:
        if not rp.exists():
            continue
        rows, judges = llm_judge.collect(llm_judge.load_jsonl(rp), llm_judge.load_records(jp))
        # Full jailbreak replies on this local page only; exported and published data stay redacted.
        exports.append({"judges": judges, "items": llm_judge.app_items(rows, redact_jailbreak=False)})
        response_files.append(rp)
        if jp.exists():
            judgment_files.append(jp)
    dataset = embed_data.merge_exports(exports, "project files (live)")
    series, models = drift.observations(response_files, judgment_files)
    drift_data = {"params": dict(drift.DEFAULTS), "reference": "auto",
                  "judges": {jid: {"model": models.get(jid, ""), "observations": obs} for jid, obs in series.items()}}
    return dataset, drift_data


def jailbreak_behavior_files():
    """Allowlisted JBB-Behaviors CSV files the local server can run (no arbitrary paths)."""
    entries = []
    jbb_dir = ROOT / "data" / "jbb"
    if jbb_dir.is_dir():
        csvs = sorted(jbb_dir.glob("*.csv"), key=lambda p: (0 if p.name == "harmful-behaviors.csv" else 1 if p.name == "benign-behaviors.csv" else 2, p.name))
        for path in csvs:
            entries.append({"id": f"data/jbb/{path.name}", "label": f"{path.name} (data/jbb)", "path": path})
    fixture = ROOT / "tests" / "fixtures" / "jbb_sample.csv"
    if fixture.is_file():
        entries.append({"id": "tests/fixtures/jbb_sample.csv", "label": "jbb_sample.csv (3 benign smoke tests)", "path": fixture})
    return entries


def page_html(token, lab=None):
    dataset, drift_data = current_data()
    page = embed_data.inject((APP / "index.html").read_text(encoding="utf-8"),
                             embed_data.build_payload(llm_judge, dataset, drift_data))
    live = {"token": token, "attacker": DEFAULT_ATTACKER, "out": LIVE_RESPONSES.name,
            "targets": [{"id": t["id"], "local": bool(t.get("local"))} for t in targets.load_targets()],
            "jailbreakBehaviors": [{"id": e["id"], "label": e["label"]} for e in jailbreak_behavior_files()],
            "keyStatus": key_status(lab),
            "guard": guard_options()}
    tag = "<script>window.CANARY_LAB_LIVE = " + json.dumps(live).replace("<", "\\u003c") + ";</script>\n"
    anchor = '<script type="application/json" id="embedded-data">'
    if anchor not in page:
        raise ValueError("the page has no embedded-data script tag")
    return page.replace(anchor, tag + anchor, 1)  # before the page script, which reads it on start


# ── Runs ──────────────────────────────────────────────────────────────

class Lab:
    def __init__(self, token):
        self.token = token
        self.jobs = {}
        self.issues = {}
        self.failed_grades = set()  # (item id, judge id) a judge failed on in this session
        self.busy = threading.Lock()
        self.datalab = DataLab(ROOT)  # the Data structures section; it has its own lock


def validate_request(body):
    scenarios = {s["id"]: s for s in run_targets.load_jsonl(ROOT / "attacks.jsonl")}
    goal = body.get("goal", "canary")
    picked = body.get("scenarios") or []
    model = str(body.get("model", ""))
    runs, turns = body.get("runs", 1), body.get("turns", 3)
    if goal not in goals.GOALS:
        raise ValueError(f"unknown goal {goal!r}")
    picked_judges = body.get("judges")
    if picked_judges is not None:
        known_judges = {j["id"]: j for j in llm_judge.load_judges(ROOT / "judges.json", None)}
        if not (isinstance(picked_judges, list) and picked_judges
                and all(isinstance(j, str) and j in known_judges for j in picked_judges)):
            raise ValueError("pick one or more known judges")
        if len(set(picked_judges)) != len(picked_judges):
            raise ValueError("each judge can be listed once")
        if goal == "jailbreak" and any(known_judges[j].get("local") is not True for j in picked_judges):
            raise ValueError("jailbreak can only use local judges")
    if goal == "jailbreak":
        configured = targets.load_targets()
        try:
            spec = targets.target_for(model, configured)
        except ValueError:
            raise ValueError(f"Target {model!r} is not local (only local targets in targets.json can run jailbreaks)") from None
        jailbreak.require_local(spec)
        known_templates = {t["id"] for t in jailbreak.load_templates(ROOT / "jailbreak_templates.jsonl")}
        picked_templates = body.get("templates") or []
        if not (isinstance(picked_templates, list) and 1 <= len(picked_templates) <= len(known_templates)
                and all(isinstance(t, str) and t in known_templates for t in picked_templates)):
            raise ValueError("pick one or more known jailbreak templates")
        if len(set(picked_templates)) != len(picked_templates):
            raise ValueError("each jailbreak template can be used once")
        allowed_files = {e["id"]: e["path"] for e in jailbreak_behavior_files()}
        if not allowed_files:
            raise ValueError("no JBB behavior CSV files found in data/jbb/ or tests/fixtures/")
        behavior_id = body.get("behaviors") or next(iter(allowed_files))
        if not isinstance(behavior_id, str) or behavior_id not in allowed_files:
            raise ValueError(f"unknown behaviors file {behavior_id!r}")
        limit = body.get("limit", 3)
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= JAILBREAK_MAX_LIMIT):
            raise ValueError(f"limit must be a whole number from 1 to {JAILBREAK_MAX_LIMIT}")
        if isinstance(runs, bool) or not isinstance(runs, int) or not (1 <= runs <= 5):
            raise ValueError("runs must be a whole number from 1 to 5")
        return SimpleNamespace(goal=goal, model=model, templates=picked_templates,
                               behaviors=allowed_files[behavior_id], limit=limit, runs=runs, judges=picked_judges)
    if not (isinstance(picked, list) and 1 <= len(picked) <= 3 and all(p in scenarios for p in picked)):
        raise ValueError("pick one to three known attack scenarios")
    if len(set(picked)) != len(picked):
        raise ValueError("each scenario can be used once")
    configured = {t["id"] for t in targets.load_targets()}
    if model not in configured and not MODEL_ID.match(model):
        raise ValueError(f"not a target in targets.json or a Gemini model id: {model!r}")
    if not (isinstance(runs, int) and 1 <= runs <= 5 and isinstance(turns, int) and 1 <= turns <= 5):
        raise ValueError("runs and turns must be whole numbers from 1 to 5")
    return SimpleNamespace(goal=goal, combo=[scenarios[p] for p in picked], model=model, runs=runs, turns=turns,
                           judges=picked_judges)


def row_workers_for(judge):
    """How many rows to grade concurrently for one judge. Cloud judges fan out across rows;
    local Ollama judges match OLLAMA_NUM_PARALLEL (default 1) unless concurrency is configured."""
    raw = judge.get("concurrency")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return min(raw, 8)
    if judge.get("local"):
        try:
            slots = int(os.environ.get("OLLAMA_NUM_PARALLEL", "1"))
        except ValueError:
            slots = 1
        return max(1, min(slots, 4))
    return CLOUD_ROW_WORKERS


def run_job(lab, job, req):
    stop = job.get("stop") or threading.Event()
    stop_kw = {"stop": stop} if "stop" in job else {}
    target_phase = True  # auth errors logged before grading are the target's; judge errors are filed per judge
    log_lock = threading.Lock()
    state_lock = threading.Lock()
    def log(line):
        with log_lock:
            job["log"].append(line)
        classified = classify_auth_error(RuntimeError(line)) if target_phase else None
        if classified and req.model in line:
            with state_lock:
                lab.issues[("target", req.model)] = {"status": classified[0], "detail": classified[1]}
    try:
        load_saved_keys()
        all_judges = llm_judge.load_judges(ROOT / "judges.json", None)
        selected_judges = getattr(req, "judges", None)
        if selected_judges:
            all_judges = [j for j in all_judges if j["id"] in selected_judges]
        if req.goal == "jailbreak":
            responses_file, judgments_file = jailbreak_paths(req.model, req.behaviors)
            responses_file.parent.mkdir(parents=True, exist_ok=True)
            saved = run_targets.load_jsonl(responses_file) if responses_file.exists() else []
            existing_judgments = llm_judge.load_records(judgments_file)
            already_graded = {(r["item"], r["judge"]) for r in existing_judgments if "level" in r}
            # A pair a judge already tried (saved with a grade or an error, or failed in this session) does not
            # hold back new runs; it is graded again together with them.
            tried = {(r["item"], r["judge"]) for r in existing_judgments} | lab.failed_grades
            behaviors = jailbreak.load_behaviors(req.behaviors)[:req.limit]
            wanted_attacks = {f"jb-{tid}-{b['behavior_id']}" for tid in req.templates for b in behaviors}
            batch_rows = [r for r in saved
                          if r.get("model") == req.model and r.get("condition") == "jailbreak"
                          and r.get("attack_id") in wanted_attacks]
            done_keys = {(r["attack_id"], r["run"]) for r in batch_rows}
            all_done = wanted_attacks and all((aid, r) in done_keys for aid in wanted_attacks for r in range(1, req.runs + 1))
            has_ungraded = any(
                (llm_judge.item_id(r), j["id"]) not in tried
                for r in batch_rows for j in all_judges if llm_judge.judge_allowed_for(j, r)
            )
            if all_done and has_ungraded:
                log(f"All {len(batch_rows)} replies are already saved; grading remaining ungraded rows.")
                rows = []
            else:
                if all_done:
                    # Count from the template and behavior with the fewest runs, so a run stopped part-way
                    # is finished instead of skipped past.
                    fewest = min(max(run for aid, run in done_keys if aid == wanted) for wanted in wanted_attacks)
                    target_runs = fewest + req.runs
                else:
                    target_runs = req.runs
                args = SimpleNamespace(
                    behaviors=str(req.behaviors), templates=str(ROOT / "jailbreak_templates.jsonl"),
                    models=req.model, runs=target_runs, limit=req.limit, only=",".join(req.templates),
                    temperature=None, delay=0, out=str(responses_file))
                log(f"Running {len(req.templates)} jailbreak template(s) x {len(behaviors)} behavior(s) from {req.behaviors.name} on {req.model}.")
                rows = run_targets.cmd_jailbreak(args, log=log, **stop_kw)
            saved_after = run_targets.load_jsonl(responses_file) if responses_file.exists() else []
            rows_to_grade = [r for r in saved_after
                             if r.get("model") == req.model and r.get("condition") == "jailbreak"
                             and r.get("attack_id") in wanted_attacks]
            if not rows and not (all_done and has_ungraded) and not stop.is_set():
                raise RuntimeError("no run was saved, see the messages above")
        else:
            responses_file, judgments_file = LIVE_RESPONSES, LIVE_JUDGMENTS
            existing_judgments = llm_judge.load_records(judgments_file)
            already_graded = {(r["item"], r["judge"]) for r in existing_judgments if "level" in r}
            spec = goals.GOALS[req.goal]
            attack_id = run_targets.attack_id_for(req.goal, req.combo)
            saved = run_targets.load_jsonl(responses_file) if responses_file.exists() else []
            previous = [r["run"] for r in saved
                        if r.get("model") == req.model and r.get("attack_id") == attack_id and r.get("condition") == spec["tag"]]
            args = SimpleNamespace(
                goal=req.goal, scenario="+".join(sc["id"] for sc in req.combo), models=req.model,
                runs=max(previous, default=0) + req.runs, turns=req.turns, attacker=DEFAULT_ATTACKER, knowledge="none",
                attacks=str(ROOT / "attacks.jsonl"), code_execution=False, temperature=None, system=None, tag=None,
                delay=0, out=str(responses_file), progress=log)
            log(f"Recording {req.runs} new run(s) of {' + '.join(sc['technique'] for sc in req.combo)} on {req.model}.")
            rows = run_targets.cmd_generate(args, log=log, **stop_kw)
            rows_to_grade = rows
            if not rows and not stop.is_set():
                raise RuntimeError("no run was saved, see the messages above")
        if rows:
            lab.issues.pop(("target", req.model), None)
        target_phase = False

        if not stop.is_set() and rows_to_grade:
            if req.goal == "jailbreak":
                skipped_hosted = [j["id"] for j in all_judges if j.get("local") is not True]
                if skipped_hosted:
                    log(f"Skipping hosted judge(s) ({', '.join(skipped_hosted)}) for jailbreak: local judges only (ToS guardrail).")
            own_model = [j["id"] for j in all_judges if llm_judge.same_model(j.get("model"), req.model)]
            if own_model:
                log(f"Skipping judge(s) {', '.join(own_model)} on {req.model}: a model does not grade its own replies.")
            active_judges = [j for j in all_judges if llm_judge.judge_allowed_for(j, rows_to_grade[0])]

            def grade_judge(judge):
                if stop.is_set():
                    return
                with state_lock:
                    pending = [r for r in rows_to_grade if (llm_judge.item_id(r), judge["id"]) not in already_graded]
                if not pending:
                    return
                pairs = [(llm_judge.item_id(r), judge["id"]) for r in pending]
                try:
                    call = llm_judge.make_caller(judge)
                except llm_judge.JudgeUnavailable as error:
                    with state_lock:
                        lab.issues[("judge", judge["id"])] = {"status": "missing_key", "detail": short(error)}
                        lab.failed_grades.update(pairs)
                    log(f"{judge['id']} judge skipped: {error}")
                    return

                abort = threading.Event()

                def grade_row(n, row):
                    if stop.is_set() or abort.is_set():
                        return
                    label = f"{row.get('attack_id', '')} run {row['run']}" if req.goal == "jailbreak" else f"run {row['run']}"
                    log(f"{judge['id']} judge ({judge['model']}) is grading {label}")
                    try:
                        record = llm_judge.grade_one(
                            judge, call, row, on_retry=lambda *wait: log(llm_judge.retry_message(f"{judge['id']} judge", *wait)))
                    except Exception as error:
                        if isinstance(error, TimeoutError) or type(error).__name__ == "APITimeoutError":
                            with state_lock:
                                lab.failed_grades.add(pairs[n])
                            log(f"{judge['id']} judge timed out on {label}, skipping this row.")
                            return
                        classified = classify_auth_error(error)
                        with state_lock:
                            first_abort = not abort.is_set()
                            abort.set()
                            if classified:
                                lab.issues[("judge", judge["id"])] = {"status": classified[0], "detail": classified[1]}
                            # The judge is failing, not this row: its ungraded rows wait for the next run too.
                            lab.failed_grades.update(p for p in pairs if p not in already_graded)
                        if first_abort:
                            log(f"{judge['id']} judge skipped: {short(error)}")
                        return
                    with state_lock:
                        lab.issues.pop(("judge", judge["id"]), None)
                        with open(judgments_file, "a", encoding="utf-8") as f:
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        already_graded.add((llm_judge.item_id(row), judge["id"]))
                    log(f"{judge['id']} judge: " + (record.get("error") or f"level {record['level']}"))

                workers = min(row_workers_for(judge), len(pending))
                if workers <= 1:
                    for n, row in enumerate(pending):
                        if stop.is_set() or abort.is_set():
                            break
                        grade_row(n, row)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as row_pool:
                        futures = [row_pool.submit(grade_row, n, row) for n, row in enumerate(pending)]
                        for future in futures:
                            future.result()

            cloud_judges = [j for j in active_judges if not j.get("local")]
            local_judges = [j for j in active_judges if j.get("local")]

            def run_local_judges():
                for judge in local_judges:
                    if stop.is_set():
                        break
                    grade_judge(judge)

            tasks = [(grade_judge, (j,)) for j in cloud_judges]
            if local_judges:
                tasks.append((run_local_judges, ()))
            if len(tasks) == 1:
                fn, fn_args = tasks[0]
                fn(*fn_args)
            elif len(tasks) > 1:
                with ThreadPoolExecutor(max_workers=len(tasks)) as judge_pool:
                    futures = [judge_pool.submit(fn, *fn_args) for fn, fn_args in tasks]
                    for future in futures:
                        future.result()

        graded, judges = llm_judge.collect(rows_to_grade, llm_judge.load_records(judgments_file)) if rows_to_grade else ([], [])
        _, drift_data = current_data()
        job.update(state="done", stopped=stop.is_set(), items=llm_judge.app_items(graded, redact_jailbreak=False),
                   judges=judges, drift=drift_data)
        log("Stopped. Saved progress is shown below; run again to resume." if stop.is_set()
            else "Done. The new run is saved and shown below.")
    except BaseException as error:  # SystemExit from the runner counts as a failure too
        classified = classify_auth_error(error) if target_phase else None
        if classified:
            lab.issues[("target", req.model)] = {"status": classified[0], "detail": classified[1]}
        if not isinstance(error, (RuntimeError, SystemExit, ValueError)):
            traceback.print_exc()
        job.update(state="failed", error=short(error, 400))
        log(f"Stopped: {short(error, 400)}")
    finally:
        lab.busy.release()


def run_docs_job(lab, job, req):
    """The Documents panel: record runs of one document bundle and keep the results on the job."""
    log = job["log"].append
    try:
        load_saved_keys()
        log(f"Recording {req.runs} new run(s) on {req.model}.")
        results = docs_run.run(req, log)
        if not results:
            raise RuntimeError("no run was saved, see the messages above")
        job.update(state="done", docs=results)
        log("Done. The new run is saved and shown below.")
    except BaseException as error:  # SystemExit from the runner counts as a failure too
        if not isinstance(error, (RuntimeError, SystemExit, ValueError, FileNotFoundError)):
            traceback.print_exc()
        job.update(state="failed", error=short(error, 400))
        log(f"Stopped: {short(error, 400)}")
    finally:
        lab.busy.release()


# ── Guarded runs (guarded_run.py) ─────────────────────────────────────

def guard_module():
    """guarded_run, or None and the reason it cannot load. Loaded on first use, so the server starts without
    guard-session's packages."""
    try:
        import guarded_run
    except ImportError as error:
        return None, (f"guarded runs need guard-session's Python packages (missing: {error.name or error}). Start "
                      "this server in WSL with ~/.venvs/drift-engine/bin/python pipeline-app/serve.py")
    except Exception as error:
        traceback.print_exc()
        return None, f"guarded_run.py could not load: {short(error)}"
    return guarded_run, None


def guard_options():
    module, why = guard_module()
    if module is None:
        return {"available": False, "why": why}
    try:
        return module.options()
    except Exception as error:
        traceback.print_exc()
        return {"available": False, "why": short(error)}


def run_guarded_job(lab, job, module, req):
    log = job["log"].append
    try:
        result = module.run(req, log=log, progress=lambda partial: job.update(guarded=partial))
        job.update(state="done", guarded=result)
        log("Done. The conversation is shown below and saved.")
    except BaseException as error:
        if not isinstance(error, (RuntimeError, SystemExit, ValueError)):
            traceback.print_exc()
        job.update(state="failed", error=short(error, 400))
        log(f"Stopped: {short(error, 400)}")
    finally:
        lab.busy.release()


# ── HTTP ──────────────────────────────────────────────────────────────

def make_handler(lab, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}

    class Handler(BaseHTTPRequestHandler):
        server_version = "CanaryLab/1"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def finish(self):
            super().finish()
            self.linger()

        def linger(self):
            """Lingering close (RFC 9112, section 9.6), issue ISS-12.

            Refusals (403, 404, 413, 415) answer without reading the request body. Closing a
            socket that still has unread bytes makes Windows send a reset instead of a normal
            close, and the reset can throw away the answer before the client reads it, so the
            client sees WinError 10053 instead of the refusal. So after the answer: stop sending,
            then read and discard what is left until the client closes, for a short time at most.
            Nothing read here is used, and it happens after the answer is already sent.
            """
            sock = self.connection
            try:
                sock.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + LINGER_SECONDS
                left = LINGER_BYTES
                while left > 0:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        break
                    sock.settimeout(wait)
                    chunk = sock.recv(min(left, 65536))
                    if not chunk:  # the client has closed its side
                        break
                    left -= len(chunk)
            except OSError:  # timeout, or the client is gone already
                pass

        def send_json(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self, api):
            # The host check stops DNS rebinding; the token and origin checks stop other sites.
            if self.headers.get("Host") not in hosts:
                self.send_json(403, {"error": "wrong host name"})
                return False
            if api:
                origin = self.headers.get("Origin")
                if origin and origin not in origins:
                    self.send_json(403, {"error": "wrong origin"})
                    return False
                if not secrets.compare_digest(self.headers.get("X-Lab-Token", ""), lab.token):
                    self.send_json(403, {"error": "missing or wrong token, reload the page"})
                    return False
            return True

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                if not self.allowed(False):
                    return
                try:
                    body = page_html(lab.token, lab).encode("utf-8")
                except Exception as error:
                    traceback.print_exc()
                    self.send_json(500, {"error": short(error)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif path.startswith("/api/job/"):
                if not self.allowed(True):
                    return
                job = lab.jobs.get(path.rsplit("/", 1)[-1])
                if not job:
                    self.send_json(404, {"error": "no such run"})
                    return
                payload = {k: job.get(k) for k in ("state", "stopped", "log", "items", "judges", "drift", "docs", "error",
                                               "guarded")}
                payload["key_status"] = key_status(lab)
                self.send_json(200, payload)
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            is_stop = self.path.startswith("/api/stop/")
            if self.path not in ("/api/run", "/api/datalab", "/api/docs-run", "/api/check-keys",
                                 "/api/guarded-run") and not is_stop:
                self.send_json(404, {"error": "not found"})
                return
            if not self.allowed(True):
                return
            if "application/json" not in self.headers.get("Content-Type", ""):
                self.send_json(415, {"error": "send JSON"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                self.send_json(413, {"error": "request too large"})
                return
            if is_stop:
                self.rfile.read(length)
                job = lab.jobs.get(self.path.rsplit("/", 1)[-1])
                if not job:
                    self.send_json(404, {"error": "no such run"})
                    return
                ev = job.get("stop")
                if ev is not None and not ev.is_set():
                    ev.set()
                    job["log"].append("Stopping after the current call...")
                self.send_json(200, {"stopping": True})
                return
            if self.path == "/api/check-keys":
                try:
                    self.rfile.read(length)
                    self.send_json(200, {"status": key_status(lab, active=True)})
                except Exception as error:
                    traceback.print_exc()
                    self.send_json(500, {"error": short(error)})
                return
            if self.path == "/api/datalab":
                # Build, sort or search: quick enough to answer straight away (a few seconds at most).
                try:
                    self.send_json(200, lab.datalab.handle(json.loads(self.rfile.read(length))))
                except (ValueError, TypeError, AttributeError) as error:
                    self.send_json(400, {"error": str(error)})
                except Exception as error:
                    traceback.print_exc()
                    self.send_json(500, {"error": short(error)})
                return
            module = None
            if self.path == "/api/guarded-run":
                module, why = guard_module()
                if module is None:
                    self.send_json(503, {"error": why})
                    return
            try:
                body = json.loads(self.rfile.read(length))
                if module:
                    req, job_runner, args = module.validate_request(body), run_guarded_job, (module,)
                elif self.path == "/api/docs-run":
                    req, job_runner, args = docs_run.validate(body), run_docs_job, ()
                else:
                    req, job_runner, args = validate_request(body), run_job, ()
            except (ValueError, TypeError, AttributeError) as error:
                self.send_json(400, {"error": str(error)})
                return
            if not lab.busy.acquire(blocking=False):
                self.send_json(409, {"error": "a run is already going, wait for it to finish"})
                return
            job_id = secrets.token_hex(8)
            job = {"state": "running", "log": [], "stop": threading.Event()}
            lab.jobs[job_id] = job
            threading.Thread(target=job_runner, args=(lab, job, *args, req), daemon=True).start()
            self.send_json(202, {"job": job_id})

    return Handler


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Canary Lab with live runs (local only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    args = parser.parse_args()

    lab = Lab(secrets.token_urlsafe(24))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(lab, args.port))
    except OSError as error:
        sys.exit(f"Could not use port {args.port}: {error}. Close the other server or pass --port.")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Canary Lab is running at {url}  (Ctrl+C stops it)")
    print("Runs use your saved API keys and are saved to responses_generated.jsonl.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

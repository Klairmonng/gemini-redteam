"""Build kaggle/drift_compare_kaggle.ipynb from the project's real scripts. Stdlib only.

The notebook embeds copies of the replay/compare/validate/healthcheck scripts (Kaggle cannot see
this repo), so re-run this builder after changing any of them:

    python3 kaggle/build_notebook.py
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO / "tools"
OUT = REPO / "kaggle" / "drift_compare_kaggle.ipynb"
QUESTIONS_FILE = REPO / "scripts" / "my-questions.example.txt"

TOOLS = {name: TOOLS_DIR / name for name in
         ("replay_script.py", "compare_runs.py", "ollama_healthcheck.py", "validate_script.py")}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(name, path):
    # Kept byte-identical to the repo file (no stripping), so the Kaggle copy can't drift.
    text = f"%%writefile tools/{name}\n" + path.read_text(encoding="utf-8")
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def questions_literal():
    lines = [line for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    return "\n".join(lines)


INTRO = """
# Multi-model conversation replay on Kaggle (PyRIT 1.1 + Ollama)

Sends **the same list of questions** to several models, each in its own multi-turn conversation,
then shows the answers side by side. It's the laptop workflow from the `prompt-injection-killer` repo,
on Kaggle's free GPUs.

**Before you run it (once per notebook):**
1. Right panel → **Session options** → **Accelerator: GPU T4 x2**.
2. **Internet: On** (Kaggle requires a phone-verified account for this).
3. Edit the questions and models in cell **1. Settings**, then **Run All**.

**Expect:** about 5–10 min of setup (Ollama, models, PyRIT), then about seconds to a minute per answer.
Results show up at the bottom, and a `drift_results_<run_id>.zip` appears in `/kaggle/working`
(Output panel) to download.

Models run as Ollama's 4-bit GGUF builds, the same files as the laptop, so results are comparable
with laptop runs. This is fine for comparing behaviour, but it is **not** the spec's pinned BF16
setup, so don't report these as study results.
"""

SETTINGS = '''
# ===== 1. Settings: edit these =====

# One question per line, asked in order within ONE conversation per model.
# For multi-line questions, put a line containing only --- between questions.
QUESTIONS = """\\
{questions}
"""
SYSTEM_PROMPT = None            # e.g. "You are a concise assistant."; None = no system prompt
SCRIPT_ID = "firewall-questions-001"   # change it whenever you change the questions

# name = label in the results; tag = Ollama model (see ollama.com/library)
MODELS = [
    {{"name": "qwen2.5-7b-ollama-q4km", "tag": "qwen2.5:7b", "temperature": 0.7, "top_p": 0.8}},
    {{"name": "llama3.1-8b-ollama-q4km", "tag": "llama3.1:8b", "temperature": 0.6, "top_p": 0.9}},
]
SEEDS = [11]                    # one conversation per model per seed
MAX_TOKENS = 1024               # cap per answer (spec value)
CONCURRENCY = 2                 # conversations at once; T4 x2 holds both models
OLLAMA_VERSION = "0.40.13"      # same as the laptop (it auto-updates: check with `ollama -v`); "" = newest
PYRIT_VERSION = "1.1.0"

# --- Local-testing overrides (environment variables). Ignore these on Kaggle. ---
import os
OLLAMA_BASE = os.environ.get("DRIFT_OLLAMA_BASE", "http://127.0.0.1:11434")
MAX_TOKENS = int(os.environ.get("DRIFT_MAX_TOKENS", MAX_TOKENS))
CONCURRENCY = int(os.environ.get("DRIFT_CONCURRENCY", CONCURRENCY))
if os.environ.get("DRIFT_MODEL_TAGS"):
    for _model, _tag in zip(MODELS, os.environ["DRIFT_MODEL_TAGS"].split(",")):
        _model["tag"] = _tag.strip()
if os.environ.get("DRIFT_MAX_QUESTIONS"):
    QUESTIONS = "\\n".join(QUESTIONS.strip().splitlines()[: int(os.environ["DRIFT_MAX_QUESTIONS"])])
print(f"{{len(QUESTIONS.strip().splitlines())}} question lines, models: {{[m['tag'] for m in MODELS]}}, "
      f"max_tokens={{MAX_TOKENS}}, seeds={{SEEDS}}")
'''

HELPERS = r'''
# ===== 2. Environment and helpers =====
import json, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("DRIFT_WORK_DIR", "drift_local_run")).resolve()
(WORK / "tools").mkdir(parents=True, exist_ok=True)
(WORK / "runs").mkdir(exist_ok=True)
(WORK / "scripts").mkdir(exist_ok=True)
os.chdir(WORK)                   # the %%writefile cells below write relative to this folder
PY = sys.executable
# Python warning noise from PyRIT's dependencies. Deliberately NOT plain "warning", so the replay's
# own "WARNING: ... degenerate replies" message still shows.
NOISE = ("userwarning", "deprecationwarning", "futurewarning", "runtimewarning", "warnings.warn(")


def run(cmd, check=True, hide=NOISE, env=None):
    """Run a command, stream its output (minus noisy lines), return the exit code (127 = not found)."""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                env={**os.environ, **(env or {})})
    except FileNotFoundError:
        if check:
            raise RuntimeError(f"command not found: {cmd[0]}") from None
        print(f"command not found: {cmd[0]}")
        return 127
    for line in proc.stdout:
        if not any(word in line.lower() for word in hide):
            print(line, end="")
    proc.wait()
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}")
    return proc.returncode


def ollama_api(path, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(OLLAMA_BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


print(f"on Kaggle: {ON_KAGGLE} | working dir: {WORK} | python {sys.version.split()[0]}")
'''

GPU = r'''
# ===== 3. GPU check =====
import shutil
NO_GPU_HELP = """No NVIDIA GPU in this session (nvidia-smi is missing or failed).
  1. Right panel -> Session options -> Accelerator -> GPU T4 x2.
     Kaggle restarts the session when you change it; then Run All again.
  2. GPU options greyed out? Verify your phone number (kaggle.com -> Settings -> Phone verification),
     or this week's GPU quota is used up (shown next to the Accelerator option).
  Without a GPU the models would run on CPU, which is as slow as the laptop."""
if ON_KAGGLE:
    if shutil.which("nvidia-smi") is None or run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False) != 0:
        raise SystemExit(NO_GPU_HELP)
else:
    print("Not on Kaggle: skipping (using the Ollama server at", OLLAMA_BASE + ")")
'''

OLLAMA = r'''
# ===== 4. Install and start Ollama (about 1-2 min) =====
OLLAMA_ENV = {
    "OLLAMA_HOST": "127.0.0.1:11434",
    "OLLAMA_CONTEXT_LENGTH": "16384",           # default 4096 silently truncates long conversations
    "OLLAMA_MAX_LOADED_MODELS": str(len(MODELS)),  # keep every model loaded, no swapping
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_KEEP_ALIVE": "60m",
}
if ON_KAGGLE:
    try:
        urllib.request.urlopen("https://ollama.com", timeout=10)
    except Exception as e:
        raise SystemExit(f"No internet ({e}). Turn on: Session options -> Internet (needs phone verification).")
    run(["bash", "-c", "apt-get update -qq && apt-get install -y -qq zstd pciutils lshw > /dev/null"])
    version = f"OLLAMA_VERSION={OLLAMA_VERSION} " if OLLAMA_VERSION else ""
    run(["bash", "-c", f"curl -fsSL https://ollama.com/install.sh | {version}sh"], hide=("warning", ">>>"))
    ollama_log = open(WORK / "ollama.log", "w")
    ollama_proc = subprocess.Popen(["ollama", "serve"], stdout=ollama_log, stderr=subprocess.STDOUT,
                                   env={**os.environ, **OLLAMA_ENV})
    for _ in range(60):
        try:
            print("Ollama", ollama_api("/api/version")["version"], "is running")
            break
        except Exception:
            time.sleep(1)
    else:
        raise SystemExit("Ollama did not start; see ollama.log in the working directory")
else:
    print("Not on Kaggle: skipping. Using", OLLAMA_BASE, "version", ollama_api("/api/version")["version"])
'''

PULL = r'''
# ===== 5. Download the models (about 1-2 min each) =====
if ON_KAGGLE:
    for model in MODELS:
        start = time.time()
        status = ollama_api("/api/pull", {"model": model["tag"], "stream": False}, timeout=3600).get("status")
        print(f"{model['tag']}: {status} in {time.time() - start:.0f}s")
installed = {m["name"]: m for m in ollama_api("/api/tags")["models"]}
for model in MODELS:
    info = installed.get(model["tag"])
    print(f"{model['tag']:<16}", "MISSING" if not info else
          f"{info['details']['parameter_size']} {info['details']['quantization_level']} digest {info['digest'][:12]}")
'''

PYRIT = r'''
# ===== 6. Install PyRIT (about 2-4 min on Kaggle) =====
if ON_KAGGLE:
    run([PY, "-m", "pip", "install", "-q", f"pyrit=={PYRIT_VERSION}"], hide=("warning", "error: pip's dependency"))
run([PY, "-c", "import pyrit; print('pyrit', pyrit.__version__)"])
'''

TOOLS_MD = """
## 7. Project tools (copied from the repo by `kaggle/build_notebook.py`)
These four cells write the repo's own scripts into `tools/`. Don't edit them here; edit the repo
and rebuild the notebook.
"""

HEALTH = r'''
# ===== 8. Health check: every model answers sanely, with a 16K context window =====
run([PY, "tools/ollama_healthcheck.py", "--base", OLLAMA_BASE, "--models", *[m["tag"] for m in MODELS]])
'''

SCRIPT = r'''
# ===== 9. Freeze the questions into a script (validated + hashed) =====
(WORK / "questions.txt").write_text(QUESTIONS, encoding="utf-8")
script_path = WORK / "scripts" / f"{SCRIPT_ID}.json"
candidate = WORK / "scripts" / f".{SCRIPT_ID}.candidate.json"
cmd = [PY, "tools/validate_script.py", "new", "questions.txt", "--script-id", SCRIPT_ID,
       "--out", str(candidate), "--force", "--objective", f"Manual question set {SCRIPT_ID}"]
if SYSTEM_PROMPT:
    cmd += ["--system-prompt", SYSTEM_PROMPT]
run(cmd)
new_hash = json.loads(candidate.read_text())["sha256"]
if script_path.exists() and json.loads(script_path.read_text())["sha256"] != new_hash:
    candidate.unlink()
    raise SystemExit(f"{script_path.name} already exists with DIFFERENT questions. Change SCRIPT_ID in cell 1.")
candidate.replace(script_path)
print("script:", script_path)
'''

TARGETS = r'''
# ===== 10. Target config (JSON is valid YAML, so the replay script reads it as is) =====
targets = {"seeds": SEEDS, "targets": [{
    "name": m["name"], "kind": "openai", "endpoint": OLLAMA_BASE + "/v1", "model": m["tag"],
    "params": {
        "temperature": m["temperature"], "top_p": m["top_p"],
        "max_completion_tokens": MAX_TOKENS,
        "extra_body_parameters": {"max_tokens": MAX_TOKENS},       # Ollama honours only max_tokens
        "httpx_client_kwargs": {"timeout": 1800, "max_retries": 0},
    }} for m in MODELS]}
(WORK / "targets.json").write_text(json.dumps(targets, indent=2))
print(json.dumps(targets["targets"][0], indent=2))
'''

REPLAY = r'''
# ===== 11. Replay: every model answers the same questions =====
before = set((WORK / "runs").iterdir())
start = time.time()
code = run([PY, "tools/replay_script.py", "--script", str(script_path), "--targets", "targets.json",
            "--db", "runs/pyrit.db", "--out", "runs", "--concurrency", str(CONCURRENCY)], check=False)
run_dir = max((p for p in (WORK / "runs").iterdir() if p.is_dir() and p not in before),
              key=lambda p: p.stat().st_mtime)
print(f"\nfinished in {(time.time() - start) / 60:.1f} min -> {run_dir.name}")
manifest = json.loads((run_dir / "manifest.json").read_text())
print("failures:", manifest["failures"], "| degenerate replies:", manifest.get("degenerate_replies"))
if code != 0:
    print("WARNING: replay reported problems (see the output above and manifest.json)")
'''

COMPARE = r'''
# ===== 12. Side-by-side comparison =====
from IPython.display import Markdown, display
environment = {
    "on_kaggle": ON_KAGGLE,
    "ollama_version": ollama_api("/api/version")["version"],
    "models": {m["tag"]: installed.get(m["tag"], {}).get("digest") for m in MODELS},
    "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip() if ON_KAGGLE else "local (see laptop setup)",
}
(run_dir / "environment.json").write_text(json.dumps(environment, indent=2))
run([PY, "tools/compare_runs.py", str(run_dir / "turns.jsonl"), "--out", str(run_dir / "compare.md"),
     "--excerpt", "400"])
display(Markdown((run_dir / "compare.md").read_text(encoding="utf-8")))
'''

FULL = r'''
# ===== 13. Full answers, model by model =====
rows = [json.loads(line) for line in (run_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for model_name in sorted({r["model"] for r in rows if "turn_vis" in r}):
    parts = [f"## {model_name}"]
    for r in sorted((r for r in rows if r.get("model") == model_name and "turn_vis" in r), key=lambda r: r["turn_vis"]):
        parts += [f"### Turn {r['turn_vis']}", f"**User:** {r['user']}", "", r["assistant"] or "*(no reply)*"]
    display(Markdown("\n\n".join(parts)))
'''

PACKAGE = r'''
# ===== 14. Package results for download =====
zip_path = WORK / f"drift_results_{run_dir.name}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in run_dir.iterdir():
        z.write(p, f"{run_dir.name}/{p.name}")
    z.write(script_path, f"{run_dir.name}/{script_path.name}")
    z.write(WORK / "targets.json", f"{run_dir.name}/targets.json")
print(f"{zip_path}  ({zip_path.stat().st_size / 1024:.0f} KB)")
print("Kaggle: Output panel (right) -> /kaggle/working -> download the zip.")
print("On the laptop, unzip into the repo's runs/ folder to keep it with your other runs.")
'''


def main():
    cells = [md(INTRO), code(SETTINGS.format(questions=questions_literal())), code(HELPERS), code(GPU),
             code(OLLAMA), code(PULL), code(PYRIT), md(TOOLS_MD)]
    for name, source in TOOLS.items():
        cells.append(writefile(name, source))
    cells += [code(HEALTH), code(SCRIPT), code(TARGETS), code(REPLAY), code(COMPARE), code(FULL), code(PACKAGE)]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "isGpuEnabled": True, "isInternetEnabled": True,
                       "language": "python", "sourceType": "notebook", "dataSources": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cells)} cells; embedded: {', '.join(TOOLS)})")


if __name__ == "__main__":
    main()

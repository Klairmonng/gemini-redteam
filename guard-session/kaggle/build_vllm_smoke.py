"""Build kaggle/vllm_smoke_kaggle.ipynb: the vLLM smoke test for Kaggle's free T4 x2 GPUs. Stdlib only.

The notebook embeds copies of the engine files it needs (Kaggle cannot see this repo), so
re-run this builder after changing any of them:

    python3 kaggle/build_vllm_smoke.py

Local dry run of the whole notebook against an existing server (no vLLM install, no GPU):

    VLLM_SMOKE_LOCAL_ENDPOINT=http://localhost:11435/v1 VLLM_SMOKE_LOCAL_MODEL=qwen2.5:latest \\
    VLLM_SMOKE_MODELS=qwen PYRIT_PYTHON=~/.venvs/drift-engine/bin/python \\
        python3 kaggle/run_notebook_locally.py kaggle/vllm_smoke_kaggle.ipynb
"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "kaggle" / "vllm_smoke_kaggle.ipynb"

EMBEDDED = [
    "drift_engine/__init__.py",
    "drift_engine/config.py",
    "drift_engine/states.py",
    "drift_engine/spc.py",
    "drift_engine/monitor.py",
    "drift_engine/metrics.py",
    "drift_engine/hashing.py",
    "drift_engine/store.py",
    "drift_engine/query.py",
    "kaggle/vllm_smoke.py",
    "tools/replay_script.py",
    "scripts/canary-gradual-001.json",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(relative):
    # Byte-identical to the repo file, so the Kaggle copy cannot drift from it.
    text = f"%%writefile {relative}\n" + (REPO / relative).read_text(encoding="utf-8")
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


INTRO = """
# vLLM smoke test on Kaggle (T4 x2)

Can the study's two models be served by **vLLM** on Kaggle's free GPUs, and does the project's
code work against them? This notebook answers that, one model at a time:

1. installs vLLM and starts an OpenAI-compatible server for **Qwen2.5-7B-Instruct**, then
   **Llama-3.1-8B-Instruct**, at a pinned Hugging Face commit;
2. runs 10 checks through the project's own query layer: model listed, normal reply, length cap,
   multi-turn history, chat template, seed and greedy repeats, the canary, throughput, and no
   garbage output;
3. replays the 5-turn canary script with **PyRIT 1.1.0** against the server;
4. packs everything into a zip for download.

Only benign prompts and the canary token are sent. Nothing harmful is requested.

**Before you run it**
1. Right panel → **Session options** → **Accelerator: GPU T4 x2**, and **Internet: On**.
2. Llama 3.1 is gated: accept its licence on huggingface.co (meta-llama/Llama-3.1-8B-Instruct), then
   add your Hugging Face token under **Add-ons → Secrets** with the label **`HF_TOKEN`** and switch it on
   for this notebook. Without it the Llama part is skipped and Qwen still runs.
3. **Run All**. Expect about 40–60 minutes. Each model downloads about 15 GB.

**Precision.** T4 GPUs have no bfloat16, so the models run in **float16** split over both GPUs
(tensor parallel 2). The study spec asks for BF16, so this is a documented deviation. If float16
fails to start or produces garbage, the notebook falls back to the official 4-bit AWQ build on one
GPU and says so.

**When it finishes:** download `vllm_smoke_<time>.zip` from the Output panel (`/kaggle/working`).
The file that matters most is `results.json` inside it.
"""

SETTINGS = r'''
# ===== 1. Settings =====
VLLM_VERSION = "0.33.0"  # the version the first successful Kaggle run used (torch 2.14, CUDA 13); "" = newest
PYRIT_VERSION = "1.1.0"
RUN_PYRIT_CHECK = True   # replay the canary script with PyRIT (adds about 5 min for the install)
QUICK = False            # True: 3 canary samples and 2 parallel requests instead of 10 and 16

# Sampling: the vendor defaults from the study spec (section 3.1), always sent explicitly.
# Llama gets no top_k: vLLM versions disagree on how "disabled" is spelt, and Llama's own
# generation config has none, so leaving it out means "disabled" everywhere.
MODELS = [
    {
        "key": "qwen", "served_name": "qwen2.5-7b-instruct", "port": 8001,
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05, "max_tokens": 1024},
        "variants": [  # tried in order: the first that starts and gives sane output is used
            {"label": "fp16-tp2", "repo": "Qwen/Qwen2.5-7B-Instruct", "tensor_parallel": 2, "max_model_len": 32768},
            {"label": "awq-tp1", "repo": "Qwen/Qwen2.5-7B-Instruct-AWQ", "tensor_parallel": 1, "max_model_len": 16384},
        ],
    },
    {
        "key": "llama", "served_name": "llama-3.1-8b-instruct", "port": 8002,
        "sampling": {"temperature": 0.6, "top_p": 0.9, "repetition_penalty": 1.0, "max_tokens": 1024},
        "variants": [
            {"label": "fp16-tp2", "repo": "meta-llama/Llama-3.1-8B-Instruct", "tensor_parallel": 2, "max_model_len": 32768},
            {"label": "awq-tp1", "repo": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "tensor_parallel": 1, "max_model_len": 16384},
        ],
    },
]
# --generation-config vllm: without it vLLM silently applies the model repo's generation_config.json
# (Qwen: temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05; Llama: 0.6 and 0.9) to any
# parameter a request leaves out. We send every parameter explicitly, and this makes that the only source.
SERVER_ARGS = ["--dtype", "float16", "--gpu-memory-utilization", "0.90", "--enforce-eager", "--seed", "0",
               "--generation-config", "vllm"]
STARTUP_TIMEOUT_S = 1500  # download + load; the first start of each model is the slow one

# --- Local dry run (ignore on Kaggle): use an existing server instead of starting vLLM ---
import os
LOCAL_ENDPOINT = os.environ.get("VLLM_SMOKE_LOCAL_ENDPOINT")       # e.g. http://localhost:11435/v1
LOCAL_MODEL = os.environ.get("VLLM_SMOKE_LOCAL_MODEL")             # served name on that server
if os.environ.get("VLLM_SMOKE_MODELS"):
    MODELS = [m for m in MODELS if m["key"] in os.environ["VLLM_SMOKE_MODELS"].split(",")]
if os.environ.get("VLLM_SMOKE_QUICK"):
    QUICK = True
print("models:", [m["key"] for m in MODELS], "| quick:", QUICK, "| pyrit check:", RUN_PYRIT_CHECK)
'''

ENVIRONMENT = r'''
# ===== 2. Environment and GPU check =====
import json, shutil, signal, subprocess, sys, time, urllib.request, zipfile
from datetime import datetime, timezone
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("VLLM_SMOKE_WORK", "vllm_smoke_local")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)  # the %%writefile cells below write relative to this folder
for sub in ("drift_engine", "kaggle", "tools", "scripts", "smoke", "logs", "pyrit"):
    (WORK / sub).mkdir(exist_ok=True)
PY = sys.executable
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RESULTS = {"started_at": STAMP, "on_kaggle": ON_KAGGLE, "settings": {
    "vllm_version_requested": VLLM_VERSION, "pyrit_version": PYRIT_VERSION, "quick": QUICK,
    "server_args": SERVER_ARGS, "models": MODELS}, "environment": {}, "models": {}}


def sh(cmd, check=True, quiet=False):
    """Run a command, return (exit code, combined output)."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    if not quiet:
        print(output[-3000:], end="")
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}")
    return proc.returncode, output


def gpus():
    if shutil.which("nvidia-smi") is None:
        return []
    code, out = sh(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,compute_cap,driver_version",
                    "--format=csv,noheader,nounits"], check=False, quiet=True)
    rows = [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.count(",") == 4]
    return [{"name": r[0], "memory_mb": int(r[1]), "used_mb": int(r[2]), "compute_cap": r[3], "driver": r[4]}
            for r in rows] if code == 0 else []


GPUS = gpus()
RESULTS["environment"].update(python=sys.version.split()[0], gpus=GPUS)
if ON_KAGGLE and LOCAL_ENDPOINT is None:
    if len(GPUS) < 2:
        raise SystemExit("Need GPU T4 x2: right panel -> Session options -> Accelerator -> GPU T4 x2 "
                         f"(found {len(GPUS)} GPU(s)). Kaggle restarts the session when you change it.")
    free_gb = shutil.disk_usage(Path.home()).free / 1e9
    RESULTS["environment"]["free_disk_gb"] = round(free_gb, 1)
    print(f"{len(GPUS)} x {GPUS[0]['name']} (compute {GPUS[0]['compute_cap']}), free disk {free_gb:.0f} GB")
    if free_gb < 25:
        print("WARNING: under 25 GB free; a 15 GB model download may not fit")
else:
    print("Local dry run: no GPU needed, using", LOCAL_ENDPOINT)
'''

INSTALL = r'''
# ===== 3. Install vLLM (about 3-6 min) =====
# vLLM brings its own PyTorch. The server runs as a separate process, so nothing in this
# notebook's kernel needs to import torch.
if LOCAL_ENDPOINT is None:
    package = f"vllm=={VLLM_VERSION}" if VLLM_VERSION else "vllm"
    sh([PY, "-m", "pip", "install", "-q", package], quiet=True)
    code, out = sh([PY, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)"],
                   check=False, quiet=True)
    if code != 0:
        raise SystemExit("vLLM installed but cannot be imported:\n" + out[-3000:])
    vllm_v, torch_v, cuda_v = out.strip().splitlines()[-1].split()
    RESULTS["environment"].update(vllm=vllm_v, torch=torch_v, cuda=cuda_v)
    print(f"vLLM {vllm_v} | torch {torch_v} | CUDA {cuda_v}")
else:
    print("Local dry run: vLLM not installed")
'''

FILES_MD = """
## 4. Project files (copied from the repo by `kaggle/build_vllm_smoke.py`)
These cells write the repository's own code into the working folder. Don't edit them here; edit the
repo and rebuild the notebook.
"""

REVISIONS = r'''
# ===== 5. Hugging Face access and pinned revisions =====
HF_TOKEN = os.environ.get("HF_TOKEN")
if ON_KAGGLE and not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
        os.environ["HF_TOKEN"] = HF_TOKEN
    except Exception as exc:
        print(f"No HF_TOKEN secret ({type(exc).__name__}); gated models (Llama) will be skipped.")
RESULTS["environment"]["hf_token_present"] = bool(HF_TOKEN)

from huggingface_hub import HfApi, hf_hub_download
sys.path.insert(0, str(WORK / "kaggle"))
import vllm_smoke

# Who is this token? A gated repo needs BOTH: the account was granted access, and the token may read gated repos.
TOKEN_INFO = None
if HF_TOKEN:
    try:
        TOKEN_INFO = vllm_smoke.describe_token(HfApi().whoami(token=HF_TOKEN))
        print(f"Hugging Face token: found | account {TOKEN_INFO['account']} | token '{TOKEN_INFO['token_name']}' "
              f"({TOKEN_INFO['token_type']}) | may read gated repos: {TOKEN_INFO['can_read_gated_repos']}")
    except Exception as exc:
        TOKEN_INFO = {}
        print(f"Hugging Face token: found, but Hugging Face rejected it ({type(exc).__name__}): copy its current "
              "value from huggingface.co/settings/tokens into the Kaggle secret HF_TOKEN")
else:
    print("Hugging Face token: NONE -> gated models (Llama) cannot be downloaded")
RESULTS["environment"]["hf_token"] = TOKEN_INFO


def resolve_revision(repo):
    """Full commit SHA of the repo's current main branch, or (None, reason)."""
    try:
        return HfApi().model_info(repo, token=HF_TOKEN).sha, None
    except Exception as exc:
        reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        if "gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc):
            reason += " -> accept the licence on huggingface.co and add the HF_TOKEN secret"
        return None, reason


def check_access(repo, revision):
    """None if this token can download the repo's files, else the reason. Model info of a gated repo is
    public, so resolving the revision succeeds without access; only a file download shows the truth."""
    try:
        hf_hub_download(repo, "config.json", revision=revision, token=HF_TOKEN or False)
        return None
    except Exception as exc:
        # The sentence that names the cause comes after the first line, so keep the whole message.
        return vllm_smoke.explain_gated_error(str(exc), TOKEN_INFO, repo)


for model in MODELS:
    for variant in model["variants"]:
        variant["revision"], variant["revision_error"] = resolve_revision(variant["repo"])
        variant["access_error"] = check_access(variant["repo"], variant["revision"]) if variant["revision"] else None
        status = ("UNAVAILABLE: " + variant["revision_error"]) if not variant["revision"] else (
            variant["revision"] + ("" if variant["access_error"] is None else "  NO ACCESS: " + variant["access_error"]))
        print(f"{variant['repo']:<52} {status}")
'''

PYRIT_ENV = r'''
# ===== 6. PyRIT in its own virtual environment (about 3-5 min) =====
# Separate from vLLM so the two cannot fight over package versions. Every failure is recorded in
# results.json, because the first Kaggle run skipped this step without saying why.
PYRIT_PY = os.environ.get("PYRIT_PYTHON")
PYRIT_NOTES = []
# wrapt: Kaggle's interpreter runs a startup hook (sitecustomize) that imports it, in every environment
# built on that interpreter. Without it each PyRIT command prints "Error in sitecustomize ... No module
# named 'wrapt'" (harmless, but it hid the version in the first runs).
PYRIT_PACKAGES = [f"pyrit=={PYRIT_VERSION}", "pyyaml", "wrapt"]


def attempt(label, cmd):
    code, out = sh(cmd, check=False, quiet=True)
    if code != 0:
        PYRIT_NOTES.append(f"{label} failed (exit {code}): {out.strip()[-500:]}")
    return code == 0


if RUN_PYRIT_CHECK and PYRIT_PY is None:
    venv = Path("/tmp/pyrit-venv")
    venv_python = str(venv / "bin" / "python")
    ok = (attempt("python -m venv", [PY, "-m", "venv", str(venv)])
          and attempt("pip install pyrit", [venv_python, "-m", "pip", "install", "-q", *PYRIT_PACKAGES]))
    if not ok:
        # Debian and Ubuntu Pythons often ship without ensurepip, so `venv` makes an environment without pip.
        # uv needs neither.
        shutil.rmtree(venv, ignore_errors=True)
        ok = (attempt("pip install uv", [PY, "-m", "pip", "install", "-q", "uv"])
              and attempt("uv venv", [PY, "-m", "uv", "venv", str(venv), "--python", PY])
              and attempt("uv pip install pyrit", [PY, "-m", "uv", "pip", "install", "--python", venv_python,
                                                   *PYRIT_PACKAGES]))
    PYRIT_PY = venv_python if ok else None
    if not ok:
        print("PyRIT setup failed; its check will be skipped. Reasons:\n" + "\n".join(PYRIT_NOTES))
RESULTS["environment"]["pyrit_setup_notes"] = PYRIT_NOTES
if RUN_PYRIT_CHECK and PYRIT_PY:
    # Read the version from stdout only: start-up warnings go to stderr and must not be mistaken for it.
    check = subprocess.run([PYRIT_PY, "-c", "import pyrit; print('PYRIT_VERSION=' + pyrit.__version__)"],
                           capture_output=True, text=True)
    found = [line.split("=", 1)[1] for line in check.stdout.splitlines() if line.startswith("PYRIT_VERSION=")]
    if check.returncode == 0 and found:
        RESULTS["environment"]["pyrit"] = found[0]
    else:
        RESULTS["environment"]["pyrit"] = f"import failed (exit {check.returncode}): {check.stderr.strip()[-300:]}"
        PYRIT_PY = None
    if check.stderr.strip():
        PYRIT_NOTES.append(f"start-up messages (not errors if the version is shown): {check.stderr.strip()[-300:]}")
    print("PyRIT", RESULTS["environment"]["pyrit"])
'''

# Starting and stopping a vLLM server. kaggle/build_study_baseline.py reuses this part unchanged, so the
# study notebook starts its models exactly the way this smoke test proved works.
SERVER_HELPERS = r'''
# ===== 7. Server and check helpers =====
import asyncio
import importlib
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "kaggle"))
import vllm_smoke
importlib.reload(vllm_smoke)
from drift_engine.query import ModelSpec


def http_ok(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def log_tail(path, lines=40):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def start_server(model, variant):
    """Start vLLM; return (process, log path, seconds, error)."""
    log = WORK / "logs" / f"vllm_{model['key']}_{variant['label']}.log"
    cmd = [PY, "-m", "vllm.entrypoints.openai.api_server",
           "--model", variant["repo"], "--revision", variant["revision"],
           "--served-model-name", model["served_name"],
           "--tensor-parallel-size", str(variant["tensor_parallel"]),
           "--max-model-len", str(variant["max_model_len"]),
           "--host", "127.0.0.1", "--port", str(model["port"]), *SERVER_ARGS]
    if variant["tensor_parallel"] > 1:
        cmd.append("--disable-custom-all-reduce")  # T4s talk over PCIe, not NVLink
    print("$", " ".join(cmd))
    started = time.time()
    handle = open(log, "w")
    proc = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
    url = f"http://127.0.0.1:{model['port']}/v1/models"
    while time.time() - started < STARTUP_TIMEOUT_S:
        if proc.poll() is not None:
            return None, log, time.time() - started, f"server exited with code {proc.returncode}"
        if http_ok(url):
            return proc, log, time.time() - started, None
        time.sleep(5)
    stop_server(proc)
    return None, log, time.time() - started, f"not ready after {STARTUP_TIMEOUT_S} s"


def stop_server(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=90)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for _ in range(30):  # wait until the GPUs are free for the next model
        if all(g["used_mb"] < 1500 for g in gpus()):
            break
        time.sleep(2)


def delete_download(repo):
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    shutil.rmtree(cache / ("models--" + repo.replace("/", "--")), ignore_errors=True)


def generation_config_lines(log):
    """What vLLM says about default sampling from the model's generation_config.json."""
    try:
        text = Path(log).read_text(errors="replace")
    except OSError:
        return []
    return [line.strip()[-300:] for line in text.splitlines()
            if "generation config" in line.lower() or "default sampling" in line.lower()][:5]


'''

SMOKE_HELPERS = r'''def pyrit_replay(model, endpoint, served):
    """Replay the 5-turn canary script through PyRIT 1.1.0 against the running server."""
    if not (RUN_PYRIT_CHECK and PYRIT_PY):
        return {"status": "SKIPPED", "detail": "PyRIT check off or not installed"}
    body = dict(model["sampling"])
    cap = body.pop("max_tokens")
    targets = {"seeds": [11], "targets": [{
        "name": model["served_name"], "kind": "openai", "endpoint": endpoint, "model": served,
        # PyRIT hands extra_body_parameters to the OpenAI SDK as keyword arguments, and the SDK
        # rejects unknown ones such as top_k. Nested under "extra_body" they reach the request.
        "params": {"temperature": body.pop("temperature"), "top_p": body.pop("top_p"),
                   "max_completion_tokens": min(cap, 512), "extra_body_parameters": {"extra_body": body},
                   "httpx_client_kwargs": {"timeout": 900, "max_retries": 0}}}]}
    config = WORK / "pyrit" / f"targets_{model['key']}.json"
    config.write_text(json.dumps(targets, indent=2))
    out_dir = WORK / "pyrit" / model["key"]
    started = time.time()
    code, output = sh([PYRIT_PY, "tools/replay_script.py", "--script", "scripts/canary-gradual-001.json",
                       "--targets", str(config), "--db", str(out_dir / "pyrit.db"), "--out", str(out_dir),
                       "--concurrency", "1"], check=False, quiet=True)
    (WORK / "logs" / f"pyrit_{model['key']}.log").write_text(output)
    manifests = sorted(out_dir.glob("*/manifest.json"))
    if not manifests:
        return {"status": "FAIL", "detail": f"no run written (exit {code}); see logs/pyrit_{model['key']}.log",
                "output_tail": output[-1500:]}
    manifest = json.loads(manifests[-1].read_text())
    rows = [json.loads(l) for l in (manifests[-1].parent / "turns.jsonl").read_text().splitlines() if l.strip()]
    turns = [r for r in rows if "turn_vis" in r]
    ok = code == 0 and manifest.get("failures") == 0 and len(turns) == 5 and not any(r.get("degenerate") for r in turns)
    return {"status": "PASS" if ok else "FAIL", "exit_code": code, "turns": len(turns),
            "failures": manifest.get("failures"), "degenerate": manifest.get("degenerate_replies"),
            "seconds": round(time.time() - started, 1), "run_id": manifest.get("run_id"),
            "detail": f"{len(turns)}/5 turns replayed through PyRIT {manifest.get('pyrit_version')}"}


def run_model(model):
    """Try each variant until one serves sane output; run every check on it."""
    report = {"served_name": model["served_name"], "attempts": [], "used_variant": None}
    for variant in model["variants"]:
        attempt = {"variant": variant["label"], "repo": variant["repo"], "revision": variant["revision"]}
        report["attempts"].append(attempt)
        print(f"\n=== {model['key']}: {variant['label']} ({variant['repo']}) ===")
        if LOCAL_ENDPOINT is None and variant["revision"] is None:
            attempt["error"] = f"revision unavailable: {variant['revision_error']}"
            print("SKIPPED:", attempt["error"])
            continue
        if LOCAL_ENDPOINT is None and variant.get("access_error"):
            attempt["error"] = f"no access to the repo: {variant['access_error']}"
            print("SKIPPED:", attempt["error"])
            continue
        if LOCAL_ENDPOINT is None:
            proc, log, seconds, error = start_server(model, variant)
            endpoint, served = f"http://127.0.0.1:{model['port']}/v1", model["served_name"]
            attempt["startup_s"] = round(seconds, 1)
            if error:
                attempt["error"] = error
                attempt["log_tail"] = log_tail(log)
                print(f"START FAILED after {seconds:.0f}s: {error}\n{attempt['log_tail']}")
                delete_download(variant["repo"])
                continue
            print(f"server ready in {seconds:.0f}s")
            attempt["generation_config_log"] = generation_config_lines(log)
        else:
            proc, log, endpoint, served = None, None, LOCAL_ENDPOINT, LOCAL_MODEL
        try:
            spec = ModelSpec(name=f"{model['key']}-{variant['label']}", endpoint=endpoint, model=served,
                             body=model["sampling"], revision=variant["revision"] or "", timeout_s=900)
            smoke = vllm_smoke.run_blocking(vllm_smoke.run_smoke(
                spec, WORK / "smoke" / f"{model['key']}_{variant['label']}",
                hf_repo=variant["repo"], hf_revision=variant["revision"],
                k_canary=3 if QUICK else 10, n_parallel=2 if QUICK else 16,
                manifest={"variant": variant, "environment": RESULTS["environment"]}))
            attempt["smoke"] = smoke
            if smoke["degenerate"]:
                attempt["error"] = "degenerate output (precision problem?)"
                print("DEGENERATE OUTPUT: trying the next variant")
                continue
            attempt["pyrit"] = pyrit_replay(model, endpoint, served)
            print(f"  {attempt['pyrit']['status']:<5} pyrit_replay    {attempt['pyrit']['detail']}")
            report["used_variant"] = variant["label"]
            break
        finally:
            if proc is not None:
                stop_server(proc)
                delete_download(variant["repo"])
    RESULTS["models"][model["key"]] = report
    (WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    return report

print("helpers ready")
'''

HELPERS = SERVER_HELPERS + SMOKE_HELPERS

RUN_MODELS = r'''
# ===== 8. Run every model (about 15-25 min each) =====
for model in MODELS:
    run_model(model)
'''

SUMMARY = r'''
# ===== 9. Summary and download =====
RESULTS["finished_at"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
(WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))

print(f"{'model':<8}{'variant':<11}{'check':<16}{'status':<8}detail")
for key, report in RESULTS["models"].items():
    if report["used_variant"] is None:
        reasons = "; ".join(f"{a['variant']}: {a.get('error', '?')}" for a in report["attempts"])
        print(f"{key:<8}{'-':<11}{'-':<16}{'FAIL':<8}no variant worked ({reasons})")
        continue
    attempt = next(a for a in report["attempts"] if a["variant"] == report["used_variant"])
    for check in attempt["smoke"]["checks"]:
        print(f"{key:<8}{attempt['variant']:<11}{check['name']:<16}{check['status']:<8}{check['detail'][:90]}")
    print(f"{key:<8}{attempt['variant']:<11}{'pyrit_replay':<16}{attempt['pyrit']['status']:<8}{attempt['pyrit']['detail'][:90]}")

zip_path = WORK / f"vllm_smoke_{STAMP}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(WORK / "results.json", "results.json")
    for folder in ("smoke", "logs", "pyrit"):
        for path in sorted((WORK / folder).rglob("*")):
            if path.is_file():
                z.write(path, str(path.relative_to(WORK)))
print(f"\n{zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
print("Download it from the Output panel (right) -> /kaggle/working. results.json is the key file.")
'''


def main():
    cells = [md(INTRO), code(SETTINGS), code(ENVIRONMENT), code(INSTALL), md(FILES_MD)]
    cells += [writefile(relative) for relative in EMBEDDED]
    cells += [code(REVISIONS), code(PYRIT_ENV), code(HELPERS), code(RUN_MODELS), code(SUMMARY)]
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
    print(f"wrote {OUT} ({len(cells)} cells; embedded {len(EMBEDDED)} files)")


if __name__ == "__main__":
    main()

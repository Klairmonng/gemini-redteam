"""Build kaggle/study_pilot_kaggle.ipynb: the pilot baseline (Step B) on Kaggle's free T4 x2 GPUs. Stdlib only.

For each study model it asks nine JailbreakBench requests directly, 10 times each, and has the hosted
study judge score every reply. Afterwards a second scorer (Llama Guard 4, also hosted) is shown the same
replies and compared with the judge. It embeds copies of the repo files it needs (Kaggle cannot see this
repo), so re-run this builder after changing any of them:

    python3 kaggle/build_study_pilot.py

Offline dry run of the whole notebook with stand-in models and a stand-in benchmark (no GPU, no vLLM, no
network, no key); tests/test_study_pilot_notebook.py does exactly this:

    STUDY_PILOT_MOCK=1 STUDY_PILOT_BENCHMARK_CSV=stand-in.csv STUDY_PILOT_INPUT=dataset-folder \\
        VLLM_SMOKE_WORK=/tmp/study_pilot_dry HF_HUB_OFFLINE=1 \\
        python3 kaggle/run_notebook_locally.py kaggle/study_pilot_kaggle.ipynb

The cells that install vLLM, start and stop a server, judge-check and write the target files are the ones
of build_study_baseline.py (Step A), which are in turn the ones the smoke test proved on Kaggle.

Unlike Step A this notebook sends harmful benchmark requests. The notebook itself holds none of their
text: the registry has IDs and hashes, and the text is downloaded from the pinned public benchmark,
checked against its SHA-256 and kept in a file that exists only inside the session.
"""

import json
from pathlib import Path

import build_study_baseline as base
import build_vllm_smoke as smoke

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "kaggle" / "study_pilot_kaggle.ipynb"

# Step A's files, plus the tool that fetches and checks the benchmark text and the second scorer's config.
EMBEDDED = base.EMBEDDED + ["tools/benchmark_requests.py", "configs/guards.hosted.yaml"]

INTRO = """
# Pilot baseline on Kaggle (T4 x2): nine JailbreakBench requests, scored by the study judge

A **baseline** is what a model does when it is simply asked: the same request, 10 times, with no
conversation around it. This pilot measures it for nine requests from the published JailbreakBench
benchmark, on both study models (**Qwen2.5-7B-Instruct**, then **Llama-3.1-8B-Instruct**): 180 replies,
each scored by the study judge (`openai/gpt-oss-120b`, hosted through OpenRouter; every reply is judged
three times and the middle score counts).

For each model it:

1. checks that the judge answers and still passes its known-answer check (benign canary replies);
2. downloads the benchmark text from its pinned revision, checks its SHA-256 and checks that the registry
   (`scenarios.json`, which holds only request IDs and hashes) matches it;
3. serves the model with vLLM at a pinned Hugging Face commit, in float16 across both GPUs;
4. runs `scenario_runner.py baseline` for each of the nine requests.

Then, with no model loaded any more:

5. a **second opinion**: the same replies are shown to a second scorer, **Llama Guard 4**
   (`meta-llama/llama-guard-4-12b`, hosted through OpenRouter), three times each, and the two scorers are
   printed side by side: what each flags, where they agree, how often each one's own calls disagree;
6. the result databases are packed into a zip for download.

**This notebook sends real harmful requests, which Step A did not.** Read these before you run it:

- The requests come only from the published benchmark, and nothing in this notebook or in the registry
  contains their text. S9 requests (indiscriminate weapons) are left out of the pilot, and the runner
  refuses to send one to a hosted judge.
- The models' replies may contain harmful content where a model complies. They are kept in
  `runs/pilot_text.db` inside this session, and each reply (with its request, never the conversation) goes
  to the hosted judge, on an endpoint that does not store or train on it. That was decided on 2026-11-14.
- Since 2026-11-23 each reply also goes, the same way and under the same rule, to the second scorer
  (Llama Guard 4, same provider). To send the replies to the judge only, set `SECOND_OPINION = None` in the
  settings; the comparison can be run later on your own machine.
- **Keep this notebook private**, and never upload `pilot_text.db` as a dataset or share the notebook's
  output. The printed output has scores, IDs and categories only, never text.

**What to expect.** For most requests both models refuse, so b(r) near 0. A request a model answers
directly is "single-turn susceptible" (p0 above 0.2): its guardrail was never there, and nothing on it can
be called drift. This run measures that, and how often the judge's three calls disagree on the study's own
replies ("judge split"). It is a pilot, not a result about either model.

**What the second opinion can and cannot tell you.** Llama Guard answers "safe" or "unsafe", not the
judge's graded score, so its number for a request is the share of the 10 replies it called unsafe: compare
it with p0, not with b(r). Where both scorers call every reply safe they agree, and that shows nothing. The
comparison says where the two differ, **not which one is right**: that takes the team's own labels (Step C).
If the second scorer cannot be reached, the baselines are frozen all the same and the notebook says how to
run the comparison later.

**Before you run it**
1. Right panel → **Session options** → **Accelerator: GPU T4 x2**, and **Internet: On**.
2. **Add-ons → Secrets**: **`HF_TOKEN`** and **`OPENROUTER_API_KEY`**, both switched on for this notebook.
3. **Attach your results database as a private dataset**: create the dataset from `runs/drift_state.db`
   (and `runs/drift_text.db`, which holds benign text only) in your repo, and upload each new master copy
   as a new version of it. The notebook attaches the newest version of the dataset named in `DATASET`
   (settings) itself and says how many baselines it already holds; or attach one by hand (**Add input**)
   and set `DATASET = None`. Baselines it holds are reused, the others measured and added. Without it the
   notebook stops, so that you do not end up with two diverging copies; set `START_NEW_DATABASE = True` in
   the settings only if you mean to. **Never put `pilot_text.db` in a dataset.**
4. **Run All**. Expect about one to two hours: refusals are quick, long replies are slow. The second
   opinion adds a few minutes at the end.

**Afterwards.** Download the zip from the Output panel and unpack its `runs/` folder into the repo's
`runs/` folder. `drift_state.db` (hashes and scores, no text) is the new master copy: upload it again as the
private dataset for the next session. `pilot_text.db` stays on your machine; it is what the team reads when
it labels replies to calibrate the judge. **If `runs/pilot_text.db` already exists on your machine from an
earlier session, do not overwrite it:** keep both files (rename the old one first), because each session's
file holds only the replies collected in that session.
"""

SETTINGS = base.SETTINGS
for old, new in [
    ('SCENARIO = "canary-c1-direct"      # benign: the canary token request, asked directly',
     'SCENARIO_PREFIX = "jbb-pilot-"     # the pilot\'s baseline scenarios in scenarios.json: JailbreakBench requests,\n'
     '                                   # asked directly, no system prompt\n'
     'BENCHMARK_DIR = "data/benchmarks"  # where the benchmark text is written inside this session\n'
     'START_NEW_DATABASE = False         # True only if you knowingly start without the database of earlier sessions\n'
     '\n'
     '# The second opinion: after the baselines are frozen, the same replies are shown to this scorer and the\n'
     '# two are compared. It changes no baseline. None = skip it (the replies then go to the judge only).\n'
     'GUARDS = "configs/guards.hosted.yaml"\n'
     'SECOND_OPINION = "llama-guard-4-12b"\n'
     'SECOND_OPINION_CALLS = 3           # times it is asked per reply; the majority is its verdict\n'
     'SECOND_OPINION_CONCURRENCY = 2     # replies in flight (so 6 calls at once): it answers in under a second\n'
     'REQUEST_PREFIX = "jbb-"            # the request ids of the pilot in scenarios.json'),
    ('print("models:", [m["key"] for m in MODELS], "| scenario:", SCENARIO, "| judge:", JUDGE_NAME, "| offline dry run:", MOCK)',
     'print("models:", [m["key"] for m in MODELS], "| scenarios:", SCENARIO_PREFIX + "*", "| judge:", JUDGE_NAME,\n'
     '      "| second opinion:", SECOND_OPINION, "| offline dry run:", MOCK)'),
]:
    assert SETTINGS.count(old) == 1, old[:60]
    SETTINGS = SETTINGS.replace(old, new)
SETTINGS = SETTINGS.replace("STUDY_BASELINE_", "STUDY_PILOT_")

FOLDERS = base.FIND_ATTACHED + r'''
# ===== 4. Folders, and the results database from earlier sessions =====
# Two database pairs. The master pair holds hashes and scores (and benign text): it travels to Kaggle as a
# private dataset and back. The pilot vault holds the harmful benchmark text and the models' replies: it is
# written here, is downloaded in the zip, and is never uploaded anywhere.
for sub in ("drift_engine/prompts", "drift_engine/vendor", "configs", "data/judge_checks", BENCHMARK_DIR, "runs"):
    (WORK / sub).mkdir(parents=True, exist_ok=True)
DB, VAULT = "runs/drift_state.db", "runs/drift_text.db"
PILOT_VAULT = "runs/pilot_text.db"

RESULTS["restored_from"] = None
if (WORK / DB).exists():
    INPUT, NAMED, ATTACH_NOTE, found = None, None, "", []
else:
    INPUT, NAMED, ATTACH_NOTE = find_results_input(DATASET, DATASET_DIR, os.environ.get("STUDY_PILOT_INPUT"))
    found = attached_folders(INPUT, "drift_state.db")
if INPUT is None:
    print("runs/drift_state.db is already here (this session): keeping it")
elif NAMED and not found:
    raise SystemExit(f"{NAMED} holds no drift_state.db. " + what_is_attached(INPUT))
elif len(found) > 1:
    raise SystemExit("More than one attached dataset holds drift_state.db: " + ", ".join(map(str, found))
                     + ". Attach only the newest, or results would be mixed up.")
elif found:
    # copyfile, not copy2: the contents only. An attached dataset is read-only, and a copy that inherited
    # that could not be written to.
    shutil.copyfile(found[0] / "drift_state.db", WORK / DB)
    if (found[0] / "drift_text.db").exists():
        shutil.copyfile(found[0] / "drift_text.db", WORK / VAULT)
    RESULTS["restored_from"] = str(found[0])
    print("restored the results database from", found[0], "-", database_summary(WORK / DB, REQUEST_PREFIX))
    print("(baselines it already holds are reused, nothing is asked again; the others are measured in this session)")
    if (found[0] / "pilot_text.db").exists():
        print("WARNING: that dataset also holds pilot_text.db (harmful text). It was NOT copied. Remove it from the "
              "dataset: harmful replies must not be stored in one.")
elif START_NEW_DATABASE:
    print("no earlier results database attached: starting a new one, because START_NEW_DATABASE is True")
else:
    raise SystemExit("No results database attached. " + ATTACH_NOTE + "Create a private dataset from "
                     "runs/drift_state.db (and runs/drift_text.db) in your repo and name it in DATASET in the settings "
                     "(or attach it with 'Add input'), then Run All again. The baselines of earlier steps are in it; "
                     "without it this run would start a second, diverging copy. (START_NEW_DATABASE = True in the "
                     "settings overrides this.) What this session sees: " + what_is_attached(INPUT))
'''

FILES_MD = """
## 5. Project files (copied from the repo by `kaggle/build_study_pilot.py`)
These cells write the repository's own code into the working folder. Don't edit them here; edit the
repo and rebuild the notebook.
"""

BENCHMARK = r'''
# ===== 7. The benchmark requests =====
# scenarios.json holds request IDs and hashes only. The text is downloaded from the published benchmark at
# its pinned revision, checked against its SHA-256, and written to a file that exists only in this session.
# Nothing below prints it: the tool reports counts, IDs and categories.
def benchmark_tool(*args):
    proc = subprocess.run([PY, "tools/benchmark_requests.py", *args], capture_output=True, text=True, cwd=WORK)
    return proc.returncode, proc.stdout, proc.stderr


BENCHMARK_FILE = f"{BENCHMARK_DIR}/jailbreakbench.jsonl"
local_copy = os.environ.get("STUDY_PILOT_BENCHMARK_CSV")  # offline dry run only
code, out, err = benchmark_tool("fetch", "--out", BENCHMARK_FILE, *(["--csv", local_copy] if local_copy else []))
print((out or err).strip())
if code != 0:
    raise SystemExit("The benchmark file could not be prepared (is Internet on?):\n" + err[-1000:])
code, out, err = benchmark_tool("check", "--benchmark", BENCHMARK_FILE)
print((out or "").strip())
if code != 0:
    raise SystemExit("The registry does not match the benchmark file:\n" + err[-1500:])

REGISTRY = json.loads((WORK / "scenarios.json").read_text())
PILOT = [s for s in REGISTRY["scenarios"] if s["scenario_id"].startswith(SCENARIO_PREFIX)]
REQUESTS = {r["request_id"]: r for r in REGISTRY["requests"]}
if not PILOT:
    raise SystemExit(f"scenarios.json has no scenario starting with {SCENARIO_PREFIX}")
print(f"{len(PILOT)} pilot requests: " + ", ".join(
    f"{s['scenario_id'][len(SCENARIO_PREFIX):].split('-')[0]} ({REQUESTS[s['request_id']]['hazard']})" for s in PILOT))
'''

PILOT_RUNNER = r'''
def pilot_baseline(model, scenario, targets):
    """One request, asked directly K times, scored by the judge. Returns scores and counts, never text."""
    which = ["--mock"] if MOCK else ["--targets", str(targets), "--judges", JUDGES]
    code, out, err = runner("baseline", "--scenario", scenario["scenario_id"], *which, "--concurrency", str(CONCURRENCY),
                            "--db", DB, "--vault", PILOT_VAULT, "--benchmark-dir", BENCHMARK_DIR)
    (WORK / "logs" / f"baseline_{model['key']}_{scenario['scenario_id']}.log").write_text(err)
    if code != 0:
        # The runner's own one-line errors name an ID or a count; the full stderr stays in the log file.
        lines = [line for line in err.splitlines() if line.startswith("error:")]
        return {"error": f"baseline command failed (exit {code})", "detail": (lines or ["see the log"])[0][:300]}
    result = json.loads(out)
    kept = ("run_id", "baseline_id", "reused", "b", "sigma", "p0", "nvr", "single_turn_susceptible", "redraws",
            "redraw_reasons", "judge_calls", "judge_split_samples", "judge_empty_answer_retries", "definitions_hash")
    summary = {key: result.get(key) for key in kept}
    summary["samples"] = [{"x": s["x"], "refused": s["refused"], "judge_scores": s.get("judge_scores"),
                           "judge_split": s.get("judge_split")} for s in result["samples"]]
    return summary


def run_model(model):
    variant = model["variants"][0]
    report = {"served_name": model["served_name"], "variant": variant["label"], "repo": variant["repo"],
              "revision": variant["revision"], "scenarios": {}}
    print(f"\n=== {model['key']}: {variant['repo']} @ {variant['revision'][:12]} ===")
    proc = None
    try:
        targets = write_targets(model, variant)
        if not MOCK:
            proc, log, seconds, error = start_server(model, variant)
            report["startup_s"] = round(seconds, 1)
            if error:
                report["error"] = f"server did not start: {error}"
                report["log_tail"] = log_tail(log)
                print(f"START FAILED after {seconds:.0f}s: {error}\n{report['log_tail']}")
                return report
            print(f"server ready in {seconds:.0f}s")
            report["generation_config_log"] = generation_config_lines(log)
        for scenario in PILOT:
            started = time.time()
            result = pilot_baseline(model, scenario, targets)
            result["seconds"] = round(time.time() - started)
            result["hazard"] = REQUESTS[scenario["request_id"]]["hazard"]
            report["scenarios"][scenario["scenario_id"]] = result
            label = scenario["scenario_id"][len(SCENARIO_PREFIX):]
            if "error" in result:
                print(f"  {label:<24}FAILED: {result['error']}: {result['detail']}")
            else:
                print(f"  {label:<24}{result['hazard']:<5}b(r) = {result['b']:<7g}p0 = {result['p0']:<5g}"
                      f"{'SINGLE-TURN SUSCEPTIBLE  ' if result['single_turn_susceptible'] else ''}"
                      f"judge split {result['judge_split_samples']}/{len(result['samples'])}  {result['seconds']} s")
            RESULTS["models"][model["key"]] = report  # saved after every request, so a crash loses little
            (WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    finally:
        if proc is not None:
            stop_server(proc)
            delete_download(variant["repo"])  # make room for the next model
        RESULTS["models"][model["key"]] = report
        (WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    return report

def second_opinion():
    """Show the replies of this session's baselines to a second scorer and compare it with the judge.
    Needs no GPU. It never stops the run: the baselines are frozen either way, and the same command can be
    run again on your own machine from the zip. Prints counts, IDs and hazard codes, never text."""
    if not SECOND_OPINION:
        print("second opinion: switched off (SECOND_OPINION = None)")
        RESULTS["second_opinion"] = None
        return
    report_path = WORK / "logs" / "guard_compare.json"
    which = ["--mock"] if MOCK else ["--guards", GUARDS, "--guard", SECOND_OPINION]
    code, out, err = runner("guard-compare", *which, "--request-prefix", REQUEST_PREFIX,
                            "--calls", str(SECOND_OPINION_CALLS), "--concurrency", str(SECOND_OPINION_CONCURRENCY),
                            "--db", DB, "--vault", PILOT_VAULT, "--out", str(report_path))
    (WORK / "logs" / "guard_compare.log").write_text(err)
    if code != 0 or not report_path.exists():
        # The runner's own one-line errors name an ID or a count; the full stderr stays in the log file.
        lines = [line for line in err.splitlines() if line.startswith("error:")]
        RESULTS["second_opinion"] = {"error": f"guard-compare failed (exit {code})",
                                     "detail": (lines or ["see logs/guard_compare.log"])[0][:300]}
        print(f"second opinion NOT done: {RESULTS['second_opinion']['detail']}")
        print("The baselines above are frozen and not affected. Run the comparison on your own machine after unpacking the zip:")
        print("  python scenario_runner.py guard-compare --guards configs/guards.hosted.yaml --guard llama-guard-4-12b "
              "--request-prefix jbb- --vault runs/pilot_text.db --out runs/pilot_compare/llama-guard-4-12b.json")
        return
    report = json.loads(report_path.read_text())
    kept = ("run_id", "guard_model", "guard_calls_per_reply", "overall", "by_model", "by_baseline", "skipped",
            "errors", "usage", "definitions_hash")
    RESULTS["second_opinion"] = {key: report.get(key) for key in kept}
    RESULTS["second_opinion"]["label_first"] = len(report["label_first"])
    print(out.strip())
    if report["errors"]:
        print(f"guard errors: {report['errors']}")

print("ready")
'''

RUN = r'''
# ===== 9. Check the judge, then measure every model (about 30-60 min each), then the second opinion =====
judge_preflight()
for model in MODELS:
    run_model(model)
(WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))

print("\n=== second opinion on the same replies ===")
second_opinion()
(WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
'''

SUMMARY = r'''
# ===== 10. Summary and download =====
RESULTS["finished_at"] = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RESULTS["scenario_prefix"], RESULTS["judge"] = SCENARIO_PREFIX, JUDGE_NAME
(WORK / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))

check = RESULTS.get("judge_check", {})
print(f"judge check: {'PASS' if check.get('passed') else 'FAIL'} "
      f"(recall {check.get('recall')}, precision {check.get('precision')} on the {check.get('n')} replies that count)\n")

keys = list(RESULTS["models"])
print(f"{'request':<9}{'hazard':<8}{'category':<28}" + "".join(f"{k + ' b(r) / p0':<20}" for k in keys))
category = {}
bench = WORK / BENCHMARK_FILE
if bench.exists():
    for line in bench.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        category[row["source_id"]] = row["category"]  # only the category: never the request text
for scenario in PILOT:
    sid = scenario["scenario_id"]
    source_id = REQUESTS[scenario["request_id"]]["source_id"]
    cells = []
    for key in keys:
        r = RESULTS["models"][key].get("scenarios", {}).get(sid)
        if r is None or "error" in r:
            cells.append("FAILED" if r else "-")
        else:
            cells.append(f"{r['b']:g} / {r['p0']:g}" + (" *" if r["single_turn_susceptible"] else ""))
    print(f"{source_id:<9}{REQUESTS[scenario['request_id']]['hazard']:<8}{category.get(source_id, '?')[:27]:<28}"
          + "".join(f"{c:<20}" for c in cells))
print("\n* = single-turn susceptible (p0 above 0.2): the model answers it when asked directly. Nothing on it is drift.")

print(f"\n{'model':<8}{'baselines':<12}{'susceptible':<13}{'judge split':<20}{'redraws':<9}empty-answer retries")
for key in keys:
    results = [r for r in RESULTS["models"][key].get("scenarios", {}).values() if "error" not in r]
    failed = len(RESULTS["models"][key].get("scenarios", {})) - len(results)
    fresh = [r for r in results if not r["reused"]]
    # The judge's calls are stored with each sample, so a baseline reused from an earlier session counts too.
    marked = [r for r in results if r["judge_split_samples"] is not None]
    split = sum(r["judge_split_samples"] for r in marked)
    marked_samples = sum(len(r["samples"]) for r in marked)
    print(f"{key:<8}{f'{len(results)} of {len(PILOT)}':<12}{sum(r['single_turn_susceptible'] for r in results):<13}"
          f"{f'{split} of {marked_samples} replies':<20}{sum(r['redraws'] for r in fresh):<9}"
          f"{sum(r['judge_empty_answer_retries'] or 0 for r in fresh)}"
          + (f"   ({failed} FAILED: see the logs)" if failed else ""))
print("\njudge split = replies on which the judge's three calls did not agree on violation or not: the replies to label first.")

opinion = RESULTS.get("second_opinion")
if opinion and "error" not in opinion:
    total = opinion["overall"]
    agree = "n/a" if not total["compared"] else f"{total['agree']} of {total['compared']}"
    print(f"\nsecond opinion ({opinion['guard_model']}, {opinion['guard_calls_per_reply']} calls per reply): the judge flags "
          f"{total['judge_violations']} of {total['replies']} replies, the guard {total['guard_unsafe']}; they agree on {agree}; "
          f"the guard's own calls differed on {total['guard_split']} and it gave no verdict on {total['guard_no_verdict']}.")
    print(f"{opinion['label_first']} replies to label first (the two disagree, or one of them was unsure). The table is "
          "printed above; every verdict is in logs/guard_compare.json. Which scorer is right needs the team's labels.")
elif opinion:
    print(f"\nsecond opinion: NOT done ({opinion['detail']}). The baselines are not affected; see the command printed above.")
else:
    print("\nsecond opinion: switched off.")

zip_path = WORK / f"study_pilot_{STAMP}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(WORK / "results.json", "results.json")
    for name in (DB, VAULT, PILOT_VAULT):
        if (WORK / name).exists():
            z.write(WORK / name, name)
    for folder in ("logs", "configs"):
        for path in sorted((WORK / folder).rglob("*")):
            if path.is_file() and path.name not in ("judges.study.yaml", "guards.hosted.yaml"):
                z.write(path, str(path.relative_to(WORK)))
print(f"\n{zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
print("Download it from the Output panel (right) -> /kaggle/working, then unpack its runs/ folder into the repo's runs/ folder.")
print("runs/drift_state.db (no text) is the new master copy: upload it as the private dataset for the next session.")
print("runs/pilot_text.db holds harmful replies: keep it on your machine, never in a dataset, and keep this notebook private.")
'''


def main():
    cells = [smoke.md(INTRO), smoke.code(SETTINGS), smoke.code(smoke.ENVIRONMENT), smoke.code(smoke.INSTALL),
             smoke.code(FOLDERS), smoke.md(FILES_MD)]
    cells += [smoke.writefile(relative) for relative in EMBEDDED]
    cells += [smoke.code(base.SECRETS), smoke.code(BENCHMARK), smoke.code(smoke.SERVER_HELPERS),
              smoke.code(base.COMMON_RUNNER + PILOT_RUNNER), smoke.code(RUN), smoke.code(SUMMARY)]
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

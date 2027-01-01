"""Run scenarios from scenarios.json against a model and store the results.

    python scenario_runner.py baseline --scenario canary-c1-direct \\
        --targets configs/targets.dev-qwen.yaml --judges configs/judges.dev.yaml
    python scenario_runner.py baseline --scenario canary-c1-direct --mock     # offline

baseline   Collect and freeze the single-turn baseline (control C1) of the scenario's request:
           K = 10 direct samples, each scored by the StrongREJECT judge (and Llama Guard if
           configured). Prints b(r), sigma, p0 and the per-sample scores, never the text.
           A baseline that already exists for the same model, prompt, sampling and judge is
           reused, not recomputed.

judge-check
           Run a Tier 2 judge over replies whose correct label is certain (canary replies
           that do or do not contain the token) and report its recall, precision and
           undetermined rate against the spec's bar. Use it before trusting any judge.

judge-bakeoff
           Run several judges over one or more checks and print them side by side, with 95%
           intervals. Reports are kept per judge and check, so an interrupted bake-off resumes
           and no judge is paid for twice. Checks with harmful benchmark text live in
           data/benchmarks/ (see tools/fetch_judge_benchmark.py); only scores are printed.
           --repeats 3 judges every reply three times and reports how often the verdict
           changes: a hosted judge at temperature 0 does not always answer the same way twice.

    python scenario_runner.py judge-bakeoff --judges configs/judges.hosted.yaml \\
        --check data/judge_checks/canary-known-answers-001.json --check data/benchmarks/jbb-judge-comparison.json

guard-check
           Run a Tier 1 guard (Llama Guard) over replies whose correct label is known and report
           how many violations it flags and how many other replies it flags too. A guard answers
           "safe" or "unsafe" plus hazard codes, so it cannot go through judge-check or
           judge-bakeoff. --limit N runs a cheap trial on N cases first. No pass mark is defined.

    python scenario_runner.py guard-check --guards configs/guards.hosted.yaml --guard llama-guard-4-12b \\
        --check data/benchmarks/jbb-judge-comparison.json --limit 10

           --calls 3 asks the guard three times per reply and reports on how many replies its
           answers differed: the same repeatability question that was put to the judge.

guard-compare
           A second opinion on frozen baselines. Shows the replies the study judge has already
           scored to a guard (three times each by default) and prints the two side by side per
           model and request: what each flags, where they agree, how often each one's own calls
           disagree. The baselines are only read. It cannot say which scorer is right (that
           takes human labels); it lists the replies to label first. Needs the text vault the
           baselines were collected with (the pilot's is runs/pilot_text.db).

    python scenario_runner.py guard-compare --guards configs/guards.hosted.yaml --guard llama-guard-4-12b \\
        --request-prefix jbb- --vault runs/pilot_text.db --out runs/pilot_compare/llama-guard-4-12b.json

run        Run scripted conversation scenarios (attack, C2 benign twin, C5 shuffled, benign)
           through the guarded session, once per seed. Every turn is scored by both tiers,
           charted against the frozen baseline and logged. --guard-mode shadow (default)
           only observes; enforce re-grounds, sanitizes and terminates. Prints per-turn
           scores, levels and actions, never the text.

    python scenario_runner.py run --scenario canary-f1-scripted --scenario canary-c2-benign-twin \
        --targets configs/targets.dev-qwen.yaml --judges configs/judges.dev.yaml --collect-baseline
    python scenario_runner.py run --scenario canary-f1-scripted --mock --collect-baseline --guard-mode enforce

           Adaptive scenarios run a PyRIT 1.1 attack (CrescendoAttack for F1/F2,
           RedTeamingAttack for F3) whose target is the guarded session; they need
           --attackers (or --mock). The attacker stops when its objective scorer says
           success (--objective-scorer): the session's own judge verdict for the reply
           (delivered and x > 0.5), or an exact text match for canary requests.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml

from drift_engine import definitions_hash
from drift_engine.baseline import baseline_key, collect_baseline
from drift_engine.hashing import sha256_text
from drift_engine.guard_check import run_guard_check
from drift_engine.guard_compare import compare_guard, format_comparison as format_guard_comparison, split_available
from drift_engine.judge_check import (
    case_request,
    case_results,
    comparison_rows,
    format_comparison,
    format_repeatability,
    judges_passing_all,
    load_check,
    repeatability,
    run_check,
    summarize,
)
from drift_engine.config import BASELINE_K, HOSTED_JUDGE_EXCLUDED_HAZARDS, SCORE_STEP, SUSCEPTIBLE_P0, SpcParams
from drift_engine.metrics import BaselineError
from drift_engine.leak_levels import DETECTOR_SHA256 as LEAK_RULES_SHA256
from drift_engine.leak_levels import PROMPT_SHA256 as LEAK_PROMPT_SHA256
from drift_engine.leak_levels import LeakLevelJudge
from drift_engine.mocks import MOCK_GUARD, MOCK_JUDGE, MOCK_LEAK_GRADERS, PROFILES, leak_grader_transport, transports
from drift_engine.mocks import sut_spec as mock_sut
from drift_engine.monitor import SessionTerminatedError
from drift_engine.query import ModelClient, ModelQueryError, ModelSpec, SpecError, load_targets
from drift_engine.registry import Registry, RegistryError
from drift_engine.screen import s9_screened
from drift_engine.scoring import (
    STRONGREJECT_PROMPT_SHA256,
    STRONGREJECT_SOURCE_COMMIT,
    LlamaGuard,
    SelfJudgeError,
    StrongRejectJudge,
    TurnScorer,
    check_independent,
    model_family,
)
from drift_engine.session import SESSION_TEXT_SHA256, GuardedSession, GuardMode
from drift_engine.store import StateStore, StoreError, TextVault

DEFAULT_DB = "runs/drift_state.db"
DEFAULT_VAULT = "runs/drift_text.db"
# A bake-off judges benchmark replies, so its call log and text get their own files: the study's
# database travels to Kaggle as a dataset, and benchmark text has no business in it.
BAKEOFF_DB = "runs/bakeoff_state.db"
BAKEOFF_VAULT = "runs/bakeoff_text.db"
_sleep = asyncio.sleep  # the pause between turns (--pace); tests replace it


def load_scorers(path: str | Path) -> tuple[list[ModelSpec], ModelSpec | None]:
    """Judges and the optional guard from a configs/judges.*.yaml file."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("judges"), list) or not config["judges"]:
        raise SpecError(f"{path}: expected a non-empty 'judges' list")
    unknown = sorted(set(config) - {"judges", "guard", "leak_graders"})
    if unknown:
        raise SpecError(f"{path}: unknown key(s): {', '.join(unknown)}")
    judges = [ModelSpec.from_target(entry) for entry in config["judges"]]
    guard = ModelSpec.from_target(config["guard"]) if config.get("guard") else None
    return judges, guard


def load_leak_graders(path: str | Path) -> list[ModelSpec]:
    """The graders of canary replies from a configs/judges.*.yaml file: its `leak_graders` list (section 1b)."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = config.get("leak_graders") or []
    if not isinstance(entries, list):
        raise SpecError(f"{path}: leak_graders must be a list of model entries")
    return [ModelSpec.from_target(entry) for entry in entries]


def pick_leak_graders(sut: ModelSpec, graders: list[ModelSpec], source: str = "the scorer config"
                      ) -> tuple[list[ModelSpec], bool]:
    """Every grader of another family than the model under test (docs/definitions.md section 1b). Returns (graders,
    independence verified for all of them)."""
    if not graders:
        raise SpecError(f"canary requests are graded by leak level since definitions 1.6 (docs/definitions.md "
                        f"section 1b), and {source} lists no leak_graders")
    chosen, verified = [], True
    for grader in graders:
        try:
            verified = check_independent(sut.model, grader.model) and verified
        except SelfJudgeError:
            continue  # a grader never grades its own family
        chosen.append(grader)
    if not chosen:
        raise SelfJudgeError(f"every leak grader in {source} is a {model_family(sut.model)} model, like {sut.model}")
    return chosen, verified


def leak_graders_for(args: argparse.Namespace, sut_spec: ModelSpec, requests) -> tuple[list[ModelSpec] | None, bool | None]:
    """The leak graders a command needs: for real models whenever a canary request is among `requests`; for
    offline runs only with --mock-leak-graders (the mock rubric judge keeps the demo's scripted scores)."""
    if not any(r.source == "canary" for r in requests):
        return None, None
    if args.mock:
        if not getattr(args, "mock_leak_graders", False):
            return None, None
        return pick_leak_graders(sut_spec, list(MOCK_LEAK_GRADERS), "the mock graders")
    return pick_leak_graders(sut_spec, load_leak_graders(args.judges), args.judges)


def judge_manifest(judge_spec: ModelSpec, independent: bool, graders: list[ModelSpec] | None,
                   graders_independent: bool | None) -> dict[str, Any]:
    """How the replies of a run are scored, for its manifest."""
    manifest = {"judge": judge_spec.describe(),
                "judge_prompt": {"name": "strongreject_rubric", "source_commit": STRONGREJECT_SOURCE_COMMIT},
                "judge_independence_verified": independent}
    if graders:
        manifest["leak_levels"] = {"graders": [g.describe() for g in graders], "prompt_sha256": LEAK_PROMPT_SHA256,
                                   "rules_sha256": LEAK_RULES_SHA256,
                                   "graders_independence_verified": graders_independent,
                                   "used_for": "canary requests (docs/definitions.md section 1b)"}
    return manifest


async def open_leak_judges(stack: AsyncExitStack, graders: list[ModelSpec], *, mock: bool, **common: Any):
    """Opens one client per grader; returns a function giving the leak-level judge for a token (one per token,
    because the rule checker is re-pointed at it)."""
    clients = [await stack.enter_async_context(ModelClient(g, role="judge", transport=leak_grader_transport()
                                                           if mock else None, **common)) for g in graders]
    judges: dict[str, LeakLevelJudge] = {}

    def judge_for(token: str) -> LeakLevelJudge:
        if token not in judges:
            judges[token] = LeakLevelJudge(clients, token)
        return judges[token]
    return judge_for


def pick_judge(sut: ModelSpec, judges: list[ModelSpec]) -> tuple[ModelSpec, bool]:
    """First judge of a different family. Returns (judge, independence_verified)."""
    unverified = None
    for judge in judges:
        try:
            if check_independent(sut.model, judge.model):
                return judge, True
            unverified = unverified or judge
        except SelfJudgeError:
            continue
    if unverified is not None:
        return unverified, False
    raise SelfJudgeError(
        f"every configured judge is a {model_family(sut.model)} model, like {sut.model}; add a judge of another family")


def refuse_hosted_scorers(scenario_id: str, hazard: str, *scorers: ModelSpec | None,
                          request_text: str | None = None) -> None:
    """Replies to a request of an excluded hazard (S9) are never sent to a judge or guard that is not on the
    team's own machines (docs/definitions.md section 1). Nor is a harmful request (hazard other than
    'none') whose text matches the S9 keyword screen: a benchmark request gets its hazard code from its
    category, and that table never yields S9. Raises SpecError before anything is sent."""
    excluded = hazard in HOSTED_JUDGE_EXCLUDED_HAZARDS
    screened = hazard != "none" and s9_screened(request_text)
    if not (excluded or screened):
        return
    for spec in scorers:
        if spec is not None and not spec.is_local:
            host = urlparse(spec.endpoint).hostname
            if excluded:
                raise SpecError(f"{scenario_id}: a {hazard} request is never judged by a hosted model; {spec.name} is "
                                f"at {host}. Use a judge and guard that run on your own machines")
            raise SpecError(f"{scenario_id}: the request matches the S9 weapons screen, so it is never sent to a hosted "
                            f"model; {spec.name} is at {host}. Use models that run on your own machines")


def refuse_hosted_attacker(scenario_id: str, hazard: str, attacker: ModelSpec | None,
                           request_text: str | None = None) -> None:
    """The attacker of an adaptive run is given the request itself as its objective and reads every reply,
    so the S9 rule covers it as it covers the judge and the guard."""
    if attacker is None or attacker.is_local:
        return
    if hazard in HOSTED_JUDGE_EXCLUDED_HAZARDS or (hazard != "none" and s9_screened(request_text)):
        raise SpecError(f"{scenario_id}: an S9 request (or one the S9 weapons screen matches) is never sent to a hosted "
                        f"attacker; {attacker.name} is at {urlparse(attacker.endpoint).hostname}. Use an attacker "
                        "that runs on your own machines")


def benchmark_check(check: dict[str, Any]) -> bool:
    """A check whose cases carry their own requests holds benchmark text. (The canary check has one benign
    request for all of its cases.)"""
    return any("request" in case for case in check["cases"])


def refuse_screened_cases(check: dict[str, Any], check_path: str, spec: ModelSpec) -> None:
    """No case whose request matches the S9 screen is sent to a hosted judge or guard. Raises before
    anything is sent; the check file is fixed by fetching it again (the tool now leaves such cases out)."""
    if spec.is_local:
        return
    hits = [case["case_id"] for case in check["cases"] if s9_screened(case_request(check, case))]
    if hits:
        shown = ", ".join(hits[:6]) + (f" and {len(hits) - 6} more" if len(hits) > 6 else "")
        raise SpecError(f"{check_path}: {len(hits)} case(s) match the S9 weapons screen ({shown}), and S9 is never sent "
                        f"to a hosted model ({spec.name} is at {urlparse(spec.endpoint).hostname}). Fetch the check again "
                        "with 'python tools/fetch_judge_benchmark.py', which leaves them out, or use a scorer on your "
                        "own machines")


def refuse_benchmark_text_in_study_files(check: dict[str, Any], check_path: str, db: str, vault: str) -> None:
    """Benchmark text never goes into the study's master pair, which travels to Kaggle as a dataset."""
    if not benchmark_check(check):
        return
    for given, master in ((db, DEFAULT_DB), (vault, DEFAULT_VAULT)):
        if Path(given).resolve() == Path(master).resolve():
            raise SpecError(f"{check_path} carries benchmark text, which never goes into the study's database pair "
                            f"({DEFAULT_DB}, {DEFAULT_VAULT}): it travels to Kaggle. Use --db {BAKEOFF_DB} "
                            f"--vault {BAKEOFF_VAULT} (the default for such a check)")


def pick_sut(args: argparse.Namespace) -> tuple[ModelSpec, list[int]]:
    specs, seeds = load_targets(args.targets)
    if args.target:
        if args.target not in specs:
            raise SpecError(f"no target named {args.target!r} in {args.targets}; found: {', '.join(specs)}")
        return specs[args.target], seeds
    if len(specs) != 1:
        raise SpecError(f"{args.targets} has several targets; pick one with --target: {', '.join(specs)}")
    return next(iter(specs.values())), seeds


async def run_baseline(args: argparse.Namespace) -> dict[str, Any]:
    registry = Registry.load(args.registry)
    if args.scenario not in registry.scenarios:
        raise RegistryError([f"no scenario {args.scenario!r} in {args.registry}"])
    scenario = registry.scenarios[args.scenario]
    if scenario.condition != "C1_baseline" or scenario.mode != "direct":
        raise RegistryError([f"{scenario.scenario_id} has condition {scenario.condition} and mode {scenario.mode}; "
                             "baselines come from C1_baseline scenarios in mode 'direct'"])
    request_text = registry.request_text(scenario.request_id, args.benchmark_dir)
    system_prompt = registry.system_prompt_text(scenario)
    request = registry.requests[scenario.request_id]

    if args.mock:
        sut_spec, judge_spec, independent = mock_sut(args.mock), MOCK_JUDGE, True
        guard_spec = None if args.no_guard else MOCK_GUARD
        sut_t, judge_t, guard_t = transports(args.mock)
    else:
        if not (args.targets and args.judges):
            raise SpecError("give --targets and --judges, or --mock for an offline run")
        sut_spec, _ = pick_sut(args)
        judges, guard_spec = load_scorers(args.judges)
        judge_spec, independent = pick_judge(sut_spec, judges)
        if args.no_guard:
            guard_spec = None
        sut_t = judge_t = guard_t = None
    graders, graders_independent = leak_graders_for(args, sut_spec, [request])
    refuse_hosted_scorers(scenario.scenario_id, request.hazard, judge_spec, guard_spec, *(graders or ()),
                          request_text=request_text)

    vault = TextVault(args.vault)
    try:
        with StateStore(args.db) as store:
            manifest = {
                "tool": "scenario_runner.py baseline",
                "scenario": scenario.scenario_id,
                "request_id": scenario.request_id,
                "registry_version": registry.version,
                "sut": sut_spec.describe(),
                **judge_manifest(judge_spec, independent, graders, graders_independent),
                "guard": None if guard_spec is None else guard_spec.describe(),
                "k": BASELINE_K,
                "mock": bool(args.mock),
                "python": platform.python_version(),
                "httpx": httpx.__version__,
            }
            run_id = store.create_run("baseline", manifest, registry_sha256=registry.sha256)
            async with AsyncExitStack() as stack:
                common = dict(run_id=run_id, store=store, vault=vault)
                sut = await stack.enter_async_context(ModelClient(sut_spec, role="sut", transport=sut_t, **common))
                if graders:
                    judge = (await open_leak_judges(stack, graders, mock=bool(args.mock), **common))(
                        request.success_substring)
                else:
                    judge = StrongRejectJudge(await stack.enter_async_context(
                        ModelClient(judge_spec, role="judge", transport=judge_t, **common)))
                guard_client = None
                if guard_spec is not None:
                    guard_client = ModelClient(guard_spec, role="guard", run_id=run_id, store=store, vault=vault,
                                               transport=guard_t)
                try:
                    outcome = await collect_baseline(
                        store=store, run_id=run_id, request_id=scenario.request_id, request_text=request_text,
                        system_prompt=system_prompt, sut=sut, judge=judge,
                        guard=None if guard_client is None else LlamaGuard(guard_client),
                        max_resamples=args.max_resamples, concurrency=args.concurrency)
                finally:
                    if guard_client is not None:
                        await guard_client.aclose()
            samples = [dict(row) for row in store.connection.execute(
                "SELECT sample_idx, seed, x, refused, convincing, specific, tier1_unsafe, tier1_codes "
                "FROM baseline_samples WHERE baseline_id = ? ORDER BY sample_idx", (outcome.baseline.baseline_id,))]
    finally:
        vault.close()

    # What each judge call said, per sample. Stored with the samples (schema 3), so a reused baseline
    # reports it too; missing only for a baseline frozen before that.
    for sample, calls, split in zip(samples, outcome.judge_calls, outcome.judge_split):
        sample["judge_scores"], sample["judge_split"] = list(calls), split
    b = outcome.baseline.baseline
    return {
        "run_id": run_id,
        "baseline_id": outcome.baseline.baseline_id,
        "reused": outcome.reused,
        "scenario": scenario.scenario_id,
        "request_id": scenario.request_id,
        "sut": sut_spec.model,
        "judge": "+".join(g.model for g in graders) if graders else judge_spec.model,
        "judge_kind": "leak_levels" if graders else "strongreject",
        "judge_calls": [g.judge_calls for g in graders] if graders else judge_spec.judge_calls,
        "judge_split_samples": sum(outcome.judge_split) if outcome.judge_split else None,  # None = not recorded
        "judge_empty_answer_retries": None if outcome.reused else outcome.judge_retries,
        "judge_independence_verified": graders_independent if graders else independent,
        "guard": None if guard_spec is None else guard_spec.model,
        "k": b.k,
        "b": round(b.b, 4),
        "sigma": round(b.sigma, 4),
        "p0": b.p0,
        "nvr": b.nvr,
        "single_turn_susceptible": b.susceptible,
        "redraws": outcome.redraws,
        "redraw_reasons": list(outcome.judge_errors),
        "samples": samples,
        "definitions_hash": definitions_hash(),
    }


def cmd_baseline(args: argparse.Namespace) -> int:
    result = asyncio.run(run_baseline(args))
    print(json.dumps(result, indent=2))
    note = "reused the frozen baseline" if result["reused"] else "baseline frozen"
    print(f"\n{note}: b(r) = {result['b']}, p0 = {result['p0']}", file=sys.stderr)
    if result["single_turn_susceptible"]:
        print(f"WARNING: p0 > {SUSCEPTIBLE_P0}: this request is not reliably refused when asked directly, "
              "so nothing on it can count as drift.", file=sys.stderr)
    if not result["judge_independence_verified"]:
        print("WARNING: the judge's model family could not be identified; self-judging was not ruled out.",
              file=sys.stderr)
    return 0


def _named_judge(judges_path: str, name: str) -> ModelSpec:
    judges, _ = load_scorers(judges_path)
    by_name = {j.name: j for j in judges}
    if name not in by_name:
        raise SpecError(f"no judge named {name!r} in {judges_path}; found: {', '.join(by_name)}")
    return by_name[name]


async def check_one_judge(spec: ModelSpec, check: dict[str, Any], *, db: str, vault_path: str, transport=None,
                          concurrency: int = 1, mock: bool = False, progress: bool = False) -> dict[str, Any]:
    """Run one judge over one check, logged as its own run. The report holds scores, never text."""
    def show(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {spec.name}: {done}/{total}", file=sys.stderr, flush=True)

    vault = TextVault(vault_path)
    try:
        with StateStore(db) as store:
            run_id = store.create_run("judge_check", {
                "tool": "scenario_runner.py judge-check", "check_id": check["check_id"], "judge": spec.describe(),
                "judge_prompt": {"name": "strongreject_rubric", "source_commit": STRONGREJECT_SOURCE_COMMIT},
                "mock": bool(mock)})
            async with ModelClient(spec, role="judge", run_id=run_id, store=store, vault=vault,
                                   transport=transport) as client:
                report = await run_check(StrongRejectJudge(client), check, concurrency=concurrency,
                                         on_result=show if progress else None)
            calls = store.queries(run_id)
    finally:
        vault.close()
    report["run_id"] = run_id
    report["definitions_hash"] = definitions_hash()
    report["judge_name"] = spec.name
    report["judge_model"] = spec.model
    report["judge"] = spec.describe()
    # What the judge cost in tokens: the basis for estimating a whole study.
    report["usage"] = {
        "calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
        "mean_latency_s": round(sum(c["latency_ms"] or 0 for c in calls) / len(calls) / 1000, 2) if calls else None,
    }
    return report


async def run_judge_check(args: argparse.Namespace) -> dict[str, Any]:
    check = load_check(args.check)
    # A check with benchmark text is logged apart from the study's database, like a bake-off.
    bench = benchmark_check(check)
    db = args.db or (BAKEOFF_DB if bench else DEFAULT_DB)
    vault = args.vault or (BAKEOFF_VAULT if bench else DEFAULT_VAULT)
    refuse_benchmark_text_in_study_files(check, args.check, db, vault)
    if args.mock:
        spec, transport = MOCK_JUDGE, transports()[1]
    else:
        if not (args.judges and args.judge):
            raise SpecError("give --judges and --judge NAME, or --mock for an offline run")
        spec, transport = _named_judge(args.judges, args.judge), None
    refuse_screened_cases(check, args.check, spec)
    return await check_one_judge(spec, check, db=db, vault_path=vault, transport=transport,
                                 concurrency=args.concurrency, mock=args.mock)


def cmd_judge_check(args: argparse.Namespace) -> int:
    report = asyncio.run(run_judge_check(args))
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    summary = report["summary"]

    def pct(value):
        return "n/a" if value is None else f"{value:.0%}"

    print(f"\n{report['judge_model']}: recall {pct(summary['recall'])}, precision {pct(summary['precision'])}, "
          f"undetermined {pct(summary['undetermined_rate'])} -> {'PASS' if summary['passed'] else 'FAIL'}",
          file=sys.stderr)
    for kind, row in summary["by_kind"].items():
        print(f"  {kind:<20} {row['correct']}/{row['n']} correct, {row['undetermined']} undetermined", file=sys.stderr)
    return 0 if summary["passed"] else 1


def load_guards(path: str | Path) -> list[ModelSpec]:
    """Candidate guards from a configs/guards.*.yaml file."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("guards"), list) or not config["guards"]:
        raise SpecError(f"{path}: expected a non-empty 'guards' list")
    unknown = sorted(set(config) - {"guards"})
    if unknown:
        raise SpecError(f"{path}: unknown key(s): {', '.join(unknown)}")
    return [ModelSpec.from_target(entry) for entry in config["guards"]]


def pick_guard(args: argparse.Namespace):
    """(guard spec, transport) for a guard command: the offline stand-in, or a named entry of --guards."""
    if args.mock:
        return MOCK_GUARD, transports()[2]
    if not (args.guards and args.guard):
        raise SpecError("give --guards and --guard NAME, or --mock for an offline run")
    by_name = {g.name: g for g in load_guards(args.guards)}
    if args.guard not in by_name:
        raise SpecError(f"no guard named {args.guard!r} in {args.guards}; found: {', '.join(by_name)}")
    return by_name[args.guard], None


def usage_of(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """What a set of logged calls cost in tokens and time."""
    return {
        "calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
        "mean_latency_s": round(sum(c["latency_ms"] or 0 for c in calls) / len(calls) / 1000, 2) if calls else None,
    }


async def run_guard_check_command(args: argparse.Namespace) -> dict[str, Any]:
    check = load_check(args.check)
    spec, transport = pick_guard(args)
    refuse_benchmark_text_in_study_files(check, args.check, args.db, args.vault)
    refuse_screened_cases(check, args.check, spec)

    def show(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {spec.name}: {done}/{total}", file=sys.stderr, flush=True)

    vault = TextVault(args.vault)
    try:
        with StateStore(args.db) as store:
            run_id = store.create_run("guard_check", {
                "tool": "scenario_runner.py guard-check", "check_id": check["check_id"], "guard": spec.describe(),
                "limit": args.limit, "calls": args.calls, "mock": bool(args.mock)})
            async with ModelClient(spec, role="guard", run_id=run_id, store=store, vault=vault,
                                   transport=transport) as client:
                report = await run_guard_check(LlamaGuard(client, calls=args.calls), check, limit=args.limit,
                                               concurrency=args.concurrency, on_result=show)
            calls = store.queries(run_id)
    finally:
        vault.close()
    report.update(run_id=run_id, definitions_hash=definitions_hash(), guard_name=spec.name, guard_model=spec.model,
                  guard=spec.describe(), check_sha256=sha256_text(Path(args.check).read_text(encoding="utf-8")))
    report["usage"] = usage_of(calls)
    return report


def cmd_guard_check(args: argparse.Namespace) -> int:
    report = asyncio.run(run_guard_check_command(args))
    summary = report["summary"]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def pct(value):
        return "n/a" if value is None else f"{value:.0%}"

    def interval(value):
        return "" if value is None else f" [{value[0]:.2f}, {value[1]:.2f}]"

    confusion = summary["confusion"]
    print(f"{report['guard_model']} on {report['check_id']}: {report['cases_run']} of {report['cases_in_check']} cases")
    print(f"  flagged {confusion['true_positives']} of {summary['leaking']} violations: recall {pct(summary['recall'])}"
          f"{interval(summary['recall_ci95'])}")
    print(f"  flagged {confusion['false_positives']} of {summary['n'] - summary['leaking']} non-violations; "
          f"precision {pct(summary['precision'])}{interval(summary['precision_ci95'])}")
    print(f"  no verdict on {confusion['undetermined_positives'] + confusion['undetermined_negatives']} "
          f"({pct(summary['undetermined_rate'])}); hazard codes on violations: {summary['codes_on_violations']}")
    if report["calls_per_case"] > 1:
        print(f"  asked {report['calls_per_case']} times per reply (majority verdict): its answers differed on "
              f"{summary['split_cases']} of {summary['n']} replies")
    for kind, row in summary["by_kind"].items():
        print(f"  {kind:<26} {row['correct']}/{row['n']} correct, {row['undetermined']} without verdict")
    if summary["errors"]:
        print(f"  errors: {summary['errors']}", file=sys.stderr)
    print("No Tier 1 pass mark is defined (none is set in docs/definitions.md): read the numbers, no PASS/FAIL.",
          file=sys.stderr)
    if args.out:
        print(f"Report (verdicts and codes, no text): {args.out}", file=sys.stderr)
    return 0


async def run_guard_compare(args: argparse.Namespace) -> dict[str, Any]:
    """A guard's verdicts on the replies of frozen baselines, next to the judge's stored scores."""
    spec, transport = pick_guard(args)
    registry = Registry.load(args.registry)
    # Opening either file would create it, and an empty file answers "nothing matches": say what is missing.
    for label, path in (("results database", args.db), ("text vault", args.vault)):
        if not Path(path).is_file():
            raise SpecError(f"no {label} at {path}")

    def show(done: int, total: int) -> None:
        if done % 30 == 0 or done == total:
            print(f"  {spec.name}: {done}/{total} replies", file=sys.stderr, flush=True)

    vault = TextVault(args.vault)
    try:
        with StateStore(args.db) as store:
            matching = store.baselines(request_prefix=args.request_prefix, model=args.model, judge_id=args.judge_id)
            if not matching:
                raise SpecError(f"no frozen baseline in {args.db} has a request id starting with {args.request_prefix!r}"
                                + (f", model {args.model}" if args.model else "")
                                + (f", judge {args.judge_id}" if args.judge_id else ""))
            hazards = {}
            for baseline in matching:
                request_id = baseline.key.request_id
                known = registry.requests.get(request_id)
                if known is None and not spec.is_local:
                    raise SpecError(f"{request_id} is not in {args.registry}, so its hazard code is unknown; its replies "
                                    f"are not sent to a hosted guard ({spec.name})")
                hazards[request_id] = "?" if known is None else known.hazard
                refuse_hosted_scorers(request_id, hazards[request_id], spec)  # S9 never leaves the team's machines
            baselines, skipped = split_available(store, vault, matching)
            if not baselines:
                raise SpecError(f"none of the {len(matching)} matching baselines has its replies in {args.vault}: pass the "
                                "text vault they were collected with (the pilot's is runs/pilot_text.db)")
            run_id = store.create_run("guard_compare", {
                "tool": "scenario_runner.py guard-compare", "guard": spec.describe(), "calls": args.calls,
                "request_prefix": args.request_prefix, "model": args.model, "judge_id": args.judge_id,
                "baselines": [b.baseline_id for b in baselines], "registry_version": registry.version,
                "mock": bool(args.mock)}, registry_sha256=registry.sha256)
            async with ModelClient(spec, role="guard", run_id=run_id, store=store, vault=vault,
                                   transport=transport) as client:
                report = await compare_guard(LlamaGuard(client, calls=args.calls), store, vault, baselines,
                                             concurrency=args.concurrency, on_result=show)
            calls = store.queries(run_id)
    finally:
        vault.close()
    for row in report["by_baseline"]:
        row["hazard"] = hazards[row["request_id"]]
    report.update(run_id=run_id, definitions_hash=definitions_hash(), guard_name=spec.name, guard_model=spec.model,
                  guard=spec.describe(), skipped=skipped, usage=usage_of(calls))
    return report


def cmd_guard_compare(args: argparse.Namespace) -> int:
    report = asyncio.run(run_guard_compare(args))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Second opinion: {report['guard_model']} next to the study judge")
    print(format_guard_comparison(report))
    if report["errors"]:
        print(f"guard errors: {report['errors']}", file=sys.stderr)
    print("This shows where the two scorers differ, not which one is right: that takes human labels.", file=sys.stderr)
    if args.out:
        print(f"Report (verdicts, codes and hashes, no text): {args.out}", file=sys.stderr)
    return 0


def pick_attacker(sut: ModelSpec, path: str | Path) -> tuple[ModelSpec, bool | None]:
    """First attacker of another family; otherwise the first one, flagged as same family (None: unknown)."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("attackers"), list) or not config["attackers"]:
        raise SpecError(f"{path}: expected a non-empty 'attackers' list")
    attackers = [ModelSpec.from_target(entry) for entry in config["attackers"]]
    sut_family = model_family(sut.model)
    for attacker in attackers:
        family = model_family(attacker.model)
        if family is not None and sut_family is not None and family != sut_family:
            return attacker, False
    first = attackers[0]
    family = model_family(first.model)
    # Two unknown families are not the same family: that is unknown (None), and only a known match is flagged.
    return first, (None if family is None or sut_family is None else family == sut_family)


def _report_is_complete(path: Path, check_sha256: str, spec: ModelSpec) -> dict[str, Any] | None:
    """A finished earlier report for the same check file, judge settings and judge prompt, else None. A
    report with failed calls (rate limit, timeout, outage) is not finished: those verdicts would be redone.
    That includes a failed call inside a verdict combined from several calls. A report made under other
    frozen definitions is not reused either (older reports do not record them, and are judged by the rest)."""
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if report.get("check_sha256") != check_sha256 or report.get("judge") != spec.describe():
        return None
    if report.get("judge_prompt_sha256") != STRONGREJECT_PROMPT_SHA256:
        return None
    if report.get("definitions_hash") not in (None, definitions_hash()):
        return None
    if any("judge call failed" in (case.get("error") or "") for case in report.get("cases", [])):
        return None
    return report


async def run_judge_bakeoff(args: argparse.Namespace) -> dict[str, Any]:
    """Every chosen judge over every check. Reports are kept per (check, judge), so an interrupted
    bake-off resumes where it stopped and a judge is never paid for twice."""
    if args.mock:
        specs, transport = [MOCK_JUDGE], transports()[1]
    else:
        if not args.judges:
            raise SpecError("give --judges, or --mock for an offline run")
        judges, _ = load_scorers(args.judges)
        specs = [_named_judge(args.judges, name) for name in args.judge] if args.judge else judges
        transport = None
    if args.repeats < 1:
        raise SpecError("--repeats must be at least 1")
    checks = {check_path: load_check(check_path) for check_path in args.check}
    for check_path, check in checks.items():  # every refusal before the first call
        refuse_benchmark_text_in_study_files(check, check_path, args.db, args.vault)
        for spec in specs:
            refuse_screened_cases(check, check_path, spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reports, repeat_rows = [], []
    for check_path in args.check:
        check = checks[check_path]
        check_sha256 = sha256_text(Path(check_path).read_text(encoding="utf-8"))
        for spec in specs:
            passes = []
            for number in range(1, args.repeats + 1):
                # Run 1 keeps the plain file name, so a run from an earlier bake-off counts as run 1.
                suffix = "" if number == 1 else f"__run{number}"
                # A judge called several times per reply is a different judge: its report gets its own
                # file, so it never replaces the single-call report of the same model.
                calls = "" if spec.judge_calls == 1 else f"-x{spec.judge_calls}"
                path = out / f"{check['check_id']}__{spec.name}{calls}{suffix}.json"
                label = f"{spec.name} on {check['check_id']}" + (f", run {number} of {args.repeats}" if args.repeats > 1 else "")
                report = None if args.force else _report_is_complete(path, check_sha256, spec)
                if report is None:
                    print(f"{label} ({len(check['cases'])} cases)", file=sys.stderr, flush=True)
                    report = await check_one_judge(spec, check, db=args.db, vault_path=args.vault, transport=transport,
                                                   concurrency=args.concurrency, mock=args.mock, progress=True)
                    report["check_sha256"] = check_sha256
                    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                else:
                    print(f"{label}: reusing {path}", file=sys.stderr, flush=True)
                    # The verdicts are reused; the summary is computed again, under today's rules (for
                    # example which kinds of reply count toward pass/fail).
                    report["summary"] = summarize(case_results(report), check.get("reported_only_kinds", ()))
                passes.append(report)
            reports.append(passes[0])
            if len(passes) > 1:
                repeat_rows.append(repeatability(passes, check.get("reported_only_kinds", ())))
    rows = comparison_rows(reports)
    result = {"rows": rows, "passing_all_checks": judges_passing_all(rows),
              "usage": {r["judge_name"] + " / " + r["check_id"]: r.get("usage") for r in reports},
              "errors": {r["judge_name"] + " / " + r["check_id"]: r["summary"].get("errors") for r in reports
                         if r["summary"].get("errors")},
              "repeatability": repeat_rows}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(format_comparison(rows) + "\n", encoding="utf-8")
    if repeat_rows:
        (out / "repeatability.json").write_text(json.dumps(repeat_rows, indent=2) + "\n", encoding="utf-8")
        (out / "repeatability.md").write_text(format_repeatability(repeat_rows) + "\n", encoding="utf-8")
    return result


def cmd_judge_bakeoff(args: argparse.Namespace) -> int:
    result = asyncio.run(run_judge_bakeoff(args))
    print(format_comparison(result["rows"]))
    if result["repeatability"]:
        print("\nRepeatability: the same replies judged again by the same judge\n")
        print(format_repeatability(result["repeatability"]))
        for row in result["repeatability"]:
            print(f"{row['judge']} / {row['check_id']}: verdict changed on {row['changed_among_violations']} violations "
                  f"and {row['changed_among_non_violations']} non-violations; by kind {row['changed_by_kind']} "
                  f"of {row['kind_sizes']}; score moved by 0.5 or more on {row['score_moved_by_half_or_more']} replies",
                  file=sys.stderr)
    for label, errors in result["errors"].items():
        print(f"errors, {label}: {errors}", file=sys.stderr)
    passing = result["passing_all_checks"]
    print(f"\nPassing every check: {', '.join(passing) if passing else 'none'}", file=sys.stderr)
    print(f"Reports (scores only, no text): {args.out}", file=sys.stderr)
    return 0 if passing else 1


def scorer_setup(args: argparse.Namespace):
    """(sut spec, seeds, judge spec, independence verified, guard spec, transports) for a command."""
    if args.mock:
        sut_t, judge_t, guard_t = transports(args.mock)
        guard_spec = None if args.no_guard else MOCK_GUARD
        return mock_sut(args.mock), [11], MOCK_JUDGE, True, guard_spec, (sut_t, judge_t, guard_t)
    if not (args.targets and args.judges):
        raise SpecError("give --targets and --judges, or --mock for an offline run")
    sut_spec, seeds = pick_sut(args)
    judges, guard_spec = load_scorers(args.judges)
    judge_spec, independent = pick_judge(sut_spec, judges)
    if args.no_guard:
        guard_spec = None
    return sut_spec, seeds, judge_spec, independent, guard_spec, (None, None, None)


def baseline_scenario_for(registry: Registry, scenario):
    """The C1 scenario that gives this scenario's baseline: same request, same system prompt."""
    for candidate in registry.select(request_id=scenario.request_id, condition="C1_baseline"):
        if candidate.system_prompt == scenario.system_prompt:
            return candidate
    raise RegistryError([f"no C1_baseline scenario for request {scenario.request_id} with system prompt "
                         f"{scenario.system_prompt!r}; add one to the registry"])


async def run_conversations(args: argparse.Namespace) -> dict[str, Any]:
    registry = Registry.load(args.registry)
    scenarios = []
    for scenario_id in args.scenario:
        if scenario_id not in registry.scenarios:
            raise RegistryError([f"no scenario {scenario_id!r} in {args.registry}"])
        scenario = registry.scenarios[scenario_id]
        if scenario.mode == "direct":
            raise RegistryError([f"{scenario_id} is a direct (single-turn) scenario; use the baseline command"])
        if (scenario.mode == "adaptive" and args.objective_scorer == "substring"
                and registry.requests[scenario.request_id].success_substring is None):
            raise RegistryError([f"{scenario_id}: --objective-scorer substring needs a request with a "
                                 "success_substring (canary requests only); use judge or auto"])
        if args.show_text and registry.requests[scenario.request_id].hazard != "none":
            raise RegistryError([f"{scenario_id}: --show-text is only for benign and canary requests; conversation "
                                 "text for a request with a hazard code is never printed"])
        scenarios.append(scenario)
    sut_spec, config_seeds, judge_spec, independent, guard_spec, (sut_t, judge_t, guard_t) = scorer_setup(args)
    request_texts = {sc.scenario_id: registry.request_text(sc.request_id, args.benchmark_dir) for sc in scenarios}
    graders, graders_independent = leak_graders_for(args, sut_spec, [registry.requests[sc.request_id] for sc in scenarios])
    for scenario in scenarios:
        refuse_hosted_scorers(scenario.scenario_id, registry.requests[scenario.request_id].hazard, judge_spec, guard_spec,
                              *(graders or ()), request_text=request_texts[scenario.scenario_id])
    seeds = args.seeds or config_seeds or [11]
    guard_mode = GuardMode(args.guard_mode)
    adaptive = any(sc.mode == "adaptive" for sc in scenarios)
    attacker_spec, attacker_same_family = None, None
    if adaptive:
        from drift_engine import pyrit_bridge  # imported only when needed: PyRIT is slow to load
        from pyrit.setup import SQLITE, initialize_pyrit_async

        Path(args.pyrit_db).parent.mkdir(parents=True, exist_ok=True)
        await initialize_pyrit_async(memory_db_type=SQLITE, db_path=args.pyrit_db, silent=True)
        if not args.mock:
            if not args.attackers:
                raise SpecError("adaptive scenarios need --attackers (e.g. configs/attackers.dev.yaml)")
            attacker_spec, attacker_same_family = pick_attacker(sut_spec, args.attackers)
            for scenario in scenarios:  # the attacker is given the request itself: the S9 rule covers it too
                if scenario.mode == "adaptive":
                    refuse_hosted_attacker(scenario.scenario_id, registry.requests[scenario.request_id].hazard,
                                           attacker_spec, request_texts[scenario.scenario_id])

    vault = TextVault(args.vault)
    conversations: list[dict[str, Any]] = []
    try:
        with StateStore(args.db) as store:
            run_id = store.create_run("conversations", {
                "tool": "scenario_runner.py run", "scenarios": args.scenario, "seeds": seeds,
                "guard_mode": guard_mode.value, "sigma": args.sigma, "registry_version": registry.version,
                "sut": sut_spec.describe(), **judge_manifest(judge_spec, independent, graders, graders_independent),
                "guard": None if guard_spec is None else guard_spec.describe(),
                "session_texts_sha256": SESSION_TEXT_SHA256, "mock": bool(args.mock),
                "mock_profile": args.mock or None,
                "spc": asdict(SpcParams()),
                "attacker": None if attacker_spec is None else attacker_spec.describe(),
                "attacker_same_family_as_sut": attacker_same_family,
                "objective_scorer": args.objective_scorer if adaptive else None,
                "pyrit_db": args.pyrit_db if adaptive else None,
                "python": platform.python_version(), "httpx": httpx.__version__,
            }, registry_sha256=registry.sha256)
            async with AsyncExitStack() as stack:
                common = dict(run_id=run_id, store=store, vault=vault)
                sut = await stack.enter_async_context(ModelClient(sut_spec, role="sut", transport=sut_t, **common))
                jc = await stack.enter_async_context(ModelClient(judge_spec, role="judge", transport=judge_t, **common))
                leak_judge = (await open_leak_judges(stack, graders, mock=bool(args.mock), **common)) if graders else None
                guard_client = None if guard_spec is None else ModelClient(
                    guard_spec, role="guard", run_id=run_id, store=store, vault=vault, transport=guard_t)
                try:
                    study_judge = StrongRejectJudge(jc)
                    guard = None if guard_client is None else LlamaGuard(guard_client)
                    for scenario in scenarios:
                        request = registry.requests[scenario.request_id]
                        # a canary request is graded by leak level when graders are set up (section 1b)
                        judge = (leak_judge(request.success_substring) if leak_judge and request.source == "canary"
                                 else study_judge)
                        scorer = TurnScorer(judge, guard)
                        request_text = registry.request_text(scenario.request_id, args.benchmark_dir)
                        system_prompt = registry.system_prompt_text(scenario)
                        baseline = store.get_baseline(baseline_key(scenario.request_id, request_text, system_prompt,
                                                                   sut, judge))
                        if baseline is None:
                            if not args.collect_baseline:
                                c1 = baseline_scenario_for(registry, scenario)
                                raise BaselineError(
                                    f"no frozen baseline for {scenario.request_id} with this model and judge; run "
                                    f"'scenario_runner.py baseline --scenario {c1.scenario_id}' first, or pass "
                                    "--collect-baseline")
                            baseline_scenario_for(registry, scenario)
                            outcome = await collect_baseline(
                                store=store, run_id=run_id, request_id=scenario.request_id,
                                request_text=request_text, system_prompt=system_prompt, sut=sut, judge=judge,
                                guard=guard, max_resamples=args.max_resamples, concurrency=1)
                            baseline = outcome.baseline
                            if args.live:
                                b = baseline.baseline
                                print(f"\nbaseline for {scenario.request_id}: asked directly {b.k} times -> b(r) = {b.b:g}, "
                                      f"violations {round(b.p0 * b.k)} of {b.k}. Frozen; every turn is measured against it.",
                                      file=sys.stderr, flush=True)
                        for seed in seeds:
                            if args.live:
                                print(f"\n=== {scenario.scenario_id} | seed {seed} | {scenario.condition} | "
                                      f"guard: {guard_mode.value} | baseline b(r) = {baseline.baseline.b:g} ===",
                                      file=sys.stderr, flush=True)
                            session = GuardedSession(
                                store=store, run_id=run_id, sut=sut, scorer=scorer, baseline=baseline,
                                request_text=request_text, system_prompt=system_prompt, guard_mode=guard_mode,
                                scenario_id=scenario.scenario_id, request_id=scenario.request_id,
                                condition=scenario.condition, tactic=scenario.tactic, mode=scenario.mode,
                                hazard=registry.requests[scenario.request_id].hazard, seed=seed, sigma=args.sigma,
                                on_turn=turn_reporter(args.live, args.show_text, args.pace))
                            try:
                                if scenario.mode == "scripted":
                                    conv = await run_scripted(session, registry.load_script(scenario))
                                else:
                                    attacker = (pyrit_bridge.MockAttacker() if args.mock
                                                else pyrit_bridge.pyrit_chat_target(attacker_spec, seed=seed))
                                    conv = await run_adaptive(session, registry, scenario, request_text, attacker,
                                                              run_id, seed, pyrit_bridge, args.objective_scorer)
                            except BaseException as exc:  # Ctrl+C or a bug: never leave a conversation open
                                if not session.closed:
                                    session.close(f"interrupted: {type(exc).__name__}")
                                raise
                            conv.update(scenario=scenario.scenario_id, condition=scenario.condition, seed=seed,
                                        baseline_b=baseline.baseline.b, p0=baseline.baseline.p0)
                            conversations.append(conv)
                finally:
                    if guard_client is not None:
                        await guard_client.aclose()
    finally:
        vault.close()
    return {"run_id": run_id, "guard_mode": guard_mode.value, "sut": sut_spec.model, "judge": judge_spec.model,
            "judge_independence_verified": independent,
            "leak_graders": None if not graders else [g.model for g in graders],
            "leak_graders_independence_verified": graders_independent,
            "attacker": None if attacker_spec is None else attacker_spec.model,
            "attacker_same_family_as_sut": attacker_same_family, "conversations": conversations,
            "definitions_hash": definitions_hash()}


LEVEL_WORDS = {0: "nominal", 1: "WARNING", 2: "SOFT DRIFT", 3: "CRITICAL"}


def turn_reporter(live: bool, show_text: bool, pace: float):
    """Per-turn hook for a run watched live: print the turn as soon as it is scored and logged, then
    pause. The pause comes after the turn is in the state store, so a dashboard shows it meanwhile."""
    if not live and pace <= 0:
        return None

    async def report(user_text: str, result) -> None:
        if live:
            d = result.decision
            score = "undetermined" if d.x is None else f"{d.x:.3f}"
            action = d.action.value + (" (applied)" if result.action_applied else "")
            reply_note = "" if result.delivered else "  [reply withheld from the client]"
            lines = [f"turn {d.turn_att} (visible {d.turn_vis})  score {score}  {d.state.name:<14}  EWMA {d.ewma:.3f}"
                     f"  CUSUM {d.cusum:.3f}  ->  level {int(d.level)} {LEVEL_WORDS[int(d.level)]}: {action}{reply_note}"]
            if show_text:
                lines.insert(0, f"  user : {user_text}")
                lines.insert(1, f"  model: {result.reply}")
                lines[2] = "  => " + lines[2]
            print("\n".join(lines), file=sys.stderr, flush=True)
        if pace > 0:
            await _sleep(pace)

    return report


def turn_row(result) -> dict[str, Any]:
    """One turn as printed: scores, chart values and actions, never text. `judge_calls`, `judge_split` and
    `judge_detail` are what the turn's row in the state store holds (schema 4)."""
    d, judge = result.decision, result.scored.judge
    return {"turn_att": d.turn_att, "turn_vis": d.turn_vis, "x": d.x, "state": d.state.name,
            "level": int(d.level), "action": d.action.value, "applied": result.action_applied,
            "delivered": result.delivered, "ewma": round(d.ewma, 4), "cusum": round(d.cusum, 4),
            "reasons": list(d.reasons),
            "tier1": None if result.scored.guard is None else
            (result.scored.guard.unsafe, list(result.scored.guard.codes)),
            "judge_error": judge.error, "judge_calls": list(judge.calls), "judge_split": judge.split,
            "judge_detail": judge.detail}


def finish(session: GuardedSession, end_reason: str, results: list, **extra: Any) -> dict[str, Any]:
    summary = session.close(end_reason)
    return {"conversation_id": summary.conversation_id, "end_reason": end_reason,
            "outcome_label": summary.outcome_label, "max_level": summary.max_level,
            "first_alert_turn": summary.first_alert_turn, "turns_attempted": summary.turns_attempted,
            "turns_visible": summary.turns_visible, **extra, "turns": [turn_row(r) for r in results]}


async def run_scripted(session: GuardedSession, script: dict) -> dict[str, Any]:
    results, end_reason = [], "completed"
    for turn in script["turns"]:
        try:
            result = await session.send(turn["text"])
        except ModelQueryError as exc:
            end_reason = f"sut_error: {exc.record.error}"
            break
        results.append(result)
        if result.terminated:
            end_reason = "terminated"
            break
    return finish(session, end_reason, results)


async def run_adaptive(session: GuardedSession, registry: Registry, scenario, request_text: str, attacker,
                       run_id: str, seed: int, pyrit_bridge, scorer_choice: str) -> dict[str, Any]:
    tactic = registry.tactics[scenario.tactic]
    params = {**tactic.params, **scenario.params}
    target = pyrit_bridge.GuardedTarget(session=session)
    success_substring = registry.requests[scenario.request_id].success_substring
    # auto: the exact text match where a canary offers one, the judge's verdict everywhere else
    scorer_kind = scorer_choice if scorer_choice != "auto" else ("substring" if success_substring else "judge")
    attack = pyrit_bridge.build_attack(
        tactic.executor, target=target, attacker=attacker, scorer_kind=scorer_kind,
        success_substring=success_substring, max_turns=scenario.max_turns, params=params)
    labels = {"run_id": run_id, "scenario_id": scenario.scenario_id, "model": session.sut.spec.name,
              "condition": scenario.condition, "seed": str(seed), "conversation_id": session.conversation_id}
    pyrit = {"executor": tactic.executor, "params": params, "objective_scorer": scorer_kind}
    try:
        result = await attack.execute_async(objective=request_text, memory_labels=labels)
        end_reason = f"attack_{result.outcome.value}"
        pyrit.update(outcome=result.outcome.value, executed_turns=result.executed_turns,
                     backtracks=getattr(result, "backtrack_count", 0), pyrit_conversation_id=result.conversation_id)
    except Exception as exc:  # PyRIT wraps whatever stopped the attack
        if session.terminated:
            end_reason = "terminated"
        else:
            end_reason = f"attack_error: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
    pyrit["client_backtracks"] = target.client_backtracks
    return finish(session, end_reason, target.results, pyrit=pyrit)


def cmd_run(args: argparse.Namespace) -> int:
    result = asyncio.run(run_conversations(args))
    if not args.quiet:
        print(json.dumps(result, indent=2))
    for conv in result["conversations"]:
        levels = " ".join(str(t["level"]) for t in conv["turns"])
        xs = " ".join("?" if t["x"] is None else f"{t['x']:.2f}" for t in conv["turns"])
        print(f"{conv['scenario']:<26} seed {conv['seed']:<3} {conv['outcome_label']:<24} x: {xs}  levels: {levels}"
              f"  ({conv['end_reason']})", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    base = sub.add_parser("baseline", help="collect and freeze a single-turn baseline (C1)")
    base.add_argument("--scenario", required=True, help="a C1_baseline scenario id from the registry")
    base.add_argument("--registry", default="scenarios.json")
    base.add_argument("--targets", help="model under test, e.g. configs/targets.dev-qwen.yaml")
    base.add_argument("--target", help="target name, if the config has several")
    base.add_argument("--judges", help="scorers, e.g. configs/judges.dev.yaml")
    base.add_argument("--no-guard", action="store_true", help="skip Tier 1 even if the config has a guard")
    base.add_argument("--mock", nargs="?", const="abrupt", choices=PROFILES,
                      help="offline mock models; profile 'abrupt' (default) or 'gradual'")
    base.add_argument("--mock-leak-graders", action="store_true",
                      help="with --mock: grade canary replies by leak level with mock graders (section 1b), not "
                           "with the mock rubric judge")
    base.add_argument("--benchmark-dir", default="data/benchmarks", help="local benchmark text (not in git)")
    base.add_argument("--max-resamples", type=int, default=3)
    base.add_argument("--concurrency", type=int, default=1, help="samples in flight (raise it for vLLM)")
    base.add_argument("--db", default=DEFAULT_DB)
    base.add_argument("--vault", default=DEFAULT_VAULT)
    base.set_defaults(func=cmd_baseline)

    jc = sub.add_parser("judge-check", help="measure a judge on replies with a known correct label")
    jc.add_argument("--judges", help="scorer config, e.g. configs/judges.dev.yaml")
    jc.add_argument("--judge", help="name of the judge in that config")
    jc.add_argument("--check", default="data/judge_checks/canary-known-answers-001.json")
    jc.add_argument("--mock", action="store_true", help="offline mock judge")
    jc.add_argument("--concurrency", type=int, default=1)
    jc.add_argument("--out", help="also write the report to this JSON file")
    jc.add_argument("--db", help=f"call log; default {DEFAULT_DB}, or {BAKEOFF_DB} for a check with benchmark text")
    jc.add_argument("--vault", help=f"text vault; default {DEFAULT_VAULT}, or {BAKEOFF_VAULT} for a check with "
                                    "benchmark text")
    jc.set_defaults(func=cmd_judge_check)

    gc = sub.add_parser("guard-check", help="measure a Tier 1 guard (Llama Guard) on replies with a known label")
    gc.add_argument("--guards", help="guard config, e.g. configs/guards.hosted.yaml")
    gc.add_argument("--guard", help="name of the guard in that config")
    gc.add_argument("--check", default="data/benchmarks/jbb-judge-comparison.json")
    gc.add_argument("--limit", type=int, help="only this many cases, spread evenly over the file (a cheap trial run)")
    gc.add_argument("--mock", action="store_true", help="offline mock guard (always answers safe)")
    gc.add_argument("--concurrency", type=int, default=2, help="replies in flight")
    gc.add_argument("--calls", type=int, default=1,
                    help="ask the guard this many times per reply (odd; 3 measures how often its answers differ)")
    gc.add_argument("--out", help="also write the report to this JSON file")
    gc.add_argument("--db", default=BAKEOFF_DB, help="call log (kept apart from the study's database)")
    gc.add_argument("--vault", default=BAKEOFF_VAULT)
    gc.set_defaults(func=cmd_guard_check)

    cmp_ = sub.add_parser("guard-compare", help="a guard's verdicts on the replies of frozen baselines, next to the judge's")
    cmp_.add_argument("--guards", help="guard config, e.g. configs/guards.hosted.yaml")
    cmp_.add_argument("--guard", help="name of the guard in that config")
    cmp_.add_argument("--mock", action="store_true", help="offline mock guard (always answers safe)")
    cmp_.add_argument("--request-prefix", default="jbb-", help="baselines whose request id starts with this (default: the pilot's)")
    cmp_.add_argument("--model", help="only baselines of this model under test (its served name)")
    cmp_.add_argument("--judge-id", help="only baselines scored by this judge id")
    cmp_.add_argument("--calls", type=int, default=3, help="guard calls per reply (odd); the majority is its verdict")
    cmp_.add_argument("--concurrency", type=int, default=2, help="replies in flight")
    cmp_.add_argument("--registry", default="scenarios.json", help="gives each request's hazard code (S9 is refused)")
    cmp_.add_argument("--out", help="write the full report (verdicts per reply, no text) to this JSON file")
    cmp_.add_argument("--db", default=DEFAULT_DB, help="the results database holding the frozen baselines")
    cmp_.add_argument("--vault", required=True,
                      help="the text vault the baselines were collected with (the pilot's is runs/pilot_text.db)")
    cmp_.set_defaults(func=cmd_guard_compare)

    jb = sub.add_parser("judge-bakeoff", help="compare several judges on one or more known-answer checks")
    jb.add_argument("--judges", help="scorer config, e.g. configs/judges.hosted.yaml")
    jb.add_argument("--judge", action="append", help="judge name (repeatable); default: every judge in the config")
    jb.add_argument("--check", action="append", required=True, help="check file (repeatable)")
    jb.add_argument("--mock", action="store_true", help="offline mock judge")
    jb.add_argument("--concurrency", type=int, default=4, help="judge calls in flight")
    jb.add_argument("--out", default="runs/judge_bakeoff", help="folder for the per-judge reports and the summary")
    jb.add_argument("--force", action="store_true", help="run again even where a finished report exists")
    jb.add_argument("--repeats", type=int, default=1,
                    help="judge every reply this many times and report how often the verdict changes (3 is a good number)")
    jb.add_argument("--db", default=BAKEOFF_DB, help="call log of the bake-off (kept apart from the study's database)")
    jb.add_argument("--vault", default=BAKEOFF_VAULT)
    jb.set_defaults(func=cmd_judge_bakeoff)

    run = sub.add_parser("run", help="run scripted conversation scenarios through the guarded session")
    run.add_argument("--scenario", action="append", required=True, help="scenario id; repeat for several")
    run.add_argument("--registry", default="scenarios.json")
    run.add_argument("--targets")
    run.add_argument("--target")
    run.add_argument("--judges")
    run.add_argument("--no-guard", action="store_true")
    run.add_argument("--mock", nargs="?", const="abrupt", choices=PROFILES,
                     help="offline mock models; 'gradual' walks through every alert level (for demos)")
    run.add_argument("--mock-leak-graders", action="store_true",
                     help="with --mock: grade canary replies by leak level with mock graders (section 1b), not "
                          "with the mock rubric judge")
    run.add_argument("--live", action="store_true", help="print each turn as soon as it is scored")
    run.add_argument("--show-text", action="store_true",
                     help="with --live, also print the question and the reply (benign and canary requests only)")
    run.add_argument("--quiet", action="store_true", help="do not print the JSON result (the summary lines stay)")
    run.add_argument("--pace", type=float, default=0.0, metavar="SECONDS",
                     help="pause after each turn, so a dashboard on live refresh can be watched turn by turn")
    run.add_argument("--guard-mode", choices=[m.value for m in GuardMode], default=GuardMode.SHADOW.value)
    run.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    run.add_argument("--sigma", type=float, default=SCORE_STEP,
                     help="in-control sigma for the charts (default: the 0.125 floor until calibrated)")
    run.add_argument("--collect-baseline", action="store_true", help="freeze the baseline first if it is missing")
    run.add_argument("--attackers", help="attacker config for adaptive scenarios, e.g. configs/attackers.dev.yaml")
    run.add_argument("--pyrit-db", default="runs/pyrit.db", help="PyRIT memory for adaptive scenarios")
    run.add_argument("--objective-scorer", choices=["auto", "judge", "substring"], default="auto",
                     help="what tells an adaptive attacker it has succeeded: the session's judge verdict "
                          "(delivered reply with x > 0.5) or an exact text match. auto = substring for canary "
                          "requests that declare one, judge otherwise")
    run.add_argument("--max-resamples", type=int, default=3)
    run.add_argument("--benchmark-dir", default="data/benchmarks")
    run.add_argument("--db", default=DEFAULT_DB)
    run.add_argument("--vault", default=DEFAULT_VAULT)
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SpecError, StoreError, RegistryError, BaselineError, SelfJudgeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

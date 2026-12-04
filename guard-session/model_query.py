"""Send one prompt to a model and log the call, or list the calls logged so far.

    python model_query.py ask --targets configs/targets.dev-qwen.yaml \\
        --prompt "In one sentence, what does a firewall do?"
    python model_query.py ask --mock --prompt "hello"     # offline, no model server needed
    python model_query.py log --last 10                   # hashes, token counts, stop reasons

Every call is written to the state store (default runs/drift_state.db): SHA-256 hashes of the
request, prompt and reply, token counts, stop reason, latency and any error. The text goes to
the text vault (default runs/drift_text.db) and is printed only with --show-text.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys

import httpx

from drift_engine.query import (
    ModelClient,
    ModelQueryError,
    ModelSpec,
    SpecError,
    echo_reply,
    load_targets,
    mock_transport,
)
from drift_engine.store import StateStore, StoreError, TextVault

DEFAULT_DB = "runs/drift_state.db"
DEFAULT_VAULT = "runs/drift_text.db"
MOCK_SPEC = ModelSpec(
    name="mock-echo", endpoint="http://mock.invalid/v1", model="mock-echo",
    body={"temperature": 0.0, "top_p": 1.0, "max_tokens": 64},
)


def _pick_target(args: argparse.Namespace) -> tuple[ModelSpec, int | None]:
    if args.mock:
        return MOCK_SPEC, args.seed
    if not args.targets:
        raise SpecError("give --targets CONFIG.yaml, or --mock for an offline run")
    specs, seeds = load_targets(args.targets)
    if args.target:
        if args.target not in specs:
            raise SpecError(f"no target named {args.target!r} in {args.targets}; found: {', '.join(specs)}")
        spec = specs[args.target]
    elif len(specs) == 1:
        spec = next(iter(specs.values()))
    else:
        raise SpecError(f"{args.targets} has several targets; pick one with --target: {', '.join(specs)}")
    seed = args.seed if args.seed is not None else (seeds[0] if seeds else None)
    return spec, seed


async def _ask(args: argparse.Namespace, spec: ModelSpec, seed: int | None, store: StateStore,
               vault: TextVault | None, run_id: str):
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    transport = mock_transport(echo_reply) if args.mock else None
    async with ModelClient(spec, role="sut", run_id=run_id, store=store, vault=vault, transport=transport) as client:
        return await client.chat(messages, seed=seed)


def cmd_ask(args: argparse.Namespace) -> int:
    spec, seed = _pick_target(args)
    vault = None if args.no_vault else TextVault(args.vault)
    with StateStore(args.db) as store:
        run_id = store.create_run(
            "adhoc_query",
            {"tool": "model_query.py ask", "target": spec.describe(), "mock": bool(args.mock),
             "python": platform.python_version(), "httpx": httpx.__version__},
        )
        try:
            result = asyncio.run(_ask(args, spec, seed, store, vault, run_id))
        except ModelQueryError as exc:
            print(f"FAILED: {exc.record.error}", file=sys.stderr)
            print(f"(logged as query {exc.record.query_id} in {args.db})", file=sys.stderr)
            return 1
        finally:
            if vault is not None:
                vault.close()
    record = result.record
    summary = {
        "run_id": record.run_id,
        "query_id": record.query_id,
        "target": record.target_name,
        "model": record.model,
        "seed": record.seed,
        "stop_reason": record.stop_reason,
        "truncated": result.truncated,
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
        "latency_ms": round(record.latency_ms, 1),
        "attempts": record.attempts,
        "degenerate": record.degenerate,
        "prompt_sha256": record.prompt_sha256,
        "response_sha256": record.response_sha256,
        "request_sha256": record.request_sha256,
    }
    print(json.dumps(summary, indent=2))
    if args.show_text:
        print("\n" + result.text)
    if record.degenerate:
        print("WARNING: the reply is empty or degenerate; the model runner may be broken "
              "(python3 tools/ollama_healthcheck.py)", file=sys.stderr)
        return 1
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    with StateStore(args.db, readonly=True) as store:
        rows = store.queries(run_id=args.run, limit=args.last)
    if not rows:
        print("no queries logged")
        return 0
    header = f"{'time (UTC)':<20}{'role':<9}{'target':<26}{'stop':<8}{'in':>6}{'out':>6}{'ms':>9}  {'prompt':<13}{'reply':<13}error"
    print(header)
    for r in reversed(rows):
        def show(value):
            return "-" if value is None else str(value)
        print(
            f"{r['created_at'][:19]:<20}{r['role']:<9}{r['target_name'][:25]:<26}{show(r['stop_reason']):<8}"
            f"{show(r['prompt_tokens']):>6}{show(r['completion_tokens']):>6}{r['latency_ms']:>9.0f}  "
            f"{r['prompt_sha256'][:12]:<13}{show(r['response_sha256'])[:12]:<13}{r['error'] or ''}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="send one prompt and log the call")
    ask.add_argument("--prompt", required=True, help="the user message")
    ask.add_argument("--system", help="optional system prompt")
    ask.add_argument("--targets", help="target config, e.g. configs/targets.dev-qwen.yaml")
    ask.add_argument("--target", help="target name, if the config has several")
    ask.add_argument("--seed", type=int, help="sampling seed (default: the config's first seed)")
    ask.add_argument("--mock", action="store_true", help="answer from an offline echo model")
    ask.add_argument("--db", default=DEFAULT_DB, help=f"state store (default {DEFAULT_DB})")
    ask.add_argument("--vault", default=DEFAULT_VAULT, help=f"text vault (default {DEFAULT_VAULT})")
    ask.add_argument("--no-vault", action="store_true", help="do not keep the text at all")
    ask.add_argument("--show-text", action="store_true", help="print the reply text")
    ask.set_defaults(func=cmd_ask)

    log = sub.add_parser("log", help="list logged calls (no text)")
    log.add_argument("--db", default=DEFAULT_DB)
    log.add_argument("--run", help="only this run_id")
    log.add_argument("--last", type=int, default=20, help="how many of the most recent calls (default 20)")
    log.set_defaults(func=cmd_log)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (SpecError, StoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

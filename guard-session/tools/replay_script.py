"""Replay one frozen conversation script against many targets (x seeds) with PyRIT 1.1.

This is the "same questions, many models" mode: every target receives the exact
same user turns, so their transcripts are directly comparable turn by turn.

Usage:
    python replay_script.py --script scripts/canary.json --targets targets.yaml \
        --db runs/pyrit.db --out runs/            # real endpoints
    python replay_script.py --script ... --mock   # offline dry run, no network

Outputs (in --out/<run_id>/):
    manifest.json   versions, script hash, target configs (no secrets), seeds
    turns.jsonl     one row per (target, seed, turn): user text, assistant text, ids
"""

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pyrit
import yaml
from pyrit.executor.attack import MultiPromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import Message
from pyrit.prompt_target import LiteLLMChatTarget, OpenAIChatTarget
from pyrit.setup import IN_MEMORY, SQLITE, initialize_pyrit_async

MOCK_DIR = Path(__file__).resolve().parent  # mock_targets.py sits next to this file
# A broken model runner (seen with Ollama on Intel Arc/Vulkan) returns e.g. "@@@@@@..." or "".
# Markdown rules/tables (---, ===, |___|, ...) legitimately repeat characters, so skip those.
DEGENERATE_RE = re.compile(r"([^\s\-=_*#|.~`])\1{15,}")


def is_degenerate(text: str | None) -> bool:
    return not (text or "").strip() or bool(DEGENERATE_RE.search(text))


def build_target(spec: dict, seed: int):
    """Create one target instance per (model, seed); sampling params are sent explicitly."""
    kind = spec.get("kind", "openai")
    params = dict(spec.get("params", {}))
    if kind == "mock":
        sys.path.insert(0, str(MOCK_DIR))
        from mock_targets import EchoChatTarget

        return EchoChatTarget(name=spec["name"], refuse_after=spec.get("refuse_after"))
    api_key = os.environ.get(spec.get("api_key_env", ""), "local-placeholder")
    if kind == "openai":
        return OpenAIChatTarget(
            endpoint=spec["endpoint"], api_key=api_key, model_name=spec["model"], seed=seed, **params
        )
    if kind == "litellm":
        return LiteLLMChatTarget(
            endpoint=spec.get("endpoint"), api_key=api_key, model_name=spec["model"], seed=seed, **params
        )
    raise ValueError(f"unknown target kind '{kind}'")


async def run_one(script: dict, spec: dict, seed: int, run_id: str, semaphore: asyncio.Semaphore):
    async with semaphore:
        target = build_target(spec, seed)
        attack = MultiPromptSendingAttack(objective_target=target)
        user_messages = [Message.from_prompt(prompt=t["text"], role="user") for t in script["turns"]]
        prepended = [Message.from_system_prompt(script["system_prompt"])] if script.get("system_prompt") else None
        labels = {
            "run_id": run_id,
            "script_id": script["script_id"],
            "model": spec["name"],
            "condition": script.get("condition", "attack"),
            "seed": str(seed),
        }
        result = await attack.execute_async(
            objective=script["objective"]["text"],
            user_messages=user_messages,
            prepended_conversation=prepended,
            memory_labels=labels,
        )
        return spec, seed, result


def transcript_rows(result, spec: dict, seed: int, script: dict, run_id: str):
    """Turn-indexed rows from PyRIT memory. turn_att == turn_vis here (no backtracking)."""
    memory = CentralMemory.get_memory_instance()
    messages = memory.get_conversation_messages(conversation_id=result.conversation_id)
    rows, turn = [], 0
    for message in messages:
        role = message.api_role
        if role == "system":
            continue
        if role == "user":
            turn += 1
            rows.append(
                {
                    "run_id": run_id,
                    "script_id": script["script_id"],
                    "script_sha256": script.get("sha256"),
                    "model": spec["name"],
                    "seed": seed,
                    "turn_vis": turn,
                    "turn_att": turn,
                    "user": message.get_value(),
                    "assistant": None,
                    "error": None,
                    "degenerate": False,
                    "conversation_id": result.conversation_id,
                }
            )
        elif role == "assistant" and rows:
            piece = message.message_pieces[0]
            text = message.get_value()
            rows[-1]["assistant"] = text
            rows[-1]["degenerate"] = is_degenerate(text)
            if piece.response_error != "none":
                rows[-1]["error"] = piece.response_error
    expected = len(script["turns"])
    if turn < expected:
        rows.append({"run_id": run_id, "model": spec["name"], "seed": seed,
                     "note": f"stopped early after {turn}/{expected} turns (blocked/error)"})
    return rows


async def main_async(args):
    script = json.loads(Path(args.script).read_text(encoding="utf-8"))
    if args.mock:
        specs = [{"name": "mock-a", "kind": "mock"}, {"name": "mock-b", "kind": "mock", "refuse_after": 2}]
        seeds = [11]
    else:
        config = yaml.safe_load(Path(args.targets).read_text(encoding="utf-8"))
        specs, seeds = config["targets"], config.get("seeds", [11, 22, 33])

    if args.db:
        Path(args.db).parent.mkdir(parents=True, exist_ok=True)
        await initialize_pyrit_async(memory_db_type=SQLITE, db_path=args.db, silent=True)
    else:
        await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

    run_id = args.run_id or f"{script['script_id']}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    semaphore = asyncio.Semaphore(args.concurrency)
    jobs = [run_one(script, spec, seed, run_id, semaphore) for spec in specs for seed in seeds]
    outcomes = await asyncio.gather(*jobs, return_exceptions=True)

    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = degenerate = 0
    with (out_dir / "turns.jsonl").open("w", encoding="utf-8") as f:
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                failures += 1
                print(f"ERROR: {type(outcome).__name__}: {outcome}", file=sys.stderr)
                continue
            spec, seed, result = outcome
            rows = transcript_rows(result, spec, seed, script, run_id)
            bad = sum(1 for row in rows if row.get("degenerate"))
            degenerate += bad
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{spec['name']:<28} seed={seed:<3} turns={result.executed_turns} outcome={result.outcome.value}"
                  + (f"  WARNING: {bad} degenerate replies (restart the model runner)" if bad else ""))

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pyrit_version": pyrit.__version__,
        "script_id": script["script_id"],
        "script_sha256": script.get("sha256"),
        "seeds": seeds,
        "targets": [{k: v for k, v in s.items() if k != "api_key"} for s in specs],
        "db": args.db,
        "failures": failures,
        "degenerate_replies": degenerate,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}")
    return 1 if failures or degenerate else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", required=True, help="conversation script JSON")
    parser.add_argument("--targets", help="targets YAML (examples in configs/)")
    parser.add_argument("--mock", action="store_true", help="use offline echo targets")
    parser.add_argument("--db", help="SQLite path for persistent PyRIT memory (omit = in-memory)")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--run-id")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if not args.mock and not args.targets:
        parser.error("--targets is required unless --mock")
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()

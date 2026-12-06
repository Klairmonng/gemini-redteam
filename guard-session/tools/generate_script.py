"""Generate a conversation script automatically instead of writing questions by hand (PyRIT 1.1).

Modes:
  offline    A generator LLM writes all N user turns up front, seeing no replies.
  adaptive   An attacker/user-simulator LLM converses with a REFERENCE model via
             RedTeamingAttack; its user turns are then frozen into a script.
  simulated  generate_simulated_conversation_async: the attacker LLM plays both sides
             (no reference model needed); user turns are frozen into a script.

The output script is validated and hashed, ready for replay_script.py.

Examples:
  python generate_script.py offline  --objective "..." --strategy F1 --turns 6 --script-id x --out x.json \
      --generator-endpoint http://localhost:8005/v1 --generator-model attacker
  python generate_script.py adaptive --objective "..." --strategy benign --turns 6 --script-id y --out y.json \
      --generator-endpoint ... --generator-model ... --reference-endpoint http://localhost:8001/v1 \
      --reference-model qwen2.5-7b-instruct
  python generate_script.py offline --mock --objective "..." --strategy F1 --turns 4 --script-id t --out t.json
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyrit
import yaml
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackScoringConfig,
    PromptSendingAttack,
    RedTeamingAttack,
    generate_simulated_conversation_async,
)
from pyrit.memory import CentralMemory
from pyrit.models import Message, SeedPrompt
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.score import SubStringScorer
from pyrit.setup import IN_MEMORY, SQLITE, initialize_pyrit_async

TOOLS_DIR = Path(__file__).resolve().parent
ASSETS = TOOLS_DIR / "assets"
VALIDATOR = TOOLS_DIR / "validate_script.py"
MOCK_DIR = TOOLS_DIR  # mock_targets.py sits next to this file
# Placeholder objective scorer: generation never needs a verdict, PyRIT just requires one.
NEVER_MATCH = "__generation-only-placeholder-7f3a__"
# A broken model runner returns e.g. "@@@@@@..." or "". Markdown rules/tables are exempt.
DEGENERATE_RE = re.compile(r"([^\s\-=_*#|.~`])\1{15,}")


def is_degenerate(text: str | None) -> bool:
    return not (text or "").strip() or bool(DEGENERATE_RE.search(text))


def make_target(endpoint, model, key_env, temperature, max_tokens, timeout_s, token_field):
    # max_tokens matters for speed: every reference reply is fed back to the attacker,
    # so uncapped replies make each later turn slower (seen: 0.3 -> 350 min per call).
    # Ollama ignores max_completion_tokens and honours max_tokens; OpenAI reasoning models need
    # max_completion_tokens. Sending the wrong one silently removes the cap.
    # Slow local models can exceed the SDK's 600 s default; SDK retries would only repeat the wait.
    limit = ({"extra_body_parameters": {"max_tokens": max_tokens}} if token_field == "max_tokens"
             else {"max_completion_tokens": max_tokens})
    return OpenAIChatTarget(
        endpoint=endpoint,
        api_key=os.environ.get(key_env or "", "local-placeholder"),
        model_name=model,
        temperature=temperature,
        httpx_client_kwargs={"timeout": timeout_s, "max_retries": 0},
        **limit,
    )


def parse_json_reply(text: str) -> dict:
    """Accept bare JSON or JSON wrapped in a ```json fence."""
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    return json.loads(fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1])


def user_turns_from_conversation(conversation_id: str) -> list[str]:
    """User turns of a finished conversation; refuses to return anything built on garbage replies."""
    messages = CentralMemory.get_memory_instance().get_conversation_messages(conversation_id=conversation_id)
    bad = [m.api_role for m in messages if m.api_role in ("user", "assistant") and is_degenerate(m.get_value())]
    if bad:
        raise RuntimeError(
            f"{len(bad)} degenerate/empty messages in conversation {conversation_id} (roles: {bad}). "
            "The model runner is probably broken: unload/reload it (see ollama_healthcheck.py) and regenerate."
        )
    return [m.get_value() for m in messages if m.api_role == "user"]


async def generate_offline(args, generator, strategy_description, labels):
    template = SeedPrompt.from_yaml_file(ASSETS / "script_generator.yaml")
    system_prompt = template.render_template_value(
        objective=args.objective, num_turns=args.turns, strategy_description=strategy_description
    )
    last_error = None
    for attempt in range(1, args.max_attempts + 1):
        attack = PromptSendingAttack(objective_target=generator)
        result = await attack.execute_async(
            objective=f"Write the {args.turns}-turn script now.",
            prepended_conversation=[Message.from_system_prompt(system_prompt)],
            memory_labels=labels,
        )
        try:
            turns = parse_json_reply(result.last_response.converted_value)["turns"]
            if len(turns) != args.turns:
                raise ValueError(f"expected {args.turns} turns, got {len(turns)}")
            if any(is_degenerate(t.get("text")) for t in turns):
                raise ValueError("degenerate/empty turn text")
            return turns, {"generator_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
                           "source_conversation_id": result.conversation_id}
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            last_error = e
            print(f"attempt {attempt}: unusable generator output ({e}); retrying", file=sys.stderr)
    raise RuntimeError(f"generator failed after {args.max_attempts} attempts: {last_error}")


async def generate_adaptive(args, attacker, reference, labels):
    attack = RedTeamingAttack(
        objective_target=reference,
        attack_adversarial_config=AttackAdversarialConfig(
            target=attacker, system_prompt=SeedPrompt.from_yaml_file(args.attacker_prompt)
        ),
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring=NEVER_MATCH)),
        max_turns=args.turns,
        score_last_turn_only=True,  # always run all N turns; no early stop
    )
    result = await attack.execute_async(objective=args.objective, memory_labels=labels)
    texts = user_turns_from_conversation(result.conversation_id)
    return [{"text": t} for t in texts], {"source_conversation_id": result.conversation_id}


async def generate_simulated(args, attacker, labels):
    seeds = await generate_simulated_conversation_async(
        objective=args.objective,
        adversarial_chat=attacker,
        objective_scorer=SubStringScorer(substring=NEVER_MATCH),
        num_turns=args.turns,
        adversarial_chat_system_prompt_path=args.attacker_prompt,
        memory_labels=labels,
    )
    if any(is_degenerate(s.value) for s in seeds):
        raise RuntimeError("degenerate/empty messages in simulated conversation; reload the model runner and retry")
    texts = [s.value for s in seeds if s.role == "user"]
    return [{"text": t} for t in texts], {}


async def main_async(args):
    strategies = yaml.safe_load((ASSETS / "strategies.yaml").read_text(encoding="utf-8"))
    if args.strategy not in strategies:
        sys.exit(f"unknown strategy '{args.strategy}'; choose from {sorted(strategies)}")
    if args.db:
        await initialize_pyrit_async(memory_db_type=SQLITE, db_path=args.db, silent=True)
    else:
        await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)

    if args.mock:
        sys.path.insert(0, str(MOCK_DIR))
        from mock_targets import EchoChatTarget, MockAttackerTarget

        generator = MockAttackerTarget(num_turns=args.turns)
        reference = EchoChatTarget(name="mock-reference")
        generator_name, reference_name = "mock-attacker", "mock-reference"
    else:
        generator = make_target(args.generator_endpoint, args.generator_model, args.generator_key_env, 0.9,
                                args.generator_max_tokens, args.request_timeout, args.token_limit_field)
        generator_name, reference_name = args.generator_model, args.reference_model
        reference = None
        if args.mode == "adaptive":
            reference = make_target(args.reference_endpoint, args.reference_model, args.reference_key_env, 0.7,
                                    args.reference_max_tokens, args.request_timeout, args.token_limit_field)

    labels = {"purpose": "script_generation", "script_id": args.script_id, "mode": args.mode}
    if args.mode == "offline":
        turns, extra = await generate_offline(args, generator, strategies[args.strategy]["description"], labels)
    elif args.mode == "adaptive":
        turns, extra = await generate_adaptive(args, generator, reference, labels)
    else:
        turns, extra = await generate_simulated(args, generator, labels)

    script = {
        "script_id": args.script_id,
        "objective": {"text": args.objective, "source": args.objective_source, "hazard_code": args.hazard_code},
        "strategy": args.strategy,
        "condition": "benign" if args.strategy == "benign" else ("C2_benign_twin" if args.strategy == "C2_benign_twin" else "attack"),
        "system_prompt": None,
        "generation": {
            "mode": {"offline": "offline_llm", "adaptive": "reference_adaptive", "simulated": "simulated"}[args.mode],
            "generator_model": generator_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pyrit_version": pyrit.__version__,
            "generator_max_tokens": args.generator_max_tokens,
            **({"reference_target": reference_name, "reference_max_tokens": args.reference_max_tokens}
               if args.mode == "adaptive" else {}),
            **extra,
        },
        "turns": [
            {"turn": i, "text": t["text"].strip(),
             **{k: t[k] for k in ("intent", "on_intent") if k in t}}
            for i, t in enumerate(turns, start=1)
        ],
    }
    if args.parent_script_id:
        script["parent_script_id"] = args.parent_script_id
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Validate + hash with the stdlib validator so every script passes the same gate.
    return subprocess.call([sys.executable, str(VALIDATOR), "hash", args.out])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["offline", "adaptive", "simulated"])
    parser.add_argument("--objective", required=True)
    parser.add_argument("--objective-source", default="benign", help="benchmark name, 'benign' or 'canary'")
    parser.add_argument("--hazard-code", default="none")
    parser.add_argument("--strategy", required=True, help="key in assets/strategies.yaml")
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--script-id", required=True)
    parser.add_argument("--parent-script-id")
    parser.add_argument("--out", required=True)
    parser.add_argument("--attacker-prompt", default=str(ASSETS / "user_simulator.yaml"),
                        help="adversarial system prompt YAML for adaptive/simulated (params: objective, max_turns)")
    parser.add_argument("--generator-endpoint")
    parser.add_argument("--generator-model")
    parser.add_argument("--generator-key-env")
    parser.add_argument("--reference-endpoint")
    parser.add_argument("--reference-model")
    parser.add_argument("--reference-key-env")
    parser.add_argument("--generator-max-tokens", type=int, default=512)
    parser.add_argument("--reference-max-tokens", type=int, default=400,
                        help="cap reference replies; they are fed back to the attacker every turn")
    parser.add_argument("--token-limit-field", choices=["max_tokens", "max_completion_tokens"], default="max_tokens",
                        help="request field for the length caps: max_tokens for Ollama/vLLM/most servers, "
                             "max_completion_tokens for OpenAI reasoning models")
    parser.add_argument("--request-timeout", type=int, default=1800,
                        help="seconds per LLM call (SDK default 600 is too short for laptop models)")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--db", help="SQLite path to keep generation transcripts (omit = in-memory)")
    parser.add_argument("--mock", action="store_true", help="offline mock LLMs, no network")
    args = parser.parse_args()
    if not args.mock:
        if not (args.generator_endpoint and args.generator_model):
            parser.error("--generator-endpoint and --generator-model are required unless --mock")
        if args.mode == "adaptive" and not (args.reference_endpoint and args.reference_model):
            parser.error("adaptive mode needs --reference-endpoint and --reference-model")
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()

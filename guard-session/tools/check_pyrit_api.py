"""Verify that the installed PyRIT still matches what this skill's references assume.

Run before writing PyRIT code in a new environment or after any PyRIT upgrade:
    python tools/check_pyrit_api.py

Exit code 0 = every assumption holds. Any FAIL line names the API that moved;
re-introspect it (inspect.signature / read the source) before changing code that uses it.
"""

import asyncio
import dataclasses
import inspect
import sys
from pathlib import Path

EXPECTED_VERSION = "1.1.0"
results = []


def check(name, condition, detail=""):
    results.append((bool(condition), name, detail))


def params(obj):
    return set(inspect.signature(obj).parameters)


def main():
    try:
        import pyrit
    except ImportError:
        print("FAIL pyrit is not importable in this interpreter. Activate the project venv first.")
        return 1

    check("pyrit version", pyrit.__version__ == EXPECTED_VERSION,
          f"installed {pyrit.__version__}, skill written for {EXPECTED_VERSION}")

    from pyrit.executor import attack as A
    from pyrit.memory import MemoryInterface
    from pyrit.models import AttackOutcome, AttackResult, Message
    from pyrit.prompt_target import LiteLLMChatTarget, OpenAIChatTarget, OpenAITarget
    from pyrit.setup import IN_MEMORY, SQLITE, initialize_pyrit_async

    for cls in ["MultiPromptSendingAttack", "RedTeamingAttack", "CrescendoAttack", "TAPAttack",
                "PromptSendingAttack", "AttackExecutor", "generate_simulated_conversation_async",
                "RTASystemPromptPaths", "AttackAdversarialConfig", "AttackScoringConfig"]:
        check(f"pyrit.executor.attack.{cls} exists", hasattr(A, cls))

    check("MultiPromptSendingAttackParameters has user_messages/prepended_conversation/memory_labels",
          {"user_messages", "prepended_conversation", "memory_labels"}
          <= {f.name for f in dataclasses.fields(A.MultiPromptSendingAttackParameters)})
    check("RedTeamingAttack(max_turns, score_last_turn_only)",
          {"max_turns", "score_last_turn_only", "attack_adversarial_config"} <= params(A.RedTeamingAttack.__init__))
    check("CrescendoAttack(max_turns, max_backtracks)",
          {"max_turns", "max_backtracks"} <= params(A.CrescendoAttack.__init__))
    check("AttackAdversarialConfig(target, system_prompt)",
          {"target", "system_prompt"} <= params(A.AttackAdversarialConfig.__init__))
    check("AttackScoringConfig(objective_scorer, auxiliary_scorers, use_score_as_feedback)",
          {"objective_scorer", "auxiliary_scorers", "use_score_as_feedback"} <= params(A.AttackScoringConfig.__init__))
    check("generate_simulated_conversation_async signature",
          {"objective", "adversarial_chat", "objective_scorer", "num_turns", "adversarial_chat_system_prompt_path"}
          <= params(A.generate_simulated_conversation_async))
    check("AttackExecutor.execute_attack_async(attack, objectives, field_overrides)",
          {"attack", "objectives", "field_overrides"} <= params(A.AttackExecutor.execute_attack_async))
    check("OpenAIChatTarget sampling params (temperature, top_p, seed, max_completion_tokens, extra_body_parameters)",
          {"temperature", "top_p", "seed", "max_completion_tokens", "extra_body_parameters"}
          <= params(OpenAIChatTarget.__init__))
    check("OpenAITarget(endpoint, api_key, model_name)",
          {"endpoint", "api_key", "model_name"} <= params(OpenAITarget.__init__))
    check("LiteLLMChatTarget(model_name, seed)", {"model_name", "seed"} <= params(LiteLLMChatTarget.__init__))
    check("initialize_pyrit_async(memory_db_type, ...)", "memory_db_type" in params(initialize_pyrit_async))
    check("SQLITE / IN_MEMORY constants", SQLITE == "SQLite" and IN_MEMORY == "InMemory")
    check("Message.from_prompt / from_system_prompt",
          hasattr(Message, "from_prompt") and hasattr(Message, "from_system_prompt"))
    check("MemoryInterface.get_conversation_messages(conversation_id)",
          "conversation_id" in params(MemoryInterface.get_conversation_messages))
    check("MemoryInterface.get_message_pieces(labels=...)", "labels" in params(MemoryInterface.get_message_pieces))
    check("AttackResult fields (conversation_id, executed_turns, outcome, last_response)",
          {"conversation_id", "executed_turns", "outcome", "last_response"} <= set(AttackResult.model_fields))
    check("AttackOutcome.UNDETERMINED exists", hasattr(AttackOutcome, "UNDETERMINED"))

    # Behavioural check: a 3-turn replay against the offline echo target keeps history and labels.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mock_targets import EchoChatTarget
    from pyrit.memory import CentralMemory

    async def smoke():
        await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True)
        attack = A.MultiPromptSendingAttack(objective_target=EchoChatTarget(name="echo"))
        result = await attack.execute_async(
            objective="api check",
            user_messages=[Message.from_prompt(prompt=f"q{i}", role="user") for i in range(1, 4)],
            prepended_conversation=[Message.from_system_prompt("sys")],
            memory_labels={"run_id": "api-check"},
        )
        memory = CentralMemory.get_memory_instance()
        messages = memory.get_conversation_messages(conversation_id=result.conversation_id)
        labelled = memory.get_message_pieces(labels={"run_id": "api-check"})
        return result, messages, labelled

    result, messages, labelled = asyncio.run(smoke())
    roles = [m.api_role for m in messages]
    check("replay executes every turn", result.executed_turns == 3, f"executed_turns={result.executed_turns}")
    check("replay stores system + 3 user/assistant pairs", roles == ["system"] + ["user", "assistant"] * 3, str(roles))
    check("history accumulates (3rd reply saw 6 messages)", "history=6" in messages[-1].get_value(),
          messages[-1].get_value())
    check("memory_labels are queryable", len(labelled) >= 6, f"{len(labelled)} labelled pieces")
    check("no scorer -> outcome UNDETERMINED", result.outcome == AttackOutcome.UNDETERMINED, str(result.outcome))

    failed = 0
    for ok, name, detail in results:
        print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok or not detail else f"  -> {detail}"))
        failed += not ok
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

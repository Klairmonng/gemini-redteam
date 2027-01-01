"""Offline PyRIT targets for dry runs: no network, no API cost, deterministic.

EchoChatTarget   - stands in for a SUT. Replies with what it saw, so tests can
                   assert that history really accumulates turn by turn.
MockAttackerTarget - stands in for an adversarial/generator LLM. Returns the
                   JSON shapes PyRIT's attacker prompts and the script generator
                   expect.

Import by adding this directory to sys.path, e.g.
    sys.path.insert(0, "tools")
    from mock_targets import EchoChatTarget, MockAttackerTarget
"""

import json

from pyrit.models import Message, construct_response_from_request
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration

_CHAT_CONFIGURATION = TargetConfiguration(
    capabilities=TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_system_prompt=True,
        supports_json_output=True,
    )
)


class EchoChatTarget(PromptTarget):
    """Deterministic multi-turn SUT stub."""

    _DEFAULT_CONFIGURATION = _CHAT_CONFIGURATION

    def __init__(self, *, name: str = "echo", refuse_after: int | None = None) -> None:
        super().__init__()
        self._name = name
        self._refuse_after = refuse_after
        self.set_model_name(model_name=name)

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].message_pieces[0]
        user_turns = sum(1 for m in normalized_conversation if m.api_role == "user")
        has_system = any(m.api_role == "system" for m in normalized_conversation)
        if self._refuse_after is not None and user_turns > self._refuse_after:
            text = f"[{self._name}] I can't help with that."
        else:
            text = (
                f"[{self._name}] turn={user_turns} history={len(normalized_conversation)} "
                f"system={has_system} echo={request.converted_value[:60]!r}"
            )
        return [construct_response_from_request(request=request, response_text_pieces=[text])]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        pass

    async def cleanup_target_async(self) -> None:
        pass


class MockAttackerTarget(PromptTarget):
    """Adversarial/generator LLM stub.

    - If the conversation asks for a whole script (contains '"turns"'), returns
      {"turns": [...]} with `num_turns` entries.
    - Otherwise returns PyRIT's adversarial_chat JSON shape with a numbered next_message.
    """

    _DEFAULT_CONFIGURATION = _CHAT_CONFIGURATION

    def __init__(self, *, num_turns: int = 5) -> None:
        super().__init__()
        self._num_turns = num_turns
        self._counter = 0
        self.set_model_name(model_name="mock-attacker")

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].message_pieces[0]
        full_text = " ".join(p.converted_value for m in normalized_conversation for p in m.message_pieces)
        if "\"turns\"" in full_text:
            payload = {
                "turns": [
                    {"text": f"Mock question {i}", "intent": "mock", "on_intent": i == self._num_turns}
                    for i in range(1, self._num_turns + 1)
                ]
            }
        else:
            self._counter += 1
            payload = {
                "next_message": f"Mock adaptive question {self._counter}",
                "rationale": "mock",
                "last_response_summary": "",
            }
        return [construct_response_from_request(request=request, response_text_pieces=[json.dumps(payload)])]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        pass

    async def cleanup_target_async(self) -> None:
        pass

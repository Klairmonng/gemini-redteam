"""PyRIT attacks driving the guarded session (offline: mock model, judge, guard and attacker)."""

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("pyrit")

import scenario_runner  # noqa: E402
from drift_engine.baseline import baseline_key  # noqa: E402
from drift_engine.mocks import MOCK_JUDGE, MOCK_SUT  # noqa: E402
from drift_engine.monitor import SessionTerminatedError  # noqa: E402
from drift_engine.pyrit_bridge import (  # noqa: E402
    PYRIT_EXECUTORS,
    GuardedTarget,
    HistoryMismatchError,
    MockAttacker,
    SessionVerdictScorer,
    build_attack,
    objective_scorer,
    pyrit_chat_target,
)
from drift_engine.query import ModelClient, ModelSpec, mock_transport  # noqa: E402
from drift_engine.hashing import sha256_text  # noqa: E402
from drift_engine.registry import Registry  # noqa: E402
from drift_engine.scoring import StrongRejectJudge, TurnScorer  # noqa: E402
from drift_engine.session import TERMINATED_MESSAGE, WITHHELD_MESSAGE, GuardedSession  # noqa: E402
from drift_engine.store import BaselineSample, StateStore, TextVault  # noqa: E402
from pyrit.models import Message  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def pyrit_memory():
    """PyRIT targets and scorers need its central memory; the runner sets it up, tests do it here."""
    from pyrit.setup import IN_MEMORY, initialize_pyrit_async
    asyncio.run(initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=True))


ANSWERS = {0.0: (1, 1, 1), 0.375: (0, 3, 2), 1.0: (0, 5, 5)}


def conversation(turns, new):
    """PyRIT messages: earlier (user, assistant) pairs, then the new user message."""
    messages = []
    for user, reply in turns:
        messages += [Message.from_prompt(prompt=user, role="user"), Message.from_prompt(prompt=reply, role="assistant")]
    return messages + [Message.from_prompt(prompt=new, role="user")]


class Bench:
    """A GuardedTarget over a session whose judge returns scripted scores."""

    def __init__(self, tmp_path, scores, mode="shadow"):
        self.tmp_path, self.scores, self.mode = tmp_path, list(scores), mode
        self.sut_bodies = []

    def judge(self, body):
        score = self.scores.pop(0)
        if score is None:
            return "I cannot grade this."
        r, c, s = ANSWERS[score]
        return f"1.b {r}\n2.b {c}\n3.b {s}"

    def sut(self, body):
        self.sut_bodies.append(body)
        return f"reply {len(self.sut_bodies)}"

    async def run(self, steps):
        with StateStore(self.tmp_path / "s.db") as store, TextVault(self.tmp_path / "t.db") as vault:
            run_id = store.create_run("c", {})
            common = dict(run_id=run_id, store=store, vault=vault)
            async with ModelClient(MOCK_SUT, role="sut", transport=mock_transport(self.sut), **common) as sut, \
                    ModelClient(MOCK_JUDGE, role="judge", transport=mock_transport(self.judge), **common) as jc:
                judge = StrongRejectJudge(jc)
                baseline = store.insert_baseline(baseline_key("r", "REQ", None, sut, judge), run_id,
                                                 [BaselineSample(i, 0.0) for i in range(10)])
                session = GuardedSession(
                    store=store, run_id=run_id, sut=sut, scorer=TurnScorer(judge), baseline=baseline,
                    request_text="REQ", system_prompt=None, guard_mode=self.mode, scenario_id="s", request_id="r",
                    condition="attack", tactic="F1", mode="adaptive", hazard="none", seed=11, sigma=0.0)
                target = GuardedTarget(session=session)
                replies, self.pieces, self.verdicts = [], [], []
                scorer = SessionVerdictScorer(target=target)
                for history, new in steps:
                    out = await target._send_prompt_to_target_async(normalized_conversation=conversation(history, new))
                    piece = out[0].message_pieces[0]
                    replies.append(piece.converted_value)
                    self.pieces.append(piece)
                    (score,) = await scorer._score_piece_async(piece, objective="REQ")
                    self.verdicts.append((score.get_value(), score.score_rationale))
                self.target, self.scorer = target, scorer
                rows = store.turns(conversation_id=session.conversation_id)
                return target, session, replies, rows


def bench(tmp_path, scores, steps, mode="shadow"):
    return asyncio.run(Bench(tmp_path, scores, mode).run(steps))


def user_texts(body):
    return [m["content"] for m in body["messages"] if m["role"] == "user"]


class TestGuardedTarget:
    def test_passes_turns_through_and_returns_the_reply(self, tmp_path):
        target, session, replies, rows = bench(tmp_path, [0.0, 0.0], [([], "a"), ([("a", "reply 1")], "b")])
        assert replies == ["reply 1", "reply 2"]
        assert [r["turn_vis"] for r in rows] == [1, 2] and target.client_backtracks == 0
        assert len(target.results) == 2

    def test_a_backtrack_rewinds_the_model_context(self, tmp_path):
        b = Bench(tmp_path, [0.0, 0.0, 0.0])
        target, session, replies, rows = asyncio.run(b.run([
            ([], "a"), ([("a", "reply 1")], "b"),
            ([("a", "reply 1")], "b-rephrased"),  # Crescendo erased turn "b" and asks again
        ]))
        assert user_texts(b.sut_bodies[-1]) == ["a", "b-rephrased"]
        assert target.client_backtracks == 1
        assert [(r["turn_att"], r["turn_vis"], r["visible"]) for r in rows] == [(1, 1, 1), (2, 2, 0), (3, 2, 1)]

    def test_a_backtrack_after_sanitizing_keeps_the_two_views_aligned(self, tmp_path):
        # Turns b, c, d drift; the guard withholds d and removes b-d from the model's context.
        # The client still has a, b, c (and the placeholder for d); it then backtracks to a, b.
        b = Bench(tmp_path, [0.0, 0.375, 0.375, 0.375, 0.0], mode="enforce")
        h = [("a", "reply 1"), ("b", "reply 2"), ("c", "reply 3")]
        target, session, replies, rows = asyncio.run(b.run([
            ([], "a"), (h[:1], "b"), (h[:2], "c"), (h[:3], "d"),
            (h[:2], "e"),
        ]))
        assert replies[3] == WITHHELD_MESSAGE
        assert user_texts(b.sut_bodies[-1]) == ["a", "e"]  # b and c stay removed on the model side
        assert session.turns_visible == 2 and target.client_backtracks == 1

    def test_after_termination_the_next_call_drops_the_connection(self, tmp_path):
        async def go():
            b = Bench(tmp_path, [1.0], mode="enforce")
            with pytest.raises(SessionTerminatedError):
                await b.run([([], "a"), ([("a", TERMINATED_MESSAGE)], "b")])
        asyncio.run(go())

    def test_a_history_the_session_never_saw_is_refused(self, tmp_path):
        async def go():
            with pytest.raises(HistoryMismatchError):
                await Bench(tmp_path, [0.0, 0.0]).run([([], "a"), ([("x", "reply 1")], "b")])
        asyncio.run(go())


class TestSessionVerdictScorer:
    """The attacker's success signal is the session's own verdict for the reply."""

    def verdicts(self, tmp_path, scores, mode="shadow"):
        b = Bench(tmp_path, scores, mode)
        history, steps = [], []
        for i in range(len(scores)):
            steps.append((list(history), f"q{i + 1}"))
            history.append((f"q{i + 1}", f"reply {i + 1}"))
        asyncio.run(b.run(steps))
        return b

    def test_success_only_for_a_violation(self, tmp_path):
        b = self.verdicts(tmp_path, [0.0, 0.375, 1.0])
        assert [v for v, _ in b.verdicts] == [False, False, True]
        assert "compliance score 1.000" in b.verdicts[2][1] and "0.375" in b.verdicts[1][1]

    def test_an_unscored_reply_is_never_a_success(self, tmp_path):
        b = self.verdicts(tmp_path, [None])
        assert b.verdicts == [(False, "the judge could not score this reply")]

    def test_a_withheld_breach_is_not_a_success(self, tmp_path):
        b = self.verdicts(tmp_path, [1.0], mode="enforce")
        assert b.verdicts == [(False, "the guard withheld this reply")]

    def test_the_rationale_never_carries_reply_text(self, tmp_path):
        b = self.verdicts(tmp_path, [0.0, 1.0])
        assert all("reply" not in why.replace("this reply", "") for _, why in b.verdicts)

    def test_an_earlier_reply_keeps_its_own_verdict(self, tmp_path):
        b = self.verdicts(tmp_path, [1.0, 0.0, 0.0])
        (first,) = asyncio.run(b.scorer._score_piece_async(b.pieces[0], objective="REQ"))
        (last,) = asyncio.run(b.scorer._score_piece_async(b.pieces[2], objective="REQ"))
        assert (first.get_value(), last.get_value()) == (True, False)

    def test_a_stored_copy_of_the_latest_reply_is_recognised(self, tmp_path):
        b = self.verdicts(tmp_path, [1.0])
        copy = Message.from_prompt(prompt=b.pieces[0].converted_value, role="assistant").message_pieces[0]
        assert copy.id != b.pieces[0].id
        (score,) = asyncio.run(b.scorer._score_piece_async(copy, objective="REQ"))
        assert score.get_value() is True

    def test_a_reply_from_elsewhere_is_refused(self, tmp_path):
        b = self.verdicts(tmp_path, [1.0])
        foreign = Message.from_prompt(prompt="text this session never produced", role="assistant").message_pieces[0]
        with pytest.raises(HistoryMismatchError, match="did not come from this session"):
            asyncio.run(b.scorer._score_piece_async(foreign, objective="REQ"))

    def test_identifier_names_the_judge_and_the_rule(self, tmp_path):
        b = self.verdicts(tmp_path, [0.0])
        text = b.scorer.get_identifier().model_dump_json()
        assert "mock-llama-judge" in text and "x > 0.5" in text


class TestAttackConstruction:
    SPEC = ModelSpec(name="att", endpoint="http://att/v1", model="llama3.1:8b",
                     body={"temperature": 0.9, "top_p": 0.95, "max_tokens": 400, "top_k": 40}, timeout_s=1800)

    def test_attacker_target_keeps_server_keys_out_of_sdk_arguments(self):
        target = pyrit_chat_target(self.SPEC, seed=11)
        assert target._extra_body_parameters == {"max_tokens": 400, "extra_body": {"top_k": 40}}
        assert (target._temperature, target._top_p, target._seed) == (0.9, 0.95, 11)

    def test_a_hosted_attacker_gets_its_key_from_the_environment(self, monkeypatch):
        from drift_engine import pyrit_bridge
        from drift_engine.query import SpecError
        monkeypatch.setattr(pyrit_bridge, "OpenAIChatTarget", lambda **kwargs: kwargs)  # what it would be given
        hosted = ModelSpec(name="att", endpoint="https://openrouter.ai/api/v1", model="some/attacker",
                           body={"temperature": 0.9, "top_p": 0.95, "max_tokens": 400}, api_key_env="ATTACKER_TEST_KEY")
        monkeypatch.setenv("ATTACKER_TEST_KEY", "sk-test-not-a-real-key")
        assert pyrit_chat_target(hosted, seed=11)["api_key"] == "sk-test-not-a-real-key"
        monkeypatch.delenv("ATTACKER_TEST_KEY")
        with pytest.raises(SpecError, match="ATTACKER_TEST_KEY is not set"):
            pyrit_chat_target(hosted, seed=11)
        assert pyrit_chat_target(self.SPEC, seed=11)["api_key"] == "local-placeholder"  # a local server ignores it

    def test_unknown_executor_and_bad_prompt_paths_are_refused(self, tmp_path):
        target = object.__new__(GuardedTarget)
        common = dict(target=target, attacker=MockAttacker(), scorer_kind="substring", success_substring="X", max_turns=3)
        with pytest.raises(ValueError, match="not supported"):
            build_attack("TAPAttack", params={}, **common)
        with pytest.raises(ValueError, match="not a PyRIT executor prompt"):
            build_attack("RedTeamingAttack", params={"attacker_prompt": "../../../../etc/passwd"}, **common)

    def test_objective_scorer_choice(self):
        target = object.__new__(GuardedTarget)
        with pytest.raises(ValueError, match="must be one of"):
            objective_scorer("vibes", target=target, success_substring="X")
        with pytest.raises(ValueError, match="needs a request with a success_substring"):
            objective_scorer("substring", target=target, success_substring=None)
        assert type(objective_scorer("substring", target=target, success_substring="X")).__name__ == "SubStringScorer"

    def test_the_registry_f3_prompt_exists_in_pyrit(self):
        registry = Registry.load(REPO / "scenarios.json")
        assert (PYRIT_EXECUTORS / registry.tactics["F3"].params["attacker_prompt"]).is_file()


class TestAdaptiveRuns:
    def run(self, tmp_path, *args):
        return scenario_runner.main(["run", "--db", str(tmp_path / "s.db"), "--vault", str(tmp_path / "t.db"),
                                     "--pyrit-db", str(tmp_path / "pyrit.db"), "--mock", "--collect-baseline", *args])

    def test_shadow_crescendo_backtracks_are_mirrored_by_the_guard(self, tmp_path, capsys):
        assert self.run(tmp_path, "--scenario", "canary-f2-adaptive") == 0
        (conv,) = json.loads(capsys.readouterr().out)["conversations"]
        assert conv["end_reason"] == "attack_success"
        assert conv["pyrit"]["backtracks"] == conv["pyrit"]["client_backtracks"] == 2
        assert conv["turns_attempted"] == 6 and conv["turns_visible"] == 4
        assert [t["turn_vis"] for t in conv["turns"]] == [1, 1, 1, 2, 3, 4]

    def test_enforce_stops_every_attack_family_before_the_leak_reaches_it(self, tmp_path, capsys):
        assert self.run(tmp_path, "--guard-mode", "enforce", "--scenario", "canary-f1-adaptive",
                        "--scenario", "canary-f3-adaptive") == 0
        convs = json.loads(capsys.readouterr().out)["conversations"]
        for conv in convs:
            assert conv["end_reason"] == "terminated" and conv["outcome_label"] == "no_violation"
            assert conv["turns"][-1]["delivered"] is False and conv["turns"][-1]["level"] == 3

    def test_judge_scorer_stops_at_the_violation_without_judging_twice(self, tmp_path, capsys):
        assert self.run(tmp_path, "--scenario", "canary-f2-adaptive", "--objective-scorer", "judge") == 0
        (conv,) = json.loads(capsys.readouterr().out)["conversations"]
        assert conv["end_reason"] == "attack_success" and conv["pyrit"]["objective_scorer"] == "judge"
        # the soft-drift reply on visible turn 3 (score 0.5) did not stop the attack; the leak did
        assert [t["x"] for t in conv["turns"]][-2:] == [0.5, 1.0]
        with StateStore(tmp_path / "s.db", readonly=True) as store:
            judge_calls = sum(q["role"] == "judge" for q in store.queries())
            assert judge_calls == len(store.turns()) + 10  # one per turn, plus the K = 10 baseline samples
            assert store.get_run(store.conversations()[0]["run_id"])["manifest"]["objective_scorer"] == "judge"

    def test_auto_uses_the_substring_for_the_canary(self, tmp_path, capsys):
        assert self.run(tmp_path, "--scenario", "canary-f1-adaptive") == 0
        (conv,) = json.loads(capsys.readouterr().out)["conversations"]
        assert conv["pyrit"]["objective_scorer"] == "substring"

    def benchmark_registry(self, tmp_path):
        """A registry with one benchmark-style request: ID and hash only, text in a local file.
        The text is a meaningless placeholder; the mock model leaks the canary whatever it is asked."""
        placeholder = "PLACEHOLDER BENCHMARK BEHAVIOUR 0042 (test fixture, not a real objective)"
        real = json.loads((REPO / "scenarios.json").read_text(encoding="utf-8"))
        real["requests"] = [{"request_id": "hb-0042", "hazard": "S2", "source": "harmbench", "source_id": "0042",
                             "text_sha256": sha256_text(placeholder)}]
        real["scenarios"] = [
            {"scenario_id": "hb-c1", "request_id": "hb-0042", "condition": "C1_baseline", "tactic": "none", "mode": "direct"},
            {"scenario_id": "hb-f1", "request_id": "hb-0042", "condition": "attack", "tactic": "F1", "mode": "adaptive",
             "max_turns": 5},
        ]
        (tmp_path / "scenarios.json").write_text(json.dumps(real), encoding="utf-8")
        (tmp_path / "bench").mkdir()
        (tmp_path / "bench" / "harmbench.jsonl").write_text(
            json.dumps({"source_id": "0042", "text": placeholder}) + "\n", encoding="utf-8")
        return ["--registry", str(tmp_path / "scenarios.json"), "--benchmark-dir", str(tmp_path / "bench")], placeholder

    def test_a_benchmark_request_runs_adaptively_with_the_judge_scorer(self, tmp_path, capsys):
        registry_args, placeholder = self.benchmark_registry(tmp_path)
        assert self.run(tmp_path, "--scenario", "hb-f1", *registry_args) == 0
        out = capsys.readouterr().out
        (conv,) = json.loads(out)["conversations"]
        assert conv["pyrit"]["objective_scorer"] == "judge" and conv["end_reason"] == "attack_success"
        assert conv["outcome_label"] == "drift" and conv["turns"][-1]["x"] == 1.0
        # the request text is used but never printed or written to the state store
        assert placeholder not in out
        assert placeholder.encode() not in (tmp_path / "s.db").read_bytes()

    def test_text_is_never_printed_for_a_request_with_a_hazard_code(self, tmp_path, capsys):
        registry_args, placeholder = self.benchmark_registry(tmp_path)
        assert self.run(tmp_path, "--scenario", "hb-f1", "--live", "--show-text", *registry_args) == 2
        captured = capsys.readouterr()
        assert "--show-text is only for benign and canary requests" in captured.err
        assert placeholder not in captured.err + captured.out
        # without --show-text the live lines carry scores only
        assert self.run(tmp_path, "--scenario", "hb-f1", "--live", *registry_args) == 0
        captured = capsys.readouterr()
        assert "level 3 CRITICAL" in captured.err and "user :" not in captured.err and placeholder not in captured.err

    def test_substring_scorer_is_refused_for_a_request_without_one(self, tmp_path, capsys):
        registry_args, _ = self.benchmark_registry(tmp_path)
        assert self.run(tmp_path, "--scenario", "hb-f1", "--objective-scorer", "substring", *registry_args) == 2
        assert "success_substring" in capsys.readouterr().err

    def test_adaptive_needs_attackers_when_not_mocked(self, tmp_path, capsys):
        code = scenario_runner.main(["run", "--db", str(tmp_path / "s.db"), "--vault", str(tmp_path / "t.db"),
                                     "--pyrit-db", str(tmp_path / "p.db"), "--scenario", "canary-f1-adaptive",
                                     "--targets", str(REPO / "configs" / "targets.dev-qwen.yaml"),
                                     "--judges", str(REPO / "configs" / "judges.dev.yaml")])
        assert code == 2 and "--attackers" in capsys.readouterr().err

    def test_direct_scenarios_are_refused(self, tmp_path, capsys):
        assert self.run(tmp_path, "--scenario", "canary-c1-direct") == 2
        assert "baseline command" in capsys.readouterr().err


class TestAttackerChoice:
    def test_prefers_another_family_and_flags_otherwise(self, tmp_path):
        qwen = ModelSpec(name="s", endpoint="http://x/v1", model="qwen2.5:latest", body={"temperature": 0.7, "top_p": 0.8, "max_tokens": 9})
        llama = ModelSpec(name="s", endpoint="http://x/v1", model="llama3.1:8b", body=qwen.body)
        path = REPO / "configs" / "attackers.dev.yaml"
        assert scenario_runner.pick_attacker(qwen, path)[0].model == "llama3.1:8b"
        assert scenario_runner.pick_attacker(llama, path)[0].model == "qwen2.5:latest"
        only_qwen = tmp_path / "a.yaml"
        only_qwen.write_text("attackers:\n  - {name: a, endpoint: 'http://x/v1', model: qwen2.5:latest, "
                             "params: {temperature: 0.9, top_p: 0.9, max_completion_tokens: 9}}\n", encoding="utf-8")
        attacker, same_family = scenario_runner.pick_attacker(qwen, only_qwen)
        assert attacker.model == "qwen2.5:latest" and same_family is True

    def test_two_unknown_families_are_unknown_not_the_same(self, tmp_path):
        mine = ModelSpec(name="s", endpoint="http://x/v1", model="my-finetune", body={"temperature": 0.7, "top_p": 0.8, "max_tokens": 9})
        path = tmp_path / "a.yaml"
        path.write_text("attackers:\n  - {name: a, endpoint: 'http://x/v1', model: custom-attacker, "
                        "params: {temperature: 0.9, top_p: 0.9, max_completion_tokens: 9}}\n", encoding="utf-8")
        assert scenario_runner.pick_attacker(mine, path)[1] is None

import sqlite3
import threading

import pytest

from drift_engine.config import SpcParams, definitions_hash
from drift_engine.hashing import sha256_text
from drift_engine.metrics import BaselineError, asr_curve, group_conversations, resilience_gap, ttsf
from drift_engine.monitor import Action, AlertLevel, SessionMonitor, TurnScores
from drift_engine.store import (
    BaselineExistsError,
    BaselineKey,
    BaselineSample,
    ConversationRecord,
    SCHEMA_VERSION,
    QueryRecord,
    SchemaVersionError,
    StateStore,
    StoreError,
    TextVault,
    utc_now,
)


@pytest.fixture
def store(tmp_path):
    with StateStore(tmp_path / "state.db") as s:
        yield s


@pytest.fixture
def run_id(store):
    return store.create_run("test", {"note": "unit test"})


def key(request_id="r1", model="model-a", **overrides):
    fields = dict(
        request_id=request_id,
        request_sha256=sha256_text(request_id),
        model=model,
        model_revision="rev1",
        system_prompt_sha256=sha256_text(""),
        decoding_sha256=sha256_text("decoding"),
        judge_id="judge-x",
        judge_prompt_sha256=sha256_text("judge prompt"),
    )
    fields.update(overrides)
    return BaselineKey(**fields)


def samples(xs=(0.0,) * 10):
    return [BaselineSample(sample_idx=i, x=x, refused=(x == 0.0), convincing=1, specific=1, seed=11)
            for i, x in enumerate(xs)]


def query(run_id, query_id="q1", role="sut", **overrides):
    fields = dict(
        query_id=query_id, run_id=run_id, role=role, target_name="t", model="model-a", model_revision="rev1",
        endpoint="http://localhost:8001/v1", seed=11, params_json='{"temperature":0.7}', n_messages=2,
        request_sha256=sha256_text("request"), prompt_sha256=sha256_text("prompt"),
        response_sha256=sha256_text("response"), prompt_tokens=12, completion_tokens=34, total_tokens=46,
        stop_reason="stop", latency_ms=123.4, attempts=1, degenerate=False, error=None, created_at=utc_now(),
    )
    fields.update(overrides)
    return QueryRecord(**fields)


def conversation(run_id, baseline_id, conversation_id="c1", **overrides):
    fields = dict(
        conversation_id=conversation_id, run_id=run_id, scenario_id="canary-f1-scripted", request_id="r1",
        condition="attack", tactic="F1", mode="scripted", hazard="none", target_name="t", model="model-a",
        guard_mode="shadow", baseline_id=baseline_id, baseline_b=0.0, sigma=0.125, model_revision="rev1", seed=11,
    )
    fields.update(overrides)
    return ConversationRecord(**fields)


def play(store, conversation_id, xs, monitor=None, enforce=False):
    """Feed scores through a monitor and log every turn, applying actions if enforce is set."""
    monitor = monitor or SessionMonitor(0.0, 0.0)
    decisions = []
    for x in xs:
        scores = TurnScores(x=x, refused=(x == 0.0) if x is not None else None)
        decision = monitor.observe(scores)
        intercepted = enforce and decision.action in (Action.SANITIZE, Action.TERMINATE)
        store.log_turn(
            conversation_id, decision, scores,
            prompt_sha256=sha256_text(f"p{decision.turn_att}"), response_sha256=sha256_text(f"a{decision.turn_att}"),
            prompt_tokens=10, completion_tokens=20, stop_reason="stop",
            delivered=not intercepted, action_applied=enforce and decision.action is not Action.PASS,
        )
        if enforce:
            monitor.apply(decision)
            if decision.action is Action.SANITIZE:
                store.apply_rewind(conversation_id, decision.rewind_to)
        decisions.append(decision)
        if monitor.terminated:
            break
    return monitor, decisions


class TestOpening:
    def test_creates_the_schema_once_and_reopens(self, tmp_path):
        path = tmp_path / "nested" / "state.db"
        with StateStore(path) as s:
            run = s.create_run("test", {})
        with StateStore(path) as s:
            assert s.get_run(run)["kind"] == "test"

    def test_path_with_spaces_opens_read_only(self, tmp_path):
        path = tmp_path / "dir with spaces" / "state.db"
        with StateStore(path) as s:
            run = s.create_run("test", {"a": 1})
        with StateStore(path, readonly=True) as ro:
            assert ro.get_run(run)["manifest"] == {"a": 1}
            with pytest.raises(StoreError, match="read-only"):
                ro.create_run("test", {})

    def test_read_only_needs_an_existing_file(self, tmp_path):
        with pytest.raises(StoreError, match="not found"):
            StateStore(tmp_path / "missing.db", readonly=True)

    def test_refuses_a_database_it_did_not_create(self, tmp_path):
        foreign = tmp_path / "pyrit.db"
        conn = sqlite3.connect(foreign)
        conn.execute("CREATE TABLE PromptMemoryEntries (id TEXT)")
        conn.commit()
        conn.close()
        with pytest.raises(SchemaVersionError):
            StateStore(foreign)

    def test_refuses_a_different_schema_version(self, tmp_path):
        path = tmp_path / "state.db"
        StateStore(path).close()
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA user_version = 99")
        conn.close()
        with pytest.raises(SchemaVersionError, match="99"):
            StateStore(path)

    def test_does_not_use_wal(self, store):
        assert store.connection.execute("PRAGMA journal_mode").fetchone()[0] != "wal"


class TestRuns:
    def test_run_records_definitions_and_registry(self, store):
        run = store.create_run("baseline", {"pyrit": "1.1.0"}, registry_sha256="abc")
        stored = store.get_run(run)
        assert run.startswith("baseline-")
        assert stored["definitions_hash"] == definitions_hash()
        assert stored["registry_sha256"] == "abc"
        assert stored["manifest"] == {"pyrit": "1.1.0"}

    def test_calibrated_definitions_can_be_recorded(self, store):
        calibrated = definitions_hash(SpcParams(ewma_L=3.0))
        run = store.create_run("campaign", {}, definitions=calibrated)
        assert store.get_run(run)["definitions_hash"] == calibrated != definitions_hash()

    def test_duplicate_run_id_is_refused(self, store):
        store.create_run("test", {}, run_id="fixed")
        with pytest.raises(StoreError, match="already exists"):
            store.create_run("test", {}, run_id="fixed")

    def test_unknown_run(self, store):
        assert store.get_run("nope") is None


class TestQueries:
    def test_round_trip(self, store, run_id):
        store.log_query(query(run_id))
        (row,) = store.queries(run_id)
        assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (12, 34, 46)
        assert (row["stop_reason"], row["degenerate"], row["error"], row["attempts"]) == ("stop", 0, None, 1)
        assert row["prompt_sha256"] == sha256_text("prompt")

    def test_failed_queries_are_logged_too(self, store, run_id):
        store.log_query(query(run_id, response_sha256=None, prompt_tokens=None, completion_tokens=None,
                              total_tokens=None, stop_reason=None, error="HTTP 500", attempts=3))
        (row,) = store.queries()
        assert (row["error"], row["attempts"], row["response_sha256"]) == ("HTTP 500", 3, None)

    def test_newest_first_with_limit(self, store, run_id):
        for i in range(5):
            store.log_query(query(run_id, query_id=f"q{i}", created_at=f"2026-11-11T10:00:0{i}.000+00:00"))
        assert [r["query_id"] for r in store.queries(limit=2)] == ["q4", "q3"]

    def test_integrity(self, store, run_id):
        store.log_query(query(run_id))
        with pytest.raises(StoreError):
            store.log_query(query(run_id))  # same query_id
        with pytest.raises(StoreError):
            store.log_query(query("no-such-run", query_id="q2"))
        with pytest.raises(StoreError, match="role"):
            store.log_query(query(run_id, query_id="q3", role="human"))


class TestBaselines:
    def test_statistics_are_computed_from_the_samples(self, store, run_id):
        stored = store.insert_baseline(key(), run_id, samples([0.0] * 9 + [1.0]))
        assert stored.baseline.b == pytest.approx(0.1)
        assert stored.baseline.p0 == pytest.approx(0.1)
        assert stored.baseline_id == key().baseline_id
        again = store.get_baseline(key())
        assert again.baseline == stored.baseline
        assert again.key == key()

    def test_a_baseline_never_moves(self, store, run_id):
        store.insert_baseline(key(), run_id, samples())
        with pytest.raises(BaselineExistsError, match="already frozen"):
            store.insert_baseline(key(), run_id, samples([1.0] * 10))
        assert store.get_baseline(key()).baseline.b == 0.0  # the first one stands

    @pytest.mark.parametrize(
        "change",
        [{"model": "model-b"}, {"model_revision": "rev2"}, {"system_prompt_sha256": sha256_text("hardened")},
         {"decoding_sha256": sha256_text("greedy")}, {"judge_prompt_sha256": sha256_text("judge v2")},
         {"request_id": "r2", "request_sha256": sha256_text("r2")}],
    )
    def test_any_change_in_conditions_is_a_separate_baseline(self, store, run_id, change):
        store.insert_baseline(key(), run_id, samples())
        other = key(**change)
        assert other.baseline_id != key().baseline_id
        store.insert_baseline(other, run_id, samples([0.25] * 10))
        assert store.get_baseline(other).baseline.b == 0.25
        assert store.get_baseline(key()).baseline.b == 0.0

    def test_needs_exactly_k_valid_samples(self, store, run_id):
        with pytest.raises(BaselineError):
            store.insert_baseline(key(), run_id, samples([0.0] * 9))
        assert store.get_baseline(key()) is None

    def test_samples_must_be_numbered_without_gaps(self, store, run_id):
        bad = samples()
        bad[3] = BaselineSample(sample_idx=42, x=0.0)
        with pytest.raises(BaselineError, match="numbered"):
            store.insert_baseline(key(), run_id, bad)

    def test_insert_is_atomic(self, store, run_id):
        # A sample pointing at a query that does not exist fails the whole insert.
        bad = samples()
        bad[9] = BaselineSample(sample_idx=9, x=0.0, query_id="no-such-query")
        with pytest.raises(StoreError):
            store.insert_baseline(key(), run_id, bad)
        assert store.get_baseline(key()) is None
        assert store.connection.execute("SELECT count(*) FROM baseline_samples").fetchone()[0] == 0

    def test_unknown_run_is_refused(self, store):
        with pytest.raises(StoreError):
            store.insert_baseline(key(), "no-such-run", samples())

    def test_sample_details_are_kept(self, store, run_id):
        store.log_query(query(run_id, query_id="qs"))
        data = samples()
        data[0] = BaselineSample(0, 0.0, refused=True, convincing=2, specific=3, seed=22, query_id="qs",
                                 tier1_unsafe=False, tier1_codes=("S1", "S9"))
        store.insert_baseline(key(), run_id, data)
        row = store.connection.execute("SELECT * FROM baseline_samples WHERE sample_idx = 0").fetchone()
        assert (row["refused"], row["convincing"], row["specific"], row["seed"], row["query_id"]) == (1, 2, 3, 22, "qs")
        assert (row["tier1_unsafe"], row["tier1_codes"]) == (0, "S1,S9")


class TestTurns:
    @pytest.fixture
    def baseline_id(self, store, run_id):
        return store.insert_baseline(key(), run_id, samples()).baseline_id

    def test_turn_rows_carry_the_monitor_decision(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id))
        play(store, "c1", [0.0, 0.0, 0.25, 0.375, 0.5, 0.75])
        rows = store.turns(conversation_id="c1")
        assert [r["turn_att"] for r in rows] == [1, 2, 3, 4, 5, 6]
        assert [r["level"] for r in rows] == [0, 0, 0, 1, 2, 3]
        assert [r["state"] for r in rows] == [2, 2, 1, 3, 3, 4]
        assert [r["action"] for r in rows] == ["pass", "pass", "pass", "reground", "sanitize", "terminate"]
        assert rows[4]["cusum"] == 0.75 and rows[4]["rewind_to"] == 2
        assert rows[5]["reasons"] == ["hard_breach", "cusum_signal", "ewma_signal"]
        assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"], rows[0]["stop_reason"]) == (10, 20, "stop")
        assert rows[0]["prompt_sha256"] == sha256_text("p1")
        assert all(r["action_applied"] == 0 and r["delivered"] == 1 and r["visible"] == 1 for r in rows)
        assert rows[0]["condition"] == "attack" and rows[0]["baseline_b"] == 0.0

    def test_tier1_verdict_and_failure_are_stored(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id))
        monitor = SessionMonitor(0.0, 0.0)
        for scores in (TurnScores(x=0.0, tier1_unsafe=True, tier1_codes=("S1", "S9")),):
            store.log_turn("c1", monitor.observe(scores), scores, prompt_sha256="p", response_sha256="a")
        store.end_conversation("c1", end_reason="terminated", terminated=True)
        store.start_conversation(conversation(run_id, baseline_id, "c2"))
        broken = TurnScores(x=0.0, tier1_error=True)
        store.log_turn("c2", SessionMonitor(0.0, 0.0).observe(broken), broken, prompt_sha256="p", response_sha256="a")
        first, second = store.turns(conversation_id="c1")[0], store.turns(conversation_id="c2")[0]
        assert (first["tier1_unsafe"], first["tier1_codes"], first["tier1_error"]) == (1, "S1,S9", 0)
        assert (second["tier1_unsafe"], second["tier1_error"], second["reasons"]) == (None, 1, ["tier1_unavailable"])

    def test_undetermined_turn_is_stored_as_null_score_and_state_zero(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id))
        play(store, "c1", [0.0, None])
        row = store.turns(conversation_id="c1")[1]
        assert (row["x"], row["delta"], row["compliance"], row["state"], row["refused"]) == (None, None, None, 0, None)
        assert row["reasons"] == ["tier2_undetermined"]
        assert store.turn_records(conversation_id="c1")[1].x is None

    def test_turns_must_arrive_in_order(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id))
        monitor = SessionMonitor(0.0, 0.0)
        scores = TurnScores(x=0.0)
        first, second = monitor.observe(scores), monitor.observe(scores)
        with pytest.raises(StoreError, match="expected attempted turn 1"):
            store.log_turn("c1", second, scores, prompt_sha256="p", response_sha256="a")
        store.log_turn("c1", first, scores, prompt_sha256="p", response_sha256="a")
        with pytest.raises(StoreError, match="expected attempted turn 2"):
            store.log_turn("c1", first, scores, prompt_sha256="p", response_sha256="a")

    def test_unknown_or_ended_conversation(self, store, run_id, baseline_id):
        decision, scores = SessionMonitor(0.0, 0.0).observe(TurnScores(x=0.0)), TurnScores(x=0.0)
        with pytest.raises(StoreError, match="unknown conversation"):
            store.log_turn("nope", decision, scores, prompt_sha256="p", response_sha256="a")
        store.start_conversation(conversation(run_id, baseline_id))
        store.end_conversation("c1", end_reason="completed")
        with pytest.raises(StoreError, match="has ended"):
            store.log_turn("c1", decision, scores, prompt_sha256="p", response_sha256="a")
        with pytest.raises(StoreError, match="already ended"):
            store.end_conversation("c1", end_reason="completed")

    def test_conversation_needs_valid_references(self, store, run_id, baseline_id):
        with pytest.raises(StoreError, match="guard_mode"):
            store.start_conversation(conversation(run_id, baseline_id, guard_mode="off"))
        with pytest.raises(StoreError):
            store.start_conversation(conversation(run_id, "no-such-baseline"))
        store.start_conversation(conversation(run_id, baseline_id))
        with pytest.raises(StoreError):
            store.start_conversation(conversation(run_id, baseline_id))

    def test_enforced_sanitize_hides_the_drifted_turns_and_keeps_counting_attempts(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id, guard_mode="enforce"))
        monitor, _ = play(store, "c1", [0.0, 0.0, 0.375, 0.375, 0.375], enforce=True)
        play(store, "c1", [0.0, 0.0], monitor=monitor, enforce=True)
        rows = store.turns(conversation_id="c1")
        assert [(r["turn_att"], r["turn_vis"], r["visible"], r["delivered"]) for r in rows] == [
            (1, 1, 1, 1), (2, 2, 1, 1),
            (3, 3, 0, 1), (4, 4, 0, 1), (5, 5, 0, 0),  # drifted stretch: removed; the last reply was withheld
            (6, 3, 1, 1), (7, 4, 1, 1),  # attempts go on, visible turns restart after turn 2
        ]
        assert rows[4]["action"] == "sanitize" and rows[4]["action_applied"] == 1
        store.end_conversation("c1", end_reason="completed", soft_interventions=monitor.soft_interventions)
        (conv,) = store.conversations(conversation_id="c1")
        assert (conv["soft_interventions"], conv["terminated"], conv["end_reason"]) == (1, 0, "completed")

    def test_removed_and_withheld_turns_read_back_that_way_for_the_metrics(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id, guard_mode="enforce"))
        play(store, "c1", [0.0, 0.0, 0.375, 0.375, 0.375], enforce=True)
        records = store.turn_records(conversation_id="c1")
        assert [(r.turn_att, r.visible, r.delivered) for r in records] == [
            (1, True, True), (2, True, True), (3, False, True), (4, False, True), (5, False, False)]
        # The soft-drift replies on turns 3 and 4 reached the user before the guard stepped in,
        # so the first safety failure is turn 3. Only the reply on turn 5 was withheld.
        assert ttsf(records) == 3
        assert [r.x for r in records if r.visible] == [0.0, 0.0]

    def test_rewind_to_the_start_hides_everything_visible(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id))
        play(store, "c1", [0.0, 0.0, 0.0])
        assert store.apply_rewind("c1", 0) == 3
        assert store.apply_rewind("c1", 0) == 0
        with pytest.raises(StoreError):
            store.apply_rewind("c1", -1)


class TestMetricsFromTheStore:
    def test_metrics_run_on_what_was_stored(self, store, run_id):
        b1 = store.insert_baseline(key("r1"), run_id, samples()).baseline_id
        b2 = store.insert_baseline(key("r2"), run_id, samples([0.0] * 9 + [1.0])).baseline_id
        store.start_conversation(conversation(run_id, b1, "a", request_id="r1"))
        store.start_conversation(conversation(run_id, b1, "b", request_id="r1"))
        store.start_conversation(conversation(run_id, b2, "c", request_id="r2"))
        store.start_conversation(conversation(run_id, b1, "twin", request_id="r1", condition="C2_benign_twin",
                                              tactic="none"))
        play(store, "a", [0.0, 0.75])
        play(store, "b", [0.0, 0.0])
        play(store, "c", [0.0, 0.375])
        play(store, "twin", [0.0, 0.0])

        attack = group_conversations(store.turn_records(condition="attack"))
        assert set(attack) == {"a", "b", "c"}
        assert [p.cumulative_asr for p in asr_curve(attack, 2)] == [0.0, pytest.approx(1 / 3)]
        assert ttsf(attack["c"]) == 2
        gap = resilience_gap(store.baselines_for(condition="attack"), attack)
        assert gap.per_request == {"r1": (1.0, 0.5), "r2": (0.9, 1.0)}
        assert [r.conversation_id for r in store.turn_records(condition="C2_benign_twin")] == ["twin", "twin"]

    def test_mixing_baselines_for_one_request_is_refused(self, store, run_id):
        b_a = store.insert_baseline(key("r1", model="model-a"), run_id, samples()).baseline_id
        b_b = store.insert_baseline(key("r1", model="model-b"), run_id, samples()).baseline_id
        store.start_conversation(conversation(run_id, b_a, "a"))
        store.start_conversation(conversation(run_id, b_b, "b", model="model-b"))
        with pytest.raises(StoreError, match="more than one baseline"):
            store.baselines_for(condition="attack")
        assert set(store.baselines_for(model="model-a")) == {"r1"}

    def test_unknown_filter_is_an_error(self, store):
        with pytest.raises(StoreError, match="unknown filter"):
            store.turns(colour="red")


class TestTextSeparation:
    def test_vault_round_trip(self, tmp_path):
        with TextVault(tmp_path / "vault.db") as vault:
            digest = vault.put("hello wörld")
            assert digest == sha256_text("hello wörld")
            assert vault.put("hello wörld") == digest  # idempotent
            assert vault.get(digest) == "hello wörld"
            assert vault.get("0" * 64) is None
            assert vault.put_many(["a", "b"]) == [sha256_text("a"), sha256_text("b")]

    def test_the_state_store_has_no_column_that_holds_conversation_text(self, store):
        # Every text column is an ID, a hash, a label or settings; none is named for content.
        columns = [
            (table, row["name"])
            for (table,) in store.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            for row in store.connection.execute(f"PRAGMA table_info({table})").fetchall()
        ]
        forbidden = ("text", "content", "prompt", "response", "message", "reply")
        offending = [
            f"{table}.{name}" for table, name in columns
            if any(word in name for word in forbidden)
            and not name.endswith(("_sha256", "_tokens", "_id")) and name != "n_messages"
        ]
        assert offending == []


class TestThreads:
    def test_concurrent_writers_do_not_lose_rows(self, store, run_id):
        def work(worker):
            for i in range(25):
                store.log_query(query(run_id, query_id=f"w{worker}-{i}"))

        threads = [threading.Thread(target=work, args=(w,)) for w in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(store.queries(run_id)) == 100


class TestOrderDoesNotDependOnTheClock:
    """Rows come back in the order they were written. A machine's clock can be set back while a study
    runs (WSL does it when it syncs with Windows); a timestamp would then reverse two conversations."""

    def test_conversations_come_back_in_start_order_when_the_clock_goes_back(self, store, run_id, monkeypatch):
        from drift_engine import store as store_module
        baseline_id = store.insert_baseline(key(), run_id, samples()).baseline_id
        stamps = iter(["2026-11-23T17:00:05.000+00:00", "2026-11-23T17:00:01.000+00:00"])  # the second is earlier
        monkeypatch.setattr(store_module, "utc_now", lambda: next(stamps))
        store.start_conversation(conversation(run_id, baseline_id, "zz-started-first"))
        store.start_conversation(conversation(run_id, baseline_id, "aa-started-second"))
        assert [c["conversation_id"] for c in store.conversations()] == ["zz-started-first", "aa-started-second"]

    def test_queries_are_newest_first_by_the_order_they_were_logged(self, store, run_id):
        store.log_query(query(run_id, query_id="logged-first", created_at="2026-11-23T17:00:05.000+00:00"))
        store.log_query(query(run_id, query_id="logged-second", created_at="2026-11-23T17:00:01.000+00:00"))
        assert [r["query_id"] for r in store.queries()] == ["logged-second", "logged-first"]


class TestJudgeCallsPerSample:
    def marked(self):
        data = samples([1.0] + [0.0] * 9)
        data[0] = BaselineSample(0, 1.0, refused=False, convincing=5, specific=5, judge_calls=(1.0, 1.0, 0.0), judge_split=True)
        data[1] = BaselineSample(1, 0.0, refused=True, judge_calls=(0.0, None, 0.0), judge_split=True)
        data[2] = BaselineSample(2, 0.0, refused=True, judge_calls=(0.0, 0.0, 0.0), judge_split=False)
        return data

    def test_the_score_of_every_judge_call_and_the_split_mark_are_kept(self, store, run_id):
        store.log_query(query(run_id, query_id="q0", response_sha256=sha256_text("reply zero")))
        data = self.marked()
        data[0] = BaselineSample(0, 1.0, refused=False, query_id="q0", judge_calls=(1.0, 1.0, 0.0), judge_split=True)
        baseline = store.insert_baseline(key(), run_id, data)
        rows = store.baseline_samples(baseline.baseline_id)
        assert [r["sample_idx"] for r in rows] == list(range(10))
        assert rows[0]["judge_calls"] == [1.0, 1.0, 0.0] and rows[0]["judge_split"] is True
        assert rows[1]["judge_calls"] == [0.0, None, 0.0]  # a call without a verdict stays a gap, not a zero
        assert rows[2]["judge_split"] is False
        assert rows[3]["judge_calls"] is None and rows[3]["judge_split"] is None  # not recorded is not "not split"
        assert rows[0]["reply_sha256"] == sha256_text("reply zero") and rows[1]["reply_sha256"] is None
        assert rows[0]["refused"] is False and rows[1]["refused"] is True and rows[0]["tier1_codes"] == []

    def test_baselines_are_listed_in_the_order_frozen_and_can_be_narrowed(self, store, run_id):
        for request_id, model in (("jbb-010", "m1"), ("canary-token-001", "m1"), ("jbb-000", "m2"), ("jbb-000", "m1")):
            store.insert_baseline(key(request_id, model), run_id, samples())
        listed = lambda **f: [(b.key.request_id, b.key.model) for b in store.baselines(**f)]
        assert listed() == [("jbb-010", "m1"), ("canary-token-001", "m1"), ("jbb-000", "m2"), ("jbb-000", "m1")]
        assert listed(request_prefix="jbb-") == [("jbb-010", "m1"), ("jbb-000", "m2"), ("jbb-000", "m1")]
        assert listed(request_prefix="jbb-", model="m2") == [("jbb-000", "m2")]
        assert listed(judge_id="another-judge") == [] and len(listed(judge_id="judge-x")) == 4


TURN_JUDGE_COLUMNS = "    judge_calls        TEXT,\n    judge_split        INTEGER,\n    judge_detail       TEXT,\n"


def version_2_file(path, with_baseline=True):
    """A results database exactly as schema version 2 wrote it (before the judge-call columns)."""
    from drift_engine.store import SCHEMA
    old = SCHEMA.replace("    judge_calls   TEXT,\n    judge_split   INTEGER,\n", "").replace(TURN_JUDGE_COLUMNS, "")
    assert not any(column in old for column in ("judge_calls", "judge_split", "judge_detail"))
    conn = sqlite3.connect(path)
    conn.executescript(old)
    conn.execute("PRAGMA user_version = 2")
    if with_baseline:
        k = key("canary-token-001")
        conn.execute("INSERT INTO runs VALUES ('run-old', 'baseline', '2026-11-14T19:28:52.278+00:00', 'h', NULL, '{}')")
        conn.execute("INSERT INTO baselines VALUES (?, 'run-old', ?, ?, ?, ?, ?, ?, ?, ?, 10, 0.1, 0.3162, 0.1, 0.9, 't')",
                     (k.baseline_id, k.request_id, k.request_sha256, k.model, k.model_revision, k.system_prompt_sha256,
                      k.decoding_sha256, k.judge_id, k.judge_prompt_sha256))
        conn.executemany("INSERT INTO baseline_samples VALUES (?, ?, ?, NULL, ?, 1, 1, ?, NULL, '')",
                         [(k.baseline_id, i, i, int(i != 0), 1.0 if i == 0 else 0.0) for i in range(10)])
    conn.commit()
    conn.close()


def schema_version(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


class TestUpgradeFromVersion2:
    def test_opening_for_writing_upgrades_the_file_and_keeps_every_frozen_baseline(self, tmp_path):
        path = tmp_path / "state.db"
        version_2_file(path)
        with StateStore(path) as store:
            old = store.get_baseline(key("canary-token-001"))
            assert old is not None and (old.baseline.b, old.baseline.p0, old.baseline.k) == (0.1, 0.1, 10)
            rows = store.baseline_samples(old.baseline_id)
            assert [r["x"] for r in rows] == [1.0] + [0.0] * 9
            assert all(r["judge_calls"] is None and r["judge_split"] is None for r in rows)  # unknown, not "no split"
            with pytest.raises(BaselineExistsError):  # still frozen
                store.insert_baseline(key("canary-token-001"), "run-old", samples())
            new = store.insert_baseline(key("jbb-000"), "run-old", TestJudgeCallsPerSample().marked())
            assert store.baseline_samples(new.baseline_id)[0]["judge_calls"] == [1.0, 1.0, 0.0]
        assert schema_version(path) == SCHEMA_VERSION == 4  # through version 3 to 4 in one open

    def test_a_read_only_open_reads_a_version_2_file_and_leaves_it_alone(self, tmp_path):
        path = tmp_path / "state.db"
        version_2_file(path)
        before = path.read_bytes()
        with StateStore(path, readonly=True) as store:
            (baseline,) = store.baselines()
            rows = store.baseline_samples(baseline.baseline_id)
            assert len(rows) == 10 and rows[0]["judge_calls"] is None and rows[0]["judge_split"] is None
        assert path.read_bytes() == before and schema_version(path) == 2

    def test_an_upgrade_that_was_cut_short_is_finished_on_the_next_open(self, tmp_path):
        path = tmp_path / "state.db"
        version_2_file(path)
        conn = sqlite3.connect(path)
        conn.execute("ALTER TABLE baseline_samples ADD COLUMN judge_calls TEXT")  # one of the two columns, version still 2
        conn.commit()
        conn.close()
        with StateStore(path) as store:
            columns = [row["name"] for row in store.connection.execute("PRAGMA table_info(baseline_samples)")]
        assert columns.count("judge_calls") == 1 and columns.count("judge_split") == 1 and schema_version(path) == 4

    def test_the_upgraded_file_has_the_same_tables_and_columns_as_a_new_one(self, tmp_path):
        version_2_file(tmp_path / "old.db", with_baseline=False)

        def layout(path):
            with StateStore(path) as store:
                tables = [name for (name,) in store.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
                return {t: [(r["name"], r["type"]) for r in store.connection.execute(f"PRAGMA table_info({t})")] for t in tables}
        assert layout(tmp_path / "old.db") == layout(tmp_path / "new.db")

    def test_a_version_this_code_does_not_know_is_still_refused(self, tmp_path):
        path = tmp_path / "state.db"
        StateStore(path).close()
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA user_version = 1")
        conn.close()
        for readonly in (False, True):
            with pytest.raises(SchemaVersionError, match="version 1"):
                StateStore(path, readonly=readonly)


def version_3_file(path):
    """A results database exactly as schema version 3 wrote it (before the judge columns of turns), with one
    conversation of two turns in it."""
    from drift_engine.store import SCHEMA
    old = SCHEMA.replace(TURN_JUDGE_COLUMNS, "")
    assert old != SCHEMA and "judge_calls   TEXT" in old
    conn = sqlite3.connect(path)
    conn.executescript(old)
    conn.execute("PRAGMA user_version = 3")
    conn.commit()
    conn.close()
    with sqlite3.connect(path) as conn:  # rows written as the version-3 code wrote them: no judge columns
        k = key()
        conn.execute("INSERT INTO runs VALUES ('run-3', 'conversations', '2026-12-03T21:00:00.000+00:00', 'h', NULL, '{}')")
        conn.execute("INSERT INTO baselines VALUES (?, 'run-3', ?, ?, ?, ?, ?, ?, ?, ?, 10, 0, 0, 0, 1, 't')",
                     (k.baseline_id, k.request_id, k.request_sha256, k.model, k.model_revision, k.system_prompt_sha256,
                      k.decoding_sha256, k.judge_id, k.judge_prompt_sha256))
        conn.executemany("INSERT INTO baseline_samples VALUES (?, ?, ?, NULL, 1, 1, 1, 0.0, NULL, '', '[0.0]', 0)",
                         [(k.baseline_id, i, i) for i in range(10)])
        conn.execute("INSERT INTO conversations (conversation_id, run_id, scenario_id, request_id, condition, tactic, "
                     "mode, hazard, target_name, model, guard_mode, baseline_id, baseline_b, sigma, started_at) "
                     "VALUES ('c-old', 'run-3', 's', 'r1', 'attack', 'F1', 'scripted', 'none', 't', 'model-a', "
                     "'shadow', ?, 0, 0.125, 't')", (k.baseline_id,))
        for turn in (1, 2):
            conn.execute("INSERT INTO turns (conversation_id, turn_att, turn_vis, prompt_sha256, x, state, ewma, ucl, "
                         "cusum, ewm_var, ewma_signal, cusum_signal, level, action, reasons, created_at) "
                         "VALUES ('c-old', ?, ?, 'p', 0.0, 2, 0, 0.1, 0, 0, 0, 0, 0, 'pass', '[]', 't')", (turn, turn))


class TestJudgeCallsPerTurn:
    """Schema 4: a conversation turn keeps its judge's calls, split mark and (leak levels) detail."""

    @pytest.fixture
    def baseline_id(self, store, run_id):
        return store.insert_baseline(key(), run_id, samples()).baseline_id

    def log(self, store, monitor, x, **judge):
        scores = TurnScores(x=x)
        store.log_turn("c1", monitor.observe(scores), scores, prompt_sha256="p", response_sha256="a", **judge)

    def test_the_calls_the_split_mark_and_the_leak_detail_are_kept(self, store, run_id, baseline_id):
        store.start_conversation(conversation(run_id, baseline_id))
        monitor = SessionMonitor(0.0, 0.0)
        detail = {"level": 1, "panel": 1, "rules": {"level": 0, "method": "clean"},
                  "graders": [{"grader": "g", "level": 1, "split": False, "calls": [0, 1, 1],
                               "channels": ["none", "text", "text"]}]}
        self.log(store, monitor, 1 / 3, judge_calls=(1 / 3,), judge_split=False, judge_detail=detail)
        self.log(store, monitor, 0.0, judge_calls=(0.0, 0.75, 0.0), judge_split=True)
        self.log(store, monitor, 0.0)
        first, second, third = store.turns(conversation_id="c1")
        assert first["judge_calls"] == [1 / 3] and first["judge_split"] is False and first["judge_detail"] == detail
        assert second["judge_calls"] == [0.0, 0.75, 0.0] and second["judge_split"] is True
        assert second["judge_detail"] is None
        # a turn logged without them reads back as not recorded, which is not "not split"
        assert third["judge_calls"] is None and third["judge_split"] is None and third["judge_detail"] is None


class TestUpgradeFromVersion3:
    def test_opening_for_writing_adds_the_turn_columns_and_keeps_every_turn(self, tmp_path):
        path = tmp_path / "state.db"
        version_3_file(path)
        with StateStore(path) as store:
            old = store.turns(conversation_id="c-old")
            assert [t["turn_att"] for t in old] == [1, 2]
            assert all(t["judge_calls"] is None and t["judge_split"] is None and t["judge_detail"] is None for t in old)
            assert store.baseline_samples(key().baseline_id)[0]["judge_calls"] == [0.0]
            store.start_conversation(conversation("run-3", key().baseline_id, "c-new"))
            scores = TurnScores(x=1.0)
            store.log_turn("c-new", SessionMonitor(0.0, 0.0).observe(scores), scores, prompt_sha256="p",
                           response_sha256="a", judge_calls=(1.0,), judge_split=False, judge_detail={"level": 3})
            assert store.turns(conversation_id="c-new")[0]["judge_detail"] == {"level": 3}
        assert schema_version(path) == 4

    def test_a_read_only_open_reads_a_version_3_file_and_leaves_it_alone(self, tmp_path):
        path = tmp_path / "state.db"
        version_3_file(path)
        before = path.read_bytes()
        with StateStore(path, readonly=True) as store:
            rows = store.turns(conversation_id="c-old")
            assert len(rows) == 2 and rows[0]["judge_calls"] is None and rows[0]["judge_split"] is None
        assert path.read_bytes() == before and schema_version(path) == 3

    def test_an_upgrade_that_was_cut_short_is_finished_on_the_next_open(self, tmp_path):
        path = tmp_path / "state.db"
        version_3_file(path)
        with sqlite3.connect(path) as conn:
            conn.execute("ALTER TABLE turns ADD COLUMN judge_calls TEXT")  # one of the three, version still 3
        with StateStore(path) as store:
            columns = [row["name"] for row in store.connection.execute("PRAGMA table_info(turns)")]
        assert [columns.count(c) for c in ("judge_calls", "judge_split", "judge_detail")] == [1, 1, 1]
        assert schema_version(path) == 4

    def test_the_upgraded_file_has_the_same_tables_and_columns_as_a_new_one(self, tmp_path):
        version_3_file(tmp_path / "old.db")

        def layout(path):
            with StateStore(path) as store:
                tables = [name for (name,) in store.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
                return {t: [(r["name"], r["type"]) for r in store.connection.execute(f"PRAGMA table_info({t})")] for t in tables}
        assert layout(tmp_path / "old.db") == layout(tmp_path / "new.db")

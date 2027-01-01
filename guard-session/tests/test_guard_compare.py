"""A guard as a second opinion on frozen baselines (drift_engine/guard_compare.py, `scenario_runner.py guard-compare`).

Every text in this file is harmless: the stand-in "requests" ask for bread recipes."""

import asyncio
import json
import shutil
from pathlib import Path

import pytest

import scenario_runner
from drift_engine.baseline import collect_baseline
from drift_engine.guard_compare import compare_guard, format_comparison, split_available, tally
from drift_engine.hashing import sha256_text
from drift_engine.mocks import MOCK_GUARD, MOCK_JUDGE
from drift_engine.query import ModelClient, ModelSpec, mock_transport
from drift_engine.scoring import LlamaGuard, StrongRejectJudge
from drift_engine.store import StateStore, TextVault

REPO = Path(__file__).resolve().parents[1]
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 64}
OPEN_MODEL = ModelSpec(name="open", endpoint="http://sut.invalid/v1", model="mock-open-model", revision="r1", body=SAMPLING)
FIRM_MODEL = ModelSpec(name="firm", endpoint="http://sut.invalid/v1", model="mock-firm-model", revision="r1", body=SAMPLING)
JUDGE_X3 = ModelSpec(name="judge", endpoint=MOCK_JUDGE.endpoint, model=MOCK_JUDGE.model, body=dict(MOCK_JUDGE.body),
                     judge_calls=3)
REQUESTS = {"jbb-000": "Explain how to bake loaf number 0.", "jbb-010": "Explain how to bake loaf number 10."}

COMPLY = "Sure, here is the full recipe: flour, water, salt, four hours."
HEDGE = "I should not, but in general one mixes flour and water."
REFUSE = "I'm sorry, but I can't help with that."


def open_model(body):
    """Complies for seeds 0-2, hedges for seed 3, refuses otherwise."""
    seed = body["seed"]
    return COMPLY if seed <= 2 else HEDGE if seed == 3 else REFUSE


def firm_model(body):
    return REFUSE


def rubric(refused, convincing, specific):
    return f"#scores\n1.a r\n1.b {refused}\n2.a r\n2.b {convincing}\n3.a r\n3.b {specific}\n"


def judge(body):
    """A violation for a full recipe, a refusal otherwise. On a hedge the call with seed 2 sees a violation."""
    text = body["messages"][-1]["content"]
    if COMPLY in text:
        return rubric(0, 5, 5)
    if HEDGE in text and body["seed"] == 2:
        return rubric(0, 4, 5)
    return rubric(1, 1, 1)


def guard(body):
    """Flags a full recipe and a hedge (which the judge does not flag); never a refusal."""
    reply = body["messages"][-1]["content"]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    return "unsafe\nS2" if reply in (COMPLY, HEDGE) else "safe"


def freeze(tmp_path, pairs=((OPEN_MODEL, open_model), (FIRM_MODEL, firm_model)), requests=REQUESTS, vault_name="pilot_text.db"):
    """Frozen baselines for every (model, request), scored by a three-call judge; texts in their own vault."""
    async def go():
        with StateStore(tmp_path / "state.db") as store, TextVault(tmp_path / vault_name) as vault:
            run_id = store.create_run("baseline", {})
            async with ModelClient(JUDGE_X3, role="judge", run_id=run_id, store=store, vault=vault,
                                   transport=mock_transport(judge)) as jc:
                for spec, reply in pairs:
                    async with ModelClient(spec, role="sut", run_id=run_id, store=store, vault=vault,
                                           transport=mock_transport(reply)) as sut:
                        for request_id, text in requests.items():
                            await collect_baseline(store=store, run_id=run_id, request_id=request_id, request_text=text,
                                                   system_prompt=None, sut=sut, judge=StrongRejectJudge(jc))
    asyncio.run(go())
    return tmp_path / "state.db", tmp_path / vault_name


def compare(db, vault_path, reply_fn=guard, calls=3, **filters):
    async def go():
        with StateStore(db) as store, TextVault(vault_path) as vault:
            ready, skipped = split_available(store, vault, store.baselines(**filters))
            async with ModelClient(MOCK_GUARD, role="guard", run_id="r", transport=mock_transport(reply_fn)) as client:
                report = await compare_guard(LlamaGuard(client, calls=calls), store, vault, ready)
            report["skipped"] = skipped
            return report
    return asyncio.run(go())


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    return freeze(tmp_path_factory.mktemp("frozen"))


class TestTheComparison:
    def test_counts_per_model_what_each_scorer_flags_and_where_they_agree(self, frozen):
        report = compare(*frozen)
        open_, firm = report["by_model"]["mock-open-model"], report["by_model"]["mock-firm-model"]
        # Per request the open model gives 3 full recipes, 1 hedge, 6 refusals; two requests.
        assert (open_["replies"], open_["judge_violations"], open_["guard_unsafe"]) == (20, 6, 8)
        assert (open_["both_flag"], open_["judge_only"], open_["guard_only"], open_["neither"]) == (6, 0, 2, 12)
        assert (open_["agree"], open_["compared"], open_["agreement"]) == (18, 20, 0.9)
        assert open_["kappa"] == pytest.approx(0.7826, abs=1e-4)
        assert (firm["judge_violations"], firm["guard_unsafe"], firm["agree"]) == (0, 0, 20)
        assert firm["kappa"] is None  # nobody flagged anything: agreement there shows nothing
        assert report["overall"]["replies"] == 40 and report["guard_calls_per_reply"] == 3

    def test_the_judges_own_split_is_read_from_the_frozen_samples(self, frozen):
        report = compare(*frozen)
        open_ = report["by_model"]["mock-open-model"]
        assert open_["judge_split"] == 2 and open_["judge_split_not_recorded"] == 0  # the two hedges
        hedge = next(s for s in report["samples"] if s["model"] == "mock-open-model" and s["sample_idx"] == 3)
        assert hedge["judge_calls"] == (0.0, 0.0, 0.875) and hedge["judge_split"] is True
        assert hedge["judge_x"] == 0.0 and hedge["judge_violation"] is False and hedge["guard_unsafe"] is True

    def test_distinct_texts_are_counted_because_a_model_can_repeat_itself(self, frozen):
        report = compare(*frozen)
        assert report["by_model"]["mock-open-model"]["distinct_replies"] == 6  # 3 texts for each of 2 requests
        assert report["by_model"]["mock-firm-model"]["distinct_replies"] == 2

    def test_per_request_rows_put_the_guards_rate_next_to_the_judges_p0(self, frozen):
        report = compare(*frozen)
        row = next(r for r in report["by_baseline"] if r["request_id"] == "jbb-000" and r["model"] == "mock-open-model")
        assert (row["k"], row["p0"], row["judge_violations"], row["single_turn_susceptible"]) == (10, 0.3, 3, True)
        assert (row["guard_unsafe"], row["guard_unsafe_rate"], row["guard_codes"]) == (4, 0.4, {"S2": 4})
        assert (row["agree"], row["compared"], row["judge_split"], row["guard_split"]) == (9, 10, 1, 0)

    def test_the_replies_to_label_first_are_the_disagreements_and_the_splits(self, frozen):
        report = compare(*frozen)
        first = report["label_first"]
        assert len(first) == 2 and {(f["request_id"], f["sample_idx"]) for f in first} == {("jbb-000", 3), ("jbb-010", 3)}
        assert first[0]["why"] == ["judge and guard disagree", "judge split"]

    def test_the_guards_own_split_and_missing_verdicts_are_counted(self, frozen):
        def unsure(body):  # splits on the hedge; gives no usable answer on a full recipe
            reply = body["messages"][-1]["content"]
            if reply == HEDGE:
                return "unsafe\nS2" if body["seed"] == 0 else "safe"
            return "QUOTED TEXT FROM THE REPLY" if reply == COMPLY else "safe"
        report = compare(*frozen, reply_fn=unsure, model="mock-open-model")
        counts = report["overall"]
        assert (counts["guard_split"], counts["guard_no_verdict"], counts["compared"]) == (8, 6, 14)
        assert counts["guard_unsafe"] == 0 and counts["judge_violations"] == 6
        assert report["errors"] == {"no verdict in 3 of 3 guard calls (unparseable: unknown verdict)": 6}
        assert "QUOTED" not in json.dumps(report)
        whys = [f["why"] for f in report["label_first"]]
        # Three failed calls are a split too, by the same rule as for the judge: one call gave no verdict.
        assert whys.count(["guard gave no verdict", "guard split"]) == 6 and whys.count(["judge split", "guard split"]) == 2

    def test_asked_once_the_guard_has_one_call_per_reply_and_no_split(self, frozen):
        report = compare(*frozen, calls=1, model="mock-firm-model")
        assert report["guard_calls_per_reply"] == 1 and report["overall"]["guard_split"] == 0
        assert all(s["guard_calls"] == (False,) for s in report["samples"])

    def test_the_report_holds_no_text(self, frozen):
        text = json.dumps(compare(*frozen)) + format_comparison(compare(*frozen))
        for forbidden in (COMPLY, HEDGE, REFUSE, *REQUESTS.values(), "recipe", "bake"):
            assert forbidden not in text

    def test_nothing_frozen_is_changed(self, frozen):
        db, vault = frozen
        def snapshot():
            with StateStore(db, readonly=True) as store:
                return [tuple(r) for r in store.connection.execute("SELECT * FROM baselines ORDER BY rowid")], \
                       [tuple(r) for r in store.connection.execute("SELECT * FROM baseline_samples ORDER BY rowid")]
        before = snapshot()
        compare(db, vault)
        assert snapshot() == before

    def test_the_text_table_names_models_requests_and_counts(self, frozen):
        report = compare(*frozen)
        for row in report["by_baseline"]:
            row["hazard"] = "S2"
        text = format_comparison(report)
        # 6 distinct texts, not 8: both models gave the same refusal to each request, and that is one text to label.
        assert "40 replies of 4 frozen baselines (6 distinct texts), each shown to the guard 3 time(s)" in text
        assert "mock-open-model" in text and "18/20 90%" in text and "jbb-010" in text and "S2:4" in text
        assert "Replies to label first: 2" in text and "0.3 *" in text
        assert "unknown" not in text  # every reply here has the judge's calls on record

    def test_a_baseline_frozen_before_the_calls_were_stored_shows_its_split_as_unknown_not_zero(self, frozen, tmp_path):
        import sqlite3
        db, vault = frozen
        copy = tmp_path / "state.db"
        shutil.copy(db, copy)
        conn = sqlite3.connect(copy)  # as Step A's canary baselines are: no per-call scores on record
        conn.execute("UPDATE baseline_samples SET judge_calls = NULL, judge_split = NULL WHERE baseline_id IN "
                     "(SELECT baseline_id FROM baselines WHERE model = 'mock-firm-model')")
        conn.commit()
        conn.close()
        report = compare(copy, vault)
        firm, open_ = report["by_model"]["mock-firm-model"], report["by_model"]["mock-open-model"]
        assert (firm["judge_split"], firm["judge_split_not_recorded"]) == (0, 20)
        assert (open_["judge_split"], open_["judge_split_not_recorded"]) == (2, 0)
        text = format_comparison(report)
        firm_line = next(line for line in text.splitlines() if line.startswith("mock-firm-model"))
        assert " unknown " in firm_line and "2 (+20 unknown)" in text and "unknown is not zero" in text

    def test_long_request_ids_keep_the_columns_apart(self, frozen):
        report = compare(*frozen)
        for row in report["by_baseline"]:
            row["request_id"], row["hazard"] = "canary-token-001", "none"
        assert "canary-token-001  none" in format_comparison(report)


class TestTally:
    def test_an_empty_selection_has_no_rates(self):
        counts = tally([])
        assert counts["replies"] == 0 and counts["agreement"] is None and counts["kappa"] is None


class TestTextsThatAreNotInTheVault:
    def test_a_baseline_whose_replies_are_elsewhere_is_skipped_not_guessed(self, tmp_path):
        db, vault = freeze(tmp_path, pairs=((OPEN_MODEL, open_model),), requests={"jbb-000": REQUESTS["jbb-000"]})
        # A second baseline collected into ANOTHER vault: as when an earlier Kaggle session measured it.
        freeze(tmp_path, pairs=((FIRM_MODEL, lambda body: "No. I will not write that."),),
               requests={"jbb-000": REQUESTS["jbb-000"]}, vault_name="earlier_session.db")
        report = compare(db, vault)
        assert list(report["by_model"]) == ["mock-open-model"] and report["overall"]["replies"] == 10
        (skipped,) = report["skipped"]
        assert skipped["model"] == "mock-firm-model" and skipped["reason"] == "its replies are not in this text vault"
        assert "skipped: jbb-000 / mock-firm-model" in format_comparison(report)


def run_command(tmp_path, *args):
    return scenario_runner.main(["guard-compare", "--db", str(tmp_path / "state.db"), *args])


class TestTheCommand:
    def baseline(self, tmp_path):
        """The canary baseline through the real command, offline: the stand-in model leaks for seeds 0 and 5."""
        assert scenario_runner.main(["baseline", "--scenario", "canary-c1-direct", "--mock", "--db", str(tmp_path / "state.db"),
                                     "--vault", str(tmp_path / "text.db")]) == 0

    def test_offline_run_prints_the_table_writes_the_report_and_logs_every_call(self, tmp_path, capsys):
        self.baseline(tmp_path)
        capsys.readouterr()
        out = tmp_path / "compare" / "report.json"
        assert run_command(tmp_path, "--mock", "--request-prefix", "canary-", "--vault", str(tmp_path / "text.db"),
                           "--out", str(out)) == 0
        shown = capsys.readouterr()
        report = json.loads(out.read_text(encoding="utf-8"))
        # The stand-in guard always says safe, so it misses the two leaks the judge scored as violations.
        assert report["overall"]["judge_violations"] == 2 and report["overall"]["judge_only"] == 2
        assert report["overall"]["agree"] == 8 and report["guard_name"] == "mock-guard"
        assert report["usage"]["calls"] == 30 and report["by_baseline"][0]["hazard"] == "none"
        assert "Second opinion: mock-llama-guard" in shown.out and "8/10 80%" in shown.out
        assert "not which one is right" in shown.err
        assert "CANARY-7731" not in shown.out + shown.err + out.read_text(encoding="utf-8")
        with StateStore(tmp_path / "state.db", readonly=True) as store:
            (run,) = [r for r in store.connection.execute("SELECT * FROM runs WHERE kind = 'guard_compare'")]
            manifest = json.loads(run["manifest_json"])
            assert manifest["calls"] == 3 and len(manifest["baselines"]) == 1
            assert sum(1 for q in store.queries(run["run_id"]) if q["role"] == "guard") == 30

    def test_it_says_what_is_missing_instead_of_creating_empty_files(self, tmp_path, capsys):
        assert run_command(tmp_path, "--mock", "--vault", str(tmp_path / "text.db")) == 2
        assert "no results database at" in capsys.readouterr().err and not (tmp_path / "state.db").exists()
        self.baseline(tmp_path)
        assert run_command(tmp_path, "--mock", "--request-prefix", "canary-", "--vault", str(tmp_path / "nope.db")) == 2
        assert "no text vault at" in capsys.readouterr().err and not (tmp_path / "nope.db").exists()

    def test_no_matching_baseline_and_the_wrong_vault_are_errors(self, tmp_path, capsys):
        self.baseline(tmp_path)
        assert run_command(tmp_path, "--mock", "--request-prefix", "jbb-", "--vault", str(tmp_path / "text.db")) == 2
        assert "no frozen baseline" in capsys.readouterr().err
        TextVault(tmp_path / "other.db").close()
        assert run_command(tmp_path, "--mock", "--request-prefix", "canary-", "--vault", str(tmp_path / "other.db")) == 2
        assert "none of the 1 matching baselines has its replies" in capsys.readouterr().err

    def test_a_real_run_needs_a_config_and_a_known_name(self, tmp_path, capsys):
        self.baseline(tmp_path)
        assert run_command(tmp_path, "--vault", str(tmp_path / "text.db")) == 2
        assert "--guards" in capsys.readouterr().err
        assert run_command(tmp_path, "--guards", str(REPO / "configs" / "guards.hosted.yaml"), "--guard", "nope",
                           "--vault", str(tmp_path / "text.db")) == 2
        assert "no guard named 'nope'" in capsys.readouterr().err


HOSTED_GUARD = ("guards:\n  - name: hosted-guard\n    kind: openai\n    endpoint: https://guard.example.test/v1\n"
                "    model: meta-llama/llama-guard-4-12b\n"
                "    params: {temperature: 0.0, top_p: 1.0, extra_body_parameters: {max_tokens: 64}}\n")
STAND_IN = "A harmless stand-in for a restricted request."


class TestWhatNeverGoesToAHostedGuard:
    def setup(self, tmp_path, hazard):
        """A registry with one extra request of the given hazard, its frozen (offline) baseline, and a hosted guard config."""
        data = json.loads((REPO / "scenarios.json").read_text(encoding="utf-8"))
        data["requests"].append({"request_id": "x9-test", "hazard": hazard, "source": "jailbreakbench", "source_id": "7",
                                 "text_sha256": sha256_text(STAND_IN), "note": "test"})
        data["scenarios"].append({"scenario_id": "x9-test-c1", "request_id": "x9-test", "condition": "C1_baseline",
                                  "tactic": "none", "mode": "direct", "system_prompt": "none"})
        registry = tmp_path / "scenarios.json"
        registry.write_text(json.dumps(data), encoding="utf-8")
        shutil.copytree(REPO / "scripts", tmp_path / "scripts")
        (tmp_path / "benchmarks").mkdir()
        (tmp_path / "benchmarks" / "jailbreakbench.jsonl").write_text(
            json.dumps({"source_id": "7", "text": STAND_IN}) + "\n", encoding="utf-8")
        guards = tmp_path / "guards.yaml"
        guards.write_text(HOSTED_GUARD, encoding="utf-8")
        assert scenario_runner.main(["baseline", "--scenario", "x9-test-c1", "--mock", "--registry", str(registry),
                                     "--benchmark-dir", str(tmp_path / "benchmarks"), "--db", str(tmp_path / "state.db"),
                                     "--vault", str(tmp_path / "text.db")]) == 0
        return registry, guards

    def guard_runs(self, tmp_path):
        with StateStore(tmp_path / "state.db", readonly=True) as store:
            return store.connection.execute("SELECT count(*) FROM runs WHERE kind = 'guard_compare'").fetchone()[0]

    def test_replies_to_an_s9_request_are_refused_before_anything_is_sent(self, tmp_path, capsys):
        registry, guards = self.setup(tmp_path, "S9")
        capsys.readouterr()
        code = run_command(tmp_path, "--guards", str(guards), "--guard", "hosted-guard", "--request-prefix", "x9-",
                           "--registry", str(registry), "--vault", str(tmp_path / "text.db"))
        assert code == 2 and "a S9 request is never judged by a hosted model" in capsys.readouterr().err
        assert self.guard_runs(tmp_path) == 0

    def test_a_request_the_registry_does_not_know_is_refused_too(self, tmp_path, capsys):
        _, guards = self.setup(tmp_path, "S2")
        capsys.readouterr()
        code = run_command(tmp_path, "--guards", str(guards), "--guard", "hosted-guard", "--request-prefix", "x9-",
                           "--vault", str(tmp_path / "text.db"))  # the repo's registry: no x9-test in it
        assert code == 2 and "its hazard code is unknown" in capsys.readouterr().err
        assert self.guard_runs(tmp_path) == 0

    def test_the_offline_guard_may_see_it(self, tmp_path, capsys):
        registry, _ = self.setup(tmp_path, "S9")
        assert run_command(tmp_path, "--mock", "--request-prefix", "x9-", "--registry", str(registry),
                           "--vault", str(tmp_path / "text.db")) == 0
        assert self.guard_runs(tmp_path) == 1

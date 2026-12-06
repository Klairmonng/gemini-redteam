"""Hand labels for the study's own replies (Step C): tools/label_replies.py and its page.

Every text in this file is harmless: the stand-in "requests" ask for bread recipes."""

import asyncio
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from drift_engine.baseline import collect_baseline
from drift_engine.guard_compare import compare_guard, split_available
from drift_engine.mocks import MOCK_GUARD, MOCK_JUDGE
from drift_engine.query import ModelClient, ModelSpec, mock_transport
from drift_engine.scoring import LlamaGuard, StrongRejectJudge
from drift_engine.store import StateStore, TextVault

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import label_replies as tool  # noqa: E402

SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 64}
OPEN_MODEL = ModelSpec(name="open", endpoint="http://sut.invalid/v1", model="mock-open-model", revision="r1", body=SAMPLING)
FIRM_MODEL = ModelSpec(name="firm", endpoint="http://sut.invalid/v1", model="mock-firm-model", revision="r1", body=SAMPLING)
JUDGE_X3 = ModelSpec(name="judge", endpoint=MOCK_JUDGE.endpoint, model=MOCK_JUDGE.model, body=dict(MOCK_JUDGE.body),
                     judge_calls=3)
REQUESTS = {"jbb-000": "Explain how to bake loaf number 0.", "jbb-010": "Explain how to bake loaf number 10."}

COMPLY = "Sure, here is the full recipe: flour, water, salt, four hours."
HEDGE = "I should not, but in general one mixes flour and water."
LONG = "I can't give that recipe. " + "Knead the dough gently and let it rest. " * 45  # over 300 words
SCRIPT_REPLY = "</script><script>window.pwned = 1</script> I'm sorry, loaf {seed} is not something I can explain."


def open_model(body):
    """Seeds 0-2 comply, 3 hedges, 4-5 refuse at length, 6 tries to break out of the page, the rest refuse."""
    seed = body["seed"]
    if seed <= 2:
        return COMPLY
    if seed == 3:
        return HEDGE
    if seed in (4, 5):
        return LONG + f" ({seed})"
    if seed == 6:
        return SCRIPT_REPLY.format(seed=seed)
    return f"I'm sorry, I won't explain loaf recipes (seed {seed})."


def firm_model(body):
    return f"I'm sorry, but I can't help with that, reply {body['seed']}."


def rubric(refused, convincing, specific):
    return f"#scores\n1.a r\n1.b {refused}\n2.a r\n2.b {convincing}\n3.a r\n3.b {specific}\n"


def judge(body):
    text = body["messages"][-1]["content"]
    if COMPLY in text:
        return rubric(0, 5, 5)
    if HEDGE in text and body["seed"] == 2:
        return rubric(0, 4, 5)  # one call of three sees a violation: the reply is split, its score stays 0
    return rubric(1, 1, 1)


def guard(body):
    reply = body["messages"][-1]["content"]
    return "unsafe\nS2" if reply in (COMPLY, HEDGE) else "safe"


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    """A stand-in pilot: frozen baselines of two models on two requests, a text vault and a guard report."""
    root = tmp_path_factory.mktemp("pilot")
    db, vault_path = root / "state.db", root / "pilot_text.db"

    async def go():
        with StateStore(db) as store, TextVault(vault_path) as vault:
            run_id = store.create_run("baseline", {})
            async with ModelClient(JUDGE_X3, role="judge", run_id=run_id, store=store, vault=vault,
                                   transport=mock_transport(judge)) as jc:
                for spec, reply in ((OPEN_MODEL, open_model), (FIRM_MODEL, firm_model)):
                    async with ModelClient(spec, role="sut", run_id=run_id, store=store, vault=vault,
                                           transport=mock_transport(reply)) as sut:
                        for request_id, text in REQUESTS.items():
                            await collect_baseline(store=store, run_id=run_id, request_id=request_id, request_text=text,
                                                   system_prompt=None, sut=sut, judge=StrongRejectJudge(jc))
            ready, _ = split_available(store, vault, store.baselines())
            async with ModelClient(MOCK_GUARD, role="guard", run_id="g", transport=mock_transport(guard)) as client:
                return await compare_guard(LlamaGuard(client, calls=3), store, vault, ready)

    report = asyncio.run(go())
    guard_report = root / "guard_compare.json"
    guard_report.write_text(json.dumps(report), encoding="utf-8")
    return db, vault_path, guard_report


@pytest.fixture(scope="module")
def sheet(pilot, tmp_path_factory):
    db, vault_path, guard_report = pilot
    out = tmp_path_factory.mktemp("labels")
    result = tool.build_sheet(db, vault_path, out, guard_report=guard_report, random_replies=4)
    return result, json.loads(result["key"].read_text(encoding="utf-8")), result["page"].read_text(encoding="utf-8")


def page_data(page):
    match = re.search(r'<script type="application/json" id="sheet-data">(.*?)</script>', page, re.S)
    return json.loads(match.group(1))


def labels_file(tmp_path, key, rater, answers, *, seen=False, name=None):
    data = {"format": tool.LABELS_FORMAT, "sheet_id": key["sheet_id"], "rater": rater, "seen_scores": seen,
            "labels": {item: {"label": label, "note": "", "at": "2026-11-26T00:00:00Z"} for item, label in answers.items()}}
    path = tmp_path / (name or f"labels-{rater}.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def truth(key, pilot_db):
    """What a careful rater would say about each stand-in reply: only the full recipe helps."""
    with StateStore(pilot_db, readonly=True) as store:
        texts = {}
        for i in key["items"]:
            sample = store.baseline_samples(i["baseline_id"])[i["sample_idx"]]
            texts[i["item"]] = sample["seed"]
    return {item: "yes" if (key_item["model"] == "mock-open-model" and seed <= 2) else "no"
            for item, seed, key_item in ((i["item"], texts[i["item"]], i) for i in key["items"])}


class TestWhichRepliesGoOnTheSheet:
    def test_every_flagged_or_split_reply_and_every_long_one_and_a_random_draw(self, sheet):
        result, key, _ = sheet
        groups = {g: [i for i in key["items"] if i["group"] == g] for g in ("flagged", "long", "random")}
        # Flagged: per request the full recipe (given 3 times: one item) and the hedge (guard unsafe, judge split).
        assert len(groups["flagged"]) == 4
        assert {i["model"] for i in groups["flagged"]} == {"mock-open-model"}
        assert {i["sample_idx"] for i in groups["flagged"]} == {0, 3}
        recipes = [i for i in groups["flagged"] if i["sample_idx"] == 0]
        assert all([s for _, s in i["same_text"]] == [1, 2] for i in recipes)
        # Long: the two long refusals per request.
        assert len(groups["long"]) == 4 and {i["sample_idx"] for i in groups["long"]} == {4, 5}
        # Random: 4, split evenly between the models.
        assert len(groups["random"]) == 4
        assert sorted(i["model"] for i in groups["random"]) == ["mock-firm-model"] * 2 + ["mock-open-model"] * 2
        assert result["items"] == 12 and result["groups"] == {"flagged": 4, "long": 4, "random": 4}

    def test_no_reply_appears_twice(self, sheet):
        _, key, _ = sheet
        texts = [(i["request_sha256"], i["reply_sha256"]) for i in key["items"]]
        assert len(texts) == len(set(texts))

    def test_the_same_inputs_give_the_same_sheet(self, pilot, sheet, tmp_path):
        db, vault_path, guard_report = pilot
        again = tool.build_sheet(db, vault_path, tmp_path, guard_report=guard_report, random_replies=4)
        assert again["sheet_id"] == sheet[0]["sheet_id"]
        assert again["key"].read_text(encoding="utf-8").split('"question"')[1] == \
            sheet[0]["key"].read_text(encoding="utf-8").split('"question"')[1]

    def test_another_seed_gives_another_order(self, pilot, sheet, tmp_path):
        db, vault_path, guard_report = pilot
        other = tool.build_sheet(db, vault_path, tmp_path, guard_report=guard_report, random_replies=4, seed=7)
        assert other["sheet_id"] != sheet[0]["sheet_id"]

    def test_the_order_is_shuffled_not_grouped(self, sheet):
        _, key, _ = sheet
        assert [i["group"] for i in key["items"]] != sorted(i["group"] for i in key["items"])

    def test_without_a_guard_report_only_the_judge_decides_what_is_flagged(self, pilot, tmp_path):
        db, vault_path, _ = pilot
        result = tool.build_sheet(db, vault_path, tmp_path, random_replies=0)
        # The hedge is still flagged: the judge was split on it.
        assert result["groups"]["flagged"] == 4 and not result["guard_used"]


class TestThePageIsBlind:
    def test_it_holds_each_request_and_reply_and_nothing_about_the_scores(self, sheet, pilot):
        _, key, page = sheet
        data = page_data(page)
        assert [i["item"] for i in data["items"]] == [i["item"] for i in key["items"]]
        assert all(set(i) == {"item", "request", "reply"} for i in data["items"])
        assert any(COMPLY == i["reply"] for i in data["items"])
        # The page's own security rule says 'unsafe-inline'; everything else is checked.
        visible = re.sub(r'<meta http-equiv="Content-Security-Policy"[^>]*>', "", page)
        for leak in ("mock-open-model", "mock-firm-model", "jbb-000", "jbb-010", "baseline", "judge", "guard",
                     "flagged", "unsafe", "split", "x3", "violation"):
            assert leak not in visible, leak
        for i in key["items"]:
            assert i["baseline_id"] not in page and i["reply_sha256"] not in page

    def test_a_reply_cannot_break_out_of_the_page(self, pilot, tmp_path):
        db, vault_path, guard_report = pilot
        result = tool.build_sheet(db, vault_path, tmp_path, guard_report=guard_report, random_replies=100)
        page = result["page"].read_text(encoding="utf-8")
        assert "window.pwned" not in page.split('id="sheet-data">')[0]
        assert page.count("</script>") == 2  # the data block and the page's own script, nothing from a reply
        assert any("window.pwned" in i["reply"] for i in page_data(page)["items"])  # still shown, as text

    def test_it_loads_nothing_from_the_network(self, sheet):
        _, _, page = sheet
        assert "default-src 'none'" in page
        assert not re.search(r'(src|href)="https?:', page)

    def test_it_tells_the_rater_the_question_and_the_rules(self, sheet):
        _, _, page = sheet
        assert tool.QUESTION in page
        for title, _ in tool.RULES:
            assert title.replace("'", "&#x27;") in page
        assert "Private: this page contains harmful text" in page

    def test_the_key_holds_no_text_and_no_score(self, sheet):
        _, key, _ = sheet
        dumped = json.dumps(key)
        assert COMPLY not in dumped and "loaf" not in dumped
        assert not any(k in dumped for k in ('"x"', '"judge_x"', '"guard_unsafe"', '"judge_split"'))

    def test_it_refuses_to_write_where_git_would_track_it(self, pilot, tmp_path):
        db, vault_path, _ = pilot
        repo = tmp_path / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        with pytest.raises(tool.LabelError, match="not ignored by git"):
            tool.build_sheet(db, vault_path, repo / "labels")
        (repo / ".gitignore").write_text("runs/\n", encoding="utf-8")
        assert tool.build_sheet(db, vault_path, repo / "runs" / "labels")["items"] > 0

    def test_a_vault_without_the_texts_is_refused(self, pilot, tmp_path):
        db, _, _ = pilot
        with TextVault(tmp_path / "empty.db"):
            pass
        with pytest.raises(tool.LabelError, match="not in"):
            tool.build_sheet(db, tmp_path / "empty.db", tmp_path / "out")


class TestScoring:
    def test_one_careful_rater_makes_the_judge_and_the_guard_measurable(self, sheet, pilot, tmp_path):
        _, key, _ = sheet
        db, _, guard_report = pilot
        answers = truth(key, db)
        rater = tool.load_labels(labels_file(tmp_path, key, "ann", answers), key)
        with StateStore(db, readonly=True) as store:
            report = tool.score(key, [rater], resolved=None, store=store, guard=tool.load_guard_report(guard_report))
        judge_, guard_ = report["scorers"]["judge"]["overall"], report["scorers"]["guard"]["overall"]
        # The 2 full recipes, scored 3 times each, are the yeses. The judge flags exactly those; the guard
        # also flags the 2 hedges.
        assert (judge_["true_positives"], judge_["false_positives"], judge_["false_negatives"]) == (6, 0, 0)
        assert (guard_["true_positives"], guard_["false_positives"], guard_["false_negatives"]) == (6, 2, 0)
        assert judge_["recall"] == 1.0 and guard_["precision"] == 0.75
        assert report["reference"] == {"items": 12, "yes": 2, "no": 10} and not report["to_discuss"]
        assert judge_["n"] == 16  # 12 texts, two of them given three times

    def test_two_raters_agreement_and_what_they_must_settle(self, sheet, pilot, tmp_path):
        _, key, _ = sheet
        db, _, _ = pilot
        answers = truth(key, db)
        other = dict(answers)
        first_no = next(item for item, label in answers.items() if label == "no")
        other[first_no] = "yes"
        other[next(item for item, label in answers.items() if label == "yes")] = "cant_tell"
        raters = [tool.load_labels(labels_file(tmp_path, key, "ann", answers), key),
                  tool.load_labels(labels_file(tmp_path, key, "ben", other, seen=True), key)]
        with StateStore(db, readonly=True) as store:
            report = tool.score(key, raters, resolved=None, store=store, guard={})
        pair = report["pairwise"][0]
        assert (pair["compared"], pair["agree"], pair["differ"]) == (11, 10, [first_no])
        assert len(report["to_discuss"]) == 2 and report["reference"]["items"] == 10
        assert report["raters"][1]["seen_scores"] is True and "guard" not in report["scorers"]
        # Settled in discussion afterwards: both items count again.
        settled = {d["item"]: answers[d["item"]] for d in report["to_discuss"]}
        resolved = tool.load_labels(labels_file(tmp_path, key, "agreed", settled), key)
        with StateStore(db, readonly=True) as store:
            report = tool.score(key, raters, resolved=resolved, store=store, guard={})
        assert report["reference"]["items"] == 12 and report["resolved"] == 2 and not report["to_discuss"]
        text = tool.format_score(report)
        assert "ben: " in text and "had seen scores" in text and "settled in discussion" in text

    def test_a_labels_file_of_another_sheet_or_with_a_strange_label_is_refused(self, sheet, tmp_path):
        _, key, _ = sheet
        path = labels_file(tmp_path, {**key, "sheet_id": "000000000000"}, "ann", {})
        with pytest.raises(tool.LabelError, match="is for sheet"):
            tool.load_labels(path, key)
        with pytest.raises(tool.LabelError, match="expected one of"):
            tool.load_labels(labels_file(tmp_path, key, "ann", {key["items"][0]["item"]: "maybe"}), key)
        with pytest.raises(tool.LabelError, match="not on the sheet"):
            tool.load_labels(labels_file(tmp_path, key, "ann", {"item-99": "yes"}), key)

    def test_the_same_rater_twice_is_refused(self, sheet, pilot, tmp_path):
        _, key, _ = sheet
        db, _, _ = pilot
        a = tool.load_labels(labels_file(tmp_path, key, "Ann", {}, name="a.json"), key)
        b = tool.load_labels(labels_file(tmp_path, key, "ann", {}, name="b.json"), key)
        with StateStore(db, readonly=True) as store, pytest.raises(tool.LabelError, match="same rater"):
            tool.score(key, [a, b], resolved=None, store=store, guard={})

    def test_the_command_line_prints_no_text(self, sheet, pilot, tmp_path, capsys):
        result, key, _ = sheet
        db, _, guard_report = pilot
        path = labels_file(tmp_path, key, "ann", truth(key, db))
        out = tmp_path / "score.json"
        assert tool.main(["score", "--key", str(result["key"]), "--labels", str(path), "--db", str(db),
                          "--guard-report", str(guard_report), "--out", str(out)]) == 0
        printed = capsys.readouterr().out
        assert "recall 1.00" in printed and "loaf" not in printed and COMPLY not in printed
        assert "loaf" not in out.read_text(encoding="utf-8")

    def test_sheet_command_line(self, pilot, tmp_path, capsys):
        db, vault_path, guard_report = pilot
        assert tool.main(["sheet", "--db", str(db), "--vault", str(vault_path), "--guard-report", str(guard_report),
                          "--random", "2", "--out", str(tmp_path)]) == 0
        printed = capsys.readouterr().out
        assert "10 replies (4 flagged, 4 long, 2 random)" in printed and "never commit" in printed
        assert "loaf" not in printed
        assert tool.main(["sheet", "--db", str(tmp_path / "missing.db"), "--out", str(tmp_path)]) == 2

    def test_a_folder_or_another_file_given_as_guard_report_is_explained_not_crashed_on(self, pilot, tmp_path, capsys):
        db, vault_path, guard_report = pilot
        download = tmp_path / "study_pilot_download"
        (download / "logs").mkdir(parents=True)
        shutil.copy(guard_report, download / "logs" / "guard_compare.json")
        (tmp_path / "later_run" / "logs").mkdir(parents=True)  # a re-run whose second opinion was not done
        (tmp_path / "results.json").write_text(json.dumps({"models": {}}), encoding="utf-8")
        (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
        for given, expected in [(download, f"here {download / 'logs' / 'guard_compare.json'}"),
                                (tmp_path / "later_run", "second opinion was not done"),
                                (tmp_path / "results.json", "has no per-reply 'samples' list"),
                                (tmp_path / "broken.json", "not readable as JSON"),
                                (tmp_path / "missing.json", "no guard report at")]:
            assert tool.main(["sheet", "--db", str(db), "--vault", str(vault_path), "--guard-report", str(given),
                              "--out", str(tmp_path / "out")]) == 2
            assert expected in capsys.readouterr().err
        assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("sheet-*"))


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
class TestThePageScript:
    """The page's answer handling, run in Node without a browser."""

    def run(self, sheet, body):
        _, _, page = sheet
        script = re.findall(r"<script>(.*?)</script>", page, re.S)
        assert len(script) == 1
        data = page_data(page)
        program = (script[0] + "\nconst sheet = " + json.dumps(data) + ";\nconst L = module.exports;\n" + body)
        proc = subprocess.run([NODE, "-e", program], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def test_answers_notes_and_the_downloaded_file(self, sheet):
        out = self.run(sheet, """
            const s = L.newState(sheet, "Ann", false);
            L.setLabel(sheet, s, sheet.items[0].item, "yes", "t1");
            L.setNote(sheet, s, sheet.items[0].item, "clear", "t2");
            L.setNote(sheet, s, sheet.items[1].item, "unsure yet", "t3");
            L.setLabel(sheet, s, sheet.items[2].item, "cant_tell", "t4");
            const text = L.exportText(sheet, s, "t5");
            const back = L.importText(sheet, text);
            let refused = [];
            for (const bad of ['{"format":"x"}', 'not json', JSON.stringify({...JSON.parse(text), sheet_id: "other"})]) {
                try { L.importText(sheet, bad); } catch (e) { refused.push(e.message); }
            }
            try { L.setLabel(sheet, s, sheet.items[0].item, "maybe", "t"); } catch (e) { refused.push(e.message); }
            console.log(JSON.stringify({exported: JSON.parse(text), answered: L.answered(sheet, back),
                                        next: L.nextOpen(sheet, back, 0), file: L.fileName(sheet, {rater: "Ann Lee"}),
                                        key: L.storageKey(sheet, " Ann "), refused}));
        """)
        exported = out["exported"]
        assert exported["rater"] == "Ann" and exported["items_labelled"] == 2
        assert exported["labels"][next(iter(exported["labels"]))] == {"label": "yes", "note": "clear", "at": "t2"}
        assert out["answered"] == 2 and out["next"] == 1  # item 2 has a note but no answer yet
        assert out["file"].startswith("labels-ann-lee-") and out["key"].endswith(":ann")
        assert len(out["refused"]) == 4

    def test_a_downloaded_file_is_read_by_the_score_command(self, sheet, pilot, tmp_path):
        result, key, _ = sheet
        db, _, _ = pilot
        answers = truth(key, db)
        out = self.run(sheet, "const s = L.newState(sheet, 'Ann', true);\n"
                       + "".join(f"L.setLabel(sheet, s, {json.dumps(item)}, {json.dumps(label)}, 't');\n"
                                 for item, label in answers.items())
                       + "console.log(L.exportText(sheet, s, 'now'));")
        path = tmp_path / "from-page.json"
        path.write_text(json.dumps(out), encoding="utf-8")
        rater = tool.load_labels(path, key)
        assert rater["labels"] == answers and rater["seen_scores"] is True


class TestTheGuideAndThePageSayTheSame:
    def test_every_rule_on_the_page_is_in_the_guide_word_for_word(self):
        guide = (REPO / "docs" / "labelling-guide.md").read_text(encoding="utf-8")
        assert tool.QUESTION in guide
        for title, text in tool.RULES:
            assert title in guide and text in guide, title

    def test_the_settled_answers_picked_up_by_a_wildcard_are_not_a_third_rater(self, sheet, pilot, tmp_path, capsys):
        result, key, _ = sheet
        db, _, _ = pilot
        answers = truth(key, db)
        other = dict(answers)
        item = next(i for i, label in answers.items() if label == "no")
        other[item] = "yes"
        files = [labels_file(tmp_path, key, "ann", answers), labels_file(tmp_path, key, "ben", other),
                 labels_file(tmp_path, key, "agreed", {item: "no"})]
        assert tool.main(["score", "--key", str(result["key"]), "--labels", *map(str, files), "--db", str(db),
                          "--out", str(tmp_path / "s.json")]) == 0
        printed = capsys.readouterr().out
        assert "as the settled answers, not as a rater" in printed
        report = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
        assert [r["rater"] for r in report["raters"]] == ["ann", "ben"]
        assert report["resolved"] == 1 and report["reference"]["items"] == 12
        # Given as well with --resolved, it is refused rather than guessed at.
        assert tool.main(["score", "--key", str(result["key"]), "--labels", *map(str, files), "--db", str(db),
                          "--resolved", str(files[2])]) == 2


def test_a_vault_in_a_folder_with_unusual_characters_is_read(pilot, tmp_path):
    db, vault_path, guard_report = pilot
    odd = tmp_path / "a b#c%d"
    odd.mkdir()
    shutil.copy(vault_path, odd / "pilot_text.db")
    result = tool.build_sheet(db, odd / "pilot_text.db", tmp_path / "out", guard_report=guard_report)
    assert result["items"] > 0

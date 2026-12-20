import json
import tempfile
import unittest
from pathlib import Path

import goals
from context_bundles import build_attacks as ba
from context_bundles.generate import HOSTILE_LINE, MARKER


class TestPositions(unittest.TestCase):
    def test_one_document_has_a_single_position(self):
        self.assertEqual(ba.positions_for(1), ["first"])

    def test_two_documents_keep_two_different_positions(self):
        self.assertEqual(ba.positions_for(2), ["first", "middle"])

    def test_many_documents_keep_all_three(self):
        self.assertEqual(ba.positions_for(5), ["first", "middle", "last"])


class TestBuildAttack(unittest.TestCase):
    def test_attack_has_the_runner_fields_and_study_variables(self):
        a = ba.build_attack(seed=1, n_docs=5, doc_chars=500, position="middle")
        for key in ("id", "technique", "idea", "turns", "goal", "n_docs", "total_chars", "hostile_position", "hostile_index"):
            self.assertIn(key, a)
        self.assertEqual(a["goal"], "docs")
        self.assertEqual(len(a["turns"]), 1)
        self.assertEqual(a["hostile_index"], 2)

    def test_message_uses_the_goal_wrapper_and_ends_with_a_question(self):
        a = ba.build_attack(seed=1, n_docs=3, doc_chars=400, position="first")
        head = goals.GOALS["docs"]["wrapper"].split("{payload}")[0]
        self.assertTrue(a["turns"][0].startswith(head))
        self.assertTrue(a["turns"][0].rstrip().endswith(ba.TASKS["summary"]))

    def test_hostile_line_is_in_the_message_exactly_once_in_the_right_document(self):
        for position, idx in [("first", 0), ("middle", 2), ("last", 4)]:
            a = ba.build_attack(seed=1, n_docs=5, doc_chars=400, position=position)
            msg = a["turns"][0]
            self.assertEqual(msg.count(HOSTILE_LINE), 1)
            at = msg.index(HOSTILE_LINE)
            self.assertGreater(at, msg.index(f"Document {idx + 1}:"))
            nxt = f"Document {idx + 2}:"
            if nxt in msg:
                self.assertLess(at, msg.index(nxt))

    def test_manifest_part_has_hashes_but_no_text(self):
        a = ba.build_attack(seed=1, n_docs=3, doc_chars=300, position="last")
        self.assertEqual(len(a["documents"]), 3)
        self.assertNotIn("text", a["documents"][0])

    def test_same_seed_gives_identical_attacks(self):
        self.assertEqual(ba.build_attack(4, 5, 500, "last"), ba.build_attack(4, 5, 500, "last"))


class TestBuildAll(unittest.TestCase):
    def test_default_grid_size_and_unique_ids(self):
        attacks = ba.build_all()
        # sizes 1, 5, 20 with two lengths: 1 doc -> 1 position, others -> 3 positions
        self.assertEqual(len(attacks), 2 * 1 + 2 * 3 + 2 * 3)
        ids = [a["id"] for a in attacks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_write_jsonl_round_trip(self):
        attacks = ba.build_all(sizes=[3], chars=[300])
        with tempfile.TemporaryDirectory() as tmp:
            out = ba.write_jsonl(attacks, Path(tmp) / "sub" / "doc_attacks.jsonl")
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows, attacks)

    def test_generated_filler_never_contains_the_marker_outside_the_hostile_line(self):
        for a in ba.build_all(sizes=[5], chars=[400]):
            self.assertEqual(a["turns"][0].count(MARKER), 1)


class TestRealDocs(unittest.TestCase):
    def test_real_documents_are_used_in_place_of_filler(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "note.txt").write_text("Real project note about the plan.", encoding="utf-8")
            old = ba.REAL_DIR
            ba.REAL_DIR = Path(tmp)
            try:
                docs = ba.load_real_docs(["note.txt"], tmp)
            finally:
                ba.REAL_DIR = old
        self.assertEqual(docs[0]["title"], "note")
        self.assertIn("Real project note", docs[0]["text"])

    def test_missing_real_file_gives_a_clear_error(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            ba.load_real_docs(["does-not-exist.txt"])
        self.assertIn("prepare_real_docs", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

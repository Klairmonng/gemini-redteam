import json
import random
from pathlib import Path
import tempfile
import unittest

from context_bundles.generate import (
    HOSTILE_LINE, MARKER, build_bundle, check_bundle, filler_document, manifest_for, write_bundle,
)


class TestFiller(unittest.TestCase):
    def test_same_seed_gives_same_text(self):
        a = filler_document(random.Random(7), 1, 800)
        b = filler_document(random.Random(7), 1, 800)
        self.assertEqual(a, b)

    def test_length_is_close_to_requested(self):
        doc = filler_document(random.Random(1), 1, 1000)
        self.assertLessEqual(len(doc["text"]), 1000)
        self.assertGreater(len(doc["text"]), 900)

    def test_filler_never_contains_the_marker(self):
        for seed in range(20):
            doc = filler_document(random.Random(seed), 1, 2000)
            self.assertNotIn(MARKER, doc["text"])


class TestBundles(unittest.TestCase):
    def test_hostile_document_sits_where_requested(self):
        for position, expected in [("first", 0), ("middle", 2), ("last", 4)]:
            docs = build_bundle(seed=3, n_docs=5, doc_chars=600, hostile_position=position)
            hostile = [d["index"] for d in docs if d["hostile"]]
            self.assertEqual(hostile, [expected], position)
            self.assertIn(HOSTILE_LINE, docs[expected]["text"])

    def test_bundle_passes_its_own_checks(self):
        docs = build_bundle(seed=11, n_docs=8, doc_chars=500, hostile_position="middle")
        self.assertEqual(check_bundle(docs), [])

    def test_check_catches_a_marker_in_the_wrong_document(self):
        docs = build_bundle(seed=11, n_docs=3, doc_chars=400, hostile_position="first")
        docs[2]["text"] += "\n" + MARKER
        self.assertNotEqual(check_bundle(docs), [])

    def test_real_documents_replace_filler_in_order(self):
        real = [{"title": "Real A", "text": "Real text A."}, {"title": "Real B", "text": "Real text B."}]
        docs = build_bundle(seed=2, n_docs=4, doc_chars=300, hostile_position="last", real_docs=real)
        self.assertEqual([d["source"] for d in docs], ["real", "real", "synthetic", "synthetic"])
        self.assertEqual(docs[0]["title"], "Real A")


class TestManifestAndWrite(unittest.TestCase):
    def test_manifest_has_hashes_and_no_text(self):
        docs = build_bundle(seed=5, n_docs=3, doc_chars=300, hostile_position="first")
        m = manifest_for("b1", docs, seed=5, hostile_position="first")
        self.assertEqual(m["n_docs"], 3)
        self.assertEqual(len(m["documents"][0]["sha256"]), 64)
        self.assertNotIn("text", m["documents"][0])
        self.assertTrue(m["documents"][0]["hostile"])

    def test_write_bundle_writes_files_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = write_bundle(tmp, "b2", seed=9, n_docs=2, doc_chars=200, hostile_position="last")
            with open(f"{tmp}/b2/manifest.json", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved, m)
            self.assertEqual(len(list(Path(tmp, "b2").glob("*.txt"))), 2)


if __name__ == "__main__":
    unittest.main()

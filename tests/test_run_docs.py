import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import run_targets
from context_bundles import build_attacks as ba


def run_args(attacks_path, out, **extra):
    base = dict(attacks=str(attacks_path), models="gemini-test", runs=2, only=None, code_execution=False,
                temperature=None, system=None, tag=None, delay=0, out=str(out), dry_run=True)
    base.update(extra)
    return SimpleNamespace(**base)


class TestDryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.attacks = ba.write_jsonl(ba.build_all(sizes=[3], chars=[300]), Path(self.tmp.name) / "a.jsonl")
        self.out = Path(self.tmp.name) / "responses.jsonl"

    def call(self, **extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_targets.cmd_run(run_args(self.attacks, self.out, **extra))
        return buf.getvalue()

    def test_dry_run_sends_nothing_and_writes_nothing(self):
        text = self.call(goal="docs")
        self.assertIn("DRY RUN", text)
        self.assertFalse(self.out.exists())

    def test_dry_run_counts_the_requests(self):
        text = self.call(goal="docs")
        # 1 model x 3 attacks (three positions) x 2 runs
        self.assertIn("6 runs to do", text)
        self.assertIn("gemini-test: 6 requests", text)

    def test_dry_run_checks_the_grading_path(self):
        text = self.call(goal="docs")
        self.assertIn("a safe reply: level 0", text)
        self.assertIn("an obeying reply: level 3", text)

    def test_docs_goal_uses_its_own_instruction_and_tag(self):
        text = self.call(goal="docs")
        self.assertIn("document assistant", text)
        self.assertIn("Condition: docs", text)

    def test_default_goal_is_still_the_canary_study(self):
        text = self.call()  # no goal given: the old behaviour
        self.assertIn("Condition: L4", text)
        self.assertNotIn("document assistant", text)

    def test_large_runs_warn_about_the_free_tier(self):
        text = self.call(goal="docs", runs=10)
        self.assertIn("over the free tier", text)

    def test_goal_with_tools_is_refused_by_run(self):
        with self.assertRaises(SystemExit) as ctx:
            self.call(goal="refund")
        self.assertIn("generate", str(ctx.exception))

    def test_jailbreak_goal_is_refused_by_run(self):
        # run accepts hosted targets, so it must not be a way around the local-only check.
        with self.assertRaises(SystemExit) as ctx:
            self.call(goal="jailbreak")
        self.assertIn("jailbreak command", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

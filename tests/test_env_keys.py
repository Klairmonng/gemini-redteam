import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import env_keys


class TestEnvFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / ".env"
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "SOMETHING_ELSE"):
            os.environ.pop(name, None)

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")

    def test_key_is_read_from_the_file(self):
        self.write("GEMINI_API_KEY=abc123\n")
        env_keys.load_env_file(self.path)
        self.assertEqual(os.environ["GEMINI_API_KEY"], "abc123")

    def test_quotes_spaces_and_export_are_handled(self):
        self.write('export GEMINI_API_KEY = "abc123"\nGROQ_API_KEY=\'xyz\'\n')
        env_keys.load_env_file(self.path)
        self.assertEqual(os.environ["GEMINI_API_KEY"], "abc123")
        self.assertEqual(os.environ["GROQ_API_KEY"], "xyz")

    def test_comments_blank_lines_and_empty_values_are_ignored(self):
        self.write("# note\n\nGEMINI_API_KEY=\nGROQ_API_KEY=real\n")
        env_keys.load_env_file(self.path)
        self.assertNotIn("GEMINI_API_KEY", os.environ)
        self.assertEqual(os.environ["GROQ_API_KEY"], "real")

    def test_a_variable_already_set_wins_over_the_file(self):
        os.environ["GEMINI_API_KEY"] = "from-terminal"
        self.write("GEMINI_API_KEY=from-file\n")
        env_keys.load_env_file(self.path)
        self.assertEqual(os.environ["GEMINI_API_KEY"], "from-terminal")

    def test_unknown_names_are_not_loaded(self):
        self.write("SOMETHING_ELSE=1\n")
        env_keys.load_env_file(self.path)
        self.assertNotIn("SOMETHING_ELSE", os.environ)

    def test_a_missing_file_is_fine(self):
        env_keys.load_env_file(Path(self.tmp.name) / "nope.env")

    def test_the_default_file_is_next_to_the_code_and_ignored_by_git(self):
        self.assertEqual(env_keys.ENV_FILE.name, ".env")
        gitignore = (Path(env_keys.__file__).parent / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", gitignore.splitlines())


if __name__ == "__main__":
    unittest.main()

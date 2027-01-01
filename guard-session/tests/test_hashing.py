import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from drift_engine.hashing import canonical_json, script_turns_sha256, sha256_file, sha256_json, sha256_text

REPO = Path(__file__).resolve().parents[1]


def load_validate_script():
    """tools/validate_script.py is a script, not a package module; load it by path."""
    spec = importlib.util.spec_from_file_location("validate_script", REPO / "tools" / "validate_script.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sha256_text_known_vectors():
    assert sha256_text("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_text("wörld") == hashlib.sha256("wörld".encode("utf-8")).hexdigest()


def test_sha256_text_rejects_non_strings():
    with pytest.raises(TypeError):
        sha256_text(b"bytes")


def test_canonical_json_ignores_key_order_and_whitespace():
    a = {"b": 1, "a": {"y": [1, 2], "x": "é"}}
    b = {"a": {"x": "é", "y": [1, 2]}, "b": 1}
    assert canonical_json(a) == canonical_json(b) == '{"a":{"x":"é","y":[1,2]},"b":1}'
    assert sha256_json(a) == sha256_json(b)
    assert sha256_json(a) != sha256_json({**a, "b": 2})


def test_sha256_file(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == sha256_text("abc")


@pytest.mark.parametrize(
    "texts",
    [["plain ascii", "second turn"], ["naïve café ☕", "日本語のターン", "quote \" and \\ backslash"], ["one"]],
)
def test_script_hash_is_the_one_validate_script_writes(texts):
    turns = [{"turn": i, "text": t, "intent": "x"} for i, t in enumerate(texts, start=1)]
    assert script_turns_sha256(turns) == load_validate_script().turns_sha256(turns)


@pytest.mark.parametrize("path", sorted((REPO / "scripts").glob("*.json")), ids=lambda p: p.name)
def test_script_hash_matches_every_script_in_the_repository(path):
    script = json.loads(path.read_text(encoding="utf-8"))
    assert script_turns_sha256(script["turns"]) == script["sha256"]

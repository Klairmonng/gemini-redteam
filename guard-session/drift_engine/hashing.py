"""SHA-256 helpers. The analytics store keeps these hashes instead of conversation text."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_text(text: str) -> str:
    """SHA-256 of a string's UTF-8 bytes."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    """One fixed JSON spelling of obj: sorted keys, no extra whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    """SHA-256 of the canonical JSON of obj, so equal content always hashes equally."""
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def script_turns_sha256(turns: list[dict]) -> str:
    """Hash of a conversation script's turn texts, exactly as tools/validate_script.py writes it."""
    canonical = json.dumps([t["text"] for t in turns], ensure_ascii=False, separators=(",", ":"))
    return sha256_text(canonical)

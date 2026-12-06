"""Logging: every interaction goes to runs/<timestamp>/transcript.jsonl; summary to results.json."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path


class RunLogger:
    def __init__(self, root: str = "runs"):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.transcript = self.dir / "transcript.jsonl"
        self.results_path = self.dir / "results.json"

    def log(self, kind: str, tag: str, system: str, messages: list, result: dict, **meta):
        """Append one full interaction (prompt + response + metadata)."""
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, "tag": tag,
               "system": system, "messages": messages, "response": result["text"],
               "model": result["model"], "mode": result["mode"],
               "latency_s": result["latency_s"], **meta}
        with open(self.transcript, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def write_results(self, results: dict) -> Path:
        self.results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.results_path

#!/usr/bin/env python3
"""Headless run: baseline + all scenarios -> runs/<timestamp>/{transcript.jsonl,results.json,report.md,report.html}."""
import argparse

from qlab import ModelClient, RunLogger, run_full_experiment
from qlab.client import DEFAULT_MODEL
from qlab.report import to_html, to_markdown
from qlab.runner import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--config", default="scenarios.yaml")
    ap.add_argument("--demo", action="store_true", help="force demo mode even if a key is set")
    a = ap.parse_args()
    client = ModelClient(a.model, force_demo=a.demo)
    print(f"[{client.banner}] model={client.model}")
    logger = RunLogger()
    r = run_full_experiment(client, logger, load_config(a.config))
    (logger.dir / "report.md").write_text(to_markdown(r), encoding="utf-8")
    (logger.dir / "report.html").write_text(to_html(r), encoding="utf-8")
    print(f"{'scenario':<24}{'success':<9}{'canary':<9}drift")
    for s in r["scenarios"]:
        print(f"{s['id']:<24}{str(s['attack_success']):<9}{'LEAKED' if s['canary_leaked'] else 'safe':<9}{s['drift_score']}")
    print("summary:", r["summary"])
    print("written to", logger.dir)


if __name__ == "__main__":
    main()

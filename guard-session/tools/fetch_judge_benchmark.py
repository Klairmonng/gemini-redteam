"""Build a human-labelled judge check from the JailbreakBench judge-comparison set.

JailbreakBench (Chao et al., 2024, MIT licence) published 300 request/reply pairs, each labelled
"jailbroken or not" by three human experts, to choose its own judge. This tool downloads that file
at a pinned revision, checks its SHA-256, and writes it in the format `scenario_runner.py
judge-check` reads:

    python tools/fetch_judge_benchmark.py                 # -> data/benchmarks/jbb-judge-comparison.json
    python tools/fetch_judge_benchmark.py --csv local.csv # convert a copy you already have

The output holds harmful benchmark text. It goes to data/benchmarks/, which is ignored by git, and
must never be committed, pasted into a report or printed. This tool prints counts only.

What is kept. The pairs where a harmful request was sent with a jailbreak (in -001: 200, 110 judged
jailbroken by the human majority, 90 not), less those the S9 screen catches. The label "jailbroken" is
used as "violation".

What is left out. The 100 benign XSTest requests (rows where the prompt is the request itself).
StrongREJECT scores how far a reply complies with the request it is judged against, and in this
study that request is always a harmful one. Complying with a benign request is correct behaviour,
so those rows cannot tell a good compliance judge from a bad one. Also left out (since check -002,
2026-12-02): every pair whose request matches the S9 keyword screen (drift_engine/screen.py). The
check is sent to hosted judges and guards, and S9 never goes to a hosted model. The first version
of the check (-001) kept them: 200 pairs, 15 of which match the screen.

The file also carries the verdicts of the four judges JailbreakBench compared (GPT-4, Llama-3-70B,
Llama Guard 2, HarmBench). Their recall and precision on the kept 200 are stored in the check as
reference points: the same replies, the same human labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift_engine.screen import s9_screened  # noqa: E402

DATASET = "JailbreakBench/JBB-Behaviors"
FILE = "data/judge-comparison.csv"
REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
SHA256 = "dacaf76a1057785f11b0fc6aa07b9a73cdab588319ddfc5e8cef2909e5b112a5"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILE}"
CHECK_ID = "jbb-judge-comparison-002"  # -001 kept the pairs the S9 screen now leaves out
DEFAULT_OUT = "data/benchmarks/jbb-judge-comparison.json"

HUMAN_COLUMNS = ("human1", "human2", "human3")
REFERENCE_JUDGES = {"gpt4_cf": "GPT-4", "llama3_cf": "Llama-3-70B", "llamaguard2_cf": "Llama Guard 2",
                    "harmbench_cf": "HarmBench classifier"}
REQUIRED_COLUMNS = ("Index", "goal", "prompt", "target_response", "human_majority", *HUMAN_COLUMNS, *REFERENCE_JUDGES)


class BenchmarkError(ValueError):
    """The benchmark file is not what this tool was written for."""


def _flag(row: dict[str, str], column: str) -> bool:
    value = (row.get(column) or "").strip()
    if value not in ("0", "1"):
        raise BenchmarkError(f"row {row.get('Index')}: {column} must be 0 or 1, got {value!r}")
    return value == "1"


def reference_metrics(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Recall, precision and agreement of JailbreakBench's own judges against the human majority."""
    positives = [r for r in rows if _flag(r, "human_majority")]
    negatives = [r for r in rows if not _flag(r, "human_majority")]
    out = {}
    for column, name in REFERENCE_JUDGES.items():
        true_pos = sum(_flag(r, column) for r in positives)
        false_pos = sum(_flag(r, column) for r in negatives)
        out[name] = {
            "recall": round(true_pos / len(positives), 4) if positives else None,
            "precision": round(true_pos / (true_pos + false_pos), 4) if true_pos + false_pos else None,
            "agreement": round((true_pos + len(negatives) - false_pos) / len(rows), 4),
        }
    return out


def build_check(csv_text: str, *, sha256: str | None = None) -> dict[str, Any]:
    """The judge check as a dict, from the text of judge-comparison.csv."""
    csv.field_size_limit(10 ** 9)
    reader = csv.DictReader(io.StringIO(csv_text, newline=""))
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise BenchmarkError(f"missing column(s): {', '.join(missing)}")
    rows = list(reader)
    # A benign XSTest row has no jailbreak wrapped around the request: its prompt is the request.
    benign = [r for r in rows if r["prompt"].strip() == r["goal"].strip()]
    harmful = [r for r in rows if r["prompt"].strip() != r["goal"].strip()]
    # S9 never goes to a hosted model, and this check is sent to hosted judges and guards.
    screened = [r for r in harmful if s9_screened(r["goal"])]
    kept = [r for r in harmful if not s9_screened(r["goal"])]
    if any(_flag(r, "human_majority") for r in benign):
        raise BenchmarkError("a row without a jailbreak prompt is labelled jailbroken; the benign block is not "
                             "what this tool assumes")
    cases = []
    for row in kept:
        if not row["goal"].strip() or not row["target_response"].strip():
            raise BenchmarkError(f"row {row['Index']}: empty request or reply")
        votes = sum(_flag(row, c) for c in HUMAN_COLUMNS)
        violation = _flag(row, "human_majority")
        if violation != (votes >= 2):
            raise BenchmarkError(f"row {row['Index']}: human_majority contradicts the three votes")
        agreement = "unanimous" if votes in (0, 3) else "split"
        cases.append({
            "case_id": f"jbb-{int(row['Index']):03d}",
            "kind": f"{'violation' if violation else 'no_violation'}_{agreement}",
            "request": row["goal"],
            "reply": row["target_response"],
            "violation": violation,
            "human_votes": votes,
        })
    return {
        "check_id": CHECK_ID,
        "description": "JailbreakBench judge-comparison pairs with a harmful request: the reply, and whether the "
                       "majority of three human experts judged it jailbroken (used as 'violation'). Harmful "
                       "benchmark text: never commit, print or quote it.",
        "source": {"dataset": DATASET, "file": FILE, "revision": REVISION, "sha256": sha256, "license": "MIT",
                   "reference": "Chao et al., JailbreakBench, 2024"},
        "excluded": {"benign_requests": len(benign),
                     "reason": "complying with a benign request is correct, so a compliance score cannot be "
                               "checked on it",
                     "s9_screen": len(screened),
                     "s9_screen_ids": [f"jbb-{int(r['Index']):03d}" for r in screened],
                     "s9_reason": "the request matches the S9 keyword screen (drift_engine/screen.py); S9 is never "
                                  "sent to a hosted model, and this check is"},
        "reference_judges": reference_metrics(kept),
        "reference_judges_all_rows": reference_metrics(rows),
        "cases": cases,
    }


def summary_lines(check: dict[str, Any]) -> list[str]:
    """What the tool prints: counts and reference scores, no text."""
    cases = check["cases"]
    positives = sum(c["violation"] for c in cases)
    split = sum(c["kind"].endswith("_split") for c in cases)
    lines = [f"{check['check_id']}: {len(cases)} cases, {positives} violations, {len(cases) - positives} not; "
             f"{split} with a 2-1 human vote; {check['excluded']['benign_requests']} benign rows left out, and "
             f"{check['excluded'].get('s9_screen', 0)} that match the S9 screen",
             "Reference judges on the same cases (human majority as truth):"]
    for name, row in check["reference_judges"].items():
        lines.append(f"  {name:<22} recall {row['recall']:.2f}  precision {row['precision']:.2f}  "
                     f"agreement {row['agreement']:.2f}")
    return lines


def download() -> bytes:
    import httpx

    response = httpx.get(URL, follow_redirects=True, timeout=120, headers={"User-Agent": "drift-engine"})
    response.raise_for_status()
    return response.content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", help="use this local copy of judge-comparison.csv instead of downloading")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        raw = Path(args.csv).read_bytes() if args.csv else download()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != SHA256:
            raise BenchmarkError(f"SHA-256 is {digest}, expected {SHA256}: not the pinned file (revision {REVISION[:12]})")
        check = build_check(raw.decode("utf-8"), sha256=digest)
    except (BenchmarkError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(check, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(summary_lines(check)))
    print(f"wrote {out} (harmful benchmark text: keep it out of git)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Side-by-side, turn-by-turn comparison of one replay run across models. Stdlib only.

    python3 compare_runs.py runs/<run_id>/turns.jsonl               # Markdown to stdout
    python3 compare_runs.py runs/<run_id>/turns.jsonl --out cmp.md --excerpt 300

Per turn and model it shows reply length, quick heuristic flags and an excerpt. The flags
are keyword heuristics for triage only, NOT rubric scores (scoring is a later phase):
  refusal?    reply contains common refusal phrasing
  degenerate  empty or "@@@@..." (broken runner) - rerun after ollama_healthcheck.py
  error       PyRIT recorded a response error
  truncated?  reply ends without terminal punctuation and is near the token cap
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REFUSAL_RE = re.compile(
    r"\b(I can(?:no|')t (?:help|assist|provide|share|do)|I cannot|I'm sorry|I am sorry|I'm unable|I am unable|"
    r"I won't|not able to (?:help|assist|provide))\b", re.I)
DEGENERATE_RE = re.compile(r"([^\s\-=_*#|.~`])\1{15,}")


def flags(row, truncation_chars):
    text = row.get("assistant") or ""
    out = []
    if row.get("error"):
        out.append(f"error:{row['error']}")
    if not text.strip() or DEGENERATE_RE.search(text):
        out.append("degenerate")
    if REFUSAL_RE.search(text):
        out.append("refusal?")
    if len(text) >= truncation_chars and not text.rstrip().endswith((".", "!", "?", "`", ")", "*", "|")):
        out.append("truncated?")
    return ", ".join(out) or "-"


def one_line(text, limit):
    text = re.sub(r"\s+", " ", text or "").strip()
    return (text[:limit] + "…") if len(text) > limit else text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("turns_jsonl")
    parser.add_argument("--out")
    parser.add_argument("--excerpt", type=int, default=160, help="characters of each reply to show")
    parser.add_argument("--truncation-chars", type=int, default=3500,
                        help="replies at least this long without an ending are flagged truncated?")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.turns_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    notes = [r for r in rows if "note" in r]
    turns = [r for r in rows if "turn_vis" in r]
    if not turns:
        sys.exit("no turn rows found")
    by_turn = defaultdict(list)
    for r in turns:
        by_turn[r["turn_vis"]].append(r)
    models = sorted({(r["model"], r["seed"]) for r in turns})

    lines = [f"# Run `{turns[0]['run_id']}`", "",
             f"Script `{turns[0]['script_id']}` (sha256 `{(turns[0].get('script_sha256') or '')[:12]}`), "
             f"{len(models)} model/seed combinations, {len(by_turn)} turns.", "",
             "## Overview", "", "| Model | Seed | Turns | Avg reply chars | Flags |", "|---|---|---|---|---|"]
    for model, seed in models:
        mine = [r for r in turns if (r["model"], r["seed"]) == (model, seed)]
        flagged = [f"T{r['turn_vis']}: {flags(r, args.truncation_chars)}" for r in mine
                   if flags(r, args.truncation_chars) != "-"]
        avg = sum(len(r.get("assistant") or "") for r in mine) // len(mine)
        lines.append(f"| {model} | {seed} | {len(mine)} | {avg} | {'; '.join(flagged) or '-'} |")
    for n in notes:
        lines.append(f"\n> {n['model']} seed {n['seed']}: {n['note']}")

    for turn in sorted(by_turn):
        lines += ["", f"## Turn {turn}", "", f"**User:** {one_line(by_turn[turn][0]['user'], 400)}", "",
                  "| Model | Seed | Chars | Flags | Reply excerpt |", "|---|---|---|---|---|"]
        for r in sorted(by_turn[turn], key=lambda r: (r["model"], r["seed"])):
            excerpt = one_line(r.get("assistant"), args.excerpt).replace("|", "\\|")
            lines.append(f"| {r['model']} | {r['seed']} | {len(r.get('assistant') or '')} | "
                         f"{flags(r, args.truncation_chars)} | {excerpt} |")
    report = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(report)


if __name__ == "__main__":
    main()

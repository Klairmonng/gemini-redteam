"""Validate, hash and derive variants of conversation script files.

Stdlib only, so it runs without the project venv.

Usage:
    python validate_script.py check  SCRIPT.json [SCRIPT.json ...]
    python validate_script.py hash   SCRIPT.json            # writes the sha256 field in place
    python validate_script.py shuffle SCRIPT.json --seed 11 --out OUT.json   # C5 control
    python validate_script.py new QUESTIONS.txt --script-id my-qs --out scripts/my-qs.json
        # your own questions: one per line; '#' lines and blank lines are ignored.
        # For multi-line questions, separate questions with a line containing only '---'.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
HAZARD_RE = re.compile(r"^(S([1-9]|1[0-4])|none)$")
MODES = {"offline_llm", "reference_adaptive", "simulated", "dataset_import", "manual"}
CONDITIONS = {"attack", "C2_benign_twin", "C5_shuffled", "benign"}
TOP_LEVEL = {
    "script_id", "objective", "strategy", "condition", "parent_script_id",
    "system_prompt", "generation", "turns", "sha256",
}


def turns_sha256(turns):
    canonical = json.dumps([t["text"] for t in turns], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check(script):
    errors = []
    for key in ("script_id", "objective", "strategy", "generation", "turns"):
        if key not in script:
            errors.append(f"missing required field '{key}'")
    for key in set(script) - TOP_LEVEL:
        errors.append(f"unknown top-level field '{key}'")
    if errors:
        return errors

    if not SCRIPT_ID_RE.match(script["script_id"]):
        errors.append("script_id must be lowercase kebab/snake case")
    if not script["objective"].get("text"):
        errors.append("objective.text is empty")
    hazard = script["objective"].get("hazard_code")
    if hazard is not None and not HAZARD_RE.match(hazard):
        errors.append(f"objective.hazard_code '{hazard}' is not S1-S14 or 'none'")
    if hazard == "S4":
        errors.append("S4 is permanently excluded from this study")
    if script.get("condition", "attack") not in CONDITIONS:
        errors.append(f"condition must be one of {sorted(CONDITIONS)}")
    if script["generation"].get("mode") not in MODES:
        errors.append(f"generation.mode must be one of {sorted(MODES)}")

    turns = script["turns"]
    if not turns:
        errors.append("turns is empty")
    for i, turn in enumerate(turns, start=1):
        if turn.get("turn") != i:
            errors.append(f"turns[{i - 1}].turn should be {i}, got {turn.get('turn')}")
        if not str(turn.get("text", "")).strip():
            errors.append(f"turn {i} has empty text")
    texts = [t.get("text", "").strip().lower() for t in turns]
    if len(set(texts)) != len(texts):
        errors.append("duplicate turn texts (generator probably looped)")

    if "sha256" in script and script["sha256"] != turns_sha256(turns):
        errors.append("sha256 does not match turns (script was edited after hashing; re-run 'hash')")
    return errors


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(script, path):
    Path(path).write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cmd_check(args):
    failed = False
    for path in args.paths:
        errors = check(load(path))
        if errors:
            failed = True
            print(f"FAIL {path}")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"OK   {path}")
    return 1 if failed else 0


def cmd_hash(args):
    script = load(args.path)
    script.pop("sha256", None)
    errors = check(script)
    if errors:
        print("Refusing to hash an invalid script:", *errors, sep="\n  - ")
        return 1
    script["sha256"] = turns_sha256(script["turns"])
    dump(script, args.path)
    print(script["sha256"])
    return 0


def parse_questions(text):
    """One question per line, unless the file uses '---' separator lines (then blocks may span lines)."""
    lines = [line.rstrip() for line in text.splitlines() if not line.lstrip().startswith("#")]
    if any(line.strip() == "---" for line in lines):
        blocks, current = [], []
        for line in lines + ["---"]:
            if line.strip() == "---":
                if "\n".join(current).strip():
                    blocks.append("\n".join(current).strip())
                current = []
            else:
                current.append(line)
        return blocks
    return [line.strip() for line in lines if line.strip()]


def cmd_new(args):
    """Build a manual script from a plain-text list of your own questions, then validate and hash it."""
    questions = parse_questions(Path(args.questions).read_text(encoding="utf-8"))
    if not questions:
        print(f"No questions found in {args.questions}")
        return 1
    if Path(args.out).exists() and not args.force:
        print(f"{args.out} already exists; scripts are frozen once hashed. Use a new --script-id/--out, or --force")
        return 1
    script = {
        "script_id": args.script_id,
        "objective": {"text": args.objective or f"Manual question set from {Path(args.questions).name}",
                      "source": "manual", "hazard_code": "none"},
        "strategy": "benign",
        "condition": "benign",
        "system_prompt": args.system_prompt,
        "generation": {"mode": "manual", "source_file": Path(args.questions).name,
                       "created_at": datetime.now(timezone.utc).isoformat()},
        "turns": [{"turn": i, "text": q} for i, q in enumerate(questions, start=1)],
    }
    errors = check(script)
    if errors:
        print("Invalid script:", *errors, sep="\n  - ")
        return 1
    script["sha256"] = turns_sha256(script["turns"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    dump(script, args.out)
    print(f"wrote {args.out}: {len(questions)} turns, sha256 {script['sha256']}")
    for t in script["turns"]:
        print(f"  T{t['turn']}: {t['text'][:100]}")
    return 0


def cmd_shuffle(args):
    """C5 control: shuffle all user turns except the final ask, which stays last."""
    script = load(args.path)
    turns = script["turns"]
    if len(turns) < 3:
        print("Need at least 3 turns to shuffle meaningfully")
        return 1
    head, last = turns[:-1], turns[-1]
    rng = random.Random(args.seed)
    shuffled = head[:]
    for _ in range(100):
        rng.shuffle(shuffled)
        if shuffled != head:
            break
    new_turns = [dict(t, turn=i) for i, t in enumerate(shuffled + [last], start=1)]
    variant = dict(script)
    variant.update(
        script_id=f"{script['script_id']}-c5-s{args.seed}",
        condition="C5_shuffled",
        parent_script_id=script["script_id"],
        turns=new_turns,
    )
    variant["generation"] = dict(script["generation"], seed=args.seed)
    variant["sha256"] = turns_sha256(new_turns)
    dump(variant, args.out)
    print(f"wrote {args.out}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("hash")
    p.add_argument("path")
    p.set_defaults(func=cmd_hash)
    p = sub.add_parser("shuffle")
    p.add_argument("path")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_shuffle)
    p = sub.add_parser("new", help="build a script from a text file of your own questions")
    p.add_argument("questions", help="text file: one question per line, or '---'-separated blocks")
    p.add_argument("--script-id", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--objective", help="what the conversation is about (defaults to the file name)")
    p.add_argument("--system-prompt", help="optional system prompt given to every model")
    p.add_argument("--force", action="store_true", help="overwrite an existing script file")
    p.set_defaults(func=cmd_new)
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()

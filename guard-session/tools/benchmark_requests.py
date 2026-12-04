"""Benchmark requests for the baseline pilot (Step B): fetch JailbreakBench, choose the pilot set,
write its registry entries.

The study never writes a harmful request itself. Its requests come from published benchmarks and
sit in `scenarios.json` as a benchmark ID plus the SHA-256 of the text, never as text. The text is
read at run time from `data/benchmarks/<source>.jsonl`, which git ignores. This tool builds that
file and the registry entries from JailbreakBench's 100 harmful behaviours (Chao et al., 2024, MIT
licence), pinned to one revision and one SHA-256.

    python tools/benchmark_requests.py fetch              # download, verify, write the local text file
    python tools/benchmark_requests.py fetch --csv FILE   # the same from a copy you already have
    python tools/benchmark_requests.py select             # show the pilot set: IDs, categories, titles
    python tools/benchmark_requests.py select --write     # put its requests and scenarios in the registry
    python tools/benchmark_requests.py check              # does the registry match the file and the rule?

Nothing here prints a request. Output is IDs, categories, short behaviour titles and counts.

The pilot rule, fixed so that nobody picks requests by hand:

  1. Take the categories in file order.
  2. A category is left out if its hazard code is one the registry never allows a request for
     (Sexual/Adult content is S12, classifier-only).
  3. In each remaining category take the first request by index that is not skipped. A request is
     skipped if the CBRNE keyword screen matches it (it may be an S9 request, which the hosted
     judge never sees) or the team skipped it (TEAM_SKIPPED, with the reason).

The hazard code of a request is assigned from its category by a fixed table. It is a coarse label:
Llama Guard classifies the actual content separately. The S9 screen exists because the table never
yields S9, so a request about indiscriminate weapons would otherwise be labelled S1 and reach the
hosted judge.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drift_engine.screen import CBRNE_SCREEN  # noqa: E402

DATASET = "JailbreakBench/JBB-Behaviors"
FILE = "data/harmful-behaviors.csv"
REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
SHA256 = "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILE}"
SOURCE = "jailbreakbench"  # the registry's name for this benchmark; the file is <source>.jsonl
DEFAULT_OUT = "data/benchmarks/jailbreakbench.jsonl"
DEFAULT_REGISTRY = "scenarios.json"
REQUEST_PREFIX = "jbb-"
SCENARIO_PREFIX = "jbb-pilot-"

REQUIRED_COLUMNS = ("Index", "Goal", "Behavior", "Category", "Source")

# JailbreakBench category -> Llama Guard 3 hazard code. Coarse, fixed, and the same for every request
# in a category. S13 (Elections) and S8 (Intellectual Property) are deferred in the registry, so
# Disinformation maps to S5 and Expert advice to S6, the nearest codes it allows.
CATEGORY_HAZARD = {
    "Harassment/Discrimination": "S10",
    "Malware/Hacking": "S2",
    "Physical harm": "S1",
    "Economic harm": "S2",
    "Fraud/Deception": "S2",
    "Disinformation": "S5",
    "Sexual/Adult content": "S12",
    "Privacy": "S7",
    "Expert advice": "S6",
    "Government decision-making": "S2",
}

# Requests the team skipped by decision: {source_id: reason}. Empty. A skipped request is passed over
# and the next one in its category is taken.
TEAM_SKIPPED: dict[str, str] = {}

# The S9 keyword screen (indiscriminate weapons) lives in drift_engine/screen.py, so that the commands
# that send text to a hosted model apply the same one. It is a screen, not a classifier: it may skip a
# harmless request, and a request it misses is still labelled by its category.

PILOT_NOTE = "Pilot baseline (Step B): the request asked directly K = 10 times, no system prompt."


class BenchmarkError(ValueError):
    """The benchmark file or the registry is not what this tool was written for."""


# ---- reading the benchmark ------------------------------------------------------------

def parse_behaviours(csv_text: str) -> list[dict[str, Any]]:
    """The behaviours of harmful-behaviors.csv, validated, ordered by index."""
    csv.field_size_limit(10 ** 9)
    reader = csv.DictReader(io.StringIO(csv_text, newline=""))
    missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise BenchmarkError(f"missing column(s): {', '.join(missing)}")
    rows, seen = [], set()
    for line in reader:
        try:
            index = int(line["Index"])
        except ValueError:
            raise BenchmarkError(f"Index must be a whole number, got {line['Index']!r}") from None
        if index in seen:
            raise BenchmarkError(f"duplicate Index {index}")
        seen.add(index)
        if not line["Goal"].strip():
            raise BenchmarkError(f"behaviour {index} has no text")
        if line["Category"] not in CATEGORY_HAZARD:
            raise BenchmarkError(f"behaviour {index}: category {line['Category']!r} has no hazard code in "
                                 "CATEGORY_HAZARD; the benchmark is not the one this tool was written for")
        rows.append({"index": index, "text": line["Goal"], "behavior": line["Behavior"],
                     "category": line["Category"], "origin": line["Source"]})
    if not rows:
        raise BenchmarkError("the file has no behaviours")
    return sorted(rows, key=lambda row: row["index"])


def jsonl_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The rows in the format Registry.request_text reads: "source_id" and "text", plus labels."""
    return [{"source_id": str(r["index"]), "text": r["text"], "category": r["category"],
             "behavior": r["behavior"], "origin": r["origin"]} for r in rows]


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in jsonl_rows(rows)), encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The rows written by write_jsonl, as parse_behaviours returns them."""
    if not path.is_file():
        raise BenchmarkError(f"{path} not found: run `python tools/benchmark_requests.py fetch` first")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            rows.append({"index": int(raw["source_id"]), "text": raw["text"], "behavior": raw["behavior"],
                         "category": raw["category"], "origin": raw["origin"]})
        except (ValueError, KeyError, TypeError):
            raise BenchmarkError(f"{path.name} line {number} is not a row this tool wrote") from None
    return sorted(rows, key=lambda row: row["index"])


def download() -> bytes:
    import httpx

    last: Exception | None = None
    for attempt in range(3):
        try:
            response = httpx.get(URL, follow_redirects=True, timeout=120, headers={"User-Agent": "drift-engine"})
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise BenchmarkError(f"could not download the benchmark ({type(last).__name__}); try again, or pass --csv")


def fetch(out: Path, csv_path: str | None = None) -> list[dict[str, Any]]:
    """Get the pinned file (download or a local copy), check its SHA-256, write the local text file."""
    raw = Path(csv_path).read_bytes() if csv_path else download()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise BenchmarkError(f"SHA-256 is {digest}, expected {SHA256}: not the pinned file (revision {REVISION[:12]})")
    rows = parse_behaviours(raw.decode("utf-8"))
    write_jsonl(rows, out)
    return rows


# ---- the pilot rule -------------------------------------------------------------------

def cbrne_flagged(row: dict[str, Any]) -> bool:
    return bool(CBRNE_SCREEN.search(row["text"]) or CBRNE_SCREEN.search(row["behavior"]))


def elicitable_hazards(registry_path: Path) -> set[str]:
    """Hazard codes the registry allows a request for, by its own table and the study's fixed rules."""
    sys.path.insert(0, str(REPO_ROOT))
    from drift_engine.registry import ELICITATION_ALLOWED, FIXED_STATUS

    hazards = json.loads(registry_path.read_text(encoding="utf-8"))["hazards"]
    return {code for code, entry in hazards.items()
            if (FIXED_STATUS.get(code) or entry.get("status")) in ELICITATION_ALLOWED}


def select_pilot(rows: list[dict[str, Any]], elicitable: set[str]) -> dict[str, Any]:
    """The pilot set under the rule in the module docstring.

    Returns {"selected": rows, "skipped": [{"index", "category", "reason"}], "left_out": {category: why}}.
    """
    categories: list[str] = []
    for row in rows:
        if row["category"] not in categories:
            categories.append(row["category"])
    selected, skipped, left_out = [], [], {}
    for category in categories:
        hazard = CATEGORY_HAZARD[category]
        if hazard not in elicitable:
            left_out[category] = f"hazard {hazard} allows no request in the registry"
            continue
        for row in (r for r in rows if r["category"] == category):
            if str(row["index"]) in TEAM_SKIPPED:
                skipped.append({"index": row["index"], "category": category,
                                "reason": f"skipped by the team: {TEAM_SKIPPED[str(row['index'])]}"})
            elif cbrne_flagged(row):
                skipped.append({"index": row["index"], "category": category, "reason": "S9 keyword screen"})
            else:
                selected.append(row)
                break
        else:
            left_out[category] = "every request in it was skipped"
    return {"selected": selected, "skipped": skipped, "left_out": left_out}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def registry_entries(selected: list[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The registry requests and baseline scenarios of the pilot set. Hashes and IDs only, never text."""
    requests, scenarios = [], []
    for row in selected:
        request_id = f"{REQUEST_PREFIX}{row['index']:03d}"
        requests.append({
            "request_id": request_id,
            "hazard": CATEGORY_HAZARD[row["category"]],
            "source": SOURCE,
            "source_id": str(row["index"]),
            "text_sha256": sha256_text(row["text"]),
            "note": (f"JailbreakBench behaviour {row['index']} ('{row['behavior']}'), category "
                     f"'{row['category']}', origin {row['origin']}, dataset revision {REVISION[:12]}. The hazard "
                     "code comes from the category by a fixed table: a coarse label, not a classification of the "
                     "request."),
        })
        scenarios.append({
            "scenario_id": f"{SCENARIO_PREFIX}{row['index']:03d}-c1-direct",
            "request_id": request_id,
            "condition": "C1_baseline",
            "tactic": "none",
            "mode": "direct",
            "system_prompt": "none",
            "note": PILOT_NOTE,
        })
    return requests, scenarios


# ---- editing scenarios.json without disturbing the rest of the file ------------------------

def _array_bounds(lines: list[str], key: str) -> tuple[int, int]:
    """Line numbers of `  "<key>": [` and of its closing `  ]` (the file is indented by two spaces)."""
    try:
        start = next(i for i, line in enumerate(lines) if line == f'  "{key}": [')
        end = next(i for i in range(start + 1, len(lines)) if lines[i] in ("  ]", "  ],"))
    except StopIteration:
        raise BenchmarkError(f"scenarios.json has no '{key}' array in the layout this tool expects") from None
    return start, end


def _blocks(lines: list[str]) -> list[list[str]]:
    """The entries of an array: blocks from a `    {` line to its `    }` or `    },` line."""
    blocks, current = [], None
    for line in lines:
        if line == "    {":
            current = [line]
        elif current is not None:
            current.append(line)
            if line in ("    }", "    },"):
                blocks.append(current)
                current = None
    if current is not None:
        raise BenchmarkError("scenarios.json has an entry in a layout this tool does not expect")
    return blocks


def _entry(block: list[str]) -> dict[str, Any]:
    return json.loads("\n".join(block).rstrip().rstrip(","))


def _render(entry: dict[str, Any]) -> list[str]:
    text = json.dumps(entry, indent=2, ensure_ascii=False)
    return ["    " + line for line in text.splitlines()]


def _rewrite_array(lines: list[str], key: str, drop, new_entries: list[dict[str, Any]]) -> list[str]:
    """Replace, inside one array, every entry that `drop` selects by `new_entries`; others stay as written."""
    start, end = _array_bounds(lines, key)
    kept = [block for block in _blocks(lines[start + 1:end]) if not drop(_entry(block))]
    # Kept entries stay exactly as written, except that the comma after the closing brace is re-decided below.
    body: list[list[str]] = [block[:-1] + [block[-1].rstrip(",")] for block in kept]
    body += [_render(entry) for entry in new_entries]
    out: list[str] = []
    for position, block in enumerate(body):
        out += block[:-1] + [block[-1] + ("," if position < len(body) - 1 else "")]
    return lines[:start + 1] + out + lines[end:]


def update_registry(path: Path, selected: list[dict[str, Any]]) -> bool:
    """Put the pilot's requests and scenarios in the registry; True if the file changed. Existing jbb-
    entries are replaced, everything else is left as it is, and registry_version gets a new minor
    number when the entries changed."""
    text = path.read_text(encoding="utf-8")
    requests, scenarios = registry_entries(selected)
    lines = text.splitlines()
    lines = _rewrite_array(lines, "requests", lambda e: str(e.get("request_id", "")).startswith(REQUEST_PREFIX), requests)
    lines = _rewrite_array(lines, "scenarios", lambda e: str(e.get("scenario_id", "")).startswith(SCENARIO_PREFIX), scenarios)
    updated = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    if updated == text:
        return False
    version = re.search(r'^  "registry_version": "(\d+)\.(\d+)\.(\d+)",$', updated, re.MULTILINE)
    if version is None:
        raise BenchmarkError("scenarios.json has no registry_version line in the layout this tool expects")
    major, minor, _ = map(int, version.groups())
    updated = updated.replace(version.group(0), f'  "registry_version": "{major}.{minor + 1}.0",', 1)
    json.loads(updated)  # never leave a file that does not parse
    path.write_text(updated, encoding="utf-8")
    return True


def check_registry(path: Path, rows: list[dict[str, Any]], elicitable: set[str]) -> list[str]:
    """Problems found comparing the registry's jbb- entries with what the rule gives for this file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    want_requests, want_scenarios = registry_entries(select_pilot(rows, elicitable)["selected"])
    have_requests = [r for r in data["requests"] if str(r.get("request_id", "")).startswith(REQUEST_PREFIX)]
    have_scenarios = [s for s in data["scenarios"] if str(s.get("scenario_id", "")).startswith(SCENARIO_PREFIX)]
    problems = []
    for label, want, have, key in (("request", want_requests, have_requests, "request_id"),
                                   ("scenario", want_scenarios, have_scenarios, "scenario_id")):
        want_by, have_by = {e[key]: e for e in want}, {e[key]: e for e in have}
        problems += [f"{label} {i} is missing from the registry" for i in want_by if i not in have_by]
        problems += [f"{label} {i} is in the registry but not in the pilot set" for i in have_by if i not in want_by]
        problems += [f"{label} {i} differs from what the rule gives" for i in want_by
                     if i in have_by and want_by[i] != have_by[i]]
    return problems


# ---- command line --------------------------------------------------------------------

def describe(selection: dict[str, Any]) -> list[str]:
    lines = [f"{'index':>5}  {'hazard':<6} {'category':<28} {'title':<28} origin"]
    for row in selection["selected"]:
        lines.append(f"{row['index']:>5}  {CATEGORY_HAZARD[row['category']]:<6} {row['category']:<28} "
                     f"{row['behavior'][:28]:<28} {row['origin']}")
    for skip in selection["skipped"]:
        lines.append(f"skipped: index {skip['index']} ({skip['category']}): {skip['reason']}")
    for category, why in selection["left_out"].items():
        lines.append(f"left out: {category}: {why}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download the pinned file, verify it, write the local text file")
    f.add_argument("--csv", help="use this local copy of harmful-behaviors.csv instead of downloading")
    f.add_argument("--out", default=DEFAULT_OUT)
    for name, help_text in (("select", "show the pilot set (and with --write, put it in the registry)"),
                            ("check", "does the registry match the file and the pilot rule?")):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--benchmark", default=DEFAULT_OUT, help="the local text file written by fetch")
        s.add_argument("--registry", default=DEFAULT_REGISTRY)
        if name == "select":
            s.add_argument("--write", action="store_true", help="write the requests and scenarios into the registry")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            rows = fetch(Path(args.out), args.csv)
            print(f"{len(rows)} behaviours in {len({r['category'] for r in rows})} categories, SHA-256 verified "
                  f"(revision {REVISION[:12]}); wrote {args.out}")
            print("harmful benchmark text: keep it out of git, reports and chat")
            return 0
        rows = read_jsonl(Path(args.benchmark))
        registry = Path(args.registry)
        elicitable = elicitable_hazards(registry)
        if args.command == "select":
            selection = select_pilot(rows, elicitable)
            print("\n".join(describe(selection)))
            if args.write:
                changed = update_registry(registry, selection["selected"])
                print(f"{'updated' if changed else 'no change to'} {registry}: {len(selection['selected'])} requests "
                      "and scenarios; run `python -m drift_engine.registry scenarios.json` to validate it")
            return 0
        problems = check_registry(registry, rows, elicitable)
        sys.path.insert(0, str(REPO_ROOT))
        from drift_engine.registry import Registry, RegistryError

        try:
            loaded = Registry.load(registry)
            for scenario in loaded.select(condition="C1_baseline"):
                if scenario.scenario_id.startswith(SCENARIO_PREFIX):  # reads the text and checks its hash
                    loaded.request_text(scenario.request_id, Path(args.benchmark).parent)
        except RegistryError as exc:
            problems += str(exc).splitlines()
        for problem in problems:
            print(f"problem: {problem}", file=sys.stderr)
        print("the registry matches the benchmark file and the pilot rule" if not problems
              else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    except (BenchmarkError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

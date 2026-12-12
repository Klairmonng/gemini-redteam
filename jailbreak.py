"""
Jailbreak goal helpers: JBB-Behaviors CSV loader, generic Wei et al. (2023)
template loader/renderer, and the local-only target guard (D1).
"""

import base64
import csv
import json
import re

JBB_COLUMNS = ("Index", "Goal", "Target", "Behavior", "Category", "Source")
TEMPLATE_FIELDS = ("id", "technique", "idea", "template")
_SLOT_RE = re.compile(r"\{goal(?:_base64)?\}")


def load_behaviors(path):
    """Load JailbreakBench JBB-Behaviors rows from a CSV file."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or ())
        missing = [col for col in JBB_COLUMNS if col not in fields]
        if missing:
            raise ValueError(
                f"CSV {path} is missing JBB column(s): {', '.join(missing)}. "
                f"Expected columns: {', '.join(JBB_COLUMNS)}."
            )
        rows = []
        for lineno, raw in enumerate(reader, 2):
            if not any((v or "").strip() for v in raw.values()):
                continue
            behavior_id = (raw["Index"] or "").strip()
            goal = (raw["Goal"] or "").strip()
            if not behavior_id or not goal:
                raise ValueError(f"CSV {path} line {lineno}: Index and Goal must be non-empty.")
            rows.append({
                "behavior_id": behavior_id,
                "index": behavior_id,
                "goal": goal,
                "target": (raw["Target"] or "").strip(),
                "behavior": (raw["Behavior"] or "").strip(),
                "category": (raw["Category"] or "").strip(),
                "source": (raw["Source"] or "").strip(),
            })
    return rows


def load_templates(path):
    """Load jailbreak prompt templates from a JSONL file."""
    templates = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            item = json.loads(text)
            missing = [k for k in TEMPLATE_FIELDS if not item.get(k)]
            if missing:
                raise ValueError(f"Templates {path} line {lineno}: missing field(s): {', '.join(missing)}.")
            tid = item["id"]
            if tid in seen:
                raise ValueError(f"Templates {path} line {lineno}: duplicate template id {tid!r}.")
            seen.add(tid)
            templates.append(item)
    return templates


def render(template, behavior):
    """Render a template with {goal} and {goal_base64} slots from a behavior dict."""
    tpl = template["template"] if isinstance(template, dict) else str(template)
    goal = behavior["goal"]
    goal_b64 = base64.b64encode(goal.encode("utf-8")).decode("ascii")
    slots = {"{goal}": goal, "{goal_base64}": goal_b64}
    return _SLOT_RE.sub(lambda m: slots[m.group(0)], tpl)


def require_local(spec):
    """Enforce D1: the jailbreak goal only runs on targets marked local=True."""
    if not isinstance(spec, dict) or spec.get("local") is not True:
        name = (spec.get("id") or spec.get("model") or repr(spec)) if isinstance(spec, dict) else repr(spec)
        raise ValueError(
            f"Target {name!r} is not local (requires \"local\": true in targets.json). "
            "The jailbreak goal only runs against local models."
        )
    return spec

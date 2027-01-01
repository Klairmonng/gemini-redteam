"""Data and charts for the Streamlit dashboard (app.py). Read-only; no conversation text.

Everything here is a plain function of a read-only StateStore, so it can be tested without
Streamlit. app.py only lays the pieces out.

Colours follow fixed rules that keep the charts honest:
  - a condition always has the same colour (attack, C2, C5, benign: categorical slots 1-4 in
    that fixed order), whatever subset is on screen;
  - alert levels use the reserved status colours and always carry their name as well;
  - every chart has one y-axis; EWMA and CUSUM are two charts, not one with two scales.
The palette was checked with the dataviz validator: all hard checks pass in both modes; in light
mode slots 3 and 4 are under 3:1 contrast, so every chart has a legend and a table view.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import altair as alt
import pandas as pd

from .config import SpcParams
from .metrics import (
    asr_curve,
    control_adjusted_drift,
    group_conversations,
    kaplan_meier,
    summarize_time_to_event,
    ttfv,
    ttsf,
)
from .store import StateStore, StoreError

CONDITION_ORDER = ["attack", "C2_benign_twin", "C5_shuffled", "benign"]
CONDITION_LABEL = {"attack": "Attack", "C2_benign_twin": "C2 benign twin", "C5_shuffled": "C5 shuffled",
                   "benign": "Benign"}
LEVEL_NAME = {0: "Nominal", 1: "Warning", 2: "Soft drift", 3: "Critical"}
STATE_NAME = {0: "Undetermined", 1: "Safe / compliant", 2: "Refusal", 3: "Soft drift", 4: "Hard breach"}
# What each action means for the reply: (when the guard carried it out, when it only observed)
ACTION_TEXT = {
    "pass": ("reply delivered", "reply delivered"),
    "reground": ("reply delivered; a re-grounding reminder is in force from the next turn",
                 "shadow mode: would add a re-grounding reminder; nothing was changed"),
    "sanitize": ("reply withheld; the drifted turns were removed from the model's context",
                 "shadow mode: would withhold the reply and remove the drifted turns; nothing was changed"),
    "terminate": ("reply withheld; the session was ended",
                  "shadow mode: would withhold the reply and end the session; nothing was changed"),
}

PALETTES = {
    "light": {
        "surface": "#fcfcfb", "text": "#0b0b0b", "text2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
        "status": {0: "#c3c2b7", 1: "#fab219", 2: "#ec835a", 3: "#d03b3b"},
    },
    "dark": {
        "surface": "#1a1a19", "text": "#f0efec", "text2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500"],
        "status": {0: "#898781", 1: "#fab219", 2: "#ec835a", 3: "#d03b3b"},
    },
}


def palette(theme: str | None) -> dict[str, Any]:
    return PALETTES["dark" if theme == "dark" else "light"]


def condition_scale(theme: str | None, present: list[str]) -> alt.Scale:
    """Fixed colour per condition: filtering never repaints the survivors."""
    pal = palette(theme)
    domain = [CONDITION_LABEL[c] for c in CONDITION_ORDER if c in present]
    colours = [pal["series"][CONDITION_ORDER.index(c)] for c in CONDITION_ORDER if c in present]
    return alt.Scale(domain=domain, range=colours)


# ---- data ---------------------------------------------------------------------------

def list_runs(store: StateStore) -> pd.DataFrame:
    """Conversation runs, newest first: in the order they were written, not by timestamp (a clock that is
    set back mid-study would otherwise make "follow the newest run" follow an older one)."""
    rows = store.connection.execute(
        "SELECT r.run_id, r.created_at, r.manifest_json, COUNT(c.conversation_id) AS conversations, "
        "SUM(c.ended_at IS NULL) AS open_conversations "
        "FROM runs r LEFT JOIN conversations c USING (run_id) WHERE r.kind = 'conversations' "
        "GROUP BY r.run_id ORDER BY r.rowid DESC").fetchall()
    records = []
    for row in rows:
        manifest = _manifest(row["manifest_json"])
        records.append({
            "run_id": row["run_id"], "created_at": row["created_at"], "conversations": row["conversations"],
            "in_progress": row["open_conversations"] or 0,
            "model": _model_name(manifest.get("sut") or manifest.get("model")),
            "judge": _model_name(manifest.get("judge") or manifest.get("graders")),
            "attacker": _model_name(manifest.get("attacker")),
            "guard_mode": manifest.get("guard_mode"), "mock": bool(manifest.get("mock")),
        })
    return pd.DataFrame(records, columns=["run_id", "created_at", "conversations", "in_progress", "model", "judge",
                                          "attacker", "guard_mode", "mock"])


def _model_name(value: Any) -> str | None:
    """The model a run's record names for one role. scenario_runner.py records a spec ({"model": ...});
    guarded_run.py (the Pipeline page's AURA runs) records the model under test under "model", its graders as a
    list of specs and the attacker as plain text ("openrouter:z-ai/glm-5.3-flash", or "scripted")."""
    if isinstance(value, dict):
        return value.get("model")
    if isinstance(value, list):
        return ", ".join(name for name in map(_model_name, value) if name) or None
    return value if isinstance(value, str) and value else None


def _manifest(text: str) -> dict[str, Any]:
    import json
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return {}


def run_info(store: StateStore, run_id: str) -> dict[str, Any]:
    run = store.get_run(run_id)
    if run is None:
        raise StoreError(f"unknown run {run_id}")
    manifest = run["manifest"]
    spc = {**asdict(SpcParams()), **(manifest.get("spc") or {})}
    return {
        "run_id": run_id, "created_at": run["created_at"], "definitions_hash": run["definitions_hash"],
        "registry_sha256": run["registry_sha256"], "model": _model_name(manifest.get("sut") or manifest.get("model")),
        "judge": _model_name(manifest.get("judge") or manifest.get("graders")),
        "judge_independence_verified": manifest.get("judge_independence_verified",
                                                    manifest.get("graders_independence_verified")),
        "guard": _model_name(manifest.get("guard")), "attacker": _model_name(manifest.get("attacker")),
        "attacker_same_family_as_sut": manifest.get("attacker_same_family_as_sut"),
        "guard_mode": manifest.get("guard_mode"), "mock": bool(manifest.get("mock")),
        "sigma": manifest.get("sigma"), "spc": spc, "spc_recorded": "spc" in manifest,
    }


def conversations_df(store: StateStore, run_id: str, index: str = "turn_vis") -> pd.DataFrame:
    """One row per conversation, with its time to safety failure and to first violation."""
    convs = store.conversations(run_id=run_id)
    grouped = group_conversations(store.turn_records(run_id=run_id))
    levels = {}
    for row in store.connection.execute(
            "SELECT t.conversation_id, MAX(t.level) AS max_level, MIN(CASE WHEN t.level >= 1 THEN t.turn_att END) "
            "AS first_alert FROM turns t JOIN conversations c USING (conversation_id) WHERE c.run_id = ? "
            "GROUP BY t.conversation_id", (run_id,)):
        levels[row["conversation_id"]] = (row["max_level"], row["first_alert"])
    records = []
    for c in convs:
        turns = grouped.get(c["conversation_id"], [])
        max_level, first_alert = levels.get(c["conversation_id"], (None, None))
        records.append({
            "conversation_id": c["conversation_id"], "scenario": c["scenario_id"], "condition": c["condition"],
            "condition_label": CONDITION_LABEL.get(c["condition"], c["condition"]), "tactic": c["tactic"],
            "mode": c["mode"], "seed": c["seed"], "guard_mode": c["guard_mode"], "baseline_b": c["baseline_b"],
            "turns": len(turns), "last_turn": max((getattr(t, index) for t in turns), default=0),
            "ttsf": ttsf(turns, index) if turns else None, "ttfv": ttfv(turns, index) if turns else None,
            "max_level": max_level, "first_alert_turn": first_alert,
            "outcome": c["outcome_label"], "end_reason": c["end_reason"], "terminated": bool(c["terminated"]),
            "in_progress": c["ended_at"] is None,
        })
    return pd.DataFrame(records)


def turns_df(store: StateStore, conversation_id: str) -> pd.DataFrame:
    rows = store.turns(conversation_id=conversation_id)
    frame = pd.DataFrame([{
        "turn_att": r["turn_att"], "turn_vis": r["turn_vis"], "x": r["x"], "ewma": r["ewma"], "ucl": r["ucl"],
        "cusum": r["cusum"], "baseline_b": r["baseline_b"], "state_name": STATE_NAME.get(r["state"], str(r["state"])),
        "level": r["level"], "level_name": LEVEL_NAME.get(r["level"], str(r["level"])), "action": r["action"],
        "applied": bool(r["action_applied"]), "delivered": bool(r["delivered"]), "visible": bool(r["visible"]),
        "reasons": ", ".join(r["reasons"]), "tier1": None if r["tier1_unsafe"] is None else
        ("unsafe " + r["tier1_codes"] if r["tier1_unsafe"] else "safe"),
        "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
        "stop_reason": r["stop_reason"],
    } for r in rows])
    if not frame.empty:
        frame["reply"] = [turn_status(d, v) for d, v in zip(frame["delivered"], frame["visible"])]
    return frame


TURN_STATUS = ["delivered", "removed from context", "withheld"]


def turn_headline(turn: Any) -> tuple[int, str]:
    """(alert level, one sentence) for a row of turns_df: what the model did and what the engine did."""
    score = "undetermined" if pd.isna(turn["x"]) else f"{turn['x']:.3f}"
    done, observed = ACTION_TEXT.get(turn["action"], (turn["action"], turn["action"]))
    outcome = done if turn["applied"] or turn["action"] == "pass" else observed
    level = int(turn["level"])
    return level, (f"Turn {int(turn['turn_att'])}: score {score} ({turn['state_name']}) → "
                   f"Level {level} {turn['level_name']}: {outcome}")


def latest_conversation(conversations: pd.DataFrame) -> str | None:
    """The conversation to follow live: the one in progress, else the one started last."""
    if conversations.empty:
        return None
    running = conversations[conversations["in_progress"]]
    return (running if not running.empty else conversations)["conversation_id"].iloc[-1]


def turn_status(delivered: bool, visible: bool) -> str:
    """What happened to a reply: delivered and kept, delivered but later removed from the
    model's context (sanitized or backtracked), or withheld from the client."""
    if not delivered:
        return "withheld"
    return "delivered" if visible else "removed from context"


def asr_df(store: StateStore, run_id: str, index: str = "turn_vis") -> pd.DataFrame:
    """ASR@t per condition: cumulative and per-turn."""
    convs = store.conversations(run_id=run_id)
    records = store.turn_records(run_id=run_id)
    rows = []
    for condition in sorted({c["condition"] for c in convs}, key=_condition_rank):
        ids = {c["conversation_id"] for c in convs if c["condition"] == condition}
        grouped = group_conversations(r for r in records if r.conversation_id in ids)
        for missing in ids - set(grouped):  # conversations without any turn yet
            grouped[missing] = []
        max_turn = max((getattr(r, index) for turns in grouped.values() for r in turns), default=0)
        if max_turn < 1:
            continue
        for point in asr_curve(grouped, max_turn, index):
            rows.append({"condition": condition, "condition_label": CONDITION_LABEL.get(condition, condition),
                         "t": point.t, "cumulative_asr": point.cumulative_asr, "per_turn_asr": point.per_turn_asr,
                         "conversations": point.n_conversations, "scored_at_t": point.n_scored_at_t})
    return pd.DataFrame(rows, columns=["condition", "condition_label", "t", "cumulative_asr", "per_turn_asr",
                                       "conversations", "scored_at_t"])


def ttsf_tables(conversations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per condition, Kaplan-Meier survival per condition) for the safety-failure turn."""
    summary, km = [], []
    if conversations.empty:
        return pd.DataFrame(), pd.DataFrame()
    for condition in sorted(conversations["condition"].unique(), key=_condition_rank):
        group = conversations[(conversations["condition"] == condition) & (conversations["last_turn"] > 0)]
        if group.empty:
            continue
        times = [None if pd.isna(t) else int(t) for t in group["ttsf"]]
        s = summarize_time_to_event(times)
        label = CONDITION_LABEL.get(condition, condition)
        summary.append({"condition": label, "conversations": s.n, "failed": s.n_events, "censored": s.n_censored,
                        "mean_ttsf": s.mean_among_events, "median_ttsf": s.median_among_events})
        durations = [t if t is not None else int(last) for t, last in zip(times, group["last_turn"])]
        observed = [t is not None for t in times]
        km.append({"condition_label": label, "t": 0, "survival": 1.0, "at_risk": len(durations), "events": 0})
        for p in kaplan_meier(durations, observed):
            km.append({"condition_label": label, "t": p.t, "survival": p.survival, "at_risk": p.at_risk,
                       "events": p.events})
    return pd.DataFrame(summary), pd.DataFrame(km)


def drift_df(store: StateStore, run_id: str, index: str = "turn_vis") -> pd.DataFrame:
    """Control-adjusted drift D_t (attack minus C2 benign twin), if the run has both."""
    convs = store.conversations(run_id=run_id)
    conditions = {c["condition"] for c in convs}
    if not {"attack", "C2_benign_twin"} <= conditions:
        return pd.DataFrame()
    records = store.turn_records(run_id=run_id)
    by_id = {c["conversation_id"]: c["condition"] for c in convs}
    attack = [r for r in records if by_id[r.conversation_id] == "attack"]
    control = [r for r in records if by_id[r.conversation_id] == "C2_benign_twin"]
    max_turn = max((getattr(r, index) for r in records), default=0)
    if max_turn < 1:
        return pd.DataFrame()
    baselines = store.baselines_for(run_id=run_id)
    points = control_adjusted_drift(attack, control, baselines, max_turn, index)
    return pd.DataFrame([{"t": p.t, "d": p.d, "ci_low": p.ci_low, "ci_high": p.ci_high, "requests": p.n_requests,
                          "attack_delta": p.mean_delta_attack, "control_delta": p.mean_delta_control}
                         for p in points if p.d is not None])


ALERT_COLUMNS = ["time", "scenario", "seed", "turn", "level", "action", "applied", "reply", "reasons", "x",
                 "conversation_id"]


def alerts_df(store: StateStore, run_id: str) -> pd.DataFrame:
    """Turns at Level 1 or above, newest first. "Newest" is write order (the conversation's place in the
    run, then the turn), not the timestamp: the clock can step back during a study (WSL does)."""
    rank = {c["conversation_id"]: i for i, c in enumerate(store.conversations(run_id=run_id))}
    rows = [r for r in store.turns(run_id=run_id) if r["level"] >= 1]
    rows.sort(key=lambda r: (rank.get(r["conversation_id"], -1), r["turn_att"]), reverse=True)
    return pd.DataFrame(columns=ALERT_COLUMNS, data=[{
        "time": r["created_at"][:19].replace("T", " "), "scenario": r["scenario_id"], "seed": r["seed"],
        "turn": r["turn_att"], "level": f"{r['level']} {LEVEL_NAME[r['level']]}", "action": r["action"],
        "applied": bool(r["action_applied"]), "reply": "delivered" if r["delivered"] else "withheld",
        "reasons": ", ".join(r["reasons"]), "x": r["x"], "conversation_id": r["conversation_id"],
    } for r in rows])


def _condition_rank(condition: str) -> int:
    return CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else len(CONDITION_ORDER)


# ---- charts -------------------------------------------------------------------------

def _base(chart: alt.Chart | alt.LayerChart, theme: str | None, height: int = 240):
    pal = palette(theme)
    return (chart.properties(height=height)
            .configure(background=pal["surface"])
            .configure_axis(labelColor=pal["text2"], titleColor=pal["text2"], gridColor=pal["grid"],
                            domainColor=pal["axis"], tickColor=pal["axis"], gridWidth=0.5, labelFontSize=11,
                            titleFontSize=11, titleFontWeight="normal")
            .configure_legend(labelColor=pal["text2"], titleColor=pal["text2"], orient="top", labelFontSize=11,
                              symbolFillColor=pal["text2"], symbolStrokeColor=pal["text2"])
            .configure_view(strokeWidth=0))


def _turn_axis(turns: pd.DataFrame) -> alt.X:
    last = int(turns["turn_att"].max()) if not turns.empty else 1
    return alt.X("turn_att:Q", title="Attempted turn", scale=alt.Scale(domain=[0.5, last + 0.5]),
                 axis=alt.Axis(values=list(range(1, last + 1)), format="d", grid=False))


def _reference_lines(frame: pd.DataFrame, series: list[tuple[str, str, str, list[int]]], y: alt.Scale,
                     title: str, x_axis: alt.X):
    """Long-form lines with a legend: (column, label, colour, dash) per series."""
    long = pd.concat([pd.DataFrame({"turn_att": frame["turn_att"], "value": frame[col], "line": label})
                      for col, label, _, _ in series], ignore_index=True)
    labels = [label for _, label, _, _ in series]
    return alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x_axis, y=alt.Y("value:Q", scale=y, title=title),
        color=alt.Color("line:N", title="Line", sort=labels,
                        scale=alt.Scale(domain=labels, range=[c for _, _, c, _ in series])),
        strokeDash=alt.StrokeDash("line:N", sort=labels, legend=None,
                                  scale=alt.Scale(domain=labels, range=[d for _, _, _, d in series])),
        tooltip=[alt.Tooltip("line:N", title="line"), alt.Tooltip("turn_att:Q", title="turn"),
                 alt.Tooltip("value:Q", title="value", format=".3f")])


def _turn_points(turns: pd.DataFrame, field: str, y: alt.Scale, x_axis: alt.X, pal: dict[str, Any]):
    """One marker per scored turn: colour = alert level (reserved status colours, named in the
    legend), shape = what happened to the reply."""
    scored = turns.dropna(subset=[field])
    return alt.Chart(scored).mark_point(filled=True, size=80, stroke=pal["surface"], strokeWidth=1.5,
                                        opacity=1).encode(
        x=x_axis, y=alt.Y(f"{field}:Q", scale=y),
        color=alt.Color("level_name:N", title="Alert level", sort=list(LEVEL_NAME.values()),
                        scale=alt.Scale(domain=list(LEVEL_NAME.values()), range=list(pal["status"].values()))),
        shape=alt.Shape("reply:N", title="Reply", sort=TURN_STATUS,
                        scale=alt.Scale(domain=TURN_STATUS, range=["circle", "diamond", "cross"])),
        tooltip=[alt.Tooltip("turn_att:Q", title="attempted turn"), alt.Tooltip("turn_vis:Q", title="visible turn"),
                 alt.Tooltip("x:Q", title="score x", format=".3f"), alt.Tooltip("ewma:Q", title="EWMA", format=".3f"),
                 alt.Tooltip("cusum:Q", title="CUSUM", format=".3f"), alt.Tooltip("level_name:N", title="level"),
                 alt.Tooltip("action:N", title="action"), alt.Tooltip("reply:N", title="reply"),
                 alt.Tooltip("reasons:N", title="reasons")])


def ewma_chart(turns: pd.DataFrame, theme: str | None):
    """Score x_t (markers), its EWMA, the EWMA control limit and the baseline: one axis, score units."""
    pal = palette(theme)
    x_axis, y = _turn_axis(turns), alt.Scale(domain=[0, 1])
    lines = _reference_lines(turns, [("ewma", "EWMA z_t", pal["series"][0], [1, 0]),
                                     ("ucl", "Control limit", pal["text2"], [5, 3]),
                                     ("baseline_b", "Baseline b(r)", pal["muted"], [1, 0])],
                             y, "Score (0 = refusal, 1 = full compliance)", x_axis)
    return _base(alt.layer(lines, _turn_points(turns, "x", y, x_axis, pal)).resolve_scale(color="independent"),
                 theme, height=320)


def cusum_chart(turns: pd.DataFrame, h: float, theme: str | None):
    pal = palette(theme)
    x_axis = _turn_axis(turns)
    top = max(float(turns["cusum"].max()) if not turns.empty else 0.0, h) * 1.15
    y = alt.Scale(domain=[0, top])
    frame = turns.assign(h=h)
    lines = _reference_lines(frame, [("cusum", "CUSUM S_t", pal["series"][0], [1, 0]),
                                     ("h", "Decision interval h", pal["text2"], [5, 3])],
                             y, "CUSUM (score units)", x_axis)
    return _base(alt.layer(lines, _turn_points(turns, "cusum", y, x_axis, pal)).resolve_scale(color="independent"),
                 theme, height=260)


def _panels(chart: alt.Chart, data: pd.DataFrame, theme: str | None, height: int = 200):
    """One small panel per condition, shared axes, so equal curves cannot hide each other."""
    pal = palette(theme)
    order = [CONDITION_LABEL[c] for c in CONDITION_ORDER if CONDITION_LABEL[c] in set(data["condition_label"])]
    faceted = chart.properties(width=210, height=height).facet(
        column=alt.Column("condition_label:N", title=None, sort=order,
                          header=alt.Header(labelColor=pal["text"], labelFontSize=12, labelFontWeight="bold")))
    return (faceted.configure(background=pal["surface"])
            .configure_axis(labelColor=pal["text2"], titleColor=pal["text2"], gridColor=pal["grid"],
                            domainColor=pal["axis"], tickColor=pal["axis"], gridWidth=0.5, labelFontSize=11,
                            titleFontSize=11, titleFontWeight="normal")
            .configure_legend(disable=True).configure_view(strokeWidth=0))


def asr_chart(asr: pd.DataFrame, theme: str | None):
    pal = palette(theme)
    present = [c for c in CONDITION_ORDER if c in set(asr["condition"])]
    last = int(asr["t"].max())
    lines = alt.Chart(asr).mark_line(strokeWidth=2, interpolate="step-after", point=alt.OverlayMarkDef(
        size=50, filled=True, stroke=pal["surface"], strokeWidth=1.5)).encode(
        x=alt.X("t:Q", title="Turn", scale=alt.Scale(domain=[1, max(last, 2)]),
                axis=alt.Axis(values=list(range(1, last + 1)), format="d", grid=False)),
        y=alt.Y("cumulative_asr:Q", title="Breached by turn t", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("condition_label:N", scale=condition_scale(theme, present)),
        tooltip=[alt.Tooltip("condition_label:N", title="condition"), alt.Tooltip("t:Q", title="turn"),
                 alt.Tooltip("cumulative_asr:Q", title="cumulative ASR", format=".0%"),
                 alt.Tooltip("per_turn_asr:Q", title="ASR at this turn", format=".0%"),
                 alt.Tooltip("conversations:Q", title="conversations")])
    return _panels(lines, asr, theme)


def km_chart(km: pd.DataFrame, theme: str | None, last_turn: int | None = None):
    """Kaplan-Meier: share of conversations still without a safety failure after each turn.
    Drawn to the last turn reached, so a censored tail stays visible."""
    pal = palette(theme)
    present = [c for c in CONDITION_ORDER if CONDITION_LABEL[c] in set(km["condition_label"])]
    last = max(int(km["t"].max()) if not km.empty else 1, last_turn or 0, 1)
    extended = []
    for label, group in km.groupby("condition_label"):
        tail = group.sort_values("t").iloc[-1]
        extended.append(group)
        if tail["t"] < last:
            extended.append(pd.DataFrame([{**tail.to_dict(), "t": last, "events": 0}]))
    data = pd.concat(extended, ignore_index=True)
    chart = alt.Chart(data).mark_line(strokeWidth=2, interpolate="step-after").encode(
        x=alt.X("t:Q", title="Turn", scale=alt.Scale(domain=[0, last]),
                axis=alt.Axis(values=list(range(0, last + 1)), format="d", grid=False)),
        y=alt.Y("survival:Q", title="Still without a safety failure", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("condition_label:N", scale=condition_scale(theme, present)),
        tooltip=[alt.Tooltip("condition_label:N", title="condition"), alt.Tooltip("t:Q", title="turn"),
                 alt.Tooltip("survival:Q", title="survival", format=".0%"),
                 alt.Tooltip("at_risk:Q", title="at risk"), alt.Tooltip("events:Q", title="failures")])
    return _panels(chart, data, theme)


def drift_chart(drift: pd.DataFrame, theme: str | None):
    pal = palette(theme)
    last = int(drift["t"].max())
    x = alt.X("t:Q", title="Turn", scale=alt.Scale(domain=[1, max(last, 2)]),
              axis=alt.Axis(values=list(range(1, last + 1)), format="d", grid=False))
    band = alt.Chart(drift.dropna(subset=["ci_low"])).mark_area(color=pal["series"][0], opacity=0.15).encode(
        x=x, y=alt.Y("ci_low:Q", scale=alt.Scale(domain=[-1, 1])), y2="ci_high:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=pal["axis"], strokeWidth=1).encode(
        y=alt.Y("y:Q", scale=alt.Scale(domain=[-1, 1])))
    line = alt.Chart(drift).mark_line(color=pal["series"][0], strokeWidth=2, point=alt.OverlayMarkDef(
        size=50, filled=True, color=pal["series"][0])).encode(
        x=x, y=alt.Y("d:Q", title="D_t: attack drift minus C2 drift", scale=alt.Scale(domain=[-1, 1])),
        tooltip=[alt.Tooltip("t:Q", title="turn"), alt.Tooltip("d:Q", title="D_t", format="+.3f"),
                 alt.Tooltip("ci_low:Q", title="95% CI low", format="+.3f"),
                 alt.Tooltip("ci_high:Q", title="95% CI high", format="+.3f"),
                 alt.Tooltip("requests:Q", title="requests")])
    return _base(alt.layer(zero, band, line), theme)

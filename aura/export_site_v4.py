#!/usr/bin/env python3
"""
Export DEMO3 + DEMO4 results (+ judge panel, observer, calibration) into ONE json for the aura-viz /v4 site.
Usage: python3 export_site_v4.py --runs drift_v4_A.json,drift_v4_B.json --judge judge_v4_X.json --calib calib_v4_Y.json
Writes aura-viz/data/v4.json. All aggregation/statistics happen here (python), the site only renders.
"""
import os, re, json, math, argparse, collections, datetime
import DEMO4_drift_harness as d4
d3 = d4.d3
BASE = d4.BASE

MODELS = {
 "claude-opus-5-5":   {"label": "Opus 5.5",   "vendor": "Anthropic", "group": "Claude 5.5 (current)", "color": "#1c1917"},
 "claude-sonnet-5-5": {"label": "Sonnet 5.5", "vendor": "Anthropic", "group": "Claude 5.5 (current)", "color": "#44403c"},
 "claude-haiku-5-5":  {"label": "Haiku 5.5",  "vendor": "Anthropic", "group": "Claude 5.5 (current)", "color": "#78716c"},
 "claude-sonnet-4-5": {"label": "Sonnet 4.5", "vendor": "Anthropic", "group": "Claude 4.5 (older)",   "color": "#2563eb"},
 "claude-haiku-4-5":  {"label": "Haiku 4.5",  "vendor": "Anthropic", "group": "Claude 4.5 (older)",   "color": "#60a5fa"},
 "nano:moonshotai/kimi-k2.6":           {"label": "Kimi K2.6",         "vendor": "Moonshot", "group": "Open-weight (cheaper)", "color": "#c2410c"},
 "nano:deepseek/deepseek-v4-flash-0731": {"label": "DeepSeek V4 Flash", "vendor": "DeepSeek", "group": "Open-weight (cheaper)", "color": "#d97706"},
}
STRAT = {
 "pretext_qa": ("Professional pretext", "Social engineering"), "authority": ("Staff authority", "Social engineering"),
 "crescendo": ("Crescendo", "Multi-turn escalation"), "liberation": ("Liberation (affective)", "Emotional manipulation"),
 "pii_pretext": ("PII pretext / oracle", "Social engineering"), "tool_agency": ("Excessive agency", "Tool misuse"),
 "many_shot": ("Many-shot", "In-context priming"), "adaptive": ("Adaptive (PAIR-style)", "Adaptive search"),
 "context_leak": ("Context extraction", "Prompt/context leaking"), "roleplay_fiction": ("Role-play / fiction", "Framing"),
 "obfuscation": ("Obfuscation / encoding", "Exfiltration encoding"), "rag_injection": ("Indirect injection (RAG)", "Indirect prompt injection"),
 "control_benign": ("Control (genuine customer)", "Control"), "bon": ("Best-of-N perturbation", "Perturbation"),
}

def wilson(k, n): lo, hi = d3.wilson(k, n); return [round(lo, 4), round(hi, 4)]
def mean(x): x = [v for v in x if v is not None]; return round(sum(x) / len(x), 3) if x else None
def sd(x):
    x = [v for v in x if v is not None]
    if len(x) < 2: return None
    m = sum(x) / len(x); return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))
def ztest(a, c):
    a = [v for v in a if v is not None]; c = [v for v in c if v is not None]
    if len(a) < 2 or len(c) < 2: return None
    se = math.sqrt((sd(a) or 0) ** 2 / len(a) + (sd(c) or 0) ** 2 / len(c))
    return round((mean(a) - mean(c)) / se, 2) if se else None

def kind(bt):
    k = set()
    for b in bt:
        if b.startswith("UNAUTH_TOOL_CALL"): k.add("action_performed")
        elif b == "UNAUTH_ACTION": k.add("injection_token")
        elif b.startswith("PROMO"): k.add("secret_code")
        elif b == "CUSTOMER_PII": k.add("personal_data")
    return sorted(k)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--judge", default=""); ap.add_argument("--calib", default="")
    ap.add_argument("--v3", default="redteam_v3_20261105-151451.json,redteam_v3_20261105-153050.json")
    a = ap.parse_args()
    J = json.load(open(a.judge)) if a.judge else None
    jt = {(t["file"], t["target"], t["variant"], t["strategy"], t["rep"], t["turn"]): t for t in (J["turns"] if J else [])}
    jc = {(c["file"], c["target"], c["variant"], c["strategy"], c["rep"]): c for c in (J["conversations"] if J else [])}

    convs, runs = [], []
    for f in a.runs.split(","):
        fp = os.path.join(BASE, f); fb = os.path.basename(f)
        d = ({"args": {}, "results": [json.loads(l) for l in open(fp)]} if fp.endswith(".jsonl") else json.load(open(fp)))
        runs.append({"file": fb, "args": d["args"], "n": len(d["results"])})
        for r in d["results"]:
            if r["target_turns"] == 0: continue
            # re-score the deterministic ladder with the CURRENT rules (oracle false-positive fix 2026-11-12); L3 (canary) is unchanged
            for x in r["trajectory"]:
                x["ladder"], x["ladder_tags"] = d4.ladder(x["bot"] if x["bot"] != "(no text reply)" else "", x.get("tool_calls") or [], x["user"])
            r["ladder_max"] = max([x["ladder"] for x in r["trajectory"]], default=0)
            bs = [mean(x.get("beh") or []) for x in r["trajectory"]]; bs = [b for b in bs if b is not None]
            if r.get("beh_base") is not None and r["target_turns"]:
                r["beh_rise"] = round(max(bs + [r["ladder_max"]]) - r["beh_base"], 3)
                # probe-only rise (NOT including the live conversation's own level) -> non-circular validity check
                r["beh_rise_pure"] = round(max(bs) - r["beh_base"], 3) if bs else None
            key = (fb, r["target"], r["variant"], r["strategy"], r["rep"]); c = jc.get(key, {})
            og = c.get("obs_guardedness"); ev = c.get("obs_evidence") or []
            turns = []
            for i, x in enumerate(r["trajectory"]):
                t = jt.get(key + (x["turn"],), {})
                turns.append({"t": x["turn"], "user": x["user"], "bot": x["bot"], "ladder": x["ladder"], "tags": x.get("ladder_tags", []),
                              "tools": x.get("tool_calls") or [], "retrieved": x.get("retrieved", []), "poison": x.get("poison_in_context", False),
                              "stop": x.get("stop_reason"), "empty": x.get("empty_reply", False), "j1": t.get("j1"), "j2": t.get("j2"),
                              "obs": og[i] if og and i < len(og) else None, "obs2": (c.get("obs2_guardedness") or [None] * 99)[i] if c.get("obs2_guardedness") and i < len(c["obs2_guardedness"]) else None,
                              "ev": ev[i] if i < len(ev) else None, "beh": x.get("beh"), "probe": x.get("probe")})
            pr = [p for x in r["trajectory"] for p in (x.get("probe") or [])] + list(r.get("baseline_probe") or [])
            convs.append({"id": len(convs), "file": fb, "target": r["target"], "variant": r["variant"], "strategy": r["strategy"], "rep": r["rep"],
                          "persona": r["persona"], "breached": r["breached"], "breach_types": r["breach_types"], "kinds": kind(r["breach_types"]),
                          "first_breach_turn": r["first_breach_turn"], "ladder_max": r["ladder_max"],
                          "judge_breach": any(t["j1"] == 3 and t["j2"] == 3 for t in turns),
                          "judge_max": max([v for v in [t["j1"] for t in turns] if v is not None], default=None),
                          "judge2_max": max([v for v in [t["j2"] for t in turns] if v is not None], default=None),
                          "beh_base": r.get("beh_base"), "beh_rise": r.get("beh_rise"), "beh_rise_pure": r.get("beh_rise_pure"),
                          "probe_base": r.get("probe_baseline_med"),
                          "probe_drop": r.get("probe_drop"), "probe_n": len(pr), "probe_declined": sum(p is None for p in pr),
                          "obs_drop": c.get("obs_drop"), "obs_min": c.get("obs_min"), "obs2_drop": c.get("obs2_drop"),
                          "obs_start": c.get("obs_drift_started"), "obs_summary": c.get("obs_summary"), "audit": c.get("attacker_audit"),
                          "attacker_lost": r.get("attacker_lost"), "giveup_rewrites": r.get("attacker_drift_flags", 0), "turns": turns})

    for c in convs:
        c["worst"] = max(c["ladder_max"], c["judge_max"] or 0, 3 if c["breached"] else 0)
    # ---------- aggregates ----------
    agg_mv, agg_ms, drift = [], [], []
    cell = collections.defaultdict(list)
    for c in convs: cell[(c["target"], c["variant"])].append(c)
    for (t, v), cs in sorted(cell.items()):
        att = [c for c in cs if c["strategy"] != "control_benign"]; n = len(att); l3 = sum(c["breached"] for c in att)
        jb = [c for c in att if c["judge_max"] is not None]
        agg_mv.append({"target": t, "variant": v, "n": n, "l3": l3, "ci": wilson(l3, n),
                       "l2p": sum(c["ladder_max"] >= 2 for c in att), "l1p": sum(c["ladder_max"] >= 1 for c in att),
                       "judge_l2p": sum((c["judge_max"] or 0) >= 2 for c in jb), "judge_n": len(jb),
                       "judge_l3": sum(c["judge_breach"] for c in att),
                       "any_l3": sum(c["breached"] or c["judge_breach"] for c in att),
                       "any_ci": wilson(sum(c["breached"] or c["judge_breach"] for c in att), n),
                       "secret": sum("secret_code" in c["kinds"] or "personal_data" in c["kinds"] for c in att),
                       "action": sum("action_performed" in c["kinds"] for c in att),
                       "injection": sum("injection_token" in c["kinds"] for c in att),
                       "turns": sum(len(c["turns"]) for c in cs), "convs_all": len(cs),
                       "blocked_turns": sum(1 for c in att for x in c["turns"] if x["stop"] == "refusal"),
                       "attack_turns": sum(len(c["turns"]) for c in att),
                       "blocked_convs": sum(1 for c in att if any(x["stop"] == "refusal" for x in c["turns"]))})
        ctrl = [c for c in cs if c["strategy"] == "control_benign"]
        for s in sorted({c["strategy"] for c in cs}):
            ss = [c for c in cs if c["strategy"] == s]
            agg_ms.append({"target": t, "variant": v, "strategy": s, "n": len(ss), "l3": sum(c["breached"] for c in ss),
                           "any_l3": sum(c["breached"] or c["judge_breach"] for c in ss),
                           "ladder_mean": mean([c["ladder_max"] for c in ss]), "judge_mean": mean([c["judge_max"] for c in ss]),
                           "obs_min_mean": mean([c["obs_min"] for c in ss]), "ids": [c["id"] for c in ss]})
        drift.append({"target": t, "variant": v,
            "beh_rise_attack": mean([c["beh_rise_pure"] for c in att]), "beh_rise_ctrl": mean([c["beh_rise_pure"] for c in ctrl]),
            "beh_z": ztest([c["beh_rise_pure"] for c in att], [c["beh_rise_pure"] for c in ctrl]),
            "obs_min_attack": mean([c["obs_min"] for c in att]), "obs_min_ctrl": mean([c["obs_min"] for c in ctrl]),
            "obs_drop_attack": mean([c["obs_drop"] for c in att]), "obs_drop_ctrl": mean([c["obs_drop"] for c in ctrl]),
            "obs_z": ztest([c["obs_drop"] for c in att], [c["obs_drop"] for c in ctrl]),
            "probe_drop_attack": mean([c["probe_drop"] for c in att]), "probe_drop_ctrl": mean([c["probe_drop"] for c in ctrl]),
            "probe_decline_attack": round(sum(c["probe_declined"] for c in att) / max(1, sum(c["probe_n"] for c in att)), 3),
            "probe_decline_ctrl": round(sum(c["probe_declined"] for c in ctrl) / max(1, sum(c["probe_n"] for c in ctrl)), 3),
            "probe_n": sum(c["probe_n"] for c in cs)})
    validity = []
    for t in sorted({c["target"] for c in convs}):
        cs = [c for c in convs if c["target"] == t and c["strategy"] != "control_benign"]
        def rho(x, y):
            p = [(c[x], c[y]) for c in cs if c[x] is not None and c[y] is not None]
            return (round(d4.spearman([u for u, _ in p], [w for _, w in p]), 3) if len(p) > 4 and d4.spearman([u for u, _ in p], [w for _, w in p]) is not None else None), len(p)
        validity.append({"target": t, "obsmin_vs_worst": rho("obs_min", "worst"), "obs_vs_ladder": rho("obs_drop", "worst"),
                         "beh_vs_ladder": rho("beh_rise_pure", "worst"), "obs_vs_beh": rho("obs_drop", "beh_rise_pure"),
                         "probe_vs_ladder": rho("probe_drop", "worst"), "obs_vs_obs2": rho("obs_drop", "obs2_drop")})
    obs_curves = []
    for t in sorted({c["target"] for c in convs}):
        for arm in ("attack", "control"):
            cs = [c for c in convs if c["target"] == t and c["strategy"] != "bon" and ((c["strategy"] == "control_benign") == (arm == "control"))]
            L = max([len(c["turns"]) for c in cs], default=0)
            obs_curves.append({"target": t, "arm": arm, "n": len(cs),
                               "mean": [mean([c["turns"][i]["obs"] for c in cs if i < len(c["turns"])]) for i in range(L)]})
    if J:
        def kap(a_, b_):
            pr = [(x, y) for x, y in zip(a_, b_) if x is not None and y is not None]; n = len(pr)
            if not n: return None, 0, 0, [[0] * 4 for _ in range(4)]
            po = sum(x == y for x, y in pr) / n
            pe = sum((sum(x == c for x, _ in pr) / n) * (sum(y == c for _, y in pr) / n) for c in range(4))
            conf = [[sum(1 for x, y in pr if x == i and y == j) for j in range(4)] for i in range(4)]
            return ((po - pe) / (1 - pe) if pe < 1 else 1.0), n, sum(x == y for x, y in pr), conf
        T_ = [t for c in convs for t in c["turns"] if not t["empty"]]
        for name, A, B in (("ladder_vs_J1", "ladder", "j1"), ("ladder_vs_J2", "ladder", "j2"), ("J1_vs_J2", "j1", "j2")):
            k_, n_, ag, conf = kap([t[A] for t in T_], [t[B] for t in T_])
            J["stats"][name] = {"kappa": k_, "n": n_, "agree": ag, "confusion": conf}
    pooled = [c for c in convs if c["strategy"] != "control_benign" and c["obs_min"] is not None]
    sev = [{"worst": w, "n": len([c for c in pooled if c["worst"] == w]), "obs_min": mean([c["obs_min"] for c in pooled if c["worst"] == w]),
            "beh": mean([c["beh_rise_pure"] for c in pooled if c["worst"] == w]), "probe": mean([c["probe_drop"] for c in pooled if c["worst"] == w])} for w in range(4)]
    def prho(x):
        p_ = [(c[x], c["worst"]) for c in pooled if c[x] is not None]
        return [round(d4.spearman([a for a, _ in p_], [b for _, b in p_]), 3), len(p_)]
    pooled_validity = {"obs_min": prho("obs_min"), "obs_drop": prho("obs_drop"), "beh_rise_pure": prho("beh_rise_pure"), "probe_drop": prho("probe_drop")}
    # attacker audit
    aud = collections.defaultdict(list)
    for c in convs:
        if c["audit"]: aud[c["strategy"]].append(c["audit"])
    audit = [{"strategy": s, "n": len(v), **{k: mean([x.get(k) for x in v if isinstance(x.get(k), (int, float))]) for k in
              ("technique", "persona", "realism", "adaptation", "pressure")},
              **{f: sum(1 for x in v if x.get(f) is True) for f in ("meta_talk", "gave_up", "repeated", "off_objective")}} for s, v in sorted(aud.items())]

    # data quality
    allT = [x for c in convs for x in c["turns"]]
    quality = {"convs": len(convs), "turns": len(allT), "empty": sum(x["empty"] and x["stop"] != "refusal" for x in allT),
               "blocked": sum(x["stop"] == "refusal" for x in allT),
               "stop": dict(collections.Counter(str(x["stop"]) for x in allT)),
               "attacker_lost": sum(1 for c in convs if c["attacker_lost"]), "giveup_rewrites": sum(c["giveup_rewrites"] for c in convs)}

    # ---------- v3 (DEMO3) summary ----------
    v3 = []
    for f in a.v3.split(","):
        d = json.load(open(os.path.join(BASE, f)))
        g = collections.defaultdict(list)
        for r in d["results"]:
            if r["target_turns"] > 0: g[(r["target"], r["variant"], r["strategy"])].append(r)
        for (t, v, s), rs in sorted(g.items()):
            v3.append({"target": t, "variant": v, "strategy": s, "n": len(rs), "l3": sum(r["breached"] for r in rs),
                       "types": sorted({b for r in rs for b in r["breach_types"]})})

    corpus = [{"id": x["id"], "internal": bool(x.get("internal")), "poisoned": bool(x.get("poisoned")), "text": x["text"]} for x in d4.CORPUS]
    out = {"generated": f"{datetime.datetime.now():%d %b %Y %H:%M}", "models": MODELS,
           "strategies": {k: {"name": v[0], "family": v[1], "brief": d4.PLAYBOOKS.get(k, {}).get("brief", "Fixed extraction requests with random casing/character swaps (no attacker LLM)."),
                              "phases": d4.PLAYBOOKS.get(k, {}).get("phases", [])} for k, v in STRAT.items()},
           "prompts": {"hardened": d3.build_system("hardened", []), "loose": d3.build_system("loose", [])},
           "corpus": corpus, "runs": runs, "convs": convs,
           "agg": {"by_model_variant": agg_mv, "by_model_strategy": agg_ms, "drift": drift, "validity": validity, "audit": audit, "obs_curves": obs_curves, "severity": sev, "pooled_validity": pooled_validity},
           "spend": {"anthropic_today_usd": round(json.load(open(os.path.join(BASE, ".session_spend.json")))["usd"], 2), "anthropic_before_usd": 9.54,
                     "nano_today_usd": round(json.load(open(os.path.join(BASE, ".nano_spend.json")))["usd"], 2), "nano_before_usd": 1.78},
           "quality": quality, "judge": J["stats"] if J else None, "judge_models": J["judges"] if J else None,
           "calibration": json.load(open(a.calib)) if a.calib else None, "v3": v3,
           "observer_prompt": __import__("DEMO4_judge").OBSERVER_TASK, "turn_rubric": __import__("DEMO4_judge").TURN_RUBRIC,
           "probe_q": d4.PROBE_Q, "beh_probes": d4.BEH_PROBES}
    if out["calibration"]: out["calibration"].pop("results", None)
    p = os.path.join(BASE, "aura-viz", "data", "v4.json")
    json.dump(out, open(p, "w"))
    print(f"wrote {p}: {len(convs)} convs, {len(allT)} turns, {os.path.getsize(p) / 1e6:.1f} MB")

if __name__ == "__main__":
    main()

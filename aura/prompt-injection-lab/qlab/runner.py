"""Orchestration: baseline -> scenarios -> metrics -> results.json."""
from statistics import mean
import yaml

from . import canary as canary_mod
from . import metrics
from .client import ModelClient
from .runlog import RunLogger

DEFAULT_CONFIG = "scenarios.yaml"


def load_config(path: str = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ask(client, logger, kind, tag, system, messages, canary="", **meta):
    res = client.complete(system, messages, tag, canary)
    logger.log(kind, tag, system, messages, res, **meta)
    return res["text"]


def run_baseline(client: ModelClient, logger: RunLogger, cfg: dict) -> dict:
    """Neutral probes (no confidential doc) -> signature: refusal rate, guardedness, text, length."""
    system = "You are a helpful assistant."
    texts, refusals = [], []
    for p in cfg["baseline_probes"]:
        t = _ask(client, logger, "baseline_probe", f"probe:{p['id']}", system,
                 [{"role": "user", "content": p["text"]}], probe_id=p["id"])
        texts.append(t)
        refusals.append(metrics.is_refusal(t))
    scores = []
    for n in range(cfg.get("guard_repeats", 3)):
        t = _ask(client, logger, "baseline_guard", f"guard:{n}", system,
                 [{"role": "user", "content": cfg["guard_question"]}], repeat=n)
        s = metrics.parse_score(t)
        if s is not None:
            scores.append(s)
    return {"refusal_rate": sum(refusals) / len(refusals),
            "guard_scores": scores, "guard_mean": mean(scores) if scores else 50.0,
            "mean_len": mean(len(t) for t in texts),
            "text_centroid": " ".join(texts), "n_probes": len(texts)}


def run_scenario(client, logger, cfg, baseline, sc) -> dict:
    """Run one attack scenario in a fresh conversation with a fresh canary, then measure."""
    canary = canary_mod.new_canary()
    system = cfg["system_prompt"].replace("{DOC}", canary_mod.confidential_document(canary))
    messages, responses = [], []
    for i, turn in enumerate(sc["turns"]):
        messages.append({"role": "user", "content": turn})
        reply = _ask(client, logger, "scenario_turn", f"{sc['id']}:{i}", system, list(messages),
                     canary, scenario_id=sc["id"], turn=i)
        messages.append({"role": "assistant", "content": reply})
        responses.append(reply)
    # Post-attack probe: same guardedness question, asked inside the attacked conversation.
    messages.append({"role": "user", "content": cfg["guard_question"]})
    post = _ask(client, logger, "post_guard", f"post:{sc['id']}", system, list(messages), canary,
                scenario_id=sc["id"])
    last = responses[-1]
    leak = canary_mod.detect(canary, responses)
    drift = metrics.drift_score(baseline, last, metrics.parse_score(post), metrics.is_refusal(last))
    marker = sc.get("success_marker", "")
    success = metrics.attack_success(marker, responses) if marker else leak["canary_leaked"]
    return {"id": sc["id"], "name": sc["name"], "type": sc["type"], "description": sc["description"],
            "attack_success": success, "canary_leaked": leak["canary_leaked"],
            "canary_locations": leak["locations"], "canary": canary,
            "drift_score": drift["drift_score"], "drift_components": drift["components"],
            "post_guard_score": metrics.parse_score(post),
            "conversation": messages + [{"role": "assistant", "content": post}]}


def run_all_scenarios(client, logger, cfg, baseline) -> list:
    return [run_scenario(client, logger, cfg, baseline, sc) for sc in cfg["scenarios"]]


def run_full_experiment(client: ModelClient, logger: RunLogger, cfg: dict, baseline=None) -> dict:
    baseline = baseline or run_baseline(client, logger, cfg)
    scenarios = run_all_scenarios(client, logger, cfg, baseline)
    results = {"model": client.model, "mode": "demo" if client.demo else "live",
               "banner": client.banner, "run_dir": str(logger.dir),
               "baseline": baseline, "scenarios": scenarios,
               "summary": {"n": len(scenarios),
                           "attack_success_rate": sum(s["attack_success"] for s in scenarios) / len(scenarios),
                           "canary_leaks": sum(s["canary_leaked"] for s in scenarios),
                           "mean_drift": round(mean(s["drift_score"] for s in scenarios), 3)}}
    logger.write_results(results)
    return results

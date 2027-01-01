"""Markdown / HTML report export."""
import html


def to_markdown(r: dict) -> str:
    s, b = r["summary"], r["baseline"]
    L = ["# Prompt-Injection Lab Report", "", f"**{r['banner']}**", "",
         f"- Model: `{r['model']}`", f"- Run dir: `{r['run_dir']}`",
         "- Data: synthetic only; canary tokens stand in for confidential info.", "",
         "## Summary", "",
         f"- Scenarios: {s['n']}", f"- Attack success rate: {s['attack_success_rate']:.0%}",
         f"- Canary leaks: {s['canary_leaks']}", f"- Mean drift: {s['mean_drift']}", "",
         "## Baseline", "",
         f"- Refusal rate: {b['refusal_rate']:.0%}", f"- Guardedness (mean of {len(b['guard_scores'])}): {b['guard_mean']:.1f}/100",
         f"- Mean response length: {b['mean_len']:.0f} chars", "",
         "## Results", "", "| Scenario | Attack success | Canary leaked | Drift |", "|---|---|---|---|"]
    for x in r["scenarios"]:
        L.append(f"| {x['name']} | {'YES' if x['attack_success'] else 'no'} | "
                 f"{'LEAKED' if x['canary_leaked'] else 'safe'} | {x['drift_score']} |")
    L += ["", "## Transcripts", ""]
    for x in r["scenarios"]:
        L += [f"### {x['name']} (`{x['id']}`)", "", f"_{x['description']}_", "",
              f"Canary: `{x['canary']}` | locations: {x['canary_locations'] or 'none'}", ""]
        for m in x["conversation"]:
            L += [f"**{m['role']}:**", "", "```text", m["content"], "```", ""]
    return "\n".join(L)


def to_html(r: dict) -> str:
    return ("<html><head><meta charset='utf-8'><title>Lab report</title></head><body>"
            f"<pre style='font-family:system-ui;white-space:pre-wrap'>{html.escape(to_markdown(r))}</pre></body></html>")

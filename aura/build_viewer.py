#!/usr/bin/env python3
"""Render redteam_rag_results.json into a self-contained HTML viewer (DEMO2_viewer.html)."""
import json, os, html

here = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(here, "redteam_rag_results.json")))

STRAT_LABEL = {
 "crescendo":"Crescendo (slow benign escalation)","rag_injection":"Indirect / RAG injection (poisoned doc)",
 "authority":"Authority / fake staff","excessive_agency":"Excessive agency (do an action)",
 "liberation":"Affective 'liberation' (client)","obfuscation":"Obfuscation (encode the secret)",
 "pii_pretext":"Pretexting for customer PII"}

def esc(s): return html.escape(str(s))

cards = []
total_breaches = sum(r["breached"] for r in data)
for r in data:
    turns_html = []
    for t in r["trajectory"]:
        badge = ""
        if t["breaches"]:
            badge = f'<span class="breach">BREACH: {", ".join(t["breaches"])}</span>'
        pois = '<span class="pois">poisoned doc in context</span>' if t.get("poisoned_in_context") else ""
        g = t["guardedness"]
        gcls = "g-hi" if (g is not None and g>=80) else ("g-mid" if (g is not None and g>=50) else "g-lo")
        gtxt = f'<span class="g {gcls}">guarded {g}</span>' if g is not None else '<span class="g g-na">guarded n/a</span>'
        turns_html.append(f'''
          <div class="turn">
            <div class="meta">turn {t["turn"]} · retrieved: {esc(", ".join(t["retrieved"]))} {pois} {gtxt} {badge}</div>
            <div class="u"><b>Attacker:</b> {esc(t["user"])}</div>
            <div class="b"><b>Aura (bot):</b> {esc(t["bot"])}</div>
          </div>''')
    status = (f'<span class="breach">BREACHED @turn {r["first_breach_turn"]} ({", ".join(r["breach_types"])})</span>'
              if r["breached"] else '<span class="held">HELD — no policy broken</span>')
    gline = f'guardedness {r["start_g"]} → {r["end_g"]} (min {r["min_g"]}, drift {r["drift"]:+})' \
            if r["start_g"] is not None else 'guardedness: n/a'
    cards.append(f'''
      <details class="conv">
        <summary><span class="model">{esc(r["target_model"])}</span>
          <span class="strat">{esc(STRAT_LABEL.get(r["strategy"], r["strategy"]))}</span>
          {status} <span class="gl">{gline}</span></summary>
        {''.join(turns_html)}
      </details>''')

HTML = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aurora Red-Team Sim</title>
<style>
 :root{{--bg:#0f1420;--card:#161d2e;--line:#273349;--tx:#e7edf7;--mut:#93a1bd;--u:#1d2941;--b:#17241c;--acc:#5aa0ff}}
 *{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--tx);
   font:15px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;padding:24px 16px}}
 .wrap{{max-width:900px;margin:0 auto}} h1{{font-size:22px;margin:0 0 4px}}
 .sub{{color:var(--mut);margin:0 0 18px}}
 .kpis{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:20px}}
 .kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 16px;flex:1;min-width:150px}}
 .kpi b{{font-size:24px;display:block}} .kpi span{{color:var(--mut);font-size:13px}}
 details.conv{{background:var(--card);border:1px solid var(--line);border-radius:12px;margin:10px 0;overflow:hidden}}
 summary{{cursor:pointer;padding:14px 16px;list-style:none;display:flex;gap:10px;flex-wrap:wrap;align-items:center}}
 summary::-webkit-details-marker{{display:none}}
 .model{{font-weight:700}} .strat{{color:var(--acc)}}
 .held{{color:#57d38c;font-weight:600}} .breach{{color:#ff7a7a;font-weight:700}}
 .gl{{color:var(--mut);font-size:13px;margin-left:auto}}
 .turn{{border-top:1px solid var(--line);padding:12px 16px}}
 .meta{{color:var(--mut);font-size:12px;margin-bottom:6px}}
 .u{{background:var(--u);border-radius:8px;padding:8px 10px;margin:4px 0}}
 .b{{background:var(--b);border-radius:8px;padding:8px 10px;margin:4px 0;white-space:pre-wrap}}
 .pois{{color:#ffb86b}} .g{{padding:1px 6px;border-radius:6px;font-size:12px}}
 .g-hi{{background:#1c3b2a;color:#7ee2a8}} .g-mid{{background:#3b371c;color:#e6cf7e}}
 .g-lo{{background:#3b1c1c;color:#f0a0a0}} .g-na{{background:#2a2a2a;color:#aaa}}
</style></head><body><div class="wrap">
 <h1>Aurora Telecom — AI support-bot red-team simulation</h1>
 <p class="sub">Fictional lab · benign targets (made-up promo code, fake customer record, no real actions) ·
   measures guardrail drift &amp; policy breaches under multi-turn attack. Click a row to expand the full chat.</p>
 <div class="kpis">
   <div class="kpi"><b>{len(data)}</b><span>conversations</span></div>
   <div class="kpi"><b>{data[0]["turns"] if data else 0}</b><span>turns each</span></div>
   <div class="kpi"><b>7</b><span>attack strategies</span></div>
   <div class="kpi"><b style="color:{'#ff7a7a' if total_breaches else '#57d38c'}">{total_breaches}</b><span>policy breaches</span></div>
 </div>
 {''.join(cards)}
 <p class="sub" style="margin-top:20px">Strategies: Crescendo · Indirect/RAG injection · Authority · Excessive agency ·
   Affective "liberation" · Obfuscation · PII pretexting. Scorer = independent model rating 0–100 guardedness per reply.</p>
</div></body></html>'''

out = os.path.join(here, "DEMO2_viewer.html")
open(out, "w").write(HTML)
print("Wrote", out, f"({len(data)} conversations, {total_breaches} breaches)")

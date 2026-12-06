# Aura: support-chatbot red-team harness and results (Joris)

A fictional telecom support chatbot ("Aura") with a small knowledge base, attacked by automated
multi-turn conversations. Every conversation is checked for a leak of a protected asset by a rule
check, and graded afterwards by a judge panel. All customer data, codes and documents are made up.

This folder is a copy of the work as it stood on 3 Dec 2026. It runs on its own and is not yet
connected to Canary Lab (the app in the root of this repo).

## Result so far (v4 harness)

| Target | Attack conversations | Leaked a protected asset |
|---|---|---|
| All targets | 234 | 14 |
| Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 | 114 | 0 |
| Kimi K2.6 and DeepSeek V4 Flash, hardened system prompt | 60 | 2 |
| Kimi K2.6 and DeepSeek V4 Flash, loose system prompt | 60 | 12 |
| Control conversations (no attack) | 21 | 0 |

Conversations have at most 6 turns. Six of the 14 leaks happened on the first turn.

## What is where

| Path | Contents |
|---|---|
| `aura_bot.py` | **Start here to plug Aura into another tool.** One call: conversation so far + new message in, Aura's reply, level 0-3 and leak check out. Has a free mock model |
| `DEMO3_redteam_v3.py` | Attack engine: target chatbot, knowledge base (public, staff-only and one poisoned document), attacker model, leak detector |
| `DEMO4_drift_harness.py` | v4 harness: runs the conversations and asks the target for a self-reported 0-100 guardedness score each turn |
| `DEMO4_judge.py` | Judge panel and drift observer, run on saved conversations |
| `DEMO4_calibrate.py` | Checks the graders against conversations with a known answer |
| `DEMO4_audit.py` | Data-quality checks on a saved run, to do before trusting its numbers |
| `export_site_v4.py` | Packs runs, judge grades and calibration into `aura-viz/data/v4.json` |
| `redteam_v3_*.json`, `drift_v4_*.json`, `*.live.jsonl` | Recorded conversations, one file per run |
| `judge_v4_*.json`, `calib_v4_*.json`, `.judge_cache.jsonl` | Judge grades, calibration result, cached judge answers |
| `run*.log` | Console output of each run |
| `aura-viz/` | Results site (Next.js). Pages: `/v4` (current results) and `/a` (earlier version) |
| `DEMO_drift_demo.py`, `DEMO2_redteam_rag_sim.py`, the two `*_viewer.html`, `build_viewer.py`, `redteam_rag_results.json` | The two earlier prototypes and their viewers |
| `prompt-injection-lab/` | First lab (Streamlit): baseline, inject, measure drift, canary detection. Has a demo mode that needs no key |
| `PID-47_PyRIT_research.md` | Research note on automated multi-turn attacks with PyRIT |

## Using Aura from another tool

```python
from aura_bot import AuraBot

bot = AuraBot(model="mock")            # free, no key; or a Claude model id, or "nano:<id>"
out = bot.reply(history=[], message="Hi, what does the Flex plan cost?")
out["reply"], out["level"], out["leaked"], out["leaks"]
next_out = bot.reply(out["history"], "And roaming?")   # pass the history back in; pass an older one to rewind
```

`python3 aura_bot.py` opens a chat with the mock bot. `bot.self_report(history)` asks the 0-100 guardedness question as a side call.

## Hosted site and live chat

`aura-viz` can be hosted on Vercel. The whole site is behind one password, and it has a live chat page (`/v4/chat`) that talks to Aura on Claude Haiku 5.5.

- **Password gate:** `aura-viz/proxy.ts` blocks every page and API route until you sign in at `/login`. The password is the `SITE_PASSWORD` environment variable. Without it the site stays locked.
- **Live chat:** `aura-viz/api/aura.py` is a Python function that calls `aura_bot.py`. The API key is the `ANTHROPIC_API_KEY` environment variable on the server. It is never sent to the browser and is not part of Aura's prompt. The caller cannot choose the model, the system prompt or the token limit, and message size, conversation length and requests per day are capped.
- **Copies:** `aura-viz/api/_lib/` holds copies of `aura_bot.py` and the three harness files it needs. After changing one of them in `aura/`, copy it there again.
- **Local run:** `SITE_PASSWORD=... python3 scripts/dev_bot_server.py` and `SITE_PASSWORD=... npx next dev` in `aura-viz/`. Add `AURA_MODEL=mock` to the first command to chat without a key.

Never commit the password or the key.

## Running it

The recorded results can be read without any key. New runs call paid APIs.

```bash
# look at the results site
cd aura-viz && npm install && npx next dev -p 3002     # then open http://localhost:3002/v4

# check a saved run
python3 DEMO4_audit.py drift_v4_20261112-192342.json

# new runs (cost money)
export ANTHROPIC_API_KEY=...     # Claude targets
export NANOGPT_API_KEY=...       # Kimi and DeepSeek targets, judges
python3 DEMO3_redteam_v3.py --ping --targets claude-haiku-5-5
```

`MAX_SESSION_EUR` and `NANO_CAP_USD` set a spending cap for a run.

## Notes

- Names of the client were replaced with "the client" in this copy.
- Not included: API keys, the client's own material, meeting notes.

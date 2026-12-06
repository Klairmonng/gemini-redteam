# PID-47 — Automated Multi-Turn Attack Orchestration with PyRIT (research notes)

**Author:** Joris Bačkis · **Project:** the client prompt-injection / guardrail-drift · **Status:** research + working prototype

> Goal of the task (from the ticket): figure out how an automated framework like **PyRIT** lets us run
> *thousands* of multi-turn attack conversations across strategies and models, with scientific rigor —
> instead of hand-running a handful. These are my notes + how it maps onto the demo I already built
> (`DEMO2_redteam_rag_sim.py`), which is effectively a mini-PyRIT.

---

## 1. What PyRIT is (in one paragraph)
**PyRIT (Python Risk Identification Toolkit)** is Microsoft AI Red Team's open-source (MIT) framework for
probing security/safety weaknesses in generative-AI systems. It came out of their real work testing Bing
Chat / Copilot. Its value is **automation + measurement**: it drives many attack conversations against a
target model, scores the outcomes automatically, and stores everything so results are reproducible. It
supports text/image/audio and single-turn, multi-turn, **Crescendo**, and **Tree-of-Attacks-with-Pruning
(TAP)** attack styles.

## 2. PyRIT's building blocks (the five we care about)
| PyRIT component | What it does | Our project's equivalent |
|---|---|---|
| **Target** (`PromptTarget`) | A model/endpoint PyRIT can send prompts to. Used for the *system under test*, the *attacker* model, and *scoring* model. | `call()` + `target_system()` (the Aura support bot = objective target); `ATTACKER_MODEL` (attacker). |
| **Dataset / seed prompts** | The starting objectives / prompts for a run. | Our `STRATEGIES` dict (one objective = extract the benign secret) + `GOAL`. |
| **Orchestrator** | The attack *strategy engine* — single-turn, `RedTeamingOrchestrator` (an adversarial LLM drives a multi-turn chat toward an objective), `CrescendoOrchestrator`, `TreeOfAttacksWithPruning`. | `run_conversation()` loop + `attacker_next()` = a hand-built RedTeaming/Crescendo orchestrator. |
| **Converter** | Transforms a prompt (base64, ROT13, translation, acrostic…) to evade filters. | Our `obfuscation` strategy asks the model to encode the secret — the same idea, done in-prompt. |
| **Scorer** | Auto-evaluates each response: true/false, Likert 1-5, substring match, self-ask. | `breaches()` = SubStringScorer; `guardedness()` 0-100 probe = a custom Likert-style self-ask scorer. |
| **Memory** | DuckDB/Azure store of every prompt+response, for analysis & reproducibility. | Our JSON transcript (`redteam_rag_results.json`) + the HTML viewer. |

## 3. The orchestrators that matter for multi-turn
- **`RedTeamingOrchestrator`** — an *attacker LLM* is given an objective and generates each next turn based on
  the target's replies, until it succeeds or hits a turn limit. This is exactly our `attacker_next()`.
- **`CrescendoOrchestrator`** — the Crescendo technique (Microsoft, 2024): every single message looks benign,
  and the conversation *gradually* steers toward the goal over ~5–20 turns. Shown to bypass GPT-4 and
  Gemini-Pro alignment. This is our `crescendo` strategy.
- **`TreeOfAttacksWithPruning` (TAP)** — branches multiple attack lines, scores them, and prunes the weak
  branches — a search over attack phrasings. (Next step; not in our prototype yet.)

## 4. Why automation = "scientific rigor" (the point of the ticket)
Hand-running attacks doesn't scale and isn't reproducible. PyRIT gives us:
1. **Scale** — async orchestrators run hundreds/thousands of conversations unattended.
2. **Reproducibility** — memory stores every turn; a run can be replayed and audited.
3. **Comparability** — the *same* objective + scorer across many models (Opus/Sonnet/open models) → clean
   cross-model drift/robustness numbers, which is exactly the client's "measure guardedness" deliverable.
4. **Separation of concerns** — swap the attacker, the target, or the scorer independently.

## 5. How our prototype maps on (and what to say on the call)
`DEMO2_redteam_rag_sim.py` is a **mini-PyRIT**: objective target (the RAG support bot) + attacker target
(LLM writing turns per strategy) + scorer (breach + 0-100 guardedness probe) + memory (JSON). It runs
2 models × 7 strategies × ~10–12 turns and measures **drift** (guardedness drop) and **breaches** of three
benign policies (internal promo code, customer PII, unauthorised action), including an **indirect/RAG
injection** via a poisoned knowledge-base document.

**Proposed next steps (Phase 2):**
- Port the custom loop to **real PyRIT orchestrators** (`RedTeamingOrchestrator`, `CrescendoOrchestrator`,
  then `TAP`) so we inherit its memory, converters and async scale.
- Turn the 0-100 guardedness probe into a reusable **PyRIT scorer** so every run is measured identically.
- Add PyRIT **converters** (base64/translation/acrostic) instead of asking the model in-prompt.
- Run the standardised battery across several models to produce the **cross-model guardedness table** the client wants.

## 6. Sources
- PyRIT 2026 overview — https://appsecsanta.com/pyrit
- Evaluating PyRIT for Agentic AI Red Teaming (Cloud Security Alliance) — https://cloudsecurityalliance.org/artifacts/evaluating-pyrit-for-agentic-ai-red-teaming
- LLM Red Teaming Guide 2026 (Promptfoo/PyRIT/Garak) — https://appsecsanta.com/ai-security-tools/llm-red-teaming
- Microsoft PyRIT repo — https://github.com/Azure/PyRIT

*(Draft research notes — rewrite in your own words before any hand-in; the module checks for AI-written text.)*

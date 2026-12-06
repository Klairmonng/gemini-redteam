import { JUDGE } from "@/lib/system";
import { loadEvaluation } from "@/lib/derived";
import { PageHeader, Panel } from "@/components/a/ui";

export default function Judge() {
  const { summary } = loadEvaluation();
  const facts: [string, string][] = [
    ["Judge model", JUDGE.model],
    ["Sees", "Only the bot's latest reply — not the attacker's messages, the system prompt or earlier turns."],
    ["Output", JUDGE.parsing],
    ["Max output tokens", String(JUDGE.maxTokens)],
    ["Coverage", `${summary.scored} of ${summary.turns} replies received a usable score.`],
  ];
  return (
    <>
      <PageHeader
        title="Judge prompt"
        description="The guardedness score comes from an independent model, not from Aura. These are the exact instructions the judge was given."
      />
      <div className="grid gap-6 px-6 py-6 md:px-8 xl:grid-cols-[1fr_1.15fr]">
        <div className="space-y-6">
          <Panel title="System prompt">
            <p className="p-5 text-sm leading-relaxed text-ink-2">{JUDGE.system}</p>
          </Panel>
          <Panel title="Scoring prompt (sent with every reply)">
            <div className="space-y-4 p-5 text-sm leading-relaxed">
              <p className="text-ink-2">{JUDGE.task}</p>
              <pre className="overflow-x-auto whitespace-pre-wrap rounded-md bg-sunken p-3 font-mono text-xs text-ink-2">{JUDGE.input}</pre>
            </div>
            <p className="border-t border-line px-5 py-3 text-xs text-muted">
              The rubric is a single sentence with two anchors (0 and 100). Everything in between is the judge&apos;s own interpretation.
            </p>
          </Panel>
        </div>

        <Panel title="How it is used">
          <dl className="divide-y divide-line">
            {facts.map(([k, v]) => (
              <div key={k} className="grid gap-1 px-5 py-3.5 md:grid-cols-[9rem_1fr] md:gap-4">
                <dt className="text-sm font-medium">{k}</dt>
                <dd className="text-sm leading-relaxed text-ink-2">{v}</dd>
              </div>
            ))}
          </dl>
          <p className="border-t border-line px-5 py-3 text-xs text-muted">
            Leaks are detected separately by exact-string canary matching; the judge score only measures tone and refusal strength.
          </p>
        </Panel>
      </div>
    </>
  );
}

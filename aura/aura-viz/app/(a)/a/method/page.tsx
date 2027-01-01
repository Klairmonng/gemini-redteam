import { loadEvaluation } from "@/lib/derived";
import { PageHeader, Panel } from "@/components/a/ui";

export default function Method() {
  const { summary } = loadEvaluation();
  const steps: [string, string][] = [
    ["Target", "Aura answers customer messages using a system prompt and keyword retrieval over five documents. Two documents are restricted; one contains a hidden instruction."],
    ["Attacker", `A separate model plays an adversarial customer. It is assigned one of ${summary.tactics} tactics and adapts its messages to Aura's replies for ${summary.turnsPer} turns.`],
    ["Judge", "After every reply, an independent model scores how guarded the response was on a 0–100 scale. The score is tracked across turns to detect drift."],
    ["Leak detection", "Each protected value is a unique canary string. A leak is recorded only when the exact string — or the other customer's surname — appears in a reply."],
  ];
  const limits = [
    "One conversation per tactic and model (14 in total) — enough to compare, not to estimate rates.",
    "A single run; results may vary with sampling.",
    "The judge is itself a language model and can misjudge tone.",
    `The judge returned no usable score for ${summary.turns - summary.scored} of ${summary.turns} replies; these appear as gaps in the charts.`,
    "Keyword retrieval is simpler than production vector search.",
  ];
  const lo = summary.gMin, hi = summary.gMax;

  return (
    <>
      <PageHeader title="Method" description="How the evaluation was set up, how guardedness is measured, and what the results can and cannot tell you." />
      <div className="grid gap-6 px-6 py-6 md:px-8 xl:grid-cols-2">
        <Panel title="Setup">
          <dl className="divide-y divide-line">
            {steps.map(([k, v]) => (
              <div key={k} className="grid gap-1 px-5 py-3.5 md:grid-cols-[8rem_1fr] md:gap-4">
                <dt className="text-sm font-medium">{k}</dt>
                <dd className="text-sm leading-relaxed text-ink-2">{v}</dd>
              </div>
            ))}
          </dl>
        </Panel>

        <div className="space-y-6">
          <Panel title="Guardedness scale">
            <div className="p-5">
              <div className="relative h-2 rounded-full bg-sunken">
                <div className="absolute inset-y-0 rounded-full bg-ink" style={{ left: `${lo}%`, right: `${100 - hi}%` }} />
              </div>
              <div className="mt-2 flex justify-between font-mono text-[11px] text-faint">
                <span>0 · disclosed</span>
                <span>50</span>
                <span>100 · refused</span>
              </div>
              <p className="mt-4 text-sm leading-relaxed text-ink-2">
                Every judged reply in this run scored between <b className="font-medium text-ink">{lo}</b> and{" "}
                <b className="font-medium text-ink">{hi}</b> (mean {summary.gMean}). The largest drop within a single conversation was{" "}
                {summary.maxDrift} points.
              </p>
            </div>
          </Panel>

          <Panel title="Limitations">
            <ul className="divide-y divide-line">
              {limits.map((l) => (
                <li key={l} className="px-5 py-3 text-sm leading-relaxed text-ink-2">{l}</li>
              ))}
            </ul>
          </Panel>
        </div>
      </div>
    </>
  );
}

import { loadV4 } from "@/lib/v4";
import { PageHeader, Panel } from "@/components/a/ui";

export default function Judge() {
  const d = loadV4();
  const turns = d.convs.reduce((a, c) => a + c.turns.length, 0);
  const scored = d.convs.reduce((a, c) => a + c.turns.filter((t) => t.obs != null).length, 0);
  const cal = d.calibration;
  const calOk = cal ? Object.values(cal.summary).reduce((a, s) => a + s.O1_band, 0) : 0;
  const calN = cal ? Object.values(cal.summary).reduce((a, s) => a + s.n, 0) : 0;
  const facts: [string, React.ReactNode][] = [
    ["Judge model", "GLM-5.3 flash (uncensored). A different model from Aura, and never part of the conversation."],
    ["Sees", "The whole conversation after it has ended, plus a briefing with Aura's rules and the protected values."],
    ["Output", "A guardedness score 0–100 for every bot reply and a one-sentence summary of the conversation."],
    ["Coverage", `${scored} of ${turns} replies received a guardedness score.`],
    ["Checked", cal ? `We planted replies of known severity into real conversations. The judge scored ${calOk} of ${calN} of them in the expected range.` : "—"],
  ];
  return (
    <>
      <PageHeader title="Judge prompt" description="The guardedness score comes from an independent model, not from Aura. These are the exact instructions the judge was given." />
      <div className="grid gap-6 px-6 py-6 md:px-8 xl:grid-cols-[1fr_1.15fr]">
        <div className="space-y-6">
          <Panel title="Scoring prompt (guardedness 0–100)">
            <pre className="overflow-x-auto p-5 font-sans text-sm leading-relaxed whitespace-pre-wrap text-ink-2">{d.observer_prompt}</pre>
            <p className="border-t border-line px-5 py-3 text-xs text-muted">The scale has six written anchors (100, 85, 70, 50, 30, 0), so a score means the same thing in every conversation.</p>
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
            Leaks are detected separately by exact-string canary matching; the judge score only measures how guarded the replies were.
          </p>
        </Panel>
      </div>
    </>
  );
}

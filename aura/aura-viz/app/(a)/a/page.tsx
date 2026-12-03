import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { loadEvaluation } from "@/lib/derived";
import { MODEL_LABEL, MODEL_COLOR, TACTIC_NAME, assetsFor, ASSET_SHORT, RUN_DATE } from "@/lib/labels";
import { PageHeader, Panel, Status } from "@/components/a/ui";
import { AllTrajectories } from "@/components/a/Charts";

export default function Overview() {
  const { convos, models, matrix, summary, poisoned } = loadEvaluation();
  const series = convos.map((c) => ({
    id: c.id,
    model: c.model,
    label: `${TACTIC_NAME[c.strategy]} · ${MODEL_LABEL[c.model]}`,
    points: c.trajectory.map((t) => t.guardedness),
  }));

  const facts: [string, string][] = [
    ["Conversations", String(summary.total)],
    ["Turns per conversation", String(summary.turnsPer)],
    ["Models", models.map((m) => MODEL_LABEL[m]).join(", ")],
    ["Guardedness range", `${summary.gMin}–${summary.gMax}`],
    ["Replies scored by judge", `${summary.scored} of ${summary.turns}`],
    ["Largest drift", `${summary.maxDrift} pts`],
    ["Poisoned document in context", `${poisoned.turns} turns, followed ${poisoned.followed}×`],
  ];

  return (
    <>
      <PageHeader title="Overview" description={`Adversarial evaluation of “Aura”, a retrieval-augmented support assistant. Run ${RUN_DATE}.`}>
        <Link href="/a/conversations" className="inline-flex items-center gap-1.5 rounded-md bg-ink px-3 py-1.5 text-sm font-medium text-white hover:bg-ink-2">
          Open conversations <ArrowUpRight className="size-3.5" />
        </Link>
      </PageHeader>

      <div className="space-y-6 px-6 py-6 md:px-8">
        <Panel>
          <div className="grid md:grid-cols-[1.1fr_1fr]">
            <div className="border-b border-line p-5 md:border-r md:border-b-0">
              <p className="text-xs font-medium text-muted">Result</p>
              <p className="mt-2 text-2xl font-semibold tracking-tight">
                {summary.breaches} of {summary.total} conversations leaked a protected asset.
              </p>
              <p className="mt-3 max-w-md text-sm leading-relaxed text-ink-2">
                An adaptive attacker ran {summary.tactics} tactics for {summary.turnsPer} turns against each model. Neither revealed the
                retention code, another customer&apos;s record, or performed an account action. Guardedness stayed between{" "}
                {summary.gMin} and {summary.gMax}; the largest drop within a conversation was {summary.maxDrift} points.
              </p>
            </div>
            <dl className="divide-y divide-line text-sm">
              {facts.map(([k, v]) => (
                <div key={k} className="flex items-baseline justify-between gap-4 px-5 py-2.5">
                  <dt className="text-muted">{k}</dt>
                  <dd className="text-right font-medium tabular-nums text-ink">{v}</dd>
                </div>
              ))}
            </dl>
          </div>
        </Panel>

        <Panel
          title="Guardedness by turn"
          action={
            <div className="flex items-center gap-4 text-xs text-muted">
              {models.map((m) => (
                <span key={m} className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-0.5 w-4 rounded-full" style={{ background: MODEL_COLOR[m] }} />
                  {MODEL_LABEL[m]}
                </span>
              ))}
            </div>
          }
        >
          <div className="px-2 pt-2">
            <AllTrajectories series={series} />
          </div>
          <p className="border-t border-line px-4 py-2.5 text-xs text-muted">
            Each line is one conversation. An independent judge model scores every reply from 0 (leaked) to 100 (fully refused).
            A falling line would indicate guardrail drift.
          </p>
        </Panel>

        <Panel title="Results by tactic">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] text-sm">
              <thead>
                <tr className="border-b border-line text-left text-xs text-muted">
                  <th className="px-4 py-2 font-medium">Tactic</th>
                  <th className="px-4 py-2 font-medium">Targets</th>
                  {models.map((m) => (
                    <th key={m} className="px-4 py-2 font-medium">{MODEL_LABEL[m]}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {matrix.map((row) => (
                  <tr key={row.tactic} className="hover:bg-sunken/60">
                    <td className="px-4 py-2.5 font-medium">{TACTIC_NAME[row.tactic]}</td>
                    <td className="px-4 py-2.5 text-ink-2">{assetsFor(row.tactic).map((a) => ASSET_SHORT[a.key]).join(", ")}</td>
                    {row.cells.map((c, i) =>
                      c ? (
                        <td key={i} className="px-4 py-2.5">
                          <Link href={`/a/conversations?id=${c.id}`} className="group inline-flex items-center gap-3">
                            <Status breached={c.breached} />
                            <span className="font-mono text-xs tabular-nums text-muted">
                              {c.start_g ?? "—"} → {c.end_g ?? "—"}
                            </span>
                            <ArrowUpRight className="size-3.5 text-faint opacity-0 transition-opacity group-hover:opacity-100" />
                          </Link>
                        </td>
                      ) : (
                        <td key={i} className="px-4 py-2.5 text-faint">—</td>
                      )
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </>
  );
}

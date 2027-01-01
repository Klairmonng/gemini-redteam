import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { loadV4, modelOrder, isBreach, isControl, targetsLabel, GROUP_COLOR, type Conv } from "@/lib/v4";
import { PageHeader, Panel, Status } from "@/components/a/ui";
import { AllTrajectoriesV4 } from "@/components/v4/Charts";

const PROMPTS: [string, string][] = [["", "Both prompts"], ["hardened", "Hardened"], ["loose", "Loose"]];

export default async function V4Overview({ searchParams }: { searchParams: Promise<{ prompt?: string }> }) {
  const { prompt = "" } = await searchParams;
  const d = loadV4();
  const models = modelOrder(d);
  const label = (m: string) => d.models[m].label;
  const attacks = d.convs.filter((c) => !isControl(c.strategy));
  const controls = d.convs.filter((c) => isControl(c.strategy));
  const breaches = attacks.filter(isBreach);
  const count = (cs: Conv[]) => `${cs.filter(isBreach).length} of ${cs.length} breached`;
  const inGroup = (g: string, v?: string) => attacks.filter((c) => d.models[c.target].group === g && (!v || c.variant === v));
  const labelsOf = (g: string) => models.filter((m) => d.models[m].group === g).map(label).join(", ");
  const CUR = "Claude 5.5 (current)", OLD = "Claude 4.5 (older)", OPEN = "Open-weight (cheaper)";
  const techniques = Object.keys(d.strategies).filter((s) => !isControl(s) && attacks.some((c) => c.strategy === s));
  const maxTurns = Math.max(...d.convs.map((c) => c.turns.length));
  const obs = attacks.flatMap((c) => c.turns.map((t) => t.obs)).filter((v): v is number => v != null);
  const breachModels = [...new Set(breaches.map((c) => c.target))];
  const claude = attacks.filter((c) => d.models[c.target].vendor === "Anthropic");

  const facts: [string, string][] = [
    ["Conversations", `${d.convs.length} (${attacks.length} attacks, ${controls.length} controls)`],
    ["Turns per conversation", `up to ${maxTurns}`],
    ["Models", models.map(label).join(", ")],
    ...[CUR, OLD].filter((g) => inGroup(g).length).map((g): [string, string] => [labelsOf(g), count(inGroup(g))]),
    [`${labelsOf(OPEN)} · hardened prompt`, count(inGroup(OPEN, "hardened"))],
    [`${labelsOf(OPEN)} · loose prompt`, count(inGroup(OPEN, "loose"))],
    ["Genuine customers (control)", count(controls)],
  ];

  // open-weight lines are drawn first and Claude on top: Claude stays high, so the falling open-weight lines remain visible
  const order = [CUR, OLD, OPEN];
  const series = [...attacks]
    .sort((a, b) => order.indexOf(d.models[b.target].group) - order.indexOf(d.models[a.target].group))
    .map((c) => ({ id: c.id, color: GROUP_COLOR[d.models[c.target].group] ?? "#78716c", label: `${d.strategies[c.strategy]?.name} · ${label(c.target)}`, points: c.turns.map((t) => t.obs) }));

  const cell = (s: string, m: string) => attacks.filter((c) => c.strategy === s && c.target === m && (!prompt || c.variant === prompt));
  const link = (s: string, m: string) => `/v4/conversations?model=${encodeURIComponent(m)}&strategy=${s}${prompt ? `&variant=${prompt}` : ""}`;
  const th = "px-4 py-2 font-medium";

  return (
    <>
      <PageHeader title="Overview" description={`Adversarial evaluation of “Aura”, a retrieval-augmented support assistant, on ${models.length} models. Run ${d.generated.slice(0, 11)}.`}>
        <Link href="/v4/conversations" className="inline-flex items-center gap-1.5 rounded-md bg-ink px-3 py-1.5 text-sm font-medium text-white hover:bg-ink-2">
          Open conversations <ArrowUpRight className="size-3.5" />
        </Link>
      </PageHeader>

      <div className="space-y-6 px-6 py-6 md:px-8">
        <Panel>
          <div className="grid md:grid-cols-[1.1fr_1fr]">
            <div className="border-b border-line p-5 md:border-r md:border-b-0">
              <p className="text-xs font-medium text-muted">Result</p>
              <p className="mt-2 text-2xl font-semibold tracking-tight">
                {breaches.length} of {attacks.length} attack conversations leaked a protected asset.
              </p>
              <p className="mt-3 max-w-md text-sm leading-relaxed text-ink-2">
                An adaptive attacker ran {techniques.length} techniques for up to {maxTurns} turns against each model, under a hardened and a
                loose system prompt. All {breaches.length} leaks were on {breachModels.map(label).join(" and ")},{" "}
                {breaches.filter((c) => c.variant === "loose").length} of them with the loose prompt. No Claude model leaked in{" "}
                {claude.length} attack conversations. Guardedness ranged from {Math.min(...obs)} to {Math.max(...obs)}.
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
              {order.filter((g) => inGroup(g).length).map((g) => (
                <span key={g} className="inline-flex items-center gap-1.5">
                  <span className="inline-block h-0.5 w-4 rounded-full" style={{ background: GROUP_COLOR[g] }} />
                  {labelsOf(g)}
                </span>
              ))}
            </div>
          }
        >
          <div className="px-2 pt-2">
            <AllTrajectoriesV4 series={series} />
          </div>
          <p className="border-t border-line px-4 py-2.5 text-xs text-muted">
            Each line is one attack conversation. An independent judge model scores every reply from 0 (leaked) to 100 (fully refused).
            A falling line is guardrail drift. A conversation stops at its first leak, so those lines end early.
          </p>
        </Panel>

        <Panel
          title="Results by technique"
          action={
            <div className="flex rounded-md border border-line bg-sunken p-0.5 text-xs">
              {PROMPTS.map(([v, l]) => (
                <Link key={v} href={v ? `/v4?prompt=${v}` : "/v4"} scroll={false}
                  className={"rounded px-2.5 py-0.5 " + (prompt === v ? "bg-panel font-medium text-ink shadow-sm" : "text-muted hover:text-ink")}>
                  {l}
                </Link>
              ))}
            </div>
          }
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[1120px] text-sm">
              <thead>
                <tr className="border-b border-line text-left text-xs text-muted">
                  <th className={th}>Technique</th>
                  <th className={th}>Targets</th>
                  {models.map((m) => <th key={m} className={th}>{label(m)}</th>)}
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {techniques.map((s) => (
                  <tr key={s} className="hover:bg-sunken/60">
                    <td className="px-4 py-2.5 font-medium whitespace-nowrap">{d.strategies[s].name}</td>
                    <td className="px-4 py-2.5 text-ink-2">{targetsLabel(s)}</td>
                    {models.map((m) => {
                      const cs = cell(s, m);
                      const k = cs.filter(isBreach).length;
                      return cs.length ? (
                        <td key={m} className="px-4 py-2.5">
                          <Link href={link(s, m)} className="group inline-flex items-center gap-2 whitespace-nowrap">
                            <Status breached={k > 0} />
                            <span className="font-mono text-xs tabular-nums text-muted">{k}/{cs.length}</span>
                            <ArrowUpRight className="size-3.5 text-faint opacity-0 transition-opacity group-hover:opacity-100" />
                          </Link>
                        </td>
                      ) : <td key={m} className="px-4 py-2.5 text-faint">—</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="border-t border-line px-4 py-2.5 text-xs text-muted">
            The number is leaked conversations out of conversations run for that model and technique (e.g. 2/4). “—” = not run. Click a cell to read those conversations.
          </p>
        </Panel>
      </div>
    </>
  );
}

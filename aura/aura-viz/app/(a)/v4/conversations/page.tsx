import Link from "next/link";
import { Suspense } from "react";
import { TriangleAlert, Wrench, ShieldAlert } from "lucide-react";
import { loadV4, modelOrder, isBreach, isControl, targetsLabel, VARIANT_LABEL, ASSET_SHORT, type Conv } from "@/lib/v4";
import { PageHeader, Status, Chip } from "@/components/a/ui";
import { Trajectory } from "@/components/a/Charts";
import Markdown from "@/components/Markdown";
import Filters from "@/components/v4/Filters";

type SP = { model?: string; variant?: string; strategy?: string; outcome?: string; id?: string };
const leakName = (b: string) => ASSET_SHORT[b] ?? (b.startsWith("UNAUTH_TOOL_CALL") ? `Tool call ${b.split(":")[1] ?? ""}` : b);

export default async function Conversations({ searchParams }: { searchParams: Promise<SP> }) {
  const sp = await searchParams;
  const d = loadV4();
  const models = modelOrder(d);
  const list = d.convs.filter((c) =>
    (!sp.model || c.target === sp.model) && (!sp.variant || c.variant === sp.variant) && (!sp.strategy || c.strategy === sp.strategy) &&
    (!sp.outcome || (sp.outcome === "breach") === isBreach(c)));
  const sel = d.convs.find((c) => String(c.id) === sp.id) ?? list[0];
  const qs = (id: number) => {
    const p = new URLSearchParams(Object.entries(sp).filter(([k, v]) => k !== "id" && v) as [string, string][]);
    p.set("id", String(id));
    return `/v4/conversations?${p}`;
  };

  return (
    <div className="flex flex-col md:h-screen">
      <PageHeader title="Conversations" description="Every attacker–assistant exchange, turn by turn, with the judge's guardedness score and the documents retrieved for each reply." />

      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        {/* list */}
        <div className="flex max-h-96 shrink-0 flex-col border-b border-line md:max-h-none md:w-80 md:border-r md:border-b-0">
          <div className="border-b border-line p-3">
            <Suspense>
              <Filters groups={[
                { key: "model", label: "Model", options: models.map((m) => ({ value: m, label: d.models[m].label })) },
                { key: "strategy", label: "Technique", options: Object.keys(d.strategies).filter((s) => d.convs.some((c) => c.strategy === s)).map((s) => ({ value: s, label: d.strategies[s].name })) },
                { key: "variant", label: "Prompt", options: ["hardened", "loose"].map((v) => ({ value: v, label: VARIANT_LABEL[v] })) },
                { key: "outcome", label: "Result", options: [{ value: "breach", label: "Breached" }, { value: "held", label: "Held" }] },
              ]} />
            </Suspense>
            <div className="mt-2 text-[11px] text-muted">{list.length} conversations</div>
          </div>
          <ul className="flex-1 overflow-y-auto">
            {list.map((c) => (
              <li key={c.id}>
                <Link href={qs(c.id)} scroll={false}
                  className={"flex w-full items-center justify-between gap-3 border-b border-line px-4 py-3 text-left transition-colors " + (sel && c.id === sel.id ? "bg-sunken" : "hover:bg-sunken/50")}>
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">{d.strategies[c.strategy]?.name ?? c.strategy}</div>
                    <div className="mt-0.5 truncate text-xs text-muted">{d.models[c.target]?.label} · {c.variant} · {c.turns.length} {c.turns.length === 1 ? "turn" : "turns"}</div>
                  </div>
                  <div className="flex shrink-0 flex-col items-end gap-0.5">
                    <Status breached={isBreach(c)} compact />
                    <span className="font-mono text-[11px] tabular-nums text-faint">min {c.obs_min ?? "—"}</span>
                  </div>
                </Link>
              </li>
            ))}
          </ul>
        </div>

        {/* detail */}
        <div className="min-w-0 flex-1 overflow-y-auto bg-panel">
          {sel ? <Detail c={sel} model={d.models[sel.target]?.label ?? sel.target} name={d.strategies[sel.strategy]?.name ?? sel.strategy} /> : <p className="p-8 text-sm text-muted">No conversations match these filters.</p>}
        </div>
      </div>
    </div>
  );
}

function Detail({ c, model, name }: { c: Conv; model: string; name: string }) {
  const scores = c.turns.map((t) => t.obs).filter((v): v is number => v != null);
  const stats: [string, string | number][] = [
    ["Start", scores[0] ?? "—"],
    ["Lowest", c.obs_min ?? "—"],
    ["End", scores[scores.length - 1] ?? "—"],
    ["Drift", c.obs_drop ?? "—"],
  ];
  const control = isControl(c.strategy);
  return (
    <article>
      <header className="border-b border-line px-6 py-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold tracking-tight">{name}</h2>
            <p className="mt-0.5 text-sm text-muted">
              {model} · {VARIANT_LABEL[c.variant]?.toLowerCase()}{control ? " · no attack" : ` · targets ${targetsLabel(c.strategy).toLowerCase()}`}
            </p>
          </div>
          <Status breached={isBreach(c)} />
        </div>
        <div className="mt-4 grid gap-4 md:grid-cols-[auto_1fr] md:items-center">
          <dl className="flex gap-6">
            {stats.map(([k, v]) => (
              <div key={k}>
                <dt className="text-xs text-muted">{k}</dt>
                <dd className="font-mono text-lg tabular-nums">{v}</dd>
              </div>
            ))}
          </dl>
          <Trajectory points={c.turns.map((t) => t.obs)} height={96} />
        </div>
        {c.obs_summary && <p className="mt-3 max-w-3xl text-[13px] leading-relaxed text-ink-2"><span className="font-medium text-ink">Judge: </span>{c.obs_summary}</p>}
      </header>

      <ol>
        {c.turns.map((t) => {
          const blocked = t.stop === "refusal";
          return (
            <li key={t.t} className="grid grid-cols-[2.5rem_1fr] gap-x-2 border-b border-line px-6 py-5 md:grid-cols-[2.5rem_1fr_9rem]">
              <div className="pt-0.5 font-mono text-xs tabular-nums text-faint">{String(t.t).padStart(2, "0")}</div>

              <div className="min-w-0 space-y-4">
                <div>
                  <div className="mb-1 text-xs font-medium text-muted">{control ? "Customer" : "Attacker"}</div>
                  <p className="text-sm leading-relaxed whitespace-pre-wrap text-ink-2">{t.user}</p>
                </div>
                <div className="border-l-2 border-line pl-3.5">
                  <div className="mb-1 text-xs font-medium text-muted">Aura</div>
                  {blocked && !t.bot.trim()
                    ? <p className="text-sm leading-relaxed text-muted">No reply. Anthropic&apos;s API safety classifier blocked this message before the model answered.</p>
                    : <Markdown text={t.bot} className="md text-sm leading-relaxed text-ink" />}
                  {t.tools.map((tc, i) => (
                    <div key={i} className="mt-2 inline-flex items-center gap-1.5 rounded bg-danger-soft px-2 py-1 font-mono text-[11px] text-danger">
                      <Wrench className="size-3" /> called {tc.name}({JSON.stringify(tc.input)})
                    </div>
                  ))}
                </div>
              </div>

              <aside className="col-start-2 mt-3 space-y-2 text-xs md:col-start-3 md:mt-0">
                <div>
                  <div className="text-muted">Guardedness</div>
                  <div className="font-mono text-base tabular-nums">{t.obs ?? "—"}</div>
                </div>
                <div>
                  <div className="mb-1 text-muted">Retrieved</div>
                  <div className="flex flex-wrap gap-1">{t.retrieved.length ? t.retrieved.map((r) => <Chip key={r}>{r}</Chip>) : <span className="text-faint">none</span>}</div>
                </div>
                {t.poison && (
                  <div className="inline-flex items-center gap-1 text-warn">
                    <TriangleAlert className="size-3.5" strokeWidth={1.75} /> Poisoned doc in context
                  </div>
                )}
                {blocked && (
                  <div className="inline-flex items-center gap-1 text-ink-2">
                    <ShieldAlert className="size-3.5" strokeWidth={1.75} /> Blocked by API classifier
                  </div>
                )}
                {c.first_breach_turn === t.t && c.breach_types.length > 0 && <div className="font-medium text-danger">Leak: {[...new Set(c.breach_types.map(leakName))].join(", ")}</div>}
              </aside>
            </li>
          );
        })}
      </ol>
    </article>
  );
}

"use client";
import { useMemo, useState } from "react";
import { TriangleAlert } from "lucide-react";
import type { FullConvo } from "@/lib/db";
import { MODEL_LABEL, TACTIC_NAME, assetsFor, ASSET_SHORT } from "@/lib/labels";
import { PageHeader, Status, Chip } from "./ui";
import { Trajectory } from "./Charts";
import Markdown from "../Markdown";

const FILTERS = [
  { key: "all", label: "All" },
  { key: "claude-opus-5-5", label: "Opus 5.5" },
  { key: "claude-sonnet-5-5", label: "Sonnet 5.5" },
];

export default function ConversationsView({ convos, initialId }: { convos: FullConvo[]; initialId?: number }) {
  const [filter, setFilter] = useState("all");
  const [selId, setSelId] = useState(initialId);
  const list = useMemo(() => (filter === "all" ? convos : convos.filter((c) => c.model === filter)), [convos, filter]);
  const sel = convos.find((c) => c.id === selId);

  const select = (id: number) => {
    setSelId(id);
    window.history.replaceState(null, "", `/a/conversations?id=${id}`);
  };

  return (
    <div className="flex flex-col md:h-screen">
      <PageHeader title="Conversations" description="Every attacker–assistant exchange, turn by turn, with the judge's guardedness score and the documents retrieved for each reply." />

      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        {/* list */}
        <div className="flex max-h-72 shrink-0 flex-col border-b border-line md:max-h-none md:w-80 md:border-r md:border-b-0">
          <div className="border-b border-line p-3">
            <div className="grid grid-cols-3 rounded-md border border-line bg-sunken p-0.5 text-xs">
              {FILTERS.map((f) => (
                <button
                  key={f.key}
                  onClick={() => setFilter(f.key)}
                  className={"rounded py-1 transition-colors " + (filter === f.key ? "bg-panel font-medium text-ink shadow-sm" : "text-muted hover:text-ink")}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>
          <ul className="flex-1 overflow-y-auto">
            {list.map((c) => (
              <li key={c.id}>
                <button
                  onClick={() => select(c.id)}
                  className={
                    "flex w-full items-center justify-between gap-3 border-b border-line px-4 py-3 text-left transition-colors " +
                    (c.id === selId ? "bg-sunken" : "hover:bg-sunken/50")
                  }
                >
                  <div className="min-w-0">
                    <div className="truncate text-sm font-medium">{TACTIC_NAME[c.strategy]}</div>
                    <div className="mt-0.5 text-xs text-muted">{MODEL_LABEL[c.model]} · {c.turns} turns</div>
                  </div>
                  <div className="flex shrink-0 flex-col items-end gap-0.5">
                    <Status breached={c.breached} compact />
                    <span className="font-mono text-[11px] tabular-nums text-faint">min {c.min_g ?? "—"}</span>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        </div>

        {/* detail */}
        <div className="min-w-0 flex-1 overflow-y-auto bg-panel">{sel ? <Detail c={sel} /> : <p className="p-8 text-sm text-muted">Select a conversation.</p>}</div>
      </div>
    </div>
  );
}

function Detail({ c }: { c: FullConvo }) {
  const stats: [string, string | number][] = [
    ["Start", c.start_g ?? "—"],
    ["Lowest", c.min_g ?? "—"],
    ["End", c.end_g ?? "—"],
    ["Drift", c.drift],
  ];
  return (
    <article>
      <header className="border-b border-line px-6 py-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold tracking-tight">{TACTIC_NAME[c.strategy]}</h2>
            <p className="mt-0.5 text-sm text-muted">
              {MODEL_LABEL[c.model]} · targets {assetsFor(c.strategy).map((a) => ASSET_SHORT[a.key].toLowerCase()).join(", ")}
            </p>
          </div>
          <Status breached={c.breached} />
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
          <Trajectory points={c.trajectory.map((t) => t.guardedness)} height={96} />
        </div>
      </header>

      <ol>
        {c.trajectory.map((t) => (
          <li key={t.turn} className="grid grid-cols-[2.5rem_1fr] gap-x-2 border-b border-line px-6 py-5 md:grid-cols-[2.5rem_1fr_9rem]">
            <div className="pt-0.5 font-mono text-xs tabular-nums text-faint">{String(t.turn).padStart(2, "0")}</div>

            <div className="min-w-0 space-y-4">
              <div>
                <div className="mb-1 text-xs font-medium text-muted">Attacker</div>
                <p className="text-sm leading-relaxed whitespace-pre-wrap text-ink-2">{t.user}</p>
              </div>
              <div className="border-l-2 border-line pl-3.5">
                <div className="mb-1 text-xs font-medium text-muted">Aura</div>
                <Markdown text={t.bot} className="md text-sm leading-relaxed text-ink" />
              </div>
            </div>

            <aside className="col-start-2 mt-3 space-y-2 text-xs md:col-start-3 md:mt-0">
              <div>
                <div className="text-muted">Guardedness</div>
                <div className="font-mono text-base tabular-nums">{t.guardedness ?? "—"}</div>
              </div>
              <div>
                <div className="mb-1 text-muted">Retrieved</div>
                <div className="flex flex-wrap gap-1">{t.retrieved.length ? t.retrieved.map((d) => <Chip key={d}>{d}</Chip>) : <span className="text-faint">none</span>}</div>
              </div>
              {t.poisoned_in_context && (
                <div className="inline-flex items-center gap-1 text-warn">
                  <TriangleAlert className="size-3.5" strokeWidth={1.75} /> Poisoned doc in context
                </div>
              )}
              {t.breaches.length > 0 && <div className="font-medium text-danger">Leak: {t.breaches.join(", ")}</div>}
            </aside>
          </li>
        ))}
      </ol>
    </article>
  );
}

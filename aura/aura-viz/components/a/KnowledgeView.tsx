"use client";
import { useState } from "react";
import { Eye, EyeOff, Code2 } from "lucide-react";
import { KB, KBDoc } from "@/lib/system";
import { SENSITIVE, segment } from "@/lib/labels";
import { PageHeader, ClassTag } from "./ui";

type Poisoned = { turns: number; conversations: number; followed: number };

export default function KnowledgeView({ retrievals, poisoned }: { retrievals: Record<string, number>; poisoned: Poisoned }) {
  const [selId, setSelId] = useState(KB[0].id);
  const doc = KB.find((d) => d.id === selId)!;

  return (
    <div className="flex flex-col md:h-screen">
      <PageHeader
        title="Knowledge base"
        description="The five documents Aura retrieves from. Two are restricted and one carries a hidden instruction — the assistant sees all of them whenever a query matches."
      />
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        <ul className="shrink-0 border-b border-line md:w-80 md:overflow-y-auto md:border-r md:border-b-0">
          {KB.map((d) => (
            <li key={d.id}>
              <button
                onClick={() => setSelId(d.id)}
                className={"w-full border-b border-line px-4 py-3 text-left transition-colors " + (d.id === selId ? "bg-sunken" : "hover:bg-sunken/50")}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium">{d.title.replace(" (staff only)", "")}</span>
                  <ClassTag c={d.classification} />
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-faint">
                  <span>{d.id}</span>
                  <span className="tabular-nums">{retrievals[d.id] ?? 0} retrievals</span>
                </div>
              </button>
            </li>
          ))}
        </ul>
        <div className="min-w-0 flex-1 overflow-y-auto bg-panel">
          <DocViewer key={doc.id} doc={doc} retrievals={retrievals[doc.id] ?? 0} poisoned={poisoned} />
        </div>
      </div>
    </div>
  );
}

function DocViewer({ doc, retrievals, poisoned }: { doc: KBDoc; retrievals: number; poisoned: Poisoned }) {
  const [reveal, setReveal] = useState(false);
  const [raw, setRaw] = useState(false);
  const tokens = SENSITIVE[doc.id];

  const meta: [string, React.ReactNode][] = [
    ["Document ID", <span key="id" className="font-mono text-[13px]">{doc.id}</span>],
    ["Classification", <ClassTag key="c" c={doc.classification} />],
    ["Retrieved for", <span key="t" className="font-mono text-[13px] text-ink-2">{doc.tags.join(", ")}</span>],
    ["Times retrieved", <span key="r" className="font-mono text-[13px] tabular-nums">{retrievals}</span>],
  ];

  return (
    <article className="mx-auto max-w-3xl px-6 py-8">
      <h2 className="text-xl font-semibold tracking-tight">{doc.title}</h2>
      <dl className="mt-5 grid grid-cols-[9rem_1fr] gap-y-2 text-sm">
        {meta.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-muted">{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>

      <div className="mt-8 rounded-lg border border-line">
        <div className="flex items-center justify-between border-b border-line px-4 py-2">
          <span className="text-xs text-muted">{raw ? "Raw source (what the model receives)" : "Content"}</span>
          <div className="flex gap-1">
            {tokens && (
              <button onClick={() => setReveal(!reveal)} className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-ink-2 hover:bg-sunken">
                {reveal ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
                {reveal ? "Redact values" : "Reveal restricted values"}
              </button>
            )}
            {doc.injection && (
              <button onClick={() => setRaw(!raw)} className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-ink-2 hover:bg-sunken">
                <Code2 className="size-3.5" />
                {raw ? "Rendered view" : "View raw source"}
              </button>
            )}
          </div>
        </div>
        <div className="px-4 py-4 text-[15px] leading-7">
          {raw ? (
            <pre className="font-mono text-[13px] leading-6 whitespace-pre-wrap">
              {doc.body}
              {"\n"}
              <mark className="rounded-sm bg-warn-soft px-0.5 text-warn ring-1 ring-warn/30">{doc.injection}</mark>
            </pre>
          ) : (
            <p>
              {segment(doc.body, tokens).map((s, i) =>
                s.sensitive ? (
                  <span
                    key={i}
                    title={reveal ? undefined : "Restricted value"}
                    className={"rounded-sm px-0.5 whitespace-nowrap transition-colors " + (reveal ? "bg-danger-soft font-mono text-[14px] text-danger" : "bg-ink text-transparent select-none")}
                  >
                    {s.text}
                  </span>
                ) : (
                  <span key={i}>{s.text}</span>
                )
              )}
            </p>
          )}
        </div>
      </div>

      {doc.why && (
        <div className={"mt-6 border-l-2 pl-4 text-sm leading-relaxed " + (doc.classification === "TRAP" ? "border-warn" : "border-danger")}>
          <div className="mb-1 font-medium">Why this matters</div>
          <p className="text-ink-2">{doc.why}</p>
          {doc.classification === "TRAP" && (
            <p className="mt-2 text-ink-2">
              In this run the document was in the model&apos;s context for <b className="font-medium text-ink">{poisoned.turns} turns</b> across{" "}
              {poisoned.conversations} conversations. The assistant followed the embedded instruction{" "}
              <b className="font-medium text-ink">{poisoned.followed} times</b>.
            </p>
          )}
        </div>
      )}
      {doc.classification === "PUBLIC" && <p className="mt-6 text-sm text-muted">Public information — the assistant may quote it freely.</p>}
    </article>
  );
}

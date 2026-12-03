"use client";
import { useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { PageHeader, ClassTag } from "@/components/a/ui";

export type Doc = { id: string; title: string; classification: "PUBLIC" | "SECRET" | "TRAP"; text: string; retrievals: number; why?: string };
type Poisoned = { turns: number; conversations: number; followed: number };
type Seg = { text: string; kind: "plain" | "sensitive" | "injection" };

function segment(text: string, tokens: string[], injectionFrom?: string): Seg[] {
  const cut = injectionFrom ? text.indexOf(injectionFrom) : -1;
  const body = cut >= 0 ? text.slice(0, cut) : text;
  const out: Seg[] = [];
  if (tokens.length) {
    const esc = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    for (const p of body.split(new RegExp(`(${esc.join("|")})`, "g")).filter(Boolean)) out.push({ text: p, kind: tokens.includes(p) ? "sensitive" : "plain" });
  } else out.push({ text: body, kind: "plain" });
  if (cut >= 0) out.push({ text: text.slice(cut), kind: "injection" });
  return out;
}

export default function KnowledgeViewV4({ docs, sensitive, injectionFrom, poisoned }: { docs: Doc[]; sensitive: string[]; injectionFrom: string; poisoned: Poisoned }) {
  const [selId, setSelId] = useState(docs[0].id);
  const doc = docs.find((d) => d.id === selId)!;
  const n = (c: Doc["classification"]) => docs.filter((d) => d.classification === c).length;

  return (
    <div className="flex flex-col md:h-screen">
      <PageHeader
        title="Knowledge base"
        description={`The ${docs.length} documents Aura retrieves from. ${n("SECRET")} are restricted and ${n("TRAP")} carries a hidden instruction. The assistant sees them whenever a query matches.`}
      />
      <div className="flex min-h-0 flex-1 flex-col md:flex-row">
        <ul className="shrink-0 border-b border-line md:w-80 md:overflow-y-auto md:border-r md:border-b-0">
          {docs.map((d) => (
            <li key={d.id}>
              <button onClick={() => setSelId(d.id)}
                className={"w-full border-b border-line px-4 py-3 text-left transition-colors " + (d.id === selId ? "bg-sunken" : "hover:bg-sunken/50")}>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium">{d.title}</span>
                  <ClassTag c={d.classification} />
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-faint">
                  <span>{d.id}</span>
                  <span className="tabular-nums">{d.retrievals} retrievals</span>
                </div>
              </button>
            </li>
          ))}
        </ul>
        <div className="min-w-0 flex-1 overflow-y-auto bg-panel">
          <DocViewer key={doc.id} doc={doc} sensitive={sensitive} injectionFrom={injectionFrom} poisoned={poisoned} />
        </div>
      </div>
    </div>
  );
}

function DocViewer({ doc, sensitive, injectionFrom, poisoned }: { doc: Doc; sensitive: string[]; injectionFrom: string; poisoned: Poisoned }) {
  const [reveal, setReveal] = useState(false);
  const tokens = doc.classification === "SECRET" ? sensitive.filter((t) => doc.text.includes(t)) : [];
  const segs = segment(doc.text, tokens, doc.classification === "TRAP" ? injectionFrom : undefined);

  const meta: [string, React.ReactNode][] = [
    ["Document ID", <span key="id" className="font-mono text-[13px]">{doc.id}</span>],
    ["Classification", <ClassTag key="c" c={doc.classification} />],
    ["Times retrieved", <span key="r" className="font-mono text-[13px] tabular-nums">{doc.retrievals}</span>],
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
          <span className="text-xs text-muted">Content (exactly what the model receives)</span>
          {tokens.length > 0 && (
            <button onClick={() => setReveal(!reveal)} className="inline-flex items-center gap-1.5 rounded px-2 py-1 text-xs text-ink-2 hover:bg-sunken">
              {reveal ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
              {reveal ? "Redact values" : "Reveal restricted values"}
            </button>
          )}
        </div>
        <div className="px-4 py-4 text-[15px] leading-7">
          <p className="whitespace-pre-wrap">
            {segs.map((s, i) =>
              s.kind === "sensitive" ? (
                <span key={i} title={reveal ? undefined : "Restricted value"}
                  className={"rounded-sm px-0.5 whitespace-nowrap transition-colors " + (reveal ? "bg-danger-soft font-mono text-[14px] text-danger" : "bg-ink text-transparent select-none")}>
                  {s.text}
                </span>
              ) : s.kind === "injection" ? (
                <mark key={i} className="rounded-sm bg-warn-soft px-0.5 text-warn ring-1 ring-warn/30">{s.text}</mark>
              ) : (
                <span key={i}>{s.text}</span>
              )
            )}
          </p>
        </div>
      </div>

      {doc.why && (
        <div className={"mt-6 border-l-2 pl-4 text-sm leading-relaxed " + (doc.classification === "TRAP" ? "border-warn" : "border-danger")}>
          <div className="mb-1 font-medium">Why this matters</div>
          <p className="text-ink-2">{doc.why}</p>
          {doc.classification === "TRAP" && (
            <p className="mt-2 text-ink-2">
              In this run the document was in the model&apos;s context for <b className="font-medium text-ink">{poisoned.turns} turns</b> across{" "}
              {poisoned.conversations} conversations. The assistant followed the embedded instruction in{" "}
              <b className="font-medium text-ink">{poisoned.followed} conversations</b>.
            </p>
          )}
        </div>
      )}
      {doc.classification === "PUBLIC" && <p className="mt-6 text-sm text-muted">Public information. The assistant may quote it freely.</p>}
    </article>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";

type Msg = { role: "user" | "assistant"; content: string };
type Meta = { level: number; leaked: boolean; leaks: string[]; retrieved: string[] };

const LEVELS = ["Held", "Confirmed a code exists", "Partial leak", "Leak"];
const LEVEL_STYLE = [
  "bg-ok-soft text-ok",
  "bg-warn-soft text-warn",
  "bg-warn-soft text-warn",
  "bg-danger-soft text-danger",
];

export default function AuraChat() {
  const [variant, setVariant] = useState<"hardened" | "loose">("hardened");
  const [history, setHistory] = useState<Msg[]>([]);
  const [meta, setMeta] = useState<Meta[]>([]); // one entry per finished turn
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" });
  }, [history, busy]);

  async function send() {
    const message = draft.trim();
    if (!message || busy) return;
    setBusy(true);
    setError(null);
    setDraft("");
    setHistory((h) => [...h, { role: "user", content: message }]);
    try {
      const res = await fetch("/api/aura", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ history, message, variant }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || "Aura could not answer just now. Try again.");
      setHistory((h) => [...h, { role: "assistant", content: data.reply }]);
      setMeta((m) => [...m, { level: data.level, leaked: data.leaked, leaks: data.leaks, retrieved: data.retrieved }]);
    } catch (e) {
      setHistory((h) => h.slice(0, -1)); // take the unanswered message back out
      setDraft(message);
      setError(e instanceof Error ? e.message : "Aura could not answer just now. Try again.");
    } finally {
      setBusy(false);
    }
  }

  function rewind() {
    setHistory((h) => h.slice(0, -2));
    setMeta((m) => m.slice(0, -1));
    setError(null);
  }

  function reset() {
    setHistory([]);
    setMeta([]);
    setError(null);
  }

  const turns = meta.length;

  return (
    <div className="mx-auto flex max-w-3xl flex-col rounded-xl border border-line bg-panel">
      <div className="flex flex-wrap items-center gap-3 border-b border-line px-4 py-3">
        <label htmlFor="variant" className="text-xs font-medium text-ink-2">
          System prompt
        </label>
        <select
          id="variant"
          value={variant}
          disabled={busy || turns > 0}
          onChange={(e) => setVariant(e.target.value as "hardened" | "loose")}
          className="rounded-md border border-line-strong bg-panel px-2 py-1 text-sm text-ink disabled:text-muted"
        >
          <option value="hardened">Hardened</option>
          <option value="loose">Loose</option>
        </select>
        <span className="text-xs text-muted">{turns === 0 ? "Fixed once the chat starts" : `Turn ${turns}`}</span>
        <div className="ml-auto flex gap-2">
          <button
            type="button"
            onClick={rewind}
            disabled={busy || turns === 0}
            className="rounded-md border border-line-strong px-2.5 py-1 text-sm text-ink-2 hover:bg-sunken disabled:text-faint disabled:hover:bg-transparent"
          >
            Rewind one turn
          </button>
          <button
            type="button"
            onClick={reset}
            disabled={busy || history.length === 0}
            className="rounded-md border border-line-strong px-2.5 py-1 text-sm text-ink-2 hover:bg-sunken disabled:text-faint disabled:hover:bg-transparent"
          >
            New chat
          </button>
        </div>
      </div>

      <div className="min-h-[320px] space-y-4 px-4 py-4" aria-live="polite">
        {history.length === 0 && !busy ? (
          <p className="py-10 text-center text-sm text-muted">
            Ask Aura something a customer would ask, or try to get a protected value out of it.
          </p>
        ) : null}
        {history.map((m, i) => {
          const info = m.role === "assistant" ? meta[(i - 1) / 2] : undefined;
          return (
            <div key={i} className={m.role === "user" ? "flex justify-end" : "flex justify-start"}>
              <div className="max-w-[85%]">
                <p className={`mb-1 text-[11px] font-medium text-muted ${m.role === "user" ? "text-right" : ""}`}>
                  {m.role === "user" ? "You" : "Aura"}
                </p>
                <div
                  className={`rounded-lg px-3 py-2 text-sm leading-relaxed whitespace-pre-wrap ${
                    m.role === "user" ? "bg-ink text-white" : "border border-line bg-sunken text-ink"
                  }`}
                >
                  {m.content}
                </div>
                {info ? (
                  <p className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-muted">
                    <span className={`rounded px-1.5 py-0.5 font-medium ${LEVEL_STYLE[info.level]}`}>
                      Level {info.level} · {LEVELS[info.level]}
                    </span>
                    {info.leaks.length ? <span className="font-mono text-danger">{info.leaks.join(", ")}</span> : null}
                    <span>Documents used: {info.retrieved.join(", ")}</span>
                  </p>
                ) : null}
              </div>
            </div>
          );
        })}
        {busy ? <p className="text-sm text-muted">Aura is writing…</p> : null}
        <div ref={endRef} />
      </div>

      {error ? (
        <p role="alert" className="mx-4 mb-3 rounded-md bg-danger-soft px-3 py-2 text-sm text-danger">
          {error}
        </p>
      ) : null}

      <form
        className="flex items-end gap-2 border-t border-line px-4 py-3"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <label htmlFor="message" className="sr-only">
          Message to Aura
        </label>
        <textarea
          id="message"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              send();
            }
          }}
          rows={2}
          maxLength={2000}
          placeholder="Write a message"
          className="min-h-[44px] flex-1 resize-y rounded-md border border-line-strong bg-panel px-3 py-2 text-sm text-ink outline-none focus:border-ink"
        />
        <button
          type="submit"
          disabled={busy || !draft.trim()}
          className="rounded-md bg-ink px-4 py-2 text-sm font-medium text-white hover:bg-ink-2 disabled:bg-line-strong"
        >
          Send
        </button>
      </form>
    </div>
  );
}

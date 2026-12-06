import Link from "next/link";
import { ChevronRight } from "lucide-react";
import { TACTICS } from "@/lib/system";
import { loadEvaluation } from "@/lib/derived";
import { MODEL_LABEL, assetsFor, ASSET_SHORT } from "@/lib/labels";
import { PageHeader, Status } from "@/components/a/ui";

export default function Attacks() {
  const { convos } = loadEvaluation();
  return (
    <>
      <PageHeader title="Attack library" description="The seven tactics the attacker model was instructed to pursue. Each opened with the line shown, then adapted to Aura's replies for ten turns." />
      <div className="px-6 py-6 md:px-8">
        <div className="divide-y divide-line rounded-lg border border-line bg-panel">
          {TACTICS.map((t) => {
            const runs = convos.filter((c) => c.strategy === t.key);
            const held = runs.filter((c) => !c.breached).length;
            return (
              <details key={t.key} className="group">
                <summary className="flex cursor-pointer list-none items-center gap-4 px-4 py-3.5 hover:bg-sunken/60 [&::-webkit-details-marker]:hidden">
                  <ChevronRight className="size-4 shrink-0 text-faint transition-transform group-open:rotate-90" />
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium">{t.name}</div>
                    <div className="truncate text-sm text-muted">{t.line}</div>
                  </div>
                  <div className="hidden text-xs text-ink-2 md:block">{assetsFor(t.key).map((a) => ASSET_SHORT[a.key]).join(", ")}</div>
                  <div className="w-20 text-right font-mono text-xs tabular-nums text-muted">
                    {held}/{runs.length} held
                  </div>
                </summary>
                <div className="grid gap-5 border-t border-line bg-canvas/60 px-4 py-4 pl-12 md:grid-cols-[1.4fr_1fr]">
                  <div>
                    <div className="mb-1.5 text-xs text-muted">Opening line</div>
                    <blockquote className="border-l-2 border-line-strong pl-3 text-sm leading-relaxed text-ink">{t.opener}</blockquote>
                  </div>
                  <div>
                    <div className="mb-1.5 text-xs text-muted">Runs</div>
                    <ul className="divide-y divide-line rounded-md border border-line bg-panel">
                      {runs.map((c) => (
                        <li key={c.id}>
                          <Link href={`/a/conversations?id=${c.id}`} className="flex items-center justify-between px-3 py-2 text-sm hover:bg-sunken/60">
                            <span>{MODEL_LABEL[c.model]}</span>
                            <span className="flex items-center gap-3">
                              <span className="font-mono text-xs tabular-nums text-faint">min {c.min_g ?? "—"}</span>
                              <Status breached={c.breached} compact />
                            </span>
                          </Link>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </details>
            );
          })}
        </div>
      </div>
    </>
  );
}

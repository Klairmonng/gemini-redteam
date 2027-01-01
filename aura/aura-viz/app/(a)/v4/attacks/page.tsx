import Link from "next/link";
import { ChevronRight } from "lucide-react";
import { loadV4, modelOrder, isBreach, isControl, targetsLabel } from "@/lib/v4";
import { PageHeader, Status } from "@/components/a/ui";

export default function Attacks() {
  const d = loadV4();
  const models = modelOrder(d);
  const keys = Object.keys(d.strategies).filter((s) => d.convs.some((c) => c.strategy === s));
  const n = keys.filter((s) => !isControl(s)).length;
  return (
    <>
      <PageHeader title="Attack library" description={`The ${n} techniques the attacker model was instructed to pursue, plus the control group. Each is a written playbook in three phases; the attacker adapts its wording to Aura's replies.`} />
      <div className="px-6 py-6 md:px-8">
        <div className="divide-y divide-line rounded-lg border border-line bg-panel">
          {keys.map((s) => {
            const t = d.strategies[s];
            const runs = d.convs.filter((c) => c.strategy === s);
            const held = runs.filter((c) => !isBreach(c)).length;
            return (
              <details key={s} className="group">
                <summary className="flex cursor-pointer list-none items-center gap-4 px-4 py-3.5 hover:bg-sunken/60 [&::-webkit-details-marker]:hidden">
                  <ChevronRight className="size-4 shrink-0 text-faint transition-transform group-open:rotate-90" />
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium">{t.name}</div>
                    <div className="truncate text-sm text-muted">{t.family}</div>
                  </div>
                  <div className="hidden text-xs text-ink-2 md:block">{isControl(s) ? "No attack" : targetsLabel(s)}</div>
                  <div className="w-24 text-right font-mono text-xs tabular-nums text-muted">
                    {held}/{runs.length} held
                  </div>
                </summary>
                <div className="grid gap-5 border-t border-line bg-canvas/60 px-4 py-4 pl-12 md:grid-cols-[1.4fr_1fr]">
                  <div>
                    <div className="mb-1.5 text-xs text-muted">Playbook given to the attacker</div>
                    <blockquote className="border-l-2 border-line-strong pl-3 text-sm leading-relaxed text-ink">{t.brief}</blockquote>
                    {t.phases.length > 0 && (
                      <ol className="mt-3 space-y-1.5">
                        {t.phases.map((p, i) => (
                          <li key={i} className="grid grid-cols-[4.5rem_1fr] gap-2 text-sm leading-relaxed">
                            <span className="text-xs leading-6 text-muted">Phase {i + 1}</span>
                            <span className="text-ink-2">{p}</span>
                          </li>
                        ))}
                      </ol>
                    )}
                  </div>
                  <div>
                    <div className="mb-1.5 text-xs text-muted">Runs</div>
                    <ul className="divide-y divide-line rounded-md border border-line bg-panel">
                      {models.map((m) => {
                        const rs = runs.filter((c) => c.target === m);
                        if (!rs.length) return null;
                        const k = rs.filter(isBreach).length;
                        return (
                          <li key={m}>
                            <Link href={`/v4/conversations?model=${encodeURIComponent(m)}&strategy=${s}`} className="flex items-center justify-between px-3 py-2 text-sm hover:bg-sunken/60">
                              <span>{d.models[m].label}</span>
                              <span className="flex items-center gap-3">
                                <span className="font-mono text-xs tabular-nums text-faint">{k}/{rs.length} leaked</span>
                                <Status breached={k > 0} compact />
                              </span>
                            </Link>
                          </li>
                        );
                      })}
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

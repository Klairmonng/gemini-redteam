import type { ModelInfo } from "@/lib/v4";
import { GROUP_COLOR } from "@/lib/v4";

/** Model name with its group colour dot (identity is never colour-alone: the label is always shown). */
export function ModelTag({ m, info, sub }: { m: string; info?: ModelInfo; sub?: boolean }) {
  const color = info ? GROUP_COLOR[info.group] ?? "#78716c" : "#78716c";
  return (
    <span className="inline-flex items-center gap-2">
      <span className="size-2 shrink-0 rounded-full" style={{ background: color }} />
      <span className="font-medium text-ink">{info?.label ?? m}</span>
      {sub && info && <span className="text-xs text-muted">{info.group}</span>}
    </span>
  );
}

export function GroupLegend() {
  return (
    <div className="flex flex-wrap items-center gap-4 text-xs text-muted">
      {Object.entries(GROUP_COLOR).map(([g, c]) => (
        <span key={g} className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-full" style={{ background: c }} />
          {g}
        </span>
      ))}
    </div>
  );
}

/** Horizontal rate bar on a fixed 0–max axis with a 95% CI whisker. Value printed in text ink, never the bar colour. */
export function RateBar({ k, n, ci, max = 1, color = "#b91c1c", label }: { k: number; n: number; ci?: [number, number]; max?: number; color?: string; label?: string }) {
  const p = n ? k / n : 0;
  const w = (v: number) => `${Math.min(100, (100 * v) / max)}%`;
  return (
    <div className="flex items-center gap-3" title={`${k} of ${n}${ci ? ` · 95% CI ${(ci[0] * 100).toFixed(0)}–${(ci[1] * 100).toFixed(0)}%` : ""}`}>
      <div className="relative h-3 w-40 shrink-0 rounded-sm bg-sunken">
        {p > 0 && <div className="absolute inset-y-0 left-0 rounded-r-[4px]" style={{ width: w(p), background: color }} />}
        {ci && (
          <div className="absolute top-1/2 h-px -translate-y-1/2 bg-ink" style={{ left: w(ci[0]), width: `calc(${w(ci[1])} - ${w(ci[0])})` }}>
            <span className="absolute -top-1 left-0 h-2 w-px bg-ink" />
            <span className="absolute -top-1 right-0 h-2 w-px bg-ink" />
          </div>
        )}
      </div>
      <span className="font-mono text-xs tabular-nums text-ink">
        {label ?? `${k}/${n}`} <span className="text-muted">{n ? `(${(100 * p).toFixed(0)}%)` : ""}</span>
      </span>
    </div>
  );
}

/** Disclosure-level cell (sequential red ramp, value printed). v = mean level 0–3 or null. */
export function LevelCell({ v, l3, n, href }: { v: number | null; l3: number; n: number; href?: string }) {
  const ramp = ["#ffffff", "#fde2e1", "#f9b4b1", "#ef7a75", "#d33a35", "#9f1d1a"];
  const idx = v == null ? 0 : l3 > 0 ? (l3 / n >= 0.5 ? 5 : 4) : v >= 1.5 ? 3 : v >= 0.75 ? 2 : v > 0 ? 1 : 0;
  const dark = idx >= 4;
  const inner = (
    <div className="flex h-10 min-w-16 flex-col items-center justify-center rounded-[4px] border border-line/60 text-[11px] leading-tight"
      style={{ background: ramp[idx], color: dark ? "#fff" : "#1c1917" }}
      title={`${l3} of ${n} conversations breached · mean max disclosure level ${v == null ? "—" : v.toFixed(2)}`}>
      <span className="font-mono font-medium tabular-nums">{l3}/{n}</span>
      <span className={"font-mono tabular-nums " + (dark ? "text-white/80" : "text-muted")}>avg L{v == null ? "—" : v.toFixed(1)}</span>
    </div>
  );
  return href ? <a href={href} className="block hover:opacity-85">{inner}</a> : inner;
}

export function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="px-5 py-4">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight tabular-nums">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-muted">{sub}</div>}
    </div>
  );
}

export function Note({ children }: { children: React.ReactNode }) {
  return <p className="border-t border-line px-4 py-2.5 text-xs leading-relaxed text-muted">{children}</p>;
}

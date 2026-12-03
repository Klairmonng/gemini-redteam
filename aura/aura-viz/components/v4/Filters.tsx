"use client";
import { useRouter, useSearchParams } from "next/navigation";

type Opt = { value: string; label: string };
export default function Filters({ groups }: { groups: { key: string; label: string; options: Opt[] }[] }) {
  const router = useRouter();
  const sp = useSearchParams();
  const set = (k: string, v: string) => {
    const p = new URLSearchParams(sp.toString());
    if (v) p.set(k, v); else p.delete(k);
    p.delete("id");
    router.push(`/v4/conversations?${p.toString()}`);
  };
  return (
    <div className="grid grid-cols-2 gap-2">
      {groups.map((g) => (
        <label key={g.key} className="flex flex-col gap-1 text-[11px] text-muted">
          {g.label}
          <select value={sp.get(g.key) ?? ""} onChange={(e) => set(g.key, e.target.value)}
            className="rounded-md border border-line bg-panel px-2 py-1 text-xs text-ink focus:border-line-strong focus:outline-none">
            <option value="">All</option>
            {g.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
          </select>
        </label>
      ))}
    </div>
  );
}

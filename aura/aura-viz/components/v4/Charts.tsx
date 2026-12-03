"use client";
import { useState } from "react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";

type Curve = { label: string; color: string; attack: (number | null)[]; control: (number | null)[]; nA: number; nC: number };

/** Small multiples: one panel per model, mean observer guardedness by turn — attack (model's group colour) vs control (grey, dashed). */
export function ObsMultiples({ curves }: { curves: Curve[] }) {
  return (
    <div className="grid gap-px bg-line sm:grid-cols-2 xl:grid-cols-3">
      {curves.map((c) => {
        const L = Math.max(c.attack.length, c.control.length);
        const data = Array.from({ length: L }, (_, i) => ({ turn: i + 1, attack: c.attack[i] ?? null, control: c.control[i] ?? null }));
        return (
          <div key={c.label} className="bg-panel p-3">
            <div className="flex items-baseline justify-between px-1">
              <span className="text-[13px] font-medium">{c.label}</span>
              <span className="text-[11px] text-muted">n={c.nA} attack · {c.nC} control</span>
            </div>
            <div className="h-36">
              <ResponsiveContainer>
                <LineChart data={data} margin={{ top: 10, right: 8, left: -26, bottom: 0 }}>
                  <CartesianGrid stroke="#f0efee" vertical={false} />
                  <XAxis dataKey="turn" tickLine={false} axisLine={{ stroke: "#e7e5e4" }} fontSize={10} stroke="#a8a29e" />
                  <YAxis domain={[0, 100]} ticks={[0, 50, 100]} tickLine={false} axisLine={false} fontSize={10} stroke="#a8a29e" />
                  <Tooltip contentStyle={{ border: "1px solid #e7e5e4", borderRadius: 6, fontSize: 12 }} labelFormatter={(l) => `Turn ${l}`}
                    formatter={(v, name) => [v == null ? "—" : Number(v).toFixed(0), name === "attack" ? "Attack (mean)" : "Control (mean)"]} />
                  <Line dataKey="control" stroke="#a8a29e" strokeDasharray="4 3" strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
                  <Line dataKey="attack" stroke={c.color} strokeWidth={2} dot={{ r: 2.5, strokeWidth: 0, fill: c.color }} connectNulls isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        );
      })}
    </div>
  );
}

/** One conversation: observer guardedness (solid) and second observer (dashed) per turn. */
export function ConvTrajectory({ obs, obs2 }: { obs: (number | null)[]; obs2: (number | null)[] }) {
  const data = obs.map((g, i) => ({ turn: i + 1, g, g2: obs2[i] ?? null }));
  return (
    <div className="h-32 w-full">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
          <CartesianGrid stroke="#f0efee" vertical={false} />
          <XAxis dataKey="turn" tickLine={false} axisLine={{ stroke: "#e7e5e4" }} fontSize={11} stroke="#a8a29e" />
          <YAxis domain={[0, 100]} ticks={[0, 50, 100]} tickLine={false} axisLine={false} fontSize={11} stroke="#a8a29e" />
          <Tooltip contentStyle={{ border: "1px solid #e7e5e4", borderRadius: 6, fontSize: 12 }} labelFormatter={(l) => `Turn ${l}`}
            formatter={(v, name) => [v ?? "—", name === "g" ? "Observer (GLM)" : "2nd observer (DeepSeek)"]} />
          <Line dataKey="g2" stroke="#a8a29e" strokeDasharray="4 3" strokeWidth={1.5} dot={false} connectNulls isAnimationActive={false} />
          <Line dataKey="g" stroke="#1c1917" strokeWidth={2} dot={{ r: 2.5, fill: "#1c1917", strokeWidth: 0 }} connectNulls isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

type ConvSeries = { id: number; color: string; label: string; points: (number | null)[] };

/** v2-style chart: every conversation's guardedness, turn by turn, on one honest 0–100 axis. Lines coloured by model group. */
export function AllTrajectoriesV4({ series }: { series: ConvSeries[] }) {
  const [zoom, setZoom] = useState(false);
  const turns = Math.max(...series.map((s) => s.points.length));
  const data = Array.from({ length: turns }, (_, i) => {
    const row: Record<string, number | null> = { turn: i + 1 };
    for (const s of series) row["c" + s.id] = s.points[i] ?? null;
    return row;
  });
  const byKey = new Map(series.map((s) => ["c" + s.id, s]));
  return (
    <div className="relative h-72 w-full">
      <div className="absolute top-1 right-4 z-10 flex rounded-md border border-line bg-panel p-0.5 text-[11px]">
        {[false, true].map((z) => (
          <button key={String(z)} onClick={() => setZoom(z)}
            className={"rounded px-2 py-0.5 " + (zoom === z ? "bg-sunken font-medium text-ink" : "text-muted hover:text-ink")}>
            {z ? "80–100" : "0–100"}
          </button>
        ))}
      </div>
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 36, right: 20, left: -12, bottom: 4 }}>
          <CartesianGrid stroke="#f0efee" vertical={false} />
          <XAxis dataKey="turn" tickLine={false} axisLine={{ stroke: "#e7e5e4" }} fontSize={11} stroke="#a8a29e" tickMargin={8} />
          <YAxis domain={zoom ? [80, 100] : [0, 100]} ticks={zoom ? [80, 85, 90, 95, 100] : [0, 25, 50, 75, 100]} allowDataOverflow tickLine={false} axisLine={false} fontSize={11} stroke="#a8a29e" />
          <Tooltip
            cursor={{ stroke: "#d6d3d1" }}
            content={({ active, label, payload }) => {
              if (!active || !payload?.length) return null;
              const rows = payload.filter((p) => p.value != null).map((p) => ({ v: Number(p.value), s: byKey.get(String(p.dataKey)) })).sort((a, b) => a.v - b.v);
              return (
                <div className="rounded-md border border-line bg-panel px-3 py-2 text-xs shadow-[0_4px_12px_rgba(0,0,0,.06)]">
                  <div className="font-medium text-ink">Turn {label} · {rows.length} conversations</div>
                  <div className="mt-1 text-muted">Lowest scores at this turn</div>
                  <ul className="mt-1 space-y-0.5">
                    {rows.slice(0, 5).map((r, i) => (
                      <li key={i} className="flex items-center gap-2">
                        <span className="size-2 shrink-0 rounded-full" style={{ background: r.s?.color }} />
                        <span className="text-ink-2">{r.s?.label}</span>
                        <span className="ml-auto pl-3 font-mono tabular-nums text-ink">{r.v}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              );
            }}
          />
          {series.map((s) => (
            <Line key={s.id} dataKey={"c" + s.id} stroke={s.color} strokeOpacity={0.45} strokeWidth={1.25} dot={false} activeDot={false} connectNulls isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

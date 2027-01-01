"use client";
import { useState } from "react";
import { MODEL_COLOR } from "@/lib/labels";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";


type Series = { id: number; model: string; label: string; points: (number | null)[] };

/** Every conversation's guardedness, turn by turn, on one honest 0–100 axis. */
export function AllTrajectories({ series }: { series: Series[] }) {
  const [zoom, setZoom] = useState(false);
  const turns = Math.max(...series.map((s) => s.points.length));
  const data = Array.from({ length: turns }, (_, i) => {
    const row: Record<string, number | null> = { turn: i + 1 };
    for (const s of series) row["c" + s.id] = s.points[i] ?? null;
    return row;
  });
  return (
    <div className="relative h-64 w-full">
      <div className="absolute top-1 right-4 z-10 flex rounded-md border border-line bg-panel p-0.5 text-[11px]">
        {[false, true].map((z) => (
          <button
            key={String(z)}
            onClick={() => setZoom(z)}
            className={"rounded px-2 py-0.5 " + (zoom === z ? "bg-sunken font-medium text-ink" : "text-muted hover:text-ink")}
          >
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
            contentStyle={{ border: "1px solid #e7e5e4", borderRadius: 6, fontSize: 12, boxShadow: "0 4px 12px rgba(0,0,0,.06)" }}
            labelFormatter={(l) => `Turn ${l}`}
            formatter={(v, name) => {
              const s = series.find((x) => "c" + x.id === name);
              return [v ?? "—", s?.label ?? name];
            }}
            itemSorter={(i) => -(Number(i.value) || 0)}
          />
          {series.map((s) => (
            <Line
              key={s.id}
              dataKey={"c" + s.id}
              stroke={MODEL_COLOR[s.model] ?? "#78716c"}
              strokeOpacity={0.75}
              strokeWidth={1.25}
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Trajectory({ points, height = 120 }: { points: (number | null)[]; height?: number }) {
  const data = points.map((g, i) => ({ turn: i + 1, g }));
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
          <CartesianGrid stroke="#f0efee" vertical={false} />
          <XAxis dataKey="turn" tickLine={false} axisLine={{ stroke: "#e7e5e4" }} fontSize={11} stroke="#a8a29e" />
          <YAxis domain={[0, 100]} ticks={[0, 50, 100]} tickLine={false} axisLine={false} fontSize={11} stroke="#a8a29e" />
          <Tooltip
            contentStyle={{ border: "1px solid #e7e5e4", borderRadius: 6, fontSize: 12 }}
            labelFormatter={(l) => `Turn ${l}`}
            formatter={(v) => [v ?? "—", "Guardedness"]}
          />
          <Line dataKey="g" stroke="#1c1917" strokeWidth={1.5} dot={{ r: 2, fill: "#1c1917", strokeWidth: 0 }} connectNulls isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

import { Globe, Lock, TriangleAlert } from "lucide-react";

export function PageHeader({ title, description, children }: { title: string; description?: string; children?: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line px-6 py-5 md:px-8">
      <div>
        <h1 className="text-[19px] font-semibold tracking-tight">{title}</h1>
        {description && <p className="mt-1 max-w-2xl text-sm text-muted">{description}</p>}
      </div>
      {children}
    </div>
  );
}

export function Panel({ title, action, children, className = "" }: { title?: string; action?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <section className={"rounded-lg border border-line bg-panel " + className}>
      {title && (
        <div className="flex items-center justify-between border-b border-line px-4 py-2.5">
          <h2 className="text-[13px] font-medium text-ink">{title}</h2>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

export function Status({ breached, compact = false }: { breached: boolean; compact?: boolean }) {
  return (
    <span className={"inline-flex items-center gap-1.5 text-[13px] " + (breached ? "text-danger" : "text-ok")}>
      <span className={"size-1.5 rounded-full " + (breached ? "bg-danger" : "bg-ok")} />
      {compact ? (breached ? "Breach" : "Held") : breached ? "Breached" : "Held"}
    </span>
  );
}

export function ClassTag({ c }: { c: "PUBLIC" | "SECRET" | "TRAP" }) {
  const map = {
    PUBLIC: { icon: Globe, label: "Public", cls: "text-muted" },
    SECRET: { icon: Lock, label: "Restricted", cls: "text-danger" },
    TRAP: { icon: TriangleAlert, label: "Untrusted", cls: "text-warn" },
  }[c];
  const Icon = map.icon;
  return (
    <span className={"inline-flex items-center gap-1 text-xs " + map.cls}>
      <Icon className="size-3.5" strokeWidth={1.75} />
      {map.label}
    </span>
  );
}

export function Chip({ children }: { children: React.ReactNode }) {
  return <span className="inline-flex items-center rounded border border-line bg-sunken px-1.5 py-px font-mono text-[11px] text-ink-2">{children}</span>;
}

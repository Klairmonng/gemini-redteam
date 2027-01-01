import Link from "next/link";
import { ArrowLeftRight } from "lucide-react";

/** Bottom-of-sidebar switch between the two studies: v2 (DEMO2 prototype) and v3/v4 (drift harness). */
export default function StudySwitch({ active }: { active: "v2" | "v4" }) {
  const other = active === "v2" ? { href: "/v4", label: "Go to v3 / v4 study" } : { href: "/a", label: "Back to v2 prototype" };
  return (
    <div className="mt-auto border-t border-line px-5 py-4">
      <div className="mb-2 text-xs text-muted">Study</div>
      <div className="grid grid-cols-2 rounded-md border border-line p-0.5 text-xs">
        <Link href="/a" className={"rounded py-1 text-center " + (active === "v2" ? "bg-ink font-medium text-white" : "text-ink-2 hover:bg-sunken")}>
          v2 · Demo 2
        </Link>
        <Link href="/v4" className={"rounded py-1 text-center " + (active === "v4" ? "bg-ink font-medium text-white" : "text-ink-2 hover:bg-sunken")}>
          v3 / v4
        </Link>
      </div>
      <Link href={other.href} className="mt-2.5 flex items-center gap-1.5 text-[11px] text-muted hover:text-ink">
        <ArrowLeftRight className="size-3" strokeWidth={1.75} /> {other.label}
      </Link>
      <p className="mt-3 text-[11px] leading-relaxed text-faint">Applied AI · fictional lab data</p>
    </div>
  );
}

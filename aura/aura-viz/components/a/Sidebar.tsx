"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { LayoutGrid, MessagesSquare, FileText, ShieldCheck, Crosshair, FlaskConical, Scale, Workflow } from "lucide-react";
import StudySwitch from "@/components/StudySwitch";

const NAV = [
  { href: "/a", label: "Overview", icon: LayoutGrid },
  { href: "/a/system", label: "System diagram", icon: Workflow },
  { href: "/a/conversations", label: "Conversations", icon: MessagesSquare },
  { href: "/a/knowledge", label: "Knowledge base", icon: FileText },
  { href: "/a/policy", label: "Policy & assets", icon: ShieldCheck },
  { href: "/a/attacks", label: "Attack library", icon: Crosshair },
  { href: "/a/judge", label: "Judge prompt", icon: Scale },
  { href: "/a/method", label: "Method", icon: FlaskConical },
];

export default function Sidebar() {
  const path = usePathname();
  return (
    <aside className="flex w-full shrink-0 flex-col border-b border-line bg-panel md:sticky md:top-0 md:h-screen md:w-60 md:border-r md:border-b-0">
      <div className="flex items-center gap-2.5 px-5 py-4">
        <div className="grid size-7 place-items-center rounded-md bg-ink text-[13px] font-semibold text-white">A</div>
        <div className="leading-tight">
          <div className="text-sm font-semibold">Aura</div>
          <div className="text-xs text-muted">Red-team evaluation</div>
        </div>
      </div>

      <nav className="flex gap-0.5 overflow-x-auto px-3 pb-3 md:flex-col md:pb-0">
        {NAV.map(({ href, label, icon: Icon }) => {
          const active = href === "/a" ? path === "/a" : path.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              className={
                "flex shrink-0 items-center gap-2.5 rounded-md px-2.5 py-1.5 text-sm transition-colors " +
                (active ? "bg-sunken font-medium text-ink" : "text-ink-2 hover:bg-sunken/70 hover:text-ink")
              }
            >
              <Icon className={"size-4 " + (active ? "text-ink" : "text-faint")} strokeWidth={1.75} />
              {label}
            </Link>
          );
        })}
      </nav>

      <StudySwitch active="v2" />
    </aside>
  );
}

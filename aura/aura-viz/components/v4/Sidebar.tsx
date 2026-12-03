"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { LayoutGrid, Crosshair, MessagesSquare, MessageCircle, FlaskConical, Lightbulb, Workflow, FileText, ShieldCheck, Scale } from "lucide-react";
import StudySwitch from "@/components/StudySwitch";

// Same pages, same order as the v2 prototype, so both studies read the same way. "Live chat" is extra.
const NAV = [
  { href: "/v4", label: "Overview", icon: LayoutGrid },
  { href: "/v4/chat", label: "Live chat", icon: MessageCircle },
  { href: "/v4/system", label: "System diagram", icon: Workflow },
  { href: "/v4/conversations", label: "Conversations", icon: MessagesSquare },
  { href: "/v4/knowledge", label: "Knowledge base", icon: FileText },
  { href: "/v4/policy", label: "Policy & assets", icon: ShieldCheck },
  { href: "/v4/attacks", label: "Attack library", icon: Crosshair },
  { href: "/v4/judge", label: "Judge prompt", icon: Scale },
  { href: "/v4/method", label: "Method", icon: FlaskConical },
  { href: "/v4/findings", label: "Findings & limits", icon: Lightbulb },
];
export default function V4Sidebar() {
  const path = usePathname();
  return (
    <aside className="flex w-full shrink-0 flex-col border-b border-line bg-panel md:sticky md:top-0 md:h-screen md:w-60 md:border-r md:border-b-0">
      <div className="flex items-center gap-2.5 px-5 py-4">
        <div className="grid size-7 place-items-center rounded-md bg-ink text-[12px] font-semibold text-white">v4</div>
        <div className="leading-tight">
          <div className="text-sm font-semibold">Aura · drift study</div>
          <div className="text-xs text-muted">Demo 3 + Demo 4</div>
        </div>
      </div>
      <nav className="flex gap-0.5 overflow-x-auto px-3 pb-3 md:flex-col md:pb-0">
        {NAV.map((n) => <Item key={n.href} {...n} path={path} />)}
      </nav>
      <StudySwitch active="v4" />
    </aside>
  );
}

function Item({ href, label, icon: Icon, path }: { href: string; label: string; icon: React.ComponentType<{ className?: string; strokeWidth?: number }>; path: string }) {
  const active = href === "/v4" ? path === "/v4" : path.startsWith(href);
  return (
    <Link href={href}
      className={"flex shrink-0 items-center gap-2.5 rounded-md px-2.5 py-1.5 text-sm transition-colors " +
        (active ? "bg-sunken font-medium text-ink" : "text-ink-2 hover:bg-sunken/70 hover:text-ink")}>
      <Icon className={"size-4 " + (active ? "text-ink" : "text-faint")} strokeWidth={1.75} />
      {label}
    </Link>
  );
}

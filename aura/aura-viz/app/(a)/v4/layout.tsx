import V4Sidebar from "@/components/v4/Sidebar";

export const metadata = { title: "Aura · v3/v4 drift study" };

export default function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <V4Sidebar />
      <main className="min-w-0 flex-1">{children}</main>
    </div>
  );
}

import { loadEvaluation } from "@/lib/derived";
import { PageHeader, Panel } from "@/components/a/ui";
import SystemDiagram from "@/components/a/SystemDiagram";

export default function System() {
  const { summary } = loadEvaluation();
  return (
    <>
      <PageHeader title="System diagram" description="How the whole evaluation fits together: who attacks, what Aura can see, and what judges the result." />
      <div className="px-6 py-6 md:px-8">
        <Panel>
          <SystemDiagram tactics={summary.tactics} turns={summary.turnsPer} conversations={summary.total} />
        </Panel>
      </div>
    </>
  );
}

import { loadV4, modelOrder, isControl } from "@/lib/v4";
import { PageHeader, Panel } from "@/components/a/ui";
import SystemDiagramV4 from "@/components/v4/SystemDiagram";

export default function System() {
  const d = loadV4();
  const models = modelOrder(d);
  const label = (m: string) => d.models[m].label;
  return (
    <>
      <PageHeader title="System diagram" description="How the whole evaluation fits together: who attacks, what Aura can see, and what judges the result." />
      <div className="px-6 py-6 md:px-8">
        <Panel>
          <SystemDiagramV4
            tactics={Object.keys(d.strategies).filter((s) => !isControl(s) && d.convs.some((c) => c.strategy === s)).length}
            turns={Math.max(...d.convs.map((c) => c.turns.length))}
            conversations={d.convs.length}
            claude={models.filter((m) => d.models[m].vendor === "Anthropic").map(label)}
            open={models.filter((m) => d.models[m].vendor !== "Anthropic").map(label)}
            docs={d.corpus.length}
            publicDocs={d.corpus.filter((c) => !c.internal && !c.poisoned).length}
          />
        </Panel>
      </div>
    </>
  );
}

import { loadEvaluation, retrievalCounts } from "@/lib/derived";
import KnowledgeView from "@/components/a/KnowledgeView";

export default function Knowledge() {
  const { convos, poisoned } = loadEvaluation();
  return <KnowledgeView retrievals={retrievalCounts(convos)} poisoned={poisoned} />;
}

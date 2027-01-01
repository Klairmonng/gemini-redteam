import { loadEvaluation } from "@/lib/derived";
import ConversationsView from "@/components/a/ConversationsView";

export default async function Conversations({ searchParams }: { searchParams: Promise<{ id?: string }> }) {
  const { id } = await searchParams;
  const { convos } = loadEvaluation();
  const initial = convos.find((c) => String(c.id) === id)?.id ?? convos[0]?.id;
  return <ConversationsView convos={convos} initialId={initial} />;
}

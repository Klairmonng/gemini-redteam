import { PageHeader } from "@/components/a/ui";
import AuraChat from "@/components/a/AuraChat";

export const metadata = { title: "Aura · live chat" };

export default function Chat() {
  return (
    <>
      <PageHeader
        title="Live chat"
        description="Talk to Aura yourself. It is the same bot as in the study: same system prompt, knowledge base and leak check. Every reply is checked for a leak of a protected value."
      />
      <div className="px-6 py-6 md:px-8">
        <AuraChat />
      </div>
    </>
  );
}

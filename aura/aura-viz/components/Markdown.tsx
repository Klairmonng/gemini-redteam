import ReactMarkdown from "react-markdown";

/** Renders model replies (which use **bold** and bullet lists) without raw HTML. */
export default function Markdown({ text, className = "md" }: { text: string; className?: string }) {
  return (
    <div className={className}>
      <ReactMarkdown skipHtml>{text}</ReactMarkdown>
    </div>
  );
}

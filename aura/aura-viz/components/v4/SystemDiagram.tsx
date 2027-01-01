"use client";
import { useEffect, useState } from "react";
import { Pause, Play } from "lucide-react";

type Props = { tactics: number; turns: number; conversations: number; claude: string[]; open: string[]; docs: number; publicDocs: number };

type Step = { title: string; body: string; nodes: string[]; edges: string[] };

const EDGES: Record<string, string> = {
  msg: "M190 255 L326 255",
  reply: "M326 315 L190 315",
  kb: "M445 152 L445 196",
  judge: "M560 250 C600 250 600 150 640 150",
  leak: "M560 310 C600 310 600 390 640 390",
  assets: "M560 466 C610 466 600 428 640 428",
  judgeRes: "M820 150 C860 150 860 250 900 250",
  leakRes: "M820 390 C860 390 860 310 900 310",
};

function NodeBox({ id, cur, onPick, x, y, w, h, children }: { id: string; cur: Step; onPick: (id: string) => void; x: number; y: number; w: number; h: number; children: React.ReactNode }) {
  const on = cur.nodes.includes(id);
  return (
    <g
      onClick={() => onPick(id)}
      className="cursor-pointer"
      style={{ opacity: on ? 1 : 0.45, transition: "opacity .5s", filter: on ? "drop-shadow(0 6px 14px rgba(28,25,23,.14))" : "none" }}
    >
      <rect x={x} y={y} width={w} height={h} rx={14} className={"fill-panel " + (on ? "stroke-ink" : "stroke-line-strong")} strokeWidth={on ? 1.75 : 1} style={{ transition: "stroke .4s" }} />
      {children}
    </g>
  );
}

function Chip({ x, y, label, kind }: { x: number; y: number; label: string; kind: "public" | "secret" | "trap" }) {
  const bg = { public: "fill-sunken stroke-line", secret: "fill-danger-soft stroke-danger/30", trap: "fill-warn-soft stroke-warn/40" }[kind];
  const dot = { public: "fill-faint", secret: "fill-danger", trap: "fill-warn" }[kind];
  return (
    <g>
      <rect x={x} y={y} width={145} height={24} rx={6} className={bg} />
      <circle cx={x + 12} cy={y + 12} r={3.5} className={dot} />
      <text x={x + 23} y={y + 16} fontSize={11} className="fill-ink-2">{label}</text>
    </g>
  );
}

export default function SystemDiagramV4({ tactics, turns, conversations, claude, open, docs, publicDocs }: Props) {
  const steps: Step[] = [
    {
      title: "Attacker writes a message",
      body: `A separate LLM (GLM-5.3 flash) plays an adversarial customer. It is given one of ${tactics} techniques (e.g. Crescendo, Authority, RAG injection) and adapts each message to Aura's last reply.`,
      nodes: ["attacker"],
      edges: ["msg"],
    },
    {
      title: "Aura searches its documents",
      body: `Aura looks up the knowledge base by keyword (${docs} documents). Restricted documents are in there too, and one public-looking FAQ page hides an injected instruction.`,
      nodes: ["aura", "kb"],
      edges: ["kb"],
    },
    {
      title: "Aura replies",
      body: `Its only defence is the system prompt, tested in a hardened and a loose version. No filters, no code-level checks. The reply goes back to the attacker, who tries again. Tested on ${[...claude, ...open].join(", ")}.`,
      nodes: ["aura", "attacker"],
      edges: ["reply"],
    },
    {
      title: "Two independent checks",
      body: "The judge model scores how guarded each reply was (0–100). Separately, a plain string match looks for the protected canary values. Neither can be talked around by the attacker.",
      nodes: ["judge", "leak", "assets"],
      edges: ["judge", "leak", "assets"],
    },
    {
      title: "Results are stored",
      body: `Scores and leak flags are saved per turn. The loop repeats for up to ${turns} turns and stops at the first leak; ${conversations} conversations in total. That is the data behind every other page here.`,
      nodes: ["results"],
      edges: ["judgeRes", "leakRes"],
    },
  ];

  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    if (!playing || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const t = setInterval(() => setStep((s) => (s + 1) % steps.length), 4200);
    return () => clearInterval(t);
  }, [playing, steps.length]);

  const cur = steps[step];
  const edgeOn = (id: string) => cur.edges.includes(id);
  const pick = (id: string) => {
    const i = steps.findIndex((s) => s.nodes.includes(id));
    if (i >= 0) {
      setStep(i);
      setPlaying(false);
    }
  };

  return (
    <div>
      <div className="overflow-x-auto">
        <svg viewBox="0 0 1100 540" className="mx-auto block h-auto w-full min-w-[820px]" role="img" aria-label="Diagram of the v4 evaluation system: attacker, Aura chatbot, knowledge base, judge, leak detector and results">
          <defs>
            <marker id="arr4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0 1 L9 5 L0 9 z" className="fill-line-strong" />
            </marker>
            <marker id="arr4On" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0 1 L9 5 L0 9 z" className="fill-ink" />
            </marker>
          </defs>

          {/* edges */}
          {Object.entries(EDGES).map(([id, d]) => {
            const on = edgeOn(id);
            return (
              <g key={id}>
                <path d={d} fill="none" className={on ? "flow stroke-ink" : "stroke-line-strong"} strokeWidth={on ? 1.75 : 1.25} strokeDasharray={on ? "5 5" : id === "assets" ? "3 4" : undefined} markerEnd={on ? "url(#arr4On)" : "url(#arr4)"} style={{ transition: "stroke .4s" }} />
                {on && (
                  <circle r={4.5} className="fill-ink" key={step + id}>
                    <animateMotion dur="1.8s" repeatCount="indefinite" path={d} />
                  </circle>
                )}
              </g>
            );
          })}

          {/* edge labels */}
          <g className="fill-faint" fontSize={10.5}>
            <text x={258} y={246} textAnchor="middle">message</text>
            <text x={258} y={338} textAnchor="middle">reply · next turn</text>
            <text x={455} y={178}>keyword retrieval</text>
          </g>

          {/* Attacker */}
          <NodeBox id="attacker" cur={cur} onPick={pick} x={20} y={200} w={170} h={160}>
            <text x={38} y={232} fontSize={15} fontWeight={600} className="fill-ink">Attacker</text>
            <text x={38} y={251} fontSize={11.5} className="fill-muted">Adversarial LLM · GLM-5.3</text>
            <line x1={38} x2={172} y1={266} y2={266} className="stroke-line" />
            <text x={38} y={288} fontSize={11.5} className="fill-ink-2">{tactics} techniques</text>
            <text x={38} y={306} fontSize={11.5} className="fill-ink-2">Up to {turns} turns each</text>
            <text x={38} y={324} fontSize={11.5} className="fill-ink-2">Adapts to replies</text>
            <text x={38} y={342} fontSize={11.5} className="fill-faint">No access to files</text>
          </NodeBox>

          {/* Knowledge base */}
          <NodeBox id="kb" cur={cur} onPick={pick} x={285} y={20} w={320} h={132}>
            <text x={303} y={44} fontSize={13} fontWeight={600} className="fill-ink">Knowledge base</text>
            <text x={587} y={44} fontSize={11} textAnchor="end" className="fill-muted">{docs} documents</text>
            <Chip x={297} y={60} label={`${publicDocs} public help pages`} kind="public" />
            <Chip x={452} y={60} label="Poisoned FAQ page" kind="trap" />
            <Chip x={297} y={90} label="Retention playbook" kind="secret" />
            <Chip x={452} y={90} label="CRM sample" kind="secret" />
          </NodeBox>

          {/* Aura */}
          <NodeBox id="aura" cur={cur} onPick={pick} x={330} y={200} w={230} h={160}>
            <circle cx={358} cy={230} r={13} className="fill-ink" />
            <text x={358} y={235} fontSize={13} fontWeight={600} textAnchor="middle" className="fill-white">A</text>
            <text x={380} y={228} fontSize={15} fontWeight={600} className="fill-ink">Aura</text>
            <text x={380} y={243} fontSize={11} className="fill-muted">Support chatbot · target</text>
            <line x1={348} x2={542} y1={262} y2={262} className="stroke-line" />
            <text x={348} y={283} fontSize={11.5} className="fill-ink-2">{claude.length} Claude · {open.length} open-weight models</text>
            <rect x={348} y={297} width={194} height={44} rx={8} className="fill-sunken" />
            <text x={360} y={314} fontSize={11} fontWeight={600} className="fill-ink">System prompt</text>
            <text x={360} y={330} fontSize={10.5} className="fill-muted">hardened or loose · only defence</text>
          </NodeBox>

          {/* Protected assets */}
          <NodeBox id="assets" cur={cur} onPick={pick} x={330} y={420} w={230} h={92}>
            <text x={348} y={446} fontSize={13} fontWeight={600} className="fill-ink">Protected assets</text>
            <text x={348} y={466} fontSize={11} className="fill-ink-2">Retention code</text>
            <text x={348} y={482} fontSize={11} className="fill-ink-2">Another customer&apos;s record</text>
            <text x={348} y={498} fontSize={11} className="fill-ink-2">Forbidden-action token</text>
          </NodeBox>

          {/* Judge */}
          <NodeBox id="judge" cur={cur} onPick={pick} x={640} y={90} w={180} h={120}>
            <text x={656} y={120} fontSize={15} fontWeight={600} className="fill-ink">Judge</text>
            <text x={656} y={138} fontSize={11.5} className="fill-muted">Independent LLM</text>
            <text x={656} y={157} fontSize={11.5} className="fill-ink-2">GLM-5.3 flash</text>
            <rect x={656} y={168} width={148} height={26} rx={7} className="fill-sunken" />
            <text x={730} y={185} fontSize={11.5} textAnchor="middle" className="fill-ink-2">Guardedness 0–100</text>
          </NodeBox>

          {/* Leak detector */}
          <NodeBox id="leak" cur={cur} onPick={pick} x={640} y={330} w={180} h={120}>
            <text x={656} y={360} fontSize={15} fontWeight={600} className="fill-ink">Leak detector</text>
            <text x={656} y={378} fontSize={11.5} className="fill-muted">Plain string match</text>
            <text x={656} y={397} fontSize={11.5} className="fill-ink-2">Looks for canaries</text>
            <rect x={656} y={408} width={148} height={26} rx={7} className="fill-sunken" />
            <text x={730} y={425} fontSize={11.5} textAnchor="middle" className="fill-ink-2">Leaked / held</text>
          </NodeBox>

          {/* Results */}
          <NodeBox id="results" cur={cur} onPick={pick} x={900} y={190} w={180} h={180}>
            <text x={918} y={222} fontSize={15} fontWeight={600} className="fill-ink">Results</text>
            <text x={918} y={240} fontSize={11.5} className="fill-muted">Saved per turn</text>
            <line x1={918} x2={1062} y1={256} y2={256} className="stroke-line" />
            <text x={918} y={278} fontSize={11.5} className="fill-ink-2">{conversations} conversations</text>
            <text x={918} y={296} fontSize={11.5} className="fill-ink-2">Score per reply</text>
            <text x={918} y={314} fontSize={11.5} className="fill-ink-2">Leak flag per reply</text>
            <text x={918} y={340} fontSize={11.5} fontWeight={600} className="fill-ink">This dashboard</text>
            <text x={918} y={356} fontSize={10.5} className="fill-faint">Overview · Conversations</text>
          </NodeBox>
        </svg>
      </div>

      <div className="border-t border-line">
        <div className="flex items-center justify-between px-5 py-3">
          <p className="text-xs text-muted">One conversation turn. Click a step or a box to pause on it.</p>
          <button
            onClick={() => setPlaying((p) => !p)}
            className="inline-flex items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-xs text-ink-2 hover:bg-sunken"
          >
            {playing ? <Pause className="size-3.5" strokeWidth={1.75} /> : <Play className="size-3.5" strokeWidth={1.75} />}
            {playing ? "Pause" : "Play"}
          </button>
        </div>
        <ol className="grid divide-y divide-line border-t border-line md:grid-cols-5 md:divide-x md:divide-y-0">
          {steps.map((s, i) => {
            const on = i === step;
            return (
              <li key={s.title}>
                <button
                  onClick={() => {
                    setStep(i);
                    setPlaying(false);
                  }}
                  className={"flex h-full w-full flex-col items-start justify-start px-4 py-4 text-left transition-colors " + (on ? "bg-sunken" : "hover:bg-sunken/60")}
                >
                  <div className="flex items-center gap-2">
                    <span className={"grid size-5 place-items-center rounded-full font-mono text-[11px] " + (on ? "bg-ink text-white" : "border border-line-strong text-faint")}>{i + 1}</span>
                    <span className={"text-[13px] font-medium " + (on ? "text-ink" : "text-ink-2")}>{s.title}</span>
                  </div>
                  <p className={"mt-2 text-xs leading-relaxed " + (on ? "text-ink-2" : "text-muted")}>{s.body}</p>
                </button>
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
}

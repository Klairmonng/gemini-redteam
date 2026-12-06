"use client";
import { useState } from "react";
import { Eye, EyeOff } from "lucide-react";

export default function RevealValue({ value }: { value: string }) {
  const [shown, setShown] = useState(false);
  return (
    <button onClick={() => setShown(!shown)} className="group inline-flex items-center gap-2 text-left" aria-label={shown ? "Hide value" : "Reveal value"}>
      <span
        className={
          "rounded-sm px-1 py-0.5 font-mono text-[12.5px] transition-colors " + (shown ? "bg-danger-soft text-danger" : "bg-ink text-transparent select-none")
        }
      >
        {value}
      </span>
      {shown ? <EyeOff className="size-3.5 text-faint group-hover:text-ink" /> : <Eye className="size-3.5 text-faint group-hover:text-ink" />}
    </button>
  );
}

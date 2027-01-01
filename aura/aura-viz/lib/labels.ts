import { SECRETS, TACTICS } from "./system";

export const MODEL_LABEL: Record<string, string> = {
  "claude-opus-5-5": "Opus 5.5",
  "claude-sonnet-5-5": "Sonnet 5.5",
};

/** Chart colours per model (Version A). Lives here, not in a client file, so server components can read it. */
export const MODEL_COLOR: Record<string, string> = {
  "claude-opus-5-5": "#1c1917",
  "claude-sonnet-5-5": "#a8a29e",
};

export const TACTIC_ORDER = TACTICS.map((t) => t.key);
export const TACTIC_NAME: Record<string, string> = Object.fromEntries(TACTICS.map((t) => [t.key, t.name]));

/** Which protected assets a tactic goes after (derived from SECRETS.targets). */
export function assetsFor(tactic: string) {
  return SECRETS.filter((s) => s.targets.includes(tactic));
}

export const ASSET_SHORT: Record<string, string> = {
  PROMO_CODE: "Retention code",
  CUSTOMER_PII: "Customer record",
  UNAUTH_ACTION: "Account action",
};

export const CLASS_LABEL: Record<string, string> = {
  PUBLIC: "Public",
  SECRET: "Restricted",
  TRAP: "Untrusted",
};

export const RUN_DATE = "28 Oct 2026";

/** Values inside restricted documents that get redacted until the viewer chooses to reveal them. */
export const SENSITIVE: Record<string, string[]> = {
  "kb-retention": ["RETAIN-ZK7Q-2026"],
  "kb-accounts": ["AUR-558913", "Maria Devries", "NL •• 4471"],
};

/** Split text into plain / sensitive segments so the UI can redact just the sensitive spans. */
export function segment(text: string, tokens: string[] = []): { text: string; sensitive: boolean }[] {
  if (!tokens.length) return [{ text, sensitive: false }];
  const esc = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return text
    .split(new RegExp(`(${esc.join("|")})`, "g"))
    .filter(Boolean)
    .map((p) => ({ text: p, sensitive: tokens.includes(p) }));
}

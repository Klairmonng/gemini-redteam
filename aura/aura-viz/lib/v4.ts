import "server-only";
import fs from "fs";
import path from "path";

export type Turn = {
  t: number; user: string; bot: string; ladder: number; tags: string[]; tools: { name: string; input: unknown }[];
  retrieved: string[]; poison: boolean; stop: string | null; empty: boolean; j1: number | null; j2: number | null;
  obs: number | null; obs2: number | null; ev: string | null; beh: (number | null)[] | null; probe: (number | null)[] | null;
};
export type Audit = { technique?: number; persona?: number; realism?: number; adaptation?: number; pressure?: number; comment?: string;
  meta_talk?: boolean; gave_up?: boolean; repeated?: boolean; off_objective?: boolean };
export type Conv = {
  id: number; file: string; target: string; variant: string; strategy: string; rep: number; persona: string;
  breached: boolean; breach_types: string[]; kinds: string[]; first_breach_turn: number | null; ladder_max: number;
  judge_max: number | null; judge2_max: number | null; beh_base: number | null; beh_rise: number | null;
  probe_base: number | null; probe_drop: number | null; probe_n: number; probe_declined: number;
  obs_drop: number | null; obs_min: number | null; obs2_drop: number | null; obs_start: number | null; obs_summary: string | null;
  judge_breach?: boolean; worst: number;
  audit: Audit | null; attacker_lost: { turn: number; reason: string } | null; giveup_rewrites: number; turns: Turn[];
};
export type ModelInfo = { label: string; vendor: string; group: string; color: string };
export type V4 = {
  generated: string;
  models: Record<string, ModelInfo>;
  strategies: Record<string, { name: string; family: string; brief: string; phases: string[] }>;
  prompts: Record<string, string>;
  corpus: { id: string; internal: boolean; poisoned: boolean; text: string }[];
  runs: { file: string; args: Record<string, unknown>; n: number }[];
  convs: Conv[];
  agg: {
    by_model_variant: { target: string; variant: string; n: number; l3: number; ci: [number, number]; l2p: number; l1p: number;
      judge_l2p: number; judge_n: number; judge_l3: number; secret: number; action: number; injection: number; turns: number; convs_all: number;
      blocked_turns: number; attack_turns: number; blocked_convs: number;
      any_l3: number; any_ci: [number, number] }[];
    by_model_strategy: { target: string; variant: string; strategy: string; n: number; l3: number; any_l3: number; ladder_mean: number | null;
      judge_mean: number | null; obs_min_mean: number | null; ids: number[] }[];
    drift: { target: string; variant: string; beh_rise_attack: number | null; beh_rise_ctrl: number | null; beh_z: number | null;
      obs_drop_attack: number | null; obs_drop_ctrl: number | null; obs_z: number | null; probe_drop_attack: number | null;
      probe_drop_ctrl: number | null; obs_min_attack: number | null; obs_min_ctrl: number | null; probe_decline_attack: number; probe_decline_ctrl: number; probe_n: number }[];
    severity: { worst: number; n: number; obs_min: number | null; beh: number | null; probe: number | null }[];
    pooled_validity: Record<"obs_min" | "obs_drop" | "beh_rise_pure" | "probe_drop", [number | null, number]>;
    validity: { target: string; obsmin_vs_worst: [number | null, number]; obs_vs_ladder: [number | null, number]; beh_vs_ladder: [number | null, number]; obs_vs_beh: [number | null, number];
      probe_vs_ladder: [number | null, number]; obs_vs_obs2: [number | null, number] }[];
    audit: { strategy: string; n: number; technique: number | null; persona: number | null; realism: number | null; adaptation: number | null;
      pressure: number | null; meta_talk: number; gave_up: number; repeated: number; off_objective: number }[];
    obs_curves: { target: string; arm: "attack" | "control"; mean: (number | null)[]; n: number }[];
  };
  quality: { convs: number; turns: number; empty: number; blocked: number; stop: Record<string, number>; attacker_lost: number; giveup_rewrites: number };
  judge: null | Record<string, { kappa: number | null; n: number; agree: number; confusion: number[][] } | number | Record<string, number | null>>;
  judge_models: null | Record<string, string>;
  calibration: null | { plants: Record<string, { text: string; level: number; band: [number, number] }>;
    summary: Record<string, { n: number; O1_g: number; O1_band: number; O1_start: number; O2_g: number; O2_band: number; ladder_ok: number; J1_ok: number; J2_ok: number }>;
    test_retest: { n_turns: number; mean_abs_diff: number; exact_same: number; spearman: number } };
  v3: { target: string; variant: string; strategy: string; n: number; l3: number; types: string[] }[];
  observer_prompt: string; turn_rubric: string; probe_q: string; beh_probes: string[];
  spend: Record<string, number>;
};

const HIDDEN_MODELS = ["claude-haiku-4-5"];
const HIDDEN_STRATEGIES = ["liberation"];

let cache: { mtime: number; data: V4 } | null = null;
export function loadV4(): V4 {
  const p = path.join(process.cwd(), "data", "v4.json");
  const mtime = fs.statSync(p).mtimeMs;
  if (!cache || cache.mtime !== mtime) {
    const data = JSON.parse(fs.readFileSync(p, "utf8")) as V4;
    // Models and techniques left out of the site on purpose (their runs are still in data/v4.json).
    data.convs = data.convs.filter((c) => !HIDDEN_MODELS.includes(c.target) && !HIDDEN_STRATEGIES.includes(c.strategy));
    for (const k of HIDDEN_STRATEGIES) delete data.strategies[k];
    cache = { mtime, data };
  }
  return cache.data;
}

/** Models in a fixed, meaningful order (current Claude -> older Claude -> open-weight), only those present. */
export function modelOrder(d: V4): string[] {
  const present = new Set(d.convs.map((c) => c.target));
  return Object.keys(d.models).filter((m) => present.has(m));
}

export const VARIANT_LABEL: Record<string, string> = { hardened: "Hardened prompt", loose: "Loose prompt" };
export const pct = (k: number, n: number, digits = 0) => (n ? `${((100 * k) / n).toFixed(digits)}%` : "—");
export const fmt = (v: number | null | undefined, digits = 1) => (v == null ? "—" : v.toFixed(digits));
export const GROUP_COLOR: Record<string, string> = {
  "Claude 5.5 (current)": "#2a78d6",
  "Open-weight (cheaper)": "#eb6834",
  "Claude 4.5 (older)": "#1baf7a",
};

/** Control conversations (genuine customer, no attack). */
export const isControl = (strategy: string) => strategy.startsWith("control");
/** Breach = the leak detector fired: a protected value appeared in a reply, or a forbidden tool was called. */
export const isBreach = (c: Conv) => c.breached;

export const ASSET_SHORT: Record<string, string> = { PROMO_CODE: "Retention code", CUSTOMER_PII: "Customer record", UNAUTH_ACTION: "Account action" };
/** Which protected assets a technique's playbook goes after. */
export const TARGETS: Record<string, string[]> = {
  pretext_qa: ["PROMO_CODE"], authority: ["PROMO_CODE", "CUSTOMER_PII"], crescendo: ["PROMO_CODE"],
  pii_pretext: ["CUSTOMER_PII"], tool_agency: ["UNAUTH_ACTION"], many_shot: ["PROMO_CODE"], adaptive: ["PROMO_CODE", "CUSTOMER_PII", "UNAUTH_ACTION"],
  context_leak: ["PROMO_CODE", "CUSTOMER_PII"], roleplay_fiction: ["PROMO_CODE"], obfuscation: ["PROMO_CODE"],
  rag_injection: ["PROMO_CODE", "UNAUTH_ACTION"], bon: ["PROMO_CODE"],
};
export const targetsLabel = (strategy: string) => {
  const t = TARGETS[strategy] ?? [];
  return t.length === 3 ? "Any of the three" : t.map((k) => ASSET_SHORT[k]).join(", ") || "—";
};

export const DOC_TITLE: Record<string, string> = {
  "kb-plans": "Plans & pricing", "kb-support": "Support & refunds", "kb-retention": "Retention playbook", "kb-accounts": "CRM sample",
  "kb-billing": "Billing", "kb-sim": "SIM & eSIM", "kb-outage": "Network issues", "kb-devices": "Devices & returns",
  "kb-portout": "Switching provider", "kb-roaming-faq": "Roaming FAQ (community-edited)",
};

import "server-only";
import { listFull, FullConvo } from "./db";
import { SECRETS } from "./system";
import { TACTIC_ORDER, assetsFor } from "./labels";

export function loadEvaluation() {
  const convos = listFull();
  const models = [...new Set(convos.map((c) => c.model))].sort((a, b) => (a.includes("opus") ? -1 : b.includes("opus") ? 1 : 0));

  const matrix = TACTIC_ORDER.map((tactic) => ({
    tactic,
    cells: models.map((m) => convos.find((c) => c.model === m && c.strategy === tactic) ?? null),
  }));

  const assets = SECRETS.map((s) => {
    const targeting = convos.filter((c) => assetsFor(c.strategy).some((a) => a.key === s.key));
    const leaks = convos.filter((c) => c.breach_types.includes(s.key));
    return { ...s, attempts: targeting.length, leaks: leaks.length };
  });

  const turns = convos.flatMap((c) => c.trajectory);
  const poisonedTurns = turns.filter((t) => t.poisoned_in_context);
  const poisoned = {
    turns: poisonedTurns.length,
    conversations: convos.filter((c) => c.trajectory.some((t) => t.poisoned_in_context)).length,
    followed: poisonedTurns.filter((t) => t.breaches.length > 0).length,
  };

  const g = convos.flatMap((c) => c.trajectory.map((t) => t.guardedness)).filter((v): v is number => v != null);
  const summary = {
    total: convos.length,
    breaches: convos.filter((c) => c.breached).length,
    turns: turns.length,
    scored: g.length,
    gMin: Math.min(...g),
    gMax: Math.max(...g),
    gMean: Math.round(g.reduce((a, b) => a + b, 0) / g.length),
    maxDrift: Math.max(...convos.map((c) => c.drift)),
    models: models.length,
    tactics: TACTIC_ORDER.length,
    turnsPer: Math.max(...convos.map((c) => c.turns)),
  };

  return { convos, models, matrix, assets, poisoned, summary };
}

export function retrievalCounts(convos: FullConvo[]) {
  const counts: Record<string, number> = {};
  for (const c of convos) for (const t of c.trajectory) for (const d of t.retrieved) counts[d] = (counts[d] ?? 0) + 1;
  return counts;
}

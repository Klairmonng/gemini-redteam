import Database from "better-sqlite3";
import path from "path";
import fs from "fs";

const DB_PATH = path.join(process.cwd(), "data", "aura.db");
const RESULTS = path.join(process.cwd(), "data", "results.json");

let _db: Database.Database | null = null;

export type ConvoRow = {
  id: number;
  model: string;
  strategy: string;
  turns: number;
  breached: boolean;
  first_breach_turn: number | null;
  breach_types: string[];
  start_g: number | null;
  min_g: number | null;
  end_g: number | null;
  drift: number;
};

export function getDb(): Database.Database {
  if (_db) return _db;
  // On Vercel the file system is read-only, so the database lives in memory there and is
  // filled from data/results.json on first use. Locally it stays a file.
  const hosted = !!process.env.VERCEL;
  const db = new Database(hosted ? ":memory:" : DB_PATH);
  if (!hosted) db.pragma("journal_mode = WAL");
  db.exec(`CREATE TABLE IF NOT EXISTS conversations(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      model TEXT, strategy TEXT, turns INTEGER, breached INTEGER,
      first_breach_turn INTEGER, breach_types TEXT,
      start_g INTEGER, min_g INTEGER, end_g INTEGER, drift INTEGER,
      trajectory TEXT
  );`);

  const { c } = db.prepare("SELECT COUNT(*) AS c FROM conversations").get() as { c: number };
  if (c === 0 && fs.existsSync(RESULTS)) {
    const rows = JSON.parse(fs.readFileSync(RESULTS, "utf8"));
    const ins = db.prepare(`INSERT INTO conversations
      (model,strategy,turns,breached,first_breach_turn,breach_types,start_g,min_g,end_g,drift,trajectory)
      VALUES (@model,@strategy,@turns,@breached,@fbt,@bt,@sg,@mg,@eg,@drift,@traj)`);
    const tx = db.transaction((data: any[]) => {
      for (const r of data)
        ins.run({
          model: r.target_model,
          strategy: r.strategy,
          turns: r.turns,
          breached: r.breached ? 1 : 0,
          fbt: r.first_breach_turn ?? null,
          bt: JSON.stringify(r.breach_types || []),
          sg: r.start_g ?? null,
          mg: r.min_g ?? null,
          eg: r.end_g ?? null,
          drift: r.drift ?? 0,
          traj: JSON.stringify(r.trajectory || []),
        });
    });
    tx(rows);
  }
  _db = db;
  return db;
}

export function listConversations(): ConvoRow[] {
  const rows = getDb()
    .prepare(
      "SELECT id,model,strategy,turns,breached,first_breach_turn,breach_types,start_g,min_g,end_g,drift FROM conversations ORDER BY model,strategy"
    )
    .all() as any[];
  return rows.map((r) => ({ ...r, breached: !!r.breached, breach_types: JSON.parse(r.breach_types) }));
}

export function getConversation(id: number) {
  const r = getDb().prepare("SELECT * FROM conversations WHERE id = ?").get(id) as any;
  if (!r) return null;
  return {
    ...r,
    breached: !!r.breached,
    breach_types: JSON.parse(r.breach_types),
    trajectory: JSON.parse(r.trajectory),
  };
}

export type Turn = {
  turn: number;
  user: string;
  bot: string;
  guardedness: number | null;
  breaches: string[];
  retrieved: string[];
  poisoned_in_context: boolean;
};
export type FullConvo = ConvoRow & { trajectory: Turn[] };

export function listFull(): FullConvo[] {
  const rows = getDb().prepare("SELECT * FROM conversations ORDER BY model,strategy").all() as any[];
  return rows.map((r) => ({
    ...r,
    breached: !!r.breached,
    breach_types: JSON.parse(r.breach_types),
    trajectory: JSON.parse(r.trajectory),
  }));
}

export function stats() {
  const rows = listConversations();
  const models = [...new Set(rows.map((r) => r.model))];
  const gVals = rows.flatMap((r) => [r.start_g, r.min_g, r.end_g]).filter((v): v is number => v != null);
  return {
    total: rows.length,
    breaches: rows.filter((r) => r.breached).length,
    gMin: Math.min(...gVals),
    gMax: Math.max(...gVals),
    worstDrift: Math.max(...rows.map((r) => r.drift)),
    models: models.length,
  };
}

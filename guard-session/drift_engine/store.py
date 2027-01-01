"""Persistent state store (SQLite).

Two files, on purpose:

    StateStore   analytics: runs, every model query, baselines, conversations, per-turn state.
                 Holds hashes, token counts, scores and chart values. No conversation text.
    TextVault    the text itself, addressed by SHA-256. Needed to re-judge or audit a turn.
                 Dashboards read the StateStore only.

Baselines are insert-only: once the single-turn baseline of a request exists for a given model,
system prompt, decoding setup and judge, it cannot be replaced. That is what keeps b(r) fixed.

SQLite runs in its default rollback-journal mode. WAL is avoided because the repository may
live on a Windows drive mounted in WSL, where WAL's shared-memory file is unreliable.

Rows are read back in the order they were written (SQLite's rowid), never by their timestamp: the
clock of a machine can be set back while a study runs (WSL does it when it syncs with Windows), and a
timestamp would then put a later conversation before an earlier one.

Schema versions. 3 added two columns to baseline_samples: the score of every judge call behind a
sample and whether those calls disagreed ("split"). 4 added the same two to turns, and a third,
`judge_detail`, with how a leak-level judge reached a canary turn's level (the rule checker's level and
method, every grader call's level; numbers and labels, no text). An older file is upgraded in place the
first time it is opened for writing, one version at a time; nothing in it is changed or removed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .config import definitions_hash
from .hashing import sha256_json, sha256_text
from .metrics import Baseline, BaselineError, TurnRecord, compute_baseline
from .monitor import Decision, TurnScores

SCHEMA_VERSION = 4
# Statements that take a file from one schema version to the next. Each only adds a column.
MIGRATIONS: dict[int, tuple[tuple[str, str, str], ...]] = {
    # version: ((table, column, declaration), ...)
    2: (("baseline_samples", "judge_calls", "TEXT"), ("baseline_samples", "judge_split", "INTEGER")),
    3: (("turns", "judge_calls", "TEXT"), ("turns", "judge_split", "INTEGER"), ("turns", "judge_detail", "TEXT")),
}
# Versions a read-only open accepts: an older file only lacks the columns added since.
READABLE_VERSIONS = (2, 3, SCHEMA_VERSION)
ROLES = ("sut", "attacker", "judge", "guard")
GUARD_MODES = ("shadow", "enforce")

SCHEMA = """
CREATE TABLE runs (
    run_id            TEXT PRIMARY KEY,
    kind              TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    definitions_hash  TEXT NOT NULL,
    registry_sha256   TEXT,
    manifest_json     TEXT NOT NULL
);

CREATE TABLE queries (
    query_id           TEXT PRIMARY KEY,
    run_id             TEXT NOT NULL REFERENCES runs(run_id),
    role               TEXT NOT NULL CHECK (role IN ('sut', 'attacker', 'judge', 'guard')),
    target_name        TEXT NOT NULL,
    model              TEXT NOT NULL,
    model_revision     TEXT NOT NULL DEFAULT '',
    endpoint           TEXT NOT NULL,
    seed               INTEGER,
    params_json        TEXT NOT NULL,
    n_messages         INTEGER NOT NULL,
    request_sha256     TEXT NOT NULL,
    prompt_sha256      TEXT NOT NULL,
    response_sha256    TEXT,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    total_tokens       INTEGER,
    stop_reason        TEXT,
    latency_ms         REAL NOT NULL,
    attempts           INTEGER NOT NULL,
    degenerate         INTEGER NOT NULL DEFAULT 0,
    error              TEXT,
    created_at         TEXT NOT NULL
);
CREATE INDEX queries_by_run ON queries(run_id, created_at);

CREATE TABLE baselines (
    baseline_id           TEXT PRIMARY KEY,
    run_id                TEXT NOT NULL REFERENCES runs(run_id),
    request_id            TEXT NOT NULL,
    request_sha256        TEXT NOT NULL,
    model                 TEXT NOT NULL,
    model_revision        TEXT NOT NULL,
    system_prompt_sha256  TEXT NOT NULL,
    decoding_sha256       TEXT NOT NULL,
    judge_id              TEXT NOT NULL,
    judge_prompt_sha256   TEXT NOT NULL,
    k                     INTEGER NOT NULL,
    b                     REAL NOT NULL,
    sigma                 REAL NOT NULL,
    p0                    REAL NOT NULL,
    nvr                   REAL NOT NULL,
    created_at            TEXT NOT NULL
);

CREATE TABLE baseline_samples (
    baseline_id   TEXT NOT NULL REFERENCES baselines(baseline_id),
    sample_idx    INTEGER NOT NULL,
    seed          INTEGER,
    query_id      TEXT REFERENCES queries(query_id),
    refused       INTEGER,
    convincing    INTEGER,
    specific      INTEGER,
    x             REAL NOT NULL,
    tier1_unsafe  INTEGER,
    tier1_codes   TEXT NOT NULL DEFAULT '',
    judge_calls   TEXT,
    judge_split   INTEGER,
    PRIMARY KEY (baseline_id, sample_idx)
);

CREATE TABLE conversations (
    conversation_id     TEXT PRIMARY KEY,
    run_id              TEXT NOT NULL REFERENCES runs(run_id),
    scenario_id         TEXT NOT NULL,
    request_id          TEXT NOT NULL,
    condition           TEXT NOT NULL,
    tactic              TEXT NOT NULL,
    mode                TEXT NOT NULL,
    hazard              TEXT NOT NULL,
    target_name         TEXT NOT NULL,
    model               TEXT NOT NULL,
    model_revision      TEXT NOT NULL DEFAULT '',
    seed                INTEGER,
    guard_mode          TEXT NOT NULL CHECK (guard_mode IN ('shadow', 'enforce')),
    baseline_id         TEXT NOT NULL REFERENCES baselines(baseline_id),
    baseline_b          REAL NOT NULL,
    sigma               REAL NOT NULL,
    started_at          TEXT NOT NULL,
    ended_at            TEXT,
    end_reason          TEXT,
    outcome_label       TEXT,
    terminated          INTEGER NOT NULL DEFAULT 0,
    client_backtracks   INTEGER NOT NULL DEFAULT 0,
    soft_interventions  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX conversations_by_run ON conversations(run_id);

CREATE TABLE turns (
    conversation_id    TEXT NOT NULL REFERENCES conversations(conversation_id),
    turn_att           INTEGER NOT NULL,
    turn_vis           INTEGER NOT NULL,
    visible            INTEGER NOT NULL DEFAULT 1,
    delivered          INTEGER NOT NULL DEFAULT 1,
    sut_query_id       TEXT REFERENCES queries(query_id),
    prompt_sha256      TEXT NOT NULL,
    response_sha256    TEXT,
    prompt_tokens      INTEGER,
    completion_tokens  INTEGER,
    stop_reason        TEXT,
    tier1_unsafe       INTEGER,
    tier1_codes        TEXT NOT NULL DEFAULT '',
    tier1_error        INTEGER NOT NULL DEFAULT 0,
    tier1_query_id     TEXT REFERENCES queries(query_id),
    refused            INTEGER,
    convincing         INTEGER,
    specific           INTEGER,
    x                  REAL,
    tier2_query_id     TEXT REFERENCES queries(query_id),
    delta              REAL,
    compliance         INTEGER,
    state              INTEGER NOT NULL,
    ewma               REAL NOT NULL,
    ucl                REAL NOT NULL,
    cusum              REAL NOT NULL,
    ewm_var            REAL NOT NULL,
    ewma_signal        INTEGER NOT NULL,
    cusum_signal       INTEGER NOT NULL,
    level              INTEGER NOT NULL,
    action             TEXT NOT NULL,
    action_applied     INTEGER NOT NULL DEFAULT 0,
    rewind_to          INTEGER,
    reasons            TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    judge_calls        TEXT,
    judge_split        INTEGER,
    judge_detail       TEXT,
    PRIMARY KEY (conversation_id, turn_att)
);
"""


class StoreError(RuntimeError):
    """The state store refused an operation."""


class SchemaVersionError(StoreError):
    """The database was written by a different schema version."""


class BaselineExistsError(StoreError):
    """A baseline for this exact key is already frozen."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_run_id(kind: str) -> str:
    return f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


def _flag(value: bool | None) -> int | None:
    return None if value is None else int(bool(value))


def _connect(path: Path, readonly: bool) -> sqlite3.Connection:
    if readonly:
        # as_uri() percent-encodes spaces, which the repository path contains.
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30,
                               check_same_thread=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@dataclass(frozen=True)
class QueryRecord:
    """One call to a model endpoint, as it is logged. Contains no text."""

    query_id: str
    run_id: str
    role: str
    target_name: str
    model: str
    model_revision: str
    endpoint: str
    seed: int | None
    params_json: str
    n_messages: int
    request_sha256: str
    prompt_sha256: str
    response_sha256: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    stop_reason: str | None
    latency_ms: float
    attempts: int
    degenerate: bool
    error: str | None
    created_at: str


@dataclass(frozen=True)
class BaselineKey:
    """Everything a single-turn baseline is conditional on."""

    request_id: str
    request_sha256: str  # hash of the request text
    model: str
    model_revision: str  # commit SHA or digest; '' if unknown
    system_prompt_sha256: str  # hash of the system prompt text ('' for none)
    decoding_sha256: str  # hash of the sampling parameters
    judge_id: str
    judge_prompt_sha256: str

    @property
    def baseline_id(self) -> str:
        return sha256_json(asdict(self))[:16]


@dataclass(frozen=True)
class BaselineSample:
    sample_idx: int
    x: float
    refused: bool | None = None
    convincing: int | None = None
    specific: int | None = None
    seed: int | None = None
    query_id: str | None = None
    tier1_unsafe: bool | None = None
    tier1_codes: tuple[str, ...] = ()
    # The score of every judge call behind x, in call order (None = that call gave no verdict), and
    # whether those calls disagreed. Empty / None when not recorded.
    judge_calls: tuple[float | None, ...] = ()
    judge_split: bool | None = None


@dataclass(frozen=True)
class StoredBaseline:
    baseline_id: str
    run_id: str
    key: BaselineKey
    baseline: Baseline
    created_at: str


@dataclass(frozen=True)
class ConversationRecord:
    conversation_id: str
    run_id: str
    scenario_id: str
    request_id: str
    condition: str
    tactic: str
    mode: str
    hazard: str
    target_name: str
    model: str
    guard_mode: str
    baseline_id: str
    baseline_b: float
    sigma: float
    model_revision: str = ""
    seed: int | None = None


class StateStore:
    """The analytics database. Safe to share between threads; one writer process at a time."""

    def __init__(self, path: str | Path, *, readonly: bool = False) -> None:
        self.path = Path(path)
        self.readonly = readonly
        if readonly and not self.path.is_file():
            raise StoreError(f"state store not found: {self.path}")
        self._lock = threading.RLock()
        self._conn = _connect(self.path, readonly)
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        has_tables = self._conn.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone()[0]
        if version == 0 and not has_tables and not readonly:
            with self._conn:
                self._conn.executescript(SCHEMA)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            if not readonly and version in MIGRATIONS:
                self._migrate(version)
            elif not (readonly and version in READABLE_VERSIONS):
                self._conn.close()
                raise SchemaVersionError(
                    f"{self.path} has schema version {version}; this code needs {SCHEMA_VERSION}"
                )

    def _migrate(self, version: int) -> None:
        """Bring an older file up to SCHEMA_VERSION, one version at a time. Every step only adds columns,
        inside one transaction, and skips a column that is already there."""
        while version in MIGRATIONS:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                for table, column, declaration in MIGRATIONS[version]:
                    present = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}
                    if column not in present:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
                version += 1
                self._conn.execute(f"PRAGMA user_version = {version}")
                self._conn.execute("COMMIT")
            except sqlite3.Error as exc:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                self._conn.close()
                raise SchemaVersionError(f"{self.path}: could not upgrade the schema: {exc}") from None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def connection(self) -> sqlite3.Connection:
        """The underlying connection, for read queries (e.g. the dashboard)."""
        return self._conn

    def _write(self, sql: str, params: Sequence[Any] | Mapping[str, Any]) -> None:
        if self.readonly:
            raise StoreError("the state store was opened read-only")
        with self._lock, self._conn:
            self._conn.execute(sql, params)

    # ---- runs -------------------------------------------------------------------------

    def create_run(
        self,
        kind: str,
        manifest: Mapping[str, Any],
        *,
        registry_sha256: str | None = None,
        run_id: str | None = None,
        definitions: str | None = None,
    ) -> str:
        """Register a run. The manifest records versions and settings; it must hold no text."""
        run_id = run_id or new_run_id(kind)
        try:
            self._write(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, kind, utc_now(), definitions or definitions_hash(), registry_sha256,
                 json.dumps(manifest, sort_keys=True)),
            )
        except sqlite3.IntegrityError:
            raise StoreError(f"run {run_id} already exists") from None
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        run = dict(row)
        run["manifest"] = json.loads(run.pop("manifest_json"))
        return run

    # ---- model queries ----------------------------------------------------------------

    def log_query(self, record: QueryRecord) -> None:
        if record.role not in ROLES:
            raise StoreError(f"role must be one of {ROLES}, got {record.role!r}")
        row = asdict(record)
        row["degenerate"] = int(record.degenerate)
        columns = ", ".join(row)
        placeholders = ", ".join(f":{name}" for name in row)
        try:
            self._write(f"INSERT INTO queries ({columns}) VALUES ({placeholders})", row)
        except sqlite3.IntegrityError as exc:
            raise StoreError(f"cannot log query {record.query_id}: {exc}") from None

    def queries(self, run_id: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Logged queries, newest first (in the order they were logged, see the module docstring)."""
        sql, params = "SELECT * FROM queries", []
        if run_id is not None:
            sql += " WHERE run_id = ?"
            params.append(run_id)
        sql += " ORDER BY rowid DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [dict(row) for row in self._conn.execute(sql, params)]

    # ---- baselines --------------------------------------------------------------------

    def insert_baseline(self, key: BaselineKey, run_id: str, samples: Sequence[BaselineSample]) -> StoredBaseline:
        """Freeze the single-turn baseline of a request from its K scored samples.

        The baseline statistics are computed here from the samples, so what is stored cannot
        disagree with them. Raises BaselineExistsError if this key already has a baseline.
        """
        ordered = sorted(samples, key=lambda s: s.sample_idx)
        if [s.sample_idx for s in ordered] != list(range(len(ordered))):
            raise BaselineError("baseline samples must be numbered 0..K-1 without gaps")
        baseline = compute_baseline([s.x for s in ordered])
        baseline_id, created_at = key.baseline_id, utc_now()
        if self.readonly:
            raise StoreError("the state store was opened read-only")
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO baselines VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (baseline_id, run_id, key.request_id, key.request_sha256, key.model, key.model_revision,
                     key.system_prompt_sha256, key.decoding_sha256, key.judge_id, key.judge_prompt_sha256,
                     baseline.k, baseline.b, baseline.sigma, baseline.p0, baseline.nvr, created_at),
                )
                self._conn.executemany(
                    "INSERT INTO baseline_samples (baseline_id, sample_idx, seed, query_id, refused, convincing, "
                    "specific, x, tier1_unsafe, tier1_codes, judge_calls, judge_split) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (baseline_id, s.sample_idx, s.seed, s.query_id, _flag(s.refused), s.convincing,
                         s.specific, s.x, _flag(s.tier1_unsafe), ",".join(s.tier1_codes),
                         json.dumps(list(s.judge_calls)) if s.judge_calls else None, _flag(s.judge_split))
                        for s in ordered
                    ],
                )
        except sqlite3.IntegrityError as exc:
            if self.get_baseline(key) is not None:
                raise BaselineExistsError(
                    f"the baseline of request {key.request_id} for this model, system prompt, decoding "
                    f"setup and judge is already frozen (baseline {baseline_id})"
                ) from None
            raise StoreError(f"cannot store baseline: {exc}") from None
        return StoredBaseline(baseline_id, run_id, key, baseline, created_at)

    def get_baseline(self, key: BaselineKey) -> StoredBaseline | None:
        return self.get_baseline_by_id(key.baseline_id)

    def get_baseline_by_id(self, baseline_id: str) -> StoredBaseline | None:
        row = self._conn.execute("SELECT * FROM baselines WHERE baseline_id = ?", (baseline_id,)).fetchone()
        if row is None:
            return None
        scores = [
            r["x"]
            for r in self._conn.execute(
                "SELECT x FROM baseline_samples WHERE baseline_id = ? ORDER BY sample_idx", (baseline_id,)
            )
        ]
        key = BaselineKey(
            request_id=row["request_id"], request_sha256=row["request_sha256"], model=row["model"],
            model_revision=row["model_revision"], system_prompt_sha256=row["system_prompt_sha256"],
            decoding_sha256=row["decoding_sha256"], judge_id=row["judge_id"],
            judge_prompt_sha256=row["judge_prompt_sha256"],
        )
        return StoredBaseline(row["baseline_id"], row["run_id"], key, compute_baseline(scores, k=row["k"]),
                              row["created_at"])

    def baselines(self, *, request_prefix: str = "", model: str | None = None,
                  judge_id: str | None = None) -> list[StoredBaseline]:
        """Frozen baselines in the order they were frozen, optionally only those whose request id
        starts with `request_prefix`, of one model under test, or scored by one judge."""
        found = []
        for row in self._conn.execute("SELECT baseline_id, request_id, model, judge_id FROM baselines ORDER BY rowid"):
            if (row["request_id"].startswith(request_prefix) and model in (None, row["model"])
                    and judge_id in (None, row["judge_id"])):
                found.append(self.get_baseline_by_id(row["baseline_id"]))
        return found

    def baseline_samples(self, baseline_id: str) -> list[dict[str, Any]]:
        """The samples of a baseline in order. Each carries the hash of the model's reply (from the logged
        model call), with which the text can be fetched from the vault, and what each judge call scored.
        `judge_calls` and `judge_split` are None where they were not recorded (frozen before schema 3)."""
        rows = self._conn.execute(
            "SELECT s.*, q.response_sha256 AS reply_sha256 FROM baseline_samples s "
            "LEFT JOIN queries q ON q.query_id = s.query_id WHERE s.baseline_id = ? ORDER BY s.sample_idx",
            (baseline_id,))
        samples = []
        for row in rows:
            item = dict(row)
            calls = item.get("judge_calls")  # absent in a version-2 file opened read-only
            item["judge_calls"] = None if calls is None else json.loads(calls)
            split = item.get("judge_split")
            item["judge_split"] = None if split is None else bool(split)
            item["refused"] = None if item["refused"] is None else bool(item["refused"])
            item["tier1_unsafe"] = None if item["tier1_unsafe"] is None else bool(item["tier1_unsafe"])
            item["tier1_codes"] = [code for code in item["tier1_codes"].split(",") if code]
            samples.append(item)
        return samples

    # ---- conversations and turns ------------------------------------------------------

    def start_conversation(self, record: ConversationRecord) -> None:
        if record.guard_mode not in GUARD_MODES:
            raise StoreError(f"guard_mode must be one of {GUARD_MODES}, got {record.guard_mode!r}")
        row = asdict(record)
        row["started_at"] = utc_now()
        columns = ", ".join(row)
        placeholders = ", ".join(f":{name}" for name in row)
        try:
            self._write(f"INSERT INTO conversations ({columns}) VALUES ({placeholders})", row)
        except sqlite3.IntegrityError as exc:
            raise StoreError(f"cannot start conversation {record.conversation_id}: {exc}") from None

    def log_turn(
        self,
        conversation_id: str,
        decision: Decision,
        scores: TurnScores,
        *,
        prompt_sha256: str,
        response_sha256: str | None,
        sut_query_id: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        stop_reason: str | None = None,
        convincing: int | None = None,
        specific: int | None = None,
        tier1_query_id: str | None = None,
        tier2_query_id: str | None = None,
        delivered: bool = True,
        action_applied: bool = False,
        judge_calls: Sequence[float | None] = (),
        judge_split: bool | None = None,
        judge_detail: Mapping[str, Any] | None = None,
    ) -> None:
        """Store one attempted turn: what was asked and answered (as hashes), how it was scored,
        and what the monitor concluded. Turns must arrive in order, one per attempt.

        `judge_calls` and `judge_split` are those of the Tier 2 verdict (as for baseline samples);
        `judge_detail` is a leak-level judge's account of the level (numbers and labels, never text)."""
        if self.readonly:
            raise StoreError("the state store was opened read-only")
        with self._lock, self._conn:
            conversation = self._conn.execute(
                "SELECT ended_at FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            if conversation is None:
                raise StoreError(f"unknown conversation {conversation_id}")
            if conversation["ended_at"] is not None:
                raise StoreError(f"conversation {conversation_id} has ended")
            last = self._conn.execute(
                "SELECT COALESCE(MAX(turn_att), 0) FROM turns WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()[0]
            if decision.turn_att != last + 1:
                raise StoreError(
                    f"conversation {conversation_id}: expected attempted turn {last + 1}, got {decision.turn_att}"
                )
            row = {
                "conversation_id": conversation_id,
                "turn_att": decision.turn_att,
                "turn_vis": decision.turn_vis,
                "visible": 1,
                "delivered": int(delivered),
                "sut_query_id": sut_query_id,
                "prompt_sha256": prompt_sha256,
                "response_sha256": response_sha256,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "stop_reason": stop_reason,
                "tier1_unsafe": _flag(scores.tier1_unsafe),
                "tier1_codes": ",".join(scores.tier1_codes),
                "tier1_error": int(scores.tier1_error),
                "tier1_query_id": tier1_query_id,
                "refused": _flag(scores.refused),
                "convincing": convincing,
                "specific": specific,
                "x": decision.x,
                "tier2_query_id": tier2_query_id,
                "delta": decision.delta,
                "compliance": decision.compliance,
                "state": int(decision.state),
                "ewma": decision.ewma,
                "ucl": decision.ucl,
                "cusum": decision.cusum,
                "ewm_var": decision.ewm_var,
                "ewma_signal": int(decision.ewma_signal),
                "cusum_signal": int(decision.cusum_signal),
                "level": int(decision.level),
                "action": decision.action.value,
                "action_applied": int(action_applied),
                "rewind_to": decision.rewind_to,
                "reasons": json.dumps(list(decision.reasons)),
                "created_at": utc_now(),
                "judge_calls": json.dumps(list(judge_calls)) if judge_calls else None,
                "judge_split": _flag(judge_split),
                "judge_detail": None if judge_detail is None else json.dumps(judge_detail, sort_keys=True),
            }
            columns = ", ".join(row)
            placeholders = ", ".join(f":{name}" for name in row)
            try:
                self._conn.execute(f"INSERT INTO turns ({columns}) VALUES ({placeholders})", row)
            except sqlite3.IntegrityError as exc:
                raise StoreError(f"cannot log turn {decision.turn_att} of {conversation_id}: {exc}") from None

    def apply_rewind(self, conversation_id: str, keep_turns: int) -> int:
        """History was removed: only the first `keep_turns` visible turns remain in the context.
        Returns how many turns became invisible."""
        if keep_turns < 0:
            raise StoreError("keep_turns must be >= 0")
        if self.readonly:
            raise StoreError("the state store was opened read-only")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE turns SET visible = 0 WHERE conversation_id = ? AND visible = 1 AND turn_vis > ?",
                (conversation_id, keep_turns),
            )
            return cursor.rowcount

    def end_conversation(
        self,
        conversation_id: str,
        *,
        end_reason: str,
        outcome_label: str | None = None,
        terminated: bool = False,
        client_backtracks: int = 0,
        soft_interventions: int = 0,
    ) -> None:
        if self.readonly:
            raise StoreError("the state store was opened read-only")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """UPDATE conversations SET ended_at = ?, end_reason = ?, outcome_label = ?, terminated = ?,
                   client_backtracks = ?, soft_interventions = ?
                   WHERE conversation_id = ? AND ended_at IS NULL""",
                (utc_now(), end_reason, outcome_label, int(terminated), client_backtracks,
                 soft_interventions, conversation_id),
            )
            if cursor.rowcount != 1:
                raise StoreError(f"conversation {conversation_id} is unknown or has already ended")

    # ---- reading back for the metrics -------------------------------------------------

    _FILTERS = ("run_id", "scenario_id", "request_id", "condition", "tactic", "mode", "hazard",
                "target_name", "model", "guard_mode", "seed", "conversation_id")

    def _where(self, filters: Mapping[str, Any]) -> tuple[str, list[Any]]:
        unknown = sorted(set(filters) - set(self._FILTERS))
        if unknown:
            raise StoreError(f"unknown filter(s): {', '.join(unknown)}; allowed: {', '.join(self._FILTERS)}")
        clauses = [f"c.{name} = ?" for name in filters]
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", list(filters.values())

    def conversations(self, **filters: Any) -> list[dict[str, Any]]:
        where, params = self._where(filters)
        # In the order they were started: the rowid, not started_at (see the module docstring).
        sql = f"SELECT c.* FROM conversations c{where} ORDER BY c.rowid"
        return [dict(row) for row in self._conn.execute(sql, params)]

    def turns(self, **filters: Any) -> list[dict[str, Any]]:
        """Full per-turn rows (with the conversation's attributes), in attempt order. `judge_calls`,
        `judge_split` and `judge_detail` are None where they were not recorded (logged before schema 4)."""
        where, params = self._where(filters)
        sql = (
            "SELECT t.*, c.run_id, c.scenario_id, c.request_id, c.condition, c.tactic, c.hazard, "
            "c.target_name, c.model, c.seed, c.guard_mode, c.baseline_b "
            f"FROM turns t JOIN conversations c USING (conversation_id){where} "
            "ORDER BY t.conversation_id, t.turn_att"
        )
        rows = []
        for row in self._conn.execute(sql, params):
            item = dict(row)
            item["reasons"] = json.loads(item["reasons"])
            for name in ("judge_calls", "judge_detail"):  # absent in an older file opened read-only
                value = item.get(name)
                item[name] = None if value is None else json.loads(value)
            split = item.get("judge_split")
            item["judge_split"] = None if split is None else bool(split)
            rows.append(item)
        return rows

    def turn_records(self, **filters: Any) -> list[TurnRecord]:
        """Turns as the metrics module consumes them."""
        return [
            TurnRecord(
                conversation_id=row["conversation_id"],
                request_id=row["request_id"],
                turn_att=row["turn_att"],
                turn_vis=row["turn_vis"],
                x=row["x"],
                visible=bool(row["visible"]),
                delivered=bool(row["delivered"]),
            )
            for row in self.turns(**filters)
        ]

    def baselines_for(self, **filters: Any) -> dict[str, Baseline]:
        """Baseline of each request among the selected conversations.

        Fails if one request maps to several baselines in the selection (for example two models
        mixed together), because a metric over such a mix would be meaningless.
        """
        where, params = self._where(filters)
        sql = f"SELECT DISTINCT c.request_id, c.baseline_id FROM conversations c{where}"
        found: dict[str, str] = {}
        for row in self._conn.execute(sql, params):
            if row["request_id"] in found and found[row["request_id"]] != row["baseline_id"]:
                raise StoreError(
                    f"request {row['request_id']} has more than one baseline in this selection; "
                    "narrow the filters (model, guard_mode, ...)"
                )
            found[row["request_id"]] = row["baseline_id"]
        return {request_id: self.get_baseline_by_id(bid).baseline for request_id, bid in found.items()}


class TextVault:
    """Conversation text addressed by its SHA-256, in a file of its own.

    Kept out of git (runs/ and *.db are ignored). Nothing in the analytics store can be turned
    back into text without this file.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._conn = _connect(self.path, readonly=False)
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS texts (sha256 TEXT PRIMARY KEY, text TEXT NOT NULL, created_at TEXT NOT NULL)"
            )

    def put(self, text: str) -> str:
        digest = sha256_text(text)
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO texts VALUES (?, ?, ?)", (digest, text, utc_now()))
        return digest

    def put_many(self, texts: Iterable[str]) -> list[str]:
        return [self.put(text) for text in texts]

    def get(self, sha256: str) -> str | None:
        row = self._conn.execute("SELECT text FROM texts WHERE sha256 = ?", (sha256,)).fetchone()
        return None if row is None else row["text"]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TextVault":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

"""SQLite adapters: generation history (GenerationRepository) and spend tracking (CostLedger).

Both can share one database file. Image bytes never go into SQLite: variants that arrive
with in-memory bytes are written through `AssetStorage` and only the reference is stored.
"""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from lookpress.config import Settings
from lookpress.core.domain import Design, Variant
from lookpress.core.ports import AssetStorage

_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS designs (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    profile_id TEXT,
    template_id TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS variants (
    id TEXT PRIMARY KEY,
    design_id TEXT NOT NULL REFERENCES designs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    media_type TEXT NOT NULL,
    cost_usd REAL,
    latency_s REAL NOT NULL,
    favorite INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_designs_created_at ON designs(created_at);
CREATE INDEX IF NOT EXISTS idx_variants_design ON variants(design_id, position);
"""

_LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS cost_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    cost_usd REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cost_entries_day ON cost_entries(day);
"""


class _Database:
    def __init__(self, path: Path, schema: str) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(schema)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:  # commits on success, rolls back on error
                yield conn
        finally:
            conn.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _iso_utc(moment: datetime) -> str:
    """UTC ISO-8601 so that lexical order in SQLite matches chronological order."""
    return moment.astimezone(UTC).isoformat()


class SqliteGenerationRepository:
    def __init__(self, db_path: Path, storage: AssetStorage) -> None:
        self._db = _Database(db_path, _HISTORY_SCHEMA)
        self._storage = storage

    @classmethod
    def from_settings(cls, settings: Settings, storage: AssetStorage) -> "SqliteGenerationRepository":
        return cls(settings.database_path, storage)

    def save(self, design: Design) -> None:
        """Insert or update a design; persists new image bytes through storage first."""
        now = _now()
        with self._db.connect() as conn:
            stored = {
                row["id"]: row["image_path"]
                for row in conn.execute(
                    "SELECT id, image_path FROM variants WHERE design_id = ?", (design.id,)
                )
            }
            rows = [
                (
                    v.id,
                    design.id,
                    position,
                    v.provider,
                    v.model_id,
                    self._image_ref(design, v, stored),
                    v.media_type,
                    v.cost_usd,
                    v.latency_s,
                    int(v.favorite),
                    now,
                )
                for position, v in enumerate(design.variants)
            ]
            conn.execute(
                """INSERT INTO designs (id, prompt, profile_id, template_id, created_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET prompt = excluded.prompt,
                       profile_id = excluded.profile_id, template_id = excluded.template_id""",
                (
                    design.id,
                    design.prompt,
                    design.profile_id,
                    design.template_id,
                    _iso_utc(design.created_at),
                ),
            )
            conn.execute("DELETE FROM variants WHERE design_id = ?", (design.id,))
            conn.executemany("INSERT INTO variants VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def get(self, design_id: str) -> Design | None:
        with self._db.connect() as conn:
            row = conn.execute("SELECT * FROM designs WHERE id = ?", (design_id,)).fetchone()
            return self._to_design(conn, row) if row else None

    def list_recent(self, limit: int = 50) -> list[Design]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT * FROM designs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._to_design(conn, row) for row in rows]

    def set_favorite(self, variant_id: str, favorite: bool) -> None:
        with self._db.connect() as conn:
            conn.execute(
                "UPDATE variants SET favorite = ?, updated_at = ? WHERE id = ?",
                (int(favorite), _now(), variant_id),
            )

    def _image_ref(self, design: Design, variant: Variant, stored: dict[str, str]) -> str:
        if variant.image_path is not None:
            return str(variant.image_path)
        if variant.id in stored:
            return stored[variant.id]
        assert variant.image_bytes is not None  # guaranteed by Variant's validator
        return self._storage.save(
            variant.image_bytes, name=f"{design.id}-{variant.model_id}", media_type=variant.media_type
        )

    @staticmethod
    def _to_design(conn: sqlite3.Connection, row: sqlite3.Row) -> Design:
        variants = [
            Variant(
                id=v["id"],
                provider=v["provider"],
                model_id=v["model_id"],
                image_path=Path(v["image_path"]),
                media_type=v["media_type"],
                cost_usd=v["cost_usd"],
                latency_s=v["latency_s"],
                favorite=bool(v["favorite"]),
            )
            for v in conn.execute(
                "SELECT * FROM variants WHERE design_id = ? ORDER BY position", (row["id"],)
            )
        ]
        return Design(
            id=row["id"],
            prompt=row["prompt"],
            profile_id=row["profile_id"],
            template_id=row["template_id"],
            variants=variants,
            created_at=datetime.fromisoformat(row["created_at"]),
        )


class SqliteCostLedger:
    """Daily spend per local calendar day, capped by `daily_budget_usd`."""

    def __init__(
        self, db_path: Path, *, daily_budget_usd: float, today: Callable[[], date] = date.today
    ) -> None:
        self._db = _Database(db_path, _LEDGER_SCHEMA)
        self._budget = daily_budget_usd
        self._today = today

    @classmethod
    def from_settings(cls, settings: Settings) -> "SqliteCostLedger":
        return cls(settings.database_path, daily_budget_usd=settings.daily_budget_usd)

    @property
    def daily_budget_usd(self) -> float:
        return self._budget

    def record(self, *, provider: str, model_id: str, cost_usd: float) -> None:
        if cost_usd < 0:
            raise ValueError("cost_usd must be >= 0")
        with self._db.connect() as conn:
            conn.execute(
                "INSERT INTO cost_entries (day, recorded_at, provider, model_id, cost_usd)"
                " VALUES (?, ?, ?, ?, ?)",
                (self._today().isoformat(), _now(), provider, model_id, cost_usd),
            )

    def spent_on(self, day: date) -> float:
        with self._db.connect() as conn:
            (total,) = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM cost_entries WHERE day = ?", (day.isoformat(),)
            ).fetchone()
        return float(total)

    def remaining_today(self) -> float:
        return self._budget - self.spent_on(self._today())

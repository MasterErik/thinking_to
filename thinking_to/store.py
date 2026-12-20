"""SQLite history and optional live-log persistence for ``thinking-to``.

Uses ``plugins.plugin_storage`` (``plugin_db`` / ``plugin_data_dir``) and
``hermes_constants.hermes_home_key`` from the Hermes Public Plugin API, while
allowing injectable connections/directories for isolated unit tests.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

PLUGIN_NAME = "thinking-to"
DEFAULT_KEEP_HISTORY_COUNT = 50
LIVE_LOG_FILENAME = "live.log"
LIVE_LOG_BACKUP_FILENAME = "live.log.1"
DEFAULT_LIVE_LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MiB
_ROTATION_WARN_INTERVAL_S = 60.0

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS thoughts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    hermes_home_key TEXT NOT NULL,
    target_language TEXT NOT NULL,
    model TEXT NOT NULL,
    original_len INTEGER NOT NULL,
    translated_text TEXT NOT NULL,
    fallback INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_thoughts_created_at
    ON thoughts (created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_thoughts_session_created
    ON thoughts (session_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_thoughts_session_id
    ON thoughts (session_id, id DESC);
"""


@dataclass(frozen=True, slots=True)
class ThoughtRecord:
    """One stored translated reasoning entry."""

    id: int
    session_id: str
    stream_id: str
    hermes_home_key: str
    target_language: str
    model: str
    original_len: int
    translated_text: str
    fallback: bool
    latency_ms: float
    created_at: float
    skipped: bool = False


def _default_home_key() -> str:
    try:
        from hermes_constants import hermes_home_key

        key = hermes_home_key()
        return str(key) if key else "default"
    except Exception:
        return "default"


def _default_plugin_db() -> sqlite3.Connection:
    from plugins.plugin_storage import plugin_db

    return plugin_db(PLUGIN_NAME)


def _default_plugin_data_dir() -> Path:
    from plugins.plugin_storage import plugin_data_dir

    return plugin_data_dir(PLUGIN_NAME)


def _configure_owned_connection(conn: sqlite3.Connection) -> None:
    """Apply best-effort SQLite concurrency PRAGMAs on store-owned connections."""
    for pragma in (
        "PRAGMA busy_timeout = 5000",
        "PRAGMA journal_mode = WAL",
    ):
        try:
            conn.execute(pragma)
        except sqlite3.Error:
            pass


def _ensure_schema_and_migrations(conn: sqlite3.Connection) -> None:
    """Create schema if missing and safely migrate legacy tables."""
    conn.executescript(_SCHEMA_SQL)
    cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(thoughts)").fetchall()
    }
    if "skipped" not in cols:
        conn.execute(
            "ALTER TABLE thoughts ADD COLUMN skipped INTEGER NOT NULL DEFAULT 0"
        )
    conn.commit()


class ThoughtStore:
    """Thread-safe SQLite thought history and rotating ``live.log`` writer."""

    def __init__(
        self,
        *,
        keep_history_count: int = DEFAULT_KEEP_HISTORY_COUNT,
        write_live_log: bool = False,
        live_log_max_bytes: int = DEFAULT_LIVE_LOG_MAX_BYTES,
        db_conn: Optional[sqlite3.Connection] = None,
        data_dir: Optional[Path | str] = None,
        db_factory: Optional[Callable[[], sqlite3.Connection]] = None,
        data_dir_provider: Optional[Callable[[], Path]] = None,
        home_key_provider: Optional[Callable[[], str]] = None,
    ) -> None:
        self.keep_history_count = max(0, int(keep_history_count))
        self.write_live_log = bool(write_live_log)
        self.live_log_max_bytes = max(0, int(live_log_max_bytes))

        self._external_conn = db_conn
        self._data_dir = Path(data_dir) if data_dir is not None else None
        self._db_factory = db_factory
        self._data_dir_provider = data_dir_provider
        self._home_key_provider = home_key_provider or _default_home_key

        self._lock = threading.RLock()
        self._conns: dict[str, sqlite3.Connection] = {}
        # Only connections created directly by ThoughtStore (or via db_factory) may be closed.
        # External db_conn and Hermes plugin_db() connections are never closed here.
        self._closeable_conn_ids: set[int] = set()
        self._initialized_conn_ids: set[int] = set()
        self._last_rotation_warn_ts: float = 0.0
        self._last_rotation_warn_key: Optional[tuple[str, str]] = None

    def _resolve_home_key(self, explicit: Optional[str] = None) -> str:
        if explicit is not None:
            return str(explicit)
        return self._home_key_provider()

    def _get_connection(self, home_key: str) -> sqlite3.Connection:
        if self._external_conn is not None:
            conn = self._external_conn
        elif home_key in self._conns:
            conn = self._conns[home_key]
        else:
            closeable = False
            if self._db_factory is not None:
                conn = self._db_factory()
                closeable = True
            elif self._data_dir is not None:
                self._data_dir.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    str(self._data_dir / "data.db"),
                    check_same_thread=False,
                )
                _configure_owned_connection(conn)
                closeable = True
            else:
                conn = _default_plugin_db()
                closeable = False
            self._conns[home_key] = conn
            if closeable:
                self._closeable_conn_ids.add(id(conn))

        conn_id = id(conn)
        if conn_id not in self._initialized_conn_ids:
            _ensure_schema_and_migrations(conn)
            self._initialized_conn_ids.add(conn_id)
        return conn

    def _resolve_data_dir(self) -> Path:
        if self._data_dir is not None:
            path = self._data_dir
        elif self._data_dir_provider is not None:
            path = Path(self._data_dir_provider())
        else:
            path = _default_plugin_data_dir()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record_thought(
        self,
        translated_text: str,
        *,
        session_id: str = "",
        stream_id: str = "",
        hermes_home_key: Optional[str] = None,
        target_language: str = "ru",
        model: str = "",
        original_len: Optional[int] = None,
        fallback: bool = False,
        skipped: bool = False,
        latency_ms: float = 0.0,
        created_at: Optional[float] = None,
        keep_history_count: Optional[int] = None,
    ) -> ThoughtRecord:
        """Persist a translated thought entry and prune rows beyond ``keep_history_count``."""
        resolved_home_key = self._resolve_home_key(hermes_home_key)
        ts = float(time.time() if created_at is None else created_at)
        orig_len = len(translated_text) if original_len is None else int(original_len)
        fallback_int = 1 if fallback else 0
        skipped_int = 1 if skipped else 0
        latency = float(latency_ms)

        with self._lock:
            keep_n = (
                self.keep_history_count
                if keep_history_count is None
                else max(0, int(keep_history_count))
            )
            if keep_n == 0:
                row_id = 0
            else:
                conn = self._get_connection(resolved_home_key)
                cur = conn.execute(
                    """
                    INSERT INTO thoughts (
                        session_id, stream_id, hermes_home_key, target_language,
                        model, original_len, translated_text, fallback, skipped,
                        latency_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        stream_id,
                        resolved_home_key,
                        target_language,
                        model,
                        orig_len,
                        translated_text,
                        fallback_int,
                        skipped_int,
                        latency,
                        ts,
                    ),
                )
                row_id = int(cur.lastrowid or 0)
                conn.execute(
                    """
                    DELETE FROM thoughts
                    WHERE id NOT IN (
                        SELECT id FROM thoughts ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (keep_n,),
                )
                conn.commit()

        return ThoughtRecord(
            id=row_id,
            session_id=session_id,
            stream_id=stream_id,
            hermes_home_key=resolved_home_key,
            target_language=target_language,
            model=model,
            original_len=orig_len,
            translated_text=translated_text,
            fallback=bool(fallback),
            latency_ms=latency,
            created_at=ts,
            skipped=bool(skipped),
        )

    def get_last(
        self,
        limit: int = 5,
        session_id: Optional[str] = None,
        *,
        hermes_home_key: Optional[str] = None,
    ) -> list[ThoughtRecord]:
        """Return up to ``limit`` most recent stored thoughts (newest first)."""
        lim = int(limit)
        if lim <= 0:
            return []

        resolved_home_key = self._resolve_home_key(hermes_home_key)
        clauses: list[str] = []
        params: list[object] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if hermes_home_key is not None:
            clauses.append("hermes_home_key = ?")
            params.append(str(hermes_home_key))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(lim)

        with self._lock:
            conn = self._get_connection(resolved_home_key)
            rows = conn.execute(
                f"""
                SELECT id, session_id, stream_id, hermes_home_key, target_language,
                       model, original_len, translated_text, fallback, skipped,
                       latency_ms, created_at
                FROM thoughts
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

        return [
            ThoughtRecord(
                id=int(row[0]),
                session_id=str(row[1]),
                stream_id=str(row[2]),
                hermes_home_key=str(row[3]),
                target_language=str(row[4]),
                model=str(row[5]),
                original_len=int(row[6]),
                translated_text=str(row[7]),
                fallback=bool(row[8]),
                skipped=bool(row[9]),
                latency_ms=float(row[10]),
                created_at=float(row[11]),
            )
            for row in rows
        ]

    def append_live_log(
        self,
        text: str,
        *,
        session_id: str = "",
        stream_id: str = "",
        hermes_home_key: Optional[str] = None,
        write_live_log: Optional[bool] = None,
        target_language: str = "",
        fallback: bool = False,
        skipped: bool = False,
        live_log_max_bytes: Optional[int] = None,
    ) -> Optional[Path]:
        """Append translated reasoning text to ``live.log`` (with optional rotation)."""
        with self._lock:
            enabled = (
                self.write_live_log if write_live_log is None else bool(write_live_log)
            )
            if not enabled or not text:
                return None

            max_bytes = (
                self.live_log_max_bytes
                if live_log_max_bytes is None
                else max(0, int(live_log_max_bytes))
            )
            resolved_home_key = self._resolve_home_key(hermes_home_key)
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            meta_parts = [ts]
            if hermes_home_key is not None or (
                resolved_home_key and resolved_home_key != "default"
            ):
                meta_parts.append(f"home={resolved_home_key}")
            if session_id:
                meta_parts.append(f"session={session_id}")
            if stream_id:
                meta_parts.append(f"stream={stream_id}")
            if target_language:
                meta_parts.append(f"lang={target_language}")
            if fallback:
                meta_parts.append("fallback=true")
            if skipped:
                meta_parts.append("skipped=true")
            header = " ".join(meta_parts)

            body = text if text.endswith("\n") else f"{text}\n"
            entry = f"[{header}] {body}"
            entry_bytes = len(entry.encode("utf-8"))

            log_path = self._resolve_data_dir() / LIVE_LOG_FILENAME
            if max_bytes > 0 and log_path.exists():
                try:
                    current_size = log_path.stat().st_size
                except OSError:
                    current_size = 0
                if current_size > 0 and current_size + entry_bytes > max_bytes:
                    backup_path = log_path.with_name(LIVE_LOG_BACKUP_FILENAME)
                    try:
                        os.replace(log_path, backup_path)
                    except OSError as exc:
                        now_mono = time.monotonic()
                        warn_key = (str(log_path), type(exc).__name__)
                        if (
                            self._last_rotation_warn_key != warn_key
                            or (now_mono - self._last_rotation_warn_ts)
                            >= _ROTATION_WARN_INTERVAL_S
                        ):
                            logger.warning(
                                "Failed to rotate %s to %s (%s); appending without rotation",
                                log_path,
                                backup_path,
                                exc,
                            )
                            self._last_rotation_warn_key = warn_key
                            self._last_rotation_warn_ts = now_mono
                    else:
                        self._last_rotation_warn_key = None
                        self._last_rotation_warn_ts = 0.0

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(entry)
                fh.flush()
            return log_path

    def close(self) -> None:
        """Close SQLite connections created directly by this store instance.

        External connections passed via ``db_conn`` and shared connections
        returned by ``plugins.plugin_storage.plugin_db`` are never closed.
        """
        with self._lock:
            for conn in self._conns.values():
                conn_id = id(conn)
                if conn_id in self._closeable_conn_ids:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._closeable_conn_ids.discard(conn_id)
                self._initialized_conn_ids.discard(conn_id)
            self._conns.clear()


__all__ = [
    "DEFAULT_KEEP_HISTORY_COUNT",
    "DEFAULT_LIVE_LOG_MAX_BYTES",
    "LIVE_LOG_BACKUP_FILENAME",
    "LIVE_LOG_FILENAME",
    "PLUGIN_NAME",
    "ThoughtRecord",
    "ThoughtStore",
]

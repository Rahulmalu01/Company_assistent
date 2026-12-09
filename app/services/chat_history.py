import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)


def save_chat(
    question: str,
    answer: str,
    route: str,
    sources: list[dict],
    user_id: str | None = None,
    anonymous_id: str | None = None,
    detected_language: str = "EN",
) -> None:
    database_path = Path(get_settings().chat_history_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Saving chat history to %s", database_path)
    with sqlite3.connect(database_path, timeout=10) as connection:
        _ensure_schema(connection)
        connection.execute(
            """
            INSERT INTO chats (
                created_at, question, answer, route, sources,
                user_id, anonymous_id, detected_language
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                question,
                answer,
                route,
                json.dumps(sources),
                user_id,
                anonymous_id,
                detected_language,
            ),
        )
    logger.info("Chat history saved")


def get_chats(
    query: str | None = None,
    user_id: str | None = None,
    route: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict]:
    database_path = Path(get_settings().chat_history_path)
    if not database_path.exists():
        logger.info("Chat history database does not exist yet")
        return []

    conditions = []
    parameters: list[str] = []
    if query:
        conditions.append(
            "(instr(lower(question), lower(?)) > 0 "
            "OR instr(lower(answer), lower(?)) > 0)"
        )
        parameters.extend((query, query))
    if user_id:
        conditions.append(
            "(lower(user_id) = lower(?) OR lower(anonymous_id) = lower(?))"
        )
        parameters.extend((user_id, user_id))
    if route:
        conditions.append("route = ?")
        parameters.append(route)
    if date_from:
        conditions.append("date(created_at) >= ?")
        parameters.append(date_from)
    if date_to:
        conditions.append("date(created_at) <= ?")
        parameters.append(date_to)

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    with sqlite3.connect(database_path, timeout=10) as connection:
        _ensure_schema(connection)
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            f"""
            SELECT
                id, created_at, question, answer, route, sources,
                user_id, anonymous_id, detected_language
            FROM chats
            {where_clause}
            ORDER BY id DESC
            """,
            parameters,
        ).fetchall()
    logger.info("Loaded %d chat-history record(s)", len(rows))
    return [
        {
            **dict(row),
            "sources": json.loads(row["sources"]),
        }
        for row in rows
    ]


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            route TEXT NOT NULL,
            sources TEXT NOT NULL,
            user_id TEXT,
            anonymous_id TEXT,
            detected_language TEXT NOT NULL DEFAULT 'EN'
        )
        """
    )
    existing_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(chats)")
    }
    for column in ("user_id", "anonymous_id"):
        if column not in existing_columns:
            connection.execute(f"ALTER TABLE chats ADD COLUMN {column} TEXT")
    if "detected_language" not in existing_columns:
        connection.execute(
            "ALTER TABLE chats ADD COLUMN detected_language TEXT NOT NULL DEFAULT 'EN'"
        )

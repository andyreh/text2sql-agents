"""Read-only query execution with a row cap and a timeout."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


class QueryError(RuntimeError):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_ms: float

    def to_markdown(self, max_rows: int = 20) -> str:
        if not self.columns:
            return "(no columns)"
        if not self.rows:
            return "(query returned no rows)"
        head = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in self.rows[:max_rows]]
        more = [f"... {len(self.rows) - max_rows} more rows"] if len(self.rows) > max_rows else []
        return "\n".join([head, sep, *body, *more])


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return str(value)


def run_query(db_path: str | Path, sql: str, max_rows: int = 200, timeout_s: float = 5.0) -> QueryResult:
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    start = time.monotonic()
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(max_rows + 1)
        columns = [d[0] for d in (cursor.description or [])]
    except sqlite3.Error as e:
        if "interrupted" in str(e).lower():
            raise QueryError(f"Query exceeded the {timeout_s:.0f}s timeout.") from e
        raise QueryError(str(e)) from e
    finally:
        conn.close()
    return QueryResult(columns, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows,
                       round((time.monotonic() - start) * 1000, 1))

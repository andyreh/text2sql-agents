"""Turns the database schema plus the semantic layer into context for the agents."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

import yaml


def load_semantic_layer(path: str | Path | None = None) -> dict:
    if path is None:
        text = resources.files("t2s").joinpath("semantic_layer.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    return yaml.safe_load(text)


def introspect(db_path: str | Path) -> dict[str, list[tuple[str, str]]]:
    """Return {table: [(column, type), ...]} straight from the database."""
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {t: [(r[1], r[2]) for r in conn.execute(f"PRAGMA table_info('{t}')")] for t in tables}
    finally:
        conn.close()


def allowed_columns(db_path: str | Path, semantic_layer: dict | None = None) -> dict[str, set[str]]:
    """Allow-list for the validator: only tables that are both in the DB and documented."""
    physical = introspect(db_path)
    documented = set((semantic_layer or {}).get("tables", physical).keys())
    return {t: {c.lower() for c, _ in cols} for t, cols in physical.items() if t in documented}


def render_schema_context(db_path: str | Path, semantic_layer: dict | None = None) -> str:
    """Compact, LLM-friendly description of tables, columns and business definitions."""
    layer = semantic_layer or load_semantic_layer()
    physical = introspect(db_path)
    lines = [f"Domain: {layer.get('domain', '').strip()}", "", "Tables:"]
    for table, meta in layer.get("tables", {}).items():
        if table not in physical:
            continue
        lines.append(f"- {table}: {meta.get('description', '')}")
        types = dict(physical[table])
        for col, desc in meta.get("columns", {}).items():
            lines.append(f"    {col} ({types.get(col, '?')}): {desc}")
    lines += ["", "Business definitions:"]
    for name, definition in layer.get("metrics", {}).items():
        lines.append(f"- {name}: {' '.join(str(definition).split())}")
    if layer.get("not_in_data"):
        lines += ["", "Not available in this data: " + "; ".join(layer["not_in_data"])]
    return "\n".join(lines)

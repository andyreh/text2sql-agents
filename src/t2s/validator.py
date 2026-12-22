"""Deterministic SQL guardrails.

The validator never trusts the LLM: it parses the generated SQL, enforces a
read-only single SELECT against an allow-list of tables and columns, caps the
result size and dry-runs the query plan. Its error messages are written so they
can be fed straight back to the SQL generator for a retry.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

FORBIDDEN_NODE_NAMES = [
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Merge", "Command",
    "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback", "Into",
]
FORBIDDEN_NODES = tuple(getattr(exp, n) for n in FORBIDDEN_NODE_NAMES if hasattr(exp, n))
SET_OPERATION = getattr(exp, "SetOperation", exp.Union)

_FENCE = re.compile(r"^\s*```(?:sql)?\s*|\s*```\s*$", re.IGNORECASE)


@dataclass
class ValidationResult:
    ok: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def feedback(self) -> str:
        return "\n".join(f"- {e}" for e in self.errors)


def clean_sql(sql: str) -> str:
    """Strip markdown fences and trailing semicolons that LLMs like to add."""
    sql = _FENCE.sub("", sql or "").strip()
    return sql.rstrip(";").strip()


class SQLValidator:
    def __init__(self, allowed: dict[str, set[str]], db_path: str | Path | None = None,
                 max_rows: int = 200):
        self.allowed = {t.lower(): {c.lower() for c in cols} for t, cols in allowed.items()}
        self.db_path = Path(db_path) if db_path else None
        self.max_rows = max_rows

    def validate(self, sql: str) -> ValidationResult:
        sql = clean_sql(sql)
        if not sql:
            return ValidationResult(False, sql, ["Empty query."])
        try:
            statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
        except ParseError as e:
            return ValidationResult(False, sql, [f"SQL could not be parsed: {str(e).splitlines()[0]}"])
        if len(statements) != 1:
            return ValidationResult(False, sql, ["Exactly one statement is allowed."])
        root = statements[0]

        errors: list[str] = []
        if not isinstance(root, (exp.Select, SET_OPERATION)):
            errors.append("Only read-only SELECT queries are allowed.")
        for node in root.find_all(*FORBIDDEN_NODES) if FORBIDDEN_NODES else []:
            errors.append(f"Forbidden operation: {type(node).__name__.upper()}.")
            break
        if errors:
            return ValidationResult(False, sql, errors)

        errors += self._check_tables_and_columns(root)
        if errors:
            return ValidationResult(False, sql, errors)

        warnings: list[str] = []
        root = self._enforce_limit(root, warnings)
        normalized = root.sql(dialect="sqlite", pretty=True)

        if self.db_path is not None:
            dry_run_error = self._dry_run(normalized)
            if dry_run_error:
                return ValidationResult(False, normalized, [f"Query plan check failed: {dry_run_error}"])
        return ValidationResult(True, normalized, [], warnings)

    # -- checks -----------------------------------------------------------------

    def _check_tables_and_columns(self, root: exp.Expression) -> list[str]:
        errors: list[str] = []
        cte_names = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE)}
        derived_aliases = {sq.alias.lower() for sq in root.find_all(exp.Subquery) if sq.alias}

        alias_to_table: dict[str, str] = {}
        referenced: set[str] = set()
        for table in root.find_all(exp.Table):
            name = table.name.lower()
            if not name or name in cte_names:
                continue
            if name not in self.allowed:
                errors.append(f"Unknown or not allowed table: {table.name}. "
                              f"Allowed tables: {', '.join(sorted(self.allowed))}.")
                continue
            referenced.add(name)
            alias_to_table[name] = name
            if table.alias:
                alias_to_table[table.alias.lower()] = name

        known_columns = set().union(*(self.allowed[t] for t in referenced)) if referenced else set()
        output_aliases = {a.alias.lower() for a in root.find_all(exp.Alias) if a.alias}
        cte_columns = {c.name.lower() for cte in root.find_all(exp.CTE)
                       for c in (cte.args.get("alias").columns if cte.args.get("alias") else [])}

        for col in root.find_all(exp.Column):
            if isinstance(col.this, exp.Star):
                continue
            name = col.name.lower()
            qualifier = col.table.lower() if col.table else ""
            if qualifier:
                if qualifier in cte_names or qualifier in derived_aliases:
                    continue
                table = alias_to_table.get(qualifier)
                if table is None:
                    errors.append(f"Unknown table alias '{col.table}' in {col.sql()}.")
                elif name not in self.allowed[table]:
                    errors.append(f"Column '{col.name}' does not exist in table '{table}'. "
                                  f"Columns: {', '.join(sorted(self.allowed[table]))}.")
            elif name not in known_columns and name not in output_aliases and name not in cte_columns \
                    and not cte_names and not derived_aliases:
                errors.append(f"Unknown column '{col.name}'.")
        return sorted(set(errors), key=errors.index)

    def _enforce_limit(self, root: exp.Expression, warnings: list[str]) -> exp.Expression:
        limit = root.args.get("limit")
        if limit is None:
            warnings.append(f"No LIMIT given; added LIMIT {self.max_rows}.")
            return root.limit(self.max_rows)
        try:
            value = int(limit.expression.name)
        except (AttributeError, TypeError, ValueError):
            return root
        if value > self.max_rows:
            warnings.append(f"LIMIT {value} reduced to {self.max_rows}.")
            return root.limit(self.max_rows)
        return root

    def _dry_run(self, sql: str) -> str | None:
        conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
            return None
        except sqlite3.Error as e:
            return str(e)
        finally:
            conn.close()

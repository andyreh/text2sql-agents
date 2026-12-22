"""Evaluation: execution accuracy for answerable questions, routing accuracy for the rest."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dspy

from .executor import run_query

GOLDEN_PATH = Path("evals") / "golden.jsonl"
_MONTH = re.compile(r"^(\d{4}-\d{2})-01$")


def load_golden(path: str | Path = GOLDEN_PATH, split: str | None = None) -> list[dspy.Example]:
    examples = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if split and item.get("split") != split:
            continue
        examples.append(dspy.Example(**item).with_inputs("question"))
    return examples


# -- result comparison ----------------------------------------------------------

def _norm(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    m = _MONTH.match(text)
    return m.group(1) if m else text


def _values_equal(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        close = lambda x, y: math.isclose(x, y, rel_tol=1e-2, abs_tol=1e-2)  # noqa: E731
        return close(a, b) or close(a * 100, b) or close(a, b * 100)  # tolerate share vs. percent
    return a == b


def _sort_key(v):
    return (0, v) if isinstance(v, float) else (1, "" if v is None else str(v))


def _column_equal(gold_col: list, pred_col: list) -> bool:
    g = sorted(gold_col, key=_sort_key)
    p = sorted(pred_col, key=_sort_key)
    return len(g) == len(p) and all(_values_equal(x, y) for x, y in zip(g, p))


def results_match(gold_rows: list[tuple], pred_rows: list[tuple]) -> bool:
    """Relaxed execution match.

    Same number of rows, and every gold column appears (as a multiset of values) among the
    predicted columns. Extra predicted columns are allowed, row order is ignored, floats are
    compared with 1% tolerance and shares may be given as fractions or percentages.
    """
    if len(gold_rows) != len(pred_rows):
        return False
    if not gold_rows:
        return True
    gold_cols = [[_norm(r[i]) for r in gold_rows] for i in range(len(gold_rows[0]))]
    pred_cols = [[_norm(r[i]) for r in pred_rows] for i in range(len(pred_rows[0]))]
    used: set[int] = set()
    for gcol in gold_cols:
        match = next((j for j, pcol in enumerate(pred_cols) if j not in used and _column_equal(gcol, pcol)), None)
        if match is None:
            return False
        used.add(match)
    return True


def make_metric(db_path: str | Path):
    """Return a DSPy-compatible metric(example, prediction, trace=None) -> bool."""

    def metric(example, prediction, trace=None) -> bool:
        expected = example.get("expected_status", "clear")
        if expected != "clear":
            return prediction.status == expected
        if prediction.status != "answered":
            return False
        gold = run_query(db_path, example.gold_sql, max_rows=1000)
        return results_match(gold.rows, list(prediction.rows))

    return metric


# -- runner ---------------------------------------------------------------------

def run_eval(program, examples: list[dspy.Example], db_path: str | Path, threads: int = 4) -> dict:
    metric = make_metric(db_path)

    def one(ex):
        try:
            pred = program(question=ex.question)
            ok = metric(ex, pred)
            attempts = sum(1 for s in pred.trace if s["agent"] == "sql_generator")
            return {"id": ex.id, "question": ex.question, "expected": ex.get("expected_status", "clear"),
                    "status": pred.status, "correct": bool(ok), "sql": pred.sql, "sql_attempts": attempts,
                    "answer": pred.answer}
        except Exception as e:  # keep the run going; failures count as wrong
            return {"id": ex.id, "question": ex.question, "expected": ex.get("expected_status", "clear"),
                    "status": "error", "correct": False, "error": repr(e)}

    with ThreadPoolExecutor(max_workers=threads) as pool:
        rows = list(pool.map(one, examples))

    answerable = [r for r in rows if r["expected"] == "clear"]
    routed = [r for r in rows if r["expected"] != "clear"]
    summary = {
        "n": len(rows),
        "overall_accuracy": _share(rows),
        "execution_accuracy": _share(answerable),
        "routing_accuracy": _share(routed),
        "self_corrected": sum(1 for r in answerable if r.get("sql_attempts", 0) > 1 and r["correct"]),
        "status_counts": dict(Counter(r["status"] for r in rows)),
    }
    return {"summary": summary, "results": rows}


def _share(rows: list[dict]) -> float | None:
    return round(sum(r["correct"] for r in rows) / len(rows), 3) if rows else None


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = [
        "| Metric | Value |", "| --- | --- |",
        f"| Questions | {s['n']} |",
        f"| Execution accuracy (answerable) | {s['execution_accuracy']} |",
        f"| Routing accuracy (ambiguous / out of scope) | {s['routing_accuracy']} |",
        f"| Overall | {s['overall_accuracy']} |",
        f"| Correct after self-correction | {s['self_corrected']} |",
        "", "| id | expected | status | correct | attempts |", "| --- | --- | --- | --- | --- |",
    ]
    for r in report["results"]:
        lines.append(f"| {r['id']} | {r['expected']} | {r['status']} | {'yes' if r['correct'] else 'no'} "
                     f"| {r.get('sql_attempts', '-')} |")
    return "\n".join(lines)

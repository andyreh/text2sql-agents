import json
from pathlib import Path

from t2s.executor import run_query

GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "golden.jsonl"


def _items():
    return [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def test_golden_items_are_well_formed():
    items = _items()
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert item["split"] in {"train", "dev"}
        assert item["expected_status"] in {"clear", "ambiguous", "out_of_scope"}
        assert (item["gold_sql"] is not None) == (item["expected_status"] == "clear")


def test_gold_sql_passes_guardrails_and_returns_rows(db_path, validator):
    for item in _items():
        if not item["gold_sql"]:
            continue
        check = validator.validate(item["gold_sql"])
        assert check.ok, (item["id"], check.errors)
        result = run_query(db_path, item["gold_sql"], max_rows=1000)
        assert 0 < len(result.rows) < 200, item["id"]

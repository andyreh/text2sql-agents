import pytest

from t2s.executor import QueryError, run_query


def test_returns_rows_and_columns(db_path):
    r = run_query(db_path, "SELECT market_name FROM markets ORDER BY market_id", max_rows=3)
    assert r.columns == ["market_name"]
    assert len(r.rows) == 3 and r.truncated


def test_connection_is_read_only(db_path):
    with pytest.raises(QueryError):
        run_query(db_path, "DELETE FROM sales")


def test_markdown_rendering(db_path):
    r = run_query(db_path, "SELECT COUNT(*) AS n FROM markets")
    assert "| n |" in r.to_markdown()

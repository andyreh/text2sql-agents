import sqlite3

from t2s.data import build_database


def _fingerprint(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT COUNT(*), SUM(units), ROUND(SUM(revenue_eur), 2) FROM sales").fetchone()
    finally:
        conn.close()


def test_tables_are_populated(db_path):
    conn = sqlite3.connect(db_path)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ["markets", "models", "dealers", "sales", "targets"]}
    conn.close()
    assert counts["markets"] == 8 and counts["models"] == 10
    assert all(n > 0 for n in counts.values())


def test_generation_is_deterministic(db_path, tmp_path):
    other = build_database(tmp_path / "again.db", overwrite=True)
    assert _fingerprint(db_path) == _fingerprint(other)


def test_months_cover_expected_range(db_path):
    conn = sqlite3.connect(db_path)
    lo, hi = conn.execute("SELECT MIN(sale_month), MAX(sale_month) FROM sales").fetchone()
    conn.close()
    assert (lo, hi) == ("2024-01-01", "2026-11-01")

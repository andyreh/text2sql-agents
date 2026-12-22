import pytest


def test_accepts_simple_select_and_adds_limit(validator):
    r = validator.validate("SELECT SUM(units) FROM sales")
    assert r.ok, r.errors
    assert "LIMIT 200" in r.sql
    assert any("LIMIT" in w for w in r.warnings)


def test_strips_markdown_fences_and_semicolon(validator):
    r = validator.validate("```sql\nSELECT market_name FROM markets;\n```")
    assert r.ok, r.errors


def test_accepts_joins_with_aliases(validator):
    r = validator.validate(
        "SELECT m.market_name, SUM(s.units) AS units FROM sales s "
        "JOIN dealers d ON s.dealer_id = d.dealer_id JOIN markets m ON d.market_id = m.market_id "
        "GROUP BY m.market_name ORDER BY units DESC")
    assert r.ok, r.errors


def test_accepts_cte(validator):
    r = validator.validate(
        "WITH y AS (SELECT strftime('%Y', sale_month) AS yr, units FROM sales) "
        "SELECT yr, SUM(units) FROM y GROUP BY yr")
    assert r.ok, r.errors


def test_caps_large_limit(validator):
    r = validator.validate("SELECT * FROM sales LIMIT 100000")
    assert r.ok and "LIMIT 200" in r.sql


@pytest.mark.parametrize("sql", [
    "DELETE FROM sales",
    "DROP TABLE sales",
    "UPDATE sales SET units = 0",
    "INSERT INTO markets VALUES (9, 'X', 'Y', 'Z')",
    "PRAGMA table_info(sales)",
    "ATTACH DATABASE 'other.db' AS o",
])
def test_rejects_writes_and_admin_statements(validator, sql):
    assert not validator.validate(sql).ok


def test_rejects_multiple_statements(validator):
    r = validator.validate("SELECT 1 FROM markets; DROP TABLE sales")
    assert not r.ok


def test_rejects_unknown_table(validator):
    r = validator.validate("SELECT * FROM customers")
    assert not r.ok and "customers" in r.errors[0]


def test_rejects_unknown_qualified_column(validator):
    r = validator.validate("SELECT s.profit FROM sales s")
    assert not r.ok and "profit" in r.errors[0]


def test_rejects_unknown_unqualified_column(validator):
    r = validator.validate("SELECT margin FROM sales")
    assert not r.ok


def test_reports_parse_errors(validator):
    r = validator.validate("SELEC units FRM sales")
    assert not r.ok


def test_dry_run_catches_semantic_errors(validator):
    r = validator.validate("SELECT market_name FROM markets GROUP BY")
    assert not r.ok

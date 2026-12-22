from t2s.evaluate import results_match


def test_ignores_row_order():
    assert results_match([("a", 1), ("b", 2)], [("b", 2), ("a", 1)])


def test_allows_extra_predicted_columns():
    assert results_match([("Canada",)], [("Canada", 2346)])


def test_float_tolerance_and_percent():
    assert results_match([(0.2380,)], [(23.8,)])
    assert results_match([(96663.785,)], [(96663.79,)])


def test_month_formats_are_equivalent():
    assert results_match([("2025-12",)], [("2025-12-01",)])


def test_detects_wrong_values_and_row_counts():
    assert not results_match([("Canada",)], [("Mexico",)])
    assert not results_match([("a",), ("b",)], [("a",)])

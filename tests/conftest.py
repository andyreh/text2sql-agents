import pytest

from t2s.data import build_database
from t2s.schema import allowed_columns, load_semantic_layer
from t2s.validator import SQLValidator


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("data") / "velora.db", overwrite=True)


@pytest.fixture(scope="session")
def validator(db_path):
    return SQLValidator(allowed_columns(db_path, load_semantic_layer()), db_path, max_rows=200)

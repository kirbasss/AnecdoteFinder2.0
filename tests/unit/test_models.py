from __future__ import annotations

import pytest

pytest.importorskip("sqlalchemy")

from db import models  # noqa: F401
from db.base import Base


def test_bootstrap_tables_are_registered() -> None:
    expected_tables = {
        "feed_items",
        "feed_sessions",
        "interactions",
        "jokes",
        "user_settings",
        "users",
    }

    assert expected_tables.issubset(Base.metadata.tables)

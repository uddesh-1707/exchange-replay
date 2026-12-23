"""Read-only rollback must not create or modify the exchange database."""

from pathlib import Path

import pytest

from exchange_replay.domain.db import ExchangeStore
from exchange_replay.domain.models import ReadOnlyModeError


def test_read_only_rollback_requires_existing_database(tmp_path: Path) -> None:
    """SCR-45: rollback reads existing state without creating a missing database."""
    db = tmp_path / "exchange.db"
    with pytest.raises(ReadOnlyModeError):
        ExchangeStore(db, read_only=True)
    assert not db.exists()

    ExchangeStore(db)
    before = db.read_bytes()
    store = ExchangeStore(db, read_only=True)
    assert store.list_cases() == []
    assert db.read_bytes() == before

    db.unlink()
    with pytest.raises(ReadOnlyModeError):
        store.list_cases()
    assert not db.exists()

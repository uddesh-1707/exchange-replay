"""EXR-44 review: /health must reflect whether the database answers, so an orchestrator can stop routing to a broken replica."""

from pathlib import Path

from fastapi.testclient import TestClient

from exchange_replay.api import create_app


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ck.db"))


def test_health_is_ok_while_the_database_answers(tmp_path: Path) -> None:
    resp = _client(tmp_path).get("/health")

    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_health_is_503_once_the_database_is_unreadable(tmp_path: Path) -> None:
    client = _client(tmp_path)
    (tmp_path / "ex.db").unlink()
    for suffix in ("-wal", "-shm"):
        (tmp_path / f"ex.db{suffix}").unlink(missing_ok=True)
    (tmp_path / "ex.db").mkdir()

    resp = client.get("/health")

    assert resp.status_code == 503
    assert resp.json()["status"] == "unavailable"

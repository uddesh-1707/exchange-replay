"""A throwaway Postgres in a Docker container for tests, pinned to the image digest compose.yaml owns."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

COMPOSE = Path(__file__).resolve().parent.parent / "compose.yaml"
SUPERUSER = "postgres"
PASSWORD = "test-only-password"


def pinned_image() -> str:
    match = re.search(r"image:\s*(postgres:\S+@sha256:[0-9a-f]{64})", COMPOSE.read_text(encoding="utf-8"))
    assert match, "compose.yaml has no digest-pinned postgres image"
    return match.group(1)


def docker_unavailable_reason() -> str | None:
    """Why no container can run, or None when Docker answers."""
    if shutil.which("docker") is None:
        return "Docker is not installed, so the Postgres container cannot start"
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, timeout=30)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return f"Docker did not answer ({exc.__class__.__name__}), so the Postgres container cannot start"
    if probe.returncode != 0:
        return "the Docker daemon is not running, so the Postgres container cannot start"
    return None


class PgServer:
    """One container per test session; each test gets its own database on it."""

    def __init__(self) -> None:
        # Fsync off: the container is thrown away, and durability is not what these tests observe.
        out = subprocess.run(
            ["docker", "run", "-d", "--rm", "-p", "127.0.0.1::5432", "-e", f"POSTGRES_PASSWORD={PASSWORD}",
             pinned_image(), "-c", "fsync=off", "-c", "max_connections=300"],
            capture_output=True, text=True, check=True)
        self.container = out.stdout.strip()
        try:
            self.port = self._published_port()
            self._wait_ready()
        except BaseException:
            self.stop()
            raise

    def _published_port(self) -> int:
        # Docker publishes the port a moment after the container starts, so the first lookup can be empty.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            lines = subprocess.run(["docker", "port", self.container, "5432/tcp"], capture_output=True, text=True).stdout.split()
            if lines:
                return int(lines[0].rsplit(":", 1)[1])
            time.sleep(0.2)
        raise RuntimeError("Docker never published the Postgres port")

    def url(self, database: str) -> str:
        return f"postgresql://{SUPERUSER}:{PASSWORD}@127.0.0.1:{self.port}/{database}"

    def _wait_ready(self) -> None:
        import psycopg

        deadline = time.monotonic() + 60
        while True:
            try:
                psycopg.connect(self.url("postgres"), connect_timeout=2).close()
                return
            except psycopg.OperationalError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)

    def new_database(self) -> str:
        import psycopg

        name = f"t_{uuid.uuid4().hex[:12]}"
        with psycopg.connect(self.url("postgres"), autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{name}"')
        return self.url(name)

    def stop(self) -> None:
        subprocess.run(["docker", "stop", "-t", "2", self.container], capture_output=True)

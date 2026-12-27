"""Read-only MCP server, its in-process client, and the scoped streamable-HTTP server and client.

Two paths reach the same five read tools. The in-process client calls the server object directly and is what
tests and the public demo use. The HTTP path runs ``python -m exchange_replay.mcp_server`` as its own process on
a read-only database connection; every request carries a short-lived token scoped to one customer and case.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qsl, unquote, urlsplit

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from exchange_replay.domain.db import POLICY_VERSION, ExchangeStore
from exchange_replay.domain.models import ReadSourceUnavailable
from exchange_replay.domain.pg import is_database_url
from exchange_replay.mcp_auth import TokenError, TokenScope, check_secret, verify_token

# The one list of read tools and their exact arguments: the server registers them and the agent's read loop validates against it.
TOOL_ARGUMENTS: dict[str, set[str]] = {
    "find_customer": {"customer_id"},
    "get_order": {"customer_id", "order_id"},
    "get_policy_rules": set(),
    "search_catalog": {"category"},
    "get_variant_availability": {"variant_id"},
}
TOOL_NAMES = frozenset(TOOL_ARGUMENTS)
HEALTH_TIMEOUT_SECONDS = 3.0
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ToolCaller(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...


class ScopeViolation(ToolError):
    """A tool call whose token is bad or that names a customer outside the token's scope."""


class ReadOnlyCatalogAdapter:
    """Read-only data access layer backing the MCP tools (zero write or approval methods)."""

    def __init__(self, store: ExchangeStore) -> None:
        self._store = store

    def find_customer(self, customer_id: str) -> dict[str, Any]:
        conn = self._store._connect()
        try:
            row = conn.execute(
                "SELECT customer_id, name, email_masked, zip_code FROM customers WHERE customer_id = ?",
                (customer_id,),
            ).fetchone()
            return dict(row) if row else {"error": "customer_not_found"}
        finally:
            conn.close()

    def get_order(self, order_id: str, customer_id: str, case_id: str | None = None) -> dict[str, Any]:
        conn = self._store._connect()
        try:
            # A scoped token also pins the order to its case, so the customer's other orders stay unreadable.
            case_sql, case_args = (
                (" AND order_id = (SELECT order_id FROM cases WHERE case_id = ?)", (case_id,)) if case_id is not None else ("", ())
            )
            order = conn.execute(
                "SELECT order_id, customer_id, status, version, payment_method_id, payment_masked "
                "FROM orders WHERE order_id = ? AND customer_id = ?" + case_sql,
                (order_id, customer_id, *case_args),
            ).fetchone()
            if order is None:
                return {"error": "order_not_found_or_unauthorized"}
            items = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT oi.item_id, oi.variant_id, oi.title, oi.price_cents, cv.category
                    FROM order_items oi
                    JOIN catalog_variants cv ON oi.variant_id = cv.variant_id
                    WHERE oi.order_id = ?
                    """,
                    (order_id,),
                ).fetchall()
            ]
            return {**dict(order), "items": items}
        finally:
            conn.close()

    def search_catalog(self, category: str) -> list[dict[str, Any]]:
        conn = self._store._connect()
        try:
            rows = conn.execute(
                "SELECT variant_id, product_id, category, title, attributes_json, price_cents, available "
                "FROM catalog_variants WHERE category = ? ORDER BY price_cents DESC",
                (category,),
            ).fetchall()
            return [
                {
                    "variant_id": r["variant_id"],
                    "product_id": r["product_id"],
                    "category": r["category"],
                    "title": r["title"],
                    "attributes": json.loads(r["attributes_json"]),
                    "price_cents": r["price_cents"],
                    "available": bool(r["available"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def get_variant_availability(self, variant_id: str) -> dict[str, Any]:
        conn = self._store._connect()
        try:
            r = conn.execute(
                "SELECT variant_id, title, price_cents, available FROM catalog_variants WHERE variant_id = ?",
                (variant_id,),
            ).fetchone()
            if r is None:
                return {"error": "variant_not_found"}
            return {
                "variant_id": r["variant_id"],
                "title": r["title"],
                "price_cents": r["price_cents"],
                "available": bool(r["available"]),
            }
        finally:
            conn.close()

    def ready(self) -> None:
        """Raise unless the reader login can read; /health calls it so a service with a dead login never reports healthy."""
        conn = self._store._connect()
        try:
            if self._store.postgres:
                # Ends the query in the database itself: abandoning the waiting thread would leave it running there.
                # SET LOCAL ends with the transaction, so the pooled connection keeps the tools' normal limits.
                conn.execute("BEGIN")
                try:
                    conn.execute("SET LOCAL statement_timeout = 2000")
                    conn.execute("SELECT 1 FROM customers LIMIT 1").fetchall()
                finally:
                    conn.execute("ROLLBACK")
                return
            conn.execute("SELECT 1 FROM customers LIMIT 1").fetchall()
        finally:
            conn.close()

    def get_policy_rules(self) -> dict[str, Any]:
        return {
            "policy_version": POLICY_VERSION,
            "allowed_order_status": "delivered",
            "requires_customer_confirmation": True,
            "requires_supervisor_approval": True,
            "max_mutations_per_order": 1,
        }


def normalize_result(name: str, structured: Any, texts: list[str]) -> Any:
    """One tool result from either client: the structured ``result`` if present, else the JSON text blocks."""
    if isinstance(structured, dict) and "result" in structured:
        return structured["result"]
    items = [json.loads(t) for t in texts]
    if name == "search_catalog":
        return items
    return items[0] if len(items) == 1 else items


def require_private_http(url: str, private_hosts: frozenset[str] = frozenset()) -> str:
    """The URL, if a bearer token may travel to it: https anywhere, plain http only to loopback or a named private host."""
    parts = urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOOPBACK_HOSTS | private_hosts):
        return url
    raise ValueError("Plain http is allowed only to loopback or the Compose service; use https for any other host")


def _bearer(header: str) -> str | None:
    scheme, _, token = header.partition(" ")
    return token if scheme.lower() == "bearer" else None


def build_read_only_mcp_server(store: ExchangeStore, secret: str | bytes | None = None) -> MCPServer:
    """Create an MCPServer with read-only retail tools and no write/approval tools.

    With ``secret``, every tool call verifies the bearer token of its own HTTP request and refuses a customer or
    order outside the token's scope. Without it the server is the in-process one, trusted by its caller.
    """
    mcp = MCPServer("exchange-replay-readonly")
    adapter = ReadOnlyCatalogAdapter(store)

    def scope_of(ctx: Context) -> TokenScope | None:
        if secret is None:
            return None
        request = ctx.request_context.request
        header = request.headers.get("authorization", "") if request is not None else ""
        try:
            return verify_token(secret, _bearer(header))
        except TokenError as exc:
            raise ScopeViolation(exc.code) from None

    def require_customer(scope: TokenScope | None, customer_id: str) -> None:
        if scope is not None and customer_id != scope.customer_id:
            raise ScopeViolation("customer_out_of_scope")

    def read(fn: Callable[[], Any]) -> Any:
        """Any database failure becomes a short tool error: over stateless HTTP an unwrapped exception left the client waiting."""
        try:
            return fn()
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"read_failed:{type(exc).__name__}") from None

    @mcp.tool()
    def find_customer(customer_id: str, ctx: Context) -> dict[str, Any]:
        """Look up simulated customer profile by ID."""
        require_customer(scope_of(ctx), customer_id)
        return read(lambda: adapter.find_customer(customer_id))

    @mcp.tool()
    def get_order(order_id: str, customer_id: str, ctx: Context) -> dict[str, Any]:
        """Look up a delivered order owned by the authenticated customer."""
        scope = scope_of(ctx)
        require_customer(scope, customer_id)
        return read(lambda: adapter.get_order(order_id, customer_id, scope.case_id if scope else None))

    @mcp.tool()
    def search_catalog(category: str, ctx: Context) -> list[dict[str, Any]]:
        """Search replacement variants in a product category."""
        scope_of(ctx)
        return read(lambda: adapter.search_catalog(category))

    @mcp.tool()
    def get_variant_availability(variant_id: str, ctx: Context) -> dict[str, Any]:
        """Check current stock and price for a specific catalog variant."""
        scope_of(ctx)
        return read(lambda: adapter.get_variant_availability(variant_id))

    @mcp.tool()
    def get_policy_rules(ctx: Context) -> dict[str, Any]:
        """Read the current retail exchange policy rules."""
        scope_of(ctx)
        return adapter.get_policy_rules()

    return mcp


def build_http_app(store: ExchangeStore, secret: str | bytes, allowed_hosts: list[str] | None = None) -> Any:
    """ASGI app for the scoped server: stateless streamable HTTP and a 401 for a bad token before any tool runs."""
    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.requests import Request
    from starlette.responses import JSONResponse, PlainTextResponse

    check_secret(secret)  # a short secret would pass /health and then fail every request
    server = build_read_only_mcp_server(store, secret)
    probe_gate = threading.Lock()

    @server.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> PlainTextResponse:
        # The probe is a blocking database call: a worker thread keeps tool traffic on the loop moving, the timeout
        # reports a stuck database as unavailable, and one probe at a time means repeated polls cannot pile up threads
        # and connections behind a blocked query.
        if not probe_gate.acquire(blocking=False):
            return PlainTextResponse("unavailable", status_code=503)

        def probe() -> None:
            try:
                ReadOnlyCatalogAdapter(store).ready()
            finally:
                probe_gate.release()

        try:
            await asyncio.wait_for(asyncio.to_thread(probe), timeout=HEALTH_TIMEOUT_SECONDS)
        except Exception:
            return PlainTextResponse("unavailable", status_code=503)
        return PlainTextResponse("ok")

    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", *(allowed_hosts or [])]
    # Stateless: no session outlives a request, so the token is read from every call and cannot be reused after expiry.
    app = server.streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=[]),
    )

    async def guarded(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] != "/health":
            # Latin-1 maps every byte, so a header with odd bytes is a failed login and not an unhandled decode error.
            header = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
            try:
                verify_token(secret, _bearer(header))
            except TokenError as exc:
                await JSONResponse({"error": exc.code}, status_code=401)(scope, receive, send)
                return
        await app(scope, receive, send)

    return guarded


def _run_coro(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _first_leaf(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


class ScopedRemoteClient:
    """Calls the read tools over streamable HTTP with one run's token; it holds no signing secret and no database credential."""

    def __init__(self, url: str, token: str, private_hosts: frozenset[str] = frozenset({"mcp"})) -> None:
        self._url = require_private_http(url, private_hosts)
        self._token = token

    async def _call(self, name: str, arguments: dict[str, Any]) -> Any:
        import httpx2
        from mcp import Client
        from mcp.client.oauth import BearerAuth
        from mcp.client.streamable_http import streamable_http_client

        # trust_env=False: an ambient HTTP_PROXY must not carry this token. The SDK refuses plain http by default;
        # require_private_http already limited it to loopback or the Compose service.
        auth = BearerAuth(self._token, allow_insecure_http=True)
        async with httpx2.AsyncClient(timeout=httpx2.Timeout(30.0), auth=auth, trust_env=False) as http:
            async with Client(streamable_http_client(self._url, http_client=http), mode="legacy") as client:
                return await client.call_tool(name, arguments)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in TOOL_NAMES:
            raise ValueError(f"Tool {name} is not registered on the read-only MCP server")
        from mcp.client.oauth import AuthorizationRequiredError

        try:
            raw = _run_coro(self._call(name, arguments))
            if raw.is_error:
                raise ReadSourceUnavailable("".join(getattr(c, "text", "") for c in raw.content)[:200] or "tool_error")
            return normalize_result(name, raw.structured_content, [c.text for c in raw.content if hasattr(c, "text")])
        except ReadSourceUnavailable:
            raise
        except Exception as exc:
            leaf = _first_leaf(exc)
            raise ReadSourceUnavailable("unauthorized" if isinstance(leaf, AuthorizationRequiredError) else f"{type(leaf).__name__}") from None


class ReadOnlyMCPClient:
    """Typed runtime client that invokes tools through the read-only MCPServer in the same process."""

    def __init__(self, store: ExchangeStore) -> None:
        self.server = build_read_only_mcp_server(store)

    def list_tool_names(self) -> set[str]:
        return set(self.server._tool_manager._tools.keys())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.list_tool_names():
            raise ValueError(f"Tool {name} is not registered on the read-only MCP server")
        raw = _run_coro(self.server.call_tool(name, arguments))
        return normalize_result(name, getattr(raw, "structuredContent", None), [c.text for c in getattr(raw, "content", []) if hasattr(c, "text")])


READER_ROLE = "exchange_mcp_reader"


def _server_target(env: dict[str, str]) -> str:
    """The one read-only database this server opens, chosen by the backend its service declares.

    ``EXCHANGE_REPLAY_MCP_BACKEND`` is non-secret identity (``sqlite`` or ``postgres``), so this process never needs the
    app's writer URL; a reader URL on a sqlite service, or none on a postgres one, is refused.
    """
    backend = env.get("EXCHANGE_REPLAY_MCP_BACKEND", "").strip() or ("postgres" if env.get("EXCHANGE_REPLAY_MCP_DATABASE_URL") else "sqlite")
    url = env.get("EXCHANGE_REPLAY_MCP_DATABASE_URL", "").strip()
    path = env.get("EXCHANGE_REPLAY_MCP_DB_PATH", "").strip()
    if backend not in ("sqlite", "postgres"):
        raise SystemExit("EXCHANGE_REPLAY_MCP_BACKEND must be sqlite or postgres")
    if url and path:
        raise SystemExit("Set one of EXCHANGE_REPLAY_MCP_DATABASE_URL and EXCHANGE_REPLAY_MCP_DB_PATH, not both")
    # Compose can only say "postgres" when the app has a database URL and otherwise leaves the value empty, so a present
    # but empty value means the app is on SQLite.
    app_backend = (env.get("EXCHANGE_REPLAY_APP_BACKEND", "").strip() or "sqlite") if "EXCHANGE_REPLAY_APP_BACKEND" in env else ""
    if app_backend and app_backend != backend:
        raise SystemExit(f"The app is on {app_backend}: start the {app_backend} MCP profile, not {backend}")
    if backend == "postgres":
        if not is_database_url(url):
            raise SystemExit("A postgres MCP server needs EXCHANGE_REPLAY_MCP_DATABASE_URL, a postgresql:// URL for the exchange_mcp_reader login")
        return url
    if url:
        raise SystemExit("A sqlite MCP server must not be given a database URL")
    return path or str(Path(env.get("EXCHANGE_REPLAY_DATA_DIR", ".local_data")) / "exchange.db")


SAFE_DSN_PARAMETERS = frozenset({"sslmode", "connect_timeout", "application_name"})


def database_target(url: str) -> str:
    """``host:port/database`` of a Postgres URL, with no login or password, for comparing the two services' targets.

    libpq lets a query parameter such as ``host`` or ``dbname`` override the URL's own authority and path, so only
    parameters that cannot change where the connection goes are accepted.
    """
    parts = urlsplit(url)
    if {key for key, _ in parse_qsl(parts.query, keep_blank_values=True)} - SAFE_DSN_PARAMETERS or parts.fragment:
        raise ValueError(f"A database URL here may only carry these parameters: {', '.join(sorted(SAFE_DSN_PARAMETERS))}")
    return f"{unquote(parts.hostname or '')}:{parts.port or 5432}/{unquote(parts.path.lstrip('/'))}"


def target_database(target: str) -> str:
    """The whole database component of a ``host:port/database`` target; a database name may itself contain a slash."""
    return target.split("/", 1)[1]


def database_reached_by(url: str) -> str:
    """The database a URL really connects to, read before anything is migrated or written there."""
    import psycopg

    with psycopg.connect(url, connect_timeout=10) as conn:
        row = conn.execute("SELECT current_database()").fetchone()
        assert row is not None  # a SELECT of a function always returns one row
        return str(row[0])


def effective_database(store: ExchangeStore) -> str:
    """The database a live Postgres connection actually reached, whatever its URL said."""
    conn = store._connect()
    try:
        return str(conn.execute("SELECT current_database() AS d").fetchone()["d"])
    finally:
        conn.close()


def _check_reader_identity(store: ExchangeStore, env: dict[str, str]) -> None:
    """On Postgres the authenticated login must be the dedicated reader, with no write path, on the app's database."""
    if not store.postgres:
        return
    expected = env.get("EXCHANGE_REPLAY_APP_DATABASE_TARGET", "").strip()
    if expected and (database_target(_server_target(env)) != expected or effective_database(store) != target_database(expected)):
        raise SystemExit("The MCP server is pointed at a different database than the app's")
    conn = store._connect()
    try:
        who = conn.execute("SELECT session_user AS s, current_user AS c FROM pg_roles WHERE rolname = current_user").fetchone()
        privileged = conn.execute(
            "SELECT (SELECT rolsuper OR rolbypassrls OR rolcreaterole OR rolcreatedb FROM pg_roles WHERE rolname = current_user) AS super, "
            "(SELECT COUNT(*) FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member WHERE r.rolname = current_user) AS member_of, "
            "(SELECT COUNT(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast') AND c.relkind IN ('r', 'p', 'v', 'm', 'f') AND ("
            "has_table_privilege(current_user, c.oid, 'INSERT') OR has_table_privilege(current_user, c.oid, 'UPDATE') OR "
            "has_table_privilege(current_user, c.oid, 'DELETE') OR has_table_privilege(current_user, c.oid, 'TRUNCATE') OR "
            "has_any_column_privilege(current_user, c.oid, 'INSERT') OR has_any_column_privilege(current_user, c.oid, 'UPDATE'))) AS writable"
        ).fetchone()
    finally:
        conn.close()
    if who is None or who["s"] != READER_ROLE or who["c"] != READER_ROLE:
        raise SystemExit(f"The MCP server must log in as {READER_ROLE}, not another login or a role switched to it")
    if privileged["super"] or privileged["member_of"] or privileged["writable"]:
        raise SystemExit(f"{READER_ROLE} holds write privileges or other roles here; provision it again with ops/postgres/mcp_reader.sql")


def serve(env: dict[str, str] | None = None) -> None:
    """Run the scoped server from environment: a reader database, the signing secret and where to listen."""
    import uvicorn

    env = dict(os.environ if env is None else env)
    try:
        store = ExchangeStore(_server_target(env), read_only=True)
        _check_reader_identity(store, env)
        ReadOnlyCatalogAdapter(store).ready()
        app = build_http_app(store, env.get("EXCHANGE_REPLAY_MCP_SECRET", ""),
                             [h for h in env.get("EXCHANGE_REPLAY_MCP_ALLOWED_HOSTS", "").split(",") if h])
    except ValueError as exc:
        raise SystemExit(str(exc))
    except Exception as exc:  # noqa: BLE001 - a driver error can quote the connection string, so only its class is shown
        raise SystemExit(f"MCP server cannot start: {type(exc).__name__}")
    uvicorn.run(app, host=env.get("EXCHANGE_REPLAY_MCP_HOST", "127.0.0.1"), port=int(env.get("EXCHANGE_REPLAY_MCP_PORT", "8001")),
                log_level="warning")


if __name__ == "__main__":
    serve()

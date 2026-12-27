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
from collections.abc import Callable
from typing import Any, Protocol

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from exchange_replay.domain.db import POLICY_VERSION, ExchangeStore
from exchange_replay.mcp_auth import TokenError, TokenScope, check_secret, mint_token, verify_token

TOOL_NAMES = frozenset({"find_customer", "get_order", "search_catalog", "get_variant_availability", "get_policy_rules"})


class ToolCaller(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...


class McpReader(Protocol):
    """Where the agent gets its read client: one per run, so the HTTP path can carry that run's token."""

    def for_run(self, customer_id: str, case_id: str) -> ToolCaller: ...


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

    def get_policy_rules(self) -> dict[str, Any]:
        return {
            "policy_version": POLICY_VERSION,
            "allowed_order_status": "delivered",
            "requires_customer_confirmation": True,
            "requires_supervisor_approval": True,
            "max_mutations_per_order": 1,
        }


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

    server = build_read_only_mcp_server(store, secret)

    @server.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", *(allowed_hosts or [])]
    # Stateless: no session outlives a request, so the token is read from every call and cannot be reused after expiry.
    app = server.streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=[]),
    )

    async def guarded(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope["path"] != "/health":
            header = dict(scope["headers"]).get(b"authorization", b"").decode()
            try:
                verify_token(secret, _bearer(header))
            except TokenError as exc:
                await JSONResponse({"error": exc.code}, status_code=401)(scope, receive, send)
                return
        await app(scope, receive, send)

    return guarded


class RemoteToolError(RuntimeError):
    """The remote server refused or failed a tool call; ``code`` is its short reason."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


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

    def __init__(self, url: str, token: str) -> None:
        self._url = url
        self._token = token

    async def _call(self, name: str, arguments: dict[str, Any]) -> Any:
        from mcp import Client
        from mcp.client.oauth import BearerAuth

        # Plain HTTP is allowed because the server is reached on a private compose network or loopback, never the internet.
        auth = BearerAuth(self._token, allow_insecure_http=True)
        async with Client(self._url, auth=auth, mode="legacy") as client:
            return await client.call_tool(name, arguments)

    def list_tool_names(self) -> set[str]:
        return set(TOOL_NAMES)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in TOOL_NAMES:
            raise ValueError(f"Tool {name} is not registered on the read-only MCP server")
        try:
            raw = _run_coro(self._call(name, arguments))
        except Exception as exc:
            leaf = _first_leaf(exc)
            from mcp.client.oauth import AuthorizationRequiredError

            raise RemoteToolError("unauthorized" if isinstance(leaf, AuthorizationRequiredError) else f"{type(leaf).__name__}: {leaf}"[:200]) from None
        if raw.is_error:
            raise RemoteToolError("".join(getattr(c, "text", "") for c in raw.content)[:200] or "tool_error")
        if isinstance(raw.structured_content, dict) and "result" in raw.structured_content:
            return raw.structured_content["result"]
        items = [json.loads(c.text) for c in raw.content if hasattr(c, "text")]
        if name == "search_catalog":
            return items
        return items[0] if len(items) == 1 else items


class RemoteMCPClient:
    """The API's side of the HTTP path: mints one token per run and hands the agent a client holding only that token."""

    def __init__(self, url: str, secret: str | bytes, ttl: float = 300.0) -> None:
        self._url = url
        self._secret = secret
        self._ttl = ttl

    def for_run(self, customer_id: str, case_id: str) -> ScopedRemoteClient:
        token = mint_token(self._secret, customer_id=customer_id, case_id=case_id, ttl=self._ttl)
        return ScopedRemoteClient(self._url, token)


class ReadOnlyMCPClient:
    """Typed runtime client that invokes tools through the read-only MCPServer in the same process."""

    def __init__(self, store: ExchangeStore) -> None:
        self.server = build_read_only_mcp_server(store)

    def for_run(self, customer_id: str, case_id: str) -> ReadOnlyMCPClient:
        return self

    def list_tool_names(self) -> set[str]:
        return set(self.server._tool_manager._tools.keys())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.list_tool_names():
            raise ValueError(f"Tool {name} is not registered on the read-only MCP server")
        raw = _run_coro(self.server.call_tool(name, arguments))
        if hasattr(raw, "structuredContent") and isinstance(raw.structuredContent, dict) and "result" in raw.structuredContent:
            return raw.structuredContent["result"]
        if hasattr(raw, "content"):
            items = [json.loads(c.text) for c in raw.content if hasattr(c, "text")]
            if name == "search_catalog":
                return items
            return items[0] if len(items) == 1 else items
        return raw


def remote_client_from_env(env: dict[str, str] | None = None) -> RemoteMCPClient | None:
    """The HTTP path when ``EXCHANGE_REPLAY_MCP_URL`` is set, else None for the in-process path."""
    env = dict(os.environ if env is None else env)
    url = env.get("EXCHANGE_REPLAY_MCP_URL", "").strip()
    if not url:
        return None
    secret = env.get("EXCHANGE_REPLAY_MCP_SECRET", "")
    check_secret(secret)
    return RemoteMCPClient(url, secret, float(env.get("EXCHANGE_REPLAY_MCP_TOKEN_TTL", "300")))


def serve(env: dict[str, str] | None = None) -> None:
    """Run the scoped server from environment: a reader database, the signing secret and where to listen."""
    import uvicorn

    env = dict(os.environ if env is None else env)
    target = env.get("EXCHANGE_REPLAY_MCP_DATABASE_URL", "").strip() or env.get("EXCHANGE_REPLAY_MCP_DB_PATH", "").strip()
    secret = env.get("EXCHANGE_REPLAY_MCP_SECRET", "")
    if not target or not secret:
        raise SystemExit("Set EXCHANGE_REPLAY_MCP_DATABASE_URL (or EXCHANGE_REPLAY_MCP_DB_PATH) and EXCHANGE_REPLAY_MCP_SECRET")
    hosts = [h for h in env.get("EXCHANGE_REPLAY_MCP_ALLOWED_HOSTS", "").split(",") if h]
    app = build_http_app(ExchangeStore(target, read_only=True), secret, hosts)
    uvicorn.run(app, host=env.get("EXCHANGE_REPLAY_MCP_HOST", "127.0.0.1"), port=int(env.get("EXCHANGE_REPLAY_MCP_PORT", "8001")),
                log_level="warning")


if __name__ == "__main__":
    serve()

"""Read-only MCP server and typed in-process MCP tool client."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from exchange_replay.domain.db import ExchangeStore, POLICY_VERSION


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

    def get_order(self, order_id: str, customer_id: str) -> dict[str, Any]:
        conn = self._store._connect()
        try:
            order = conn.execute(
                "SELECT order_id, customer_id, status, version, payment_method_id, payment_masked "
                "FROM orders WHERE order_id = ? AND customer_id = ?",
                (order_id, customer_id),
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


def build_read_only_mcp_server(store: ExchangeStore) -> MCPServer:
    """Create an MCPServer with read-only retail tools and no write/approval tools."""
    mcp = MCPServer("exchange-replay-readonly")
    adapter = ReadOnlyCatalogAdapter(store)

    @mcp.tool()
    def find_customer(customer_id: str) -> dict[str, Any]:
        """Look up simulated customer profile by ID."""
        return adapter.find_customer(customer_id)

    @mcp.tool()
    def get_order(order_id: str, customer_id: str) -> dict[str, Any]:
        """Look up a delivered order owned by the authenticated customer."""
        return adapter.get_order(order_id, customer_id)

    @mcp.tool()
    def search_catalog(category: str) -> list[dict[str, Any]]:
        """Search replacement variants in a product category."""
        return adapter.search_catalog(category)

    @mcp.tool()
    def get_variant_availability(variant_id: str) -> dict[str, Any]:
        """Check current stock and price for a specific catalog variant."""
        return adapter.get_variant_availability(variant_id)

    @mcp.tool()
    def get_policy_rules() -> dict[str, Any]:
        """Read the current retail exchange policy rules."""
        return adapter.get_policy_rules()

    return mcp


class ReadOnlyMCPClient:
    """Typed runtime client that invokes tools through the read-only MCPServer."""

    def __init__(self, store: ExchangeStore) -> None:
        self.server = build_read_only_mcp_server(store)

    def _run_coro(self, coro: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def list_tool_names(self) -> set[str]:
        return set(self.server._tool_manager._tools.keys())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self.list_tool_names():
            raise ValueError(f"Tool {name} is not registered on the read-only MCP server")
        raw = self._run_coro(self.server.call_tool(name, arguments))
        if hasattr(raw, "structuredContent") and isinstance(raw.structuredContent, dict) and "result" in raw.structuredContent:
            return raw.structuredContent["result"]
        if hasattr(raw, "content"):
            items = [json.loads(c.text) for c in raw.content if hasattr(c, "text")]
            if name == "search_catalog":
                return items
            return items[0] if len(items) == 1 else items
        return raw

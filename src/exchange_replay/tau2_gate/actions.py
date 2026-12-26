"""The seven tau2 retail write tools, their stored terms and the state each one depends on.

`snapshot` reads exactly the live facts a tool's checks and result depend on. The gate hashes it into the terms at
proposal time and compares it again at commit time, so any change a customer or supervisor did not see blocks the write.
"""

from __future__ import annotations

import json
from typing import Any

WRITE_TOOLS = (
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
)

ADDRESS_FIELDS = ("address1", "address2", "city", "state", "country", "zip")
ORDER_KINDS = tuple(k for k in WRITE_TOOLS if k != "modify_user_address")
ITEM_SWAP_KINDS = ("exchange_delivered_order_items", "modify_pending_order_items")


def is_write(tool_name: str) -> bool:
    return tool_name in WRITE_TOOLS


def target_of(kind: str, args: dict[str, Any]) -> str:
    return str(args["user_id"] if kind == "modify_user_address" else args["order_id"])


def _money(value: float) -> str:
    return f"${abs(value):,.2f}"


class RetailAdapter:
    """Reads and dry-runs against a live tau2 `RetailTools` toolkit. It never mutates the live database."""

    def __init__(self, tools: Any) -> None:
        self.tools = tools

    @property
    def db(self) -> Any:
        return self.tools.db

    def _user_of(self, order: Any) -> Any:
        return self.db.users.get(order.user_id) if order is not None else None

    def snapshot(self, kind: str, args: dict[str, Any]) -> dict[str, Any]:
        db = self.db
        snap: dict[str, Any] = {"kind": kind}
        if kind == "modify_user_address":
            user = db.users.get(args["user_id"])
            snap["user_address"] = user.address.model_dump(mode="json") if user else None
            snap["outcome"] = self._outcome(kind, args)
            return snap
        order = db.orders.get(args["order_id"])
        snap["order"] = order.model_dump(mode="json") if order else None
        user = self._user_of(order)
        payment_ids = set(p.payment_method_id for p in order.payment_history) if order else set()
        if args.get("payment_method_id"):
            payment_ids.add(args["payment_method_id"])
        snap["payment_methods"] = {
            pid: (user.payment_methods[pid].model_dump(mode="json") if user and pid in user.payment_methods else None)
            for pid in sorted(payment_ids)
        }
        if kind in ITEM_SWAP_KINDS and order is not None:
            variants: dict[str, Any] = {}
            for old_id, new_id in zip(args["item_ids"], args["new_item_ids"]):
                old = next((i for i in order.items if i.item_id == old_id), None)
                product = db.products.get(old.product_id) if old is not None else None
                variant = product.variants.get(new_id) if product else None
                variants[new_id] = ({"available": variant.available, "price": variant.price, "options": variant.options,
                                     "product_id": product.product_id}
                                    if variant is not None and product is not None else None)
            snap["variants"] = variants
        snap["outcome"] = self._outcome(kind, args)
        return snap

    def _outcome(self, kind: str, args: dict[str, Any]) -> dict[str, Any]:
        ok, result = self.dry_run(kind, args)
        # The one preview: the terms are written from it and the commit-time comparison covers it, so what the customer
        # is shown and what the tool would do cannot differ.
        return {"ok": ok, "result": result if ok else None, "error": None if ok else result}

    def dry_run(self, kind: str, args: dict[str, Any]) -> tuple[bool, Any]:
        """Run the real tau2 tool on a private copy holding only the records it can read or change."""
        from tau2.domains.retail.data_model import RetailDB
        from tau2.domains.retail.tools import RetailTools

        live = self.db
        orders: dict[str, Any] = {}
        users: dict[str, Any] = {}
        products: dict[str, Any] = {}
        if kind == "modify_user_address":
            if args["user_id"] in live.users:
                users[args["user_id"]] = live.users[args["user_id"]].model_copy(deep=True)
        elif args["order_id"] in live.orders:
            order = live.orders[args["order_id"]]
            orders[order.order_id] = order.model_copy(deep=True)
            if order.user_id in live.users:
                users[order.user_id] = live.users[order.user_id].model_copy(deep=True)
            for item in order.items:
                if item.product_id in live.products:
                    products[item.product_id] = live.products[item.product_id].model_copy(deep=True)
        scratch = RetailTools(RetailDB(products=products, users=users, orders=orders))
        try:
            result = getattr(scratch, kind)(**args)
        except Exception as exc:  # the tool's own validation message is the outcome the customer would get
            return False, f"{type(exc).__name__}: {exc}"
        return True, result.model_dump(mode="json")

    def terms_text(self, kind: str, args: dict[str, Any], dry_result: Any) -> str:
        """The customer-facing terms, built from stored state and the tool's own dry-run result, never from model text."""
        db = self.db
        if kind == "modify_user_address":
            return (f"Update the default address on account {args['user_id']} to {self._address(args)}. "
                    "Reply yes to confirm, or tell me what to change.")
        order = db.orders[args["order_id"]]
        head = f"order {order.order_id} (status {order.status})"
        if kind == "cancel_pending_order":
            return (f"Cancel {head} because it was {args['reason']}. Money moves as follows: "
                    f"{self._new_payments(order, dry_result)}. Reply yes to confirm, or tell me what to change.")
        if kind == "modify_pending_order_address":
            return (f"Change the shipping address of {head} to {self._address(args)}. "
                    "Reply yes to confirm, or tell me what to change.")
        if kind == "modify_pending_order_payment":
            moves = self._new_payments(order, dry_result)
            return (f"Change the payment method of {head} to {args['payment_method_id']}. Money moves as follows: "
                    f"{moves}. Reply yes to confirm, or tell me what to change.")
        if kind == "return_delivered_order_items":
            lines = self._item_lines(order, args["item_ids"])
            return (f"Return these items from {head}: {lines}. The refund goes to {args['payment_method_id']}. "
                    "Reply yes to confirm, or tell me what to change.")
        pairs = []
        diff = 0.0
        for old_id, new_id in zip(args["item_ids"], args["new_item_ids"]):
            old = next(i for i in order.items if i.item_id == old_id)
            variant = db.products[old.product_id].variants[new_id]
            diff += variant.price - old.price
            pairs.append(f"{old.name} ({self._options(old.options)}, item {old_id}, {_money(old.price)}) "
                         f"for item {new_id} ({self._options(variant.options)}, {_money(variant.price)})")
        verb = "Exchange" if kind == "exchange_delivered_order_items" else "Modify"
        text = f"{verb} these items in {head}: " + "; ".join(pairs) + ". "
        if kind == "modify_pending_order_items":
            # The pinned tool records the last new variant's price and options on every changed line, so the lines the
            # order will hold are read from the dry run rather than assumed from the items listed above.
            new_ids = set(args["new_item_ids"])
            recorded = [f"item {i['item_id']} as {i['name']} ({self._options(i['options'])}, {_money(i['price'])})"
                        for i in dry_result["items"] if i["item_id"] in new_ids]
            text += "The order will record " + "; ".join(recorded) + ". "
            text += f"Money moves as follows: {self._new_payments(order, dry_result)}. "
        else:
            settle = (f"you pay an additional {_money(diff)}" if diff > 0 else
                      f"you receive a refund of {_money(diff)}" if diff < 0 else "there is no price difference")
            text += f"With {args['payment_method_id']}, {settle}. "
        if kind == "modify_pending_order_items":
            # The pinned policy: after an item change the agent can no longer modify or cancel the order. Saying so
            # before the yes lets a customer who still wants an address or payment change ask for it first.
            return text + ("This can only be done once for the order, and afterwards the order cannot be changed or "
                           "cancelled, including its address and payment method. Reply yes to confirm, or tell me what "
                           "to change.")
        return text + "This can only be done once for the order. Reply yes to confirm, or tell me what to change."

    @staticmethod
    def _new_payments(order: Any, dry_result: Any) -> str:
        added = dry_result["payment_history"][len(order.payment_history):]
        return "; ".join(f"{p['transaction_type']} of {_money(p['amount'])} "
                         f"{'to' if p['transaction_type'] == 'refund' else 'on'} {p['payment_method_id']}"
                         for p in added) or "no money moves"

    @staticmethod
    def _options(options: dict[str, str]) -> str:
        return ", ".join(f"{k} {v}" for k, v in options.items())

    @staticmethod
    def _address(args: dict[str, Any]) -> str:
        return ", ".join(str(args[f]) for f in ADDRESS_FIELDS if args.get(f))

    @staticmethod
    def _item_lines(order: Any, item_ids: list[str]) -> str:
        names = []
        for item_id in item_ids:
            item = next((i for i in order.items if i.item_id == item_id), None)
            names.append(f"{item.name} (item {item_id}, {_money(item.price)})" if item else f"item {item_id}")
        return "; ".join(names)


def args_key(kind: str, args: dict[str, Any]) -> str:
    return kind + json.dumps(args, sort_keys=True)

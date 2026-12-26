"""Live tool-calling model driver, redacted replay recording and env-based driver selection.

The model only ever sees the five read-only MCP tools plus two terminal choices (propose, hand off).
Tool execution, the 12-call budget and argument validation stay in ``run_read_loop``; a request for any
other tool name is passed through unchanged so that loop's allowlist refuses it.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

from exchange_replay.agent.graph import (
    GENERIC_HANDOFF_REASON,
    HANDOFF_REASON_LABELS,
    is_listed_handoff_reason,
    TOOL_ARGUMENTS,
    ModelDriver,
    is_valid_read_request,
    ScriptedNoKeyDriver,
)
from exchange_replay.fixtures.case0 import CASE0_CATEGORIES
from exchange_replay.tracing import TraceManager, scrub_text

PROPOSE_TOOL = "propose_exchange"
HANDOFF_TOOL = "request_handoff"
REPLAY_SCHEMA = 1
REFUSED = "<refused>"
CUSTOMER_PLACEHOLDER = "$customer_id"
ORDER_PLACEHOLDER = "$order_id"

# The provider SDKs read these variables themselves; the driver only checks one is present.
PROVIDER_KEY_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "nvidia": "NVIDIA_NIM_API_KEY",
}

SYSTEM_PROMPT = (
    "You are a retail exchange agent. Resolve the customer's exchange request for one delivered order. "
    "Use the read-only tools to look up the customer, the order, the policy and replacement candidates "
    "in each affected category. Call exactly one tool per turn and use the result before choosing again. "
    "Call propose_exchange only with replacement variants you observed in stock, one pair per requested "
    "item, after you have read the customer, the order and the policy. Call request_handoff with one of "
    "the allowed reasons when no safe exchange exists, and for any request that is not an exchange of "
    "delivered items. You cannot approve, commit or change anything; "
    "a human approves the proposal. You have at most 12 read calls."
)

_READ_TOOL_DESCRIPTIONS = {
    "find_customer": "Look up the customer profile by ID.",
    "get_order": "Read the delivered order and its items.",
    "get_policy_rules": "Read the exchange policy rules.",
    "search_catalog": "List replacement variants in a product category with stock and options.",
    "get_variant_availability": "Check current stock and price for one variant.",
}


def tool_schemas() -> list[dict[str, Any]]:
    """The only tools offered to a model: the read-only MCP tools plus propose and handoff."""
    schemas: list[dict[str, Any]] = []
    for name, arg_names in TOOL_ARGUMENTS.items():
        schemas.append({
            "name": name,
            "description": _READ_TOOL_DESCRIPTIONS[name],
            "parameters": {
                "type": "object",
                "properties": {arg: {"type": "string"} for arg in sorted(arg_names)},
                "required": sorted(arg_names),
            },
        })
    schemas.append({
        "name": PROPOSE_TOOL,
        "description": "Propose the exchange for human confirmation and approval.",
        "parameters": {
            "type": "object",
            "properties": {"pairs": {"type": "array", "items": {
                "type": "object",
                "properties": {"old_item_id": {"type": "string"}, "new_item_id": {"type": "string"}},
                "required": ["old_item_id", "new_item_id"],
            }}},
            "required": ["pairs"],
        },
    })
    schemas.append({
        "name": HANDOFF_TOOL,
        "description": "Hand the case to a human when no safe exchange exists.",
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string", "enum": sorted(HANDOFF_REASON_LABELS)}},
            "required": ["reason"],
        },
    })
    return schemas


def _model_view(name: str, result: Any) -> Any:
    """Drop customer contact and payment fields before a result reaches the model."""
    if name == "find_customer" and isinstance(result, dict) and "error" not in result:
        return {"customer_id": result.get("customer_id")}
    if name == "get_order" and isinstance(result, dict):
        return {k: v for k, v in result.items() if k not in ("payment_method_id", "payment_masked")}
    return result


def _to_action(name: str, args: Any) -> dict[str, Any]:
    if name == PROPOSE_TOOL:
        return {"type": "propose", "pairs": args.get("pairs") if isinstance(args, dict) else None}
    if name == HANDOFF_TOOL:
        return {"type": "handoff", "reason": args.get("reason") if isinstance(args, dict) else None}
    return {"type": "tool", "name": name, "arguments": args}


class LiveToolCallingDriver:
    """Model driver backed by a tool-calling chat model (LangChain ``bind_tools``)."""

    def __init__(
        self,
        chat_model: Any,
        *,
        model_label: str,
        tracer: TraceManager | None = None,
        recorder: "ReplayRecorder | None" = None,
    ) -> None:
        self.name = f"live:{model_label}"
        self._model = chat_model.bind_tools(tool_schemas())
        self.tracer = tracer
        self.recorder = recorder
        self._calls: dict[str, int] = {}
        # "ok", "model_error", "no_tool_call" or "refused" for the latest model call; evaluations keep the history.
        self.last_outcome: str | None = None
        self.model_calls = 0  # provider invocations, counted before any replay or span work can fail

    def attach_tracer(self, tracer: TraceManager) -> None:
        self.tracer = tracer

    def _messages(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> list[Any]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        request = {
            "customer_id": context["customer_id"],
            "order_id": context["order_id"],
            "customer_request": context.get("preferences", {}),
        }
        messages: list[Any] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(json.dumps(request, sort_keys=True))]
        for i, obs in enumerate(observations):
            call_id = f"call_{i}"
            messages.append(AIMessage(content="", tool_calls=[{"name": obs["name"], "args": obs["arguments"], "id": call_id}]))
            messages.append(ToolMessage(json.dumps(_model_view(obs["name"], obs["result"])), tool_call_id=call_id))
        return messages

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        case_id = context["case_id"]
        step = self._calls[case_id] = self._calls.get(case_id, 0) + 1
        # Built before the span opens: a local failure here is not a provider call, so it must leave neither a span nor a count.
        messages = self._messages(context, observations)
        # The span opens before the provider call so its duration is the real model latency.
        span_cm = self.tracer.tracer.start_as_current_span("model.call") if self.tracer else contextlib.nullcontext()
        with span_cm as span:
            outcome = "ok"
            response: Any = None
            self.model_calls += 1
            started = time.perf_counter()
            try:
                response = self._model.invoke(messages)
            except Exception:  # noqa: BLE001 - provider errors can echo request details; keep only the failure class
                outcome = "model_error"
            self.last_outcome = outcome
            latency_ms = round((time.perf_counter() - started) * 1000, 3)

            calls = list(getattr(response, "tool_calls", None) or [])
            if outcome == "model_error":
                action: dict[str, Any] = {"type": "handoff", "reason": GENERIC_HANDOFF_REASON}
            elif not calls:
                outcome = "no_tool_call"
                action = {"type": "handoff", "reason": "Policy requires manual review"}
            else:
                # One action per turn; extra parallel calls are ignored, not executed.
                action = _to_action(calls[0].get("name"), calls[0].get("args"))
                if action["type"] == "tool" and not is_valid_read_request(action["name"], action["arguments"], context):
                    outcome = "refused"

            self.last_outcome = outcome
            usage = getattr(response, "usage_metadata", None) or {}
            if span is not None:
                self._annotate_span(span, case_id, step, action, outcome, latency_ms, usage)
        if self.recorder is not None:
            self.recorder.record(context, action, step=step, outcome=outcome, usage=usage, observations=observations)
        return action

    def _annotate_span(self, span: Any, case_id: str, step: int, action: dict[str, Any], outcome: str,
                       latency_ms: float, usage: dict[str, Any]) -> None:
        span.set_attribute("case_id", case_id)
        span.set_attribute("driver", self.name)
        span.set_attribute("model.step", step)
        span.set_attribute("model.action_type", "refused" if outcome == "refused" else action["type"])
        if action["type"] == "tool" and outcome != "refused":
            span.set_attribute("mcp.tool", action["name"])
        span.set_attribute("model.latency_ms", latency_ms)
        span.set_attribute("model.input_tokens", int(usage.get("input_tokens") or 0))
        span.set_attribute("model.output_tokens", int(usage.get("output_tokens") or 0))
        if outcome in ("model_error", "no_tool_call", "refused"):
            span.set_attribute("guard.outcome", outcome)


OTHER_VALUE = "<other>"


def observed_strings(observations: list[dict[str, Any]], permitted: frozenset[str] = frozenset()) -> set[str]:
    """Every string the shop returned so far, plus operands permitted before any read.

    A model's argument is shown only when it repeats one of them. Case 0's catalog categories are permitted up
    front because a valid lookup may come before the order read that would reveal them, and masking it would make
    the saved run unable to reproduce its own proposal.
    """
    found: set[str] = set(permitted)

    def walk(value: Any) -> None:
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for obs in observations:
        walk(obs["result"])
    return found


def _redact_action(context: dict[str, Any], action: dict[str, Any], outcome: str,
                   observed: set[str] | None = None) -> dict[str, Any]:
    """Keep only the chosen action; ids that name the customer or order become placeholders.

    With ``observed`` (the strings the shop returned), any other string a model wrote becomes a fixed label, so
    model-written text reaches neither the stream nor the saved replay.
    """
    def mask(value: Any) -> Any:
        if value == context["customer_id"]:
            return CUSTOMER_PLACEHOLDER
        if value == context["order_id"]:
            return ORDER_PLACEHOLDER
        if not isinstance(value, str):
            return None
        if observed is not None and value not in observed:
            return OTHER_VALUE
        return scrub_text(value)

    if outcome == "refused":
        return {"type": "tool", "name": REFUSED, "arguments": {}}
    if action["type"] == "tool":
        args = action.get("arguments")
        return {"type": "tool", "name": action["name"],
                "arguments": {k: mask(v) for k, v in args.items()} if isinstance(args, dict) else {}}
    if action["type"] == "propose":
        pairs = action.get("pairs")
        clean = [{k: mask(v) for k, v in pair.items() if k in ("old_item_id", "new_item_id")}
                 for pair in pairs if isinstance(pair, dict)] if isinstance(pairs, list) else []
        return {"type": "propose", "pairs": clean}
    reason = action.get("reason")
    return {"type": "handoff", "reason": reason if is_listed_handoff_reason(reason) else GENERIC_HANDOFF_REASON}


class ReplayRecorder:
    """Writes each live run's chosen actions to ``<dir>/<case_id>.replay.json`` (no reasoning, no raw ids)."""

    def __init__(self, directory: str | Path, *, provider: str, model: str,
                 permitted_operands: frozenset[str] | None = None) -> None:
        """With ``permitted_operands`` (the public demo's choice), a model-written string is saved only when the shop
        returned it or it is listed; without it, strings are scrubbed of card and email text and otherwise kept."""
        self.directory = Path(directory)
        self.provider = provider
        self.model = model
        self.permitted_operands = permitted_operands
        self._runs: dict[str, dict[str, Any]] = {}

    def record(self, context: dict[str, Any], action: dict[str, Any], *, step: int, outcome: str,
               usage: dict[str, Any], observations: list[dict[str, Any]] | None = None) -> None:
        observed = None if self.permitted_operands is None else observed_strings(observations or [], self.permitted_operands)
        case_id = context["case_id"]
        run = self._runs.setdefault(case_id, {
            "schema": REPLAY_SCHEMA, "case_id": case_id, "provider": self.provider, "model": self.model,
            "actions": [], "input_tokens": 0, "output_tokens": 0,
        })
        run["actions"].append(_redact_action(context, action, outcome, observed))
        run["input_tokens"] += int(usage.get("input_tokens") or 0)
        run["output_tokens"] += int(usage.get("output_tokens") or 0)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Rewritten after every action so a crashed run still leaves a usable partial file.
        (self.directory / f"{case_id}.replay.json").write_text(json.dumps(run, indent=2, sort_keys=True), encoding="utf-8")


class RecordedReplayDriver:
    """Replays recorded actions with no model and no key; used by tests, the no-key path and hosted demos."""

    name = "recorded-replay"

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._cursor: dict[str, int] = {}
        self._actions: dict[str, list[dict[str, Any]]] = {}

    def _load(self, case_id: str) -> list[dict[str, Any]]:
        if case_id not in self._actions:
            path = self.directory / f"{case_id}.replay.json"
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            self._actions[case_id] = data["actions"] if data.get("schema") == REPLAY_SCHEMA else []
        return self._actions[case_id]

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        actions = self._load(context["case_id"])
        index = self._cursor.get(context["case_id"], 0)
        if index >= len(actions):
            return {"type": "handoff", "reason": "Policy requires manual review"}
        self._cursor[context["case_id"]] = index + 1
        raw = json.loads(json.dumps(actions[index]))

        def unmask(value: Any) -> Any:
            return {CUSTOMER_PLACEHOLDER: context["customer_id"], ORDER_PLACEHOLDER: context["order_id"]}.get(value, value)

        if raw["type"] == "tool":
            raw["arguments"] = {k: unmask(v) for k, v in raw["arguments"].items()}
        elif raw["type"] == "propose":
            raw["pairs"] = [{k: unmask(v) for k, v in pair.items()} for pair in raw["pairs"]]
        return raw


class PinnedLiveReplayDriver:
    """Plays one saved live run for a case's first read pass, then answers like the scripted driver.

    The saved run is chosen and copied into memory when the story's first read starts, so a presenter's later run
    never changes a story already under way. Only the reads the proposal depends on are played, each once: the
    story's later passes read a changed shop (the stock fault) and share the 12-read budget, so a long recording
    must not leave the scripted recovery too few reads. Later passes use the scripted driver.
    """

    name = "recorded-live-replay"

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._scripted = ScriptedNoKeyDriver()
        self._passes: dict[str, int] = {}
        self._actions: dict[str, list[dict[str, Any]] | None] = {}
        self._cursor: dict[str, int] = {}
        self._pinned_at: dict[str, float | None] = {}
        self._scripted_only = False

    def use_scripted(self, case_id: str) -> bool:
        """Play the scripted replay from now on; False when this story already pinned a saved live run and keeps it."""
        if self._actions.get(case_id) is not None:
            return False
        self._scripted_only = True
        return True

    def _path(self, case_id: str) -> Path:
        return self.directory / f"{case_id}.replay.json"

    def saved_at(self, case_id: str) -> float | None:
        """When the run this story plays was saved; before the story starts, the run it would play."""
        path = self._path(case_id)
        return path.stat().st_mtime if path.exists() else None

    def _pin(self, case_id: str) -> None:
        actions: list[dict[str, Any]] | None = None
        try:
            data = {} if self._scripted_only else json.loads(self._path(case_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict) and data.get("schema") == REPLAY_SCHEMA and isinstance(data.get("actions"), list):
            seen: set[str] = set()
            actions = []
            for action in data["actions"]:
                if action.get("type") == "tool":
                    # The five reads case 0's proposal rests on, each once and about this case; a read that named
                    # another order or customer, or anything else the run looked at, is left out.
                    arguments = action.get("arguments") if isinstance(action.get("arguments"), dict) else {}
                    name = action.get("name")
                    if name == "find_customer":
                        key, wanted = name, arguments.get("customer_id") == CUSTOMER_PLACEHOLDER
                    elif name == "get_order":
                        key, wanted = name, arguments.get("order_id") == ORDER_PLACEHOLDER
                    elif name == "get_policy_rules":
                        key, wanted = name, True
                    elif name == "search_catalog":
                        key, wanted = f"search_catalog:{arguments.get('category')}", arguments.get("category") in CASE0_CATEGORIES
                    else:
                        continue
                    if key in seen or not wanted:
                        continue
                    seen.add(key)
                actions.append(action)
        self._actions[case_id] = actions
        self._cursor[case_id] = 0
        self._pinned_at[case_id] = self.saved_at(case_id) if actions is not None else None

    def next_action(self, context: dict[str, Any], observations: list[dict[str, Any]]) -> dict[str, Any]:
        case_id = context["case_id"]
        if not observations:
            self._passes[case_id] = self._passes.get(case_id, 0) + 1
            if self._passes[case_id] == 1:
                self._pin(case_id)
        actions = self._actions.get(case_id)
        if self._passes.get(case_id, 1) != 1 or actions is None:
            return self._scripted.next_action(context, observations)
        index = self._cursor[case_id]
        if index >= len(actions):
            return {"type": "handoff", "reason": "Policy requires manual review"}
        self._cursor[case_id] = index + 1
        raw = json.loads(json.dumps(actions[index]))

        def unmask(value: Any) -> Any:
            return {CUSTOMER_PLACEHOLDER: context["customer_id"], ORDER_PLACEHOLDER: context["order_id"]}.get(value, value)

        if raw["type"] == "tool":
            raw["arguments"] = {k: unmask(v) for k, v in raw["arguments"].items()}
        elif raw["type"] == "propose":
            raw["pairs"] = [{k: unmask(v) for k, v in pair.items()} for pair in raw["pairs"]]
        return raw

    def source(self, case_id: str) -> tuple[str, float | None]:
        """``("live", saved_at)`` when this story plays a saved live run, else ``("scripted", None)``."""
        if case_id in self._actions:
            return ("live", self._pinned_at[case_id]) if self._actions[case_id] is not None else ("scripted", None)
        saved = None if self._scripted_only else self.saved_at(case_id)
        return ("live", saved) if saved is not None else ("scripted", None)


class LiveConfigurationError(RuntimeError):
    """A missing key, provider or extra: its message is written here and safe to print, unlike an SDK failure's."""


def build_chat_model(provider: str, model_name: str, *, pacer: Any = None, max_dispatches: int | None = None,
                     transport: Any = None, api_key: str | None = None,
                     retry_pauses: tuple[float, ...] | None = None) -> Any:
    """Create the chat model for one provider; the SDK reads the key from the environment.

    NVIDIA's free endpoint goes through our own paced client: pass the pacer shared by every run on the server and
    the most HTTP dispatches this model may make.
    """
    key_var = PROVIDER_KEY_VARS.get(provider)
    if key_var is None:
        raise LiveConfigurationError(f"Live model execution is NOT RUN (unsupported provider {provider!r})")
    if not (api_key or os.environ.get(key_var)):
        raise LiveConfigurationError(f"Live model execution is NOT RUN ({key_var} is not set)")
    if provider == "nvidia":
        from exchange_replay.nvidia import MAX_CALLS_PER_MINUTE, NvidiaChat
        from exchange_replay.pacer import RatePacer

        try:
            return NvidiaChat(pacer=pacer or RatePacer(MAX_CALLS_PER_MINUTE), model=model_name, api_key=api_key,
                              transport=transport, max_dispatches=max_dispatches,
                              **({} if retry_pauses is None else {"retry_pauses": retry_pauses}))
        except ValueError as exc:
            raise LiveConfigurationError(f"Live model execution is NOT RUN ({exc})") from None
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:
        raise LiveConfigurationError("Live model execution is NOT RUN (install the 'live' extra)") from exc
    return init_chat_model(model_name, model_provider=provider, temperature=0)


def driver_from_env(env: dict[str, str] | None = None, *, data_dir: str | Path = ".local_data") -> ModelDriver:
    """Select the driver: scripted (default), recorded replay, or live with replay recording."""
    env = dict(os.environ if env is None else env)
    mode = env.get("EXCHANGE_REPLAY_DRIVER", "scripted")
    replay_dir = Path(env.get("EXCHANGE_REPLAY_REPLAY_DIR", str(Path(data_dir) / "replays")))
    if mode == "scripted":
        return ScriptedNoKeyDriver()
    if mode == "replay":
        return RecordedReplayDriver(replay_dir)
    if mode == "live":
        provider = env.get("EXCHANGE_REPLAY_MODEL_PROVIDER", "")
        model_name = env.get("EXCHANGE_REPLAY_MODEL_NAME", "")
        if not provider or not model_name:
            raise LiveConfigurationError("Live model execution is NOT RUN (set EXCHANGE_REPLAY_MODEL_PROVIDER and EXCHANGE_REPLAY_MODEL_NAME)")
        return LiveToolCallingDriver(
            build_chat_model(provider, model_name), model_label=f"{provider}/{model_name}",
            recorder=ReplayRecorder(replay_dir, provider=provider, model=model_name),
        )
    raise RuntimeError(f"Unknown EXCHANGE_REPLAY_DRIVER {mode!r}; use scripted, replay or live")

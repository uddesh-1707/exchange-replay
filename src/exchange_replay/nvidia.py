"""Chat client for NVIDIA's free OpenAI-compatible endpoint, shaped for ``LiveToolCallingDriver``.

The key is read from the server environment when a client is built and lives only in the request header.
Every failure is raised with fixed text: the provider's body is never read into a message, a log or a span.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any

import httpx

from exchange_replay.pacer import RatePacer, is_daily_limit_error

NVIDIA_KEY_ENV = "NVIDIA_NIM_API_KEY"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
# One model is allowed: no other id, and no paid provider, can be reached through this client.
ALLOWED_MODELS = frozenset({NVIDIA_MODEL})
# The model reasons before it calls a tool and the reasoning counts against the cap: 1024 was spent whole on reasoning at step six of case 0, leaving no tool call.
OUTPUT_TOKEN_CAP = 4096
REQUEST_TIMEOUT_SECONDS = 60.0
# The free account allows 40 calls a minute; the demo keeps ten below it for other users of the same key.
MAX_CALLS_PER_MINUTE = 30
# Case 0 takes about 12 model calls and at most 14 under the 12-read budget; every HTTP dispatch, retries included, counts.
MAX_RUN_DISPATCHES = 14
RETRY_PAUSES = (5.0, 15.0)


class ProviderError(Exception):
    """A provider failure; ``kind`` is ``daily_limit``, ``rate_limited`` or ``failed`` and the text is fixed."""

    def __init__(self, kind: str) -> None:
        super().__init__(f"The model provider returned a {kind.replace('_', ' ')} error")
        self.kind = kind


def _to_wire(messages: list[Any]) -> list[dict[str, Any]]:
    wire: list[dict[str, Any]] = []
    for message in messages:
        kind = type(message).__name__
        if kind == "SystemMessage":
            wire.append({"role": "system", "content": message.content})
        elif kind == "HumanMessage":
            wire.append({"role": "user", "content": message.content})
        elif kind == "AIMessage":
            calls = [{"id": c["id"], "type": "function",
                      "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in message.tool_calls]
            wire.append({"role": "assistant", "content": message.content or None, "tool_calls": calls})
        elif kind == "ToolMessage":
            wire.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content})
    return wire


class NvidiaChat:
    """``bind_tools`` then ``invoke``: one paced HTTPS call per invoke, retrying only a per-minute 429 or a 503."""

    def __init__(
        self,
        *,
        pacer: RatePacer,
        model: str = NVIDIA_MODEL,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        retry_pauses: tuple[float, ...] = RETRY_PAUSES,
        max_dispatches: int | None = None,
    ) -> None:
        if model not in ALLOWED_MODELS:
            raise ValueError("Only the allow-listed NVIDIA model can be used")
        key = api_key if api_key is not None else os.environ.get(NVIDIA_KEY_ENV, "")
        if not key:
            raise ValueError(f"{NVIDIA_KEY_ENV} is not set")
        self.model = model
        self.pacer = pacer
        self._retry_pauses = retry_pauses
        self._max_dispatches = max_dispatches
        self.dispatches = 0
        self._client = httpx.Client(
            base_url=NVIDIA_BASE_URL, transport=transport, timeout=REQUEST_TIMEOUT_SECONDS,
            headers={"Authorization": f"Bearer {key}"},
        )
        self._tools: list[dict[str, Any]] = []
        self.daily_limit_hit = False

    def bind_tools(self, schemas: list[dict[str, Any]]) -> NvidiaChat:
        self._tools = [{"type": "function", "function": schema} for schema in schemas]
        return self

    def close(self) -> None:
        self._client.close()

    def invoke(self, messages: list[Any]) -> Any:
        payload = {
            "model": self.model, "messages": _to_wire(messages), "tools": self._tools, "tool_choice": "auto",
            "temperature": 0, "max_tokens": OUTPUT_TOKEN_CAP,
        }
        for attempt in range(len(self._retry_pauses) + 1):
            if self._max_dispatches is not None and self.dispatches >= self._max_dispatches:
                raise ProviderError("failed") from None
            self.dispatches += 1
            self.pacer.wait()
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.HTTPError:
                raise ProviderError("failed") from None
            if response.status_code == 200:
                return self._parse(response)
            if response.status_code == 429 and is_daily_limit_error(Exception(response.text)):
                self.daily_limit_hit = True
                raise ProviderError("daily_limit") from None
            retryable = response.status_code in (429, 503)
            if not retryable or attempt == len(self._retry_pauses):
                raise ProviderError("rate_limited" if response.status_code == 429 else "failed") from None
            # The shared pacer holds the pause, so every caller backs off together.
            self.pacer.penalize(self._retry_pauses[attempt])

    @staticmethod
    def _parse(response: httpx.Response) -> Any:
        try:
            body = response.json()
            message = body["choices"][0]["message"]
            calls = []
            for raw in message.get("tool_calls") or []:
                args = json.loads(raw["function"]["arguments"] or "{}")
                calls.append({"name": raw["function"]["name"], "args": args, "id": raw.get("id") or "call"})
            usage = body.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("failed") from None
        return SimpleNamespace(
            tool_calls=calls,
            usage_metadata={"input_tokens": int(usage.get("prompt_tokens") or 0),
                            "output_tokens": int(usage.get("completion_tokens") or 0)},
        )

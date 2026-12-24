"""Stand-ins for a provider chat model, shared by the live-driver and evaluation tests."""

import json
from typing import Any

from langchain_core.messages import AIMessage

from exchange_replay.agent.graph import ScriptedNoKeyDriver


class ScriptedChatModel:
    """Stand-in for a provider chat model: replays tool-call responses, records what it was offered and shown."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses = list(responses)
        self.offered: list[dict[str, Any]] = []
        self.seen: list[list[Any]] = []

    def bind_tools(self, tools: list[dict[str, Any]]) -> "ScriptedChatModel":
        self.offered = tools
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.seen.append(list(messages))
        return self.responses.pop(0)


def call(name: str, args: dict[str, Any], *, input_tokens: int = 100, output_tokens: int = 10) -> AIMessage:
    return AIMessage(
        content="Reasoning that must never be stored: card 4111 1111 1111 1111, jane@example.com",
        tool_calls=[{"name": name, "args": args, "id": "x"}],
        usage_metadata={"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens},
    )


class ScriptedPolicyChatModel:
    """Stand-in chat model that answers like the scripted driver from the messages it is shown.

    It lets a whole evaluation matrix run through the live driver with no network; ``fail_on`` names the
    overall call numbers on which the provider raises.
    """

    def __init__(self, fail_on: set[int] | None = None) -> None:
        self.calls = 0
        self.requests: list[dict[str, Any]] = []  # the request payload shown on each call
        self.fail_on = fail_on or set()

    def bind_tools(self, tools: list[dict[str, Any]]) -> "ScriptedPolicyChatModel":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls += 1
        if self.calls in self.fail_on:
            raise ConnectionError("provider unavailable")
        request = json.loads(messages[1].content)
        self.requests.append(request)
        context = {"customer_id": request["customer_id"], "order_id": request["order_id"], "preferences": request["customer_request"]}
        observations = [{"name": ai.tool_calls[0]["name"], "arguments": ai.tool_calls[0]["args"], "result": json.loads(tool.content)}
                        for ai, tool in zip(messages[2::2], messages[3::2])]
        action = ScriptedNoKeyDriver().next_action(context, observations)
        if action["type"] == "tool":
            return call(action["name"], action["arguments"])
        if action["type"] == "propose":
            return call("propose_exchange", {"pairs": action["pairs"]})
        return call("request_handoff", {"reason": action["reason"]})

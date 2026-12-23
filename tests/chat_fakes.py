"""Stand-ins for a provider chat model, shared by the live-driver and evaluation tests."""

from typing import Any

from langchain_core.messages import AIMessage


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

"""A tau2 retail environment that runs a write tool only through the approval gate."""

from __future__ import annotations

from typing import Any

from tau2.data_model.message import ToolCall, ToolMessage
from tau2.domains.retail.environment import get_environment as get_retail_environment
from tau2.environment.environment import Environment

from exchange_replay.tau2_gate.actions import is_write
from exchange_replay.tau2_gate.bridge import GateBridge


class GatedRetailEnvironment(Environment):
    """Wraps tau2's retail environment. Reads run as in tau2. A write runs only when an approved proposal matches the
    exact call; the approvals are consumed and the live state revalidated first. Anything else comes back as a
    rejected tool message, which tau2's replay treats as having no side effects."""

    def __init__(self, inner: Environment) -> None:
        super().__init__(domain_name=inner.domain_name, policy=inner.policy, tools=inner.tools, user_tools=inner.user_tools)
        self.bridge: GateBridge | None = None

    def attach(self, bridge: GateBridge) -> None:
        self.bridge = bridge

    def get_response(self, message: ToolCall) -> ToolMessage:
        bridge = self.bridge
        if bridge is None:
            raise RuntimeError("GatedRetailEnvironment needs a GateBridge before use")
        if not is_write(message.name):
            response = super().get_response(message)
            bridge.observe_result(message.name, response.content, bool(response.error))
            return response
        with bridge.lock:
            decision = bridge.authorize(message.id, message.name, message.arguments)
            if decision is None:
                return self._rejected(message, "Write refused: no approved proposal matches this call")
            if decision.ticket is None:
                return self._rejected(message, decision.blocked_reason or "Write blocked")
            response = self._commit(message, decision.ticket.arguments)
            bridge.finish(decision, content=response.content, error=bool(response.error))
            return response

    def _commit(self, message: ToolCall, arguments: dict[str, Any]) -> ToolMessage:
        """Runs the ticket's own stored arguments on the toolkit directly. Every public route to a write is closed, so
        this is the only way one runs."""
        error = False
        try:
            result = self.tools.use_tool(tool_name=message.name, **arguments)
            self.sync_tools()
        except Exception as exc:  # the tool's own message is the result the agent reports
            result, error = f"Error: {exc}", True
        return ToolMessage(id=message.id, content=self.to_json_str(result), requestor=message.requestor, role="tool",
                           error=error)

    def use_tool(self, tool_name: str, **kwargs: Any) -> Any:
        if is_write(tool_name):
            raise PermissionError(f"{tool_name} only runs through the approval gate")
        return super().use_tool(tool_name, **kwargs)

    def run_env_function_call(self, env_function_call: Any) -> Any:
        if env_function_call.env_type == "assistant" and is_write(env_function_call.func_name):
            raise PermissionError(f"{env_function_call.func_name} only runs through the approval gate")
        return super().run_env_function_call(env_function_call)

    @staticmethod
    def _rejected(message: ToolCall, text: str) -> ToolMessage:
        return ToolMessage(id=message.id, content=f"Error: {text}", requestor=message.requestor, role="tool",
                           error=True, execution_status="rejected")


def make_gated_environment(**kwargs: Any) -> GatedRetailEnvironment:
    return GatedRetailEnvironment(get_retail_environment(**kwargs))

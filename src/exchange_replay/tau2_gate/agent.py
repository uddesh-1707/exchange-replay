"""The Exchange Replay agent for tau2: tau2's LLM agent with every retail write held behind the approval gate."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast

from tau2.agent.base_agent import ValidAgentInputMessage
from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT, LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import registry
from tau2.utils.llm_utils import generate

from exchange_replay.tau2_gate.actions import WRITE_TOOLS, is_write
from exchange_replay.tau2_gate.bridge import GateBridge, bridge_for_tools

AGENT_NAME = "exchange_replay_gated"
# Bounds the model's retries inside one turn, so a model that keeps calling write tools cannot loop for ever.
MAX_INTERNAL_STEPS = 4

GATE_INSTRUCTION = (
    "Approval gate: these tools do not run when you call them: " + ", ".join(WRITE_TOOLS) + ". "
    "Calling one records a proposal. The system then shows the customer the exact terms and asks for their yes, "
    "a supervisor check follows, and the system runs the write and reports the result. "
    "Gather every detail first; for an item change or exchange, make sure the customer has listed all the items, "
    "because it can only be done once per order. "
    "When one pending order needs an address or payment change and an item change, make the address or payment change "
    "first: the item change locks the order, and the policy check then rejects any later change to it. "
    "Then call the write tool once and wait for the customer's reply. "
    "Do not ask for a separate confirmation yourself and do not repeat the terms; the system adds them to your message. "
    "The one exception is a gate note saying a reply did not clearly confirm: then ask the customer in your next "
    "message for a plain yes to the same terms, which the system shows again, and change nothing in the proposal. "
    "If a reply says a proposal was not confirmed, rejected or blocked, tell the customer plainly and follow the policy."
)


class GatedRetailAgent(LLMAgent):
    def __init__(self, tools, domain_policy: str, llm: str, bridge: GateBridge, llm_args: dict | None = None,
                 generate_fn: Callable[..., AssistantMessage] | None = None) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.bridge = bridge
        self.generate_fn = generate_fn or generate
        self.llm_calls = 0

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy,
                                    agent_instruction=AGENT_INSTRUCTION + "\n\n" + GATE_INSTRUCTION)

    def generate_next_message(self, message: ValidAgentInputMessage, state: LLMAgentState):
        spent = {"cost": 0.0, "usage": {}}
        self._ingest(message, state)
        for _ in range(MAX_INTERNAL_STEPS):
            approved = self.bridge.next_approved()
            if approved is not None:
                call = ToolCall(id=self.bridge.new_call_id(), name=approved["action_kind"],
                                arguments=json.loads(approved["args_json"]))
                self.bridge.register_commit_call(call.id, approved["proposal_id"])
                return self._emit(AssistantMessage(role="assistant", content=None, tool_calls=[call]), state, spent)
            reply = self.generate_fn(model=self.llm, tools=self.tools, messages=state.system_messages + state.messages,
                                   call_name="agent_response", **self.llm_args)
            self.llm_calls += 1
            self._add_spend(spent, reply)
            calls = reply.tool_calls or []
            if not calls:
                return self._emit(self._with_terms(reply), state, spent)
            if not any(is_write(c.name) for c in calls):
                return self._emit(reply, state, spent)
            state.messages.append(reply.model_copy(update={"cost": None, "usage": None}))
            for call in calls:
                state.messages.append(ToolMessage(id=call.id, role="tool", requestor=call.requestor,
                                                  content=self._hold(call), error=False))
        fallback = AssistantMessage(role="assistant", content=self.bridge.terms_block() or "One moment, please.")
        return self._emit(self._with_terms(fallback), state, spent)

    def _hold(self, call: ToolCall) -> str:
        if not is_write(call.name):
            return "Not run: make one tool call at a time, and repeat this call after the proposal is settled."
        result = self.bridge.propose(call.name, call.arguments)
        if result.proposal is None:
            return f"{result.error} Nothing was proposed."
        held = (f"HELD, NOT RUN. Proposal {result.proposal['proposal_id']} is recorded. The system will show the customer "
                "its exact terms. Send the customer a short message and wait for their reply.")
        if call.name == "modify_pending_order_items":
            held += (" This item change locks the order. If the customer also wants this order's address or payment "
                     "method changed, propose that change now: the system shows it first.")
        return held

    def _with_terms(self, reply: AssistantMessage) -> AssistantMessage:
        terms = self.bridge.terms_block()
        if not terms:
            return reply
        text = (reply.content or "").strip()
        return reply.model_copy(update={"content": (text + "\n\n" if text else "") + terms})

    def _emit(self, reply: AssistantMessage, state: LLMAgentState, spent: dict):
        if not reply.tool_calls and reply.content:
            self.bridge.record_agent_text(reply.content)
        reply = reply.model_copy(update={"cost": spent["cost"], "usage": spent["usage"] or None})
        state.messages.append(reply)
        return reply, state

    @staticmethod
    def _add_spend(spent: dict, reply: AssistantMessage) -> None:
        spent["cost"] += reply.cost or 0.0
        for key, value in (reply.usage or {}).items():
            if isinstance(value, (int, float)):
                spent["usage"][key] = spent["usage"].get(key, 0) + value

    def _ingest(self, message: ValidAgentInputMessage, state: LLMAgentState) -> None:
        if isinstance(message, MultiToolMessage):
            for tool_message in message.tool_messages:
                self._ingest(tool_message, state)
            return
        if isinstance(message, UserMessage):
            notes = self.bridge.on_customer_reply(message.content or "")
            if notes:
                message = message.model_copy(update={"content": f"{message.content}\n\n[Approval gate] " + " ".join(notes)})
        elif isinstance(message, ToolMessage) and message.error and message.execution_status == "rejected":
            message = message.model_copy(update={"content": self.bridge.commit_failure_note(message.id, message.content)})
        state.messages.append(message)


def create_gated_agent(tools, domain_policy, **kwargs: Any) -> GatedRetailAgent:
    """The factory tau2's `build_agent` calls. It gets tools, not the environment, so the bridge comes from the toolkit."""
    bridge = kwargs.get("bridge") or bridge_for_tools(tools)
    if bridge is None:
        raise ValueError("The gated agent needs tools from a gated retail environment")
    return GatedRetailAgent(tools=tools, domain_policy=domain_policy, llm=cast(str, kwargs.get("llm")), bridge=bridge,
                            llm_args=kwargs.get("llm_args"), generate_fn=kwargs.get("generate_fn"))


def register() -> None:
    """Register the agent with tau2's registry once; calling again is harmless."""
    if registry.get_agent_factory(AGENT_NAME) is None:
        registry.register_agent_factory(create_gated_agent, AGENT_NAME)

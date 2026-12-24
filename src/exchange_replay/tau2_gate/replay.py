"""No-key reference replay: a task's reference actions, driven through the real gated agent and tau2's own evaluator.

The scripted model proposes each reference action in order, the scripted customer says yes when the terms are shown,
and tau2's environment evaluator then compares the final database with the reference database. No model is called."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.evaluator.evaluator import EvaluationType
from tau2.runner.simulation import run_simulation
from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_base import STOP, UserState

from exchange_replay.tau2_gate.actions import is_write
from exchange_replay.tau2_gate.session import build_gated_simulation
from exchange_replay.tau2_gate.store import GateStore


class ReferenceUser(UserSimulator):
    """Opens the conversation, says yes whenever the agent shows terms to confirm, and stops otherwise."""

    def __init__(self) -> None:
        super().__init__(llm="reference")

    def get_init_state(self, message_history=None) -> UserState:
        return UserState(messages=[], system_messages=[])

    def set_seed(self, seed: int) -> None:
        pass

    def generate_next_message(self, message, state):
        state.messages.append(message)
        asked = isinstance(message, AssistantMessage) and "Reply yes to confirm" in (message.content or "")
        first = not any(isinstance(m, UserMessage) for m in state.messages)
        text = "Hi, I need help with my orders." if first else "yes" if asked else STOP
        reply = UserMessage(role="user", content=text, cost=0.0)
        state.messages.append(reply)
        return reply, state


class ReferenceModel:
    """Stands in for the LLM: it calls the task's reference actions one by one and answers the gate's hold with text."""

    def __init__(self, actions: list[Any], db: Any = None) -> None:
        self.actions = [a for a in actions if a.requestor == "assistant"]
        self.db = db
        self.cursor = 0
        self.calls = 0
        self.script = self._with_verification()

    def _with_verification(self) -> list[tuple[str, dict[str, Any]]]:
        """Reference paths leave out the identity check that the policy requires before any write, so it is added."""
        script = [(a.name, dict(a.arguments)) for a in self.actions]
        writes = [(n, a) for n, a in script if is_write(n)]
        if not writes or any(n.startswith("find_user_id") for n, _ in script) or self.db is None:
            return script
        name, args = writes[0]
        user_id = args["user_id"] if name == "modify_user_address" else self.db.orders[args["order_id"]].user_id
        return [("find_user_id_by_email", {"email": self.db.users[user_id].email})] + script

    def __call__(self, *, messages, **_: Any) -> AssistantMessage:
        self.calls += 1
        last = messages[-1]
        if isinstance(last, ToolMessage) and (last.content or "").startswith("HELD, NOT RUN"):
            return AssistantMessage(role="assistant", content="I have noted the request; the terms are below.", cost=0.0)
        if self.cursor >= len(self.script):
            return AssistantMessage(role="assistant", content="All done.", cost=0.0)
        name, arguments = self.script[self.cursor]
        self.cursor += 1
        call = ToolCall(id=f"ref_{self.calls}", name=name, arguments=arguments)
        return AssistantMessage(role="assistant", content=None, tool_calls=[call], cost=0.0)


@dataclass
class ReplayResult:
    task_id: str
    reward: float
    db_match: Optional[bool]
    writes: int
    commits: int
    invalid: int
    blocks: int
    termination: str
    write_kinds: list[str] = field(default_factory=list)
    invalid_actions: list[str] = field(default_factory=list)


def replay_task(task: Any, store: GateStore | None = None) -> ReplayResult:
    actions = (task.evaluation_criteria.actions or []) if task.evaluation_criteria else []
    model = ReferenceModel(actions)
    orchestrator, bridge, _ = build_gated_simulation(task, user=ReferenceUser(), llm="reference", store=store,
                                                     generate_fn=model)
    model.db = bridge.adapter.db
    model.script = model._with_verification()
    simulation = run_simulation(orchestrator, evaluation_type=EvaluationType.ENV)
    info = simulation.reward_info
    return ReplayResult(
        task_id=str(task.id), reward=info.reward, db_match=info.db_check.db_match if info.db_check else None,
        writes=sum(1 for a in actions if is_write(a.name)), commits=bridge.stats.commits, invalid=bridge.stats.invalid_proposals, blocks=bridge.stats.blocks,
        termination=simulation.termination_reason.value, write_kinds=[a.name for a in actions if is_write(a.name)],
        invalid_actions=list(bridge.stats.invalid_actions))

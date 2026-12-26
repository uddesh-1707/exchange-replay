"""Builds one gated tau2 simulation: the environment, its bridge, the agent and the orchestrator."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tau2.data_model.tasks import Task
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner.build import build_agent

from exchange_replay.tau2_gate.agent import AGENT_NAME, GatedRetailAgent, register
from exchange_replay.tau2_gate.bridge import GateBridge
from exchange_replay.tau2_gate.environment import GatedRetailEnvironment, make_gated_environment
from exchange_replay.tau2_gate.store import GateStore

DEFAULT_MAX_STEPS = 200


def build_gated_simulation(task: Task, *, user: Any, llm: str, llm_args: dict | None = None,
                           store: GateStore | None = None, generate_fn: Callable[..., Any] | None = None,
                           conversation_id: str | None = None, seed: int | None = None,
                           max_steps: int = DEFAULT_MAX_STEPS) -> tuple[Orchestrator, GateBridge, GatedRetailAgent]:
    """`user` is a tau2 user, or a callable that builds one from the gated environment."""
    store = store or GateStore()
    environment: GatedRetailEnvironment = make_gated_environment()
    bridge = GateBridge(environment.tools, store, conversation_id or f"task{task.id}-{id(environment):x}")
    environment.attach(bridge)
    if callable(user):
        user = user(environment)
    register()
    agent = build_agent(AGENT_NAME, environment, llm=llm, llm_args=llm_args, task=task)
    if generate_fn is not None:
        agent.generate_fn = generate_fn
    orchestrator = Orchestrator(domain="retail", agent=agent, user=user, environment=environment, task=task,
                                max_steps=max_steps, seed=seed)
    return orchestrator, bridge, agent

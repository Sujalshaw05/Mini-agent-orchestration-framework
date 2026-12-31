"""A ready-made agent: think -> act -> think, until the model stops calling tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .graph import END, CompiledGraph, Graph
from .llm import LLM, Message, ToolCall, ToolResult
from .tools import Tool


@dataclass
class AgentState:
    messages: list[Message] = field(default_factory=list)


def build_agent(llm: LLM, tools: Sequence[Tool], max_steps: int = 20,
                **options) -> CompiledGraph[AgentState]:
    registry = {t.name: t for t in tools}
    if len(registry) != len(tools):
        raise ValueError("tool names must be unique")

    def think(state: AgentState):
        return {"messages": state.messages + [llm.generate(state.messages, tools)]}

    def run_one(call: ToolCall) -> ToolResult:
        try:
            if call.name not in registry:
                raise ValueError(f"no tool named {call.name!r}")
            response = {"result": registry[call.name].invoke(call.args)}
        except Exception as exc:  # report it so the model can correct itself
            response = {"error": f"{type(exc).__name__}: {exc}"}
        return ToolResult(call.name, response, call.id)

    def act(state: AgentState):
        results = [run_one(c) for c in state.messages[-1].tool_calls]
        return {"messages": state.messages + [Message("tool", results=results)]}

    graph = Graph(AgentState)
    graph.add_node("think", think)
    graph.add_node("act", act)
    graph.set_entry("think")
    graph.add_conditional_edge(
        "think", lambda s: bool(s.messages[-1].tool_calls), {True: "act", False: END})
    graph.add_edge("act", "think")
    return graph.compile(max_steps=max_steps, **options)

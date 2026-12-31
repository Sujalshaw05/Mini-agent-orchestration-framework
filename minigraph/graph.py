"""Core engine: a directed graph of functions that share a typed state."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Callable, Generic, Hashable, Mapping, TypeVar

S = TypeVar("S")
Node = Callable[[S], Mapping[str, Any] | None]
Router = Callable[[S], Hashable]

END = "__end__"


class GraphError(Exception):
    """The graph is wired wrongly, or a node or router misbehaved."""


class StepLimitError(GraphError):
    """The run did not reach END within max_steps."""


@dataclass(frozen=True)
class _Branch:
    router: Router
    routes: Mapping[Hashable, str]


class Graph(Generic[S]):
    def __init__(self, state_type: type[S]):
        if not is_dataclass(state_type):
            raise GraphError("state_type must be a dataclass")
        self.state_type = state_type
        self._nodes: dict[str, Node] = {}
        self._edges: dict[str, str | _Branch] = {}
        self._entry: str | None = None

    def add_node(self, name: str, fn: Node) -> None:
        if name == END or name in self._nodes:
            raise GraphError(f"invalid or duplicate node name: {name!r}")
        self._nodes[name] = fn

    def set_entry(self, name: str) -> None:
        self._entry = name

    def add_edge(self, source: str, target: str) -> None:
        self._add_outgoing(source, target)

    def add_conditional_edge(
        self, source: str, router: Router, routes: Mapping[Hashable, str]
    ) -> None:
        self._add_outgoing(source, _Branch(router, dict(routes)))

    def _add_outgoing(self, source: str, edge: str | _Branch) -> None:
        if source in self._edges:
            raise GraphError(f"{source!r} already has an outgoing edge")
        self._edges[source] = edge

    def compile(self, max_steps: int = 25) -> CompiledGraph[S]:
        """Check the wiring now, so mistakes fail before any node runs."""
        if self._entry not in self._nodes:
            raise GraphError("entry node is missing or unknown")
        for source in self._edges:
            if source not in self._nodes:
                raise GraphError(f"edge from unknown node {source!r}")
        for name in self._nodes:
            edge = self._edges.get(name)
            if edge is None:
                raise GraphError(f"node {name!r} has no outgoing edge")
            targets = edge.routes.values() if isinstance(edge, _Branch) else [edge]
            for target in targets:
                if target != END and target not in self._nodes:
                    raise GraphError(f"edge to unknown node {target!r}")
        return CompiledGraph(
            self.state_type, dict(self._nodes), dict(self._edges), self._entry, max_steps
        )


@dataclass
class CompiledGraph(Generic[S]):
    state_type: type[S]
    nodes: dict[str, Node]
    edges: dict[str, str | _Branch]
    entry: str
    max_steps: int

    def run(self, state: S) -> S:
        state = deepcopy(state)  # never mutate the caller's object
        current = self.entry
        for _ in range(self.max_steps):
            # Nodes get a copy, so changes only happen through returned updates.
            updates = self.nodes[current](deepcopy(state))
            state = self._merge(state, updates, current)
            current = self._next(current, state)
            if current == END:
                return state
        raise StepLimitError(f"no END after {self.max_steps} steps")

    def _merge(self, state: S, updates: Mapping[str, Any] | None, node: str) -> S:
        if updates is None:
            return state
        unknown = set(updates) - {f.name for f in fields(state) if f.init}
        if unknown:
            raise GraphError(f"node {node!r} returned unknown fields: {sorted(unknown)}")
        return replace(state, **updates)

    def _next(self, current: str, state: S) -> str:
        edge = self.edges[current]
        if not isinstance(edge, _Branch):
            return edge
        key = edge.router(deepcopy(state))
        if key not in edge.routes:
            raise GraphError(f"router after {current!r} returned unknown key {key!r}")
        return edge.routes[key]

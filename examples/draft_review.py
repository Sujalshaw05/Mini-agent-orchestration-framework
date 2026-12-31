"""A loop: write a draft, review it, repeat until approved. No LLM needed."""
from dataclasses import dataclass

from minigraph import END, Graph


@dataclass
class State:
    revision: int = 0
    approved: bool = False


def write(state: State):
    print(f"writing draft {state.revision + 1}")
    return {"revision": state.revision + 1}


def review(state: State):
    return {"approved": state.revision >= 3}


graph = Graph(State)
graph.add_node("write", write)
graph.add_node("review", review)
graph.set_entry("write")
graph.add_edge("write", "review")
graph.add_conditional_edge("review", lambda s: s.approved, {True: END, False: "write"})

print(graph.compile().run(State()))

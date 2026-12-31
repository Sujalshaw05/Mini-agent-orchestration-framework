from dataclasses import dataclass
from minigraph import END, Graph

@dataclass
class State:
    count: int = 0

def increase(state):
    print("count is", state.count + 1)
    return {"count": state.count + 1}

graph = Graph(State)
graph.add_node("increase", increase)
graph.set_entry("increase")
graph.add_conditional_edge(
    "increase",
    lambda s: s.count < 3,
    {True: "increase", False: END},
)

print(graph.compile().run(State()))
"""Press Ctrl+C partway, then run again: finished steps are not repeated."""
import time
from dataclasses import dataclass

from minigraph import END, Graph
from minigraph.checkpoint import SQLiteSaver


@dataclass
class State:
    done: int = 0


def work(state: State):
    time.sleep(2)
    print(f"finished step {state.done + 1}", flush=True)
    return {"done": state.done + 1}


graph = Graph(State)
graph.add_node("work", work)
graph.set_entry("work")
graph.add_conditional_edge("work", lambda s: s.done < 5, {True: "work", False: END})

saver = SQLiteSaver("runs.db")
app = graph.compile(checkpointer=saver)
print(app.resume("demo") if saver.latest("demo") else app.run(State(), run_id="demo"))

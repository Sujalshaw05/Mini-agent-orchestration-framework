import unittest
from dataclasses import dataclass, field

from minigraph import END, Graph, GraphError, StepLimitError


@dataclass
class State:
    count: int = 0
    log: list = field(default_factory=list)


def bump(s):
    return {"count": s.count + 1}


def single(fn):
    g = Graph(State)
    g.add_node("a", fn)
    g.set_entry("a")
    return g


class GraphTests(unittest.TestCase):
    def test_loop_with_condition(self):
        g = single(bump)
        g.add_conditional_edge("a", lambda s: s.count < 3, {True: "a", False: END})
        self.assertEqual(g.compile().run(State()).count, 3)

    def test_step_limit(self):
        g = single(bump)
        g.add_edge("a", "a")
        with self.assertRaises(StepLimitError):
            g.compile(max_steps=5).run(State())

    def test_bad_wiring_fails_at_compile(self):
        g = single(bump)
        g.add_edge("a", "missing")
        with self.assertRaises(GraphError):
            g.compile()

    def test_unknown_field(self):
        g = single(lambda s: {"typo": 1})
        g.add_edge("a", END)
        with self.assertRaises(GraphError):
            g.compile().run(State())

    def test_mutation_is_ignored(self):
        g = single(lambda s: s.log.append("x"))
        g.add_edge("a", END)
        start = State()
        self.assertEqual(g.compile().run(start).log, [])
        self.assertEqual(start.log, [])


if __name__ == "__main__":
    unittest.main()
